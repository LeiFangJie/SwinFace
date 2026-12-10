"""边缘端专用数据集管线（不依赖原版 SwinFace analysis 模块）

包含:
    - UTK-Face（年龄段二分类 + 性别二分类，过滤未成年人 >= min_age）
      标签一律从标签文件读取（image_path,age,gender[,Race]），不解析图片文件名。
    - RAF-DB（7 类表情分类，图片名和标签都来自官方 CSV 的 image/label 列，
      不按 DATASET/<split>/<label>/ 目录结构拼接路径）
    - 年龄段映射规则：
        * 男性（gender == 0）：[18, 35) -> 0 (young)，[35, +∞) -> 1 (older)
        * 女性（gender == 1）：[18, 45) -> 0 (young)，[45, +∞) -> 1 (older)
      缓冲误差区（评估宽容）：男性 [30, 40]，女性 [40, 50]
"""

import csv
import logging
import os
import pickle
import random

import torch
from PIL import Image
from torchvision import transforms

# 缓存版本：标签改为从标签文件读取后必须 bump，避免沿用旧的按文件名解析结果
UTK_SPLIT_VERSION = 4
UTK_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# 缓存版本：RAF 条目改为相对路径（由 CSV 文件名解析）后必须 bump
RAF_SPLIT_VERSION = 2

# 标签文件列名兼容别名（第一列统一视为图片路径）
UTK_LABEL_ALIASES = {
    "image_path": "path",
    "image": "path",
    "path": "path",
    "filename": "path",
    "file": "path",
    "age": "age",
    "gender": "gender",
}


def map_age_to_group(age: float, gender: int) -> int:
    """按性别分界将连续年龄映射为二分类标签（0=年轻, 1=中老年）

    参数:
        age: 真实年龄（岁）
        gender: 性别（0=男性, 1=女性）
    """
    if gender == 0:
        return 0 if float(age) < 35.0 else 1
    if gender == 1:
        return 0 if float(age) < 45.0 else 1
    raise ValueError(f"gender 只能是 0 或 1，收到: {gender}")


def is_in_age_buffer(age: float, gender: int) -> bool:
    """判断样本是否落在男 35±5 ([30,40]) / 女 45±5 ([40,50]) 误差缓冲区内"""
    value = float(age)
    if gender == 0:
        return 30.0 <= value <= 40.0
    if gender == 1:
        return 40.0 <= value <= 50.0
    raise ValueError(f"gender 只能是 0 或 1，收到: {gender}")


def label_file_signature(label_file: str):
    """标签文件指纹（绝对路径 + 大小 + mtime），用于缓存失效判断；缺失返回 None"""
    if not label_file:
        return None
    abs_path = os.path.abspath(label_file)
    if not os.path.exists(abs_path):
        return None
    stat = os.stat(abs_path)
    return (abs_path, int(stat.st_size), int(stat.st_mtime))


def _read_utk_label_rows(label_file: str):
    """读取 UTK 标签文件

    返回 (rows, invalid)：rows 为 (image_path, age, gender) 列表，
    invalid 为列缺失/值非法的行数（不静默丢弃，交给调用方统计）。
    列名不区分大小写，兼容 image_path/image/path/filename 等别名。
    """
    with open(label_file, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"标签文件为空: {label_file}")
        columns = {}
        for name in reader.fieldnames:
            key = UTK_LABEL_ALIASES.get((name or "").strip().lower())
            if key is not None and key not in columns:
                columns[key] = name
        missing = [key for key in ("path", "age", "gender") if key not in columns]
        if missing:
            raise ValueError(
                f"标签文件缺少必需列 {missing}（现有列: {reader.fieldnames}）: {label_file}"
            )

        rows, invalid = [], 0
        for record in reader:
            path = (record.get(columns["path"]) or "").strip()
            age_text = (record.get(columns["age"]) or "").strip()
            gender_text = (record.get(columns["gender"]) or "").strip()
            try:
                age = float(age_text)
                gender = int(float(gender_text))
            except ValueError:
                invalid += 1
                continue
            if not path or gender not in (0, 1):
                invalid += 1
                continue
            rows.append((path, age, gender))
    return rows, invalid


def _index_images(root_dir: str):
    """索引目录下所有图片：返回 {相对路径: 绝对路径} 和 {文件名: [相对路径...]}"""
    by_relative, by_name = {}, {}
    for current_root, _, file_names in os.walk(root_dir):
        for file_name in file_names:
            if not file_name.lower().endswith(UTK_IMAGE_EXTENSIONS):
                continue
            absolute = os.path.join(current_root, file_name)
            relative = os.path.relpath(absolute, root_dir).replace(os.sep, "/")
            by_relative[relative] = absolute
            by_name.setdefault(file_name, []).append(relative)
    return by_relative, by_name


def _resolve_image(
    image_path: str,
    root_dir: str,
    by_relative: dict,
    by_name: dict,
    split_hint: str = None,
):
    """把标签文件里的图片路径解析成相对 root_dir 的路径

    依次尝试：按标签文件给的路径直接找 → 按文件名在全目录索引里找
    （多个同名文件时用 split_hint 消歧）。图片放在目录下任何位置都能找到。
    找不到或无法消歧时返回 (None, 原因)。
    """
    normalized = image_path.replace("\\", "/")
    if os.path.isabs(normalized):
        relative = os.path.relpath(normalized, root_dir).replace(os.sep, "/")
    else:
        relative = os.path.normpath(normalized).replace(os.sep, "/")
    if relative in by_relative:
        return relative, None

    candidates = by_name.get(os.path.basename(normalized)) or []
    if split_hint and len(candidates) > 1:
        marker = f"/{split_hint}/".lower()
        candidates = [item for item in candidates if marker in f"/{item}".lower()]
    if not candidates:
        return None, "missing"
    if len(candidates) > 1:
        return None, "ambiguous"
    return candidates[0], None


def _bucket_split_counts(total: int, val_ratio: float, test_ratio: float):
    """计算单个桶的 val/test 数量：至少各 1 张、至少留 1 张训练图"""
    if total <= 1:
        return 0, 0
    val_count = max(1, int(total * val_ratio))
    test_count = max(1, int(total * test_ratio))
    while val_count + test_count >= total and (val_count > 0 or test_count > 0):
        if val_count >= test_count and val_count > 0:
            val_count -= 1
        elif test_count > 0:
            test_count -= 1
    return val_count, test_count


def build_utk_split(
    root_dir: str,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 2048,
    cache_path: str = None,
    force: bool = False,
    min_age: float = 18.0,
    label_file: str = None,
) -> dict:
    """构建（或加载）UTK-Face 的按 (gender, age_bin) 分层三方划分

    标签只来自 label_file（image_path,age,gender[,Race]），不解析图片文件名；
    换数据集只换标签文件即可。label_file 缺失或缺少必需列时直接抛错。

    每 10 岁一个年龄桶，每个桶内随机抽取 val_ratio 进入验证集、
    test_ratio 进入测试集（至少各 1 张，且至少留 1 张训练图）。
    min_age 不为 None 时过滤年龄小于 min_age 的样本（并在缓存中校验）。

    划分结果里的 stats 记录标签文件行数、非法行、图片缺失/重名、未成年过滤数量，
    便于换数据集后自查标签是否对得上图片。
    """
    if not label_file:
        raise ValueError(
            "UTK 标签文件未配置（配置项 utk_label_file），"
            "请提供 image_path,age,gender 列齐全的 CSV"
        )

    root_abs = os.path.abspath(root_dir)
    label_file_abs = os.path.abspath(label_file)
    signature = label_file_signature(label_file_abs)
    if signature is None:
        raise FileNotFoundError(f"UTK 标签文件不存在: {label_file_abs}")

    if cache_path is not None and not force and os.path.exists(cache_path):
        with open(cache_path, "rb") as handle:
            cached = pickle.load(handle)
        if (
            cached.get("version") == UTK_SPLIT_VERSION
            and cached.get("root") == root_abs
            and cached.get("val_ratio") == val_ratio
            and cached.get("test_ratio") == test_ratio
            and cached.get("seed") == seed
            and cached.get("min_age") == min_age
            and cached.get("age_mode") == "binary_gender_35_45"
            and cached.get("label_file") == label_file_abs
            and cached.get("label_signature") == signature
        ):
            return cached

    rows, invalid_rows = _read_utk_label_rows(label_file_abs)
    by_relative, by_name = _index_images(root_abs)

    stats = {
        "label_rows": len(rows) + invalid_rows,
        "invalid_rows": invalid_rows,
        "missing_images": 0,
        "ambiguous_images": 0,
        "minors_filtered": 0,
        "used_rows": 0,
    }
    buckets = {}
    for image_path, raw_age, gender in rows:
        relative, reason = _resolve_image(image_path, root_abs, by_relative, by_name)
        if relative is None:
            stats[f"{reason}_images"] += 1
            continue
        age = min(max(raw_age, 1.0), 116.0)
        if min_age is not None and age < min_age:
            stats["minors_filtered"] += 1
            continue
        stats["used_rows"] += 1
        age_group = map_age_to_group(age, gender)
        bucket_key = (gender, min(int(age) // 10, 11))
        buckets.setdefault(bucket_key, []).append((relative, age_group, gender, age))

    rng = random.Random(seed)
    train_items, val_items, test_items = [], [], []
    for bucket_key in sorted(buckets.keys()):
        items = buckets[bucket_key]
        rng.shuffle(items)
        val_count, test_count = _bucket_split_counts(
            len(items), val_ratio, test_ratio
        )
        val_items.extend(items[:val_count])
        test_items.extend(items[val_count : val_count + test_count])
        train_items.extend(items[val_count + test_count :])

    train_items.sort(key=lambda item: item[0])
    val_items.sort(key=lambda item: item[0])
    test_items.sort(key=lambda item: item[0])
    split = {
        "version": UTK_SPLIT_VERSION,
        "age_mode": "binary_gender_35_45",
        "root": root_abs,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "min_age": min_age,
        "label_file": label_file_abs,
        "label_signature": signature,
        "stats": stats,
        "train": train_items,
        "val": val_items,
        "test": test_items,
    }
    if cache_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "wb") as handle:
            pickle.dump(split, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return split


class UTKFaceBinaryDataset(torch.utils.data.Dataset):
    """UTK-Face 边缘端数据集（年龄段二分类 + 性别分类 + 原始年龄）

    返回四元组:
        image: [3, H, W] float32
        age_group: int64 标量（0=年轻, 1=中老年，按男35/女45划分）
        gender: int64 标量（0=男, 1=女）
        raw_age: float32 标量（原始年龄，供评估时计算 ±5 岁缓冲准确率）
    """

    def __init__(
        self,
        root_dir,
        split="train",
        val_ratio=0.1,
        test_ratio=0.1,
        seed=2048,
        cache_path=None,
        transform=None,
        min_age=18,
        label_file=None,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 只能是 train / val / test，收到: {split}")
        self.root_dir = os.path.abspath(root_dir)
        self.split = split
        self.label_file = os.path.abspath(label_file) if label_file else None
        self.split_info = build_utk_split(
            self.root_dir,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            cache_path=cache_path,
            min_age=min_age,
            label_file=self.label_file,
        )
        self.items = self.split_info[split]
        if not self.items:
            raise ValueError(f"UTK-Face {split} 集为空: {self.root_dir}")
        self.transform = transform or transforms.Compose(
            [
                transforms.Resize((112, 112)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self):
        return len(self.items)

    def _load_item(self, index):
        """按索引加载图片，返回 (image, age_group, gender, age)"""
        relative_path, age_group, gender, age = self.items[index]
        image = Image.open(os.path.join(self.root_dir, relative_path)).convert("RGB")
        return self.transform(image), age_group, gender, age

    def _load_image(self, index):
        """加载图片；损坏时回退到相邻样本，返回 (image, 实际索引)"""
        for candidate in (index, index + 1, index - 1):
            if not 0 <= candidate < len(self.items):
                continue
            try:
                image, age_group, gender, age = self._load_item(candidate)
                return image, candidate
            except Exception as exc:  # noqa: BLE001 - 损坏图片统一回退
                if candidate == index:
                    logging.debug("UTK 图片读取失败，尝试回退: %s (%s)", self.items[index][0], exc)
        raise ValueError(f"UTK 相邻图片均无法读取，索引: {index}")

    def __getitem__(self, index):
        image, current = self._load_image(index)
        _, age_group, gender, age = self.items[current]
        return (
            image,
            torch.tensor(age_group, dtype=torch.long),
            torch.tensor(gender, dtype=torch.long),
            torch.tensor(float(age), dtype=torch.float32),
        )


def _read_raf_items(raf_dir: str, csv_split: str):
    """读取 RAF 官方 CSV（image,label），图片路径由 CSV 文件名解析，不拼接目录结构

    图片名直接来自标签文件，在 raf_dir 下建一次索引就能定位，
    同类名在多处出现时用 split 名（train/test）消歧。
    返回 (items, stats)，items 为 [(相对 raf_dir 的路径, 0~6 标签), ...]。
    """
    csv_path = os.path.join(raf_dir, f"{csv_split}_labels.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"RAF 标签文件不存在: {csv_path}")

    by_relative, by_name = _index_images(raf_dir)
    stats = {
        "label_rows": 0,
        "invalid_rows": 0,
        "missing_images": 0,
        "ambiguous_images": 0,
    }
    items = []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            stats["label_rows"] += 1
            image_name = (row.get("image") or "").strip()
            try:
                label = int((row.get("label") or "").strip()) - 1
            except ValueError:
                stats["invalid_rows"] += 1
                continue
            if not image_name or not 0 <= label < 7:
                stats["invalid_rows"] += 1
                continue
            relative, reason = _resolve_image(
                image_name, raf_dir, by_relative, by_name, split_hint=csv_split
            )
            if relative is None:
                stats[f"{reason}_images"] += 1
                continue
            items.append((relative, label))
    return items, stats


def build_raf_split(
    raf_dir: str,
    val_ratio: float = 0.1,
    seed: int = 2048,
    cache_path: str = None,
) -> dict:
    """按表情类别分层，把 RAF train 划分为 train/val"""
    raf_abs = os.path.abspath(raf_dir)
    if cache_path is not None and os.path.exists(cache_path):
        with open(cache_path, "rb") as handle:
            cached = pickle.load(handle)
        if (
            cached.get("version") == RAF_SPLIT_VERSION
            and cached.get("root") == raf_abs
            and cached.get("val_ratio") == val_ratio
            and cached.get("seed") == seed
        ):
            return cached

    items, stats = _read_raf_items(raf_abs, "train")
    by_label = {}
    for item in items:
        by_label.setdefault(item[1], []).append(item)

    rng = random.Random(seed)
    train_items, val_items = [], []
    for label in sorted(by_label):
        group = list(by_label[label])
        rng.shuffle(group)
        if len(group) >= 2 and val_ratio > 0:
            val_count = max(1, int(len(group) * val_ratio))
            val_count = min(val_count, len(group) - 1)
        else:
            val_count = 0
        val_items.extend(group[:val_count])
        train_items.extend(group[val_count:])

    train_items.sort(key=lambda item: item[0])
    val_items.sort(key=lambda item: item[0])
    split = {
        "version": RAF_SPLIT_VERSION,
        "root": raf_abs,
        "val_ratio": val_ratio,
        "seed": seed,
        "stats": stats,
        "train": train_items,
        "val": val_items,
    }
    if cache_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "wb") as handle:
            pickle.dump(split, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return split


class RAFCSVDataset(torch.utils.data.Dataset):
    """RAF-DB 数据集（标签 1~7 映射为 0~6，路径相对 raf_dir）"""

    def __init__(
        self,
        raf_dir,
        split="train",
        val_ratio=0.1,
        seed=2048,
        cache_path=None,
        transform=None,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 只能是 train / val / test，收到: {split}")
        self.raf_dir = os.path.abspath(raf_dir)
        self.split = split
        if split == "test":
            self.items, self.stats = _read_raf_items(self.raf_dir, "test")
        else:
            split_info = build_raf_split(
                self.raf_dir, val_ratio=val_ratio, seed=seed, cache_path=cache_path
            )
            self.items = split_info[split]
            self.stats = split_info["stats"]
        if not self.items:
            raise ValueError(f"RAF {split} 集为空: {self.raf_dir}")
        self.transform = transform or transforms.Compose([
            transforms.Resize([112, 112]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        self._warned_corrupt = False

    def _load_image(self, index: int):
        for offset in range(6):
            current = (index + offset) % len(self.items)
            relative_path = self.items[current][0]
            image_path = os.path.join(self.raf_dir, relative_path)
            try:
                image = Image.open(image_path).convert("RGB")
                return self.transform(image), current
            except Exception as error:
                if not self._warned_corrupt:
                    self._warned_corrupt = True
                    logging.warning("读取 RAF 图片失败，已跳过: %s (%s)", image_path, error)
        return torch.zeros((3, 112, 112), dtype=torch.float32), index

    def __getitem__(self, index: int):
        image, current = self._load_image(index)
        return image, torch.tensor(self.items[current][1], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.items)
