"""边缘端专用数据集管线（不依赖原版 SwinFace analysis 模块）

包含:
    - UTK-Face（年龄段二分类 + 性别二分类，过滤未成年人 >= min_age）
    - RAF-DB（7 类表情分类）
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

UTK_SPLIT_VERSION = 3
UTK_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# 年龄段名称与表情名称只在部署侧（edge_faceid_db/edge_onnx.py）维护一份
RAF_SPLIT_VERSION = 1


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


def _parse_utk_filename(file_name: str):
    """从 UTK-Face 文件名解析 (age, gender)，格式为 age_gender_race_timestamp.jpg"""
    parts = file_name.split("_")
    if len(parts) < 3:
        return None
    try:
        age = int(parts[0])
        gender = int(parts[1])
    except ValueError:
        return None
    if gender not in (0, 1) or age < 0 or age > 130:
        return None
    return age, gender


def _bucket_split_counts(total: int, val_ratio: float, test_ratio: float):
    """分层桶内计算 val/test 数量，保证至少留下 1 张训练图"""
    if total < 3:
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
) -> dict:
    """构建（或加载）UTK-Face 的按 (gender, age_bin) 分层三方划分

    每 10 岁一个年龄桶，每个桶内随机抽取 val_ratio 进入验证集、
    test_ratio 进入测试集（至少各 1 张，且至少留 1 张训练图）。
    min_age 不为 None 时过滤年龄小于 min_age 的样本（并在缓存中校验）。
    """
    root_abs = os.path.abspath(root_dir)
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
        ):
            return cached

    buckets = {}
    for current_root, _, file_names in os.walk(root_abs):
        for file_name in file_names:
            if not file_name.lower().endswith(UTK_IMAGE_EXTENSIONS):
                continue
            parsed = _parse_utk_filename(file_name)
            if parsed is None:
                continue
            age, gender = parsed
            age = min(max(age, 1), 116)
            if min_age is not None and age < min_age:
                continue
            age_group = map_age_to_group(age, gender)
            bucket_key = (gender, min(age // 10, 11))
            relative_path = os.path.relpath(
                os.path.join(current_root, file_name), root_abs
            )
            buckets.setdefault(bucket_key, []).append(
                (relative_path, age_group, gender, age)
            )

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
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 只能是 train / val / test，收到: {split}")
        self.root_dir = os.path.abspath(root_dir)
        self.split = split
        self.split_info = build_utk_split(
            self.root_dir,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            cache_path=cache_path,
            min_age=min_age,
        )
        self.items = self.split_info[split]
        if not self.items:
            raise ValueError(f"UTK-Face {split} 集为空: {self.root_dir}")
        self.transform = transform or transforms.Compose([
            transforms.Resize([112, 112]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        self._warned_corrupt = False

    def _load_image(self, index: int):
        """加载图片，返回 (图片张量, 实际读取的样本索引)；坏图向后重试保持标签一致"""
        for offset in range(6):
            current = (index + offset) % len(self.items)
            relative_path = self.items[current][0]
            try:
                image = Image.open(os.path.join(self.root_dir, relative_path)).convert("RGB")
                return self.transform(image), current
            except Exception as error:
                if not self._warned_corrupt:
                    self._warned_corrupt = True
                    logging.warning("读取 UTK 图片失败，已跳过: %s (%s)", relative_path, error)
        return torch.zeros((3, 112, 112), dtype=torch.float32), index

    def __getitem__(self, index: int):
        image, current = self._load_image(index)
        _, age_group, gender, raw_age = self.items[current]
        return (
            image,
            torch.tensor(age_group, dtype=torch.long),
            torch.tensor(gender, dtype=torch.long),
            torch.tensor(float(raw_age), dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.items)


def _read_raf_items(raf_dir: str, csv_split: str):
    """读取 RAF 官方 CSV，返回 [(图片路径, 0~6 标签), ...]"""
    csv_path = os.path.join(raf_dir, f"{csv_split}_labels.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"RAF 标签文件不存在: {csv_path}")
    items = []
    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label = int(row["label"]) - 1
            image_path = os.path.join(
                raf_dir, "DATASET", csv_split, str(label + 1), row["image"]
            )
            items.append((image_path, label))
    return items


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

    items = _read_raf_items(raf_abs, "train")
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
        "train": train_items,
        "val": val_items,
    }
    if cache_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "wb") as handle:
            pickle.dump(split, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return split


class RAFCSVDataset(torch.utils.data.Dataset):
    """RAF-DB 数据集（标签 1~7 映射为 0~6）"""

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
            self.items = _read_raf_items(self.raf_dir, "test")
        else:
            split_info = build_raf_split(
                self.raf_dir, val_ratio=val_ratio, seed=seed, cache_path=cache_path
            )
            self.items = split_info[split]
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
            image_path = self.items[current][0]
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
