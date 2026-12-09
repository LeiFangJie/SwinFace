import torch.utils.data as data
import torch
import numpy as np
import logging
import os
import pickle
import csv
from PIL import Image
from torchvision import transforms
import random

class AgeGenderDataset(torch.utils.data.Dataset):
    def __init__(self, config, dataset=["IMDB", "WIKI", "Adience", "MORPH"], transform=None):

        self.root_path = config.age_gender_data_path

        self.image_paths = []
        self.labels = []
        
        self.suffix = ""

        self.sample_num = config.num_image // config.recognition_bz * config.age_gender_bz

        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize([config.img_size, config.img_size]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])

        self.weight = dict()
        self.weight["Adience"] = 0.25
        self.weight["MORPH"] = 0.25
        self.weight["IMDB+WIKI"] = 0.5

        flag = True
        self.labels_1 = []
        while flag:

            if "Adience" in dataset and flag:
                # Adience
                self.Adience_path = os.path.join(self.root_path, "Adience")
                self.Adience_data = os.path.join(self.Adience_path, "data")
                self.Adience_label = os.path.join(self.Adience_path, ("label" + self.suffix + ".txt"))

                with open(self.Adience_label, "r") as f:
                    data = f.readlines()

                for i in range(1, len(data)):
                    line = data[i].split()
                    if len(line) > 0:

                        image_path = os.path.join(self.Adience_data, line[0])

                        if not (line[1] == "nan" or line[2] == "nan"):
                            label = [0.0, 0]  # age, gender
                            self.image_paths.append(image_path)
                            label[0] = np.asarray([float(line[1])])

                            if line[2] == "1.0":
                                label[1] = 1

                            self.labels_1.append(label)

                    if len(self.labels_1) >= self.sample_num * self.weight["Adience"]:
                        flag = False
                        break
        
        flag = True
        self.labels_2 = []
        while flag:

            if "MORPH" in dataset and flag:
                # MORPH
                self.MORPH_path = os.path.join(self.root_path, "MORPH")
                self.MORPH_data = os.path.join(self.MORPH_path, "data")
                self.MORPH_label = os.path.join(self.MORPH_path, ("label" + self.suffix + ".txt"))

                with open(self.MORPH_label, "r") as f:
                    data = f.readlines()

                for i in range(1, len(data)):
                    line = data[i].split()
                    if len(line) > 0:

                        image_path = os.path.join(self.MORPH_data, line[0])

                        if not (line[1] == "nan" or line[2] == "nan"):
                            label = [0.0, 0]  # age, gender
                            self.image_paths.append(image_path)
                            label[0] = np.asarray([float(line[1])])

                            if line[2] == "1.0":
                                label[1] = 1

                            self.labels_2.append(label)

                    if len(self.labels_2) >= self.sample_num * self.weight["MORPH"]:
                        flag = False
                        break

        self.labels.extend(self.labels_1)
        self.labels.extend(self.labels_2)

        flag = True
        while flag:

            if "WIKI" in dataset and flag:
                # WIKI
                self.WIKI_path = os.path.join(self.root_path, "WIKI")
                self.WIKI_data = os.path.join(self.WIKI_path, "data")
                self.WIKI_label = os.path.join(self.WIKI_path, ("label" + self.suffix + ".txt"))

                with open(self.WIKI_label, "r") as f:
                    data = f.readlines()

                for i in range(1, len(data)):
                    line = data[i].split()
                    if len(line) > 0:

                        image_path = os.path.join(self.WIKI_data, line[0])

                        if not (line[1] == "nan" or line[2] == "nan"):
                            label = [0.0, 0]  # age, gender
                            self.image_paths.append(image_path)
                            label[0] = np.asarray([float(line[1])])

                            if line[2] == "1.0":
                                label[1] = 1

                            self.labels.append(label)

                    if len(self.labels) == self.sample_num:
                        flag = False
                        break

            if "IMDB" in dataset and flag:
                # IMDB
                self.IMDB_path = os.path.join(self.root_path, "IMDB")
                self.IMDB_data = os.path.join(self.IMDB_path, "data")
                self.IMDB_label = os.path.join(self.IMDB_path, ("label" + self.suffix + ".txt"))
                with open(self.IMDB_label, "r") as f:
                    data = f.readlines()

                for i in range(1, len(data)):

                    line = data[i].split()
                    if len(line) > 0:

                        image_path = os.path.join(self.IMDB_data, line[0])

                        if not (line[1] == "nan" or line[2] == "nan"):
                            label = [0.0, 0]  # age, gender
                            self.image_paths.append(image_path)
                            label[0] = np.asarray([float(line[1])])

                            if line[2] == "1.0":
                                label[1] = 1

                            self.labels.append(label)

                    if len(self.labels) == self.sample_num:
                        flag = False
                        break


    def __getitem__(self, idx):

        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        img = torch.tensor(np.asarray(img))
        label = self.labels[idx]

        return img, label

    def __len__(self):
        return len(self.labels)

class CelebADataset(torch.utils.data.Dataset):
    def __init__(self, config, choose, transform=None):

        self.image_names = []
        self.labels = []
        random.seed(config.seed)

        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize([config.img_size, config.img_size]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])

        if choose == "train":
            self.CelebA_data = config.CelebA_train_data
            self.CelebA_label = config.CelebA_train_label

            self.sample_num = config.num_image // config.recognition_bz * config.CelebA_bz

            with open(self.CelebA_label, "r") as f:
                data = f.readlines()

            flag = True
            while flag:
                for i in range(1, len(data)):
                    r = random.random()
                    if r < 0.5:
                        line = data[i].split()

                        self.image_names.append(line[0])

                        label = [0 for j in range(40)]
                        for j in range(1, 41):
                            if line[j] == "1":
                                label[j-1] = 1

                        self.labels.append(label)

                        if len(self.labels) == self.sample_num:
                            flag = False
                            break
        elif choose == "val":
            self.CelebA_data = config.CelebA_val_data
            self.CelebA_label = config.CelebA_val_label

            with open(self.CelebA_label, "r") as f:
                data = f.readlines()

            for i in range(1, len(data)):
                line = data[i].split()

                self.image_names.append(line[0])

                label = [0 for j in range(40)]
                for j in range(1, 41):
                    if line[j] == "1":
                        label[j - 1] = 1

                self.labels.append(label)

        elif choose == "test":
            self.CelebA_data = config.CelebA_test_data
            self.CelebA_label = config.CelebA_test_label

            with open(self.CelebA_label, "r") as f:
                data = f.readlines()

            for i in range(1, len(data)):
                line = data[i].split()

                self.image_names.append(line[0])

                label = [0 for j in range(40)]
                for j in range(1, 41):
                    if line[j] == "1":
                        label[j - 1] = 1

                self.labels.append(label)

    def __getitem__(self, idx):

        img_path = os.path.join(self.CelebA_data, self.image_names[idx])
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        img = torch.tensor(np.asarray(img))
        label = self.labels[idx]

        return img, label

    def __len__(self):
        return len(self.image_names)

class ExpressionDataset(torch.utils.data.Dataset):
    def __init__(self, config, transform=None):

        self.image_paths = []
        self.labels = []

        self.RAF_data = config.RAF_data
        self.RAF_label = config.RAF_label
        self.AffectNet_data = config.AffectNet_data
        self.AffectNet_label = config.AffectNet_label

        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize([config.img_size, config.img_size]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])

        self.sample_num = config.num_image // config.recognition_bz * config.expression_bz

        self.weight = dict()
        self.weight["RAF"] = 0.5
        self.weight["AffectNet"] = 0.5

        with open(self.AffectNet_label, "r") as f:
            data = f.readlines()

        flag = True
        while flag:

            for i in range(1, len(data)):
                line = data[i].split()

                image_path = os.path.join(self.AffectNet_data, line[0])
                self.image_paths.append(image_path)
                self.labels.append(int(line[2]))
                if len(self.labels) >= self.sample_num * self.weight["AffectNet"]:
                    flag = False
                    break

        with open(self.RAF_label, "r") as f:
            data = f.readlines()

        flag = True
        while flag:
            for i in range(0, len(data)):
                line = data[i].strip('\n').split(" ")

                image_name = line[0]
                sample_temp = image_name.split("_")[0]

                if sample_temp == "train":
                    image_path = os.path.join(self.RAF_data, image_name)
                    self.image_paths.append(image_path)
                    self.labels.append(int(line[1]) - 1)

                if len(self.labels) == self.sample_num:
                    flag = False
                    break

        self.labels = np.asarray(self.labels)

    def __getitem__(self, idx):

        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        img = torch.tensor(np.asarray(img))
        label = self.labels[idx]

        return img, label

    def __len__(self):
        return len(self.labels)

class RAFDataset(torch.utils.data.Dataset):
    def __init__(self, config, choose, transform=None):

        self.image_names = []
        self.labels = []

        self.RAF_data = config.RAF_data
        self.RAF_label = config.RAF_label

        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize([config.img_size, config.img_size]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])

        self.train = True if choose == "train" else False

        if choose == "train":
            self.sample_num = config.num_image // config.recognition_bz * config.RAF_bz

            with open(self.RAF_label, "r") as f:
                data = f.readlines()

            flag = True
            while flag:
                for i in range(0, len(data)):
                    line = data[i].strip('\n').split(" ")

                    image_name = line[0]
                    sample_temp = image_name.split("_")[0]

                    if self.train and sample_temp == "train":
                        self.image_names.append(image_name)
                        self.labels.append(int(line[1]) - 1)

                    if len(self.labels) == self.sample_num:
                        flag = False
                        break

        elif choose == "test":

            with open(self.RAF_label, "r") as f:
                data = f.readlines()

            for i in range(0, len(data)):
                line = data[i].strip('\n').split(" ")

                image_name = line[0]
                sample_temp = image_name.split("_")[0]

                if not self.train and sample_temp == "test":
                    self.image_names.append(image_name)
                    self.labels.append(int(line[1]) - 1)

        self.labels = np.asarray(self.labels)

    def __getitem__(self, idx):

        img_path = os.path.join(self.RAF_data, self.image_names[idx])
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        img = torch.tensor(np.asarray(img))
        label = torch.tensor(self.labels[idx])

        return img, label

    def __len__(self):
        return len(self.image_names)


class FGnetDataset(torch.utils.data.Dataset):
    def __init__(self, config, choose="all", id=0, transform=None):

        self.FGnet_data = config.FGnet_data
        self.FGnet_label = config.FGnet_label
        self.leave_out_file_name = ""

        self.image_names = []
        self.labels = []

        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize([config.img_size, config.img_size]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])

        with open(self.FGnet_label, "r") as f:
            data = f.readlines()

        cut = len(data) // 10 * 9
        if choose == "remove_one":
            for i in range(1, len(data)):
                line = data[i].split()
                if i == id:
                    self.leave_out_file = os.path.join(self.FGnet_data, line[0])
                else:
                    self.image_names.append(line[0])
                    label = np.asarray([float(line[1])])
                    self.labels.append(label)
        elif choose == "all":
            for i in range(1, len(data)):
                line = data[i].split()
                self.image_names.append(line[0])
                label = np.asarray([float(line[1])])
                self.labels.append(label)
        elif choose == "9_fold":
            for i in range(1, cut):
                line = data[i].split()
                self.image_names.append(line[0])
                label = np.asarray([float(line[1])])
                self.labels.append(label)
        elif choose == "1_fold":
            for i in range(cut, len(data)):
                line = data[i].split()
                self.image_names.append(line[0])
                label = np.asarray([float(line[1])])
                self.labels.append(label)

    def __getitem__(self, idx):

        img_path = os.path.join(self.FGnet_data, self.image_names[idx])
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        img = torch.tensor(np.asarray(img))
        label = torch.tensor(self.labels[idx])

        return img, label

    def __len__(self):
        return len(self.image_names)

    def get_leave_out_file_name(self):
        return self.leave_out_file_name
        
class LAPDataset(torch.utils.data.Dataset):
    def __init__(self, config, choose="", transform=None):

        if choose == "train":
            self.LAP_data = config.LAP_train_data
            self.LAP_label = config.LAP_train_label
        elif choose == "test":
            self.LAP_data = config.LAP_test_data
            self.LAP_label = config.LAP_test_label

        self.image_names = []
        self.labels = []

        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize([config.img_size, config.img_size]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])


        with open(self.LAP_label, "r") as f:
            data = f.readlines()
        

        for i in range(0, len(data)):
            line = data[i].split(";")
    
            self.image_names.append(line[0])
    
            label = [np.asarray([float(line[1])]), np.asarray([float(line[2])])]
    
            self.labels.append(label)

    def __getitem__(self, idx):

        img_path = os.path.join(self.LAP_data, self.image_names[idx])
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        img = torch.tensor(np.asarray(img))
        label = self.labels[idx]

        return img, label

    def __len__(self):
        return len(self.image_names)


# -----------------------------------------------------------------------------
# UTK-Face（年龄 + 性别）与 RAF-DB（表情）数据管线
# -----------------------------------------------------------------------------

UTK_SPLIT_VERSION = 2
UTK_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
RAF_EXPRESSION_NAMES = ["Surprise", "Fear", "Disgust", "Happiness",
                        "Sadness", "Anger", "Neutral"]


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


def _bucket_split_counts(total, val_ratio, test_ratio):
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


def build_utk_split(root_dir: str, val_ratio: float = 0.1, test_ratio: float = 0.1,
                    seed: int = 2048, cache_path: str = None,
                    force: bool = False, min_age: float = None) -> dict:
    """构建（或加载）UTK-Face 的按 (gender, age_bin) 分层三方划分

    每 10 岁一个年龄桶，每个桶内随机抽取 val_ratio 进入验证集、
    test_ratio 进入测试集（至少各 1 张，且至少留 1 张训练图）。
    min_age 不为 None 时过滤年龄小于 min_age 的样本（并在缓存中校验）。
    划分结果落盘缓存，保证跨次运行一致。
    """
    root_abs = os.path.abspath(root_dir)
    if cache_path is not None and not force and os.path.exists(cache_path):
        with open(cache_path, "rb") as handle:
            cached = pickle.load(handle)
        if (cached.get("version") == UTK_SPLIT_VERSION and cached.get("root") == root_abs
                and cached.get("val_ratio") == val_ratio
                and cached.get("test_ratio") == test_ratio
                and cached.get("seed") == seed
                and cached.get("min_age") == min_age):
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
            bucket_key = (gender, min(age // 10, 11))
            relative_path = os.path.relpath(os.path.join(current_root, file_name), root_abs)
            buckets.setdefault(bucket_key, []).append((relative_path, age, gender))

    rng = random.Random(seed)
    train_items, val_items, test_items = [], [], []
    for bucket_key in sorted(buckets.keys()):
        items = buckets[bucket_key]
        rng.shuffle(items)
        val_count, test_count = _bucket_split_counts(len(items), val_ratio, test_ratio)
        val_items.extend(items[:val_count])
        test_items.extend(items[val_count:val_count + test_count])
        train_items.extend(items[val_count + test_count:])

    train_items.sort(key=lambda item: item[0])
    val_items.sort(key=lambda item: item[0])
    test_items.sort(key=lambda item: item[0])
    split = {
        "version": UTK_SPLIT_VERSION,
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


class UTKFaceAlignedDataset(torch.utils.data.Dataset):
    """UTK-Face 已对齐 112x112 数据集（年龄回归 + 性别分类）"""

    def __init__(self, root_dir, split="train", val_ratio=0.1, test_ratio=0.1,
                 seed=2048, cache_path=None, transform=None, min_age=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 只能是 train / val / test，收到: {split}")
        self.root_dir = os.path.abspath(root_dir)
        self.split = split
        self.split_info = build_utk_split(self.root_dir, val_ratio=val_ratio,
                                          test_ratio=test_ratio,
                                          seed=seed, cache_path=cache_path,
                                          min_age=min_age)
        self.items = self.split_info[split]
        if transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize([112, 112]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        self._warned_corrupt = False

    def _load_image(self, index: int):
        """加载图片，返回 (图片张量, 实际读取的样本索引)

        损坏文件向后重试；调用方必须使用返回索引对应的标签。
        """
        for offset in range(6):
            current = (index + offset) % len(self.items)
            relative_path = self.items[current][0]
            try:
                image = Image.open(os.path.join(self.root_dir, relative_path)).convert("RGB")
                return self.transform(image), current
            except Exception as error:
                if not self._warned_corrupt:
                    self._warned_corrupt = True
                    import logging
                    logging.warning("读取 UTK 图片失败，已跳过: %s (%s)", relative_path, error)
        return torch.zeros((3, 112, 112), dtype=torch.float32), index

    def __getitem__(self, index: int):
        image, current = self._load_image(index)
        _, age, gender = self.items[current]
        return (image,
                torch.tensor([float(age)], dtype=torch.float32),
                torch.tensor(gender, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.items)


RAF_SPLIT_VERSION = 1


def _read_raf_items(raf_dir, csv_split):
    """读取 RAF 官方 CSV，返回 [(图片路径, 0~6 标签), ...]"""
    csv_path = os.path.join(raf_dir, f"{csv_split}_labels.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"RAF 标签文件不存在: {csv_path}")
    items = []
    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label = int(row["label"]) - 1
            image_path = os.path.join(raf_dir, "DATASET", csv_split,
                                      str(label + 1), row["image"])
            items.append((image_path, label))
    return items


def build_raf_split(raf_dir, val_ratio=0.1, seed=2048, cache_path=None):
    """按表情类别分层，把 RAF train 划分为 train/val

    RAF 官方只提供 train/test。为避免用 test 做模型选择，这里从 train 中
    按类别分层留出 val_ratio 作为验证集，并保证每类至少保留 1 张训练图。
    RAF test 只用于最终一次性评估。
    """
    raf_abs = os.path.abspath(raf_dir)
    if cache_path is not None and os.path.exists(cache_path):
        with open(cache_path, "rb") as handle:
            cached = pickle.load(handle)
        if (cached.get("version") == RAF_SPLIT_VERSION and cached.get("root") == raf_abs
                and cached.get("val_ratio") == val_ratio and cached.get("seed") == seed):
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
    """RAF-DB 数据集（标签 1~7 映射为 0~6）

    split="train"/"val" 来自官方 train CSV 的分层划分；
    split="test" 来自官方 test CSV，只用于最终评估。
    """

    def __init__(self, raf_dir, split="train", val_ratio=0.1, seed=2048,
                 cache_path=None, transform=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 只能是 train / val / test，收到: {split}")
        self.raf_dir = os.path.abspath(raf_dir)
        self.split = split
        if split == "test":
            self.items = _read_raf_items(self.raf_dir, "test")
        else:
            split_info = build_raf_split(self.raf_dir, val_ratio=val_ratio,
                                         seed=seed, cache_path=cache_path)
            self.items = split_info[split]
        if not self.items:
            raise ValueError(f"RAF {split} 集为空: {self.raf_dir}")
        if transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize([112, 112]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        self._warned_corrupt = False

    def _load_image(self, index: int):
        """加载图片，返回 (图片张量, 实际读取的样本索引)

        损坏文件向后重试；调用方必须使用返回索引对应的标签。
        """
        for offset in range(6):
            current = (index + offset) % len(self.items)
            image_path = self.items[current][0]
            try:
                image = Image.open(image_path).convert("RGB")
                return self.transform(image), current
            except Exception as error:
                if not self._warned_corrupt:
                    self._warned_corrupt = True
                    import logging
                    logging.warning("读取 RAF 图片失败，已跳过: %s (%s)", image_path, error)
        return torch.zeros((3, 112, 112), dtype=torch.float32), index

    def __getitem__(self, index: int):
        image, current = self._load_image(index)
        return image, torch.tensor(self.items[current][1], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.items)


# -----------------------------------------------------------------------------
# Adience（年龄/性别）与 AffectNet（表情）数据管线
# -----------------------------------------------------------------------------

# Adience 原始标注用 f/m 表示性别，而 UTKFace 的约定是 0=男、1=女。
# 这里统一映射到 UTK 约定，避免两个数据集拼在一起后性别标签相反。
ADIENCE_GENDER_MAP = {"m": 0, "f": 1}
# Adience 对齐后的图片名格式：landmark_aligned_face.{face_id}.{original_image}
ADIENCE_FACE_NAME_TEMPLATE = "landmark_aligned_face.{face_id}.{original_image}"


def _parse_adience_age(age_text: str):
    """把 Adience 的年龄标注转成数值

    原始标注分两类：
        - 区间，如 "(25, 32)" → 取中点 28.5
        - 单值，如 "35"       → 35
    无法解析（如 "None"、空串）返回 None，由调用方决定是否丢弃。
    """
    text = (age_text or "").strip()
    if not text or text.lower() == "none":
        return None
    if text.startswith("(") and text.endswith(")"):
        parts = [part.strip() for part in text[1:-1].split(",")]
        if len(parts) != 2:
            return None
        try:
            low, high = float(parts[0]), float(parts[1])
        except ValueError:
            return None
        return (low + high) / 2.0
    try:
        return float(text)
    except ValueError:
        return None


def build_adience_items(root_dir: str, val_fold: int = 3, test_fold: int = 4,
                        min_age: float = None):
    """解析 Adience 的 5 折标注，返回 (训练条目, 验证条目, 测试条目, 缺失图片数)

    条目格式: (图片绝对路径, 年龄 float, 性别 int)
    性别按 UTK 约定映射（0=男、1=女）；性别未知或年龄无法解析的样本直接跳过，
    因为年龄回归和性别分类共用同一批样本，任一标签缺失都无法计算完整损失。
    min_age 不为 None 时过滤年龄小于 min_age 的样本。
    """
    if val_fold not in range(5) or test_fold not in range(5):
        raise ValueError(f"val_fold/test_fold 必须在 0~4 之间，收到: {val_fold}/{test_fold}")
    if val_fold == test_fold:
        raise ValueError("val_fold 与 test_fold 不能相同")
    aligned_dir = os.path.join(root_dir, "aligned")
    if not os.path.isdir(aligned_dir):
        raise FileNotFoundError(f"Adience aligned 目录不存在: {aligned_dir}")

    train_items, val_items, test_items = [], [], []
    missing = 0
    for fold_index in range(5):
        label_path = os.path.join(root_dir, f"fold_{fold_index}_data.txt")
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Adience 折文件不存在: {label_path}")
        with open(label_path, "r", encoding="utf-8", errors="ignore") as handle:
            lines = handle.read().splitlines()
        for line in lines[1:]:  # 第一行是表头
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            user_id, original_image, face_id, age_text, gender_text = parts[:5]
            gender = ADIENCE_GENDER_MAP.get(gender_text.strip().lower())
            if gender is None:  # 'u' 或空串：性别未知
                continue
            age = _parse_adience_age(age_text)
            if age is None:
                continue
            if min_age is not None and age < min_age:
                continue
            file_name = ADIENCE_FACE_NAME_TEMPLATE.format(
                face_id=face_id, original_image=original_image)
            image_path = os.path.join(aligned_dir, user_id, file_name)
            if not os.path.exists(image_path):
                missing += 1
                continue
            item = (image_path, age, gender)
            if fold_index == val_fold:
                val_items.append(item)
            elif fold_index == test_fold:
                test_items.append(item)
            else:
                train_items.append(item)
    return train_items, val_items, test_items, missing


class AdienceDataset(torch.utils.data.Dataset):
    """Adience 年龄/性别数据集（5 折：3 折训练 / 1 折验证 / 1 折测试）

    split="train" 使用除 val_fold/test_fold 外的 3 折，
    split="val" 使用 val_fold，split="test" 使用 test_fold。
    输出格式与 UTKFaceAlignedDataset 一致：(图片, 年龄[1], 性别[标量])，
    因此可以直接用 ConcatDataset 与 UTK 合并。
    """

    def __init__(self, root_dir, split="train", val_fold=3, test_fold=4,
                 transform=None, min_age=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 只能是 train / val / test，收到: {split}")
        self.root_dir = os.path.abspath(root_dir)
        self.split = split
        train_items, val_items, test_items, missing = build_adience_items(
            self.root_dir, val_fold=val_fold, test_fold=test_fold,
            min_age=min_age)
        self.items = {"train": train_items, "val": val_items, "test": test_items}[split]
        if missing:
            logging.warning("Adience 有 %d 条标注找不到对应图片，已跳过", missing)
        if not self.items:
            raise ValueError(f"Adience {split} 集为空: {self.root_dir}")
        self.transform = transform or transforms.Compose([
            transforms.Resize([112, 112]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        self._warned_corrupt = False

    def __getitem__(self, index: int):
        image_path, age, gender = self.items[index]
        try:
            image = Image.open(image_path).convert("RGB")
            image = self.transform(image)
        except Exception as error:  # 损坏或缺失文件
            if not self._warned_corrupt:
                self._warned_corrupt = True
                logging.warning("读取 Adience 图片失败，返回零图: %s (%s)", image_path, error)
            image = torch.zeros((3, 112, 112), dtype=torch.float32)
        return (image,
                torch.tensor([float(age)], dtype=torch.float32),
                torch.tensor(gender, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.items)


# AffectNetCustom 的 8 类索引 → RAF-DB 的 7 类索引。
# 该顺序已通过每类 25 张拼图目视核对：
#   0 Anger, 1 Disgust, 2 Fear, 3 Happiness, 4 Sadness, 5 Surprise, 6 Neutral, 7 Contempt
AFFECTNET_TO_RAF_LABEL = {
    0: 5,  # Anger     → RAF Anger
    1: 2,  # Disgust   → RAF Disgust
    2: 1,  # Fear      → RAF Fear
    3: 3,  # Happiness → RAF Happiness
    4: 4,  # Sadness   → RAF Sadness
    5: 0,  # Surprise  → RAF Surprise
    6: 6,  # Neutral   → RAF Neutral
}
# Contempt 在 RAF-DB 中没有对应类别，训练与验证都不使用
AFFECTNET_DROPPED_CLASSES = (7,)


class AffectNetDataset(torch.utils.data.Dataset):
    """AffectNet ImageFolder 数据集，8 类映射为 RAF 的 7 类

    目录结构: {root_dir}/{split}/{class_index}/*.jpg
    输出格式与 RAFCSVDataset 一致：(图片, 表情标签[0~6])。
    """

    def __init__(self, root_dir, split="train", transform=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 只能是 train/val/test，收到: {split}")
        self.root_dir = os.path.abspath(root_dir)
        self.split = split
        split_dir = os.path.join(self.root_dir, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"AffectNet 划分目录不存在: {split_dir}")

        self.items = []
        for class_name in sorted(os.listdir(split_dir)):
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            try:
                class_index = int(class_name)
            except ValueError:
                continue
            if class_index in AFFECTNET_DROPPED_CLASSES:
                continue
            raf_label = AFFECTNET_TO_RAF_LABEL.get(class_index)
            if raf_label is None:
                continue
            for entry in sorted(os.scandir(class_dir), key=lambda item: item.name):
                if entry.is_file() and entry.name.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((entry.path, raf_label))
        if not self.items:
            raise ValueError(f"AffectNet {split} 集为空: {split_dir}")

        self.transform = transform or transforms.Compose([
            transforms.Resize([112, 112]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        self._warned_corrupt = False

    def __getitem__(self, index: int):
        image_path, label = self.items[index]
        try:
            image = Image.open(image_path).convert("RGB")
            image = self.transform(image)
        except Exception as error:  # 损坏或缺失文件
            if not self._warned_corrupt:
                self._warned_corrupt = True
                logging.warning("读取 AffectNet 图片失败，返回零图: %s (%s)", image_path, error)
            image = torch.zeros((3, 112, 112), dtype=torch.float32)
        return image, torch.tensor(label, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.items)
