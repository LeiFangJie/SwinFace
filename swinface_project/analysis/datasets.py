import torch.utils.data as data
import torch
import numpy as np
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

UTK_SPLIT_VERSION = 1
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


def build_utk_split(root_dir: str, val_ratio: float = 0.1, seed: int = 2048,
                    cache_path: str = None, force: bool = False) -> dict:
    """构建（或加载）UTK-Face 的按 (gender, age_bin) 分层划分

    每 10 岁一个年龄桶，每个桶内随机抽取 val_ratio 比例进入验证集
    （至少 1 张）。划分结果落盘缓存，保证跨次运行一致。
    """
    root_abs = os.path.abspath(root_dir)
    if cache_path is not None and not force and os.path.exists(cache_path):
        with open(cache_path, "rb") as handle:
            cached = pickle.load(handle)
        if (cached.get("version") == UTK_SPLIT_VERSION and cached.get("root") == root_abs
                and cached.get("val_ratio") == val_ratio and cached.get("seed") == seed):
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
            bucket_key = (gender, min(age // 10, 11))
            relative_path = os.path.relpath(os.path.join(current_root, file_name), root_abs)
            buckets.setdefault(bucket_key, []).append((relative_path, age, gender))

    rng = random.Random(seed)
    train_items, val_items = [], []
    for bucket_key in sorted(buckets.keys()):
        items = buckets[bucket_key]
        rng.shuffle(items)
        val_count = max(1, int(len(items) * val_ratio)) if items else 0
        val_count = min(val_count, len(items))
        val_items.extend(items[:val_count])
        train_items.extend(items[val_count:])

    train_items.sort(key=lambda item: item[0])
    val_items.sort(key=lambda item: item[0])
    split = {
        "version": UTK_SPLIT_VERSION,
        "root": root_abs,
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


class UTKFaceAlignedDataset(torch.utils.data.Dataset):
    """UTK-Face 已对齐 112x112 数据集（年龄回归 + 性别分类）"""

    def __init__(self, root_dir, split="train", val_ratio=0.1, seed=2048,
                 cache_path=None, transform=None):
        if split not in ("train", "val"):
            raise ValueError(f"split 只能是 train 或 val，收到: {split}")
        self.root_dir = os.path.abspath(root_dir)
        self.split = split
        self.split_info = build_utk_split(self.root_dir, val_ratio=val_ratio,
                                          seed=seed, cache_path=cache_path)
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


class RAFCSVDataset(torch.utils.data.Dataset):
    """RAF-DB 数据集（读取官方 CSV 划分，标签 1~7 映射为 0~6）"""

    def __init__(self, raf_dir, split="train", transform=None):
        if split not in ("train", "test"):
            raise ValueError(f"split 只能是 train 或 test，收到: {split}")
        self.raf_dir = os.path.abspath(raf_dir)
        self.split = split
        csv_path = os.path.join(self.raf_dir, f"{split}_labels.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"RAF 标签文件不存在: {csv_path}")
        self.items = []
        with open(csv_path, "r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                label = int(row["label"]) - 1
                image_path = os.path.join(self.raf_dir, "DATASET", split,
                                          str(label + 1), row["image"])
                self.items.append((image_path, label))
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
