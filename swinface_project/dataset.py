import numbers
import os
import pickle
import queue as Queue
import random
import threading
from typing import Iterable

import numpy as np
import torch
from functools import partial
from PIL import Image
from torch import distributed
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from utils.utils_distributed_sampler import DistributedSampler
from utils.utils_distributed_sampler import get_dist_info, worker_init_fn

try:
    import mxnet as mx
except ImportError:  # 未安装 mxnet 时仅影响 .rec/.idx 数据管线
    mx = None


def get_dataloader(
    root_dir,
    local_rank,
    batch_size,
    dali = False,
    seed = 2048,
    num_workers = 2,
    ) -> Iterable:

    rec = os.path.join(root_dir, 'train.rec')
    idx = os.path.join(root_dir, 'train.idx')
    train_set = None

    # Synthetic
    if root_dir == "synthetic":
        train_set = SyntheticDataset()

    # Mxnet RecordIO
    elif os.path.exists(rec) and os.path.exists(idx):
        train_set = MXFaceDataset(root_dir=root_dir, local_rank=local_rank)

    # Image Folder
    else:
        transform = transforms.Compose([
             transforms.RandomHorizontalFlip(),
             transforms.ToTensor(),
             transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
             ])
        train_set = ImageFolder(root_dir, transform)

    # DALI
    if dali:
        return dali_data_iter(
            batch_size=batch_size, rec_file=rec, idx_file=idx,
            num_threads=2, local_rank=local_rank)

    rank, world_size = get_dist_info()
    train_sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)

    if seed is None:
        init_fn = None
    else:
        init_fn = partial(worker_init_fn, num_workers=num_workers, rank=rank, seed=seed)
    

    train_loader = DataLoaderX(
        local_rank=local_rank,
        dataset=train_set,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=init_fn,
    )

    return train_loader

class BackgroundGenerator(threading.Thread):
    def __init__(self, generator, local_rank, max_prefetch=6):
        super(BackgroundGenerator, self).__init__()
        self.queue = Queue.Queue(max_prefetch)
        self.generator = generator
        self.local_rank = local_rank
        self.daemon = True
        self.start()

    def run(self):
        torch.cuda.set_device(self.local_rank)
        for item in self.generator:
            self.queue.put(item)
        self.queue.put(None)

    def next(self):
        next_item = self.queue.get()
        if next_item is None:
            raise StopIteration
        return next_item

    def __next__(self):
        return self.next()

    def __iter__(self):
        return self


class DataLoaderX(DataLoader):

    def __init__(self, local_rank, **kwargs):
        super(DataLoaderX, self).__init__(**kwargs)
        self.stream = torch.cuda.Stream(local_rank)
        self.local_rank = local_rank

    def __iter__(self):
        self.iter = super(DataLoaderX, self).__iter__()
        self.iter = BackgroundGenerator(self.iter, self.local_rank)
        self.preload()
        return self

    def preload(self):
        self.batch = next(self.iter, None)
        if self.batch is None:
            return None
        with torch.cuda.stream(self.stream):
            for k in range(len(self.batch)):
                self.batch[k] = self.batch[k].to(device=self.local_rank, non_blocking=True)

    def __next__(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.batch
        if batch is None:
            raise StopIteration
        self.preload()
        return batch


class MXFaceDataset(Dataset):
    def __init__(self, root_dir, local_rank):
        super(MXFaceDataset, self).__init__()
        if mx is None:
            raise RuntimeError("MXFaceDataset 需要 mxnet，请安装 mxnet 或改用 ImageFolder 数据集")
        self.transform = transforms.Compose(
            [transforms.ToPILImage(),
             transforms.RandomHorizontalFlip(),
             #transforms.GaussianBlur(51),
             transforms.ToTensor(),
             transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
             ])
        self.root_dir = root_dir
        self.local_rank = local_rank
        
        path_imgrec = os.path.join(root_dir, 'train.rec')
        path_imgidx = os.path.join(root_dir, 'train.idx')
        self.imgrec = mx.recordio.MXIndexedRecordIO(path_imgidx, path_imgrec, 'r')
        s = self.imgrec.read_idx(0)
        header, _ = mx.recordio.unpack(s)
        if header.flag > 0:
            self.header0 = (int(header.label[0]), int(header.label[1]))
            self.imgidx = np.array(range(1, int(header.label[0])))
        else:
            self.imgidx = np.array(list(self.imgrec.keys))

    def __getitem__(self, index):
        idx = self.imgidx[index]
        s = self.imgrec.read_idx(idx)
        header, img = mx.recordio.unpack(s)
        label = header.label
        if not isinstance(label, numbers.Number):
            label = label[0]
        label = torch.tensor(label, dtype=torch.long)
        sample = mx.image.imdecode(img).asnumpy()
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, label

    def __len__(self):
        return len(self.imgidx)


class SyntheticDataset(Dataset):
    def __init__(self):
        super(SyntheticDataset, self).__init__()
        img = np.random.randint(0, 255, size=(112, 112, 3), dtype=np.int32)
        img = np.transpose(img, (2, 0, 1))
        img = torch.from_numpy(img).squeeze(0).float()
        img = ((img / 255) - 0.5) / 0.5
        self.img = img
        self.label = 1

    def __getitem__(self, index):
        return self.img, self.label

    def __len__(self):
        return 1000000


def dali_data_iter(
    batch_size: int, rec_file: str, idx_file: str, num_threads: int,
    initial_fill=32768, random_shuffle=True,
    prefetch_queue_depth=1, local_rank=0, name="reader",
    mean=(127.5, 127.5, 127.5), 
    std=(127.5, 127.5, 127.5)):
    """
    Parameters:
    ----------
    initial_fill: int
        Size of the buffer that is used for shuffling. If random_shuffle is False, this parameter is ignored.

    """
    rank: int = distributed.get_rank()
    world_size: int = distributed.get_world_size()
    import nvidia.dali.fn as fn
    import nvidia.dali.types as types
    from nvidia.dali.pipeline import Pipeline
    from nvidia.dali.plugin.pytorch import DALIClassificationIterator

    pipe = Pipeline(
        batch_size=batch_size, num_threads=num_threads,
        device_id=local_rank, prefetch_queue_depth=prefetch_queue_depth, )
    condition_flip = fn.random.coin_flip(probability=0.5)
    with pipe:
        jpegs, labels = fn.readers.mxnet(
            path=rec_file, index_path=idx_file, initial_fill=initial_fill, 
            num_shards=world_size, shard_id=rank,
            random_shuffle=random_shuffle, pad_last_batch=False, name=name)
        images = fn.decoders.image(jpegs, device="mixed", output_type=types.RGB)
        images = fn.crop_mirror_normalize(
            images, dtype=types.FLOAT, mean=mean, std=std, mirror=condition_flip)
        pipe.set_outputs(images, labels)
    pipe.build()
    return DALIWarper(DALIClassificationIterator(pipelines=[pipe], reader_name=name, ))


@torch.no_grad()
class DALIWarper(object):
    def __init__(self, dali_iter):
        self.iter = dali_iter

    def __next__(self):
        data_dict = self.iter.__next__()[0]
        tensor_data = data_dict['data'].cuda()
        tensor_label: torch.Tensor = data_dict['label'].cuda().long()
        tensor_label.squeeze_()
        return tensor_data, tensor_label

    def __iter__(self):
        return self

    def reset(self):
        self.iter.reset()


# -----------------------------------------------------------------------------
# MS1MV2 ImageFolder 数据管线（无 mxnet 依赖，身份互斥划分 + 索引缓存）
# -----------------------------------------------------------------------------

MS1M_INDEX_VERSION = 2
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _scan_image_folder(root_dir: str):
    """扫描 ImageFolder 目录，返回按目录名排序的 [(目录名, [文件名...]), ...]

    只收集常见图片后缀；空目录仍然保留（由调用方过滤）。
    """
    entries = []
    with os.scandir(root_dir) as iterator:
        for class_entry in iterator:
            if not class_entry.is_dir():
                continue
            file_names = []
            with os.scandir(class_entry.path) as file_iterator:
                for file_entry in file_iterator:
                    if file_entry.is_file() and file_entry.name.lower().endswith(IMAGE_EXTENSIONS):
                        file_names.append(file_entry.name)
            file_names.sort()
            entries.append((class_entry.name, file_names))
    entries.sort(key=lambda item: item[0])
    return entries


def _make_recognition_pairs(ids, files, pair_count, rng):
    """在给定身份池内生成 1:1 验证/测试对（一半正样本、一半负样本）"""
    positive_count = pair_count // 2
    negative_count = pair_count - positive_count
    pairs = []
    if not ids:
        return pairs
    for _ in range(positive_count):
        identity = rng.choice(ids)
        first, second = rng.sample(files[identity], 2)
        pairs.append((os.path.join(identity, first), os.path.join(identity, second), True))
    if len(ids) >= 2:
        for _ in range(negative_count):
            id_a, id_b = rng.sample(ids, 2)
            file_a = rng.choice(files[id_a])
            file_b = rng.choice(files[id_b])
            pairs.append((os.path.join(id_a, file_a), os.path.join(id_b, file_b), False))
    rng.shuffle(pairs)
    return pairs


def build_ms1m_index(root_dir: str, seed: int = 2048, cache_path: str = None,
                     val_num_ids: int = 1000, num_val_pairs: int = 6000,
                     test_num_ids: int = 1000, test_num_pairs: int = 6000,
                     force: bool = False) -> dict:
    """构建（或从缓存加载）MS1MV2 索引

    训练/验证/测试按身份目录严格互斥划分：
        - val_num_ids 个身份 → 选型验证集
        - test_num_ids 个身份 → 最终测试集
        - 其余身份 → 训练集
    val/test 对只在各自身份池内生成，杜绝身份泄露。

    参数:
        root_dir: MS1MV2 根目录（每个子目录是一个身份）
        seed: 划分与验证对生成的随机种子
        cache_path: 缓存文件路径；None 表示不读写缓存
        val_num_ids: 验证身份数量
        num_val_pairs: 验证对总数（一半正样本、一半负样本）
        test_num_ids: 测试身份数量
        test_num_pairs: 测试对总数
        force: 为 True 时忽略已有缓存强制重建
    """
    root_abs = os.path.abspath(root_dir)
    if cache_path is not None and not force and os.path.exists(cache_path):
        with open(cache_path, "rb") as handle:
            cached = pickle.load(handle)
        if (cached.get("version") == MS1M_INDEX_VERSION and cached.get("root") == root_abs
                and cached.get("seed") == seed and cached.get("val_num_ids") == val_num_ids
                and cached.get("num_val_pairs") == num_val_pairs
                and cached.get("test_num_ids") == test_num_ids
                and cached.get("num_test_pairs") == test_num_pairs):
            return cached

    entries = _scan_image_folder(root_abs)
    entries = [(name, files) for name, files in entries if len(files) > 0]
    if not entries:
        raise ValueError(f"MS1MV2 目录为空或不存在有效图片: {root_abs}")

    file_map = {name: files for name, files in entries}
    # 只有至少含 2 张图的身份才能构造正样本对
    eligible_ids = [name for name, files in entries if len(files) >= 2]
    rng_split = random.Random(seed)
    rng_split.shuffle(eligible_ids)

    val_count = max(0, min(val_num_ids, len(eligible_ids)))
    val_ids = eligible_ids[:val_count]
    remaining_ids = eligible_ids[val_count:]
    test_count = max(0, min(test_num_ids, len(remaining_ids)))
    test_ids = remaining_ids[:test_count]
    held_out = set(val_ids) | set(test_ids)

    train_class_dirs = [name for name, _ in entries if name not in held_out]
    train_files = {name: file_map[name] for name in train_class_dirs}
    val_files = {name: file_map[name] for name in val_ids}
    test_files = {name: file_map[name] for name in test_ids}

    val_pairs = _make_recognition_pairs(val_ids, val_files, num_val_pairs,
                                        random.Random(seed + 1))
    test_pairs = _make_recognition_pairs(test_ids, test_files, test_num_pairs,
                                         random.Random(seed + 2))

    index = {
        "version": MS1M_INDEX_VERSION,
        "root": root_abs,
        "seed": seed,
        "val_num_ids": val_num_ids,
        "num_val_pairs": num_val_pairs,
        "test_num_ids": test_num_ids,
        "num_test_pairs": test_num_pairs,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "train_class_dirs": train_class_dirs,
        "train_files": train_files,
        "val_files": val_files,
        "test_files": test_files,
        "pairs": val_pairs,
        "test_pairs": test_pairs,
    }
    if cache_path is not None:
        cache_dir = os.path.dirname(os.path.abspath(cache_path))
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_path, "wb") as handle:
            pickle.dump(index, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return index


class MS1MImageFolderDataset(Dataset):
    """MS1MV2 ImageFolder 数据集（训练集或身份互斥的验证集）"""

    def __init__(self, root_dir, split: str = "train", seed: int = 2048,
                 cache_path: str = None, val_num_ids: int = 1000,
                 num_val_pairs: int = 6000, max_images_per_id: int = None,
                 test_num_ids: int = 1000, test_num_pairs: int = 6000,
                 transform=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 只能是 train / val / test，收到: {split}")
        self.root_dir = os.path.abspath(root_dir)
        self.split = split
        self.seed = seed
        # None 表示使用全部图片；整数表示每个身份最多随机保留该数量
        self.max_images_per_id = max_images_per_id
        self.index = build_ms1m_index(
            self.root_dir, seed=seed, cache_path=cache_path,
            val_num_ids=val_num_ids, num_val_pairs=num_val_pairs,
            test_num_ids=test_num_ids, test_num_pairs=test_num_pairs)
        if transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize([112, 112]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        self._build_samples()
        # 训练/验证切分已展开为路径列表，释放原始索引字典以降低内存占用
        self.index = None
        self._warned_corrupt = False

    def _build_samples(self) -> None:
        """展开路径与标签，避免每次取样本时重复拼接"""
        self.paths = []
        self.labels = []
        if self.split == "train":
            self.class_dirs = list(self.index["train_class_dirs"])
            for label, class_dir in enumerate(self.class_dirs):
                file_names = self.index["train_files"][class_dir]
                if (self.max_images_per_id is not None
                        and len(file_names) > self.max_images_per_id):
                    # 按身份抽样：用身份序号做随机种子，保证每次运行抽到同一批图
                    rng = random.Random(self.seed + label)
                    file_names = rng.sample(list(file_names), self.max_images_per_id)
                for file_name in file_names:
                    self.paths.append(os.path.join(self.root_dir, class_dir, file_name))
                    self.labels.append(label)
            self.num_classes = len(self.class_dirs)
        else:
            id_key = "val_ids" if self.split == "val" else "test_ids"
            file_key = "val_files" if self.split == "val" else "test_files"
            self.class_dirs = list(self.index[id_key])
            for label, class_dir in enumerate(self.class_dirs):
                for file_name in self.index[file_key][class_dir]:
                    self.paths.append(os.path.join(self.root_dir, class_dir, file_name))
                    self.labels.append(label)
            self.num_classes = len(self.class_dirs)
        self.num_images = len(self.paths)

    def _load_image(self, index: int):
        """加载图片，返回 (图片张量, 实际读取的样本索引)

        遇到损坏文件向后重试；全部失败时返回零张量，索引保持原样。
        调用方必须使用返回索引对应的标签，避免图片与标签错位。
        """
        for offset in range(6):
            current = (index + offset) % len(self.paths)
            try:
                image = Image.open(self.paths[current]).convert("RGB")
                return self.transform(image), current
            except Exception as error:  # 损坏/缺失文件
                if not self._warned_corrupt:
                    self._warned_corrupt = True
                    import logging
                    logging.warning("读取图片失败，已跳过: %s (%s)", self.paths[current], error)
        return torch.zeros((3, 112, 112), dtype=torch.float32), index

    def __getitem__(self, index: int):
        image, current = self._load_image(index)
        return image, self.labels[current]

    def __len__(self) -> int:
        return len(self.paths)
