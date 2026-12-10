"""边缘端 4 任务 DataLoader 工厂（MS1MV2 + UTK-Face + RAF-DB，移除 Adience/AffectNet）"""

import os

import torch
from torchvision import transforms

from dataset import MS1MImageFolderDataset
from .datasets import RAFCSVDataset, UTKFaceBinaryDataset


def _maybe_gray(operations, config):
    """按 config.input_grayscale 在预处理最前面插入灰度化（复制 3 通道）"""
    if getattr(config, "input_grayscale", False):
        operations.insert(0, transforms.Grayscale(num_output_channels=3))
    return operations


def _build_color_jitter(config, brightness, contrast, saturation, hue=0.0):
    """灰度模式下仅保留对亮度/对比度有效的抖动"""
    if getattr(config, "input_grayscale", False):
        return transforms.ColorJitter(brightness=brightness, contrast=contrast)
    return transforms.ColorJitter(
        brightness=brightness, contrast=contrast, saturation=saturation, hue=hue
    )


class GrayscaleRandAugment(transforms.RandAugment):
    """灰度安全版 RandAugment，剔除对灰度无效的 Color 与空操作 Identity"""

    def _augmentation_space(self, num_bins, image_size):
        space = super()._augmentation_space(num_bins, image_size)
        space.pop("Color", None)
        space.pop("Identity", None)
        return space


def _build_randaugment(config):
    """按配置构建 RandAugment"""
    rand_ops = getattr(config, "AUG_RANDAUGMENT_OPS", 0)
    if not rand_ops or rand_ops <= 0:
        return None
    augment_class = (
        GrayscaleRandAugment
        if getattr(config, "input_grayscale", False)
        else transforms.RandAugment
    )
    return augment_class(
        num_ops=int(rand_ops),
        magnitude=getattr(config, "AUG_RANDAUGMENT_MAGNITUDE", 9),
        num_magnitude_bins=getattr(config, "AUG_RANDAUGMENT_BINS", 11),
    )


def build_train_transform(config):
    """构建年龄/性别训练增强"""
    image_size = getattr(config, "img_size", 112)
    color_jitter = getattr(config, "AUG_COLOR_JITTER", 0.2)
    operations = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    ]
    if color_jitter and color_jitter > 0:
        operations.append(
            _build_color_jitter(config, color_jitter, color_jitter, color_jitter, hue=0.05)
        )
    operations.append(transforms.Resize([image_size, image_size]))
    rand_augment = _build_randaugment(config)
    if rand_augment is not None:
        operations.append(rand_augment)
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    erase_prob = getattr(config, "AUG_REPROB", 0.0)
    if erase_prob and erase_prob > 0:
        operations.append(transforms.RandomErasing(p=erase_prob, value=0))
    return transforms.Compose(_maybe_gray(operations, config))


def build_expression_transform(config):
    """RAF-DB 表情训练增强（仅缩放 + 水平翻转 + 色彩/RandAugment + 擦除，不做几何形变）"""
    image_size = getattr(config, "img_size", 112)
    color_jitter = getattr(config, "AUG_COLOR_JITTER", 0.4)
    operations = [
        transforms.Resize(
            [image_size, image_size],
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(),
    ]
    if color_jitter and color_jitter > 0:
        operations.append(
            _build_color_jitter(config, color_jitter, color_jitter, color_jitter, hue=0.05)
        )
    rand_augment = _build_randaugment(config)
    if rand_augment is not None:
        operations.append(rand_augment)
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    erase_prob = getattr(config, "AUG_REPROB", 0.0)
    if erase_prob and erase_prob > 0:
        operations.append(transforms.RandomErasing(p=erase_prob, value=0))
    return transforms.Compose(_maybe_gray(operations, config))


def build_recognition_transform(config):
    """人脸识别训练增强（水平翻转 + 轻量色彩抖动，不做几何形变）"""
    image_size = getattr(config, "img_size", 112)
    color_jitter = getattr(config, "AUG_COLOR_JITTER", 0.15)
    operations = [transforms.RandomHorizontalFlip()]
    if color_jitter and color_jitter > 0:
        operations.append(_build_color_jitter(config, 0.15, 0.15, 0.15))
    operations.extend([
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return transforms.Compose(_maybe_gray(operations, config))


def build_val_transform(config):
    """验证/测试期预处理（缩放 + 标准化；input_grayscale 时先转灰度）"""
    image_size = getattr(config, "img_size", 112)
    operations = [
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
    return transforms.Compose(_maybe_gray(operations, config))


def _resolve_min_age(config):
    """读取未成年人过滤配置"""
    if getattr(config, "filter_underage", False):
        return getattr(config, "min_age", 18)
    return None


def _build_utk_dataset(config, split: str, transform):
    return UTKFaceBinaryDataset(
        root_dir=config.utk_data,
        split=split,
        val_ratio=getattr(config, "utk_val_ratio", 0.1),
        test_ratio=getattr(config, "utk_test_ratio", 0.1),
        seed=config.seed,
        cache_path=os.path.join(config.cache_dir, "utk_cache.pkl"),
        transform=transform,
        min_age=_resolve_min_age(config),
        label_file=getattr(config, "utk_label_file", None),
    )


def _build_raf_dataset(config, split: str, transform):
    return RAFCSVDataset(
        config.raf_dir,
        split=split,
        val_ratio=getattr(config, "raf_val_ratio", 0.1),
        seed=config.seed,
        cache_path=os.path.join(config.cache_dir, "raf_split_cache.pkl"),
        transform=transform,
    )


def get_edge_train_dataloader(data_choose: str, config):
    """构建边缘端训练 DataLoader（recognition / age_gender / expression）"""
    os.makedirs(config.cache_dir, exist_ok=True)
    if data_choose == "recognition":
        transform = build_recognition_transform(config)
        dataset = MS1MImageFolderDataset(
            root_dir=config.rec,
            split="train",
            seed=config.seed,
            cache_path=os.path.join(config.cache_dir, "ms1m_cache.pkl"),
            val_num_ids=config.val_num_ids,
            num_val_pairs=config.num_val_pairs,
            test_num_ids=getattr(config, "test_num_ids", 1000),
            test_num_pairs=getattr(config, "test_num_pairs", 6000),
            max_images_per_id=getattr(config, "rec_max_images_per_id", None),
            transform=transform,
        )
        batch_size = config.recognition_bz
        num_workers = getattr(config, "recognition_num_workers", 0)
    elif data_choose in ("age_gender", "utk_face"):
        transform = build_train_transform(config)
        dataset = _build_utk_dataset(config, "train", transform)
        batch_size = config.age_gender_bz
        num_workers = getattr(config, "num_workers", 0)
    elif data_choose == "expression":
        transform = build_expression_transform(config)
        dataset = _build_raf_dataset(config, "train", transform)
        batch_size = config.expression_bz
        num_workers = getattr(config, "num_workers", 0)
    else:
        raise ValueError(f"未知的训练数据集: {data_choose}")

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def get_edge_val_dataloader(data_choose: str, config, split: str = "val"):
    """构建边缘端验证/测试 DataLoader（age_gender / expression）"""
    if split not in ("val", "test"):
        raise ValueError(f"split 只能是 val 或 test，收到: {split}")
    transform = build_val_transform(config)
    if data_choose in ("age_gender", "utk_face"):
        dataset = _build_utk_dataset(config, split, transform)
    elif data_choose == "expression":
        dataset = _build_raf_dataset(config, split, transform)
    else:
        raise ValueError(f"未知的验证数据集: {data_choose}")

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=config.val_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=min(getattr(config, "num_workers", 0), 2),
        pin_memory=True,
    )
