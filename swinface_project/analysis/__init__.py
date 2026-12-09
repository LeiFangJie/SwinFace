
from .losses import AgeLoss
from .verification import FGNetVerification, CelebAVerification, RAFVerification, LAPVerification
from .task_name import ANALYSIS_TASKS

import torch
import numpy as np
import os


from typing import Iterable
from torchvision import transforms
from torch.utils.data import WeightedRandomSampler
from utils.utils_distributed_sampler import DistributedSampler
from utils.utils_distributed_sampler import get_dist_info

from .datasets import (AgeGenderDataset, CelebADataset, RAFDataset, FGnetDataset,
                       ExpressionDataset, LAPDataset, UTKFaceAlignedDataset, RAFCSVDataset,
                       AdienceDataset, AffectNetDataset)
from .samplers import SubsetRandomSampler
from dataset import MXFaceDataset, MS1MImageFolderDataset


def _maybe_gray(operations, config):
    """按 config.input_grayscale 在预处理最前面插入灰度化

    Grayscale(num_output_channels=3) 走 PIL 的 convert("L")（ITU-R 601-2
    亮度公式 0.299R + 0.587G + 0.114B），随后复制成 3 通道，模型输入形状
    仍是 [N, 3, H, W]，ONNX/OVM 与部署侧不需要改结构。
    放在首位是为了让后续所有几何/亮度增强直接作用在灰度图上；灰度下
    saturation、hue 与 RandAugment 的 Color 恒为空操作，由
    _build_color_jitter / GrayscaleRandAugment 负责剔除。
    """
    if getattr(config, "input_grayscale", False):
        operations.insert(0, transforms.Grayscale(num_output_channels=3))
    return operations


def _build_color_jitter(config, brightness, contrast, saturation, hue=0.0):
    """构建色彩抖动

    灰度模式下 saturation/hue 是空操作（R=G=B 时调色、转色相都不改变像素），
    直接省略，只保留对灰度有效的 brightness/contrast。
    """
    if getattr(config, "input_grayscale", False):
        return transforms.ColorJitter(brightness=brightness, contrast=contrast)
    return transforms.ColorJitter(brightness=brightness, contrast=contrast,
                                  saturation=saturation, hue=hue)


class GrayscaleRandAugment(transforms.RandAugment):
    """灰度安全版 RandAugment

    候选池里 Color 对灰度图无效、Identity 本身不做任何变换，
    两者都会浪费算子名额，因此从候选池中移除。
    """

    def _augmentation_space(self, num_bins, image_size):
        space = super()._augmentation_space(num_bins, image_size)
        space.pop("Color", None)
        space.pop("Identity", None)
        return space


def _build_randaugment(config):
    """按配置构建 RandAugment；灰度模式使用 GrayscaleRandAugment"""
    rand_ops = getattr(config, "AUG_RANDAUGMENT_OPS", 0)
    if not rand_ops or rand_ops <= 0:
        return None
    augment_class = (GrayscaleRandAugment
                     if getattr(config, "input_grayscale", False)
                     else transforms.RandAugment)
    return augment_class(
        num_ops=int(rand_ops),
        magnitude=getattr(config, "AUG_RANDAUGMENT_MAGNITUDE", 9),
        num_magnitude_bins=getattr(config, "AUG_RANDAUGMENT_BINS", 11))


def build_train_transform(config):
    """构建训练期数据增强（基于 torchvision，无 timm 依赖）"""
    image_size = getattr(config, "img_size", 112)
    color_jitter = getattr(config, "AUG_COLOR_JITTER", 0.2)
    operations = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    ]
    if color_jitter and color_jitter > 0:
        operations.append(_build_color_jitter(
            config, color_jitter, color_jitter, color_jitter, hue=0.05))
    operations.append(transforms.Resize([image_size, image_size]))
    # RandAugment 作用在 PIL 图像上，必须放在 ToTensor 之前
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


def build_expression_transform(config, affine_degrees=0.0):
    """表情训练增强：对齐原版 SwinFace，默认不做随机仿射/裁剪

    原版使用 scale=(1.0, 1.0)、ratio=(1.0, 1.0)，即只缩放到 112；
    额外的几何形变会改变嘴角、眉毛等表情关键区域，因此默认关闭。
    AffectNet 的姿势/尺度变化更大，可传 affine_degrees=5 加轻度仿射。
    """
    image_size = getattr(config, "img_size", 112)
    color_jitter = getattr(config, "AUG_COLOR_JITTER", 0.4)
    operations = [
        transforms.Resize(
            [image_size, image_size],
            interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
    ]
    if affine_degrees and affine_degrees > 0:
        operations.append(transforms.RandomAffine(
            degrees=float(affine_degrees),
            translate=(0.02, 0.02), scale=(0.98, 1.02)))
    if color_jitter and color_jitter > 0:
        operations.append(_build_color_jitter(
            config, color_jitter, color_jitter, color_jitter, hue=0.05))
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


def _resolve_num_workers(config, key, default=0):
    """读取 DataLoader 子进程数，兼容缺少 num_workers 的旧配置文件"""
    return getattr(config, key, getattr(config, "num_workers", default))


def build_recognition_transform(config):
    """人脸识别训练增强（仅水平翻转 + 轻量色彩抖动，不做几何形变）"""
    image_size = getattr(config, "img_size", 112)
    color_jitter = getattr(config, "AUG_COLOR_JITTER", 0.15)
    operations = [transforms.RandomHorizontalFlip()]
    if color_jitter and color_jitter > 0:
        operations.append(_build_color_jitter(
            config, 0.15, 0.15, 0.15))
    operations.extend([
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return transforms.Compose(_maybe_gray(operations, config))


def build_val_transform(config):
    """构建验证期预处理（仅缩放与标准化；input_grayscale 时先转灰度）"""
    image_size = getattr(config, "img_size", 112)
    operations = [
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
    return transforms.Compose(_maybe_gray(operations, config))



def get_analysis_train_dataloader(data_choose, config, local_rank) -> Iterable:

    if data_choose == "recognition":
        batch_size = config.recognition_bz
        root_dir = config.rec
        dataset_train = MXFaceDataset(root_dir=root_dir, local_rank=local_rank)

    if data_choose == "age_gender":
        batch_size = config.age_gender_bz
        transform = build_train_transform(config)
        dataset_train = AgeGenderDataset(config=config, dataset=config.age_gender_data_list, transform=transform)

    elif data_choose == "CelebA":
        batch_size = config.CelebA_bz
        transform = build_train_transform(config)
        dataset_train = CelebADataset(config=config, choose="train", transform=transform)

    elif data_choose == "expression":
        batch_size = config.expression_bz
        transform = build_train_transform(config)
        dataset_train = ExpressionDataset(config=config, transform=transform)

    rank, world_size = get_dist_info()
    sampler_train = DistributedSampler(
            dataset_train, num_replicas=world_size, rank=rank, shuffle=True, seed=config.seed)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=batch_size,
        num_workers=_resolve_num_workers(config, "train_num_workers", 0),
        pin_memory=getattr(config, "train_pin_memory", True),
        drop_last=True,
    )
    return data_loader_train



def get_mixup_fn(config):
    """当前训练流程不使用 mixup/cutmix，保留接口以兼容原调用方"""
    return None


def get_analysis_val_dataloader(data_choose, config):

    if data_choose == "CelebA":
        dataset_val = CelebADataset(config=config, choose="test")
    elif data_choose == "LAP":
        dataset_val = LAPDataset(config=config, choose="test")
    elif data_choose == "FGNet":
        dataset_val = FGnetDataset(config=config, choose="all")
    elif data_choose == "RAF":
        dataset_val = RAFDataset(config=config, choose="test")

    rank, world_size = get_dist_info()
    indices = np.arange(rank, len(dataset_val), world_size)
    sampler_val = SubsetRandomSampler(indices)

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=config.val_batch_size,
        shuffle=False,
        num_workers=_resolve_num_workers(config, "val_num_workers", 0),
        pin_memory=getattr(config, "val_pin_memory", True),
        drop_last=False
    )

    return data_loader_val



# -----------------------------------------------------------------------------
# 边缘端 4 任务数据工厂（单卡，无分布式采样）
# -----------------------------------------------------------------------------

def _combine_datasets(datasets):
    """合并同一任务的多个数据集

    只有一个数据集时原样返回，保留其 transform 等属性；
    多个数据集时用 ConcatDataset 合并，采样比例按各自样本数分配。
    """
    datasets = [dataset for dataset in datasets if dataset is not None]
    if not datasets:
        raise ValueError("没有可用的数据集")
    if len(datasets) == 1:
        return datasets[0]
    return torch.utils.data.ConcatDataset(datasets)


def _build_edge_age_gender_datasets(config, split, transform):
    """构建年龄/性别任务的数据集列表（UTK 必选，Adience 可选）

    split: "train" / "val" / "test"
        UTK 使用按 (gender, age_bin) 的分层三方划分；
        Adience 使用 5 折中的 3 折训练、1 折验证、1 折测试。
    """
    filter_underage = getattr(config, "filter_underage", False)
    min_age = getattr(config, "min_age", 18) if filter_underage else None
    datasets = [UTKFaceAlignedDataset(
        root_dir=config.utk_data, split=split,
        val_ratio=getattr(config, "utk_val_ratio", 0.1),
        test_ratio=getattr(config, "utk_test_ratio", 0.1),
        seed=config.seed,
        cache_path=os.path.join(config.cache_dir, "utk_cache.pkl"),
        transform=transform,
        min_age=min_age)]
    adience_dir = getattr(config, "adience_dir", None)
    if adience_dir:
        datasets.append(AdienceDataset(
            adience_dir, split=split,
            val_fold=getattr(config, "adience_val_fold", 3),
            test_fold=getattr(config, "adience_test_fold", 4),
            transform=transform,
            min_age=min_age))
    return datasets


def _build_edge_expression_datasets(config, split, transform,
                                    affectnet_transform=None):
    """构建表情任务的数据集列表（RAF 必选，AffectNet 可选）

    split: "train" / "val" / "test"
        train/val 使用 RAF train 的分层划分；test 使用 RAF 官方 test。
        AffectNet 直接使用同名划分。
    affectnet_transform: 仅训练期使用；为 None 时与 RAF 共用 transform。
    """
    datasets = [RAFCSVDataset(
        config.raf_dir, split=split,
        val_ratio=getattr(config, "raf_val_ratio", 0.1),
        seed=config.seed,
        cache_path=os.path.join(config.cache_dir, "raf_split_cache.pkl"),
        transform=transform)]
    affectnet_dir = getattr(config, "affectnet_dir", None)
    if affectnet_dir:
        datasets.append(AffectNetDataset(
            affectnet_dir, split=split,
            transform=affectnet_transform or transform))
    return datasets


def _build_expression_sampler(datasets, config):
    """按 RAF 目标占比构建加权采样器

    datasets 的第一个元素固定为 RAF，后续为 AffectNet。
    `expression_raf_ratio=0.5` 表示每个 batch 期望一半来自 RAF；
    未配置或只有一个数据集时返回 None，保持原来的自然采样。
    """
    datasets = [dataset for dataset in datasets if dataset is not None]
    ratio = getattr(config, "expression_raf_ratio", None)
    if ratio is None or len(datasets) < 2:
        return None
    ratio = float(ratio)
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"expression_raf_ratio 必须在 0~1 之间，收到: {ratio}")
    sizes = [len(dataset) for dataset in datasets]
    total = sum(sizes)
    raf_size = sizes[0]
    other_size = total - raf_size
    weights = [ratio / raf_size] * raf_size
    if other_size > 0:
        weights.extend([(1.0 - ratio) / other_size] * other_size)
    return WeightedRandomSampler(weights, num_samples=total, replacement=True)


def get_edge_train_dataloader(data_choose, config):
    """构建 4 任务训练 DataLoader

    data_choose: "recognition" / "age_gender"（别名 "utk_face"）/ "expression"
    """
    os.makedirs(config.cache_dir, exist_ok=True)
    sampler = None
    if data_choose == "recognition":
        # 识别任务不做几何形变，避免破坏对齐人脸的类内紧致度
        transform = build_recognition_transform(config)
        dataset = MS1MImageFolderDataset(
            root_dir=config.rec, split="train", seed=config.seed,
            cache_path=os.path.join(config.cache_dir, "ms1m_cache.pkl"),
            val_num_ids=config.val_num_ids, num_val_pairs=config.num_val_pairs,
            test_num_ids=getattr(config, "test_num_ids", 1000),
            test_num_pairs=getattr(config, "test_num_pairs", 6000),
            max_images_per_id=getattr(config, "rec_max_images_per_id", None),
            transform=transform)
        batch_size = config.recognition_bz
    elif data_choose in ("age_gender", "utk_face"):
        transform = build_train_transform(config)
        dataset = _combine_datasets(
            _build_edge_age_gender_datasets(config, "train", transform))
        batch_size = config.age_gender_bz
    elif data_choose == "expression":
        # RAF 是对齐裁剪图，只用轻量增强；AffectNet 姿势/尺度变化更大，
        # 额外加轻度仿射，避免去掉几何增强后 AffectNet 掉点。
        raf_transform = build_expression_transform(config)
        affectnet_transform = build_expression_transform(
            config,
            affine_degrees=getattr(config,
                                   "expression_affectnet_affine_degrees", 5.0))
        expression_datasets = _build_edge_expression_datasets(
            config, "train", raf_transform,
            affectnet_transform=affectnet_transform)
        dataset = _combine_datasets(expression_datasets)
        sampler = _build_expression_sampler(expression_datasets, config)
        batch_size = config.expression_bz
    else:
        raise ValueError(f"未知的训练数据集: {data_choose}")

    # Windows 下 spawn 子进程会复制整个数据集；识别集包含数百万路径，
    # 必须在主进程加载，小数据集才启用子进程并行
    if data_choose == "recognition":
        num_workers = getattr(config, "recognition_num_workers", 0)
    else:
        num_workers = getattr(config, "num_workers", 0)

    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size,
        sampler=sampler, shuffle=sampler is None, drop_last=True,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=num_workers > 0)


def get_edge_val_dataloader(data_choose, config, split="val"):
    """构建 4 任务验证 / 最终测试 DataLoader

    data_choose: "age_gender"（别名 "utk_face"）/ "expression"
    split: "val" 用于训练期选型，"test" 用于 --eval-only 的最终一次性评估。
    """
    if split not in ("val", "test"):
        raise ValueError(f"split 只能是 val 或 test，收到: {split}")
    transform = build_val_transform(config)
    dataset_sizes = None
    if data_choose in ("age_gender", "utk_face"):
        dataset = _combine_datasets(
            _build_edge_age_gender_datasets(config, split, transform))
    elif data_choose == "expression":
        expression_datasets = _build_edge_expression_datasets(
            config, split, transform)
        dataset = _combine_datasets(expression_datasets)
        # 记录各子数据集样本数（RAF 在前、AffectNet 在后），
        # 供 evaluate_raf 按数据集等权计算表情指标。
        dataset_sizes = [len(item) for item in expression_datasets
                         if item is not None]
    else:
        raise ValueError(f"未知的验证数据集: {data_choose}")

    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=config.val_batch_size, shuffle=False, drop_last=False,
        num_workers=min(getattr(config, "num_workers", 0), 2), pin_memory=True)
    if dataset_sizes is not None:
        data_loader.dataset_sizes = dataset_sizes
    return data_loader
