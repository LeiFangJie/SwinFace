
from .losses import AgeLoss
from .verification import FGNetVerification, CelebAVerification, RAFVerification, LAPVerification
from .task_name import ANALYSIS_TASKS

import torch
import numpy as np
import torch.distributed as dist
import os


from typing import Iterable
from functools import partial
from torchvision import transforms
from utils.utils_distributed_sampler import DistributedSampler
from utils.utils_distributed_sampler import get_dist_info, worker_init_fn

from .datasets import (AgeGenderDataset, CelebADataset, RAFDataset, FGnetDataset,
                       ExpressionDataset, LAPDataset, UTKFaceAlignedDataset, RAFCSVDataset)
from .samplers import SubsetRandomSampler
from dataset import MXFaceDataset, MS1MImageFolderDataset


def build_train_transform(config):
    """构建训练期数据增强（基于 torchvision，无 timm 依赖）"""
    image_size = getattr(config, "img_size", 112)
    color_jitter = getattr(config, "AUG_COLOR_JITTER", 0.2)
    operations = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    ]
    if color_jitter and color_jitter > 0:
        operations.append(transforms.ColorJitter(
            brightness=color_jitter, contrast=color_jitter,
            saturation=color_jitter, hue=0.05))
    operations.extend([
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    erase_prob = getattr(config, "AUG_REPROB", 0.0)
    if erase_prob and erase_prob > 0:
        operations.append(transforms.RandomErasing(p=erase_prob, value=0))
    return transforms.Compose(operations)


def _resolve_num_workers(config, key, default=0):
    """读取 DataLoader 子进程数，兼容缺少 num_workers 的旧配置文件"""
    return getattr(config, key, getattr(config, "num_workers", default))


def build_recognition_transform(config):
    """人脸识别训练增强（仅水平翻转 + 轻量色彩抖动，不做几何形变）"""
    image_size = getattr(config, "img_size", 112)
    color_jitter = getattr(config, "AUG_COLOR_JITTER", 0.15)
    operations = [transforms.RandomHorizontalFlip()]
    if color_jitter and color_jitter > 0:
        operations.append(transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.15))
    operations.extend([
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return transforms.Compose(operations)


def build_val_transform(config):
    """构建验证期预处理（仅缩放与标准化）"""
    image_size = getattr(config, "img_size", 112)
    return transforms.Compose([
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])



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

def get_edge_train_dataloader(data_choose, config, local_rank=0):
    """构建 4 任务训练 DataLoader

    data_choose: "recognition" / "utk_face" / "expression"
    """
    os.makedirs(config.cache_dir, exist_ok=True)
    if data_choose == "recognition":
        # 识别任务不做几何形变，避免破坏对齐人脸的类内紧致度
        transform = build_recognition_transform(config)
    else:
        transform = build_train_transform(config)
    if data_choose == "recognition":
        dataset = MS1MImageFolderDataset(
            root_dir=config.rec, split="train", seed=config.seed,
            cache_path=os.path.join(config.cache_dir, "ms1m_cache.pkl"),
            val_num_ids=config.val_num_ids, num_val_pairs=config.num_val_pairs,
            transform=transform)
        batch_size = config.recognition_bz
    elif data_choose == "utk_face":
        dataset = UTKFaceAlignedDataset(
            root_dir=config.utk_data, split="train", val_ratio=config.utk_val_ratio,
            seed=config.seed,
            cache_path=os.path.join(config.cache_dir, "utk_cache.pkl"),
            transform=transform)
        batch_size = config.age_gender_bz
    elif data_choose == "expression":
        dataset = RAFCSVDataset(config.raf_dir, split="train", transform=transform)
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
        dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=num_workers > 0)


def get_edge_val_dataloader(data_choose, config):
    """构建 4 任务验证 DataLoader（utk_face / expression）"""
    transform = build_val_transform(config)
    if data_choose == "utk_face":
        dataset = UTKFaceAlignedDataset(
            root_dir=config.utk_data, split="val", val_ratio=config.utk_val_ratio,
            seed=config.seed,
            cache_path=os.path.join(config.cache_dir, "utk_cache.pkl"),
            transform=transform)
    elif data_choose == "expression":
        dataset = RAFCSVDataset(config.raf_dir, split="test", transform=transform)
    else:
        raise ValueError(f"未知的验证数据集: {data_choose}")

    return torch.utils.data.DataLoader(
        dataset, batch_size=config.val_batch_size, shuffle=False, drop_last=False,
        num_workers=min(getattr(config, "num_workers", 0), 2), pin_memory=True)
