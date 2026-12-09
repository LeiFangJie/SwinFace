"""4 任务 DataLoader 工厂测试：三路训练集与两路验证集的形状与标签范围"""

import os
import sys
import tempfile
import shutil
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from PIL import Image
from easydict import EasyDict as edict
from analysis import (get_edge_train_dataloader, get_edge_val_dataloader,
                      _build_expression_sampler)


def make_img(path, size=(112, 112)):
    """生成占位图片并自动创建父目录"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, (5, 6, 7)).save(path)


def main():
    root = tempfile.mkdtemp()
    try:
        rec = os.path.join(root, "rec")
        for class_id in ["0", "1", "2"]:
            for k in range(3):
                make_img(os.path.join(rec, class_id, f"{k}.jpg"))

        utk = os.path.join(root, "utk")
        samples = [(5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
                   (15, 1), (16, 1), (17, 1), (18, 1), (19, 1),
                   (25, 0), (26, 0), (27, 0), (28, 0), (29, 0),
                   (35, 1), (36, 1), (37, 1), (38, 1), (39, 1)]
        for i, (age, gender) in enumerate(samples):
            make_img(os.path.join(utk, "part1", f"{age}_{gender}_0_{i}.jpg"))

        raf = os.path.join(root, "raf")
        os.makedirs(raf, exist_ok=True)
        for split in ["train", "test"]:
            count = 10 if split == "train" else 1
            with open(os.path.join(raf, f"{split}_labels.csv"), "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["image", "label"])
                for label in [1, 7]:
                    for k in range(count):
                        file_name = f"{split}_{label}_{k:04d}_aligned.jpg"
                        make_img(os.path.join(raf, "DATASET", split, str(label), file_name),
                                 (100, 100))
                        writer.writerow([file_name, label])

        cfg = edict(rec=rec, utk_data=utk, raf_dir=raf, img_size=112,
                    recognition_bz=2, age_gender_bz=2, expression_bz=2,
                    val_batch_size=4, num_workers=0, seed=2048,
                    cache_dir=os.path.join(root, "cache"),
                    val_num_ids=1, num_val_pairs=2,
                    test_num_ids=1, test_num_pairs=2,
                    utk_val_ratio=0.2, utk_test_ratio=0.2,
                    AUG_REPROB=0.0, AUG_RANDAUGMENT_OPS=2)

        dl_rec = get_edge_train_dataloader("recognition", cfg)
        images, labels = next(iter(dl_rec))
        assert tuple(images.shape) == (2, 3, 112, 112), images.shape
        assert labels.dtype == torch.int64

        dl_utk = get_edge_train_dataloader("utk_face", cfg)
        images, ages, genders = next(iter(dl_utk))
        assert tuple(images.shape) == (2, 3, 112, 112)
        assert tuple(ages.shape) == (2, 1) and ages.dtype == torch.float32
        assert genders.dtype == torch.int64

        dl_raf = get_edge_train_dataloader("expression", cfg)
        images, labels = next(iter(dl_raf))
        assert tuple(images.shape) == (2, 3, 112, 112) and int(labels.max()) <= 6

        val_images, val_ages, val_genders = next(iter(get_edge_val_dataloader("utk_face", cfg)))
        assert val_images.shape[1:] == (3, 112, 112)
        assert val_ages.shape[1] == 1

        test_images, test_ages, test_genders = next(
            iter(get_edge_val_dataloader("utk_face", cfg, split="test")))
        assert test_images.shape[1:] == (3, 112, 112)
        assert test_ages.shape[1] == 1

        val_images, val_labels = next(iter(get_edge_val_dataloader("expression", cfg)))
        assert val_images.shape[1:] == (3, 112, 112) and int(val_labels.max()) <= 6

        # 最终测试划分（RAF test）也必须可用且标签落在 0~6
        test_images, test_labels = next(
            iter(get_edge_val_dataloader("expression", cfg, split="test")))
        assert test_images.shape[1:] == (3, 112, 112) and int(test_labels.max()) <= 6

        # 识别任务不得使用强几何形变（spec 5.1），UTK 仍使用
        rec_ops = [type(op).__name__ for op in dl_rec.dataset.transform.transforms]
        utk_ops = [type(op).__name__ for op in dl_utk.dataset.transform.transforms]
        assert "RandomHorizontalFlip" in rec_ops
        assert "RandomAffine" not in rec_ops, rec_ops
        assert "RandomAffine" in utk_ops, utk_ops

        # 表情增强对齐原版：保留 RandAugment，不做 RandomAffine
        expr_ops = [type(op).__name__ for op in dl_raf.dataset.transform.transforms]
        assert "RandomAffine" not in expr_ops, expr_ops
        assert "RandAugment" in expr_ops, expr_ops

        # 50:50 加权采样：100/900 两个合成数据集，期望各占一半
        raf_ds = torch.utils.data.TensorDataset(torch.zeros(100, 1))
        aff_ds = torch.utils.data.TensorDataset(torch.zeros(900, 1))
        sampler = _build_expression_sampler(
            [raf_ds, aff_ds], edict(expression_raf_ratio=0.5))
        indices = list(iter(sampler))
        raf_fraction = sum(index < 100 for index in indices) / len(indices)
        assert 0.42 <= raf_fraction <= 0.58, raf_fraction
        assert _build_expression_sampler([raf_ds, aff_ds], edict()) is None

        # RGB 默认路径下不应出现 Grayscale 算子
        assert "Grayscale" not in rec_ops, rec_ops
        assert "Grayscale" not in utk_ops, utk_ops

        # 默认未开启 filter_underage 时，应保留 < 18 岁样本
        unfiltered_ages = [
            float(age)
            for split_name in ("val", "test")
            for _, ages, _ in get_edge_val_dataloader("age_gender", cfg, split=split_name)
            for age in ages.view(-1)
        ]
        assert any(age < 18 for age in unfiltered_ages), unfiltered_ages

        # 开启 filter_underage=True 后，train / val / test 必须全部 >= 18 岁
        cfg_adult = edict(dict(cfg))
        cfg_adult.filter_underage = True
        cfg_adult.min_age = 18
        train_adult_ages = [
            float(age)
            for _, ages, _ in get_edge_train_dataloader("age_gender", cfg_adult)
            for age in ages.view(-1)
        ]
        assert len(train_adult_ages) > 0 and all(age >= 18 for age in train_adult_ages), train_adult_ages
        for split_name in ("val", "test"):
            split_ages = [
                float(age)
                for _, ages, _ in get_edge_val_dataloader("age_gender", cfg_adult, split=split_name)
                for age in ages.view(-1)
            ]
            assert len(split_ages) > 0 and all(age >= 18 for age in split_ages), (split_name, split_ages)

        # 关闭 filter_underage=False 后，应恢复包含 < 18 岁样本
        cfg_all = edict(dict(cfg))
        cfg_all.filter_underage = False
        cfg_all.min_age = 18
        reopened_ages = [
            float(age)
            for split_name in ("val", "test")
            for _, ages, _ in get_edge_val_dataloader("age_gender", cfg_all, split=split_name)
            for age in ages.view(-1)
        ]
        assert any(age < 18 for age in reopened_ages), reopened_ages
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
