"""Adience / AffectNet 数据集测试：折划分、年龄区间、性别映射与 8→7 类别重映射"""

import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from PIL import Image

from analysis.datasets import (
    AdienceDataset,
    AffectNetDataset,
    _parse_adience_age,
    AFFECTNET_TO_RAF_LABEL,
)
from dataset import MS1MImageFolderDataset


def make_img(path, size=(112, 112)):
    """生成占位图片并自动创建父目录"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, (9, 8, 7)).save(path)


def _write_adience_fold(path, entries):
    """写入 Adience 折文件；entries 为 (user_id, orig, face_id, age_text, gender)"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("user_id\toriginal_image\tface_id\tage\tgender\n")
        for user_id, orig, face_id, age_text, gender in entries:
            handle.write(f"{user_id}\t{orig}\t{face_id}\t{age_text}\t{gender}\n")


def test_age_parser():
    assert _parse_adience_age("(25, 32)") == 28.5
    assert _parse_adience_age("(0, 2)") == 1.0
    assert _parse_adience_age("35") == 35.0
    assert _parse_adience_age("None") is None
    assert _parse_adience_age("") is None


def test_adience_dataset(root):
    """验证折划分、区间年龄中点、性别映射（m→0, f→1）与无效样本过滤"""
    adience = os.path.join(root, "adience")
    # 每折放 1~2 条；fold_4 是验证折
    fold_entries = {
        0: [("u1", "a.jpg", "1", "(25, 32)", "m")],
        1: [("u2", "b.jpg", "2", "(0, 2)", "f")],
        2: [("u3", "c.jpg", "3", "35", "m")],
        3: [("u4", "d.jpg", "4", "(48, 53)", "f"),
            ("u5", "e.jpg", "5", "(25, 32)", "u")],      # 性别未知，应被过滤
        4: [("u6", "f.jpg", "6", "(38, 43)", "m"),
            ("u7", "g.jpg", "7", "None", "f")],          # 年龄未知，应被过滤
    }
    for fold, entries in fold_entries.items():
        _write_adience_fold(os.path.join(adience, f"fold_{fold}_data.txt"), entries)
        for user_id, orig, face_id, _, _ in entries:
            file_name = f"landmark_aligned_face.{face_id}.{orig}"
            make_img(os.path.join(adience, "aligned", user_id, file_name))

    train_ds = AdienceDataset(adience, split="train", val_fold=3, test_fold=4)
    val_ds = AdienceDataset(adience, split="val", val_fold=3, test_fold=4)
    test_ds = AdienceDataset(adience, split="test", val_fold=3, test_fold=4)
    # fold 0~2 为训练（3 条有效），fold 3 验证（1 条有效），fold 4 测试（1 条有效）
    assert len(train_ds) == 3, len(train_ds)
    assert len(val_ds) == 1, len(val_ds)
    assert len(test_ds) == 1, len(test_ds)
    train_paths = set(p for p, _, _ in train_ds.items)
    assert train_paths.isdisjoint(set(p for p, _, _ in val_ds.items))
    assert train_paths.isdisjoint(set(p for p, _, _ in test_ds.items))

    ages = sorted(age for _, age, _ in train_ds.items)
    assert ages == [1.0, 28.5, 35.0], ages
    genders = sorted(gender for _, _, gender in train_ds.items)
    assert genders == [0, 0, 1], genders

    image, age, gender = train_ds[0]
    assert tuple(image.shape) == (3, 112, 112)
    assert tuple(age.shape) == (1,) and age.dtype == torch.float32
    assert gender.dtype == torch.int64


def test_affectnet_dataset(root):
    """验证 8→7 映射与 Contempt(7) 丢弃"""
    affectnet = os.path.join(root, "affectnet")
    for split in ("train", "val"):
        for class_index in range(8):
            make_img(os.path.join(
                affectnet, split, str(class_index), f"image_{class_index}.jpg"))

    train_ds = AffectNetDataset(affectnet, split="train")
    # 8 类中丢弃 1 类，应剩 7 条
    assert len(train_ds) == 7, len(train_ds)
    labels = sorted(label for _, label in train_ds.items)
    assert labels == sorted(AFFECTNET_TO_RAF_LABEL.values()), labels
    # Contempt 对应 RAF 中不存在的类别，必须全部被丢弃
    assert all(label != 7 for _, label in train_ds.items)

    image, label = train_ds[0]
    assert tuple(image.shape) == (3, 112, 112)
    assert label.dtype == torch.int64 and 0 <= int(label) <= 6


def test_ms1m_identity_sampling(root):
    """验证按身份抽样：每个身份最多保留指定数量，且结果可复现"""
    rec = os.path.join(root, "rec")
    for class_id in ("0", "1"):
        for k in range(5):
            make_img(os.path.join(rec, class_id, f"{k}.jpg"))
    cache = os.path.join(root, "rec_cache.pkl")

    ds_a = MS1MImageFolderDataset(
        rec, split="train", seed=11, cache_path=cache,
        val_num_ids=0, num_val_pairs=0, test_num_ids=0, test_num_pairs=0,
        max_images_per_id=3)
    ds_b = MS1MImageFolderDataset(
        rec, split="train", seed=11, cache_path=cache,
        val_num_ids=0, num_val_pairs=0, test_num_ids=0, test_num_pairs=0,
        max_images_per_id=3)
    assert len(ds_a) == 6, len(ds_a)          # 2 个身份 × 3 张
    assert ds_a.paths == ds_b.paths           # 同一 seed 抽到同一批图

    ds_all = MS1MImageFolderDataset(
        rec, split="train", seed=11, cache_path=cache,
        val_num_ids=0, num_val_pairs=0, test_num_ids=0, test_num_pairs=0,
        max_images_per_id=None)
    assert len(ds_all) == 10, len(ds_all)


def test_adience_min_age_filter(root):
    """验证 Adience min_age 过滤：17.5/17 被过滤，18/28.5 被保留"""
    adience = os.path.join(root, "adience_age_filter")
    fold_entries = {
        0: [("u1", "a.jpg", "1", "(15, 20)", "m"),
            ("u2", "b.jpg", "2", "18", "f")],
        1: [("u3", "c.jpg", "3", "17", "m"),
            ("u4", "d.jpg", "4", "(25, 32)", "f")],
        2: [("u5", "e.jpg", "5", "28", "m")],
        3: [("u6", "f.jpg", "6", "(15, 20)", "f"),
            ("u7", "g.jpg", "7", "18", "m")],
        4: [("u8", "h.jpg", "8", "17", "f"),
            ("u9", "i.jpg", "9", "(25, 32)", "m")],
    }
    for fold, entries in fold_entries.items():
        _write_adience_fold(os.path.join(adience, f"fold_{fold}_data.txt"), entries)
        for user_id, orig, face_id, _, _ in entries:
            file_name = f"landmark_aligned_face.{face_id}.{orig}"
            make_img(os.path.join(adience, "aligned", user_id, file_name))

    for split, expected_ages in (("train", [18.0, 28.0, 28.5]),
                                 ("val", [18.0]),
                                 ("test", [28.5])):
        ds = AdienceDataset(adience, split=split, val_fold=3, test_fold=4, min_age=18)
        ages = sorted(age for _, age, _ in ds.items)
        assert ages == expected_ages, (split, ages)


def main():
    root = tempfile.mkdtemp()
    try:
        test_age_parser()
        test_adience_dataset(root)
        test_adience_min_age_filter(root)
        test_affectnet_dataset(root)
        test_ms1m_identity_sampling(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
