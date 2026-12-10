"""边缘端 UTK-Face 与 RAF-DB 数据集测试：男女年龄分界、分层划分、缓存隔离与坏图容错"""

import csv
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from PIL import Image
import torch
from edge.datasets import (
    RAFCSVDataset,
    UTKFaceBinaryDataset,
    _read_raf_items,
    build_utk_split,
    is_in_age_buffer,
    map_age_to_group,
)


def make_img(path, size=(112, 112)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, (1, 2, 3)).save(path)


def test_age_mapping_and_buffer():
    # 男性: [18, 35) -> 0 (young), [35, +∞) -> 1 (older); 缓冲 [30, 40]
    assert map_age_to_group(18, 0) == 0
    assert map_age_to_group(34, 0) == 0
    assert map_age_to_group(35, 0) == 1
    assert map_age_to_group(60, 0) == 1
    assert not is_in_age_buffer(29, 0)
    assert is_in_age_buffer(30, 0) and is_in_age_buffer(35, 0) and is_in_age_buffer(40, 0)
    assert not is_in_age_buffer(41, 0)

    # 女性: [18, 45) -> 0 (young), [45, +∞) -> 1 (older); 缓冲 [40, 50]
    assert map_age_to_group(18, 1) == 0
    assert map_age_to_group(44, 1) == 0
    assert map_age_to_group(45, 1) == 1
    assert map_age_to_group(60, 1) == 1
    assert not is_in_age_buffer(39, 1)
    assert is_in_age_buffer(40, 1) and is_in_age_buffer(45, 1) and is_in_age_buffer(50, 1)
    assert not is_in_age_buffer(51, 1)


def test_raf_paths_come_from_csv():
    """RAF 图片路径只由表里的 image 文件名解析，不按 DATASET/<split>/<label>/ 拼接"""
    root = tempfile.mkdtemp()
    try:
        raf = os.path.join(root, "raf")
        make_img(os.path.join(raf, "misc", "flat_0001_aligned.jpg"))
        make_img(os.path.join(raf, "misc", "flat_0002_aligned.jpg"))
        with open(os.path.join(raf, "train_labels.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "label"])
            writer.writerow(["flat_0001_aligned.jpg", 3])
            writer.writerow(["flat_0002_aligned.jpg", 6])
            writer.writerow(["ghost_0003_aligned.jpg", 1])  # 标签有、图片不存在

        items, stats = _read_raf_items(raf, "train")
        assert items == [("misc/flat_0001_aligned.jpg", 2), ("misc/flat_0002_aligned.jpg", 5)], items
        assert stats == {
            "label_rows": 3,
            "invalid_rows": 0,
            "missing_images": 1,
            "ambiguous_images": 0,
        }, stats

        dataset = RAFCSVDataset(raf, "train", val_ratio=0.0,
                                cache_path=os.path.join(root, "raf_flat.pkl"))
        assert len(dataset) == 2 and dataset.items[0][0].startswith("misc/")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    test_age_mapping_and_buffer()
    test_raf_paths_come_from_csv()

    root = tempfile.mkdtemp()
    try:
        utk = os.path.join(root, "utk")
        samples = [
            (15, 0), (16, 0), (17, 0),  # 未成年应被过滤
            (22, 0), (24, 0), (26, 0), (28, 0), (34, 0),  # 男 <35 -> 0
            (35, 0), (38, 0), (42, 0), (45, 0), (48, 0),  # 男 >=35 -> 1
            (25, 1), (35, 1), (40, 1), (42, 1), (44, 1),  # 女 <45 -> 0
            (45, 1), (47, 1), (50, 1), (55, 1), (60, 1),  # 女 >=45 -> 1
        ]
        for i, (a, g) in enumerate(samples):
            # 第 4 个样本故意用不含年龄/性别的文件名，标签只能来自 CSV
            file_name = f"misleading_{i}.jpg" if i == 3 else f"{a}_{g}_0_{i}.jpg"
            make_img(os.path.join(utk, "part1", file_name))
        make_img(os.path.join(utk, "part1", "not_valid.jpg"))
        with open(os.path.join(utk, "part1", "23_0_0_999.jpg"), "wb") as f:
            f.write(b"not-an-image")

        # 标签只从 CSV 读取（image_path 相对 utk 根目录），不再解析文件名
        label_csv = os.path.join(root, "utk_labels.csv")
        with open(label_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "age", "gender", "Race"])
            for i, (a, g) in enumerate(samples):
                file_name = f"misleading_{i}.jpg" if i == 3 else f"{a}_{g}_0_{i}.jpg"
                writer.writerow([f"part1/{file_name}", a, g, 0])
            writer.writerow(["part1/23_0_0_999.jpg", 23, 0, 1])

        cache = os.path.join(root, "utk_cache.pkl")
        sp_adult = build_utk_split(
            utk, val_ratio=0.2, test_ratio=0.2, seed=3, cache_path=cache,
            min_age=18, label_file=label_csv,
        )
        all_adult_raw = [
            raw_age
            for split_key in ("train", "val", "test")
            for _, _, _, raw_age in sp_adult[split_key]
        ]
        assert len(all_adult_raw) == 21, len(all_adult_raw)
        assert all(age >= 18 for age in all_adult_raw), all_adult_raw
        assert sp_adult["stats"]["label_rows"] == 24
        assert sp_adult["stats"]["used_rows"] == 21 and sp_adult["stats"]["minors_filtered"] == 3
        assert sp_adult["stats"]["missing_images"] == 0
        # 文件名写的是 22 岁、CSV 写的也是 22 岁；misleading 文件名证明标签来自 CSV
        assert 22.0 in all_adult_raw

        tr = UTKFaceBinaryDataset(utk, "train", val_ratio=0.2, test_ratio=0.2, seed=3, cache_path=cache, min_age=18, label_file=label_csv)
        va = UTKFaceBinaryDataset(utk, "val", val_ratio=0.2, test_ratio=0.2, seed=3, cache_path=cache, min_age=18, label_file=label_csv)
        te = UTKFaceBinaryDataset(utk, "test", val_ratio=0.2, test_ratio=0.2, seed=3, cache_path=cache, min_age=18, label_file=label_csv)

        img, age_group, gender, raw_age = tr[0]
        assert tuple(img.shape) == (3, 112, 112)
        assert age_group.dtype == torch.long and int(age_group) in (0, 1)
        assert gender.dtype == torch.long and int(gender) in (0, 1)
        assert raw_age.dtype == torch.float32 and float(raw_age) >= 18.0

        for dataset in (tr, va, te):
            for i in range(len(dataset)):
                image, grp, gen, raw = dataset[i]
                assert tuple(image.shape) == (3, 112, 112)
                assert int(grp) == map_age_to_group(float(raw), int(gen))

        # 缓存隔离测试：切换 min_age=None 时自动重建缓存
        sp_all = build_utk_split(
            utk, val_ratio=0.2, test_ratio=0.2, seed=3, cache_path=cache,
            min_age=None, label_file=label_csv,
        )
        all_raw = [
            raw_age
            for split_key in ("train", "val", "test")
            for _, _, _, raw_age in sp_all[split_key]
        ]
        assert len(all_raw) == 24 and any(age < 18 for age in all_raw), len(all_raw)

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
                        make_img(os.path.join(raf, "DATASET", split, str(label), file_name), (100, 100))
                        writer.writerow([file_name, label])

        raf_cache = os.path.join(root, "raf_split.pkl")
        tr_raf = RAFCSVDataset(raf, "train", cache_path=raf_cache)
        va_raf = RAFCSVDataset(raf, "val", cache_path=raf_cache)
        assert len(tr_raf) == 18 and len(va_raf) == 2
        assert len(RAFCSVDataset(raf, "test")) == 2
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
