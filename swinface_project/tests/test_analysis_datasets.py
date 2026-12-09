"""UTK-Face 与 RAF-DB 数据集测试：分层划分、标签映射与损坏文件容错"""

import os
import sys
import tempfile
import shutil
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
import torch
from analysis.datasets import build_utk_split, UTKFaceAlignedDataset, RAFCSVDataset


def make_img(path, size=(112, 112)):
    """生成占位图片并自动创建父目录"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, (1, 2, 3)).save(path)


def main():
    root = tempfile.mkdtemp()
    try:
        utk = os.path.join(root, "utk")
        samples = [(5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
                   (15, 1), (16, 1), (17, 1), (18, 1), (19, 1),
                   (25, 0), (26, 0), (27, 0), (28, 0), (29, 0),
                   (35, 1), (36, 1), (37, 1), (38, 1), (39, 1)]
        for i, (a, g) in enumerate(samples):
            make_img(os.path.join(utk, "part1", f"{a}_{g}_0_{i}.jpg"))
        make_img(os.path.join(utk, "part1", "not_valid.jpg"))
        with open(os.path.join(utk, "part1", "7_0_0_999.jpg"), "wb") as f:
            f.write(b"not-an-image")          # 文件名合法但内容损坏

        cache = os.path.join(root, "utk_cache.pkl")
        sp = build_utk_split(utk, val_ratio=0.2, test_ratio=0.2, seed=3, cache_path=cache)
        # 4 个 (gender, age_bin) 桶，每桶 5~6 张，每桶各取 1 张进 val/test
        assert len(sp["val"]) == 4 and len(sp["test"]) == 4, (len(sp["val"]), len(sp["test"]))
        assert len(sp["train"]) == 13, len(sp["train"])
        train_paths = set(p for p, _, _ in sp["train"])
        val_paths = set(p for p, _, _ in sp["val"])
        test_paths = set(p for p, _, _ in sp["test"])
        assert train_paths.isdisjoint(val_paths)
        assert train_paths.isdisjoint(test_paths)
        assert val_paths.isdisjoint(test_paths)

        tr = UTKFaceAlignedDataset(utk, "train", val_ratio=0.2, test_ratio=0.2,
                                   seed=3, cache_path=cache)
        va = UTKFaceAlignedDataset(utk, "val", val_ratio=0.2, test_ratio=0.2,
                                   seed=3, cache_path=cache)
        te = UTKFaceAlignedDataset(utk, "test", val_ratio=0.2, test_ratio=0.2,
                                   seed=3, cache_path=cache)
        img, age, gender = tr[0]
        assert tuple(img.shape) == (3, 112, 112)
        assert tuple(age.shape) == (1,) and age.dtype == torch.float32
        assert gender.dtype == torch.long and int(gender) in (0, 1)
        for dataset in (tr, va, te):          # 遍历全部样本，损坏图片必须回退不报错
            for i in range(len(dataset)):
                image, age_value, gender_value = dataset[i]
                assert tuple(image.shape) == (3, 112, 112) and tuple(age_value.shape) == (1,)

        sp2 = build_utk_split(utk, val_ratio=0.2, test_ratio=0.2, seed=3, cache_path=cache)
        assert sp2["val"] == sp["val"] and sp2["test"] == sp["test"]

        # 使用同一 cache 路径验证 min_age 过滤与缓存隔离（18 岁保留，17 岁及以下过滤）
        sp_adult = build_utk_split(utk, val_ratio=0.2, test_ratio=0.2,
                                   seed=3, cache_path=cache, min_age=18)
        all_adult_ages = [
            age for split_key in ("train", "val", "test")
            for _, age, _ in sp_adult[split_key]
        ]
        assert len(all_adult_ages) == 12, len(all_adult_ages)
        assert all(age >= 18 for age in all_adult_ages), all_adult_ages
        assert 18 in all_adult_ages
        for split_key in ("train", "val", "test"):
            ds_adult = UTKFaceAlignedDataset(
                utk, split_key, val_ratio=0.2, test_ratio=0.2,
                seed=3, cache_path=cache, min_age=18)
            assert all(age >= 18 for _, age, _ in ds_adult.items)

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

        raf_cache = os.path.join(root, "raf_split.pkl")
        tr_raf = RAFCSVDataset(raf, "train", cache_path=raf_cache)
        va_raf = RAFCSVDataset(raf, "val", cache_path=raf_cache)
        # 每类 10 张：验证留 1 张、训练留 9 张
        assert len(tr_raf) == 18, len(tr_raf)
        assert len(va_raf) == 2, len(va_raf)
        assert set(p for p, _ in tr_raf.items).isdisjoint(set(p for p, _ in va_raf.items))
        assert set(int(tr_raf[i][1]) for i in range(len(tr_raf))) == {0, 6}
        image, label = tr_raf[0]
        assert tuple(image.shape) == (3, 112, 112) and label.dtype == torch.long
        assert len(RAFCSVDataset(raf, "test")) == 2
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
