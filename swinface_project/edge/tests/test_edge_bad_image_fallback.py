"""损坏图片回退测试：回退后图片与标签必须保持一致"""

import os
import sys
import tempfile
import shutil
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from PIL import Image
from dataset import MS1MImageFolderDataset
from edge.datasets import UTKFaceBinaryDataset, RAFCSVDataset


def make_img(path, color, size=(112, 112)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, color).save(path)


def is_red(image):
    """判断图片主色是否为红色（R 通道显著高于 B 通道）"""
    return float(image[0].mean()) > float(image[2].mean())


def main():
    root = tempfile.mkdtemp()
    try:
        # --- MS1M：A 类红色，B 类蓝色；A/a1 是坏图 ---
        rec = os.path.join(root, "rec")
        make_img(os.path.join(rec, "A", "a0.jpg"), (220, 10, 10))
        make_img(os.path.join(rec, "A", "a1.jpg"), (220, 10, 10))
        with open(os.path.join(rec, "A", "a1.jpg"), "wb") as f:
            f.write(b"bad")
        make_img(os.path.join(rec, "B", "b0.jpg"), (10, 10, 220))
        make_img(os.path.join(rec, "B", "b1.jpg"), (10, 10, 220))
        ds_rec = MS1MImageFolderDataset(
            rec, split="train", seed=1, cache_path=os.path.join(root, "rec.pkl"),
            val_num_ids=0, num_val_pairs=0, test_num_ids=0, test_num_pairs=0)
        bad_index = ds_rec.paths.index(os.path.join(rec, "A", "a1.jpg"))
        image, current = ds_rec._load_image(bad_index)
        assert current != bad_index, "损坏图片应回退到相邻样本"
        label = ds_rec.labels[current]
        assert (label == 0) == is_red(image), (label, image.mean(dim=(1, 2)))

        # --- UTK：18~34 岁(young)红色，35~49 岁(older)蓝色；20 岁是坏图 ---
        utk = os.path.join(root, "utk")
        for age in range(18, 50):
            color = (220, 10, 10) if age < 35 else (10, 10, 220)
            make_img(os.path.join(utk, f"{age}_0_0_{age}.jpg"), color)
        with open(os.path.join(utk, "20_0_0_20.jpg"), "wb") as f:
            f.write(b"bad")
        # 标签只从 CSV 读取（标签与文件名无关，坏图也照样有标签）
        utk_label_csv = os.path.join(root, "utk_labels.csv")
        with open(utk_label_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "age", "gender"])
            for age in range(18, 50):
                writer.writerow([f"{age}_0_0_{age}.jpg", age, 0])
        datasets = [
            UTKFaceBinaryDataset(utk, "train", val_ratio=0.1, test_ratio=0.1,
                                 seed=2, cache_path=os.path.join(root, "utk.pkl"),
                                 label_file=utk_label_csv),
            UTKFaceBinaryDataset(utk, "val", val_ratio=0.1, test_ratio=0.1,
                                 seed=2, cache_path=os.path.join(root, "utk.pkl"),
                                 label_file=utk_label_csv),
            UTKFaceBinaryDataset(utk, "test", val_ratio=0.1, test_ratio=0.1,
                                 seed=2, cache_path=os.path.join(root, "utk.pkl"),
                                 label_file=utk_label_csv),
        ]
        located = False
        for ds in datasets:
            relative_paths = [item[0] for item in ds.items]
            target = [i for i, p in enumerate(relative_paths) if "20_0_0_20" in p]
            if not target:
                continue
            located = True
            image, current = ds._load_image(target[0])
            assert current != target[0]
            age_group = ds.items[current][1]
            assert (age_group == 0) == is_red(image), (age_group, image.mean(dim=(1, 2)))
        assert located, "坏图应出现在某个划分中"

        # --- RAF：标签 1 红色，标签 7 蓝色；标签 1 的第二张是坏图 ---
        raf = os.path.join(root, "raf")
        make_img(os.path.join(raf, "DATASET", "train", "1", "a.jpg"), (220, 10, 10), (100, 100))
        make_img(os.path.join(raf, "DATASET", "train", "7", "b.jpg"), (10, 10, 220), (100, 100))
        make_img(os.path.join(raf, "DATASET", "train", "7", "c.jpg"), (10, 10, 220), (100, 100))
        with open(os.path.join(raf, "train_labels.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "label"])
            writer.writerow(["a.jpg", 1])
            writer.writerow(["b.jpg", 7])   # 内容损坏
            writer.writerow(["c.jpg", 7])
        with open(os.path.join(raf, "DATASET", "train", "7", "b.jpg"), "wb") as f:
            f.write(b"bad")
        # 本测试只验证坏图回退，关闭 train/val 切分以保证坏图留在当前划分
        ds_raf = RAFCSVDataset(raf, "train", val_ratio=0.0)
        image, current = ds_raf._load_image(1)
        assert current != 1
        label = ds_raf.items[current][1]
        assert (label == 0) == is_red(image), (label, image.mean(dim=(1, 2)))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
