"""边缘端 4 任务 DataLoader 工厂测试（MS1M + UTK-Face + RAF-DB，无 Adience/AffectNet）"""

import csv
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from PIL import Image
from easydict import EasyDict as edict
from edge.dataloaders import get_edge_train_dataloader, get_edge_val_dataloader
from edge.datasets import map_age_to_group


def make_img(path, size=(112, 112)):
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
        samples = [
            (15, 1), (16, 1), (17, 1),
            (25, 0), (26, 0), (27, 0), (28, 0), (29, 0),
            (35, 0), (36, 0), (37, 0), (38, 0), (39, 0),
            (35, 1), (36, 1), (37, 1), (38, 1), (39, 1),
            (46, 1), (47, 1), (48, 1), (49, 1), (50, 1),
        ]
        for i, (age, gender) in enumerate(samples):
            make_img(os.path.join(utk, "part1", f"{age}_{gender}_0_{i}.jpg"))

        # 年龄/性别标签只从 CSV 读取
        utk_label_csv = os.path.join(root, "utk_labels.csv")
        with open(utk_label_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "age", "gender"])
            for i, (age, gender) in enumerate(samples):
                writer.writerow([f"part1/{age}_{gender}_0_{i}.jpg", age, gender])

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

        cfg = edict(
            rec=rec, utk_data=utk, utk_label_file=utk_label_csv, raf_dir=raf, img_size=112,
            recognition_bz=2, age_gender_bz=2, expression_bz=2,
            val_batch_size=4, num_workers=0, seed=2048,
            cache_dir=os.path.join(root, "cache"),
            val_num_ids=1, num_val_pairs=2,
            test_num_ids=1, test_num_pairs=2,
            utk_val_ratio=0.2, utk_test_ratio=0.2,
            filter_underage=True, min_age=18,
            AUG_REPROB=0.0, AUG_RANDAUGMENT_OPS=2,
        )

        dl_rec = get_edge_train_dataloader("recognition", cfg)
        images, labels = next(iter(dl_rec))
        assert tuple(images.shape) == (2, 3, 112, 112)
        assert labels.dtype == torch.int64

        dl_utk = get_edge_train_dataloader("utk_face", cfg)
        images, age_groups, genders, raw_ages = next(iter(dl_utk))
        assert tuple(images.shape) == (2, 3, 112, 112)
        assert age_groups.dtype == torch.int64 and tuple(age_groups.shape) == (2,)
        assert genders.dtype == torch.int64 and tuple(genders.shape) == (2,)
        assert raw_ages.dtype == torch.float32 and all(float(a) >= 18.0 for a in raw_ages)
        for grp, gen, raw in zip(age_groups.tolist(), genders.tolist(), raw_ages.tolist()):
            assert grp == map_age_to_group(raw, gen)

        dl_raf = get_edge_train_dataloader("expression", cfg)
        images, labels = next(iter(dl_raf))
        assert tuple(images.shape) == (2, 3, 112, 112) and int(labels.max()) <= 6

        for split_name in ("val", "test"):
            val_images, val_grp, val_gen, val_raw = next(
                iter(get_edge_val_dataloader("utk_face", cfg, split=split_name))
            )
            assert val_images.shape[1:] == (3, 112, 112)
            assert val_grp.dtype == torch.int64
            assert all(float(a) >= 18.0 for a in val_raw)

            expr_images, expr_labels = next(
                iter(get_edge_val_dataloader("expression", cfg, split=split_name))
            )
            assert expr_images.shape[1:] == (3, 112, 112) and int(expr_labels.max()) <= 6

        # 关闭 filter_underage=False 后，应恢复包含 < 18 岁样本
        cfg_all = edict(dict(cfg))
        cfg_all.filter_underage = False
        reopened_ages = [
            float(age)
            for split_name in ("val", "test")
            for _, _, _, raw in get_edge_val_dataloader("age_gender", cfg_all, split=split_name)
            for age in raw.view(-1)
        ]
        assert any(age < 18 for age in reopened_ages), reopened_ages
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
