"""MS1MV2 ImageFolder 数据集测试：身份互斥划分、验证对、缓存与损坏图容错"""

import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from PIL import Image
import torch
from dataset import build_ms1m_index, MS1MImageFolderDataset


def make_img(path):
    """生成一张 112x112 的占位人脸图"""
    Image.new("RGB", (112, 112), (10, 20, 30)).save(path)


def main():
    root = tempfile.mkdtemp()
    try:
        for cid, n in [("0", 2), ("1", 3), ("2", 1), ("10", 2), ("11", 4)]:
            os.makedirs(os.path.join(root, cid))
            for k in range(n):
                make_img(os.path.join(root, cid, f"{k}.jpg"))
        os.makedirs(os.path.join(root, "empty"))
        # 把身份 "2" 的唯一一张图写成坏图：该身份不足 2 张，不会被 val/test 抽走
        bad_path = os.path.join(root, "2", "0.jpg")
        with open(bad_path, "wb") as f:
            f.write(b"not-an-image")

        cache = os.path.join(root, "cache.pkl")
        index_args = dict(seed=7, cache_path=cache, val_num_ids=2, num_val_pairs=4,
                          test_num_ids=2, test_num_pairs=2)
        idx = build_ms1m_index(root, **index_args)
        assert len(idx["val_ids"]) == 2, idx["val_ids"]
        assert len(idx["test_ids"]) == 2, idx["test_ids"]
        assert set(idx["val_ids"]).isdisjoint(set(idx["train_class_dirs"]))
        assert set(idx["test_ids"]).isdisjoint(set(idx["train_class_dirs"]))
        assert set(idx["test_ids"]).isdisjoint(set(idx["val_ids"]))
        assert "empty" not in idx["train_class_dirs"]
        assert all(len(idx["val_files"][v]) >= 2 for v in idx["val_ids"])
        assert all(len(idx["test_files"][v]) >= 2 for v in idx["test_ids"])
        assert len(idx["pairs"]) == 4
        assert len(idx["test_pairs"]) == 2
        assert sum(1 for p in idx["pairs"] if p[2]) == 2
        assert sum(1 for p in idx["test_pairs"] if p[2]) == 1
        for a, b, same in idx["pairs"] + idx["test_pairs"]:
            assert os.path.exists(os.path.join(root, a))
            assert os.path.exists(os.path.join(root, b))
            assert (a.split(os.sep)[0] == b.split(os.sep)[0]) == same

        idx2 = build_ms1m_index(root, **index_args)
        assert idx2["val_ids"] == idx["val_ids"]
        assert idx2["test_ids"] == idx["test_ids"]
        assert idx2["train_class_dirs"] == idx["train_class_dirs"]

        ds = MS1MImageFolderDataset(root, split="train", **index_args)
        assert ds.num_classes + len(idx["val_ids"]) + len(idx["test_ids"]) == 5, ds.num_classes
        assert set(ds.labels) == set(range(ds.num_classes))
        img, label = ds[0]
        assert tuple(img.shape) == (3, 112, 112) and isinstance(label, int)

        ds_val = MS1MImageFolderDataset(root, split="val", **index_args)
        assert len(ds_val) == sum(len(idx["val_files"][v]) for v in idx["val_ids"])
        imgv, labelv = ds_val[0]
        assert tuple(imgv.shape) == (3, 112, 112)

        ds_test = MS1MImageFolderDataset(root, split="test", **index_args)
        assert len(ds_test) == sum(len(idx["test_files"][v]) for v in idx["test_ids"])
        imgt, labelt = ds_test[0]
        assert tuple(imgt.shape) == (3, 112, 112)

        # 损坏图片必须回退到相邻样本，不得抛异常
        assert bad_path in ds.paths
        img2, _ = ds[ds.paths.index(bad_path)]
        assert tuple(img2.shape) == (3, 112, 112)

        idx3 = build_ms1m_index(root, force=True, **index_args)
        assert idx3["root"].endswith(os.path.basename(root))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
