"""灰度输入链路测试（方案 A：输入侧转灰度并复制 3 通道）

覆盖四个入口，任何一个漏改都会让训练/评估/部署口径不一致：
    1. 四条 transform（识别 / 年龄性别 / 表情 / val-test）；
    2. 工厂 + MS1M 数据集链路（确认 transform 真的被 dataset 用上）；
    3. 1:1 评估对 load_pair_arrays（不走 transform，必须单独校验）；
    4. ONNX 推理 blob（EdgeOnnxRecognizer._blob）。

另测：PIL 与 cv2 两种亮度实现的数值一致性（逐像素最大差 ≤ 1）。
"""

import os
import shutil
import sys
import tempfile

import numpy as np
import torch
from PIL import Image
from easydict import EasyDict as edict
from torchvision import transforms

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO_ROOT = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, REPO_ROOT)

from edge.dataloaders import (build_train_transform, build_expression_transform,  # noqa: E402
                              build_recognition_transform, build_val_transform,
                              get_edge_train_dataloader, GrayscaleRandAugment)
from eval.verification import load_pair_arrays  # noqa: E402
from edge_faceid_db.edge_onnx import EdgeOnnxRecognizer  # noqa: E402

# 三通道差异明显的测试图，RGB 转灰度后必然互相接近
COLOR_RGB = (210, 90, 30)


def make_color_image(size=(128, 128)):
    """生成一张三通道明显不同的 PIL 彩色图"""
    array = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    array[..., 0] = 210
    array[..., 1] = 90
    array[..., 2] = 30
    array[..., 2] = np.linspace(0, 255, size[0], dtype=np.uint8)[None, :]
    return Image.fromarray(array, mode="RGB")


def make_config(grayscale):
    """构造 transform 只需要的最小配置"""
    return edict(
        img_size=112,
        input_grayscale=grayscale,
        AUG_COLOR_JITTER=0.4,
        AUG_REPROB=0.25,
        AUG_RANDAUGMENT_OPS=2,
        AUG_RANDAUGMENT_MAGNITUDE=9,
        AUG_RANDAUGMENT_BINS=11,
    )


def channel_spread(tensor):
    """返回 (3, H, W) 张量内三个通道之间的最大绝对差"""
    return float((tensor - tensor[0:1]).abs().max())


def check_transforms():
    """四条 transform：灰度开关打开时三通道必须相同，关闭时必须不同"""
    builders = [
        ("recognition", build_recognition_transform),
        ("age_gender", build_train_transform),
        ("expression", build_expression_transform),
        ("val_test", build_val_transform),
    ]
    image = make_color_image()
    for name, builder in builders:
        gray_transform = builder(make_config(True))
        ops = [type(op).__name__ for op in gray_transform.transforms]
        assert ops[0] == "Grayscale", (name, ops)
        for _ in range(5):
            output = gray_transform(image)
            assert tuple(output.shape) == (3, 112, 112), (name, output.shape)
            spread = channel_spread(output)
            assert spread < 1e-3, (name, "灰度后通道不一致", spread)
            assert float(output.min()) >= -1.0 - 1e-6
            assert float(output.max()) <= 1.0 + 1e-6

        rgb_output = builder(make_config(False))(image)
        assert "Grayscale" not in [type(op).__name__
                                   for op in builder(make_config(False)).transforms]
        assert channel_spread(rgb_output) > 0.05, (name, "关闭灰度后通道仍然相同")
    print("  transform 四条链路: PASS")


def check_grayscale_augment():
    """灰度增强不得含 saturation/hue，RandAugment 不得含 Color/Identity"""
    builders = [
        ("recognition", build_recognition_transform, False),
        ("age_gender", build_train_transform, True),
        ("expression", build_expression_transform, True),
    ]
    for name, builder, has_randaugment in builders:
        gray_ops = builder(make_config(True)).transforms
        jitter = next(op for op in gray_ops
                      if isinstance(op, transforms.ColorJitter))
        assert jitter.saturation is None and jitter.hue is None, (
            name, jitter.saturation, jitter.hue)

        if has_randaugment:
            augmenter = next(op for op in gray_ops
                             if isinstance(op, GrayscaleRandAugment))
            space = augmenter._augmentation_space(11, (112, 112))
            assert "Color" not in space and "Identity" not in space, name

        rgb_jitter = next(op for op in builder(make_config(False)).transforms
                          if isinstance(op, transforms.ColorJitter))
        assert rgb_jitter.saturation is not None, name
    print("  灰度增强算子: PASS")


def check_dataloader_chain():
    """工厂 → MS1M 数据集 → transform：batch 的三通道必须相同"""
    root = tempfile.mkdtemp()
    try:
        rec = os.path.join(root, "rec")
        for class_id in ["0", "1", "2"]:
            for k in range(3):
                path = os.path.join(rec, class_id, f"{k}.jpg")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                make_color_image().save(path)
        cfg = edict(
            rec=rec, cache_dir=os.path.join(root, "cache"), img_size=112,
            seed=2048, recognition_bz=2, num_workers=0,
            recognition_num_workers=0, rec_max_images_per_id=None,
            val_num_ids=0, num_val_pairs=0, test_num_ids=0, test_num_pairs=0,
            input_grayscale=True, AUG_COLOR_JITTER=0.15, AUG_REPROB=0.0,
            AUG_RANDAUGMENT_OPS=0,
        )
        loader = get_edge_train_dataloader("recognition", cfg)
        images, _ = next(iter(loader))
        for index in range(images.shape[0]):
            spread = channel_spread(images[index])
            assert spread < 1e-3, ("dataloader 通道不一致", index, spread)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("  dataloader 链路: PASS")


def check_pair_arrays():
    """1:1 评估对：input_grayscale 决定通道是否相同"""
    root = tempfile.mkdtemp()
    try:
        paths = []
        for k in range(2):
            path = os.path.join(root, f"{k}.jpg")
            make_color_image().save(path)
            paths.append(path)
        pairs = [(paths[0], paths[1], True)]

        gray_images, issame = load_pair_arrays(pairs, image_size=112,
                                               input_grayscale=True)
        assert gray_images.shape == (2, 3, 112, 112), gray_images.shape
        assert list(issame) == [True]
        for index in range(gray_images.shape[0]):
            channels = torch.from_numpy(gray_images[index].astype(np.float32))
            assert float((channels - channels[0:1]).abs().max()) < 1e-6

        rgb_images, _ = load_pair_arrays(pairs, image_size=112,
                                         input_grayscale=False)
        rgb_channels = torch.from_numpy(rgb_images[0].astype(np.float32))
        assert float((rgb_channels - rgb_channels[0:1]).abs().max()) > 5.0
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("  load_pair_arrays: PASS")


def make_blob_recognizer(grayscale):
    """绕过 ONNX 会话，只测 _blob 的预处理"""
    recognizer = EdgeOnnxRecognizer.__new__(EdgeOnnxRecognizer)
    recognizer.image_size = 112
    recognizer.input_grayscale = grayscale
    return recognizer


def check_onnx_blob():
    """推理 blob：灰度时三通道相同且等于 cv2 亮度公式"""
    import cv2

    crop = np.zeros((112, 112, 3), dtype=np.uint8)
    crop[..., 0] = 40   # B
    crop[..., 1] = 120  # G
    crop[..., 2] = 200  # R

    blob = make_blob_recognizer(True)._blob(crop)
    assert blob.shape == (1, 3, 112, 112), blob.shape
    assert blob.dtype == np.float32
    assert abs(float(blob.min())) <= 1.0 and abs(float(blob.max())) <= 1.0
    assert float(np.abs(blob[0, 0] - blob[0, 1]).max()) < 1e-6
    assert float(np.abs(blob[0, 0] - blob[0, 2]).max()) < 1e-6

    expected_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    expected = (expected_gray / 255.0 - 0.5) / 0.5
    assert np.allclose(blob[0, 0], expected, atol=1e-6), "灰度公式与 cv2 不一致"

    rgb_blob = make_blob_recognizer(False)._blob(crop)
    assert float(np.abs(rgb_blob[0, 0] - rgb_blob[0, 2]).max()) > 0.1
    assert float(np.abs(blob - rgb_blob).max()) > 0.1, "灰度开关未生效"
    print("  ONNX blob: PASS")


def check_luma_consistency():
    """训练侧 PIL convert("L") 与部署侧 cv2 COLOR_BGR2GRAY 的差异必须 ≤ 1"""
    import cv2

    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    pil_gray = np.asarray(Image.fromarray(rgb, mode="RGB").convert("L"),
                          dtype=np.int16)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    diff = int(np.abs(pil_gray - cv_gray).max())
    assert diff <= 1, f"PIL 与 cv2 亮度公式差异 {diff} 超过 1"
    print(f"  PIL/cv2 亮度一致性: PASS (最大差 {diff})")


def main():
    print("灰度输入链路测试")
    check_transforms()
    check_grayscale_augment()
    check_dataloader_chain()
    check_pair_arrays()
    check_onnx_blob()
    check_luma_consistency()
    print("PASS")


if __name__ == "__main__":
    main()
