"""路径对验证测试：不同身份/相同身份的 1:1 对比与指标输出"""

import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
from PIL import Image
from eval.verification import test_pairs, load_pair_arrays, test_pairs_from_array


class StubModel(nn.Module):
    """用图片均值颜色构造固定特征的桩模型"""

    def forward(self, x):
        embedding = x.mean(dim=(2, 3)).repeat(1, 4)[:, :12]
        return (embedding,
                torch.zeros(x.size(0), 1),
                torch.zeros(x.size(0), 2),
                torch.zeros(x.size(0), 7))


def make_img(path, color):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (112, 112), color).save(path)


def main():
    root = tempfile.mkdtemp()
    try:
        make_img(os.path.join(root, "a1.jpg"), (200, 10, 10))
        make_img(os.path.join(root, "a2.jpg"), (200, 10, 10))
        make_img(os.path.join(root, "b1.jpg"), (10, 10, 200))
        make_img(os.path.join(root, "b2.jpg"), (10, 10, 200))
        pairs = [(os.path.join(root, "a1.jpg"), os.path.join(root, "a2.jpg"), True),
                 (os.path.join(root, "b1.jpg"), os.path.join(root, "b2.jpg"), True),
                 (os.path.join(root, "a1.jpg"), os.path.join(root, "b1.jpg"), False),
                 (os.path.join(root, "a2.jpg"), os.path.join(root, "b2.jpg"), False)] * 10
        # 本测试只验证 1:1 比对流程；桩模型用平均颜色当特征，
        # 灰度化会把红/蓝压成同一方向的常量向量，故此处显式走 RGB。
        # 灰度口径由 test_edge_grayscale_input.py 覆盖。
        result = test_pairs(StubModel().eval(), pairs, batch_size=8, device="cpu",
                            input_grayscale=False)
        assert set(result.keys()) == {"acc", "acc_std", "xnorm", "tar_far_1e-3"}
        assert 0.0 <= result["acc"] <= 1.0
        assert result["acc"] > 0.9, result

        # 预加载图片后再次评估，结果必须一致
        images, issame = load_pair_arrays(pairs, input_grayscale=False)
        assert images.dtype.name == "uint8" and images.shape[0] == len(pairs) * 2
        cached = test_pairs_from_array(StubModel().eval(), images, issame,
                                       batch_size=8, device="cpu")
        assert abs(cached["acc"] - result["acc"]) < 1e-9, (cached, result)

        # 输入必须归一化到 [-1, 1]（与训练预处理一致）
        class RangeRecorder(StubModel):
            def __init__(self):
                super().__init__()
                self.minimum = 1e9
                self.maximum = -1e9

            def forward(self, x):
                self.minimum = min(self.minimum, float(x.min()))
                self.maximum = max(self.maximum, float(x.max()))
                return super().forward(x)

        recorder = RangeRecorder()
        test_pairs_from_array(recorder, images, issame, batch_size=8, device="cpu")
        assert recorder.minimum >= -1.0 - 1e-6, recorder.minimum
        assert recorder.maximum <= 1.0 + 1e-6, recorder.maximum

        # XNorm 必须是归一化之前的真实尺度，而不是恒为 1
        assert abs(result["xnorm"] - 1.0) > 1e-3, result["xnorm"]

        # 验证对包含损坏图片时应丢弃该对而不是崩溃
        bad_path = os.path.join(root, "missing.jpg")
        tolerant_pairs = pairs + [(bad_path, bad_path, False)]
        tolerant_images, tolerant_issame = load_pair_arrays(tolerant_pairs)
        assert len(tolerant_issame) == len(pairs)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
