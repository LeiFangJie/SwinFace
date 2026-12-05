"""边缘端多任务模型测试：颈部/头部形状、输出接口与零注意力审计"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from backbones.mobilenetv2 import MobileNetV2Backbone
from analysis.edge_model import (YOLOPANNeck, RecognitionHead,
                                 AuxiliaryHead, EdgeMultiTaskFaceNet)


def main():
    c3 = torch.randn(1, 32, 28, 28)
    c4 = torch.randn(1, 96, 14, 14)
    c5 = torch.randn(1, 1280, 7, 7)
    neck = YOLOPANNeck().eval()
    p4, p5 = neck(c3, c4, c5)
    assert tuple(p4.shape) == (1, 192, 14, 14), p4.shape
    assert tuple(p5.shape) == (1, 512, 7, 7), p5.shape
    assert tuple(RecognitionHead().eval()(c5).shape) == (1, 512)
    assert tuple(AuxiliaryHead(192, 256, 7).eval()(p4).shape) == (1, 7)
    assert tuple(AuxiliaryHead(512, 1, 1).eval()(p5).shape) == (1, 1)

    backbone = MobileNetV2Backbone(pretrained=False)
    model = EdgeMultiTaskFaceNet(backbone).eval()
    x = torch.randn(2, 3, 112, 112)

    model.set_output_type("Tuple")
    embedding, age, gender, expression = model(x)
    assert tuple(embedding.shape) == (2, 512) and tuple(age.shape) == (2, 1)
    assert tuple(gender.shape) == (2, 2) and tuple(expression.shape) == (2, 7)

    model.set_output_type("Dict")
    outputs = model(x)
    assert set(outputs.keys()) == {"Recognition", "Age", "Gender", "Expression"}

    model.set_output_type("AgeGender")
    age_only, gender_only = model(x)
    assert tuple(age_only.shape) == (2, 1) and tuple(gender_only.shape) == (2, 2)

    # 零注意力审计：不得出现任何注意力/Transformer/LayerNorm/非 nearest 上采样
    forbidden_types = (nn.MultiheadAttention, nn.LayerNorm, nn.TransformerEncoderLayer)
    for name, module in model.named_modules():
        assert not isinstance(module, forbidden_types), f"发现禁用算子: {name} {type(module)}"
        class_name = type(module).__name__.lower()
        for keyword in ["attention", "channelgate", "spatialgate", "cbam",
                        "seblock", "ecablock", "lanet"]:
            assert keyword not in class_name, f"发现注意力模块: {name} {type(module)}"
        if isinstance(module, nn.Upsample):
            assert module.mode == "nearest", f"上采样必须为 nearest: {name}"

    num_params = sum(p.numel() for p in model.parameters())
    assert 2_000_000 < num_params < 8_000_000, num_params

    # OVM 约束：卷积核超过 3x3 无法被 NPU 加速
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            assert max(module.kernel_size) <= 3, f"卷积核超过 3x3: {name} {module.kernel_size}"
    print("PASS", num_params)


if __name__ == "__main__":
    main()
