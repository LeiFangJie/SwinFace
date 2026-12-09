"""边缘端多任务模型测试：ResNet34 / MobileNetV2 主干、颈部/头部形状与 OVM 算子审计"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
from edge.backbones import EdgeResNet34Backbone
from edge.backbones import MobileNetV2Backbone
from edge.model import (
    AuxiliaryHead,
    EdgeMultiTaskFaceNet,
    RecognitionHead,
    YOLOPANNeck,
)


def _audit_ovm_and_zero_attention(model):
    forbidden_types = (nn.MultiheadAttention, nn.LayerNorm, nn.TransformerEncoderLayer)
    for name, module in model.named_modules():
        assert not isinstance(module, forbidden_types), f"发现禁用算子: {name} {type(module)}"
        class_name = type(module).__name__.lower()
        for keyword in ["attention", "channelgate", "spatialgate", "cbam",
                        "seblock", "ecablock", "lanet"]:
            assert keyword not in class_name, f"发现注意力模块: {name} {type(module)}"
        if isinstance(module, nn.Upsample):
            assert module.mode == "nearest", f"上采样必须为 nearest: {name}"
        if isinstance(module, nn.Conv2d):
            assert max(module.kernel_size) <= 3, f"卷积核超过 3x3: {name} {module.kernel_size}"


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
    assert tuple(AuxiliaryHead(512, 256, 2).eval()(p5).shape) == (1, 2)

    x = torch.randn(2, 3, 112, 112)
    for backbone, spatial_pool, min_p, max_p in (
        (MobileNetV2Backbone(pretrained=False), False, 2_000_000, 8_000_000),
        (EdgeResNet34Backbone(pretrained=False), True, 20_000_000, 35_000_000),
    ):
        model = EdgeMultiTaskFaceNet(backbone, rec_spatial_pool=spatial_pool).eval()
        model.set_output_type("Tuple")
        embedding, age, gender, expression = model(x)
        assert tuple(embedding.shape) == (2, 512)
        assert tuple(age.shape) == (2, 2)
        assert tuple(gender.shape) == (2, 2)
        assert tuple(expression.shape) == (2, 7)

        model.set_output_type("Dict")
        outputs = model(x)
        assert set(outputs.keys()) == {"Recognition", "Age", "Gender", "Expression"}

        model.set_output_type("AgeGender")
        age_only, gender_only = model(x)
        assert tuple(age_only.shape) == (2, 2) and tuple(gender_only.shape) == (2, 2)

        _audit_ovm_and_zero_attention(model)
        num_params = sum(p.numel() for p in model.parameters())
        assert min_p < num_params < max_p, (type(backbone).__name__, num_params)

    print("PASS")


if __name__ == "__main__":
    main()
