"""MobileNetV2 主干测试：多尺度输出形状、首层步长与参数规模"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from backbones import get_model


def main():
    model = get_model("mobilenetv2", num_features=512, pretrained=False)
    model.eval()
    c3, c4, c5 = model(torch.randn(2, 3, 112, 112))
    assert tuple(c3.shape) == (2, 32, 28, 28), c3.shape
    assert tuple(c4.shape) == (2, 96, 14, 14), c4.shape
    assert tuple(c5.shape) == (2, 1280, 7, 7), c5.shape
    assert model.out_channels == (32, 96, 1280)
    assert model.features[0][0].stride == (1, 1)
    assert sum(p.numel() for p in model.parameters()) > 2_000_000

    res = get_model("edge_resnet34", num_features=512, pretrained=False)
    res.eval()
    r3, r4, r5 = res(torch.randn(2, 3, 112, 112))
    assert tuple(r3.shape) == (2, 128, 28, 28), r3.shape
    assert tuple(r4.shape) == (2, 256, 14, 14), r4.shape
    assert tuple(r5.shape) == (2, 512, 7, 7), r5.shape
    assert res.out_channels == (128, 256, 512)
    assert sum(p.numel() for p in res.parameters()) > 20_000_000
    # 原 swin_t 路径依赖未安装的 timm，此处置只校验未知网络名的报错行为
    try:
        get_model("unknown_network")
    except ValueError:
        pass
    else:
        raise AssertionError("未知网络名应抛出 ValueError")
    print("PASS")


if __name__ == "__main__":
    main()
