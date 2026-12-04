"""MobileNetV2 多尺度主干（面向 112x112 人脸输入）

针对人脸输入将首层卷积步长改为 1，使 112x112 输入经过 4 次下采样后
得到 7x7 特征图（与 SwinFace / MobileFaceNet 对齐）。主干输出三层
多尺度特征供后续 FPN+PAN 颈部使用，全程无注意力算子。
"""

import logging

import torch
import torch.nn as nn
import torchvision
from torchvision.models import MobileNet_V2_Weights


class MobileNetV2Backbone(nn.Module):
    """MobileNetV2 多尺度主干

    参数:
        num_features: 保留参数（与 SwinFace 的 get_model 接口兼容，本主干不使用）
        width_mult: 宽度倍率，1.0 时各尺度通道数为 (32, 96, 1280)
        pretrained: 是否加载 ImageNet 预训练权重（失败时回退随机初始化）
    """

    def __init__(self, num_features: int = 512, width_mult: float = 1.0,
                 pretrained: bool = True):
        super().__init__()
        self.num_features = num_features
        self.width_mult = width_mult
        self.features = self._build(pretrained).features
        # 首层 stride 改为 1，避免 112x112 输入被过度下采样到 4x4
        self.features[0][0].stride = (1, 1)
        # 用假输入探测各尺度通道数，兼容任意 width_mult
        with torch.no_grad():
            c3, c4, c5 = self._extract(torch.zeros(1, 3, 112, 112))
        self._out_channels = (c3.shape[1], c4.shape[1], c5.shape[1])

    @staticmethod
    def _build(pretrained: bool):
        """构建 torchvision MobileNetV2，预训练加载失败时安全回退"""
        if not pretrained:
            return torchvision.models.mobilenet_v2(weights=None)
        try:
            return torchvision.models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        except Exception as error:  # 离线或下载失败
            logging.warning("加载 ImageNet 预训练权重失败，改用随机初始化: %s", error)
            return torchvision.models.mobilenet_v2(weights=None)

    @property
    def out_channels(self) -> tuple:
        """各尺度特征通道数 (C3, C4, C5)"""
        return self._out_channels

    def _extract(self, x: torch.Tensor):
        """提取 C3 (1/4)、C4 (1/8)、C5 (1/16) 三层特征"""
        c3 = self.features[:7](x)
        c4 = self.features[7:14](c3)
        c5 = self.features[14:](c4)
        return c3, c4, c5

    def forward(self, x: torch.Tensor):
        """返回 (C3, C4, C5)"""
        return self._extract(x)
