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
    """MobileNetV2 多尺度主干（固定 width_mult=1.0）

    参数:
        num_features: 保留参数（与 SwinFace 的 get_model 接口兼容，本主干不使用）
        pretrained: 是否加载 ImageNet 预训练权重（失败时回退随机初始化）
    """

    def __init__(self, num_features: int = 512, pretrained: bool = True):
        super().__init__()
        self.num_features = num_features
        self.features = self._build(pretrained).features
        # 首层 stride 改为 1，避免 112x112 输入被过度下采样到 4x4
        self.features[0][0].stride = (1, 1)
        # 用假输入探测各尺度通道数；必须处于 eval 模式，避免更新 BN 统计量
        was_training = self.training
        self.eval()
        with torch.no_grad():
            c3, c4, c5 = self._extract(torch.zeros(1, 3, 112, 112))
        self.train(was_training)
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


"""边缘端 ResNet34 多尺度主干（面向 112x112 人脸输入，OVM 算子兼容）。

状态：EXPERIMENTAL —— 默认配置（configs/edge_mobilenetv2.py）不启用，
仅在显式指定 configs/edge_resnet34.py 时构建；无已训练权重。

改造要点：
    - 用 Conv3x3(s=2) + BN + ReLU 替换标准 ResNet34 的 7x7 conv1 与 maxpool，
      满足边缘 NPU「卷积核不超过 3x3」的约束；
    - 保留 layer1~layer4 的标准 BasicBlock（全程零注意力、仅 3x3/1x1 Conv + BN + ReLU + Add），
      使 112x112 输入依次下采样到 56 -> 28(C3) -> 14(C4) -> 7(C5)；
    - layer1~layer4 张量形状与 torchvision ResNet34 完全一致，可直接加载 ImageNet 预训练权重，
      stem 卷积用 ImageNet conv1 中心 3x3 切片初始化。
"""

import logging

import torch
import torch.nn as nn
import torchvision
from torchvision.models import ResNet34_Weights


class EdgeResNet34Backbone(nn.Module):
    """OVM 兼容的 ResNet34 多尺度主干，输出 (C3, C4, C5) = (128, 256, 512)

    EXPERIMENTAL：保留作扩参对照，默认不参与训练与导出。
    """

    def __init__(self, num_features: int = 512, pretrained: bool = True):
        super().__init__()
        self.num_features = num_features
        base, loaded_pretrained = self._build_base(pretrained)

        stem_conv = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        stem_bn = nn.BatchNorm2d(64)
        if loaded_pretrained:
            with torch.no_grad():
                # 取 7x7 conv1 的中心 3x3 切片，BN 参数直接复用
                stem_conv.weight.copy_(base.conv1.weight[:, :, 2:5, 2:5])
                stem_bn.load_state_dict(base.bn1.state_dict())

        self.stem = nn.Sequential(stem_conv, stem_bn, nn.ReLU(inplace=True))
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        was_training = self.training
        self.eval()
        with torch.no_grad():
            c3, c4, c5 = self._extract(torch.zeros(1, 3, 112, 112))
        self.train(was_training)
        self._out_channels = (c3.shape[1], c4.shape[1], c5.shape[1])

    @staticmethod
    def _build_base(pretrained: bool):
        """构建 torchvision ResNet34，预训练权重下载失败时回退随机初始化。"""
        if not pretrained:
            return torchvision.models.resnet34(weights=None), False
        try:
            return torchvision.models.resnet34(weights=ResNet34_Weights.IMAGENET1K_V1), True
        except Exception as error:
            logging.warning("ResNet34 ImageNet 预训练权重加载失败，回退随机初始化: %s", error)
            return torchvision.models.resnet34(weights=None), False

    @property
    def out_channels(self) -> tuple:
        """主干输出通道数 (C3, C4, C5)"""
        return self._out_channels

    def _extract(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.layer1(x)
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c3, c4, c5

    def forward(self, x: torch.Tensor):
        """返回 (C3 [B,128,28,28], C4 [B,256,14,14], C5 [B,512,7,7])"""
        return self._extract(x)
