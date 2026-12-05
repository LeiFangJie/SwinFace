"""边缘端多任务人脸模型（MobileNetV2 + YOLO 风格 FPN/PAN + 4 解耦 Head）

结构要点:
    - 主干输出 C3 (1/4)、C4 (1/8)、C5 (1/16) 三层特征；
    - 颈部采用 YOLO 风格双向特征金字塔：Top-Down 用 nearest 上采样注入语义，
      Bottom-Up 用步长卷积回传浅层细节；
    - 识别头直连 C5，表情头接 P4_out（14x14，保留微表情细节），
      年龄/性别头接 P5_out（7x7，融合全尺度特征）；
    - 全程零注意力算子，算子集合对边缘 NPU 友好。
"""

import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积块：DWConv3x3 + BN + ReLU6 + PWConv1x1 + BN + ReLU6"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride,
                                   padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.depthwise(x)))
        return self.act(self.bn2(self.pointwise(x)))


class DownsampleBlock(nn.Module):
    """PAN 路径的步长下采样块（DWConv3x3 s=2 + PWConv1x1）"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2,
                                   padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.depthwise(x)))
        return self.act(self.bn2(self.pointwise(x)))


class YOLOPANNeck(nn.Module):
    """YOLO 风格 FPN + PAN 双向颈部（零注意力，上采样只用 nearest）"""

    def __init__(self, in_channels=(32, 96, 1280), p3_ch=64, p4_ch=128,
                 p5_ch=256, p4_out_ch=192, p5_out_ch=512):
        super().__init__()
        c3_in, c4_in, c5_in = in_channels

        # 通道对齐（Lateral）
        self.lateral3 = nn.Sequential(
            nn.Conv2d(c3_in, p3_ch, 1, bias=False), nn.BatchNorm2d(p3_ch), nn.ReLU6(inplace=True))
        self.lateral4 = nn.Sequential(
            nn.Conv2d(c4_in, p4_ch, 1, bias=False), nn.BatchNorm2d(p4_ch), nn.ReLU6(inplace=True))
        self.lateral5 = nn.Sequential(
            nn.Conv2d(c5_in, p5_ch, 1, bias=False), nn.BatchNorm2d(p5_ch), nn.ReLU6(inplace=True))

        # Top-Down（FPN）：nearest 上采样 + 拼接融合
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.fuse4 = DepthwiseSeparableConv(p4_ch + p5_ch, p4_ch)
        self.fuse3 = DepthwiseSeparableConv(p3_ch + p4_ch, p3_ch)

        # Bottom-Up（PAN）：步长卷积下采样 + 拼接融合
        self.down4 = DownsampleBlock(p3_ch, p4_ch)
        self.fuse_p4_out = DepthwiseSeparableConv(p4_ch * 2, p4_out_ch)
        self.down5 = DownsampleBlock(p4_out_ch, p5_ch)
        self.fuse_p5_out = DepthwiseSeparableConv(p5_ch * 2, p5_out_ch)

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor):
        """返回 (P4_out [B,192,14,14], P5_out [B,512,7,7])"""
        l3 = self.lateral3(c3)
        l4 = self.lateral4(c4)
        l5 = self.lateral5(c5)

        up4 = self.upsample(l5)
        p4_td = self.fuse4(torch.cat([l4, up4], dim=1))
        up3 = self.upsample(p4_td)
        p3_out = self.fuse3(torch.cat([l3, up3], dim=1))

        down4 = self.down4(p3_out)
        p4_out = self.fuse_p4_out(torch.cat([p4_td, down4], dim=1))
        down5 = self.down5(p4_out)
        p5_out = self.fuse_p5_out(torch.cat([l5, down5], dim=1))
        return p4_out, p5_out


class RecognitionHead(nn.Module):
    """人脸识别头：1x1 降维 + 3x3 深度卷积 + 全局平均池化 + Linear

    采用 3x3 深度卷积替代 7x7 GDConv，保证所有卷积核不超过 3x3，
    满足边缘 NPU（OVM 算子表）的加速约束。
    """

    def __init__(self, in_ch: int = 1280, embedding_size: int = 512):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_ch, embedding_size, 1, bias=False),
            nn.BatchNorm2d(embedding_size),
            nn.ReLU6(inplace=True),
        )
        # 3x3 深度卷积：保留局部空间信息，且落在 NPU 3x3 加速路径
        self.depthwise = nn.Sequential(
            nn.Conv2d(embedding_size, embedding_size, kernel_size=3, stride=1,
                      padding=1, groups=embedding_size, bias=False),
            nn.BatchNorm2d(embedding_size),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(embedding_size, embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size, eps=2e-5)

    def forward(self, c5: torch.Tensor) -> torch.Tensor:
        x = self.reduce(c5)
        x = self.depthwise(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.linear(x)
        return self.bn(x)


class AuxiliaryHead(nn.Module):
    """年龄/性别/表情通用解耦头：DSConv + GAP + Dropout + Linear"""

    def __init__(self, in_ch: int, hidden_ch: int, out_dim: int, drop: float = 0.2):
        super().__init__()
        self.block = DepthwiseSeparableConv(in_ch, hidden_ch)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(drop)
        self.fc = nn.Linear(hidden_ch, out_dim)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        x = self.block(feature)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


class EdgeMultiTaskFaceNet(nn.Module):
    """边缘端 4 任务模型：识别 + 年龄 + 性别 + 表情，单次前向输出全部结果"""

    OUTPUT_TYPES = ("Dict", "Tuple", "Recognition", "Age", "Gender",
                    "Expression", "AgeGender")

    def __init__(self, backbone, embedding_size: int = 512, output_type: str = "Dict"):
        super().__init__()
        self.backbone = backbone
        self.embedding_size = embedding_size
        self.neck = YOLOPANNeck()
        self.recognition_head = RecognitionHead(backbone.out_channels[2], embedding_size)
        self.age_head = AuxiliaryHead(512, 256, 1)
        self.gender_head = AuxiliaryHead(512, 128, 2)
        self.expression_head = AuxiliaryHead(192, 256, 7)
        self.set_output_type(output_type)

    def set_output_type(self, output_type: str) -> None:
        """设置输出格式：Dict / Tuple / 单任务名 / AgeGender"""
        if output_type not in self.OUTPUT_TYPES:
            raise ValueError(f"未知的输出类型: {output_type}")
        self.output_type = output_type

    def forward(self, x: torch.Tensor):
        c3, c4, c5 = self.backbone(x)
        p4_out, p5_out = self.neck(c3, c4, c5)

        embedding = self.recognition_head(c5)
        age = self.age_head(p5_out)
        gender = self.gender_head(p5_out)
        expression = self.expression_head(p4_out)

        if self.output_type == "Tuple":
            return embedding, age, gender, expression
        if self.output_type == "Recognition":
            return embedding
        if self.output_type == "Age":
            return age
        if self.output_type == "Gender":
            return gender
        if self.output_type == "Expression":
            return expression
        if self.output_type == "AgeGender":
            return age, gender
        return {"Recognition": embedding, "Age": age,
                "Gender": gender, "Expression": expression}


def build_edge_model(cfg):
    """根据配置构建边缘端多任务模型"""
    from backbones import get_model

    backbone = get_model(
        cfg.network,
        num_features=cfg.embedding_size,
        width_mult=getattr(cfg, "width_mult", 1.0),
        pretrained=getattr(cfg, "pretrained", True),
    )
    return EdgeMultiTaskFaceNet(backbone, embedding_size=cfg.embedding_size)
