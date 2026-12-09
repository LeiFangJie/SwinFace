"""边缘端多任务人脸模型（动态主干 + YOLO 风格 FPN/PAN + 4 解耦 Head）

结构要点:
    - 主干输出 C3 (1/4)、C4 (1/8)、C5 (1/16) 三层特征；
    - 颈部采用 YOLO 风格双向特征金字塔：Top-Down 用 nearest 上采样注入语义，
      Bottom-Up 用步长卷积回传浅层细节；
    - 识别头直连 C5（支持 GAP 或 4x4 空间网格展平），表情头接 P4_out（14x14），
      年龄段二分类头（0=年轻, 1=中老年）与性别二分类头接 P5_out（7x7）；
    - 全程零注意力算子，所有卷积核 <= 3x3，满足 OVM 算子表约束。
"""

import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积块：DWConv3x3 + BN + ReLU6 + PWConv1x1 + BN + ReLU6"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride,
            padding=1, groups=in_ch, bias=False,
        )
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
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=2,
            padding=1, groups=in_ch, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.depthwise(x)))
        return self.act(self.bn2(self.pointwise(x)))


class YOLOPANNeck(nn.Module):
    """YOLO 风格 FPN + PAN 双向颈部（零注意力，上采样只用 nearest）"""

    def __init__(
        self,
        in_channels=(32, 96, 1280),
        p3_ch=64,
        p4_ch=128,
        p5_ch=256,
        p4_out_ch=192,
        p5_out_ch=512,
    ):
        super().__init__()
        c3_in, c4_in, c5_in = in_channels

        self.lateral3 = nn.Sequential(
            nn.Conv2d(c3_in, p3_ch, 1, bias=False),
            nn.BatchNorm2d(p3_ch),
            nn.ReLU6(inplace=True),
        )
        self.lateral4 = nn.Sequential(
            nn.Conv2d(c4_in, p4_ch, 1, bias=False),
            nn.BatchNorm2d(p4_ch),
            nn.ReLU6(inplace=True),
        )
        self.lateral5 = nn.Sequential(
            nn.Conv2d(c5_in, p5_ch, 1, bias=False),
            nn.BatchNorm2d(p5_ch),
            nn.ReLU6(inplace=True),
        )

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.fuse4 = DepthwiseSeparableConv(p4_ch + p5_ch, p4_ch)
        self.fuse3 = DepthwiseSeparableConv(p3_ch + p4_ch, p3_ch)

        self.down4 = DownsampleBlock(p3_ch, p4_ch)
        self.fuse_p4_out = DepthwiseSeparableConv(p4_ch * 2, p4_out_ch)
        self.down5 = DownsampleBlock(p4_out_ch, p5_ch)
        self.fuse_p5_out = DepthwiseSeparableConv(p5_ch * 2, p5_out_ch)

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor):
        """返回 (P4_out [B, p4_out_ch, 14, 14], P5_out [B, p5_out_ch, 7, 7])"""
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
    """人脸识别头（所有卷积核 <= 3x3，满足 OVM NPU 加速约束）

    spatial_pool=False（GAP 模式）:
        Conv1x1 -> DWConv3x3(s=1) -> GAP -> Linear(512->512) -> BN1d
    spatial_pool=True（4x4 空间保留模式，推荐用于高精度人脸识别）:
        Conv3x3/1x1 -> DWConv3x3(s=2, 7x7->4x4) -> DWConv3x3(s=1) -> Flatten(512*16) -> Linear -> BN1d
    """

    def __init__(
        self,
        in_ch: int = 1280,
        embedding_size: int = 512,
        spatial_pool: bool = False,
    ):
        super().__init__()
        self.spatial_pool = bool(spatial_pool)
        if self.spatial_pool:
            proj_kernel = 3 if in_ch == embedding_size else 1
            proj_pad = 1 if proj_kernel == 3 else 0
            self.reduce = nn.Sequential(
                nn.Conv2d(in_ch, embedding_size, proj_kernel, padding=proj_pad, bias=False),
                nn.BatchNorm2d(embedding_size),
                nn.ReLU6(inplace=True),
            )
            # 7x7 -> 4x4：保留五官空间分布信息，同时将全连接输入维度控制在 8192（远低于 32K）
            self.depthwise = nn.Sequential(
                nn.Conv2d(
                    embedding_size, embedding_size, kernel_size=3, stride=2,
                    padding=1, groups=embedding_size, bias=False,
                ),
                nn.BatchNorm2d(embedding_size),
                nn.ReLU6(inplace=True),
                nn.Conv2d(
                    embedding_size, embedding_size, kernel_size=3, stride=1,
                    padding=1, groups=embedding_size, bias=False,
                ),
                nn.BatchNorm2d(embedding_size),
                nn.ReLU6(inplace=True),
            )
            self.pool = nn.Identity()
            linear_in = embedding_size * 4 * 4
        else:
            self.reduce = nn.Sequential(
                nn.Conv2d(in_ch, embedding_size, 1, bias=False),
                nn.BatchNorm2d(embedding_size),
                nn.ReLU6(inplace=True),
            )
            self.depthwise = nn.Sequential(
                nn.Conv2d(
                    embedding_size, embedding_size, kernel_size=3, stride=1,
                    padding=1, groups=embedding_size, bias=False,
                ),
                nn.BatchNorm2d(embedding_size),
                nn.ReLU6(inplace=True),
            )
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            linear_in = embedding_size

        self.linear = nn.Linear(linear_in, embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size, eps=2e-5)

    def forward(self, c5: torch.Tensor) -> torch.Tensor:
        x = self.reduce(c5)
        x = self.depthwise(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.linear(x)
        return self.bn(x)


class AuxiliaryHead(nn.Module):
    """年龄段/性别/表情通用解耦头：DSConv + GAP + Dropout + Linear"""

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
    """边缘端 4 任务模型：识别(512) + 年龄段二分类(2) + 性别(2) + 表情(7)"""

    OUTPUT_TYPES = (
        "Dict",
        "Tuple",
        "Recognition",
        "Age",
        "Gender",
        "Expression",
        "AgeGender",
    )

    def __init__(
        self,
        backbone,
        embedding_size: int = 512,
        output_type: str = "Dict",
        rec_spatial_pool: bool = False,
        age_hidden_ch: int = 256,
        gender_hidden_ch: int = 256,
        expr_hidden_ch: int = 256,
        p4_out_ch: int = 192,
        p5_out_ch: int = 512,
    ):
        super().__init__()
        self.backbone = backbone
        self.embedding_size = embedding_size
        self.neck = YOLOPANNeck(
            in_channels=backbone.out_channels,
            p4_out_ch=p4_out_ch,
            p5_out_ch=p5_out_ch,
        )
        self.recognition_head = RecognitionHead(
            backbone.out_channels[2],
            embedding_size=embedding_size,
            spatial_pool=rec_spatial_pool,
        )
        # AgeHead 改为 2 分类 logits：0=年轻, 1=中老年（按男35/女45分界）
        self.age_head = AuxiliaryHead(p5_out_ch, age_hidden_ch, 2)
        self.gender_head = AuxiliaryHead(p5_out_ch, gender_hidden_ch, 2)
        self.expression_head = AuxiliaryHead(p4_out_ch, expr_hidden_ch, 7)
        self.set_output_type(output_type)

    def set_output_type(self, output_type: str) -> None:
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
        return {
            "Recognition": embedding,
            "Age": age,
            "Gender": gender,
            "Expression": expression,
        }


def build_edge_model(cfg):
    """根据配置构建边缘端多任务模型"""
    from backbones import get_model

    backbone = get_model(
        cfg.network,
        num_features=cfg.embedding_size,
        pretrained=getattr(cfg, "pretrained", True),
    )
    default_spatial = cfg.network == "edge_resnet34"
    return EdgeMultiTaskFaceNet(
        backbone,
        embedding_size=cfg.embedding_size,
        rec_spatial_pool=getattr(cfg, "rec_spatial_pool", default_spatial),
        age_hidden_ch=getattr(cfg, "age_hidden_ch", 256),
        gender_hidden_ch=getattr(cfg, "gender_hidden_ch", 256),
        expr_hidden_ch=getattr(cfg, "expr_hidden_ch", 256),
    )
