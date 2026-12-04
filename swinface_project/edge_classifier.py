"""单卡可运行的 Margin Softmax 分类头

在单 GPU 场景下无需 PartialFC 的跨进程聚合，直接维护全量类别权重即可
（例如 MS1MV2 的 2.4 万类 x 512 维仅约 47MB 显存）。
"""

import torch
import torch.nn.functional as F


class MarginSoftmaxHead(torch.nn.Module):
    """余弦 margin softmax 分类头

    参数:
        margin_loss: 已构建的 CombinedMarginLoss（内部完成 margin 与缩放）
        embedding_size: 人脸特征维度
        num_classes: 训练身份类别数
    """

    def __init__(self, margin_loss, embedding_size: int, num_classes: int):
        super().__init__()
        self.margin_softmax = margin_loss
        self.embedding_size = embedding_size
        self.num_classes = num_classes
        self.weight = torch.nn.Parameter(
            torch.normal(0, 0.01, (num_classes, embedding_size)))

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """计算带 margin 的交叉熵损失

        参数:
            embeddings: 归一化前的人脸特征，形状 (B, D)
            labels: 身份标签，形状 (B,)
        """
        norm_embeddings = F.normalize(embeddings)
        norm_weight = F.normalize(self.weight)
        logits = F.linear(norm_embeddings, norm_weight).clamp(-1, 1)
        logits = self.margin_softmax(logits, labels.long())
        return F.cross_entropy(logits, labels.long())
