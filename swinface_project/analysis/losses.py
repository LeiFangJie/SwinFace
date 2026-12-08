import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """多分类焦点损失：降低易分样本权重，缓解难类被多数类淹没

    gamma=0 时退化为带标签平滑的交叉熵；gamma 越大越关注难样本。
    与 label_smoothing 组合时，用平滑后的 CE 近似 p_t，训练稳定且实现简单。
    """

    def __init__(self, gamma=1.5, label_smoothing=0.1, reduction="mean"):
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma 必须 >= 0，收到: {gamma}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"不支持的 reduction: {reduction}")
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.reduction = reduction

    def forward(self, logits, target):
        """输入 logits [B, C] 与 target [B]，返回焦点损失"""
        ce = F.cross_entropy(logits, target, reduction="none",
                             label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        loss = (1.0 - pt).pow(self.gamma) * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class AgeLoss(nn.Module):
    def __init__(self, total_iter, sigma=3.0):
        super().__init__()

        self.sigma = sigma
        self.total_iter = total_iter

    def forward(self, output, label, current_iter):
        output = output.to(torch.float32)
        label = label.to(torch.float32)

        la = current_iter / self.total_iter
        #print(la, current_iter, self.total_iter)
        dif_squ = (output - label) ** 2
        loss = (1 - la) / 2 * dif_squ + la * (1 - torch.exp(-dif_squ / (2 * self.sigma ** 2)))

        loss = torch.mean(loss)

        return loss