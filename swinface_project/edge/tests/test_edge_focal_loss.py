"""FocalLoss 测试：gamma=0 等价交叉熵、形状与难易样本加权"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from analysis.losses import FocalLoss


def main():
    torch.manual_seed(0)
    logits = torch.randn(8, 7)
    target = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0], dtype=torch.long)

    # gamma=0 时 focal loss 必须与带标签平滑的交叉熵完全一致
    focal_zero = FocalLoss(gamma=0.0, label_smoothing=0.1)(logits, target)
    ce = F.cross_entropy(logits, target, label_smoothing=0.1)
    assert torch.allclose(focal_zero, ce, atol=1e-6), (focal_zero, ce)

    # 输出标量，且 reduction="none" 返回逐样本损失
    focal = FocalLoss(gamma=1.5, label_smoothing=0.1)
    assert focal(logits, target).dim() == 0
    per_sample = FocalLoss(gamma=1.5, label_smoothing=0.1,
                           reduction="none")(logits, target)
    assert per_sample.shape == (8,), per_sample.shape

    # 对同一批样本，gamma 越大，整体损失越小（易分样本被压低）
    loss_low = FocalLoss(gamma=0.5, label_smoothing=0.0)(logits, target)
    loss_high = FocalLoss(gamma=2.0, label_smoothing=0.0)(logits, target)
    assert loss_high < loss_low, (loss_high, loss_low)

    # 参数校验
    try:
        FocalLoss(gamma=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("gamma < 0 应该报错")

    print("PASS")


if __name__ == "__main__":
    main()
