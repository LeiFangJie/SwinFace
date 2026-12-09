"""训练工具测试：梯度裁剪必须覆盖分类头参数"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
from edge.train import clip_gradients


def main():
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8))
    head = nn.Linear(8, 16)
    output = head(model(torch.randn(2, 4))).sum()
    output.backward()

    clip_gradients(model, head, max_norm=0.1)
    parameters = list(model.parameters()) + list(head.parameters())
    total_norm = torch.sqrt(sum(p.grad.norm() ** 2 for p in parameters))
    assert float(total_norm) <= 0.1 + 1e-5, float(total_norm)
    print("PASS")


if __name__ == "__main__":
    main()
