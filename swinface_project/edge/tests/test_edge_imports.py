"""analysis 包依赖解耦测试：导入时不加载 timm/mxnet，且提供纯 PyTorch 精度函数"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

assert "timm" not in sys.modules
import analysis  # noqa: E402

assert "timm" not in sys.modules, "analysis 顶层仍导入 timm"
assert "mxnet" not in sys.modules, "analysis 顶层仍导入 mxnet"

import torch  # noqa: E402
from analysis.verification import compute_topk_accuracy  # noqa: E402

out = torch.tensor([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
tgt = torch.tensor([0, 2])
top1, top5 = compute_topk_accuracy(out, tgt, topk=(1, 5))
assert abs(top1.item() - 50.0) < 1e-6, top1
assert abs(top5.item() - 100.0) < 1e-6, top5
print("PASS")
