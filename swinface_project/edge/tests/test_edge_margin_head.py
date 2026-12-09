"""MarginSoftmaxHead 测试：前向/反向、权重形状与状态序列化"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from losses import CombinedMarginLoss
from edge.classifier import MarginSoftmaxHead


def main():
    loss_fn = CombinedMarginLoss(64, 1.0, 0.0, 0.4, 0)
    head = MarginSoftmaxHead(loss_fn, embedding_size=16, num_classes=10)
    embeddings = torch.randn(4, 16, requires_grad=True)
    labels = torch.tensor([0, 3, 5, 9])
    loss = head(embeddings, labels)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    assert embeddings.grad is not None and head.weight.grad is not None
    assert tuple(head.weight.shape) == (10, 16)

    state = head.state_dict()
    assert "weight" in state
    head2 = MarginSoftmaxHead(loss_fn, 16, 10)
    head2.load_state_dict(state)
    assert torch.allclose(head2.weight, head.weight)
    print("PASS")


if __name__ == "__main__":
    main()
