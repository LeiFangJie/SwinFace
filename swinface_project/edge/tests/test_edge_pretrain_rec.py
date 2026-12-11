"""第一阶段预训练工具测试：优化器范围与 checkpoint 兼容性

覆盖两个容易出错的点：
    1. 优化器只能包含 backbone / recognition_head / margin 分类头，
       不能误包含 neck 与三个辅助头；
    2. checkpoint 的保存/加载字段必须与 edge/train.py 的 --init-weight 兼容。
"""

import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn

from edge.classifier import MarginSoftmaxHead
from edge.pretrain_rec import (
    build_recognition_optimizer,
    load_checkpoint,
    save_checkpoint,
)
from losses import CombinedMarginLoss
from lr_scheduler import build_scheduler


class DummyModel(nn.Module):
    """模拟边缘端多任务模型的参数结构"""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 8)
        self.recognition_head = nn.Linear(8, 8)
        self.neck = nn.Linear(8, 8)
        self.age_head = nn.Linear(8, 2)


def _build_cfg():
    """构造调度器/优化器需要的最小配置"""
    return SimpleNamespace(
        lr=1e-3,
        backbone_lr_scale=1.0,
        weight_decay=3e-4,
        warmup_lr=1e-6,
        min_lr=1e-5,
        total_step=10,
        warmup_step=2,
    )


def _build_parts():
    model = DummyModel()
    head = MarginSoftmaxHead(
        CombinedMarginLoss(64, 1.0, 0.0, 0.4),
        embedding_size=8,
        num_classes=4,
    )
    cfg = _build_cfg()
    optimizer = build_recognition_optimizer(model, head, cfg)
    scheduler = build_scheduler(
        optimizer, "cosine", cfg.warmup_lr, cfg.min_lr, cfg.total_step, cfg.warmup_step
    )
    return model, head, cfg, optimizer, scheduler


def test_optimizer_only_covers_recognition_branch():
    """优化器参数必须恰好是识别支路，不含 neck/辅助头"""
    model, head, _cfg, optimizer, _scheduler = _build_parts()
    trained_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    expected_ids = {id(p) for p in model.backbone.parameters()}
    expected_ids |= {id(p) for p in model.recognition_head.parameters()}
    expected_ids |= {id(p) for p in head.parameters()}
    assert trained_ids == expected_ids, "优化器参数范围与识别支路不一致"


def test_checkpoint_roundtrip():
    """保存后重新加载，step / best_score / 权重必须一致"""
    model, head, cfg, optimizer, scheduler = _build_parts()
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "best_rec.pt")
        save_checkpoint(path, model, head, optimizer, scheduler, 7, 0.5)

        model2, head2, _cfg2, optimizer2, scheduler2 = _build_parts()
        step, best_score = load_checkpoint(
            path, model2, head2, optimizer2, scheduler2
        )

    assert (step, best_score) == (7, 0.5)
    for key, value in model.state_dict().items():
        assert torch.equal(value, model2.state_dict()[key]), f"模型权重不一致: {key}"
    for key, value in head.state_dict().items():
        assert torch.equal(value, head2.state_dict()[key]), f"分类头权重不一致: {key}"


def main():
    test_optimizer_only_covers_recognition_branch()
    test_checkpoint_roundtrip()
    print("PASS")


if __name__ == "__main__":
    main()
