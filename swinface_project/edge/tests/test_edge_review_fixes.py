"""代码审查修复回归测试：配置兼容、BN 探测、评估权重、调度器、OVM 校验"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import torch
import onnx
from onnx import helper, numpy_helper, TensorProto
from easydict import EasyDict as edict

from analysis import _resolve_num_workers
from edge.backbones import EdgeResNet34Backbone
from edge.backbones import MobileNetV2Backbone
from lr_scheduler import build_scheduler
from edge.train import resolve_eval_checkpoint
from edge.export_onnx import validate_ovm_graph
from utils.utils_config import get_config


def test_resolve_num_workers():
    """train_num_workers 缺失时回退到 num_workers，再缺失用默认值"""
    assert _resolve_num_workers(edict(train_num_workers=2), "train_num_workers", 2) == 2
    assert _resolve_num_workers(edict(num_workers=8), "train_num_workers", 2) == 8
    assert _resolve_num_workers(edict(), "train_num_workers", 0) == 0


def test_backbone_probe_keeps_bn_stats():
    """构造主干的通道探测不得更新 BatchNorm 统计量"""
    for backbone in (
        MobileNetV2Backbone(pretrained=False),
        EdgeResNet34Backbone(pretrained=False),
    ):
        batch_norms = [m for m in backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        assert batch_norms
        for bn in batch_norms:
            assert bn.num_batches_tracked.item() == 0, "探测过程更新了 BN 统计量"
            assert torch.allclose(bn.running_var, torch.ones_like(bn.running_var))
            assert torch.allclose(bn.running_mean, torch.zeros_like(bn.running_mean))
        assert backbone.training is True, "探测后应恢复训练模式"


def test_scheduler_initializes_warmup_and_tolerates_legacy_state():
    """构造时即进入 warmup；加载旧格式状态不得崩溃"""
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([{"params": [parameter], "lr": 1e-3}], lr=0.0)
    scheduler = build_scheduler(optimizer, "cosine", warmup_lr=5e-7, min_lr=5e-6,
                                num_steps=1000, warmup_steps=100)
    assert abs(optimizer.param_groups[0]["lr"] - 5e-7) < 1e-9, "首步应使用 warmup 起点"
    scheduler.load_state_dict({"old_timm_scheduler": [1, 2, 3]})
    assert abs(scheduler.get_update_values(0)[0] - 5e-7) < 1e-9


def test_resolve_eval_checkpoint():
    """--eval-only 必须解析到真实权重，优先 best_model.pt"""
    with tempfile.TemporaryDirectory() as directory:
        try:
            resolve_eval_checkpoint(directory, None)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("没有任何 checkpoint 时应报错")

        best_path = os.path.join(directory, "best_model.pt")
        open(best_path, "wb").close()
        assert resolve_eval_checkpoint(directory, None) == best_path

        explicit_path = os.path.join(directory, "explicit.pt")
        open(explicit_path, "wb").close()
        assert resolve_eval_checkpoint(directory, explicit_path) == explicit_path


def _make_conv_model(group, weight_shape):
    weight = numpy_helper.from_array(
        np.random.randn(*weight_shape).astype(np.float32), "W")
    node = helper.make_node("Conv", ["x", "W"], ["y"], group=group,
                            kernel_shape=[3, 3])
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 5, 5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT,
                                       [1, weight_shape[0], 3, 3])],
        [weight])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])


def _make_gemm_model(trans_a):
    weight = numpy_helper.from_array(np.random.randn(4, 3).astype(np.float32), "W")
    bias = numpy_helper.from_array(np.zeros(4, dtype=np.float32), "B")
    node = helper.make_node("Gemm", ["x", "W", "B"], ["y"], transA=trans_a,
                            transB=1, alpha=1.0, beta=1.0)
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [weight, bias])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])


def test_ovm_validator_rejects_bad_group_and_transa():
    """OVM 校验器必须拒绝 group 既非 1 也不等于输出通道、以及 transA=1 的 Gemm"""
    validate_ovm_graph(_make_conv_model(group=1, weight_shape=(4, 2, 3, 3)))

    try:
        validate_ovm_graph(_make_conv_model(group=2, weight_shape=(4, 2, 3, 3)))
    except AssertionError:
        pass
    else:
        raise AssertionError("group=2 的非深度卷积应被拒绝")

    try:
        validate_ovm_graph(_make_gemm_model(trans_a=1))
    except AssertionError:
        pass
    else:
        raise AssertionError("transA=1 的 Gemm 应被拒绝")


def test_config_has_no_width_mult():
    """宽度倍率参数已移除，避免误导"""
    cfg = get_config("configs/edge_mobilenetv2")
    assert not hasattr(cfg, "width_mult")


def main():
    test_resolve_num_workers()
    test_backbone_probe_keeps_bn_stats()
    test_scheduler_initializes_warmup_and_tolerates_legacy_state()
    test_resolve_eval_checkpoint()
    test_ovm_validator_rejects_bad_group_and_transa()
    test_config_has_no_width_mult()
    print("PASS")


if __name__ == "__main__":
    main()
