"""导出单文件 4 任务 ONNX 模型并做 onnxruntime 数值校验

用法:
    python edge/export_onnx.py --config configs/edge_mobilenetv2 \
        --weight output/mobilenetv2_edge/best_model.pt \
        --output output/mobilenetv2_edge/face_id.onnx
"""

import os
import sys

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

import argparse
import time

import numpy as np
import torch

from model import build_model
from utils.utils_config import get_config

INPUT_NAME = "input"
OUTPUT_NAMES = ["embedding", "age", "gender", "expression"]

# OVM 0.8 支持的 ONNX 算子白名单（详见设计文档 7.3 节）
OVM_SUPPORTED_OPS = {
    "Gemm", "Relu", "Prelu", "Sigmoid", "Add", "Flatten", "Concat",
    "BatchNormalization", "Softmax", "Upsample", "LpNormalization",
    "Reshape", "LeakyRelu", "Clip", "SpaceToDepth", "Conv", "MaxPool",
    "AveragePool", "Transpose", "Slice", "GlobalMaxPool",
    "GlobalAveragePool", "ConvTranspose", "Round", "Mul", "Pad",
}


def _check_conv(attributes, initializer_shapes, node):
    """Conv 约束：核不超过 3x3，group 只能是 1 或输出通道数（深度卷积）"""
    kernel_shape = [int(value) for value in attributes["kernel_shape"].ints]
    if max(kernel_shape) > 3:
        raise AssertionError(f"卷积核超过 3x3（NPU 无法加速）: {node.name} {kernel_shape}")
    group = attributes["group"].i if "group" in attributes else 1
    if group != 1:
        weight_shape = initializer_shapes.get(node.input[1])
        if weight_shape is None or group != weight_shape[0]:
            raise AssertionError(f"Conv 的 group 只能为 1 或 C: {node.name} group={group}")


def _check_gemm(attributes, node):
    """Gemm 约束：TransA=0、TransB=1、Alpha=Beta=1.0"""
    if attributes.get("transB") is None or attributes["transB"].i != 1:
        raise AssertionError(f"Gemm 必须 transB=1: {node.name}")
    trans_a = attributes["transA"].i if "transA" in attributes else 0
    if trans_a != 0:
        raise AssertionError(f"Gemm 必须 transA=0: {node.name}")
    alpha = attributes["alpha"].f if "alpha" in attributes else 1.0
    beta = attributes["beta"].f if "beta" in attributes else 1.0
    if abs(alpha - 1.0) > 1e-9 or abs(beta - 1.0) > 1e-9:
        raise AssertionError(f"Gemm 的 alpha/beta 必须为 1.0: {node.name}")


def validate_ovm_graph(onnx_model):
    """校验 ONNX 图满足 OVM 算子表约束，不满足直接报错"""
    unsupported = sorted({node.op_type for node in onnx_model.graph.node}
                         - OVM_SUPPORTED_OPS)
    if unsupported:
        raise AssertionError(f"ONNX 中存在 OVM 不支持的算子: {unsupported}")

    initializer_shapes = {initializer.name: list(initializer.dims)
                          for initializer in onnx_model.graph.initializer}
    for node in onnx_model.graph.node:
        attributes = {attribute.name: attribute for attribute in node.attribute}
        if node.op_type == "Conv":
            _check_conv(attributes, initializer_shapes, node)
        elif node.op_type == "Clip":
            if abs(attributes["min"].f) > 1e-9 or abs(attributes["max"].f - 6.0) > 1e-9:
                raise AssertionError(f"Clip 必须为 ReLU6(min=0,max=6): {node.name}")
        elif node.op_type == "Gemm":
            _check_gemm(attributes, node)
        elif node.op_type == "Upsample":
            if attributes["mode"].s != b"nearest":
                raise AssertionError(f"Upsample 必须为 nearest: {node.name}")


def load_state_dict_from_checkpoint(weight_path):
    """兼容两种 checkpoint 格式：完整训练状态或纯模型权重"""
    checkpoint = torch.load(weight_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict_model" in checkpoint:
        return checkpoint["state_dict_model"]
    if isinstance(checkpoint, dict) and any(k.startswith("backbone.") for k in checkpoint):
        return checkpoint
    raise KeyError(f"无法识别的权重文件格式: {weight_path}")


def fold_recognition_head_bn(model):
    """把识别头的 Linear + BatchNorm1d 融合为带偏置的 Linear

    导出后表现为单个 Gemm，消除 OVM 不支持的 MatMul 与 1D BatchNormalization。
    """
    head = model.recognition_head
    linear = head.linear
    batch_norm = head.bn
    if not isinstance(batch_norm, torch.nn.BatchNorm1d):
        return
    with torch.no_grad():
        scale = batch_norm.weight / torch.sqrt(batch_norm.running_var + batch_norm.eps)
        weight = linear.weight * scale.unsqueeze(1)
        bias = batch_norm.bias - batch_norm.running_mean * scale
        if linear.bias is not None:
            bias = bias + linear.bias * scale
        fused = torch.nn.Linear(linear.in_features, linear.out_features, bias=True)
        fused.weight.copy_(weight)
        fused.bias.copy_(bias)
    head.linear = fused
    head.bn = torch.nn.Identity()


def _constant_to_initializer(graph):
    """把 Constant 节点转为 initializer"""
    from onnx import numpy_helper

    kept = []
    for node in graph.node:
        if node.op_type == "Constant":
            tensor = None
            for attribute in node.attribute:
                if attribute.name == "value":
                    tensor = attribute.t
            if tensor is None:
                kept.append(node)
                continue
            graph.initializer.append(
                numpy_helper.from_array(numpy_helper.to_array(tensor), node.output[0]))
        else:
            kept.append(node)
    del graph.node[:]
    graph.node.extend(kept)


def _remove_identity(graph):
    """通过重命名输入消除 Identity 节点"""
    rename = {node.output[0]: node.input[0]
              for node in graph.node if node.op_type == "Identity"}
    if not rename:
        return

    def resolve(name):
        seen = set()
        while name in rename and name not in seen:
            seen.add(name)
            name = rename[name]
        return name

    for node in graph.node:
        if node.op_type == "Identity":
            continue
        for index, value in enumerate(node.input):
            node.input[index] = resolve(value)
    for output in graph.output:
        output.name = resolve(output.name)
    remaining = [node for node in graph.node if node.op_type != "Identity"]
    del graph.node[:]
    graph.node.extend(remaining)


def simplify_onnx_graph(onnx_model):
    """移除 OVM 不支持的 Constant 与 Identity 节点"""
    _constant_to_initializer(onnx_model.graph)
    _remove_identity(onnx_model.graph)
    return onnx_model


def prepare_model_for_export(cfg, weight_path):
    """构建模型、加载权重并融合识别头 BN"""
    cfg.pretrained = False
    model = build_model(cfg)
    model.load_state_dict(load_state_dict_from_checkpoint(weight_path))
    model.eval()
    model.set_output_type("Tuple")
    fold_recognition_head_bn(model)
    return model


def export_to_file(model, cfg, output_path, opset, dynamic_batch, batch_size):
    """调用 TorchScript 导出器并落盘"""
    dummy_input = torch.randn(batch_size, 3, cfg.img_size, cfg.img_size)
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {INPUT_NAME: {0: "batch"}}
        for name in OUTPUT_NAMES:
            dynamic_axes[name] = {0: "batch"}
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model, dummy_input, output_path,
            input_names=[INPUT_NAME], output_names=OUTPUT_NAMES,
            opset_version=opset, do_constant_folding=True,
            dynamic_axes=dynamic_axes, verbose=False,
            # 使用 TorchScript 导出器，避免依赖 onnxscript
            dynamo=False)


def check_export_shape(onnx_model, cfg, batch_size, dynamic_batch):
    """显式校验输入输出规格，防止导出配置漂移"""
    input_dims = [dim.dim_value for dim in
                  onnx_model.graph.input[0].type.tensor_type.shape.dim]
    expected_dims = [batch_size if not dynamic_batch else 0, 3,
                     cfg.img_size, cfg.img_size]
    for actual, expected in zip(input_dims, expected_dims):
        if dynamic_batch and expected == 0:
            continue
        if actual != expected:
            raise AssertionError(f"ONNX 输入维度不符合预期: {input_dims}")
    expected_outputs = {"embedding": (batch_size, 512), "age": (batch_size, 2),
                        "gender": (batch_size, 2), "expression": (batch_size, 7)}
    actual_names = [output.name for output in onnx_model.graph.output]
    if actual_names != OUTPUT_NAMES:
        raise AssertionError(f"ONNX 输出节点名不符合预期: {actual_names}")
    if dynamic_batch:
        return
    for output in onnx_model.graph.output:
        dims = tuple(dim.dim_value for dim in output.type.tensor_type.shape.dim)
        if dims != expected_outputs[output.name]:
            raise AssertionError(f"ONNX 输出 {output.name} 维度异常: {dims}")


def compare_with_onnxruntime(model, cfg, output_path, batch_size, dynamic_batch):
    """onnxruntime 推理并与 PyTorch 对比，返回最大绝对误差"""
    import onnxruntime as ort

    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    max_abs_diff = 0.0
    check_batches = [1, 2] if dynamic_batch else [batch_size]
    for check_batch in check_batches:
        test_input = np.random.randn(check_batch, 3, cfg.img_size,
                                     cfg.img_size).astype(np.float32)
        ort_outputs = session.run(OUTPUT_NAMES, {INPUT_NAME: test_input})
        with torch.no_grad():
            torch_outputs = model(torch.from_numpy(test_input))
        for ort_value, torch_value in zip(ort_outputs, torch_outputs):
            diff = float(np.max(np.abs(ort_value - torch_value.detach().cpu().numpy())))
            max_abs_diff = max(max_abs_diff, diff)
    if max_abs_diff >= 1e-4:
        raise AssertionError(f"ONNX 与 PyTorch 输出偏差过大: {max_abs_diff}")
    return max_abs_diff


def set_preprocess_metadata(onnx_model, cfg):
    """把预处理口径与偏年轻年龄阈值写入 ONNX 元数据，供部署侧自动对齐"""
    props = {
        "input_grayscale": "1" if getattr(cfg, "input_grayscale", False) else "0",
        "age_mode": "binary_gender_35_45",
        "age_older_threshold": str(getattr(cfg, "age_older_threshold", 0.55)),
    }
    for key, value in props.items():
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value


def export_edge_onnx(cfg, weight_path, output_path, opset=9, dynamic_batch=False,
                     batch_size=1, device="cpu"):
    """导出 4 任务单 ONNX 并用 onnxruntime 校验数值一致性

    默认面向边缘端：opset=9、固定 batch=1、TorchScript 原生导出器。
    """
    import onnx

    model = prepare_model_for_export(cfg, weight_path)
    export_to_file(model, cfg, output_path, opset, dynamic_batch, batch_size)

    onnx_model = onnx.load(output_path)
    onnx_model = simplify_onnx_graph(onnx_model)
    set_preprocess_metadata(onnx_model, cfg)
    onnx.save(onnx_model, output_path)
    onnx.checker.check_model(onnx_model)
    # OVM 校验仅针对 opset9 导出；opset11+ 会使用 Resize 等通用算子
    if opset <= 9:
        validate_ovm_graph(onnx_model)
    check_export_shape(onnx_model, cfg, batch_size, dynamic_batch)
    max_abs_diff = compare_with_onnxruntime(model, cfg, output_path,
                                            batch_size, dynamic_batch)

    num_params = sum(p.numel() for p in model.parameters())
    file_size_mb = os.path.getsize(output_path) / 1024 / 1024
    input_grayscale = bool(getattr(cfg, "input_grayscale", False))
    print(f"参数总量: {num_params / 1e6:.2f}M，ONNX 大小: {file_size_mb:.2f}MB，"
          f"opset: {opset}，batch: {'dynamic' if dynamic_batch else batch_size}，"
          f"最大绝对误差: {max_abs_diff:.2e}，input_grayscale={input_grayscale}")
    return {
        "onnx_path": output_path,
        "input_grayscale": input_grayscale,
        "max_abs_diff": max_abs_diff,
        "num_params": num_params,
        "file_size_mb": file_size_mb,
        "inputs": [INPUT_NAME],
        "outputs": list(OUTPUT_NAMES),
        "opset": opset,
        "static_batch": None if dynamic_batch else batch_size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出 4 任务单 ONNX 模型")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--weight", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--opset", type=int, default=9)
    parser.add_argument("--static-batch", type=int, default=1,
                        help="固定 batch 大小（默认 1，边缘端要求）")
    parser.add_argument("--dynamic-batch", action="store_true",
                        help="导出动态 batch（默认关闭）")
    args = parser.parse_args()

    config = get_config(args.config)
    start = time.time()
    info = export_edge_onnx(config, args.weight, args.output, opset=args.opset,
                            dynamic_batch=args.dynamic_batch,
                            batch_size=args.static_batch)
    print(f"导出完成: {info['onnx_path']}（耗时 {time.time() - start:.1f}s）")
