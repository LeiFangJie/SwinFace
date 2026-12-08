"""单 ONNX 导出测试：输出节点、数量与 PyTorch 数值一致性"""

import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import onnx
from utils.utils_config import get_config
from model import build_model
import export_onnx


def main():
    cfg = get_config("configs/config_mobilenetv2")
    cfg.pretrained = False
    tmp = tempfile.mkdtemp()
    try:
        checkpoint_path = os.path.join(tmp, "ckpt.pt")
        model = build_model(cfg)
        torch.save({"state_dict_model": model.state_dict()}, checkpoint_path)

        output_path = os.path.join(tmp, "face.onnx")
        info = export_onnx.export_edge_onnx(cfg, checkpoint_path, output_path,
                                            opset=13, dynamic_batch=True)
        assert os.path.exists(output_path)
        assert info["max_abs_diff"] < 1e-4, info
        assert info["outputs"] == ["embedding", "age", "gender", "expression"], info
        assert info["file_size_mb"] > 0 and info["num_params"] > 1_000_000

        # 边缘端要求：opset=9 + 固定 batch=1
        output_path_9 = os.path.join(tmp, "face_opset9.onnx")
        info9 = export_onnx.export_edge_onnx(
            cfg, checkpoint_path, output_path_9,
            opset=9, dynamic_batch=False, batch_size=1)
        assert info9["opset"] == 9 and info9["static_batch"] == 1, info9
        assert info9["max_abs_diff"] < 1e-4, info9
        onnx_model = onnx.load(output_path_9)
        assert onnx_model.opset_import[0].version == 9
        input_dims = [d.dim_value for d in
                      onnx_model.graph.input[0].type.tensor_type.shape.dim]
        assert input_dims == [1, 3, 112, 112], input_dims

        # 灰度开关必须写进 ONNX 元数据，建库/推理据此自动对齐训练口径
        metadata = {entry.key: entry.value for entry in onnx_model.metadata_props}
        assert metadata["input_grayscale"] == ("1" if cfg.input_grayscale else "0")
        output_shapes = {}
        for output in onnx_model.graph.output:
            output_shapes[output.name] = [d.dim_value for d in
                                          output.type.tensor_type.shape.dim]
        assert output_shapes["embedding"] == [1, 512], output_shapes
        assert output_shapes["age"] == [1, 1], output_shapes
        assert output_shapes["gender"] == [1, 2], output_shapes
        assert output_shapes["expression"] == [1, 7], output_shapes

        # OVM(0.8) 算子表约束：不得出现 MatMul/Constant/BatchNormalization，
        # Clip 必须为 ReLU6(min=0,max=6)，Gemm 必须 transB=1，Upsample 必须 nearest
        allowed_ops = {"Conv", "Clip", "Concat", "Add", "Flatten", "Gemm",
                       "GlobalAveragePool", "Upsample", "BatchNormalization"}
        op_types = [node.op_type for node in onnx_model.graph.node]
        assert "MatMul" not in op_types, op_types
        assert "Constant" not in op_types, op_types
        assert "BatchNormalization" not in op_types, op_types
        for op_type in op_types:
            assert op_type in allowed_ops, f"ONNX 中出现不支持算子: {op_type}"
        for node in onnx_model.graph.node:
            attributes = {attribute.name: attribute for attribute in node.attribute}
            if node.op_type == "Clip":
                assert abs(attributes["min"].f - 0.0) < 1e-9, node.name
                assert abs(attributes["max"].f - 6.0) < 1e-9, node.name
            elif node.op_type == "Gemm":
                assert attributes["transB"].i == 1, node.name
                assert abs(attributes["alpha"].f - 1.0) < 1e-9, node.name
                assert abs(attributes["beta"].f - 1.0) < 1e-9, node.name
            elif node.op_type == "Upsample":
                assert attributes["mode"].s == b"nearest", node.name
            elif node.op_type == "Conv":
                kernel_shape = list(attributes["kernel_shape"].ints)
                assert max(kernel_shape) <= 3, (node.name, kernel_shape)
        gemm_count = op_types.count("Gemm")
        assert gemm_count == 4, gemm_count
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
