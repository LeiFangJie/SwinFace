"""单 ONNX 导出测试：ResNet34 / MobileNetV2 导出 opset9、age [1,2] 与 OVM 算子表校验"""

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import onnx
import torch
from edge import export_onnx
from model import build_model
from utils.utils_config import get_config


def _verify_config_export(config_name, expected_gemm_count):
    cfg = get_config(config_name)
    cfg.pretrained = False
    tmp = tempfile.mkdtemp()
    try:
        checkpoint_path = os.path.join(tmp, "ckpt.pt")
        model = build_model(cfg)
        torch.save({"state_dict_model": model.state_dict()}, checkpoint_path)

        output_path_9 = os.path.join(tmp, "face_opset9.onnx")
        info9 = export_onnx.export_edge_onnx(
            cfg, checkpoint_path, output_path_9,
            opset=9, dynamic_batch=False, batch_size=1,
        )
        assert info9["opset"] == 9 and info9["static_batch"] == 1, info9
        assert info9["max_abs_diff"] < 1e-4, info9
        onnx_model = onnx.load(output_path_9)
        assert onnx_model.opset_import[0].version == 9
        input_dims = [d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim]
        assert input_dims == [1, 3, 112, 112], input_dims

        metadata = {entry.key: entry.value for entry in onnx_model.metadata_props}
        assert metadata["input_grayscale"] == ("1" if cfg.input_grayscale else "0")
        assert metadata["age_mode"] == "binary_gender_35_45"
        assert metadata["age_older_threshold"] == str(cfg.age_older_threshold)

        output_shapes = {
            output.name: [d.dim_value for d in output.type.tensor_type.shape.dim]
            for output in onnx_model.graph.output
        }
        assert output_shapes["embedding"] == [1, 512], output_shapes
        assert output_shapes["age"] == [1, 2], output_shapes
        assert output_shapes["gender"] == [1, 2], output_shapes
        assert output_shapes["expression"] == [1, 7], output_shapes

        op_types = [node.op_type for node in onnx_model.graph.node]
        assert "MatMul" not in op_types, op_types
        assert "Constant" not in op_types, op_types
        assert "BatchNormalization" not in op_types, op_types
        assert op_types.count("Gemm") == expected_gemm_count, op_types.count("Gemm")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    _verify_config_export("configs/edge_resnet34", expected_gemm_count=4)
    _verify_config_export("configs/edge_mobilenetv2", expected_gemm_count=4)
    print("PASS")


if __name__ == "__main__":
    main()
