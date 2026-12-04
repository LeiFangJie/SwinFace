"""单 ONNX 导出测试：输出节点、数量与 PyTorch 数值一致性"""

import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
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
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
