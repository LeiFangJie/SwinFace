"""配置与模型分发测试：mobilenetv2 分支与关键配置项"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from utils.utils_config import get_config
from model import build_model
from analysis.edge_model import EdgeMultiTaskFaceNet


def main():
    cfg = get_config("configs/config_mobilenetv2")
    assert cfg.network == "mobilenetv2"
    assert cfg.embedding_size == 512
    assert cfg.rec.endswith("ms1m-arcface")
    assert "UTK-Face_aligned_112" in cfg.utk_data
    assert cfg.recognition_bz + cfg.age_gender_bz + cfg.expression_bz == 128
    assert cfg.total_step == 80000 and cfg.warmup_step == 4000

    cfg.pretrained = False
    model = build_model(cfg)
    assert isinstance(model, EdgeMultiTaskFaceNet)
    model.set_output_type("Tuple")
    embedding, age, gender, expression = model.eval()(torch.randn(1, 3, 112, 112))
    assert embedding.shape[1] == 512 and age.shape[1] == 1
    assert gender.shape[1] == 2 and expression.shape[1] == 7
    print("PASS")


if __name__ == "__main__":
    main()
