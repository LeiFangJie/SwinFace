"""配置与模型分发测试：edge_resnet34 与 mobilenetv2 分支及关键配置项"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from edge.model import EdgeMultiTaskFaceNet
from model import build_model
from utils.utils_config import get_config


def _check_common_cfg(cfg):
    assert cfg.embedding_size == 512
    assert cfg.rec.endswith("ms1m-arcface")
    assert "UTK-Face_aligned_112" in cfg.utk_data
    assert not hasattr(cfg, "adience_dir")
    assert not hasattr(cfg, "affectnet_dir")
    assert cfg.rec_max_images_per_id == 10
    assert cfg.raf_val_ratio == 0.1
    assert cfg.AUG_RANDAUGMENT_BINS == 11
    assert cfg.test_num_ids == 1000 and cfg.test_num_pairs == 6000
    assert cfg.utk_test_ratio == 0.1
    assert cfg.input_grayscale is False
    assert cfg.filter_underage is True
    assert cfg.min_age == 18
    assert cfg.age_older_threshold == 0.55
    assert cfg.score_weights == (0.40, 0.25, 0.20, 0.15)
    assert not hasattr(cfg, "epochs_rec")
    assert not hasattr(cfg, "warmup_epochs")


def main():
    for name, expected_net, expected_total, expected_bz in (
        ("configs/edge_resnet34", "edge_resnet34", 35000, 112),
        ("configs/edge_mobilenetv2", "mobilenetv2", 20000, 128),
    ):
        cfg = get_config(name)
        assert cfg.network == expected_net
        assert cfg.total_step == expected_total
        assert cfg.recognition_bz + cfg.age_gender_bz + cfg.expression_bz == expected_bz
        _check_common_cfg(cfg)

        cfg.pretrained = False
        model = build_model(cfg)
        assert isinstance(model, EdgeMultiTaskFaceNet)
        model.set_output_type("Tuple")
        embedding, age, gender, expression = model.eval()(torch.randn(1, 3, 112, 112))
        assert tuple(embedding.shape) == (1, 512)
        assert tuple(age.shape) == (1, 2)
        assert tuple(gender.shape) == (1, 2)
        assert tuple(expression.shape) == (1, 7)

    print("PASS")


if __name__ == "__main__":
    main()
