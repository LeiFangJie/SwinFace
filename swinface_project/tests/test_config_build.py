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
    assert cfg.adience_dir.endswith("AdienceGender")
    assert cfg.affectnet_dir.endswith("AffectNetCustom")
    assert cfg.rec_max_images_per_id == 10
    assert cfg.raf_val_ratio == 0.1
    assert cfg.AUG_RANDAUGMENT_BINS == 11
    assert cfg.test_num_ids == 1000 and cfg.test_num_pairs == 6000
    assert cfg.utk_test_ratio == 0.1
    assert cfg.adience_val_fold == 3 and cfg.adience_test_fold == 4
    assert cfg.recognition_bz + cfg.age_gender_bz + cfg.expression_bz == 140
    assert cfg.total_step == 30000 and cfg.warmup_step == 1250
    assert cfg.expression_raf_ratio == 0.5
    assert cfg.expression_loss_weight == 2.0
    assert cfg.score_weights == (0.40, 0.20, 0.20, 0.20)
    assert cfg.input_grayscale is False
    assert cfg.filter_underage is True
    assert cfg.min_age == 18
    # 训练时长统一用步数表达，不应再出现 epoch 配置
    assert not hasattr(cfg, "epochs_rec")
    assert not hasattr(cfg, "warmup_epochs")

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
