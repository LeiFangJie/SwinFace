"""FaceID 单文件推理工具测试：前缀映射、指标、绘制"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import faceid_infer


def main():
    mapping = faceid_infer.parse_prefix_map("02:person_1,03:person_2")
    assert mapping == {"02": "person_1", "03": "person_2"}, mapping
    assert faceid_infer.parse_prefix_map("") == {}

    lines = faceid_infer.face_lines(
        "unknown", 0.4, False, 20.5, "male", 0.9, [("Neutral", 0.8), ("Happiness", 0.1)])
    assert len(lines) == 3 and "unknown" in lines[0][0]
    assert "expr:" in lines[2][0] and "Neutral" in lines[2][0]

    records = [
        {"truth": "person_1", "status": "known", "best_name": "person_1",
         "genuine": 0.9, "impostor": 0.2},
        {"truth": "person_2", "status": "unknown", "best_name": "person_3",
         "genuine": 0.4, "impostor": 0.85},
        {"truth": "-", "status": "no_face", "best_name": "-",
         "genuine": None, "impostor": None},
    ]
    metrics = faceid_infer.metrics_block(
        records, 0.8, "test", Path("db"), Path("images"), 10)
    assert metrics["top1_closed"] == 0.5, metrics
    assert metrics["accept_accuracy"] == 0.5, metrics
    assert metrics["fnir_system"] == 0.5, metrics
    assert metrics["fnir_threshold"] == 0.5, metrics
    assert metrics["fdir_proxy"] == 0.5, metrics
    assert metrics["counts"] == {"known": 1, "unknown": 1, "no_face": 1}

    unlabeled = faceid_infer.metrics_block(
        [{"truth": "-", "status": "no_face", "best_name": "-",
          "genuine": None, "impostor": None}],
        0.8, "test", Path("db"), Path("images"), 10)
    assert unlabeled["top1_closed"] is None
    assert unlabeled["accept_accuracy"] is None
    assert unlabeled["fnir_system"] is None

    image = np.zeros((220, 220, 3), dtype=np.uint8)
    faceid_infer.draw_face(image, [20, 80, 120, 200], lines, faceid_infer.GREEN)
    assert image.sum() > 0

    print("PASS")


if __name__ == "__main__":
    main()
