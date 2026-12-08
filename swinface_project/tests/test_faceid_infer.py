"""FaceID 单文件推理工具测试：前缀映射、指标、绘制"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import faceid_infer


def intersection_area(rect_a, rect_b):
    """两个矩形的重叠面积（无重叠时为 0）"""
    width = max(0.0, min(rect_a[2], rect_b[2]) - max(rect_a[0], rect_b[0]))
    height = max(0.0, min(rect_a[3], rect_b[3]) - max(rect_a[1], rect_b[1]))
    return width * height


def test_multi_face_label_layout():
    """三人场景：标签块按列布局，互不重叠且不遮挡其他人脸框"""
    image = np.zeros((672, 1023, 3), dtype=np.uint8)
    boxes = [(252, 176, 378, 339), (629, 200, 740, 344), (483, 170, 594, 299)]
    lines = [
        ("det: face 0.800", faceid_infer.GRAY),
        ("rec: unknown 0.229", faceid_infer.ORANGE),
        ("age: 20-29  sex: female (0.96)", faceid_infer.GRAY),
        ("expr: Happiness 0.25", faceid_infer.GRAY),
    ]
    items = [{"box": box, "lines": lines, "color": faceid_infer.ORANGE}
             for box in boxes]

    rects = faceid_infer.draw_faces(image, items)
    assert len(rects) == len(boxes), rects

    for rect in rects:
        assert rect[0] >= 0 and rect[1] >= 0, rect
        assert rect[2] <= image.shape[1] and rect[3] <= image.shape[0], rect

    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            assert intersection_area(rects[i], rects[j]) == 0, (i, j, rects)
        for j, box in enumerate(boxes):
            if i != j:
                assert intersection_area(rects[i], box) == 0, (i, j, rects[i], box)


def test_label_avoids_other_face_boxes():
    """上方标签会压到相邻人脸框时，自动改放到框下方"""
    image = np.zeros((300, 600, 3), dtype=np.uint8)
    boxes = [(250, 40, 330, 90), (500, 120, 570, 200)]
    lines = [("rec: unknown 0.100", faceid_infer.GRAY)]
    items = [{"box": box, "lines": lines, "color": faceid_infer.GRAY}
             for box in boxes]

    rects = faceid_infer.draw_faces(image, items)
    for i, rect in enumerate(rects):
        for j, box in enumerate(boxes):
            if i != j:
                assert intersection_area(rect, box) == 0, (i, j, rect, box)


def test_label_layout_handles_many_faces():
    """人脸数很多、列宽被压缩时，标签矩形仍需有效且不越界"""
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    boxes = [(index * 12, 100, index * 12 + 10, 140) for index in range(21)]
    lines = [("rec: unknown 0.100", faceid_infer.GRAY)]
    items = [{"box": box, "lines": lines, "color": faceid_infer.GRAY}
             for box in boxes]

    rects = faceid_infer.draw_faces(image, items)
    assert len(rects) == len(boxes), rects
    for rect in rects:
        assert rect[2] > rect[0], rect
        assert rect[0] >= 0 and rect[2] <= image.shape[1], rect


def main():
    mapping = faceid_infer.parse_prefix_map("02:person_1,03:person_2")
    assert mapping == {"02": "person_1", "03": "person_2"}, mapping
    assert faceid_infer.parse_prefix_map("") == {}

    assert faceid_infer.format_age_range(2.9) == "0-2"
    assert faceid_infer.format_age_range(3.0) == "3-9"
    assert faceid_infer.format_age_range(9.9) == "3-9"
    assert faceid_infer.format_age_range(20.5) == "20-29"
    assert faceid_infer.format_age_range(59.9) == "50-59"
    assert faceid_infer.format_age_range(60.0) == "60+"
    assert faceid_infer.format_age_range(-1.0) == "0-2"
    assert faceid_infer.format_age_range(float("nan")) == "-"

    lines = faceid_infer.face_lines(
        "unknown", 0.4, False, 20.5, "male", 0.9, "Neutral", 0.8,
        age_range="20-29")
    assert len(lines) == 3 and "unknown" in lines[0][0]
    assert lines[1][0] == "age: 20-29  sex: male (0.90)", lines[1]
    assert lines[2][0] == "expr: Neutral 0.80", lines[2]

    raw_lines = faceid_infer.face_lines(
        "unknown", 0.4, False, 20.5, "male", 0.9, "Neutral", 0.8)
    assert raw_lines[1][0] == "age: 20.5  sex: male (0.90)", raw_lines[1]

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

    test_multi_face_label_layout()
    test_label_avoids_other_face_boxes()
    test_label_layout_handles_many_faces()

    print("PASS")


if __name__ == "__main__":
    main()
