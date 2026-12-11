"""私有数据集验收标签解析测试：路径匹配、年龄口径、1:N TAR@FAR 与属性指标"""

import csv
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from edge.eval_labels import (
    compute_acceptance_metrics,
    compute_tar_at_far,
    folder_identity,
    format_age_group_label,
    is_in_age_buffer,
    load_age_gender_labels,
    load_expression_labels,
    map_age_to_group,
)


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"x")


def build_dataset(root):
    touch(os.path.join(root, "Alice", "a1.jpg"))
    touch(os.path.join(root, "Alice", "a2.jpg"))
    touch(os.path.join(root, "Bob", "b1.jpg"))
    touch(os.path.join(root, "root_level.jpg"))


def test_age_mapping():
    assert map_age_to_group(34, 0) == 0
    assert map_age_to_group(35, 0) == 1
    assert map_age_to_group(44, 1) == 0
    assert map_age_to_group(45, 1) == 1
    assert is_in_age_buffer(30, 0) and is_in_age_buffer(40, 0)
    assert not is_in_age_buffer(29.9, 0)
    assert is_in_age_buffer(40, 1) and is_in_age_buffer(50, 1)

    assert format_age_group_label("young", "female") == "young female [18,45)"
    assert format_age_group_label("older", "male") == "older male [35+]"


def test_label_loading():
    with tempfile.TemporaryDirectory() as temp_dir:
        root = os.path.join(temp_dir, "images")
        build_dataset(root)
        # 标签文件放在图片根目录之外，验证三种路径解析方式
        label_dir = os.path.join(temp_dir, "labels")
        os.makedirs(label_dir)

        age_gender_csv = os.path.join(label_dir, "age_gender.csv")
        write_csv(age_gender_csv, ["image_path", "age", "gender"], [
            ["Alice/a1.jpg", 30, 0],
            ["b1.jpg", 50, 1],
            [os.path.join(root, "Alice", "a2.jpg"), 20, 1],
            ["missing.jpg", 30, 0],
            ["Alice/a1.jpg", "bad", 0],
        ])
        mapping, stats = load_age_gender_labels(age_gender_csv, root)
        assert mapping["Alice/a1.jpg"] == (30.0, 0), mapping
        assert mapping["Bob/b1.jpg"] == (50.0, 1), mapping
        assert mapping["Alice/a2.jpg"] == (20.0, 1), mapping
        assert stats["used_rows"] == 3 and stats["invalid_rows"] == 1, stats
        assert stats["missing_images"] == 1, stats
        assert stats["fallback_rows"] == 1, stats

        expression_csv = os.path.join(label_dir, "expression.csv")
        write_csv(expression_csv, ["image", "label"], [
            ["a1.jpg", 4],
            ["b1.jpg", 7],
            ["root_level.jpg", 0],
        ])
        expr_mapping, expr_stats = load_expression_labels(expression_csv, root)
        assert expr_mapping["Alice/a1.jpg"] == 3, expr_mapping
        assert expr_mapping["Bob/b1.jpg"] == 6, expr_mapping
        assert expr_stats["invalid_rows"] == 1, expr_stats


def test_directory_mismatch_not_fallback():
    """标签路径带目录时，不允许回退到不同身份目录的同名图片"""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = os.path.join(temp_dir, "images")
        touch(os.path.join(root, "Bob", "a1.jpg"))
        label_csv = os.path.join(temp_dir, "labels.csv")
        write_csv(label_csv, ["image_path", "age", "gender"],
                  [["Alice/a1.jpg", 30, 0]])
        mapping, stats = load_age_gender_labels(label_csv, root)
        assert mapping == {}, mapping
        assert stats["missing_images"] == 1, stats


def test_tar_at_far():
    tar, far = compute_tar_at_far([0.9, 0.8], [0.2, 0.1])
    assert tar == 1.0 and far == 0.0, (tar, far)
    assert compute_tar_at_far([], [0.1]) == (None, None)
    assert compute_tar_at_far([0.9], []) == (None, None)


def test_acceptance_metrics():
    samples = [
        {"truth": "Alice", "status": "known", "genuine": 0.9, "impostor": 0.2,
         "best_name": "Alice", "score": 0.9,
         "gt_age": 30.0, "gt_gender": 0, "gt_expr": 3,
         "pred_gender": "male", "pred_age_group": "young",
         "pred_expr_index": 3, "pred_expr_top5": [3, 0, 1, 2, 4]},
        {"truth": "Bob", "status": "known", "genuine": 0.7, "impostor": 0.3,
         "best_name": "Bob", "score": 0.7,
         "gt_age": 38.0, "gt_gender": 0, "gt_expr": 6,
         "pred_gender": "male", "pred_age_group": "young",
         "pred_expr_index": 5, "pred_expr_top5": [5, 4, 6, 3, 2]},
        {"truth": "Bob", "status": "no_face", "genuine": None, "impostor": None,
         "best_name": "-", "score": 0.0,
         "gt_age": 50.0, "gt_gender": 1, "gt_expr": 1,
         "pred_gender": "-", "pred_age_group": "-",
         "pred_expr_index": None, "pred_expr_top5": None},
    ]
    metrics = compute_acceptance_metrics(samples)
    assert metrics["gender_acc"] == 1.0, metrics
    assert metrics["age_acc"] == 0.5, metrics      # 30 严格对，38 严格错
    assert metrics["age_buf_acc"] == 1.0, metrics  # 38 落在 [30,40] 缓冲
    assert metrics["expr_acc1"] == 0.5, metrics    # 样本 1 对，样本 2 错
    assert metrics["expr_acc5"] == 1.0, metrics    # 样本 2 的 6 在 top5
    assert metrics["rec_impostor_count"] == 0, metrics
    assert metrics["rec_far_resolution"] is None, metrics
    assert metrics["kpi"]["gender_pass"] and metrics["kpi"]["age_pass"], metrics


def test_acceptance_metrics_real_record_shape():
    """使用 edge_faceid_infer.py 的真实 record 键名（sex / age_group）"""
    records = [
        {"truth": "Alice", "status": "known", "genuine": 0.9, "impostor": 0.2,
         "best_name": "Alice", "score": 0.9,
         "gt_age": 30.0, "gt_gender": 0, "gt_expr": 3,
         "sex": "male", "age_group": "young",
         "pred_expr_index": 3, "pred_expr_top5": [3, 0, 1, 2, 4]},
        {"truth": "Bob", "status": "known", "genuine": 0.8, "impostor": 0.1,
         "best_name": "Bob", "score": 0.8,
         "gt_age": 38.0, "gt_gender": 0, "gt_expr": 6,
         "sex": "male", "age_group": "young",
         "pred_expr_index": 5, "pred_expr_top5": [5, 4, 6, 3, 2]},
    ]
    metrics = compute_acceptance_metrics(records)
    assert metrics["gender_acc"] == 1.0, metrics
    assert metrics["age_acc"] == 0.5, metrics      # 30 严格对，38 严格错
    assert metrics["age_buf_acc"] == 1.0, metrics  # 38 落在 [30,40] 缓冲
    assert metrics["gender_count"] == 2 and metrics["age_count"] == 2, metrics


def test_tar_uses_rank1():
    """异身份次高分不应污染 FAR；未入库 probe 提供冒认样本"""
    samples = []
    # 110 个 top-1 正确的库内 probe，其中 10 个异身份次高分高达 0.98
    for index in range(110):
        high = index >= 100
        samples.append({
            "truth": "Alice", "status": "known",
            "genuine": 0.99 if high else 0.60,
            "impostor": 0.98 if high else 0.55,
            "best_name": "Alice", "score": 0.99 if high else 0.60,
            "gt_age": 30.0, "gt_gender": 0, "gt_expr": 3,
            "sex": "male", "age_group": "young",
            "pred_gender": "male", "pred_age_group": "young",
            "pred_expr_index": 3, "pred_expr_top5": [3, 0, 1, 2, 4],
        })
    # 1000 个身份未入库的 probe，作为陌生冒认样本
    for _ in range(1000):
        samples.append({
            "truth": "Zed", "status": "unknown",
            "genuine": None, "impostor": None,
            "best_name": "Alice", "score": 0.20,
            "gt_age": None, "gt_gender": None, "gt_expr": None,
            "sex": "-", "age_group": "-",
            "pred_gender": "-", "pred_age_group": "-",
            "pred_expr_index": None, "pred_expr_top5": None,
        })
    metrics = compute_acceptance_metrics(samples)
    assert metrics["rec_probe_count"] == 1110, metrics
    assert metrics["rec_impostor_count"] == 1000, metrics
    assert metrics["rec_tar_far_1e-3"] == 1.0, metrics


def main():
    assert folder_identity("Alice/a1.jpg") == "Alice"
    assert folder_identity("root_level.jpg") is None
    test_age_mapping()
    test_label_loading()
    test_directory_mismatch_not_fallback()
    test_tar_at_far()
    test_acceptance_metrics()
    test_acceptance_metrics_real_record_shape()
    test_tar_uses_rank1()
    print("PASS")


if __name__ == "__main__":
    main()
