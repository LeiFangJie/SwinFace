"""私有数据集验收标签解析与指标计算（推理脚本专用）

标签格式与 edge/datasets.py 保持一致：
    - 年龄性别标签: image_path,age,gender[,Race]（列名别名兼容）
    - 表情标签:     image,label（1~7 映射为内部 0~6）
    - 年龄分段: 男性 [18,35) young / [35,+∞) older；女性 [18,45) / [45,+∞)
    - 缓冲误差区: 男性 [30,40]，女性 [40,50]

指标口径与 edge/evaluate.py 的 evaluate_utk_face / evaluate_raf 一致；
识别指标为 1:N 检索口径（待测图与库内全部身份比对）。
本模块只依赖标准库与 numpy，不引入 torch / PIL。
"""

import csv
import math
import os
from pathlib import PurePosixPath

import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# 标签文件列名别名（统一映射到 path / age / gender / label）
AGE_GENDER_ALIASES = {
    "image_path": "path",
    "image": "path",
    "path": "path",
    "filename": "path",
    "file": "path",
    "age": "age",
    "gender": "gender",
    "sex": "gender",
}
EXPRESSION_ALIASES = {
    "image_path": "path",
    "image": "path",
    "path": "path",
    "filename": "path",
    "file": "path",
    "label": "label",
    "emotion": "label",
    "expression": "label",
}

# 年龄分段常量（必须与 datasets.map_age_to_group / is_in_age_buffer 一致）
MALE_YOUNG_MAX_AGE = 35.0
FEMALE_YOUNG_MAX_AGE = 45.0
AGE_BUFFER_HALF_WIDTH = 5.0

AGE_GROUP_NAMES = ("young", "older")
GENDER_NAMES = ("male", "female")
EXPRESSION_CLASS_COUNT = 7


def map_age_to_group(age: float, gender: int) -> int:
    """按性别分界把连续年龄映射为二分类标签（0=young, 1=older）"""
    if gender == 0:
        return 0 if float(age) < MALE_YOUNG_MAX_AGE else 1
    if gender == 1:
        return 0 if float(age) < FEMALE_YOUNG_MAX_AGE else 1
    raise ValueError(f"gender 只能是 0 或 1，收到: {gender}")


def is_in_age_buffer(age: float, gender: int) -> bool:
    """判断年龄是否落在男/女分界 ±5 岁的缓冲误差区内"""
    value = float(age)
    if gender == 0:
        return (MALE_YOUNG_MAX_AGE - AGE_BUFFER_HALF_WIDTH <= value
                <= MALE_YOUNG_MAX_AGE + AGE_BUFFER_HALF_WIDTH)
    if gender == 1:
        return (FEMALE_YOUNG_MAX_AGE - AGE_BUFFER_HALF_WIDTH <= value
                <= FEMALE_YOUNG_MAX_AGE + AGE_BUFFER_HALF_WIDTH)
    raise ValueError(f"gender 只能是 0 或 1，收到: {gender}")


def format_age_group_label(age_group: str, gender: str) -> str:
    """把 young/older + male/female 组合成四类年龄文本

    全部使用 ASCII 英文：OpenCV 的 FONT_HERSHEY 字体不支持中文，
    中文标签在标注图上会显示成问号；该文本同时用于控制台输出，
    因此统一为英文，例如「young female [18,45)」。
    """
    if age_group not in AGE_GROUP_NAMES or gender not in GENDER_NAMES:
        return "-"
    if gender == "male":
        return "young male [18,35)" if age_group == "young" else "older male [35+]"
    return "young female [18,45)" if age_group == "young" else "older female [45+]"


def folder_identity(relative_path: str):
    """从 imagefolder 相对路径取身份名（父文件夹名）

    图片直接放在根目录时没有身份目录，返回 None。
    """
    if not relative_path:
        return None
    parts = PurePosixPath(relative_path.replace("\\", "/")).parts
    if len(parts) < 2:
        return None
    return parts[-2]


def _read_label_rows(label_file: str, aliases: dict, required: tuple):
    """读取标签 CSV，返回只含必需列的行字典列表；缺少必需列时抛错"""
    with open(label_file, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"标签文件为空: {label_file}")
        columns = {}
        for name in reader.fieldnames:
            key = aliases.get((name or "").strip().lower())
            if key is not None and key not in columns:
                columns[key] = name
        missing = [key for key in required if key not in columns]
        if missing:
            raise ValueError(
                f"标签文件缺少必需列 {missing}（现有列: {reader.fieldnames}）: {label_file}"
            )
        rows = [
            {key: (record.get(columns[key]) or "").strip() for key in required}
            for record in reader
        ]
    return rows


def _index_images(image_root: str):
    """索引图片根目录：返回 {相对路径: 绝对路径} 与 {文件名: [相对路径...]}"""
    by_relative, by_name = {}, {}
    for current_root, _, file_names in os.walk(image_root):
        for file_name in file_names:
            if not file_name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            absolute = os.path.join(current_root, file_name)
            relative = os.path.relpath(absolute, image_root).replace(os.sep, "/")
            by_relative[relative] = absolute
            by_name.setdefault(file_name, []).append(relative)
    return by_relative, by_name


def _resolve_label_path(image_path, image_root, label_dir, by_relative, by_name):
    """把标签文件里的图片路径解析成相对 image_root 的路径

    依次尝试：相对 image_root 的路径 → 相对标签文件所在目录 → 按文件名索引。
    文件名回退时，若标签路径带目录，则候选图片的父目录名必须一致，避免把
    A 身份的标签静默套到同名但不同身份目录的图片上。
    返回 (相对路径或 None, 失败原因, 匹配方式 path/name/None)。
    """
    normalized = (image_path or "").replace("\\", "/")
    if not normalized:
        return None, "missing", None

    candidates = []
    if os.path.isabs(normalized):
        try:
            candidates.append(os.path.relpath(normalized, image_root))
        except ValueError:
            pass
    else:
        candidates.append(os.path.normpath(normalized))
        try:
            candidates.append(os.path.relpath(
                os.path.join(label_dir, normalized), image_root))
        except ValueError:
            pass

    for candidate in candidates:
        key = candidate.replace("\\", "/")
        if key in by_relative:
            return key, None, "path"

    label_parent = PurePosixPath(normalized).parent.name
    same_name = by_name.get(os.path.basename(normalized)) or []
    if label_parent:
        same_name = [item for item in same_name
                     if PurePosixPath(item).parent.name == label_parent]
    if not same_name:
        return None, "missing", None
    if len(same_name) > 1:
        return None, "ambiguous", None
    return same_name[0], None, "name"


def _new_label_stats():
    return {
        "label_rows": 0,
        "invalid_rows": 0,
        "missing_images": 0,
        "ambiguous_images": 0,
        "fallback_rows": 0,
        "used_rows": 0,
    }


def load_age_gender_labels(label_file: str, image_root: str):
    """读取年龄性别标签文件

    返回 ({相对路径: (age, gender)}, 统计字典)。标签值非法、图片缺失或
    重名无法消歧的行会跳过并计入统计，不静默丢弃。
    """
    label_file = os.path.abspath(label_file)
    image_root = os.path.abspath(image_root)
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"年龄性别标签文件不存在: {label_file}")
    if not os.path.isdir(image_root):
        raise NotADirectoryError(f"图片根目录不存在: {image_root}")

    rows = _read_label_rows(label_file, AGE_GENDER_ALIASES, ("path", "age", "gender"))
    stats = _new_label_stats()
    stats["label_rows"] = len(rows)
    by_relative, by_name = _index_images(image_root)
    label_dir = os.path.dirname(label_file)

    mapping = {}
    for row in rows:
        try:
            age = float(row["age"])
            gender = int(float(row["gender"]))
        except ValueError:
            stats["invalid_rows"] += 1
            continue
        if not math.isfinite(age) or age <= 0 or gender not in (0, 1):
            stats["invalid_rows"] += 1
            continue

        relative, reason, matched_by = _resolve_label_path(
            row["path"], image_root, label_dir, by_relative, by_name
        )
        if relative is None:
            stats[f"{reason}_images"] += 1
            continue
        mapping[relative] = (age, gender)
        stats["used_rows"] += 1
        if matched_by == "name":
            stats["fallback_rows"] += 1
    return mapping, stats


def load_expression_labels(label_file: str, image_root: str):
    """读取表情标签文件（label 1~7 映射为内部 0~6）

    返回 ({相对路径: 表情索引}, 统计字典)。
    """
    label_file = os.path.abspath(label_file)
    image_root = os.path.abspath(image_root)
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"表情标签文件不存在: {label_file}")
    if not os.path.isdir(image_root):
        raise NotADirectoryError(f"图片根目录不存在: {image_root}")

    rows = _read_label_rows(label_file, EXPRESSION_ALIASES, ("path", "label"))
    stats = _new_label_stats()
    stats["label_rows"] = len(rows)
    by_relative, by_name = _index_images(image_root)
    label_dir = os.path.dirname(label_file)

    mapping = {}
    for row in rows:
        try:
            label_index = int(float(row["label"])) - 1
        except ValueError:
            stats["invalid_rows"] += 1
            continue
        if not 0 <= label_index < EXPRESSION_CLASS_COUNT:
            stats["invalid_rows"] += 1
            continue

        relative, reason, matched_by = _resolve_label_path(
            row["path"], image_root, label_dir, by_relative, by_name
        )
        if relative is None:
            stats[f"{reason}_images"] += 1
            continue
        mapping[relative] = label_index
        stats["used_rows"] += 1
        if matched_by == "name":
            stats["fallback_rows"] += 1
    return mapping, stats


def compute_tar_at_far(genuine, impostor, far_target: float = 1e-3):
    """用 1:N 检索分数计算 TAR @ FAR=far_target

    genuine 为每张待测图与库内同身份的最高相似度，impostor 为与异身份的最高
    相似度。返回 (tar, far)；任一侧没有样本时返回 (None, None)。
    """
    genuine = np.asarray([value for value in genuine if value is not None],
                         dtype=np.float64)
    impostor = np.asarray([value for value in impostor if value is not None],
                          dtype=np.float64)
    if len(genuine) == 0 or len(impostor) == 0:
        return None, None

    thresholds = np.linspace(0.0, 1.0, 1001)
    true_accept = np.array([np.mean(genuine >= threshold) for threshold in thresholds])
    false_accept = np.array([np.mean(impostor >= threshold) for threshold in thresholds])

    # 相似度阈值下 FAR 单调非增；满足 FAR <= target 的区间内取 TAR 最大处
    # （即刚好跨过目标 FAR 的最小阈值工作点）
    valid = np.where(false_accept <= far_target)[0]
    if len(valid) == 0:
        return 0.0, float(np.min(false_accept))
    index = int(valid[np.argmax(true_accept[valid])])
    return float(true_accept[index]), float(false_accept[index])


def check_acceptance_kpi(metrics: dict) -> dict:
    """对照验收标准检查识别/性别/年龄三项硬指标"""
    rec_tar = metrics.get("rec_tar_far_1e-3")
    gender_acc = metrics.get("gender_acc")
    age_buf_acc = metrics.get("age_buf_acc")
    checks = {
        "rec_pass": rec_tar is not None and rec_tar > 0.999,
        "gender_pass": gender_acc is not None and gender_acc > 0.95,
        "age_pass": age_buf_acc is not None and age_buf_acc >= 0.90,
    }
    checks["all_pass"] = all(checks.values())
    return checks


def _mean(values):
    return float(np.mean(values)) if values else None


def compute_acceptance_metrics(samples, far_target: float = 1e-3) -> dict:
    """按训练/评估口径统计私有数据集验收指标

    参数:
        samples: 推理记录列表，每项包含 truth / status / genuine / impostor /
                 gt_age / gt_gender / gt_expr / pred_gender / pred_age_group /
                 pred_expr_index / pred_expr_top5。no_face 样本只参与识别计数。
        far_target: 识别指标的目标误识率，默认 1e-3（FPR<0.1%）
    """
    gender_hits = []
    age_hits = []
    expr_top1_hits = []
    expr_top5_hits = []
    genuine_scores = []
    impostor_scores = []
    probe_count = 0

    for sample in samples:
        truth = sample.get("truth")
        if (truth and truth != "-" and sample.get("status") != "no_face"):
            probe_count += 1
            if sample.get("genuine") is not None:
                # TAR 与 FAR 都按 rank-1 决策：top-1 正确只进 TAR，
                # top-1 错排记未命中，并把这次错误接受的分数计入 FAR
                if sample.get("best_name") == truth:
                    genuine_scores.append(sample["genuine"])
                else:
                    genuine_scores.append(-1.0)
                    if sample.get("score") is not None:
                        impostor_scores.append(sample["score"])
            elif sample.get("score") is not None:
                # 身份未入库：不参与 TAR，但 top-1 分数可作为陌生 probe 的冒认样本
                impostor_scores.append(sample["score"])

        if sample.get("status") == "no_face":
            continue

        gt_gender = sample.get("gt_gender")
        pred_gender = sample.get("pred_gender")
        if pred_gender is None:
            # 兼容推理脚本旧记录字段名
            pred_gender = sample.get("sex")
        if gt_gender is not None and pred_gender in GENDER_NAMES:
            gender_hits.append(int(GENDER_NAMES.index(pred_gender) == gt_gender))

        gt_age = sample.get("gt_age")
        pred_age_group = sample.get("pred_age_group")
        if pred_age_group is None:
            # 兼容推理脚本旧记录字段名
            pred_age_group = sample.get("age_group")
        if (gt_age is not None and gt_gender is not None
                and pred_age_group in AGE_GROUP_NAMES):
            strict_hit = int(AGE_GROUP_NAMES.index(pred_age_group)
                             == map_age_to_group(gt_age, gt_gender))
            age_hits.append((strict_hit, is_in_age_buffer(gt_age, gt_gender)))

        gt_expr = sample.get("gt_expr")
        pred_expr_index = sample.get("pred_expr_index")
        pred_expr_top5 = sample.get("pred_expr_top5")
        if gt_expr is not None and pred_expr_index is not None:
            expr_top1_hits.append(int(pred_expr_index == gt_expr))
            top5 = pred_expr_top5 or [pred_expr_index]
            expr_top5_hits.append(int(gt_expr in top5))

    strict_correct = sum(hit for hit, _ in age_hits)
    # 与 evaluate_utk_face 一致：落在缓冲区内即算正确，否则看严格命中
    buffer_correct = sum(1 for hit, in_buffer in age_hits if in_buffer or hit)
    age_count = len(age_hits)
    tar, far = compute_tar_at_far(genuine_scores, impostor_scores, far_target)

    metrics = {
        "rec_tar_far_1e-3": tar,
        "rec_far_at_working_point": far,
        "rec_count": len(genuine_scores),
        "rec_probe_count": probe_count,
        "rec_impostor_count": len(impostor_scores),
        # FAR 的可分辨率下限为 1/N；大于目标 FAR 时无法精确评估
        "rec_far_resolution": (1.0 / len(impostor_scores)
                               if impostor_scores else None),
        "gender_acc": _mean(gender_hits),
        "gender_count": len(gender_hits),
        "age_acc": strict_correct / age_count if age_count else None,
        "age_buf_acc": buffer_correct / age_count if age_count else None,
        "age_buffer_ratio": (sum(1 for _, in_buffer in age_hits if in_buffer) / age_count
                             if age_count else None),
        "age_count": age_count,
        "expr_acc1": _mean(expr_top1_hits),
        "expr_acc5": _mean(expr_top5_hits),
        "expr_count": len(expr_top1_hits),
    }
    metrics["kpi"] = check_acceptance_kpi(metrics)
    return metrics
