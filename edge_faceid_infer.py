"""FaceID 推理：整图检测 → 112 对齐 → 边缘 ONNX 4 任务 → 1:N → 可视化

输入整张图（或单张已裁剪人脸），输出：
    outputs/annotated/*.jpg   每个输入图的人脸框 + 识别/属性标注
    outputs/results.csv       逐图结果与相似度
    outputs/metrics.json       top-1、FNIR/FDIR、EER、相似度分布
    outputs/contact_sheet.jpg 可选总览图（--sheet）

用法：
    python edge_faceid_infer.py --images "D:\\某文件夹"
    python edge_faceid_infer.py --images car.jpg --out outputs
    python edge_faceid_infer.py --images test.jpg --fallback-whole
    # 私有 imagefolder 数据集 + 标签文件：按验收口径输出指标
    python edge_faceid_infer.py --images "D:\\私有数据集" \\
        --age-gender-labels age_gender.csv --expression-labels expression.csv
"""

import argparse
import csv
import json
import math
import os
import random
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from edge_faceid_db.edge_onnx import EdgeOnnxRecognizer
from edge_faceid_db.yunet_face import YunetOnnxDetector, norm_crop
from swinface_project.edge.eval_labels import (
    compute_acceptance_metrics,
    folder_identity,
    format_age_group_label,
    load_age_gender_labels,
    load_expression_labels,
)

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GREEN = (0, 200, 0)
ORANGE = (255, 150, 0)
GRAY = (190, 190, 190)
YELLOW = (0, 255, 255)
LABEL_GAP = 8          # 标签块与分列边界之间的留白（像素）
LABEL_MAX_SCALE = 1.1  # 标签文字最大字号
LABEL_MIN_SCALE = 0.35  # 标签文字最小字号，再小就不可读
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DB = REPO_ROOT / "edge_faceid_db" / "edge_faceid.db"
# 与 configs/edge_mobilenetv2.py 的 cfg.output 保持一致；换主干后用 --onnx 覆盖
DEFAULT_ONNX = (REPO_ROOT / "swinface_project" / "output" /
                "mobilenetv2_edge" / "faceid.onnx")
# YuNet 检测模型默认放在 edge_faceid_db 下，--onnx 仍指 4 任务识别模型；可用 --det-onnx 切换 n/s
DEFAULT_DET_ONNX = REPO_ROOT / "edge_faceid_db" / "yunet_n_640_opset9.onnx"


def format_age_group(age_group, age_prob=None, gender=None):
    """格式化年龄段标签（young / older）及置信度

    给出性别时显示四类年龄段文本，例如「young female [18,45)」；
    必须使用英文，因为标注图由 cv2.putText 绘制，不支持中文字形。
    """
    if not age_group or age_group == "-":
        return "-"
    text = format_age_group_label(age_group, gender) if gender else str(age_group)
    if text == "-":
        text = str(age_group)
    if age_prob is not None:
        try:
            prob = float(age_prob)
        except (TypeError, ValueError):
            prob = None
        if prob is not None and math.isfinite(prob):
            return f"{text} ({prob:.2f})"
    return text


def parse_args():
    parser = argparse.ArgumentParser(description="MobileNetV2 FaceID 单文件推理")
    parser.add_argument("--images", required=True, help="图片或文件夹")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--onnx", default=str(DEFAULT_ONNX))
    parser.add_argument("--det-onnx", default=str(DEFAULT_DET_ONNX),
                        help="YuNet 检测模型路径（默认 edge_faceid_db/yunet_n_640_opset9.onnx）")
    parser.add_argument("--n", type=int, default=0, help="随机抽 N 张，0=全部")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.80,
                        help="余弦相似度阈值；需按实际数据标定，默认取 EER 附近")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--sheet", action="store_true", help="额外拼一张总览图")
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--age-gender-labels", default=None,
                        help="年龄性别标签 CSV（image_path,age,gender）；"
                             "提供后按验收口径统计 gender_acc/age_acc/age_buf_acc")
    parser.add_argument("--expression-labels", default=None,
                        help="表情标签 CSV（image,label，1~7）；"
                             "提供后统计表情 acc1/acc5")
    parser.add_argument("--fallback-whole", action="store_true",
                        help="未检测到人脸时把整张图当作一张脸")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--age-older-threshold", type=float, default=None,
                        help="判定为 older(中老年) 的概率阈值，默认读取 ONNX 元数据(0.55)")
    return parser.parse_args()


def read_image(path: Path):
    """支持 Unicode 路径的读图"""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def iter_images(target: Path):
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*") if p.suffix.lower() in EXTS)


def put(image, text, org, scale, color, thickness=2):
    """黑描边文字，color 为 BGR"""
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 4, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def overlap_area(rect, box):
    """两个矩形的交集面积，用于标签避让评分"""
    width = min(rect[2], box[2]) - max(rect[0], box[0])
    height = min(rect[3], box[3]) - max(rect[1], box[1])
    return max(0, width) * max(0, height)


def draw_face(image, box, lines, color, x_limits=None, avoid_boxes=None):
    """画人脸框和自适应文字块（小图自动缩小/换行）

    参数:
        x_limits: 可选 (left, right)，标签块允许使用的水平范围；
                  默认使用整幅图像宽度。
        avoid_boxes: 可选，需要避让的其他人脸框；标签优先放在
                     框上方，若会压到其它人脸则改放框下方。

    返回:
        标签块矩形 (x1, y1, x2, y2)，供上层做碰撞检查。
    """
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)

    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    image_width = image.shape[1]
    if x_limits is None:
        left, right = 0, image_width
    else:
        left, right = (int(round(value)) for value in x_limits)
        # 人脸很多时列宽可能退化，夹到图像范围内避免负宽度
        left = max(0, min(image_width, left))
        right = max(0, min(image_width, right))
    usable_width = max(1, right - left)
    # 列内留出边距，避免相邻两列的标签块贴在一起
    max_width = max(60, usable_width - LABEL_GAP)

    # 兼容纯字符串行和 (文本, 颜色) 行
    normalized = []
    for item in lines:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            normalized.append((str(item[0]), item[1]))
        else:
            normalized.append((str(item), color))

    def width_of(text, scale):
        return cv2.getTextSize(text, font, scale, thickness)[0][0]

    scale = LABEL_MAX_SCALE
    while (scale > LABEL_MIN_SCALE
           and max(width_of(text, scale) for text, _ in normalized) > max_width):
        scale -= 0.05

    wrapped = []
    for text, line_color in normalized:
        if width_of(text, scale) <= max_width:
            wrapped.append((text, line_color))
            continue
        current = ""
        for word in text.split(" "):
            candidate = f"{current} {word}".strip()
            if not current or width_of(candidate, scale) <= max_width:
                current = candidate
            else:
                wrapped.append((current, line_color))
                current = word
        if current:
            wrapped.append((current, line_color))

    line_height = max(16, int(34 * scale / 1.1))
    # 块宽不能超过可用列宽，否则会压到相邻列
    block_w = min(max(width_of(text, scale) for text, _ in wrapped) + 10,
                  usable_width)
    block_h = line_height * len(wrapped) + 8
    text_x = max(left, min(x1, right - block_w))
    text_x = max(0, min(text_x, image_width - block_w))

    # 候选位置按优先级排列：框上方优先，其次框下方
    candidates = []
    if y1 - block_h - 6 >= 0:
        candidates.append(y1 - 6)
    if y2 + block_h + 6 <= image.shape[0]:
        candidates.append(y2 + block_h + 6)
    if not candidates:
        # 上下空间都不够时夹到图内，保证文字仍然可见
        candidates.append(max(block_h, min(image.shape[0],
                                           y2 + block_h + 6)))

    def overlap_with_other_faces(text_y):
        rect = (text_x, text_y - block_h, text_x + block_w, text_y)
        return sum(overlap_area(rect, other) for other in (avoid_boxes or ()))

    # 重叠面积相同时保留更靠前的候选（即框上方）
    text_y = min(candidates, key=overlap_with_other_faces)

    cv2.rectangle(image, (text_x, text_y - block_h), (text_x + block_w, text_y),
                  (0, 0, 0), -1)
    for index, (text, line_color) in enumerate(wrapped):
        baseline = text_y - block_h + line_height * (index + 1) - 4
        put(image, text, (text_x + 5, baseline), scale, line_color, thickness)
    return text_x, text_y - block_h, text_x + block_w, text_y


def draw_faces(image, items):
    """批量绘制人脸框与标签：按水平顺序分列，避免标签互相压盖

    参数:
        items: 每项为 {"box": 人脸框, "lines": 文字行, "color": 颜色}

    返回:
        每张脸的标签块矩形，顺序与 items 一致。
    """
    count = len(items)
    if count == 0:
        return []

    # 按人脸中心 x 排序后均分列宽；每列只放一张脸的标签，
    # 标签块宽度限制在本列内，因此多张脸也不会横向重叠。
    width = image.shape[1]
    column_width = width / count
    order = sorted(range(count),
                   key=lambda index: (items[index]["box"][0]
                                      + items[index]["box"][2]))

    rects = [None] * count
    for rank, index in enumerate(order):
        left = rank * column_width + LABEL_GAP
        right = (rank + 1) * column_width - LABEL_GAP
        item = items[index]
        avoid_boxes = [other["box"] for other_index, other in enumerate(items)
                       if other_index != index]
        rects[index] = draw_face(image, item["box"], item["lines"],
                                 item["color"], x_limits=(left, right),
                                 avoid_boxes=avoid_boxes)
    return rects


def load_db(db_path: Path):
    """读取身份向量，校验模型一致性"""
    conn = sqlite3.connect(str(db_path))
    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    rows = conn.execute("SELECT name, embedding FROM faces").fetchall()
    conn.close()
    if not rows:
        raise SystemExit(f"库里没有向量: {db_path}")
    model_name = meta.get("model", "")
    if not model_name.startswith("edge_"):
        raise SystemExit(f"数据库 model={model_name}，不是边缘端模型建的；"
                         f"请先运行 edge_faceid_db/edge_build_db.py")
    names = [row[0] for row in rows]
    vectors = np.stack([np.frombuffer(row[1], np.float32) for row in rows])
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return names, vectors, meta


def image_relative_path(path: Path, image_root: Path):
    """图片相对 imagefolder 根目录的路径；单文件输入或不在根目录下时返回 None"""
    if not image_root.is_dir():
        return None
    try:
        relative = os.path.relpath(os.path.abspath(path),
                                   os.path.abspath(image_root))
    except ValueError:
        return None
    if relative.startswith(".."):
        return None
    return relative.replace(os.sep, "/")


def face_lines(identity, score, known, age_group, sex, sex_prob,
               expression, expression_prob, age_prob=None):
    color = GREEN if known else ORANGE
    age_text = format_age_group(age_group, age_prob, gender=sex)
    lines = [
        (f"rec: {identity} {score:.3f}", color),
        (f"age: {age_text}  sex: {sex} ({sex_prob:.2f})", GRAY),
        (f"expr: {expression} {expression_prob:.2f}", GRAY),
    ]
    return lines


def metrics_block(records, threshold, backend, db_path, image_path, db_vectors):
    labeled = [r for r in records if r["truth"] != "-"]
    detected_labeled = [r for r in labeled if r["status"] != "no_face"]
    genuine = np.array([r["genuine"] for r in detected_labeled
                        if r["genuine"] is not None], np.float32)
    impostor = np.array([r["impostor"] for r in detected_labeled
                         if r["impostor"] is not None], np.float32)

    def stats(values):
        if len(values) == 0:
            return {"count": 0}
        return {"count": int(len(values)),
                "mean": float(np.mean(values)), "std": float(np.std(values)),
                "p5": float(np.percentile(values, 5)),
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
                "min": float(np.min(values)), "max": float(np.max(values))}

    top1 = (float(np.mean([r["best_name"] == r["truth"] for r in detected_labeled]))
            if detected_labeled else None)
    if labeled:
        accept = float(np.mean([r["status"] == "known" and r["best_name"] == r["truth"]
                                for r in labeled]))
        fnir_system = 1.0 - accept
    else:
        accept = None
        fnir_system = None
    fnir_threshold = float(np.mean(genuine < threshold)) if len(genuine) else None
    fdir_proxy = float(np.mean(impostor >= threshold)) if len(impostor) else None

    eer, eer_threshold = None, None
    if len(genuine) and len(impostor):
        thresholds = np.linspace(0.0, 1.0, 1001)
        fnirs = np.array([np.mean(genuine < t) for t in thresholds])
        fdirs = np.array([np.mean(impostor >= t) for t in thresholds])
        index = int(np.argmin(np.abs(fnirs - fdirs)))
        eer = float((fnirs[index] + fdirs[index]) / 2.0)
        eer_threshold = float(thresholds[index])

    return {
        "backend": backend,
        "db": str(db_path),
        "images": str(image_path),
        "db_vectors": db_vectors,
        "n_targets": len(records),
        "labeled": len(labeled),
        "counts": {
            "known": sum(r["status"] == "known" for r in records),
            "unknown": sum(r["status"] == "unknown" for r in records),
            "no_face": sum(r["status"] == "no_face" for r in records),
        },
        "threshold": threshold,
        "top1_closed": top1,
        "accept_accuracy": accept,
        "fnir_system": fnir_system,
        "fnir_threshold": fnir_threshold,
        "fdir_proxy": fdir_proxy,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "genuine_scores": stats(genuine),
        "impostor_scores": stats(impostor),
        "notes": {
            "top1_closed": "argmax 命中真值的比例（仅检测到人脸的已标注样本）",
            "accept_accuracy": "status=known 且 identity=真值的比例（no_face/unknown 视为失败）",
            "fnir_system": "1 - accept_accuracy，本人未被正确放行的比例",
            "fnir_threshold": "检测到人脸后，同一人最高分低于阈值的比例",
            "fdir_proxy": "检测到人脸后，非目标模板最高分 >= 阈值的比例（无 impostor 样本时的代理指标）",
        },
    }


def main():
    args = parse_args()
    db_path = Path(args.db)
    onnx_path = Path(args.onnx)
    det_onnx_path = Path(args.det_onnx)
    if not db_path.exists():
        raise SystemExit(f"数据库不存在: {db_path}")
    if not onnx_path.exists():
        raise SystemExit(f"ONNX 模型不存在: {onnx_path}")
    if not det_onnx_path.exists():
        raise SystemExit(f"检测模型不存在: {det_onnx_path}")

    names, vectors, _ = load_db(db_path)
    image_root = Path(args.images)
    if (args.age_gender_labels or args.expression_labels) and not image_root.is_dir():
        raise SystemExit("标签评估需要 --images 指向 imagefolder 根目录")
    age_gender_labels, age_gender_stats = {}, None
    expression_labels, expression_stats = {}, None
    if args.age_gender_labels:
        age_gender_labels, age_gender_stats = load_age_gender_labels(
            args.age_gender_labels, image_root)
        print(f"年龄性别标签匹配 {age_gender_stats['used_rows']} 条")
    if args.expression_labels:
        expression_labels, expression_stats = load_expression_labels(
            args.expression_labels, image_root)
        print(f"表情标签匹配 {expression_stats['used_rows']} 条")
    targets = iter_images(image_root)
    if args.n and args.n < len(targets):
        targets = random.Random(args.seed).sample(targets, args.n)

    detector = YunetOnnxDetector(det_onnx_path, score_thresh=args.min_score)
    edge = EdgeOnnxRecognizer(onnx_path, age_older_threshold=args.age_older_threshold)

    out_dir = Path(args.out)
    annotated_dir = out_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    print(f"库内 {len(names)} 条向量   阈值 {args.threshold:.2f}   处理 {len(targets)} 张\n")
    records = []

    for path in targets:
        image = read_image(path)
        if image is None:
            print(f"{path.name}  读取失败")
            continue

        # 识别真值 = imagefolder 图片所在文件夹名，不再依赖文件名前缀映射
        relative_path = image_relative_path(path, image_root)
        truth = folder_identity(relative_path)
        gt_age, gt_gender = (age_gender_labels.get(relative_path, (None, None))
                             if relative_path else (None, None))
        gt_expr = (expression_labels.get(relative_path)
                   if relative_path else None)
        faces = sorted(detector.detect(image), key=lambda f: -float(
            (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
        faces = [f for f in faces if float(f.det_score) >= args.min_score]

        if not faces and args.fallback_whole:
            print(f"{path.name}  未检测到人脸，按 --fallback-whole 使用整图")
            height, width = image.shape[:2]
            primary_box = np.array([0, 0, width, height], np.float32)
            primary_crop = cv2.resize(image, (112, 112))
            face_items = [(primary_box, primary_crop, 0.0, None)]
        else:
            face_items = []
            for face in faces:
                crop = norm_crop(image, face.kps, 112)
                face_items.append((face.bbox, crop, float(face.det_score), face.kps))

        record = {"file": path.name, "img": image, "face": None, "det": 0.0,
                  "identity": "unknown", "best_name": "-", "score": 0.0,
                  "status": "no_face", "sex": "-", "age_group": "-", "age_prob": "-",
                  "expression": "-", "expr_conf": None, "truth": truth or "-",
                  "genuine": None, "impostor": None, "face_count": len(face_items),
                  "rel": relative_path, "gt_age": gt_age, "gt_gender": gt_gender,
                  "gt_expr": gt_expr, "pred_gender": "-", "pred_age_group": "-",
                  "pred_expr_index": None, "pred_expr_top5": None}

        if not face_items:
            print(f"{path.name:<36} truth={truth or '-':<8} 没检测到人脸")
            put(image, "det: no face", (44, 100), 2.0, ORANGE, 3)
        else:
            primary = None
            draw_items = []
            for index, (box, crop, det_score, keypoints) in enumerate(face_items):
                result = edge.analyze_from_crop(crop)
                embedding = result["embedding"]
                sims = vectors @ embedding
                best = names[int(sims.argmax())]
                score = float(sims.max())
                known = score >= args.threshold
                age_group = result["age_group"]
                age_prob = result["age_prob"]

                if primary is None:
                    same = np.array([name == truth for name in names]) if truth else None
                    genuine = float(sims[same].max()) if same is not None and same.any() else None
                    impostor = (float(sims[~same].max())
                                if same is not None and (~same).any() else None)
                    primary = {"box": box, "det": det_score, "best": best,
                               "score": score, "known": known, "result": result,
                               "genuine": genuine, "impostor": impostor,
                               "keypoints": keypoints, "age_group": age_group,
                               "age_prob": age_prob,
                               "expr_index": result["expression_index"],
                               "expr_top5": result["expression_top5_index"]}

                lines = face_lines(best if known else "unknown", score, known,
                                   age_group, result["gender"],
                                   result["gender_prob"], result["expression"],
                                   result["expression_prob"], age_prob=age_prob)
                det_text = ("det: fallback" if det_score <= 0.0
                            else f"det: face {det_score:.3f}")
                lines.insert(0, (det_text, GRAY if index else
                                 (GREEN if known else ORANGE)))
                color = GREEN if known else ORANGE
                if keypoints is not None:
                    for x, y in keypoints:
                        cv2.circle(image, (int(x), int(y)), 7, YELLOW, -1, cv2.LINE_AA)
                        cv2.circle(image, (int(x), int(y)), 7, (0, 0, 0), 1, cv2.LINE_AA)
                draw_items.append({"box": box, "lines": lines, "color": color})

            # 汇总所有脸后再布局，才能按列分配宽度、避免标签互相压盖
            draw_faces(image, draw_items)

            if primary is not None:
                record.update(
                    face=primary["box"], det=primary["det"],
                    identity=primary["best"] if primary["known"] else "unknown",
                    best_name=primary["best"], score=primary["score"],
                    status="known" if primary["known"] else "unknown",
                    sex=primary["result"]["gender"],
                    age_group=primary["age_group"],
                    age_prob=f"{primary['age_prob']:.4f}",
                    expression=primary["result"]["expression"],
                    expr_conf=primary["result"]["expression_prob"],
                    genuine=primary["genuine"], impostor=primary["impostor"],
                    pred_gender=primary["result"]["gender"],
                    pred_age_group=primary["age_group"],
                    pred_expr_index=primary["expr_index"],
                    pred_expr_top5=primary["expr_top5"])
                age_text = format_age_group(record["age_group"], primary["age_prob"],
                                            record["sex"])
                print(f"{path.name:<36} truth={truth or '-':<8} face{len(face_items)}  "
                      f"det={record['det']:.3f}  {record['best_name']}  "
                      f"{record['score']:.3f}  {record['sex']} {age_text}  "
                      f"{record['expression']}  {'识别' if primary['known'] else '低于阈值'}")

        record["img"] = image
        records.append(record)
        # 递归扫描时不同身份目录可能同名，标注图保留相对路径避免互相覆盖
        output_rel = relative_path or path.name
        annotated_path = annotated_dir / output_rel
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
            str(annotated_path))

    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "status", "identity", "best_name", "confidence",
                         "det_score", "sex", "age_group", "age_prob", "expression",
                         "expr_conf", "truth", "genuine_score", "impostor_score",
                         "face_count"])
        for r in records:
            writer.writerow([r["rel"] or r["file"], r["status"], r["identity"],
                             r["best_name"],
                             f"{r['score']:.4f}", f"{r['det']:.4f}", r["sex"], r["age_group"],
                             r["age_prob"], r["expression"],
                             "-" if r["expr_conf"] is None else f"{r['expr_conf']:.4f}",
                             r["truth"],
                             "-" if r["genuine"] is None else f"{r['genuine']:.4f}",
                             "-" if r["impostor"] is None else f"{r['impostor']:.4f}",
                             r["face_count"]])

    metrics = metrics_block(records, args.threshold, "edge_mobilenetv2_onnx",
                            db_path, Path(args.images), len(names))
    if age_gender_stats is not None or expression_stats is not None:
        acceptance = compute_acceptance_metrics(records)
        acceptance["label_stats"] = {
            "age_gender": age_gender_stats,
            "expression": expression_stats,
            "unmatched_age_gender": (
                sum(1 for record in records
                    if record["status"] != "no_face" and record["gt_age"] is None)
                if age_gender_stats is not None else None),
            "unmatched_expression": (
                sum(1 for record in records
                    if record["status"] != "no_face" and record["gt_expr"] is None)
                if expression_stats is not None else None),
        }
        metrics["acceptance"] = acceptance
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    if args.sheet and records:
        cols, cell_w, label_h = args.cols, 470, 170
        thumb_h = int(cell_w / 1.6)
        cell_h = label_h + thumb_h
        rows = (len(records) + cols - 1) // cols
        sheet = np.full((120 + rows * cell_h + 40, cols * cell_w, 3), 32, np.uint8)
        for i, r in enumerate(records):
            thumb = cv2.resize(r["img"], (cell_w, thumb_h))
            x0, y0 = (i % cols) * cell_w, 120 + (i // cols) * cell_h + label_h
            sheet[y0:y0 + thumb_h, x0:x0 + cell_w] = thumb
            color = GREEN if r["status"] == "known" else ORANGE
            cv2.rectangle(sheet, (x0, y0 - label_h), (x0 + cell_w - 5, y0 + thumb_h),
                          color, 6)
        put(sheet, f"edge_mobilenetv2  ·  {len(records)} images  ·  "
                   f"identified {metrics['counts']['known']}  ·  "
                   f"unknown {metrics['counts']['unknown']}  ·  "
                   f"no face {metrics['counts']['no_face']}  ·  "
                   f"threshold {args.threshold:.2f}",
            (30, 66), 1.35, (255, 255, 255))
        for i, r in enumerate(records):
            x0, y0 = (i % cols) * cell_w + 10, 120 + (i // cols) * cell_h
            if r["status"] == "no_face":
                cv2.putText(sheet, "det: no face", (x0, y0 + 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, ORANGE, 2, cv2.LINE_AA)
                continue
            color = GREEN if r["status"] == "known" else ORANGE
            cv2.putText(sheet, f"det: face {r['det']:.3f}", (x0, y0 + 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.66, GRAY, 2, cv2.LINE_AA)
            cv2.putText(sheet, f"rec: {r['identity']} {r['score']:.3f}", (x0, y0 + 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
            age_text = format_age_group(r["age_group"], None, r["sex"])
            cv2.putText(sheet, f"age: {age_text}  sex: {r['sex']}", (x0, y0 + 112),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.66, GRAY, 2, cv2.LINE_AA)
            cv2.putText(sheet, f"expr: {r['expression']} "
                               f"{0.0 if r['expr_conf'] is None else r['expr_conf']:.2f}",
                        (x0, y0 + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.66, GRAY,
                        2, cv2.LINE_AA)
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(
            str(out_dir / "contact_sheet.jpg"))

    counts = metrics["counts"]
    print(f"\n识别 {counts['known']}   低于阈值 {counts['unknown']}   "
          f"没检测到 {counts['no_face']}   共 {len(records)}")
    if records:
        eer_text = "-" if metrics["eer"] is None else (
            f"{metrics['eer']:.4f} @ {metrics['eer_threshold']:.3f}")
        fnir_text = "-" if metrics["fnir_threshold"] is None else (
            f"{metrics['fnir_threshold']:.4f}")
        fdir_text = "-" if metrics["fdir_proxy"] is None else (
            f"{metrics['fdir_proxy']:.4f}")
        top1_text = ("-" if metrics["top1_closed"] is None
                     else f"{metrics['top1_closed']:.4f}")
        accept_text = ("-" if metrics["accept_accuracy"] is None
                       else f"{metrics['accept_accuracy']:.4f}")
        fnir_system_text = ("-" if metrics["fnir_system"] is None
                            else f"{metrics['fnir_system']:.4f}")
        print(f"top-1 {top1_text}   accept {accept_text}   "
              f"FNIR(system) {fnir_system_text}   "
              f"FNIR@{args.threshold:.2f} {fnir_text}   FDIR(proxy) {fdir_text}   "
              f"EER {eer_text}")
    acceptance = metrics.get("acceptance")
    if acceptance:
        def format_metric(value):
            return "-" if value is None else f"{value:.4f}"

        kpi = acceptance["kpi"]
        flags = (f"[识别{'OK' if kpi['rec_pass'] else 'NO'} "
                 f"性别{'OK' if kpi['gender_pass'] else 'NO'} "
                 f"年龄{'OK' if kpi['age_pass'] else 'NO'}]")
        print(f"验收: rec_tar@1e-3 {format_metric(acceptance['rec_tar_far_1e-3'])}   "
              f"gender_acc {format_metric(acceptance['gender_acc'])}   "
              f"age_acc {format_metric(acceptance['age_acc'])}   "
              f"age_buf_acc {format_metric(acceptance['age_buf_acc'])}   "
              f"expr_acc1 {format_metric(acceptance['expr_acc1'])}   "
              f"expr_acc5 {format_metric(acceptance['expr_acc5'])}   {flags}")
        resolution = acceptance.get("rec_far_resolution")
        if resolution is not None and resolution > 1e-3:
            print(f"提示: impostor probe 仅 {acceptance['rec_impostor_count']} 个，"
                  f"FAR 分辨率 {resolution:.4f} > 1e-3，"
                  f"rec_tar@1e-3 结果偏保守")
    print(f"标注图 -> {annotated_dir.resolve()}")
    if args.sheet:
        print(f"总览   -> {(out_dir / 'contact_sheet.jpg').resolve()}")
    print(f"CSV    -> {(out_dir / 'results.csv').resolve()}")
    print(f"指标   -> {(out_dir / 'metrics.json').resolve()}")


if __name__ == "__main__":
    main()
