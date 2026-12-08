"""FaceID 推理：整图检测 → 112 对齐 → MobileNetV2 ONNX 4 任务 → 1:N → 可视化

输入整张图（或单张已裁剪人脸），输出：
    outputs/annotated/*.jpg   每个输入图的人脸框 + 识别/属性标注
    outputs/results.csv       逐图结果与相似度
    outputs/metrics.json       top-1、FNIR/FDIR、EER、相似度分布
    outputs/contact_sheet.jpg 可选总览图（--sheet）

用法：
    python faceid_infer.py --images "D:\\某文件夹"
    python faceid_infer.py --images car.jpg --out outputs
    python faceid_infer.py --images test.jpg --fallback-whole
"""

import argparse
import csv
import json
import math
import random
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from faceid_db.edge_onnx import EXPRESSION_NAMES, EdgeOnnxRecognizer

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GREEN = (0, 200, 0)
ORANGE = (255, 150, 0)
GRAY = (190, 190, 190)
YELLOW = (0, 255, 255)
LABEL_GAP = 8          # 标签块与分列边界之间的留白（像素）
LABEL_MAX_SCALE = 1.1  # 标签文字最大字号
LABEL_MIN_SCALE = 0.35  # 标签文字最小字号，再小就不可读
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DB = REPO_ROOT / "faceid_db" / "faceid_edge.db"
DEFAULT_ONNX = (REPO_ROOT / "swinface_project" / "output" /
                "mobilenetv2_edge" / "faceid.onnx")

# 年龄回归值 → 展示区间：儿童单独细分，成人按十年分段。
# 段边界用半开区间 [low, high)，与整数年龄的直觉一致（2.9 岁仍属于 0-2）。
# 模型验证集 age MAE 约 5.8 岁，成人段宽小于 10 岁没有实际区分意义。
AGE_BINS = (
    (0.0, 3.0, "0-2"),
    (3.0, 10.0, "3-9"),
    (10.0, 20.0, "10-19"),
    (20.0, 30.0, "20-29"),
    (30.0, 40.0, "30-39"),
    (40.0, 50.0, "40-49"),
    (50.0, 60.0, "50-59"),
    (60.0, float("inf"), "60+"),
)


def format_age_range(age):
    """把回归年龄包装成展示区间；异常值夹到首尾段，NaN 返回 '-'"""
    value = float(age)
    if not math.isfinite(value):
        return "-"
    if value < AGE_BINS[0][0]:
        return AGE_BINS[0][2]
    for low, high, label in AGE_BINS:
        if low <= value < high:
            return label
    return AGE_BINS[-1][2]


def parse_args():
    parser = argparse.ArgumentParser(description="MobileNetV2 FaceID 单文件推理")
    parser.add_argument("--images", required=True, help="图片或文件夹")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--onnx", default=str(DEFAULT_ONNX))
    parser.add_argument("--n", type=int, default=0, help="随机抽 N 张，0=全部")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.80,
                        help="余弦相似度阈值；需按实际数据标定，默认取 EER 附近")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--sheet", action="store_true", help="额外拼一张总览图")
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--prefix-map",
                        default="02:person_1,03:person_2,04:person_3,05:person_4,06:person_5",
                        help="文件名前缀到身份名的映射；空字符串表示不做真值统计")
    parser.add_argument("--fallback-whole", action="store_true",
                        help="未检测到人脸时把整张图当作一张脸")
    parser.add_argument("--det-model", default="buffalo_s")
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--age-range", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="年龄同时显示年龄段，默认开启；--no-age-range 只显示回归值")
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
    if "edge_mobilenetv2" not in model_name:
        raise SystemExit(f"数据库 model={model_name}，不是 MobileNetV2 建的；"
                         f"请先运行 faceid_db/build_db.py")
    names = [row[0] for row in rows]
    vectors = np.stack([np.frombuffer(row[1], np.float32) for row in rows])
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return names, vectors, meta


def parse_prefix_map(text):
    mapping = {}
    if text:
        for item in text.split(","):
            if ":" in item:
                key, value = item.split(":", 1)
                mapping[key.strip()] = value.strip()
    return mapping


def face_lines(identity, score, known, age, sex, sex_prob,
               expression, expression_prob, age_range=None):
    color = GREEN if known else ORANGE
    # 开启年龄段时只显示区间，关闭时才显示回归值，两者不同时出现
    age_text = age_range if age_range is not None else f"{age:.1f}"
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
    if not db_path.exists():
        raise SystemExit(f"数据库不存在: {db_path}")
    if not onnx_path.exists():
        raise SystemExit(f"ONNX 模型不存在: {onnx_path}")

    names, vectors, _meta = load_db(db_path)
    prefix_map = parse_prefix_map(args.prefix_map)
    targets = iter_images(Path(args.images))
    if args.n and args.n < len(targets):
        targets = random.Random(args.seed).sample(targets, args.n)

    app = FaceAnalysis(name=args.det_model, allowed_modules=["detection"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(args.det_size, args.det_size))
    edge = EdgeOnnxRecognizer(onnx_path)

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

        truth = prefix_map.get(path.name.split("-")[0]) if prefix_map else None
        faces = sorted(app.get(image), key=lambda f: -float(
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
                from insightface.utils import face_align
                crop = face_align.norm_crop(image, landmark=face.kps, image_size=112)
                face_items.append((face.bbox, crop, float(face.det_score), face.kps))

        record = {"file": path.name, "img": image, "face": None, "det": 0.0,
                  "identity": "unknown", "best_name": "-", "score": 0.0,
                  "status": "no_face", "sex": "-", "age": "-", "age_range": "-",
                  "expression": "-", "expr_conf": None, "truth": truth or "-",
                  "genuine": None, "impostor": None, "face_count": len(face_items)}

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
                age_range = (format_age_range(result["age"])
                             if args.age_range else None)

                if primary is None:
                    same = np.array([name == truth for name in names]) if truth else None
                    genuine = float(sims[same].max()) if same is not None and same.any() else None
                    impostor = (float(sims[~same].max())
                                if same is not None and (~same).any() else None)
                    primary = {"box": box, "det": det_score, "best": best,
                               "score": score, "known": known, "result": result,
                               "genuine": genuine, "impostor": impostor,
                               "keypoints": keypoints, "age_range": age_range}

                lines = face_lines(best if known else "unknown", score, known,
                                   result["age"], result["gender"],
                                   result["gender_prob"], result["expression"],
                                   result["expression_prob"], age_range=age_range)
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
                    age=f"{primary['result']['age']:.1f}",
                    age_range=primary["age_range"] or "-",
                    expression=primary["result"]["expression"],
                    expr_conf=primary["result"]["expression_prob"],
                    genuine=primary["genuine"], impostor=primary["impostor"])
                age_text = (record["age"] if record["age_range"] == "-"
                            else record["age_range"])
                print(f"{path.name:<36} truth={truth or '-':<8} face{len(face_items)}  "
                      f"det={record['det']:.3f}  {record['best_name']}  "
                      f"{record['score']:.3f}  {record['sex']} {age_text}  "
                      f"{record['expression']}  {'识别' if primary['known'] else '低于阈值'}")

        record["img"] = image
        records.append(record)
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
            str(annotated_dir / path.name))

    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "status", "identity", "best_name", "confidence",
                         "det_score", "sex", "age", "age_range", "expression",
                         "expr_conf", "truth", "genuine_score", "impostor_score",
                         "face_count"])
        for r in records:
            writer.writerow([r["file"], r["status"], r["identity"], r["best_name"],
                             f"{r['score']:.4f}", f"{r['det']:.4f}", r["sex"], r["age"],
                             r["age_range"], r["expression"],
                             "-" if r["expr_conf"] is None else f"{r['expr_conf']:.4f}",
                             r["truth"],
                             "-" if r["genuine"] is None else f"{r['genuine']:.4f}",
                             "-" if r["impostor"] is None else f"{r['impostor']:.4f}",
                             r["face_count"]])

    metrics = metrics_block(records, args.threshold, "edge_mobilenetv2_onnx",
                            db_path, Path(args.images), len(names))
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
            age_text = r["age"] if r["age_range"] == "-" else r["age_range"]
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
    print(f"标注图 -> {annotated_dir.resolve()}")
    if args.sheet:
        print(f"总览   -> {(out_dir / 'contact_sheet.jpg').resolve()}")
    print(f"CSV    -> {(out_dir / 'results.csv').resolve()}")
    print(f"指标   -> {(out_dir / 'metrics.json').resolve()}")


if __name__ == "__main__":
    main()
