"""建库：用 MobileNetV2 ONNX 提特征，写入 SQLite。

流程：
    扫描 <data-dir>/<身份名>/*.jpg → YuNet 检测 + 5 点对齐
    → MobileNetV2 ONNX 提 512 维特征（L2 归一化）→ 写入 edge_faceid.db

用法：
    # 在仓库根目录运行
    python edge_faceid_db/edge_build_db.py --data-dir "D:\\Annotation\\object_detecttion\\recognition_test_data" --reset

    # 指定数据库与模型
    python edge_faceid_db/edge_build_db.py --data-dir ... --db edge_faceid_db/edge_faceid.db \
        --onnx swinface_project/output/mobilenetv2_edge/face_multitask.onnx --reset
"""

import argparse
import hashlib
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from .edge_onnx import EdgeOnnxRecognizer
    from .yunet_face import YunetOnnxDetector, norm_crop
except ImportError:  # 直接以脚本方式运行
    from edge_onnx import EdgeOnnxRecognizer
    from yunet_face import YunetOnnxDetector, norm_crop

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_DB = SCRIPT_DIR / "edge_faceid.db"
# 与 configs/edge_mobilenetv2.py 的 cfg.output 保持一致；换主干训练后用 --onnx 覆盖
DEFAULT_ONNX = (REPO_ROOT / "swinface_project" / "output" /
                "mobilenetv2_edge" / "faceid.onnx")
# YuNet 检测模型默认放在本目录，--onnx 仍指 4 任务识别模型；可用 --det-onnx 切换 n/s
DEFAULT_DET_ONNX = SCRIPT_DIR / "yunet_n_640_opset9.onnx"

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL,
    image_path TEXT    NOT NULL UNIQUE,
    det_score  REAL,
    embedding  BLOB    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_faces_name ON faces(name);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def iter_images(root: Path):
    """一级子目录名 = 身份名。"""
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(person_dir.iterdir()):
            if path.suffix.lower() in IMG_EXTS:
                yield person_dir.name, path


def main() -> int:
    parser = argparse.ArgumentParser(description="MobileNetV2 FaceID 建库")
    parser.add_argument("--data-dir", required=True, help="一级子目录名为身份名")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--onnx", default=str(DEFAULT_ONNX))
    parser.add_argument("--det-onnx", default=str(DEFAULT_DET_ONNX),
                        help="YuNet 检测模型路径（默认 edge_faceid_db/yunet_n_640_opset9.onnx）")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--reset", action="store_true", help="删掉已有库重来")
    args = parser.parse_args()

    root = Path(args.data_dir)
    if not root.is_dir():
        print(f"数据目录不存在: {root}")
        return 1
    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        print(f"ONNX 模型不存在: {onnx_path}")
        return 1
    det_onnx_path = Path(args.det_onnx)
    if not det_onnx_path.exists():
        print(f"检测模型不存在: {det_onnx_path}")
        return 1

    db_path = Path(args.db)
    if args.reset and db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    detector = YunetOnnxDetector(det_onnx_path, score_thresh=args.min_score)
    edge = EdgeOnnxRecognizer(onnx_path)
    # 模型标识从 ONNX 所在输出目录名派生，换主干后无需再改这里
    model_tag = f"edge_{onnx_path.parent.name}_onnx"

    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.execute("INSERT OR REPLACE INTO meta VALUES ('model', ?)", (model_tag,))
    conn.execute("INSERT OR REPLACE INTO meta VALUES ('dim', '512')")
    conn.execute("INSERT OR REPLACE INTO meta VALUES ('align', 'arcface112')")
    conn.execute("INSERT OR REPLACE INTO meta VALUES ('backend', 'onnx')")
    print(f"建库模型: {onnx_path}（input_grayscale={edge.input_grayscale}）")

    start = time.time()
    stat = {}
    seen_hash = {}
    skipped = []
    for person, path in iter_images(root):
        st = stat.setdefault(person, {"ok": 0, "dup": 0, "noface": 0, "low": 0})

        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest in seen_hash:
            st["dup"] += 1
            skipped.append(f"{path.name}: 与 {seen_hash[digest]} 字节相同")
            continue
        seen_hash[digest] = path.name

        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            st["noface"] += 1
            skipped.append(f"{path.name}: 读图失败")
            continue

        faces = detector.detect(image)
        if not faces:
            st["noface"] += 1
            skipped.append(f"{path.name}: 未检出人脸")
            continue
        # 车载场景可能有多张脸，取面积最大的那个
        face = max(faces, key=lambda item: float((item.bbox[2] - item.bbox[0])
                                                 * (item.bbox[3] - item.bbox[1])))
        if face.det_score < args.min_score:
            st["low"] += 1
            skipped.append(f"{path.name}: 检测分过低 {face.det_score:.2f}")
            continue

        crop = norm_crop(image, face.kps, 112)
        embedding = edge.analyze_from_crop(crop)["embedding"]
        conn.execute(
            "INSERT OR REPLACE INTO faces(name, image_path, det_score, embedding) VALUES (?,?,?,?)",
            (person, str(path), float(face.det_score), embedding.tobytes()),
        )
        st["ok"] += 1

    conn.commit()
    total = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    elapsed = time.time() - start
    print(f"\n库: {db_path.resolve()}   共 {total} 条向量   耗时 {elapsed:.1f}s")
    print(f"{'身份':<12}{'入库':>6}{'重复':>6}{'无脸':>6}{'低分':>6}")
    for name, st in stat.items():
        print(f"{name:<12}{st['ok']:>6}{st['dup']:>6}{st['noface']:>6}{st['low']:>6}")
    if skipped:
        print("\n跳过明细:")
        for line in skipped:
            print("  -", line)
    conn.close()
    return 0 if total else 1


if __name__ == "__main__":
    raise SystemExit(main())
