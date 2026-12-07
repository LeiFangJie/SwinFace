"""整图 4 任务推理 + 人脸框可视化 + 1:N 比对

流程：
    1. insightface（默认 buffalo_s）检测人脸并取 5 点关键点；
    2. 按关键点对齐裁剪到 112×112，送入 4 任务模型；
    3. 在原图上画框，并显示年龄、性别、表情 top-3、1:N 身份与相似度；
    4. 结果保存到 outputs/<图片名>_viz.jpg。

用法：
    python inference_visualize.py --weight output/mobilenetv2_edge/best_model.pt --img car.jpg
    python inference_visualize.py --weight output/mobilenetv2_edge/best_model.pt --img car.jpg \
        --gallery gallery_dir
    python inference_visualize.py --weight output/mobilenetv2_edge/face_multitask.onnx \
        --img car.jpg --backend onnx

gallery 目录结构（1:N 可选）：
    gallery/
        Alice/  a1.jpg a2.jpg ...
        Bob/    b1.jpg ...
"""

import argparse
import os

import cv2
import numpy as np
import torch

from inference_edge import EXPRESSION_NAMES, GENDER_NAMES, _softmax


def parse_args():
    parser = argparse.ArgumentParser(description="边缘端 4 任务整图推理与可视化")
    parser.add_argument("--config", type=str, default="configs/config_mobilenetv2")
    parser.add_argument("--weight", type=str, required=True)
    parser.add_argument("--img", type=str, required=True)
    parser.add_argument("--backend", type=str, default="pytorch",
                        choices=["pytorch", "onnx"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--det-model", type=str, default="buffalo_s",
                        help="insightface 检测模型名（buffalo_s / buffalo_l）")
    parser.add_argument("--gallery", type=str, default=None,
                        help="1:N 注册目录，子目录名即身份名")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--match-threshold", type=float, default=None,
                        help="余弦相似度阈值；低于该值显示 Unknown")
    parser.add_argument("--fallback-whole", action="store_true",
                        help="未检测到人脸时把整张图当作一张脸（适合已裁剪人脸图）")
    return parser.parse_args()


def load_pytorch_model(config_path, weight_path, device):
    """加载 PyTorch 模型，返回 eval 模式模型"""
    from model import build_model
    from utils.utils_config import get_config

    cfg = get_config(config_path)
    cfg.pretrained = False
    model = build_model(cfg).to(device)
    checkpoint = torch.load(weight_path, map_location="cpu")
    model.load_state_dict(checkpoint.get("state_dict_model", checkpoint))
    model.set_output_type("Tuple")
    model.eval()
    return model


def load_onnx_session(weight_path):
    """加载 ONNX 会话"""
    import onnxruntime as ort
    return ort.InferenceSession(weight_path, providers=["CPUExecutionProvider"])


def build_detector(model_name):
    """构建 insightface 检测器（CPU）"""
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name=model_name, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def align_face(image, keypoints, image_size=112):
    """按 5 点关键点把人脸对齐裁剪到 image_size"""
    from insightface.utils import face_align
    return face_align.norm_crop(image, landmark=keypoints, image_size=image_size)


def to_input_tensor(face_bgr, image_size=112):
    """BGR 人脸裁剪 → NCHW float32 [-1, 1]"""
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (image_size, image_size))
    array = rgb.astype(np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return np.transpose(array, (2, 0, 1))[None]


def infer(backend, model, face_bgr, device):
    """返回 (embedding, age, gender_logits, expression_logits)"""
    tensor = to_input_tensor(face_bgr)
    if backend == "pytorch":
        with torch.no_grad():
            outputs = model(torch.from_numpy(tensor).to(device))
        return [output.detach().cpu().numpy() for output in outputs]
    return model.run(["embedding", "age", "gender", "expression"], {"input": tensor})


def normalize(vector):
    """L2 归一化"""
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-12 else vector


def image_files(directory):
    """列出目录下的图片文件"""
    extensions = (".jpg", ".jpeg", ".png", ".bmp")
    return [os.path.join(directory, name) for name in sorted(os.listdir(directory))
            if name.lower().endswith(extensions)]


def build_gallery(gallery_dir, detector, backend, model, device):
    """构建 1:N 模板：每人多张图取平均 embedding 后归一化"""
    templates = []
    for person in sorted(os.listdir(gallery_dir)):
        person_dir = os.path.join(gallery_dir, person)
        if not os.path.isdir(person_dir):
            continue
        embeddings = []
        for path in image_files(person_dir):
            image = cv2.imread(path)
            if image is None:
                print(f"[gallery] 跳过无法读取的图片: {path}")
                continue
            faces = detector.get(image)
            if faces:
                face = max(faces, key=lambda item: (item.bbox[2] - item.bbox[0])
                           * (item.bbox[3] - item.bbox[1]))
                crop = align_face(image, face.kps)
            else:
                # 已对齐裁剪的注册图可能检测不到，直接缩放兜底
                crop = cv2.resize(image, (112, 112))
            outputs = infer(backend, model, crop, device)
            embeddings.append(normalize(outputs[0]))
        if embeddings:
            templates.append((person, normalize(np.mean(embeddings, axis=0))))
            print(f"[gallery] {person}: {len(embeddings)} 张模板")
    return templates


def best_match(embedding, templates, threshold=None):
    """返回 (身份名, 余弦相似度)；低于阈值时身份为 Unknown"""
    if not templates:
        return None, None
    embedding = normalize(embedding)
    best_name, best_score = None, -1.0
    for name, template in templates:
        score = float(np.dot(embedding, template))
        if score > best_score:
            best_name, best_score = name, score
    if threshold is not None and best_score < threshold:
        best_name = "Unknown"
    return best_name, best_score


def topk_probabilities(logits, names, k=3):
    """返回 (名称, 概率) 的 top-k 列表"""
    probabilities = _softmax(np.asarray(logits).reshape(-1))
    order = np.argsort(probabilities)[::-1][:k]
    return [(names[index], float(probabilities[index])) for index in order]


def draw_face_result(image, box, lines):
    """在图片上画人脸框和文字块（自动缩放与换行，避免小图溢出）"""
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    max_width = max(40, image.shape[1] - 8)

    def text_width(text, scale):
        return cv2.getTextSize(text, font, scale, thickness)[0][0]

    # 先从 0.45 逐级缩小，直到最长一行能放进图片宽度
    scale = 0.45
    while scale > 0.25 and max(text_width(text, scale) for text in lines) > max_width:
        scale -= 0.05

    # 仍然放不下的长行按空格换行
    wrapped = []
    for text in lines:
        if text_width(text, scale) <= max_width:
            wrapped.append(text)
            continue
        current = ""
        for word in text.split(" "):
            candidate = f"{current} {word}".strip()
            if not current or text_width(candidate, scale) <= max_width:
                current = candidate
            else:
                wrapped.append(current)
                current = word
        if current:
            wrapped.append(current)

    line_height = max(12, int(18 * scale / 0.45))
    block_w = max(text_width(text, scale) for text in wrapped) + 8
    block_h = line_height * len(wrapped) + 6
    text_x = max(0, min(x1, image.shape[1] - block_w))

    # 优先放在框上方；上方不够时放到框内顶部
    if y1 - block_h >= 0:
        text_y = y1 - 4
    else:
        text_y = min(image.shape[0], y1 + block_h + 4)
    text_y = max(block_h, text_y)

    cv2.rectangle(image, (text_x, text_y - block_h), (text_x + block_w, text_y),
                  (0, 0, 0), -1)
    for index, text in enumerate(wrapped):
        baseline_y = text_y - block_h + line_height * (index + 1) - 4
        cv2.putText(image, text, (text_x + 4, baseline_y), font, scale,
                    (0, 255, 0), thickness, cv2.LINE_AA)


def main():
    args = parse_args()
    image = cv2.imread(args.img)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {args.img}")

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    detector = build_detector(args.det_model)
    if args.backend == "pytorch":
        model = load_pytorch_model(args.config, args.weight, device)
    else:
        model = load_onnx_session(args.weight)

    templates = []
    if args.gallery:
        templates = build_gallery(args.gallery, detector, args.backend, model, device)

    faces = detector.get(image)
    faces.sort(key=lambda item: item.bbox[0])
    detections = []
    for face in faces:
        detections.append((face.bbox, align_face(image, face.kps)))
    if not detections and args.fallback_whole:
        height, width = image.shape[:2]
        print("未检测到人脸，按 --fallback-whole 使用整张图")
        detections.append((np.array([0, 0, width, height], dtype=np.float32),
                           cv2.resize(image, (112, 112))))
    print(f"处理 {len(detections)} 张人脸")

    for index, (bbox, crop) in enumerate(detections):
        embedding, age, gender_logits, expression_logits = infer(
            args.backend, model, crop, device)

        gender_probs = _softmax(np.asarray(gender_logits).reshape(-1))
        gender_index = int(np.argmax(gender_probs))
        expression_top = topk_probabilities(expression_logits, EXPRESSION_NAMES, k=3)

        lines = []
        if args.gallery:
            name, similarity = best_match(embedding, templates, args.match_threshold)
            if name is not None:
                lines.append(f"ID: {name} ({similarity:.3f})")
        else:
            lines.append("ID: N/A (no gallery)")
        lines.append(f"Age: {float(age.reshape(-1)[0]):.1f}")
        lines.append(f"Gender: {GENDER_NAMES[gender_index]} "
                     f"({gender_probs[gender_index]:.3f})")
        expression_text = " | ".join(f"{name} {probability:.2f}"
                                     for name, probability in expression_top)
        lines.append(f"Expr: {expression_text}")

        draw_face_result(image, bbox, lines)
        print(f"[face {index}] " + " || ".join(lines))

    output_path = os.path.join(args.output_dir,
                               f"{os.path.splitext(os.path.basename(args.img))[0]}_viz.jpg")
    cv2.imwrite(output_path, image)
    print(f"可视化结果已保存: {output_path}")


if __name__ == "__main__":
    main()
