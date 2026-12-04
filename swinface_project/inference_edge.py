"""单图 4 任务推理（PyTorch / ONNX 双后端）

用法:
    python inference_edge.py --weight output/mobilenetv2_edge/best_model.pt \
        --img test.jpg --backend pytorch
    python inference_edge.py --weight output/mobilenetv2_edge/face_multitask.onnx \
        --img test.jpg --backend onnx
"""

import argparse

import cv2
import numpy as np
import torch

EXPRESSION_NAMES = ["Surprise", "Fear", "Disgust", "Happiness",
                    "Sadness", "Anger", "Neutral"]
GENDER_NAMES = ["Male", "Female"]


def preprocess(image_path, image_size=112):
    """读取并预处理单张图片为 NCHW float32（归一化到 [-1, 1]）"""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    image = cv2.resize(image, (image_size, image_size))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = np.transpose(image, (2, 0, 1)).astype(np.float32) / 255.0
    tensor = (tensor - 0.5) / 0.5
    return np.expand_dims(tensor, axis=0)


def run_pytorch(config_path, weight_path, image, device="cpu"):
    """PyTorch 后端推理，返回 (embedding, age, gender_logits, expression_logits)"""
    from model import build_model
    from utils.utils_config import get_config

    cfg = get_config(config_path)
    cfg.pretrained = False
    model = build_model(cfg).to(device)
    checkpoint = torch.load(weight_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict_model", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    model.set_output_type("Tuple")
    with torch.no_grad():
        outputs = model(torch.from_numpy(image).to(device))
    return [output.detach().cpu().numpy() for output in outputs]


def run_onnx(weight_path, image):
    """ONNX 后端推理"""
    import onnxruntime as ort

    session = ort.InferenceSession(weight_path, providers=["CPUExecutionProvider"])
    outputs = session.run(["embedding", "age", "gender", "expression"],
                          {"input": image})
    return outputs


def print_results(embedding, age, gender_logits, expression_logits):
    """打印四项任务结果"""
    embedding = np.asarray(embedding).reshape(-1)
    print(f"[Recognition] 维度: {embedding.shape[0]}，L2 范数: "
          f"{np.linalg.norm(embedding):.4f}，前 8 维: "
          f"{np.round(embedding[:8], 4).tolist()}")

    print(f"[Age] {float(age.reshape(-1)[0]):.1f} 岁")

    gender_probs = _softmax(np.asarray(gender_logits).reshape(-1))
    gender_index = int(np.argmax(gender_probs))
    print(f"[Gender] {GENDER_NAMES[gender_index]}（置信度 {gender_probs[gender_index]:.4f}）")

    expression_probs = _softmax(np.asarray(expression_logits).reshape(-1))
    expression_index = int(np.argmax(expression_probs))
    print(f"[Expression] {EXPRESSION_NAMES[expression_index]}"
          f"（置信度 {expression_probs[expression_index]:.4f}）")


def _softmax(logits):
    """数值稳定的 softmax"""
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def main():
    parser = argparse.ArgumentParser(description="边缘端 4 任务单图推理")
    parser.add_argument("--config", type=str, default="configs/config_mobilenetv2")
    parser.add_argument("--weight", type=str, required=True)
    parser.add_argument("--img", type=str, required=True)
    parser.add_argument("--backend", type=str, default="pytorch",
                        choices=["pytorch", "onnx"])
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    image_size = 112
    if args.backend == "pytorch":
        image = preprocess(args.img, image_size)
        outputs = run_pytorch(args.config, args.weight, image, device=args.device)
    else:
        image = preprocess(args.img, image_size)
        outputs = run_onnx(args.weight, image)

    print_results(*outputs)


if __name__ == "__main__":
    main()
