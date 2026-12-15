"""边缘端 4 任务 ONNX 封装

用于建库/识别脚本的 4 任务推理：
    - 检测由 YunetOnnxDetector 完成，5 点对齐由 yunet_face.norm_crop 完成，
      本模块负责 112x112 对齐裁剪图推理；
    - 输入 112x112、归一化到 [-1, 1]；
    - 灰度开关 input_grayscale 与年龄偏年轻阈值 age_older_threshold 从 ONNX 元数据读取；
    - 输出 512 维 embedding（已 L2 归一化）、年龄段（young/older）、性别、表情。
"""

import cv2
import numpy as np
import onnxruntime as ort

try:
    from .yunet_face import DetectedFace, norm_crop
except ImportError:  # 直接以脚本方式运行
    from yunet_face import DetectedFace, norm_crop

EXPRESSION_NAMES = [
    "Surprise",
    "Fear",
    "Disgust",
    "Happiness",
    "Sadness",
    "Anger",
    "Neutral",
]
GENDER_NAMES = ["male", "female"]
AGE_GROUP_NAMES = ["young", "older"]


def softmax(logits):
    """数值稳定的 softmax"""
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class EdgeOnnxRecognizer:
    """边缘端 4 任务 ONNX 推理器"""

    def __init__(self, onnx_path, image_size=112, age_older_threshold=None):
        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.image_size = image_size
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.input_grayscale = metadata.get("input_grayscale", "0") == "1"
        if age_older_threshold is not None:
            self.age_older_threshold = float(age_older_threshold)
        else:
            self.age_older_threshold = float(
                metadata.get("age_older_threshold", "0.55")
            )

    def _align(self, image, face):
        """按 5 点关键点对齐裁剪"""
        return norm_crop(image, face.kps, self.image_size)

    def _blob(self, crop):
        """BGR 裁剪 → NCHW float32 [-1, 1]"""
        if self.input_grayscale:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            image = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            image = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        scaled = image.astype(np.float32) / 255.0
        blob = (scaled - 0.5) / 0.5
        return np.transpose(blob, (2, 0, 1))[None]

    def analyze(self, image, face: DetectedFace):
        """对整图 + DetectedFace 做对齐后推理"""
        return self.analyze_from_crop(self._align(image, face))

    def analyze_from_crop(self, crop):
        """对已对齐裁剪图直接推理，返回 embedding 与属性字典"""
        outputs = self.session.run(
            ["embedding", "age", "gender", "expression"],
            {self.input_name: self._blob(crop)},
        )

        embedding = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if norm > 1e-12:
            embedding = embedding / norm

        gender_probs = softmax(outputs[2])
        gender_index = int(np.argmax(gender_probs))

        age_raw = np.asarray(outputs[1], dtype=np.float32).reshape(-1)
        if age_raw.size == 2:
            age_probs = softmax(age_raw)
            age_older_prob = float(age_probs[1])
            age_group = (
                "older" if age_older_prob >= self.age_older_threshold else "young"
            )
            age_prob = float(age_probs[1] if age_group == "older" else age_probs[0])
        else:
            # 兼容旧版 1 维连续年龄回归 ONNX
            val = float(age_raw[0])
            cutoff = 35.0 if gender_index == 0 else 45.0
            age_group = "older" if val >= cutoff else "young"
            age_older_prob = 1.0 if age_group == "older" else 0.0
            age_prob = 1.0

        expression_probs = softmax(outputs[3])
        expression_order = np.argsort(expression_probs)[::-1]
        expression_top3 = [
            (EXPRESSION_NAMES[int(i)], float(expression_probs[int(i)]))
            for i in expression_order[:3]
        ]

        return {
            "embedding": embedding,
            "age_group": age_group,
            "age_prob": age_prob,
            "age_older_prob": age_older_prob,
            "gender": GENDER_NAMES[gender_index],
            "gender_prob": float(gender_probs[gender_index]),
            "expression": EXPRESSION_NAMES[int(expression_order[0])],
            "expression_prob": float(expression_probs[int(expression_order[0])]),
            "expression_index": int(expression_order[0]),
            "expression_top3": expression_top3,
            # 供评估口径计算 top-5 准确率
            "expression_top5_index": [int(i) for i in expression_order[:5]],
        }
