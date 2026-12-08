"""MobileNetV2 边缘端 4 任务 ONNX 封装

用于建库/识别脚本替换 insightface 的识别模型：
    - 检测仍由 insightface 完成，本模块只负责 5 点对齐后的特征与属性推理；
    - 输入 112×112、归一化到 [-1, 1]；
    - 灰度开关从 ONNX 元数据 input_grayscale 读取，与训练配置
      config.input_grayscale 一致；开启时先转灰度再复制 3 通道；
    - 输出 512 维 embedding（已 L2 归一化）、年龄、性别、表情。
"""

import cv2
import numpy as np
import onnxruntime as ort
from insightface.utils import face_align

EXPRESSION_NAMES = ["Surprise", "Fear", "Disgust", "Happiness",
                    "Sadness", "Anger", "Neutral"]
GENDER_NAMES = ["male", "female"]


def softmax(logits):
    """数值稳定的 softmax"""
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class EdgeOnnxRecognizer:
    """MobileNetV2 边缘端 ONNX 推理器"""

    def __init__(self, onnx_path, image_size=112):
        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.image_size = image_size
        # 灰度开关随模型走：导出时写入 ONNX 元数据，旧模型缺省按 RGB
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.input_grayscale = metadata.get("input_grayscale", "0") == "1"

    def _align(self, image, face):
        """按 5 点关键点对齐裁剪"""
        return face_align.norm_crop(image, landmark=face.kps,
                                    image_size=self.image_size)

    def _blob(self, crop):
        """BGR 裁剪 → NCHW float32 [-1, 1]

        input_grayscale 时用 cv2 的亮度公式转单通道再复制 3 通道，
        系数与训练侧 PIL convert("L") 相同（0.299R+0.587G+0.114B），
        逐像素最大差异 1（取整方式不同）。
        """
        if self.input_grayscale:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            image = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            image = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        scaled = image.astype(np.float32) / 255.0
        blob = (scaled - 0.5) / 0.5
        return np.transpose(blob, (2, 0, 1))[None]

    def analyze(self, image, face):
        """对整图 + insightface Face 对象做对齐后推理"""
        return self.analyze_from_crop(self._align(image, face))

    def analyze_from_crop(self, crop):
        """对已对齐裁剪图直接推理，返回 embedding 与属性字典"""
        outputs = self.session.run(
            ["embedding", "age", "gender", "expression"],
            {self.input_name: self._blob(crop)})

        embedding = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if norm > 1e-12:
            embedding = embedding / norm

        age = float(np.asarray(outputs[1]).reshape(-1)[0])
        gender_probs = softmax(outputs[2])
        gender_index = int(np.argmax(gender_probs))
        expression_probs = softmax(outputs[3])
        expression_order = np.argsort(expression_probs)[::-1][:3]
        expression_top3 = [(EXPRESSION_NAMES[int(i)], float(expression_probs[int(i)]))
                           for i in expression_order]

        return {
            "embedding": embedding,
            "age": age,
            "gender": GENDER_NAMES[gender_index],
            "gender_prob": float(gender_probs[gender_index]),
            "expression": EXPRESSION_NAMES[int(expression_order[0])],
            "expression_prob": float(expression_probs[int(expression_order[0])]),
            "expression_top3": expression_top3,
        }
