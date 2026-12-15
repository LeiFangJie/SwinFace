"""YuNet 检测 + 5 点 ArcFace 对齐（部署路径，不依赖 insightface）

检测模型为 libfacedetection.train 导出的 640x640 静态 ONNX（opset9），
原生输出 bbox 与 5 点关键点；本模块同时提供检测前后处理与 112 对齐裁剪。

关键口径（必须与 libfacedetection.train 官方参考实现一致）：
    - 预处理保持长宽比缩放后放在左上角，右下补零，不直接拉伸到 640x640；
    - 输入 BGR、[0, 255]、NCHW float32，不减均值、不 swapRB；
    - 分类头输出已经过 sigmoid，得分为 cls * obj，不再额外做 sqrt；
    - 12 个输出的顺序为 cls(3) + obj(3) + bbox(3) + kps(3)。

用法：
    detector = YunetOnnxDetector("edge_faceid_db/yunet_n_640_opset9.onnx")
    for face in detector.detect(image_bgr):
        crop = norm_crop(image_bgr, face.kps, 112)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# ArcFace 112x112 标准 5 点模板（与识别模型训练时的对齐模板一致）
ARC_DST = np.array(
    [[38.2946, 51.6963],
     [73.5318, 51.5014],
     [56.0252, 71.7366],
     [41.5493, 92.3655],
     [70.7299, 92.2041]],
    dtype=np.float64,
)

DEFAULT_INPUT_SIZE = 640
STRIDES = (8, 16, 32)
KEYPOINT_COUNT = 5


@dataclass
class DetectedFace:
    """一张检测到的人脸

    属性:
        bbox: (4,) float32，原图坐标 [x1, y1, x2, y2]
        kps:  (5, 2) float32，原图坐标，顺序为画面左眼、画面右眼、鼻尖、
              画面左嘴角、画面右嘴角
        det_score: 检测得分（cls * obj）
    """

    bbox: np.ndarray
    kps: np.ndarray
    det_score: float


def umeyama_sim(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """5 点 -> 2x3 相似变换矩阵（scale + rotation + translation）"""
    count = len(src)
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_centered, dst_centered = src - src_mean, dst - dst_mean
    covariance = dst_centered.T @ src_centered / count
    u, singular_values, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:  # 反射修正，必须
        rotation = u @ np.diag([1.0, -1.0]) @ vt
        singular_values = singular_values.copy()
        singular_values[1] = -singular_values[1]
    scale = singular_values.sum() / ((src_centered ** 2).sum() / count)
    translation = dst_mean - scale * rotation @ src_mean
    matrix = np.zeros((2, 3), np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = translation
    return matrix


def norm_crop(image_bgr: np.ndarray, kps: np.ndarray, size: int = 112) -> np.ndarray:
    """按 5 点做 ArcFace 相似变换对齐，输出 size x size 的 BGR 裁剪图"""
    destination = ARC_DST * (size / 112.0)
    matrix = umeyama_sim(np.asarray(kps, dtype=np.float64), destination)
    return cv2.warpAffine(image_bgr, matrix, (size, size),
                          borderValue=(0, 0, 0))


class YunetOnnxDetector:
    """YuNet ONNX 检测器（640 静态输入）"""

    def __init__(
        self,
        onnx_path: str,
        score_thresh: float = 0.5,
        nms_thresh: float = 0.45,
        input_size: int = DEFAULT_INPUT_SIZE,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        """
        参数:
            onnx_path: YuNet opset9 ONNX 路径
            score_thresh: 检测得分阈值，低于该值的候选不参与 NMS
            nms_thresh: NMS IoU 阈值
            input_size: 模型静态输入边长；若模型输入是静态值则以其为准
            providers: ONNX Runtime providers，默认仅 CPU
        """
        self.session = ort.InferenceSession(
            str(onnx_path),
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        model_shape = self.session.get_inputs()[0].shape
        height = model_shape[2] if len(model_shape) > 2 else None
        self.input_size = int(height) if isinstance(height, int) else int(input_size)

        self.score_thresh = float(score_thresh)
        self.nms_thresh = float(nms_thresh)
        self._anchor_centers = {}

    def _centers_for(self, stride: int) -> np.ndarray:
        """按 stride 生成 anchor 中心点，坐标顺序为 (x, y)"""
        if stride not in self._anchor_centers:
            height = self.input_size // stride
            width = self.input_size // stride
            grid = np.stack(np.mgrid[:height, :width][::-1], axis=-1)
            centers = grid.astype(np.float32).reshape(-1, 2) * stride
            self._anchor_centers[stride] = centers
        return self._anchor_centers[stride]

    def _preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """保持长宽比缩放 + 左上角放置 + 右下补零，返回 NCHW blob 与缩放系数"""
        height, width = image_bgr.shape[:2]
        # 与 libfacedetection.train 官方 resize_image 一致：长边固定为 input_size，
        # 短边向下取整。不要用 scale 再乘回去，浮点误差会把长边算成 639。
        image_ratio = height / width
        if image_ratio > 1.0:
            new_height = self.input_size
            new_width = min(max(1, int(self.input_size / image_ratio)),
                            self.input_size)
        else:
            new_width = self.input_size
            new_height = min(max(1, int(self.input_size * image_ratio)),
                             self.input_size)

        resized = cv2.resize(image_bgr, (new_width, new_height),
                             interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        canvas[:new_height, :new_width] = resized

        blob = canvas.transpose(2, 0, 1).astype(np.float32)[None]
        # 使用纵向缩放系数把检测坐标映射回原图；letterbox 的横纵比例一致
        det_scale = new_height / height
        return blob, det_scale

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """cv2.dnn.NMSBoxes 封装，boxes 为 xyxy，返回保留索引"""
        if boxes.size == 0:
            return np.zeros((0,), dtype=np.int64)

        xywh = boxes[:, :4].copy()
        xywh[:, 2] = xywh[:, 2] - xywh[:, 0]
        xywh[:, 3] = xywh[:, 3] - xywh[:, 1]
        keep = cv2.dnn.NMSBoxes(
            bboxes=xywh.tolist(),
            scores=scores.tolist(),
            score_threshold=0.0,
            nms_threshold=self.nms_thresh,
            eta=1,
            top_k=5000,
        )
        if len(keep) == 0:
            return np.zeros((0,), dtype=np.int64)
        return np.asarray(keep, dtype=np.int64).reshape(-1)

    def detect(self, image_bgr: np.ndarray) -> List[DetectedFace]:
        """检测整图，返回按 NMS 结果排列的 DetectedFace 列表"""
        blob, det_scale = self._preprocess(image_bgr)
        outputs = self.session.run(None, {self.input_name: blob})

        boxes_list, kps_list, scores_list = [], [], []
        for level, stride in enumerate(STRIDES):
            # 12 个输出按 cls(3) + obj(3) + bbox(3) + kps(3) 排列
            cls = outputs[level].reshape(-1)
            obj = outputs[level + len(STRIDES)].reshape(-1)
            bbox = outputs[level + len(STRIDES) * 2].reshape(-1, 4)
            kps = outputs[level + len(STRIDES) * 3].reshape(-1, KEYPOINT_COUNT * 2)

            score = cls * obj  # 两个头都已 sigmoid
            keep = score > self.score_thresh
            if not np.any(keep):
                continue

            centers = self._centers_for(stride)[keep]
            bbox = bbox[keep]
            kps = kps[keep]
            score = score[keep]

            center_x = centers[:, 0] + bbox[:, 0] * stride
            center_y = centers[:, 1] + bbox[:, 1] * stride
            box_width = np.exp(bbox[:, 2]) * stride
            box_height = np.exp(bbox[:, 3]) * stride

            boxes_list.append(np.stack(
                [center_x - box_width / 2,
                 center_y - box_height / 2,
                 center_x + box_width / 2,
                 center_y + box_height / 2],
                axis=-1,
            ))
            kps_list.append(
                centers[:, None, :]
                + kps.reshape(-1, KEYPOINT_COUNT, 2) * stride
            )
            scores_list.append(score)

        if not scores_list:
            return []

        boxes = np.concatenate(boxes_list, axis=0)
        keypoints = np.concatenate(kps_list, axis=0)
        scores = np.concatenate(scores_list, axis=0)

        # 先统一映射回原图，再做 NMS（与官方参考实现顺序一致）
        boxes = boxes / det_scale
        keypoints = keypoints / det_scale
        keep = self._nms(boxes, scores)

        return [
            DetectedFace(
                bbox=boxes[index].astype(np.float32),
                kps=keypoints[index].astype(np.float32),
                det_score=float(scores[index]),
            )
            for index in keep
        ]

    def detect_and_align(
        self, image_bgr: np.ndarray, size: int = 112
    ) -> List[Tuple[DetectedFace, np.ndarray]]:
        """检测并直接返回 (DetectedFace, 对齐裁剪图) 列表"""
        return [
            (face, norm_crop(image_bgr, face.kps, size))
            for face in self.detect(image_bgr)
        ]
