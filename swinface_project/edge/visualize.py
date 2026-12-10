"""eval-only test 集可视化：抽样逐样本预测，保存三张拼图并弹窗显示

不改变 evaluate.py 的指标口径，只做逐样本展示。
标签用英文（cv2 Hershey 字体不含中文字形）。
"""

import logging
import math
import os

import cv2
import numpy as np
import torch

from .datasets import is_in_age_buffer
from .evaluate import _extract_embedding, _output_to_dict

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm 缺失时退化为普通循环
    tqdm = None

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

STATUS_COLORS = {
    "ok": (0, 200, 0),
    "buffer": (0, 200, 255),
    "wrong": (0, 0, 255),
}

_BACKGROUND = (32, 32, 32)
_TEXT_COLOR = (235, 235, 235)
_HEADER_HEIGHT = 44
_LABEL_HEIGHT = 58
_MARGIN = 8


def _name(names, index):
    index = int(index)
    return names[index] if 0 <= index < len(names) else "?"


def sample_indices(total, count, seed=None):
    """无放回抽样，升序返回；seed 为 None 时每次运行都随机"""
    total, count = int(total), int(count)
    if total <= 0 or count <= 0:
        return []
    count = min(count, total)
    rng = np.random.default_rng(seed)
    return sorted(int(index) for index in rng.choice(total, size=count, replace=False))


def _to_rgb(image):
    """模型输入张量（[-1,1] 归一化）还原为 RGB uint8"""
    array = (image.detach().cpu().float() * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0
    return array.byte().permute(1, 2, 0).numpy()


def _put_text(canvas, text, position, scale, color=_TEXT_COLOR):
    cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _fit_scale(text, max_width, maximum=0.5, minimum=0.28):
    scale = maximum
    while scale > minimum:
        if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] <= max_width:
            break
        scale -= 0.02
    return max(scale, minimum)


def _render_cells(cells, title, cols, cell_w, thumb):
    """把 ``(图片列表, 文本行, 状态)`` 渲染成拼图"""
    cols = max(1, int(cols))
    cell_h = int(thumb) + _LABEL_HEIGHT + _MARGIN
    rows = max(1, math.ceil(len(cells) / cols))
    canvas = np.full(
        (_HEADER_HEIGHT + rows * cell_h + _MARGIN, cols * int(cell_w) + _MARGIN, 3),
        _BACKGROUND,
        dtype=np.uint8,
    )
    _put_text(canvas, title, (10, 30), 0.7)

    for position, (images, lines, status) in enumerate(cells):
        row, col = divmod(position, cols)
        x0 = _MARGIN + col * int(cell_w)
        y0 = _HEADER_HEIGHT + row * cell_h
        cv2.rectangle(
            canvas,
            (x0, y0),
            (x0 + int(cell_w) - 6, y0 + cell_h - 6),
            STATUS_COLORS.get(status, _TEXT_COLOR),
            2,
        )
        slot = max(1, len(images))
        slot_w = int(thumb) if slot == 1 else max(1, (int(thumb) - 4) // slot)
        for slot_index, image in enumerate(images):
            resized = cv2.resize(
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                (slot_w, int(thumb)),
                interpolation=cv2.INTER_AREA,
            )
            x = x0 + 3 + slot_index * slot_w
            canvas[y0 + 3 : y0 + 3 + int(thumb), x : x + slot_w] = resized

        for line_index, line in enumerate(lines[:3]):
            _put_text(
                canvas,
                line,
                (x0 + 6, y0 + int(thumb) + 20 + line_index * 17),
                _fit_scale(line, int(cell_w) - 16),
            )
    return canvas


def _status_counts(records):
    counts = {"ok": 0, "buffer": 0, "wrong": 0}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    return counts


def collect_utk_predictions(model, dataset, indices, device="cuda", age_older_threshold=0.5):
    """UTK test 集逐样本预测年龄段与性别"""
    indices = list(indices)
    if not indices:
        return []

    was_training = model.training
    model.eval()
    try:
        records = []
        iterator = tqdm(indices, desc="UTK 可视化", leave=False) if tqdm else indices
        for index in iterator:
            image, age_group, gender, raw_age = dataset[index]
            age_group, gender, raw_age = int(age_group), int(gender), float(raw_age)
            with torch.no_grad():
                output = _output_to_dict(model(image.unsqueeze(0).to(device)))
                gender_probs = torch.softmax(output["Gender"].float(), dim=1).cpu().numpy()[0]
                older_prob = float(
                    torch.softmax(output["Age"].float(), dim=1).cpu().numpy()[0, 1]
                )

            predicted_gender = int(gender_probs.argmax())
            predicted_age = int(older_prob >= float(age_older_threshold))
            age_confidence = older_prob if predicted_age else 1.0 - older_prob
            gender_ok = predicted_gender == gender
            strict_ok = predicted_age == age_group
            buffer = is_in_age_buffer(raw_age, gender)
            if not gender_ok or not (strict_ok or buffer):
                status = "wrong"
            elif buffer:
                status = "buffer"
            else:
                status = "ok"
            lines = [
                f"GT: {_name(GENDER_NAMES, gender)} {raw_age:.0f}y "
                f"{_name(AGE_GROUP_NAMES, age_group)}" + (" [buf]" if buffer else ""),
                f"PRED: {_name(GENDER_NAMES, predicted_gender)} "
                f"{gender_probs[predicted_gender]:.2f} / "
                f"{_name(AGE_GROUP_NAMES, predicted_age)} {age_confidence:.2f}",
            ]
            records.append(
                {"image": _to_rgb(image), "lines": lines, "status": status}
            )
        return records
    finally:
        if was_training:
            model.train()


def render_utk_sheet(records, cols=4, cell_w=260, thumb=200):
    counts = _status_counts(records)
    title = (
        f"UTK-Face test | {len(records)} samples | "
        f"ok {counts['ok']} buffer {counts['buffer']} wrong {counts['wrong']}"
    )
    cells = [([record["image"]], record["lines"], record["status"]) for record in records]
    return _render_cells(cells, title, cols, cell_w, thumb)


def collect_raf_predictions(model, dataset, indices, device="cuda"):
    """RAF-DB test 集逐样本预测表情"""
    indices = list(indices)
    if not indices:
        return []

    was_training = model.training
    model.eval()
    try:
        records = []
        iterator = tqdm(indices, desc="RAF 可视化", leave=False) if tqdm else indices
        for index in iterator:
            image, label = dataset[index]
            label = int(label)
            with torch.no_grad():
                output = _output_to_dict(model(image.unsqueeze(0).to(device)))
                probs = torch.softmax(output["Expression"].float(), dim=1).cpu().numpy()[0]

            predicted = int(probs.argmax())
            top3 = probs.argsort()[::-1][:3]
            lines = [
                f"GT: {_name(EXPRESSION_NAMES, label)}",
                f"PRED: {_name(EXPRESSION_NAMES, predicted)} {probs[predicted]:.2f}",
                "top3: "
                + " ".join(
                    f"{_name(EXPRESSION_NAMES, int(item))} {probs[int(item)]:.2f}"
                    for item in top3
                ),
            ]
            records.append(
                {
                    "image": _to_rgb(image),
                    "lines": lines,
                    "status": "ok" if predicted == label else "wrong",
                }
            )
        return records
    finally:
        if was_training:
            model.train()


def render_raf_sheet(records, cols=4, cell_w=300, thumb=200):
    counts = _status_counts(records)
    title = (
        f"RAF-DB test | {len(records)} samples | "
        f"ok {counts['ok']} wrong {counts['wrong']}"
    )
    cells = [([record["image"]], record["lines"], record["status"]) for record in records]
    return _render_cells(cells, title, cols, cell_w, thumb)


def _l2_normalize(array):
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)


def collect_pair_predictions(model, images, issame, pair_indices, device="cuda", threshold=0.80):
    """识别 test 集逐 pair 计算余弦相似度与判定"""
    pair_indices = [int(index) for index in pair_indices]
    if not pair_indices:
        return []

    was_training = model.training
    model.eval()
    try:
        records = []
        iterator = tqdm(pair_indices, desc="人脸对可视化", leave=False) if tqdm else pair_indices
        for pair_index in iterator:
            flat = [2 * pair_index, 2 * pair_index + 1]
            batch = images[flat].astype(np.float32) / 255.0
            batch = (batch - 0.5) / 0.5
            flipped = np.flip(batch, axis=3).copy()
            with torch.no_grad():
                normal = _extract_embedding(model(torch.from_numpy(batch).to(device)))
                mirror = _extract_embedding(model(torch.from_numpy(flipped).to(device)))
            normal = normal.detach().cpu().numpy()
            mirror = mirror.detach().cpu().numpy()
            merged = _l2_normalize(_l2_normalize(normal) + _l2_normalize(mirror))
            similarity = float(np.sum(merged[0] * merged[1]))
            decision = similarity >= float(threshold)
            ground_truth = bool(issame[pair_index])
            left = np.transpose(images[2 * pair_index], (1, 2, 0))
            right = np.transpose(images[2 * pair_index + 1], (1, 2, 0))
            lines = [
                f"GT: {'SAME' if ground_truth else 'DIFF'} cos {similarity:.3f}",
                f"PRED: {'SAME' if decision else 'DIFF'} (thr {float(threshold):.2f})",
            ]
            records.append(
                {
                    "images": (left, right),
                    "lines": lines,
                    "status": "ok" if decision == ground_truth else "wrong",
                }
            )
        return records
    finally:
        if was_training:
            model.train()


def render_pair_sheet(records, cols=2, cell_w=340, thumb=150, threshold=None):
    counts = _status_counts(records)
    title = (
        f"Recognition test | {len(records)} pairs | "
        f"ok {counts['ok']} wrong {counts['wrong']}"
    )
    if threshold is not None:
        title += f" | cos>={float(threshold):.2f}"
    cells = [(list(record["images"]), record["lines"], record["status"]) for record in records]
    return _render_cells(cells, title, cols, cell_w, thumb)


def _save_bgr(path, image):
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError(f"JPEG 编码失败: {path}")
    encoded.tofile(str(path))


def show_sheets(paths):
    """弹窗显示拼图，按任意键切换；无 GUI 环境降级为告警"""
    try:
        for path in paths:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            window = os.path.basename(path)
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.imshow(window, image)
            cv2.waitKey(0)
            cv2.destroyWindow(window)
    except cv2.error as error:
        logging.warning("无法弹窗显示图像（%s），已保留保存文件", error)
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def visualize_test_predictions(
    model,
    cfg,
    data,
    device,
    num_samples=16,
    rec_threshold=0.80,
    save_dir=None,
    show=True,
):
    """eval-only 可视化入口：抽样预测并保存/显示 UTK、RAF、识别对三张图"""
    if int(num_samples) <= 0:
        return []

    save_dir = save_dir or os.path.join(cfg.output, "vis_test")
    os.makedirs(save_dir, exist_ok=True)

    utk_indices = sample_indices(len(data.age_val_loader.dataset), num_samples)
    raf_indices = sample_indices(len(data.expr_val_loader.dataset), num_samples)
    pair_indices = sample_indices(len(data.pair_issame), num_samples)
    logging.info(
        "可视化抽样下标 UTK=%s RAF=%s PAIRS=%s", utk_indices, raf_indices, pair_indices
    )

    utk = collect_utk_predictions(
        model,
        data.age_val_loader.dataset,
        utk_indices,
        device,
        age_older_threshold=getattr(cfg, "eval_age_older_threshold", 0.5),
    )
    raf = collect_raf_predictions(
        model,
        data.expr_val_loader.dataset,
        raf_indices,
        device,
    )
    pairs = collect_pair_predictions(
        model,
        data.pair_images,
        data.pair_issame,
        pair_indices,
        device,
        threshold=rec_threshold,
    )

    sheets = [
        ("utk_test.jpg", render_utk_sheet(utk)),
        ("raf_test.jpg", render_raf_sheet(raf)),
        ("rec_pairs_test.jpg", render_pair_sheet(pairs, threshold=rec_threshold)),
    ]
    paths = []
    for name, sheet in sheets:
        path = os.path.join(save_dir, name)
        _save_bgr(path, sheet)
        paths.append(path)
        logging.info("可视化结果已保存: %s", path)
    if show:
        show_sheets(paths)
    return paths
