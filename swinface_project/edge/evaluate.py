"""边缘端 4 任务评估与 KPI 验收指标模块

对齐验收标准表格:
    - 人脸识别: TPR @ FPR = 0.1%（10 折 CV 与全局 ROC 口径），目标 > 99.9%
    - 性别识别: gender_acc，目标 > 95%
    - 年龄感知:
        * 严格分段准确率 age_acc（男[18,35)/[35+)、女[18,45)/[45+)）
        * ±5 岁缓冲准确率 age_buf_acc（男[30,40]、女[40,50] 区间宽容），目标 >= 90%
    - 表情识别: RAF-DB expression_acc1 / expression_acc5
"""

import numpy as np
import torch
from sklearn.preprocessing import normalize

from eval.verification import calculate_val_far, evaluate
from .datasets import is_in_age_buffer


def _output_to_dict(output):
    if isinstance(output, dict):
        return output
    if isinstance(output, (tuple, list)) and len(output) == 4:
        return {
            "Recognition": output[0],
            "Age": output[1],
            "Gender": output[2],
            "Expression": output[3],
        }
    raise TypeError(f"无法解析模型输出类型: {type(output)}")


def _extract_embedding(output):
    if isinstance(output, dict):
        return output["Recognition"]
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def compute_global_tar_at_far(embeddings, issame, far_target=1e-3):
    """在全量验证/测试对上计算全局 ROC 的 TAR @ FAR=far_target

    说明: 6,000 对（3,000 负样本对）在 10 折评估中每折仅有 300 负样本，
    FAR=1e-3 对应 0.3 个误识点；全量统计可获得 3/3000=1e-3 的精确分辨点。
    """
    embeddings1 = embeddings[0::2]
    embeddings2 = embeddings[1::2]
    actual_issame = np.asarray(issame, dtype=bool)
    diff = np.subtract(embeddings1, embeddings2)
    dist = np.sum(np.square(diff), axis=1)

    thresholds = np.arange(0.0, 4.01, 0.001)
    tars = np.zeros(len(thresholds), dtype=np.float64)
    fars = np.zeros(len(thresholds), dtype=np.float64)
    for index, threshold in enumerate(thresholds):
        tars[index], fars[index] = calculate_val_far(threshold, dist, actual_issame)

    # fars 随 threshold 单调非减；取满足 FAR <= far_target 的最大阈值工作点
    valid = np.where(fars <= far_target)[0]
    if len(valid) > 0:
        idx = int(valid[-1])
        return float(tars[idx]), float(fars[idx])
    return 0.0, float(fars[0])


@torch.no_grad()
def evaluate_recognition_pairs(model, images, issame, batch_size=128, device="cuda"):
    """人脸 1:1 验证：同时返回 10 折 CV 与全量全局口径的 TPR @ FAR=1e-3"""
    was_training = model.training
    model.eval()
    num_pairs = len(issame)
    embeddings_normal, embeddings_flip = [], []

    for start in range(0, num_pairs, batch_size):
        end = min(start + batch_size, num_pairs)
        batch = images[start * 2 : end * 2].astype(np.float32) / 255.0
        batch = (batch - 0.5) / 0.5
        flipped = np.flip(batch, axis=3).copy()
        for array, collector in (
            (batch, embeddings_normal),
            (flipped, embeddings_flip),
        ):
            tensor = torch.from_numpy(array).to(device)
            embedding = _extract_embedding(model(tensor))
            collector.append(embedding.detach().cpu().numpy())

    if was_training:
        model.train()

    raw_normal = np.concatenate(embeddings_normal, axis=0)
    xnorm = float(np.mean(np.linalg.norm(raw_normal, axis=1)))
    emb_normal = normalize(raw_normal)
    emb_flip = normalize(np.concatenate(embeddings_flip, axis=0))
    merged = normalize(emb_normal + emb_flip)

    _, _, accuracy, tar_cv, tar_cv_std, far_cv = evaluate(
        merged, list(issame), nrof_folds=10
    )
    tar_global, far_global = compute_global_tar_at_far(
        merged, issame, far_target=1e-3
    )

    return {
        "acc": float(np.mean(accuracy)),
        "acc_std": float(np.std(accuracy)),
        "xnorm": xnorm,
        "tar_far_1e-3": float(tar_cv),
        "tar_far_1e-3_std": float(tar_cv_std),
        "far_cv": float(far_cv),
        "tar_far_1e-3_global": tar_global,
        "far_global": far_global,
    }


@torch.no_grad()
def evaluate_utk_face(
    model,
    data_loader,
    device="cuda",
    age_older_threshold: float = 0.5,
):
    """UTK-Face 评估：性别准确率 + 严格年龄分段准确率 + ±5 岁缓冲准确率"""
    was_training = model.training
    model.eval()
    gender_correct = 0
    age_strict_correct = 0
    age_buffer_correct = 0
    buffer_total = 0
    total = 0

    for batch in data_loader:
        if len(batch) == 4:
            images, age_groups, genders, raw_ages = batch
        elif len(batch) == 3:
            images, age_groups, genders = batch
            raw_ages = None
        else:
            raise ValueError(f"UTK batch 长度应为 3 或 4，收到: {len(batch)}")

        images = images.to(device)
        age_groups = age_groups.to(device).long()
        genders = genders.to(device).long()

        outputs = _output_to_dict(model(images))
        gender_pred = outputs["Gender"].argmax(dim=1)
        gender_correct += (gender_pred == genders).sum().item()

        age_probs = torch.softmax(outputs["Age"].float(), dim=1)
        age_pred = (age_probs[:, 1] >= float(age_older_threshold)).long()
        strict_hit = age_pred == age_groups
        age_strict_correct += strict_hit.sum().item()

        if raw_ages is not None:
            raw_list = raw_ages.tolist()
            gender_list = genders.detach().cpu().tolist()
            strict_list = strict_hit.detach().cpu().tolist()
            for raw_age, gender_val, hit in zip(raw_list, gender_list, strict_list):
                in_buf = is_in_age_buffer(raw_age, int(gender_val))
                if in_buf:
                    buffer_total += 1
                    age_buffer_correct += 1
                elif hit:
                    age_buffer_correct += 1
        else:
            age_buffer_correct += strict_hit.sum().item()

        total += images.size(0)

    if was_training:
        model.train()
    total = max(total, 1)
    return {
        "gender_acc": gender_correct / total,
        "age_acc": age_strict_correct / total,
        "age_buf_acc": age_buffer_correct / total,
        "age_buffer_ratio": buffer_total / total,
    }


@torch.no_grad()
def evaluate_raf(model, data_loader, device="cuda"):
    """RAF-DB 表情验证：返回 loss、top-1/top-5 准确率"""
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    acc1_sum = 0.0
    acc5_sum = 0.0
    total = 0

    for images, targets in data_loader:
        images = images.to(device)
        targets = targets.to(device)
        outputs = _output_to_dict(model(images))
        logits = outputs["Expression"]
        loss = torch.nn.functional.cross_entropy(logits, targets)
        batch = images.size(0)

        correct1 = logits.argmax(dim=1) == targets
        correct5 = (logits.topk(5, dim=1).indices == targets.unsqueeze(1)).any(dim=1)

        loss_sum += loss.item() * batch
        acc1_sum += correct1.sum().item()
        acc5_sum += correct5.sum().item()
        total += batch

    if was_training:
        model.train()
    total = max(total, 1)
    return {
        "expression_loss": loss_sum / total,
        "expression_acc1": acc1_sum / total,
        "expression_acc5": acc5_sum / total,
    }


def check_kpi_targets(metrics: dict) -> dict:
    """对照验收标准检查识别/性别/年龄三项硬指标"""
    rec_tar = metrics.get("rec_tar_far_1e-3_global", metrics.get("rec_tar_far_1e-3", 0.0))
    gender_acc = metrics.get("gender_acc", 0.0)
    age_buf_acc = metrics.get("age_buf_acc", 0.0)
    checks = {
        "rec_pass": rec_tar > 0.999,
        "gender_pass": gender_acc > 0.95,
        "age_pass": age_buf_acc >= 0.90,
    }
    checks["all_pass"] = all(checks.values())
    return checks
