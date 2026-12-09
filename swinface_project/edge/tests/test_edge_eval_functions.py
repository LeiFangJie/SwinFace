"""边缘端评估函数测试：性别准确率、严格/±5岁缓冲年龄分段准确率、RAF 表情与 KPI 校验"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from edge.evaluate import (
    check_kpi_targets,
    compute_global_tar_at_far,
    evaluate_raf,
    evaluate_utk_face,
)


class StubModel(nn.Module):
    """输出固定预测的桩模型：全部预测 age=0(young), gender=0(male), expr=6(Neutral)"""

    def forward(self, x):
        batch = x.size(0)
        embedding = torch.zeros(batch, 8)
        age = torch.tensor([[3.0, 0.0]]).repeat(batch, 1)  # P(young) > P(older)
        gender = torch.tensor([[2.0, 0.0]]).repeat(batch, 1)  # male (0)
        expression = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]]).repeat(batch, 1)
        return embedding, age, gender, expression


def main():
    images = torch.randn(4, 3, 112, 112)
    # 4 个男性样本：
    #   25岁 -> young(0): 预测 young(0) -> 严格对, 缓冲对
    #   38岁 -> older(1): 预测 young(0) -> 严格错, 但落在[30,40]缓冲对!
    #   42岁 -> older(1): 预测 young(0) -> 严格错, 缓冲错
    #   32岁 -> young(0): 预测 young(0) -> 严格对, 缓冲对
    age_groups = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    genders = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    raw_ages = torch.tensor([25.0, 38.0, 42.0, 32.0], dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(images, age_groups, genders, raw_ages), batch_size=2
    )
    result = evaluate_utk_face(StubModel(), loader, device="cpu")
    assert abs(result["gender_acc"] - 1.0) < 1e-6, result
    assert abs(result["age_acc"] - 0.5) < 1e-6, result       # 2/4
    assert abs(result["age_buf_acc"] - 0.75) < 1e-6, result  # 3/4

    expression_loader = DataLoader(
        TensorDataset(images, torch.full((4,), 6, dtype=torch.long)), batch_size=2
    )
    raf_res = evaluate_raf(StubModel(), expression_loader, device="cpu")
    assert abs(raf_res["expression_acc1"] - 1.0) < 1e-6, raf_res
    assert raf_res["expression_loss"] >= 0.0

    # 测试全局 TAR@FAR=1e-3
    emb = np.zeros((2000, 4), dtype=np.float32)
    emb[:, 0] = 1.0
    issame = [True] * 500 + [False] * 500
    # 让正样本距离为 0，负样本距离为 2
    for idx in range(500, 1000):
        emb[idx * 2, 0] = 1.0
        emb[idx * 2 + 1, 0] = -1.0
    tar, far = compute_global_tar_at_far(emb, issame, far_target=1e-3)
    assert tar == 1.0 and far == 0.0, (tar, far)

    assert check_kpi_targets({
        "rec_tar_far_1e-3_global": 0.9995,
        "gender_acc": 0.96,
        "age_buf_acc": 0.91,
    })["all_pass"] is True
    assert check_kpi_targets({
        "rec_tar_far_1e-3_global": 0.995,
        "gender_acc": 0.96,
        "age_buf_acc": 0.91,
    })["all_pass"] is False
    print("PASS")


if __name__ == "__main__":
    main()
