"""UTK / RAF 评估函数测试：年龄 MAE、性别与表情准确率"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from analysis.verification import evaluate_utk_face, evaluate_raf


class StubModel(nn.Module):
    """输出固定预测的桩模型"""

    def forward(self, x):
        batch = x.size(0)
        embedding = torch.zeros(batch, 8)
        age = torch.full((batch, 1), 30.0)
        gender = torch.tensor([[2.0, 0.0]]).repeat(batch, 1)
        expression = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]]).repeat(batch, 1)
        return embedding, age, gender, expression


def main():
    images = torch.randn(6, 3, 112, 112)
    ages = torch.full((6, 1), 30.0)
    genders = torch.zeros(6, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, ages, genders), batch_size=4, drop_last=False)
    result = evaluate_utk_face(StubModel(), loader, device="cpu")
    assert abs(result["age_mae"] - 0.0) < 1e-6, result
    assert abs(result["gender_acc"] - 1.0) < 1e-6, result

    expression_loader = DataLoader(
        TensorDataset(images, torch.full((6,), 6, dtype=torch.long)), batch_size=4)
    result = evaluate_raf(StubModel(), expression_loader, device="cpu")
    assert abs(result["expression_acc1"] - 1.0) < 1e-6, result
    assert "expression_loss" in result and result["expression_loss"] >= 0.0
    assert "expression_acc5" in result

    # 两个子数据集：前 2 张正确、后 4 张错误。
    # 等权口径 = (1.0 + 0.0) / 2 = 0.5；样本加权口径 = 2/6。
    mixed_labels = torch.tensor([6, 6, 0, 0, 0, 0], dtype=torch.long)
    mixed_loader = DataLoader(
        TensorDataset(images, mixed_labels), batch_size=4)
    mixed = evaluate_raf(StubModel(), mixed_loader, device="cpu",
                         dataset_sizes=[2, 4])
    assert abs(mixed["expression_acc1"] - 0.5) < 1e-6, mixed
    assert abs(mixed["expression_acc1_weighted"] - 2.0 / 6.0) < 1e-6, mixed
    assert mixed["expression_acc1_per_dataset"] == [1.0, 0.0], mixed
    assert mixed["expression_dataset_sizes"] == [2, 4], mixed
    print("PASS")


if __name__ == "__main__":
    main()
