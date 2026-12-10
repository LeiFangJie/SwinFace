"""边缘端 4 任务独立模块（与原版 SwinFace 完全解耦）

子模块：
    backbones.py   主干（MobileNetV2 / EdgeResNet34，后者 EXPERIMENTAL）
    classifier.py  损失与 MarginSoftmaxHead
    datasets.py    UTK-Face 年龄段二分类 / RAF-DB 数据集与划分
    dataloaders.py 训练与评估 DataLoader
    evaluate.py    识别 / 面部 / 表情指标与 KPI 自检
    eval_labels.py 推理端私有数据集标签解析与验收指标（1:N 口径）
    model.py       四任务网络（YOLOPANNeck + 解耦 head）
    train.py       训练入口：python edge/train.py --config configs/edge_mobilenetv2.py
    export_onnx.py ONNX 导出与 OVM 算子校验
"""
