"""MobileNetV2 边缘端 4 任务训练配置（Windows 单卡）

训练栈：
    识别   : MS1MV2
    年龄/性别: UTK-Face + Adience
    表情   : RAF-DB + AffectNet

训练时长统一用步数表达（不用 epoch，三路数据长度不同会产生歧义）。
"""

import os

from easydict import EasyDict as edict

config = edict()

# 项目根目录（swinface_project），用于拼接缓存与输出路径
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------------------------------------------------------
# 数据路径
# -----------------------------------------------------------------------------

# 识别训练集：每个子目录是一个身份，目录内是该身份的多张图片
config.rec = r"E:\ov4600_models\facial-provider\archive\ms1m-arcface"
# 年龄/性别训练集：文件名格式 age_gender_race_timestamp.jpg
config.utk_data = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\UTK-Face_aligned_112"
# 表情训练集：RAF-DB，读取 train_labels.csv / test_labels.csv
config.raf_dir = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\raf"
# 年龄/性别补充集：Adience，5 折 fold_*.txt + aligned/ 图片目录
config.adience_dir = r"E:\ov4600_models\facial-provider\Adience\AdienceGender"
# 表情补充集：AffectNet，ImageFolder 结构（train/val/test 下按 0~7 分类）
config.affectnet_dir = r"E:\ov4600_models\facial-provider\affectnet\AffectNetCustom"

# 数据集划分缓存目录（MS1M 索引、UTK 分层划分等）
config.cache_dir = os.path.join(PROJECT_DIR, "output", "dataset_cache")
# 训练日志、checkpoint 与最佳模型的输出目录
config.output = os.path.join(PROJECT_DIR, "output", "mobilenetv2_edge")

# -----------------------------------------------------------------------------
# 模型
# -----------------------------------------------------------------------------

# 主干类型；"mobilenetv2" 时 model.build_model 走边缘端 4 任务分支
config.network = "mobilenetv2"
# 人脸特征维度，同时也是识别头的输出维度
config.embedding_size = 512
# 是否加载 ImageNet 预训练主干（宽度固定为 1.0）
config.pretrained = True

# -----------------------------------------------------------------------------
# 数据加载与采样
# -----------------------------------------------------------------------------

# 图片统一缩放到的边长（像素）
config.img_size = 112
# 是否把输入转成灰度（3 通道复制）：训练/验证/测试/1:1 评估/推理必须一致
# 开启后模型结构、ONNX 形状（[1,3,112,112]）与 OVM 算子表均不变，
# 但 faceid_db 向量库必须重建、阈值必须重新标定
config.input_grayscale = False
# DMS 适配：是否在训练/验证/测试前过滤未成年人（< min_age）数据；设为 False 可一键关闭
config.filter_underage = True
# 年龄过滤下限（岁），仅在 filter_underage=True 时生效
config.min_age = 18
# 每个身份最多保留的图片数；保留全部 84,742 个身份，只减少每身份样本
config.rec_max_images_per_id = 10
# 识别任务的每步图片数；配合每身份 10 张，识别集走完一遍约 10,331 步
config.recognition_bz = 80
# 年龄/性别任务的每步图片数
config.age_gender_bz = 20
# 表情任务的每步图片数
config.expression_bz = 40
# 验证时每步图片数
config.val_batch_size = 128
# UTK / Adience / RAF / AffectNet 小数据集的子进程数
config.num_workers = 2
# 识别数据集在 Windows 下必须主进程加载，避免 spawn 复制数百万条路径
config.recognition_num_workers = 0
# 随机种子：控制身份划分、UTK 分层划分与按身份抽样
config.seed = 2048
# MS1M 中留作验证集的身份数量（训练期选型）
config.val_num_ids = 1000
# MS1M 验证对数量（一半正样本、一半负样本）
config.num_val_pairs = 6000
# MS1M 中留作最终测试集的身份数量
config.test_num_ids = 1000
# MS1M 测试对数量（一半正样本、一半负样本）
config.test_num_pairs = 6000
# UTK 训练/验证/测试的验证集比例
config.utk_val_ratio = 0.1
# UTK 测试集比例
config.utk_test_ratio = 0.1
# RAF train 中按类别分层留作验证的比例；官方 test 只做最终评估
config.raf_val_ratio = 0.1
# Adience 留作验证的折编号（0~4）
config.adience_val_fold = 3
# Adience 留作最终测试的折编号（0~4）
config.adience_test_fold = 4

# -----------------------------------------------------------------------------
# 训练步数（一步 = 三路各取一个 batch 后做一次参数更新）
# -----------------------------------------------------------------------------

# 总训练步数；当前 25000 步 = 识别集 82.6 万 ÷ batch 80 × 2.42 遍
config.total_step = 30000
# 预热步数，约为总步数的 5%
config.warmup_step = 1250
# 以下为换算后的参考信息，由数据量和 batch 决定，不需要配置：
#   识别    : 每遍 10,331 步，共约 2.42 遍
#   年龄/性别: 每遍 1,501 步，共约 16.7 遍
#   表情    : 每遍 1,121 步，共约 22.3 遍
# 表情训练集 = RAF train 的 90%（11,046）+ AffectNet train（33,788）
# RAF/AffectNet 按 50:50 采样，RAF 实际约 45 遍、AffectNet 约 15 遍
# 修改 rec_max_images_per_id 或任一 batch 后，需重新计算 total_step；
# 启动日志会打印实际各任务遍数，方便核对。

# -----------------------------------------------------------------------------
# 运行期节奏（启动日志会显示各任务已完成的数据遍数）
# -----------------------------------------------------------------------------

# 日志打印间隔（步）
config.log_every_steps = 200
# 验证间隔（步）；验证图较多，频率不宜过高
config.eval_every_steps = 2000
# checkpoint 保存间隔（步）
config.save_every_steps = 2000

# -----------------------------------------------------------------------------
# 数据增强
# -----------------------------------------------------------------------------

# 色彩抖动强度（亮度/对比度/饱和度）
config.AUG_COLOR_JITTER = 0.4
# 随机擦除概率，用于抑制小数据集过拟合
config.AUG_REPROB = 0.25
# RandAugment 操作数；设为 0 可关闭
config.AUG_RANDAUGMENT_OPS = 2
# RandAugment 强度等级（0~10 语义，需配合 11 个分箱）
config.AUG_RANDAUGMENT_MAGNITUDE = 9
# RandAugment 分箱数；11 表示 magnitude 按 0~10 解释
config.AUG_RANDAUGMENT_BINS = 11

# -----------------------------------------------------------------------------
# 优化
# -----------------------------------------------------------------------------

# 优化器固定使用 AdamW，无需配置类型
# 基准学习率，作用于颈部、各任务头与分类头
config.lr = 1e-3
# 权重衰减；小数据集任务较多时适当加大抑制过拟合
config.weight_decay = 3e-4
# 主干学习率相对基准的缩放比例，避免预训练特征被过快破坏
config.backbone_lr_scale = 0.5
# 预热起点的学习率
config.warmup_lr = 1e-6
# 余弦退火的终点学习率
config.min_lr = 1e-5
# 是否启用混合精度训练
config.fp16 = True

# -----------------------------------------------------------------------------
# 损失
# -----------------------------------------------------------------------------

# ArcFace/CosFace 的缩放系数
config.margin_s = 64
# (m1, m2, m3)：m1=cosFace 开关，m2=ArcFace margin，m3=类别 margin
config.margin_list = (1.0, 0.0, 0.4)
# 年龄回归的 LDSLoss 温度参数
config.age_sigma = 3.0
# 性别分类的标签平滑系数
config.gender_label_smoothing = 0.05
# 表情分类的标签平滑系数
config.expression_label_smoothing = 0.1
# 识别损失权重
config.recognition_loss_weight = 1.0
# 年龄损失权重；年龄 L2 量级较大，需压低避免淹没其他任务
config.age_loss_weight = 0.05
# 性别损失权重
config.gender_loss_weight = 1.0
# 表情损失权重
config.expression_loss_weight = 2.0
# 是否使用 FocalLoss 训练表情；AffectNet 噪声较大，当前先用 CE
config.expression_use_focal = False
# FocalLoss 的聚焦参数 gamma，越大越关注难样本
config.expression_focal_gamma = 1.5
# 表情训练采样中 RAF 的目标占比；0.5 表示 RAF/AffectNet 各占一半
config.expression_raf_ratio = 0.5
# AffectNet 表情训练的轻度随机仿射角度；RAF 不加，0 表示不启用
config.expression_affectnet_affine_degrees = 5.0

# -----------------------------------------------------------------------------
# 评估与保存
# -----------------------------------------------------------------------------

# 综合评分权重，顺序为 (识别, 性别, 表情, 年龄)：识别 0.40，其余三项各 0.20
config.score_weights = (0.40, 0.20, 0.20, 0.20)
# 年龄 MAE 归一化尺度：score 中年龄项 = max(0, 1 - MAE / 该值)
config.age_mae_scale = 20.0
