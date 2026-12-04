"""MobileNetV2 边缘端 4 任务训练配置（Windows 单卡）

训练栈：MS1MV2（人脸识别）+ UTK-Face_aligned_112（年龄/性别）+ RAF-DB（表情）
"""

import os

from easydict import EasyDict as edict

config = edict()

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------------------------------------------------------
# 数据路径
# -----------------------------------------------------------------------------

config.rec = r"E:\ov4600_models\facial-provider\archive\ms1m-arcface"
config.utk_data = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\UTK-Face_aligned_112"
config.raf_dir = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\raf"

config.cache_dir = os.path.join(PROJECT_DIR, "output", "dataset_cache")
config.output = os.path.join(PROJECT_DIR, "output", "mobilenetv2_edge")

# -----------------------------------------------------------------------------
# 模型
# -----------------------------------------------------------------------------

config.network = "mobilenetv2"
config.embedding_size = 512
config.width_mult = 1.0
config.pretrained = True          # 使用 ImageNet 预训练主干

# -----------------------------------------------------------------------------
# 数据加载与划分
# -----------------------------------------------------------------------------

config.img_size = 112
config.recognition_bz = 64
config.age_gender_bz = 32
config.expression_bz = 32
config.val_batch_size = 128
config.num_workers = 2            # UTK/RAF 小数据集的子进程数
config.recognition_num_workers = 0  # MS1M 路径表巨大，Windows 下须在主进程加载
config.seed = 2048

config.val_num_ids = 1000         # MS1M 留出的验证身份数
config.num_val_pairs = 6000       # MS1M 1:1 验证对数量
config.utk_val_ratio = 0.1        # UTK 验证集比例

# 数据增强（build_train_transform 读取）
config.AUG_COLOR_JITTER = 0.2
config.AUG_REPROB = 0.2
config.AUG_SCALE_SET = False

# -----------------------------------------------------------------------------
# 优化
# -----------------------------------------------------------------------------

config.optimizer = "adamw"
config.lr = 1e-3
config.weight_decay = 1e-4
config.backbone_lr_scale = 0.5
config.warmup_lr = 1e-6
config.min_lr = 1e-5
config.fp16 = True

config.total_step = 80000
config.warmup_step = 4000
config.verbose = 2000             # 日志打印间隔
config.eval_verbose = 5000        # 验证间隔（读图量大，适当降低频率）
config.save_verbose = 4000

# -----------------------------------------------------------------------------
# 损失
# -----------------------------------------------------------------------------

config.margin_s = 64
config.margin_list = (1.0, 0.0, 0.4)
config.age_sigma = 3.0
config.gender_label_smoothing = 0.05
config.expression_label_smoothing = 0.1

config.recognition_loss_weight = 1.0
config.age_loss_weight = 0.05      # 防止年龄 L2 量级淹没其他任务
config.gender_loss_weight = 1.0
config.expression_loss_weight = 1.5

# -----------------------------------------------------------------------------
# 评估与保存
# -----------------------------------------------------------------------------

config.score_weights = (0.40, 0.25, 0.25, 0.10)
config.age_mae_scale = 20.0
