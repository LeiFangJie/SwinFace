"""ResNet34 边缘端 4 任务训练配置（Windows 单卡，OVM 算子兼容）

状态：EXPERIMENTAL —— 默认不启用（默认配置是 configs/edge_mobilenetv2.py），
仅通过 `python edge/train.py --config configs/edge_resnet34.py` 显式指定才会训练。
参数量约 28.8M，未训练过，也没有对应的 output/resnet34_edge 权重。

训练栈（与原版 SwinFace 完全解耦）:
    识别    : MS1MV2
    年龄/性别: UTK-Face（仅 >= 18 岁；年龄按男35/女45定义为 0=年轻 / 1=中老年）
    表情    : RAF-DB（仅使用 RAF，移除 AffectNet）

训练时长统一用步数表达。
"""

import os

from easydict import EasyDict as edict

config = edict()

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# -----------------------------------------------------------------------------
# 数据路径
# -----------------------------------------------------------------------------

config.rec = r"E:\ov4600_models\facial-provider\archive\ms1m-arcface"
config.utk_data = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\UTK-Face_aligned_112"
# UTK 标签文件（image_path,age,gender[,Race]），年龄/性别只从这里读，不解析文件名
config.utk_label_file = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\utk_face_labels_aligned.csv"
config.raf_dir = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\raf"

config.cache_dir = os.path.join(PROJECT_DIR, "output", "dataset_cache")
config.output = os.path.join(PROJECT_DIR, "output", "resnet34_edge")

# -----------------------------------------------------------------------------
# 模型（OVM 0.8 兼容：3x3 stem ResNet34 + 4x4 空间识别头 + 扩容属性头）
# -----------------------------------------------------------------------------

config.network = "edge_resnet34"
config.embedding_size = 512
config.pretrained = True
config.rec_spatial_pool = True
config.age_hidden_ch = 256
config.gender_hidden_ch = 256
config.expr_hidden_ch = 256

# -----------------------------------------------------------------------------
# 数据加载与采样
# -----------------------------------------------------------------------------

config.img_size = 112
config.input_grayscale = False
config.filter_underage = True
config.min_age = 18

config.rec_max_images_per_id = 10
# 控制总 batch=112（64+24+24），为 ResNet34 主干预留显存余量，避免超出 8GB 显存红线
config.recognition_bz = 64
config.age_gender_bz = 24
config.expression_bz = 24
config.val_batch_size = 128

config.num_workers = 2
config.recognition_num_workers = 0
config.seed = 2048

config.val_num_ids = 1000
config.num_val_pairs = 6000
config.test_num_ids = 1000
config.test_num_pairs = 6000

config.utk_val_ratio = 0.1
config.utk_test_ratio = 0.1
config.raf_val_ratio = 0.1

# -----------------------------------------------------------------------------
# 训练步数与日志频率
# -----------------------------------------------------------------------------

config.total_step = 35000
config.warmup_step = 1750
config.log_every_steps = 200
config.eval_every_steps = 2500
config.save_every_steps = 2500

# -----------------------------------------------------------------------------
# 数据增强
# -----------------------------------------------------------------------------

config.AUG_COLOR_JITTER = 0.4
config.AUG_REPROB = 0.25
config.AUG_RANDAUGMENT_OPS = 2
config.AUG_RANDAUGMENT_MAGNITUDE = 9
config.AUG_RANDAUGMENT_BINS = 11

# -----------------------------------------------------------------------------
# 优化
# -----------------------------------------------------------------------------

config.lr = 1e-3
config.weight_decay = 3e-4
config.backbone_lr_scale = 0.5
config.warmup_lr = 1e-6
config.min_lr = 1e-5
config.fp16 = True

# -----------------------------------------------------------------------------
# 损失
# -----------------------------------------------------------------------------

config.margin_s = 64
config.margin_list = (1.0, 0.0, 0.4)
config.age_label_smoothing = 0.05
config.gender_label_smoothing = 0.05
config.expression_label_smoothing = 0.1

config.recognition_loss_weight = 1.0
config.age_loss_weight = 1.5
config.gender_loss_weight = 1.5
config.expression_loss_weight = 1.5

config.expression_use_focal = False
config.expression_focal_gamma = 1.5

# -----------------------------------------------------------------------------
# 评估、选型与部署阈值
# -----------------------------------------------------------------------------

# 综合评分权重：(识别 TPR@FAR=1e-3, 性别准确率, 年龄缓冲准确率, 表情准确率)
config.score_weights = (0.40, 0.25, 0.20, 0.15)
# 验证期使用标准 0.50 判定；部署推理默认 0.55（偏年轻靠拢，写入 ONNX 元数据）
config.eval_age_older_threshold = 0.50
config.age_older_threshold = 0.55
