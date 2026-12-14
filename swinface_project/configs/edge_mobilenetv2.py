"""MobileNetV2 边缘端 4 任务训练配置（Windows 单卡，纯步数表达）

训练栈:
    识别    : MS1MV2
    年龄/性别: UTK-Face（仅 >= 18 岁；年龄按男35/女45定义为 0=年轻 / 1=中老年）
    表情    : RAF-DB（仅使用 RAF，移除 AffectNet）
"""

import os

from easydict import EasyDict as edict

config = edict()

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # swinface_project/

# 数据路径
config.rec = r"E:\ov4600_models\facial-provider\archive\ms1m-arcface"
config.utk_data = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\UTK-Face_aligned_112"
# UTK 标签文件（image_path,age,gender[,Race]），年龄/性别只从这里读，不解析文件名
config.utk_label_file = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\utk_face_labels_aligned.csv"
config.raf_dir = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\raf"

config.cache_dir = os.path.join(PROJECT_DIR, "output", "dataset_cache")
config.output = os.path.join(PROJECT_DIR, "output", "mobilenetv2_edge")

# 模型
config.network = "mobilenetv2"
config.embedding_size = 512
config.pretrained = True
config.rec_spatial_pool = False
config.age_hidden_ch = 256
config.gender_hidden_ch = 256
config.expr_hidden_ch = 256

# 数据加载与采样
config.img_size = 112
config.input_grayscale = False
config.filter_underage = True
config.min_age = 18
config.rec_max_images_per_id = 10
config.recognition_bz = 80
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

# 训练步数
config.total_step = 20000
# 第二阶段加载识别预训练权重后，主干已收敛，warmup 只需覆盖 neck/辅助头
config.warmup_step = 500
config.log_every_steps = 200
config.eval_every_steps = 2000
config.save_every_steps = 2000

# 数据增强
config.AUG_COLOR_JITTER = 0.4
config.AUG_REPROB = 0.25
config.AUG_RANDAUGMENT_OPS = 2
config.AUG_RANDAUGMENT_MAGNITUDE = 9
config.AUG_RANDAUGMENT_BINS = 11

# 优化
# 与第一阶段识别头 lr 保持一致，避免 1e-3 再次把预训练识别头推离平衡点
config.lr = 5e-4
config.weight_decay = 3e-4
# 第二阶段降低主干学习率，保护第一阶段学到的识别特征
config.backbone_lr_scale = 0.1
config.warmup_lr = 1e-6
config.min_lr = 1e-5
config.fp16 = True

# 损失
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

# 评估、选型与部署阈值
config.score_weights = (0.40, 0.20, 0.20, 0.20)
config.eval_age_older_threshold = 0.50
config.age_older_threshold = 0.55
