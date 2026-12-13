"""边缘端第一阶段：MS1M 纯识别预训练配置（全量图片、主干全放开）

在基础四任务配置之上覆盖：
    - 识别数据用全量图片（不按每身份 10 张截断）
    - 主干学习率完全放开（scale=1.0）
    - 目标训练遍数 5 遍，总步数由脚本按 dataloader 长度换算
    - 独立输出目录，避免与第二阶段/基线混淆
"""

import os

from easydict import EasyDict as edict

from configs.edge_mobilenetv2 import PROJECT_DIR, config as base_config

config = edict(base_config)

# 第一阶段全量图片：None 表示使用每个身份的全部图片
config.rec_max_images_per_id = None
# 主干完全放开，与识别头使用相同基准学习率
config.backbone_lr_scale = 1.0
# 目标遍数：启动时换算 total_step = len(recognition_loader) * pretrain_passes
config.pretrain_passes = 5
# 首轮 1e-3 在 warmup 结束后出现 embedding 范数爆炸（xnorm 冲到 324、TAR 归零），
# 峰值降到 5e-4（对齐原版 SwinFace pretrain），并把 warmup 拉长到 5000 步
config.lr = 5e-4
config.warmup_step = 5000
config.eval_every_steps = 2000
config.save_every_steps = 20000
# 仅识别任务时显存更宽裕，batch 提到 128
config.recognition_bz = 128
config.output = os.path.join(
    PROJECT_DIR, "output", "mobilenetv2_edge_rec_pretrain_full"
)
