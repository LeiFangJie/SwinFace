# 边缘端识别两阶段训练设计（纯识别预训练 → 四任务混合微调）

日期：2026-12-11
状态：已与用户确认，待实现

## 背景与动机

当前边缘端模型（MobileNetV2 + YOLO-PAN + 4 解耦头）只有单阶段四任务混合训练：
从 ImageNet 预训练主干 + 随机识别头直接开始，识别任务与年龄/性别/表情同时竞争。
现有验证与私有测试集显示识别分支欠拟合：

- MS1M 验证 `rec_tar@1e-3_global` 约 0.60~0.64，远低于验收目标；
- 私有测试集 impostor 余弦相似度均值 0.824、genuine 0.982，类间区分度不足。

原版 SwinFace 的做法是先在 MS1M 上做纯识别预训练（`config_pretrain.py`，40 遍），
再用预训练权重做分析任务混合微调（`config_train.py`）。本项目缺少这一预训练阶段。
因此改为两阶段、彼此解耦：

1. **第一阶段**：MS1M 纯识别预训练（主干全放开、全量图片），产出预训练权重；
2. **第二阶段**：沿用现有四任务混合训练流程，加载第一阶段权重，只调整超参。

## 目标

- 第一阶段用全量 MS1M 图片（5,688,657 张 / 83,742 个身份）做纯识别训练，共 5 遍；
- 主干、识别头、margin 分类头全部参与更新，不冻结任何模块；
- 产出的权重文件可直接被现有 `edge/train.py --init-weight` 加载，第二阶段代码不改；
- 两阶段通过「权重文件 + 独立配置」解耦，互不依赖运行状态。

## 非目标

- 不修改第二阶段的四任务训练流程、数据管线、评估逻辑；
- 不改变第二阶段每身份最多 10 张的采样策略；
- 不引入 PartialFC / 分布式训练；沿用单卡 `MarginSoftmaxHead`；
- 不处理年龄/性别/表情头的第一阶段训练（它们只在第二阶段训练）。

## 关键事实（已核对）

| 项目 | 数值 |
|---|---|
| 全量训练图片 | 5,688,657 张 |
| 训练身份 | 83,742 |
| 每身份平均/中位/最多 | 67.9 / 68 / 602 张 |
| 第一阶段 batch=128 时每遍步数 | 约 44,400 步 |
| 预计速度 | 1.5~2.0 步/秒 |
| 预计单遍耗时 | 6~8 小时 |
| 5 遍总耗时 | 30~40 小时 |
| 索引缓存 | `output/dataset_cache/ms1m_cache.pkl`（与第二阶段共用，身份划分一致） |

身份划分由 `build_ms1m_index` 的 `seed / val_num_ids / test_num_ids` 决定，与
`rec_max_images_per_id` 无关；两阶段沿用同一组参数即可保证 83,742 类分类头与验证对完全一致。

## 方案选择

| 方案 | 描述 | 取舍 |
|---|---|---|
| A | 冻结主干，只训识别头 + margin FC | 快，但特征仍是 ImageNet 语义，第二阶段起点提升有限 |
| **B（选中）** | 主干 + 识别头一起在 MS1M 上纯识别预训练 | 慢，但能获得人脸判别特征，等价原版 pretrain |
| C | 先冻结主干热身，再解冻继续 | 兼顾稳定与效果，实现更复杂 |

用户确认采用方案 B，并明确第一阶段放开全量图片（非每身份 10 张）。

## 第一阶段设计

### 新增文件

- `swinface_project/edge/pretrain_rec.py`
- `swinface_project/configs/edge_mobilenetv2_rec_pretrain.py`
- `swinface_project/edge/tests/test_edge_pretrain_rec.py`（轻量单测）

### 配置

`edge_mobilenetv2_rec_pretrain.py` 从 `edge_mobilenetv2.py` 继承后覆盖：

| 参数 | 值 | 说明 |
|---|---|---|
| `rec_max_images_per_id` | `None` | 全量图片，不按身份截断 |
| `backbone_lr_scale` | `1.0` | 主干完全放开 |
| `pretrain_passes` | `5` | 目标遍数，启动时换算总步数 |
| `output` | `output/mobilenetv2_edge_rec_pretrain_full` | 独立输出目录 |
| `warmup_step` | `5000` | 预训练 warmup 步数（首轮 2000 时出现范数爆炸，已加长） |
| `eval_every_steps` | `2000` | 识别验证间隔 |
| `save_every_steps` | `20000` | checkpoint 间隔（控制磁盘占用） |

其余（`lr=5e-4`、`weight_decay=3e-4`、`fp16=True`、`recognition_bz=128`、
`recognition_num_workers=0`、`margin_s=64`、`margin_list=(1.0, 0.0, 0.4)`）沿用基础配置。

### 训练范围

- 模型：`build_model(cfg)` 构建 `EdgeMultiTaskFaceNet`；
- 前向：`model.set_output_type("Recognition")`，neck 与三个辅助头不参与前向/反向；
- 可训练参数：`backbone` + `recognition_head` + `MarginSoftmaxHead`；
- 优化器：AdamW，主干 lr = `cfg.lr * 1.0`，识别头与 margin FC = `cfg.lr`；
- 调度：cosine + 线性 warmup；
- 混合精度、梯度裁剪 5.0。

### 数据

- 训练：`get_edge_train_dataloader("recognition", cfg)`，全量图片；
- 验证：`build_ms1m_index` 同一份 `pairs` + `load_pair_arrays` 预加载为内存数组；
- 每 2000 步用 `evaluate_recognition_pairs` 计算 `tar_far_1e-3_global`。

### 产出与断点

- `best_rec.pt`：验证 TAR 最优的完整 checkpoint；
- `checkpoint_step_*.pt`：每 20000 步保存，支持 `--resume`；
- checkpoint 字段与第二阶段兼容：
  - `state_dict_model`：完整模型 state_dict（neck/辅助头为未训练的初始值，第二阶段会重新训练）；
  - `state_dict_softmax_fc`：margin 分类头；
  - `state_optimizer`、`state_lr_scheduler`、`global_step`、`best_score`。

### 启动方式

```bash
python edge/pretrain_rec.py configs/edge_mobilenetv2_rec_pretrain.py
# 冒烟测试
python edge/pretrain_rec.py configs/edge_mobilenetv2_rec_pretrain.py --max-steps 50
```

## 第二阶段设计（直接修改现有配置）

不新增配置文件，直接修改 `configs/edge_mobilenetv2.py`：

| 参数 | 原值 | 新值 | 理由 |
|---|---|---|---|
| `backbone_lr_scale` | 0.5 | 0.1 | 保护预训练特征，避免混合训练冲掉 |
| `warmup_step` | 1700 | 500 | 权重已预训练，仅 neck/辅助头是新的 |
| `output` | `output/mobilenetv2_edge` | `output/mobilenetv2_edge` | 保持不变；用户已备份旧基线权重 |
| `total_step` | 20000 | 20000 | 先保持不变，隔离变量；辅助头需要足够步数 |
| `rec_max_images_per_id` | 10 | 10 | 第二阶段流程不变 |

启动方式：

```bash
python edge/train.py configs/edge_mobilenetv2.py \
  --init-weight output/mobilenetv2_edge_rec_pretrain_full/best_rec.pt
```

`edge/train.py` 的 `load_init_weights` 已能加载 `state_dict_model` + `state_dict_softmax_fc`，无需改动。

## 验证方式

1. 单元测试：优化器参数组只包含 backbone/recognition_head/margin FC；checkpoint 键完整；
2. 冒烟测试：`--max-steps 50` 可跑通并保存；
3. 第一阶段跑完后确认 `best_rec.pt` 可被第二阶段 `--init-weight` 加载；
4. 对比第二阶段与基线的验证 TAR 与私有测试集 impostor 相似度分布。

## 风险与回滚

- **显存**：rec-only batch 128 预计低于现混合训练峰值（6.5GB）；若 OOM 降至 96/80。
- **磁盘**：每 20000 步 checkpoint 约 560MB，5 遍共约 11 份，合计约 6GB。
- **时间**：5 遍约 30~40 小时；checkpoint 支持随时中断续训。
- **回滚**：第一阶段为新增文件，不影响现有流程；第二阶段为新增配置，基线配置与权重保持不变。
