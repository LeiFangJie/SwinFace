# SUMMARY — 边缘端四任务人脸模型（SwinFace 轻量化改造）

> 分支 `feature/edge-mobilenetv2-4task`（已推送 `origin`，当前领先 5 个提交；未合并 `main`）
> 最后更新：2026-12-14 · 第二阶段四任务混合训练完成（test score 0.9444）
> 本文是**当前实现的唯一权威说明**。`docs/superpowers/` 下 4 篇历史设计/计划文档的命令与文件名已过期；本次新增的两阶段设计/计划 2 篇与本文一致。

## 1. 目标与硬指标

把 SwinFace（Swin Transformer 四任务）改造成能在车载 DMS 边缘 NPU 上跑的单文件模型。约束来自 OVM 工具链与本地训练环境：

| 约束 | 内容 |
|---|---|
| 算子 | ONNX **opset 9**，只用 OVM 0.8 支持表；**零注意力**（无 FAM/CBAM/SE/自注意力）；卷积核 ≤ 3×3 |
| 输入 | `[1,3,112,112]`，RGB，`(x/255-0.5)/0.5` |
| 输出 | 单文件一次前向出 4 个任务：embedding / 年龄段 / 性别 / 表情 |
| 环境 | Windows 单卡 8GB，不新增依赖（无 pytest / timm / mxnet / pandas） |

验收指标（来自奇瑞 DMS 需求表，四任务）：

| 任务 | 指标 |
|---|---|
| 识别 | TPR > 99.9% @ FPR < 0.1% |
| 性别 | 准确率 > 95% |
| 年龄段 | 男 35 / 女 45 分界，分段准确率 ≥ 90%，男 [30,40] / 女 [40,50] 允许 ±5 岁"偏年轻"缓冲 |
| 表情 | 需求表未给数值指标，当前按 RAF-DB acc1 报 |

## 2. 当前状态

| 维度 | 状态 |
|---|---|
| 代码结构 | ✅ 已重构为 `swinface_project/edge/` 单包，20 个 `test_edge_*.py`；本次验证预训练/配置/训练工具相关单测通过 |
| 模型 | ✅ MobileNetV2 版 4,271,243 参数 / ONNX 16.17MB / opset9 校验通过 |
| 训练 | ⚠️ **两阶段训练已完成**。第一阶段 val 0.9327 / test 0.9517；第二阶段 20,000 步：test **rec 0.9513**（cv10 0.9476，acc 0.9780）、gender 0.9856、age_buf 0.9600（strict 0.8867）、expr_acc1 0.8735、score **0.9444**。识别较单阶段基线（0.6207）提升 +0.331，混合训练后基本无损；但距 KPI 0.999 仍有差距 |
| 部署 | ⚠️ ONNX 推理链路可用，向量库仍为旧模型的 **744 条**；私有测试集 `rec_tar@1e-3` 0.9303、gender 0.8790，需用第二阶段新模型重新导出、重建库并复核 |
| 待决策 | ① 是否对第二阶段做 warm restart（约 5k 步）继续提升表情/识别 ② 训练侧验收保持 1:1 验证对还是切 1:N 检索 ③ 表情头是否保留 ④ 基线 `best_model.pt`（566MB）是否归档 |

**基线（单阶段混合训练，`output/mobilenetv2_edge_2w_baseline/`）实测**：val 最优 score 0.8216 @step 17,999；test `rec_tar@1e-3` 0.6207（cv10 0.5746，acc 0.9400）| gender 0.9743 | age_buf 0.9651（strict 0.8902）| raf_acc1 0.8765 | score 0.8163。

**两阶段改造动机**：原版 SwinFace 先在 MS1M 做 40 遍纯识别预训练，再用预训练权重混合微调；本项目此前跳过第一步，识别头在四任务竞争中欠拟合。私有测试集 impostor 相似度均值 0.824、genuine 0.982，类间区分度不足，因此改为：**第一阶段 MS1M 全量纯识别预训练 → 第二阶段加载权重做四任务混合训练**。

## 3. 网络结构（`swinface_project/edge/model.py`）

```
input 112×112
  └─ MobileNetV2Backbone（stem stride 1，width_mult=1.0，ImageNet 预训练）
       C3 32×28×28 / C4 96×14×14 / C5 1280×7×7
  └─ YOLOPANNeck（纯卷积双向：nearest 上采样 + DWConv3×3 s2 下采样）
       P4_out 192×14×14 / P5_out 512×7×7
  └─ 四个解耦 Head
```

| Head | 输入 | 结构 | 输出 |
|---|---|---|---|
| Recognition | C5 | Conv1×1(1280→512)+BN+ReLU6 → DWConv3×3+BN+ReLU6 → GAP → Linear(512→512)+BN1d | `[B,512]` |
| Age | P5_out | DWConv3×3+PW1×1+BN+ReLU6 → GAP → Dropout(0.2) → Linear(256→**2**) | `[B,2]` 二分类 |
| Gender | P5_out | 同上 | `[B,2]` |
| Expression | P4_out | 同上 → Linear(256→7) | `[B,7]` |

- 参数构成：backbone 2.22M / neck 0.79M / rec_head 0.93M / 三个属性头共 0.33M。
- `rec_spatial_pool=True` 时识别头改用 4×4 空间池化 + 8192×512 Gemm（参数 8.21M），默认关闭。
- 输出接口：`Dict`（`Recognition/Age/Gender/Expression`）、`Tuple`、单任务——由 `EdgeMultiTaskFaceNet.output_type` 控制。
- `EdgeResNet34Backbone` + `configs/edge_resnet34.py` 为 **EXPERIMENTAL**（28.80M / ONNX 109.76MB）：默认不启用、无权重，仅显式 `--config` 才会用到。

## 4. 数据与标签

| 数据集 | 路径（相对 `E:\ov4600_models\facial-provider\`） | 实测规模 | 划分（实测） |
|---|---|---|---|
| MS1MV2 | `archive\ms1m-arcface` | 85,742 身份 / **全量 5,688,657 张** | 身份互斥 83,742 / 1,000 / 1,000；第二阶段每身份 ≤10 张 → **826,449** 训练图；第一阶段用全量；val/test 各 6,000 对 1:1 |
| UTK-Face | `Facial-Profiler\data\source_data\UTK-Face_aligned_112` | 24,102 张（可解析） | 过滤 `<18` 岁 4,527 张 → 19,575；**15,677 / 1,949 / 1,949**；缓冲样本 2,928 / 359 / 364 |
| RAF-DB | `Facial-Profiler\data\source_data\raf` | 12,271 训练 + 3,068 官方 test | 官方 train 分层 90/10 → **11,046 / 1,225**；test 3,068 只做最终评估 |

年龄/性别训练集分布：young 9,086 / older 6,591；男 8,365 / 女 7,312（女 older 仅 1,708，是最弱的一格）。

**已弃用数据集**：Adience、AffectNet。原因：Adience 与 UTK 的年龄分布差异大且性别标签需手工映射，会拖累"分段准确率 ≥90%"；AffectNet 与 RAF 的类别/域差异大，需求也没给表情指标。

**标签定义**（`swinface_project/edge/datasets.py`，三个独立函数，不混用）：

| 函数 | 输入 → 输出 | 说明 |
|---|---|---|
| `_read_utk_label_rows` | 标签文件行 → (图片路径, 连续年龄, 性别) | 年龄/性别只从 CSV 读取，不解析文件名；性别 0=男 / 1=女 |
| `map_age_to_group` | (age, gender) → 0/1 | 男 `<35` → 0，女 `<45` → 0，其余 1；**连续值直接比较，不做区间枚举** |
| `is_in_age_buffer` | (age, gender) → bool | 男 [30,40]、女 [40,50]（闭区间）；**仅评估用**，训练标签不受影响 |

- `<18` 岁过滤由 `filter_underage` / `min_age` 控制，train/val/test 同步过滤。
- 划分缓存 `output/dataset_cache/{ms1m,utk,raf_split}_cache.pkl`，版本号 **2 / 4 / 2**（MS1M / UTK / RAF），并校验 `root`、`seed`、划分比例、`min_age`、`age_mode=binary_gender_35_45`、UTK 标签文件路径与指纹；不匹配自动重建。
- 坏图在样本级跳过并重采同标签样本，不会产生错标签。

## 5. 训练（两阶段）

### 5.1 第一阶段：MS1M 纯识别预训练（新增）

| 项目 | 值 |
|---|---|
| 脚本 / 配置 | `edge/pretrain_rec.py` + `configs/edge_mobilenetv2_rec_pretrain.py` |
| 训练范围 | 只训 `backbone` + `recognition_head` + margin 分类头；模型以 `Recognition` 输出前向，neck/辅助头不参与 |
| 数据 | MS1M **全量 5,688,657 张**（`rec_max_images_per_id=None`） |
| batch / 步数 | 128；**44,442 步/遍 × 5 遍 = 222,210 步** |
| 优化器 | AdamW，lr **5e-4**，wd 3e-4，**backbone ×1.0**（主干全放开） |
| 调度 | 余弦 + 线性 warmup **5,000 步** |
| 精度 | FP16（`torch.amp`），梯度裁剪 5.0 |
| 验证 / 保存 | 每 2,000 步算 val `tar@1e-3_global`；每 20,000 步存 checkpoint；按最优 TAR 存 `best_rec.pt` |
| 估算 | 实测约 2.1 步/秒；显存 **7.5 / 8.1 GB**；纯计算约 **29 小时**（本次墙钟约 38 小时，中间约 9.3 小时机器休眠）；checkpoint 约 0.5GB/个 |
| 产出 | `output/mobilenetv2_edge_rec_pretrain_full/best_rec.pt`（含 `state_dict_model` + `state_dict_softmax_fc`） |

`best_rec.pt` 可直接被第二阶段 `edge/train.py --init-weight` 加载，第二阶段代码无需改动；支持 `--resume` 断点续训（调度器总步数与当前配置不一致时会自动重算）。

> 首轮用 lr=1e-3 / warmup 2,000 时，warmup 结束后出现 embedding 范数爆炸（xnorm 冲到 324、TAR 归零，约 1 万步后才恢复）。因此峰值降到 **5e-4**、warmup 拉长到 **5,000 步**，weight_decay 保持 3e-4。

**实测结果（2026-12-13 完成，222,209 步）**：

| 口径 | TAR@FAR1e-3 | cv10 | pair acc | xnorm |
|---|---|---|---|---|
| val 最佳 @step 180k（`best_rec.pt`） | 0.9327 | 0.9214 | 0.9790 | 22.65 |
| val 最终 @step 222k | 0.9293 | 0.9204 | 0.9785 | 22.60 |
| **test 最佳权重** | **0.9517** | 0.9480 | 0.9793 | 22.66 |
| test 最终权重 | 0.9483 | 0.9452 | 0.9788 | 22.62 |

test 口径相对基线（0.6207 / cv10 0.5746 / acc 0.9400）提升约 **+0.331**；`best_rec.pt` 取 val 最优的 step 180k，test 也略优于最终权重，第二阶段用它初始化。xnorm 在 step 4k 后稳定在 22~23，未再出现爆炸。

### 5.2 第二阶段：四任务混合微调（现有流程）

| 项目 | 值 |
|---|---|
| 脚本 / 配置 | `edge/train.py` + `configs/edge_mobilenetv2.py` |
| 总 batch | 128 = 识别 80 + 年龄/性别 24 + 表情 24 |
| 优化器 | AdamW，lr **5e-4**，wd 3e-4，**backbone ×0.1**（保护预训练特征），warmup_lr 1e-6，min_lr 1e-5 |
| 调度 | 余弦 + 线性 warmup **500 步**（主干已收敛，只需覆盖 neck/辅助头） |
| 步数 | `total_step=20,000`；log 200步 / eval 2,000步 / save 2,000步 |
| 精度 | FP16（`torch.amp`），FP32 主干权重副本用于导出 |
| 识别损失 | CosFace `s=64, m=(1.0, 0.0, 0.4)` |
| 属性损失 | 年龄段 / 性别 CE(label_smoothing 0.05)，表情 CE(0.1)（focal 开关默认关） |
| 损失权重 | 识别 1.0 / 年龄 1.5 / 性别 1.5 / 表情 1.5 |
| 选型分数 | `0.40·rec_tar_far_global + 0.20·gender_acc + 0.20·age_buf_acc + 0.20·raf_acc1`（只用于选 checkpoint） |
| 增强 | ColorJitter 0.4、RandAugment(2 ops, mag 9, 11 bins)、RandomErasing 0.25、bicubic |

**数据淹没（第二阶段，按 20,000 步）**：

| 任务 | 每步 | 每遍步数 | 20,000 步对应遍数 |
|---|---|---|---|
| 识别 | 80 | 10,331 | 1.94 |
| 年龄/性别 | 24 | 653 | 30.6 |
| 表情 | 24 | 460 | **43.5** |

识别在第二阶段只有 1.94 遍，但此时主干已由第一阶段 5 遍全量预训练获得人脸判别特征；第二阶段的作用是适配 neck/辅助头并保持识别能力，不再从零学识别。表情不超过 45 遍，过拟合由每 2,000 步验证 + best_model 选型兜住。

**显存与速度（第二阶段，8GB 卡）**：总 batch 128 峰值约 6.5GB、0.7~1.2 秒/步；总 batch >~160 会退化到系统内存（batch 320 时峰值 13.7GB、约 24 秒/步）。验证约 60~120 秒，最终 test 约 145 秒；每次验证前清梯度 + `empty_cache()`，否则第二次验证会从 68 秒劣化到 11 分钟。识别集 `num_workers=0`（MS1M 索引数百万路径，spawn 子进程会爆内存），其余 2 个 worker。

**实测结果（2026-12-13 完成，20,000 步，best @step 20k）**：

| 口径 | rec_tar@1e-3 | cv10 | pair acc | gender | age_buf (strict) | expr_acc1 | score |
|---|---|---|---|---|---|---|---|
| val 最佳 | 0.9260 | 0.9204 | 0.9792 | 0.9856 | 0.9656 (0.8943) | 0.8718 | 0.9350 |
| **test** | **0.9513** | 0.9476 | 0.9780 | **0.9856** | **0.9600** (0.8867) | **0.8735** | **0.9444** |

对比单阶段基线 test：rec 0.6207 / gender 0.9743 / age_buf 0.9651 / expr 0.8765 / score 0.8163。识别大幅提升，辅助任务基本持平或略优；识别在混合训练后与第一阶段 test 0.9517 基本一致（-0.0004），说明 backbone ×0.1 + lr 5e-4 有效保护了预训练特征。

## 6. 评估（`swinface_project/edge/evaluate.py`）

| 指标 | 实现 | 门禁 |
|---|---|---|
| `rec_tar_far_1e-3` | 10 折交叉验证，每折 300 同人 + 300 异人，TPR @ FAR=1e-3 | — |
| `rec_tar_far_global` | 6,000 对一次性算全局 ROC，TPR @ FAR=1e-3 | `> 0.999` |
| `gender_acc` | UTK test 1,949 张 | `> 0.95` |
| `age_acc` | `P(older) ≥ 0.50` 与标签比对 | 报告项 |
| `age_buf_acc` | 缓冲样本直接判对，其余按 `age_acc` | `≥ 0.90`（写进选型分数） |
| `raf_acc1` | RAF 官方 test 3,068 张 | `≥ 0.80`（软门禁，不计入 `all_pass`） |

- 训练用 val 选型，`--eval-only` 才用 test；两者走同一个 `evaluate_all`，指标实现唯一。
- **统计功效提示**：3,000 对、零错误时，FAR 的 95% 上界是 **0.00123**，已跨过 0.1% 门槛；要真正"证明"99.9%@0.1%，需要 **≥3,400 正 + ≥3,400 负且零错误**。所以现状只能报点估计，不能报置信达标。
- `age_buf_acc` 的缓冲样本占比实测：train 28.8%（4,510/15,677）、val 28.1%（548/1,949）、test 29.5%（575/1,949）。其中约 3/4 本来就能判对，所以 `age_buf_acc` 相对 `age_acc` 只高 6.6~7.5 个百分点（val 0.9590 vs 0.8912；test 0.9651 vs 0.8902）；对外引用要同时给 strict 值。
- 评估阈值 `eval_age_older_threshold=0.50` 与部署阈值 `age_older_threshold=0.55` 不同：前者用于 KPI 对齐，后者按"偏年轻靠拢"放宽。
- `--eval-only` 结束后自动可视化（`edge/visualize.py`）：从 UTK test / RAF test / MS1M test 对中各**随机抽 16 个样本**逐张预测，画成三张拼图——人脸年龄段+性别、表情、识别对余弦——保存到 `output/mobilenetv2_edge/vis_test/` 并弹窗，按任意键切换；每次运行重新抽样，终端日志会打印本次下标；三段循环带 tqdm 进度条。年龄段显示的是**所预测类别**的概率（预测 young 时显示 1−P(older)），不是固定 P(older)。
- **推理端验收口径**（`edge_faceid_infer.py` + `edge/eval_labels.py`）：传入 `--age-gender-labels`（`image_path,age,gender`）和/或 `--expression-labels`（`image,label`，1~7）后，`metrics.json` 新增 `acceptance` 段，按本节的同一套公式输出 `rec_tar_far_1e-3`（1:N 与库比对）、`gender_acc`、`age_acc`、`age_buf_acc`、`expr_acc1/acc5` 与 KPI 判断；不传标签则保持原有识别指标。识别真值由 imagefolder 图片所在文件夹名动态解析，`--prefix-map` 已移除。
- **私有数据集实测（2026-12-11，5,000 张；检测到人脸 4,489，未检测 511）**：

| 指标 | 值 | KPI |
|---|---|---|
| `rec_tar_far_1e-3`（1:N 库比对） | 0.9303 | ❌（目标 >0.999） |
| `gender_acc` | 0.8790 | ❌（目标 >0.95） |
| `age_acc` / `age_buf_acc` | 0.9891 / 0.9996 | ✅ |
| `expr_acc1` / `expr_acc5` | 0.4172 / 0.8784 | 无硬门禁 |
| EER / 工作阈值 | 0.0402 / 0.8 | — |
| genuine / impostor 余弦均值 | 0.9821 / **0.8242** | impostor 偏高，类间区分度不足 |

## 7. 导出与 OVM 合规（`swinface_project/edge/export_onnx.py`）

- opset 9 / batch 1 / TorchScript 导出器；输出 `embedding[1,512]`、`age[1,2]`、`gender[1,2]`、`expression[1,7]`；实测 16.17MB、与 PyTorch 误差 1e-15 量级。
- 图变换：MatMul+BN1d 融合成带偏置 Gemm、BN 融合进 Conv、Upsample 常量转 initializer、删除 Identity。
- 最终算子：`Add / Clip / Concat / Conv / Flatten / Gemm / GlobalAveragePool / Upsample`；`validate_ovm_graph` 会硬校验卷积核 ≤3×3、group ∈ {1, C}、Clip=ReLU6、Gemm 转置与缩放系数、Upsample=nearest，不满足直接报错。
- 元数据写入 `input_grayscale` / `age_mode` / `age_older_threshold`，部署侧读取后自动对齐预处理与判定口径。

## 8. 部署链路

| 组件 | 作用 |
|---|---|
| `edge_faceid_db/edge_onnx.py` | ONNX 推理封装：相似度只用 embedding；兼容 2 维年龄段输出与旧 1 维回归；读元数据决定灰度与阈值 |
| `edge_faceid_db/edge_build_db.py` | insightface `buffalo_s` 检测 + 5 点对齐 → 建 SQLite 库；meta 的 `model` 由 ONNX 输出目录名派生 |
| `edge_faceid_db/edge_faceid.db` | 现有 **744 条向量**（2026-12-11 重建；meta：`model=edge_mobilenetv2_edge_onnx`、`dim=512`、`align=arcface112`、`backend=onnx`） |
| `edge_faceid_infer.py` | 1:N 检索 + 可视化（多人按列布局、自适应字号）+ CSV/metrics.json/contact sheet；识别真值由 imagefolder 文件夹名解析；可选标签 CSV 输出验收指标；年龄按表格四类文本显示 |

**迁移顺序（换模型必做）**：重训 → `export_onnx.py` 导出 → `edge_build_db.py --reset` 重建库 → 在新 embedding 分布上重新标定阈值。不同口径的向量空间不可混用。当前库已用现有 ONNX 重建，第二阶段新模型上线后仍需重做。

**已知域偏移**：旧模型只在 RGB 上训练，100 张车内 NIR 实测 top-1 0.711 / EER 0.386，而 buffalo_s 为 1.000 / 0.145；阈值 0.4 时 FDIR 代理 98.9%——**降阈值不能解决域偏移**，只会把未知脸全判成已知。当前模型同样只在 RGB 上训练，上车载 NIR 前需要 NIR 微调或域适应。

## 9. 目录结构

```
SwinFace/
├─ SUMMARY.md                  本文
├─ edge_faceid_infer.py        单文件 FaceID 推理（根目录运行）
├─ edge_faceid_db/             部署侧：edge_onnx.py / edge_build_db.py / edge_faceid.db
├─ docs/superpowers/           4 篇历史设计/计划 + 本次两阶段设计/计划 2 篇
└─ swinface_project/
   ├─ configs/                 base.py（原版）+ edge_mobilenetv2.py（第二阶段）+ edge_mobilenetv2_rec_pretrain.py（第一阶段）+ edge_resnet34.py（EXPERIMENTAL）
   ├─ edge/                    本项目的唯一代码包
   │   ├─ backbones.py model.py classifier.py
   │   ├─ datasets.py dataloaders.py evaluate.py eval_labels.py
   │   ├─ visualize.py（eval-only 拼图）
   │   ├─ train.py（第二阶段）pretrain_rec.py（第一阶段）export_onnx.py
   │   └─ tests/               20 个 test_edge_*.py
   ├─ analysis/ backbones/ eval/ utils/ dataset.py model.py ...   原版 SwinFace，保持原名不改
   └─ output/                  dataset_cache / mobilenetv2_edge_2w_baseline（基线）/ mobilenetv2_edge（第二阶段）/ mobilenetv2_edge_rec_pretrain_full（第一阶段）
```

约定：原版 SwinFace 文件一律不改名、不搬目录（`utils_config.py` 也要求配置文件待在 `configs/`）；新代码只进 `swinface_project/edge/`；函数 ≤50 行。

## 10. 常用命令

```powershell
$py = "C:\Users\admin\miniforge3\envs\insightface\python.exe"   # 不要用 py 启动器

# 以下在 swinface_project\ 内执行
# 第一阶段：MS1M 纯识别预训练（5 遍，约 31~34 小时）
& $py edge\pretrain_rec.py configs/edge_mobilenetv2_rec_pretrain
& $py edge\pretrain_rec.py configs/edge_mobilenetv2_rec_pretrain --resume
& $py edge\pretrain_rec.py configs/edge_mobilenetv2_rec_pretrain --max-steps 10   # 冒烟

# 第二阶段：加载第一阶段权重做四任务混合训练
& $py edge\train.py configs/edge_mobilenetv2 --init-weight output\mobilenetv2_edge_rec_pretrain_full\best_rec.pt
& $py edge\train.py configs/edge_mobilenetv2 --max-steps 10   # 冒烟
& $py edge\train.py configs/edge_mobilenetv2 --resume         # 续训
& $py edge\train.py configs/edge_mobilenetv2 --eval-only      # 只评估（test）+弹三张预测图
& $py edge\export_onnx.py --config configs/edge_mobilenetv2 `
      --weight output\mobilenetv2_edge\best_model.pt --output output\mobilenetv2_edge\faceid.onnx
foreach ($t in Get-ChildItem edge\tests\test_*.py) { & $py $t.FullName }   # 全部测试

# 以下在仓库根目录执行
& $py edge_faceid_db\edge_build_db.py --data-dir "D:\...\recognition_test_data" --reset
& $py edge_faceid_infer.py --images "D:\...\images" --n 100 --out outputs\faceid_edge --sheet
& $py edge_faceid_infer.py --images "D:\...\私有数据集" `
      --age-gender-labels "D:\...\age_gender.csv" --expression-labels "D:\...\expression.csv"
```

## 11. 已知问题与待办

| # | 问题 | 影响 / 下一步 |
|---|---|---|
| 1 | 单阶段基线识别欠拟合（test TAR 0.6207） | 两阶段已完成：第二阶段 test 0.9513，混合训练基本无损；下一步导出 ONNX、重建库并在私有集复核 |
| 2 | 第二阶段识别仅 1.94 遍、表情 43.5 遍 | 识别由第一阶段 5 遍全量兜底；表情若仍过拟合，再把 `expression_bz` 降到 16 |
| 3 | 训练侧识别验收仍为 1:1 验证对，需求是 1:N 检索 | 推理端 `edge_faceid_infer.py` 已提供 1:N 与库比对的 TAR@FAR；训练侧是否切换待定 |
| 4 | 3,000 对的统计功效不足以"证明" 99.9% | 扩到 ≥3,400 对或改为 1:N 全库检索 |
| 5 | `age_buf_acc` 含约 28% 缓冲送分样本 | 报告时区分缓冲/非缓冲 |
| 6 | 女 × older 仅 1,708 张 | 观察该格混淆矩阵，必要时重采样 |
| 7 | 无 NIR 数据、无域适应 | 车上线前必须补，且重建库与阈值 |
| 8 | 旧 checkpoint / 旧 embedding 阈值失效 | 旧 checkpoint 已清理，仅保留基线 `best_model.pt`（566MB）；向量库已重建 744 条，新模型上线后需再次重建并复核阈值 |
| 9 | `--device cpu` 未适配（AMP 固定 cuda）；未写 TensorBoard | 调试用参数；需要曲线时再补 SummaryWriter |
| 10 | 第二阶段续训会用 checkpoint 里的 `num_steps` 覆盖配置 | 第一阶段已自动按当前配置重算；第二阶段改 `total_step` 续训前先删调度器状态 |
| 11 | 第一阶段纯计算约 29 小时（本次墙钟 38 小时，含 9.3 小时休眠），checkpoint 约 0.5GB/个 | 预留约 8GB 磁盘；可随时 `--resume` |
| 12 | 私有测试集 gender 0.879 / expr_acc1 0.417，低于训练集 | 存在域偏移；先完成两阶段重训，再在私有集上复核 |

## 12. 变更轨迹（一句话版）

2026-12-04 首版四任务 MobileNetV2（含 Adience/AffectNet、年龄回归） → 12-07 25,000 步重训（表情 50:50 采样、评估口径修正） → 12-08 灰度输入开关（后废弃） → 12-09 切回 RGB + 过滤 `<18` 岁 → 12-09 年龄改按性别分段的二分类、数据集收敛为 UTK+RAF、新增全局 TAR@FAR 与 KPI 门禁、代码重排为 `edge` 包 → 12-10 年龄/性别/表情标签统一从标签文件读取 → 12-10 `--eval-only` 增加 test 集三张预测拼图 → 12-10 推理端新增私有数据集验收指标（1:N TAR@FAR、性别/年龄/表情 acc）、标签解析模块 `eval_labels.py`，识别真值改为 imagefolder 文件夹名并移除 `--prefix-map` → 12-11 识别 TAR/FAR 统一按 rank-1 决策统计、收紧标签文件名回退、修复年龄显示 → **12-11 新增两阶段训练：`edge/pretrain_rec.py` + `configs/edge_mobilenetv2_rec_pretrain.py`（MS1M 全量、主干全放开、5 遍），第二阶段改为 `backbone_lr_scale=0.1`、`warmup_step=500`，通过 `--init-weight` 加载 `best_rec.pt`；首轮第一阶段在 lr=1e-3 下出现范数爆炸，已调整为 lr=5e-4、warmup=5,000** → **12-13 第一阶段 5 遍预训练完成（222,209 步）：val 0.9327 @step 180k、test 0.9517，xnorm 稳定在 22.6；第二阶段 lr 同步从 1e-3 降到 5e-4** → **12-13 第二阶段 20,000 步完成：test rec 0.9513 / gender 0.9856 / age_buf 0.9600 / expr 0.8735 / score 0.9444（best @step 20k）**。

旧口径最好的一次结果（仅供对照，不可与当前配置混用）：test rec 0.9317 / age_mae 6.03 / gender 0.9105 / expr 0.7391（RAF 0.8686 / AffectNet 0.6095）/ score 0.8423，baseline 0.8323。
