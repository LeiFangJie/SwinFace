# SUMMARY — SwinFace 轻量化改造（MobileNetV2 边缘端 4 任务模型）

> 日期：2026-12-05  
> 分支：`feature/edge-mobilenetv2-4task`（基于 `main`，未合并）  
> 设计文档：`docs/superpowers/specs/2026-12-04-mobilenetv2-multitask-edge-design.md`  
> 实施计划：`docs/superpowers/plans/2026-12-04-mobilenetv2-multitask-edge.md`

---

## 一、任务目标

以 SwinFace 官方源码为基础，构建一个面向边缘端（OVM 工具链，仅支持 ONNX opset 9 算子表）的轻量化多任务人脸模型：

1. 共享 **MobileNetV2（宽度固定 1.0）** 主干，**零注意力机制**（无 FAM/CBAM/SE/ECA/自注意力）；
2. YOLO 风格 **FPN + PAN** 纯卷积双向颈部（nearest 上采样 + 步长卷积下采样）；
3. 单次前向同时输出 4 个任务：
   - 人脸识别 `embedding [B, 512]`
   - 年龄回归 `age [B, 1]`
   - 性别分类 `gender [B, 2]`
   - 表情分类 `expression [B, 7]`
4. 使用本地数据集（MS1MV2 / UTK-Face / RAF-DB / Adience / AffectNet）在 Windows 单卡训练；
5. 导出**单个 ONNX 文件**（opset=9、固定 batch=1、TorchScript 原生导出器）。

---

## 二、最终模型结构

### 2.1 主干：`MobileNetV2Backbone`
- `torchvision.models.mobilenet_v2`，宽度固定 `width_mult=1.0`（参数已移除，避免配置与实际不符）；
- 首层 stem 卷积 `stride` 由 2 改为 1，使 `112×112` 输入最终输出 `7×7` 特征图；
- 默认加载 ImageNet 预训练权重，离线失败时回退随机初始化（不中断训练）；
- 多尺度输出：
  - `C3 [B, 32, 28, 28]`（`features[:7]`）
  - `C4 [B, 96, 14, 14]`（`features[7:14]`）
  - `C5 [B, 1280, 7, 7]`（`features[14:]`）

### 2.2 颈部：`YOLOPANNeck`
- 通道对齐：`C3→64`、`C4→128`、`C5→256`（1×1 Conv + BN + ReLU6）；
- Top-Down（FPN）：`Upsample(scale_factor=2, mode="nearest")` 上采样注入高层语义；
- Bottom-Up（PAN）：步长 `DWConv3×3(s=2) + PWConv1×1` 回传浅层细节；
- 输出：`P4_out [B, 192, 14, 14]`、`P5_out [B, 512, 7, 7]`。

### 2.3 四个解耦 Head

| Head | 输入 | 结构 | 输出 |
|---|---|---|---|
| RecognitionHead | `C5 [B,1280,7,7]` | `Conv1×1(1280→512)+BN+ReLU6` → `DWConv3×3(512)+BN+ReLU6` → `GAP` → `Linear(512→512)+BN1d` | `embedding [B,512]` |
| AgeHead | `P5_out` | `DWConv3×3+PW1×1+BN+ReLU6` → `GAP` → `Dropout(0.2)` → `Linear(256→1)` | `age [B,1]` |
| GenderHead | `P5_out` | 同上（隐藏 128） → `Linear(128→2)` | `gender [B,2]` |
| ExpressionHead | `P4_out [B,192,14,14]` | 同上（隐藏 256） → `Linear(256→7)` | `expression [B,7]` |

> 识别头原 7×7 GDConv 已替换为 `3×3 DWConv + GAP`，满足 OVM “仅 3×3 卷积可被 NPU 加速”的约束。模型参数量 **4,204,938（约 4.20M）**。

### 2.4 输出接口 `EdgeMultiTaskFaceNet`
- `set_output_type("Dict")`：`{"Recognition","Age","Gender","Expression"}`（推理默认）；
- `"Tuple"`：`(embedding, age, gender, expression)`（训练与 ONNX 导出）；
- `"Recognition"/"Age"/"Gender"/"Expression"/"AgeGender"`：单个任务或组合输出。

---

## 三、数据集与划分

| 数据集 | 路径 | 规模 | 划分 |
|---|---|---|---|
| MS1MV2 | `E:\ov4600_models\facial-provider\archive\ms1m-arcface` | 85,742 个身份 | 身份互斥三方划分：**83,742 训练 / 1,000 验证 / 1,000 测试**；验证/测试身份内各生成 6,000 对 1:1 样本；训练集按身份抽样，**每身份最多 10 张 → 826,449 张** |
| UTK-Face | `...\Facial-Profiler\data\source_data\UTK-Face_aligned_112` | 24,102 张（112×112） | 按 `(gender, age_bin)` 分层 80/10/10 → **19,302 训练 / 2,400 验证 / 2,400 测试**；标签解析自文件名 |
| RAF-DB | `...\Facial-Profiler\data\source_data\raf` | 12,271 训练 / 3,068 测试 | 官方 train 按类别分层 90%/10% → **11,046 训练 / 1,225 验证**；官方 test（3,068）只用于最终评估 |
| Adience | `...\Adience\AdienceGender` | 19,370 张（816×816），有效 17,452 | 5 折三方划分：**fold_0~2 训练 10,716 / fold_3 验证 3,291 / fold_4 测试 3,445**；性别 `m→0 / f→1`（对齐 UTK），年龄区间取中点 |
| AffectNet | `...\affectnet\AffectNetCustom` | 训练 37,533 / 验证 798 / 测试 3,199（112×112） | ImageFolder 8 类 → RAF 7 类；**丢弃 Contempt** → 训练 33,788 / 验证 698 / 测试 2,799 |

**合并后的任务数据池**

| 任务 | 组成 | 训练样本 |
|---|---|---|
| 识别 | MS1MV2（每身份 ≤10 张） | 826,449 |
| 年龄/性别 | UTK train + Adience train | 30,018 |
| 表情 | RAF-DB train(90%) + AffectNet train | 44,834 |

**评估集规模**

| 划分 | 识别 | 年龄/性别 | 表情 |
|---|---|---|---|
| val（选型） | 6,000 对 | 5,691 | 1,923 |
| test（最终） | 6,000 对 | 5,845 | 5,867 |

- 索引/划分清单缓存于 `swinface_project/output/dataset_cache/`（`ms1m_cache.pkl`、`utk_cache.pkl`、`raf_split_cache.pkl`），首次扫描后启动即加载；
- MS1M 索引版本为 2、UTK 划分版本为 2；旧缓存会自动重建，训练/验证/测试身份严格互斥；
- `rec_max_images_per_id` 在 dataset 构建阶段从完整索引中抽样，**修改该值不需要重建 MS1M 缓存**；
- 缓存记录 `version` / `root` / `seed` 等参数，不匹配时自动重建；
- 损坏图片会在样本级跳过并回退到相邻样本，且**使用实际读取样本的标签**，不会产生错标签；
- 人脸验证对预加载时会自动丢弃含坏图的样本对；
- AffectNet 的 8 类顺序已通过每类 25 张拼图逐类核对：`0 Anger / 1 Disgust / 2 Fear / 3 Happiness / 4 Sadness / 5 Surprise / 6 Neutral / 7 Contempt`，映射到 RAF 的 7 类并丢弃 Contempt。

---

## 四、训练配置

| 项目 | 值 |
|---|---|
| 总 batch | 140（识别 96 + 年龄/性别 20 + 表情 24） |
| 识别采样 | 每身份最多 10 张，保留全部 83,742 个训练身份 → 826,449 张 |
| 优化器 | AdamW，`lr=1e-3`，`weight_decay=3e-4`，backbone 学习率 ×0.5 |
| 调度 | 余弦退火 + 线性 warmup（`warmup_step=861`，构造即进入 warmup 起点） |
| 精度 | FP16（`torch.amp` 新 API） |
| 步数 | `total_step=17,216`，日志每 200 步，验证每 2000 步，保存每 2000 步 |
| 数据增强 | ColorJitter 0.4；RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=11)；RandomErasing 0.25 |
| 损失 | 识别 CosFace(s=64, m=1.0/0.0/0.4)；年龄 `AgeLoss(sigma=3)`；性别 CE(0.05)；表情 CE(0.1) |
| 损失权重 | 识别 1.0 / 年龄 0.05 / 性别 1.0 / 表情 1.5 |
| 最佳模型评分 | `0.40*rec_acc + 0.25*gender_acc + 0.25*expr_acc1 + 0.10*max(0, 1-age_mae/20)` |
| 预计训练时长 | 约 5 小时（RTX 5060 Laptop，稳态约 1 秒/步） |

**数据淹没处理**

训练时长统一用步数表达（不用 epoch，三路数据长度不同会产生歧义）：

| 任务 | 每步图片 | 每遍步数 | 17,216 步时遍数 |
|---|---|---|---|
| 识别 | 96 | 8,608 | 2.0 遍 |
| 年龄/性别 | 20 | 1,500 | 11.5 遍 |
| 表情 | 24 | 1,868 | 9.2 遍 |

- 每步三路都参与，梯度份额稳定；不是按频率稀疏采样；
- 总步数与各任务遍数在启动日志打印，便于核对数据覆盖情况；
- 识别池从 575 万降到 82.6 万、属性池从 3.4 万扩到 7.5 万，比例从约 169:1 降到约 11:1，落在原版 SwinFace 的健康区间。

**显存与速度**

- 8GB 显存卡上，总 batch 超过约 160 会触发系统内存回退：
  - 总 batch 320：forward 峰值 13.7GB，约 **24 秒/步**；
  - 总 batch 140：峰值约 **7GB**，约 **1 秒/步**。
- 第一步约 54 秒（CUDA/驱动初始化），后续稳态约 1 秒/步；
- 验证约 59~98 秒（最终 test 约 101 秒）；
- 每次验证前清空梯度并 `torch.cuda.empty_cache()`，避免训练态约 7GB 缓存与验证分配叠加，导致第二次验证从 68 秒劣化到 11 分钟。

**Windows 适配要点**
- 识别集 `num_workers=0`（MS1MV2 路径表巨大，spawn 子进程会复制数百万路径导致内存耗尽）；UTK/Adience/RAF/AffectNet 用 2 个 worker；
- 验证图一次性预加载为 `uint8` 数组（约 431MB），两次验证实测约 98 秒 / 59 秒；
- 不安装任何新依赖（无 pytest / timm / mxnet / pandas），测试均为纯 Python 脚本。

---

## 五、ONNX 导出与 OVM 算子核对

### 5.1 导出规格
- 默认：`opset=9`、固定 `batch=1`、TorchScript 导出器（`dynamo=False`，不依赖 onnxscript）；
- 输入 `input [1,3,112,112]`；输出 `embedding [1,512]`、`age [1,1]`、`gender [1,2]`、`expression [1,7]`；
- 文件大小 **15.92MB**，与 PyTorch 最大误差 **≈8.9e-16**；
- 预处理：`RGB, 112×112, (x/255 - 0.5)/0.5`，NCHW float32。

### 5.2 导出时的图变换
| 原始来源 | 处理 |
|---|---|
| `MatMul`（识别头无偏置 Linear） | 与 BN1d 融合为带偏置 Linear → `Gemm` |
| `BatchNormalization`（识别头 1D BN） | 融合进 Linear；其余 Conv+BN 由 PyTorch 导出器自动融合 |
| `Constant`（Upsample scales） | 转为 initializer |
| `Identity`（权重融合别名节点） | 重命名输入后删除 |

### 5.3 最终算子集（全部在 OVM 0.8 支持表内）
`Add(10) / Clip(58) / Concat(4) / Conv(75) / Flatten(4) / Gemm(4) / GlobalAveragePool(4) / Upsample(2)`

- Conv：47 个 1×1 普通卷积 + 27 个 3×3 深度卷积 + 1 个 3×3 普通卷积，**无大于 3×3 的卷积**；
- Clip：全部 `min=0.0, max=6.0`（ReLU6）；
- Gemm：全部 `TransA=0, TransB=1, Alpha=Beta=1.0`，最大维度 512（远低于 32K）；
- Upsample：全部 `mode=nearest`（`scale_factor=2`）。

导出时 `validate_ovm_graph` 会自动校验上述约束，不满足直接报错。

---

## 六、新增与修改文件

**新增**
| 文件 | 说明 |
|---|---|
| `swinface_project/backbones/mobilenetv2.py` | MobileNetV2 多尺度主干（BN 探测在 eval 模式进行） |
| `swinface_project/analysis/edge_model.py` | YOLOPANNeck + 4 个解耦 Head + `EdgeMultiTaskFaceNet` |
| `swinface_project/edge_classifier.py` | 单卡 MarginSoftmaxHead（8.5 万类） |
| `swinface_project/train_edge.py` | 单卡 4 任务训练入口（步数计划、数据/模型/训练/评估/保存分函数） |
| `swinface_project/export_onnx.py` | 单 ONNX 导出、图简化、OVM 校验、数值校验 |
| `faceid_infer.py` | 单文件 FaceID 推理：检测 → 112 对齐 → ONNX 4 任务 → 1:N → 可视化/CSV/指标 |
| `faceid_db/build_db.py` | 用 MobileNetV2 ONNX 建库（SQLite） |
| `faceid_db/edge_onnx.py` | 共享 ONNX 推理封装（embedding/年龄/性别/表情） |
| `faceid_db/faceid_edge.db` | 5 人 × 24 张 NIR 建库向量（120 条） |
| `swinface_project/configs/config_mobilenetv2.py` | 边缘端训练配置（逐行注释、真实本地路径、纯步数表达） |
| `swinface_project/tests/*.py` | 17 个纯 Python 测试脚本 |

**修改**
| 文件 | 说明 |
|---|---|
| `swinface_project/model.py` | `build_model` 按 `cfg.network` 分发；原 SwinFace 分支延迟导入 |
| `swinface_project/backbones/__init__.py` | 注册 `mobilenetv2` |
| `swinface_project/dataset.py` | 延迟导入 mxnet；新增 `MS1MImageFolderDataset`、`build_ms1m_index`、`max_images_per_id` 按身份抽样；MS1M 三方划分 |
| `swinface_project/analysis/datasets.py` | 新增 UTK / RAF / **Adience / AffectNet** 数据集与三方划分；坏图标签一致性；AffectNet 8→7 映射 |
| `swinface_project/analysis/__init__.py` | 去 timm 依赖；识别专用增强；4 任务 DataLoader 工厂（UTK+Adience、RAF+AffectNet 组合）；val/test 划分；RandAugment |
| `swinface_project/analysis/verification.py` | 去 timm；UTK/RAF 评估函数；单卡 rank 兼容 |
| `swinface_project/eval/verification.py` | 去 mxnet 顶层依赖；路径对验证；预加载；XNorm 修正 |
| `swinface_project/lr_scheduler.py` | 纯 PyTorch 余弦 Warmup；兼容旧格式状态 |
| `swinface_project/utils/utils_logging.py` | 日志文件改为 UTF-8，避免中文乱码 |
| `swinface_project/.gitignore` | 忽略 output/、缓存、编辑器目录 |

---

## 七、常用命令（`swinface_project` 内；FaceID 相关命令在仓库根目录运行）

```powershell
$py = "C:\Users\admin\miniforge3\envs\insightface\python.exe"

# 训练（正式）
& $py train_edge.py configs/config_mobilenetv2

# 冒烟训练（10 步）
& $py train_edge.py configs/config_mobilenetv2 --max-steps 10

# 断点续训
& $py train_edge.py configs/config_mobilenetv2 --resume

# 只评估（默认加载 best_model.pt）
& $py train_edge.py configs/config_mobilenetv2 --eval-only
& $py train_edge.py configs/config_mobilenetv2 --eval-only --weight output\mobilenetv2_edge\checkpoint_step_0.pt

# 导出单 ONNX（opset9 / batch1）
& $py export_onnx.py --config configs/config_mobilenetv2 `
    --weight output\mobilenetv2_edge\best_model.pt `
    --output output\mobilenetv2_edge\face_multitask.onnx

# 全部测试
foreach ($t in Get-ChildItem tests\test_*.py) { & $py $t.FullName }
```

**FaceID 相关命令（仓库根目录）**
```powershell
# 建库（默认输出 faceid_db/faceid_edge.db）
& $py faceid_db/build_db.py --data-dir "D:\Annotation\object_detecttion\recognition_test_data" --reset

# 推理 + 1:N + 可视化 + 指标（默认输出 outputs/）
& $py faceid_infer.py --images "D:\Annotation\object_detecttion\face_eyes_26_9_9\images" `
    --n 100 --out outputs\faceid_edge --sheet
```

---

## 八、验证结果

| 项目 | 结果 |
|---|---|
| 单元/冒烟测试 | **17/17 通过** |
| 数据管线 | 识别 826,449、年龄/性别 30,018、表情 44,834；三路 batch 形状正确 |
| 三方划分 | MS1M 83,742/1,000/1,000；UTK 19,302/2,400/2,400；Adience 10,716/3,291/3,445；RAF 11,046/1,225/test |
| 训练计划 | 17,216 步；识别 2.0 遍、年龄/性别 11.5 遍、表情 9.2 遍；warmup 861 步 |
| 评估集 | val：识别 6,000 对 / 年龄 5,691 / 表情 1,923；test：识别 6,000 对 / 年龄 5,845 / 表情 5,867 |
| 1/2 步冒烟 | 通过，loss 有限，checkpoint 正常保存，进程正常退出（exit 0） |
| 训练步速 | 稳态约 1 秒/步（总 batch 140，峰值显存约 7GB） |
| 验证耗时 | 训练期约 93 秒 / 59 秒；最终 test 约 101 秒（验证前清空梯度 + `empty_cache`） |
| 断点续训 | 4 步 → 恢复自 step 3 → 训练至 step 6，通过 |
| `--eval-only` | 四个任务全部使用 test 划分做最终评估 |
| FaceID NIR 实测 | 100 张同分布 NIR：MobileNetV2 top-1 0.711 / EER 0.386；buffalo_s top-1 1.000 / EER 0.145 |
| ONNX 导出 | opset 9、batch 1、15.99MB，与 PyTorch 最大误差 5.72e-06 |
| ONNX 算子核对 | 仅 Add/Clip/Concat/Conv/Flatten/Gemm/GlobalAveragePool/Upsample |
| 双后端推理 | PyTorch 与 ONNX 输出一致 |
| 零注意力审计 | 无 Attention / LayerNorm / Transformer / CBAM 等 |
| 函数长度规范 | 全部函数 ≤50 行 |

---

## 九、注意事项与遗留事项

1. **正式训练尚未开始**：当前 `best_model.pt` 来自冒烟测试（随机初始化，score≈0.43），指标无实际意义；开始正式训练前可删除 `output/mobilenetv2_edge/*.pt`。
2. **旧结构 checkpoint 不兼容**：7×7 GDConv 版本的冒烟权重已归档到 `output/mobilenetv2_edge/_legacy_gdconv/`，不能用于新结构。
3. **未写 TensorBoard**：目前仅文本日志 + `training.log`；如需曲线需补充 `SummaryWriter`。
4. **`--device cpu` 未适配**：AMP 设备固定为 `cuda`，该参数仅供调试。
5. **调度器续训**：checkpoint 中的 `num_steps` 会覆盖当前配置的总步数；若改变 `total_step` 续训，请先删除调度器状态或调整配置。
6. **缓存不检测同目录内容变化**：同一数据根目录下增删图片不会触发重建，需手动删除 `output/dataset_cache/*.pkl`；`rec_max_images_per_id` 在 dataset 层从完整索引中抽样，修改它**不需要**重建缓存。
7. **识别数据单进程加载**：完整 MS1M 索引约 575 万条路径，Windows 下不能 spawn；按身份抽样后训练样本 82.6 万，当前 batch 96，整步实测约 1 秒（含识别数据读取）。
8. **验证内存占用**：验证图预加载常驻约 431MB；训练期验证约 59~93 秒，最终 test 约 101 秒。
9. **checkpoint 体积**：包含模型、分类头、优化器与调度器状态，实测约 190MB。
10. **opset 9 的 Upsample**：PyTorch 会提示 opset 11 前插值行为差异的通用警告；本模型为整数倍 nearest，实测数值一致，但需确认目标工具链接受 opset 9 `Upsample`。
11. **原版 SwinFace 路径**：`train.py` / `pretrain.py` / `swin_t` 未删除，但依赖 `timm`，当前环境未安装；`model.py` 已改为按需延迟导入。
12. **性别标签映射**：UTK-Face 文件名 gender `0`=Male、`1`=Female；Adience 的 `m→0 / f→1` 已统一到该约定，推理脚本按此映射。
13. **8GB 显存红线**：总 batch 超过约 160 会触发系统内存回退（总 batch 320 时 forward 峰值 13.7GB、约 24 秒/步）；当前总 batch 140、峰值约 7GB、约 1 秒/步。修改任一 batch 后需重算 `total_step` 并核对启动日志。
14. **最后一步验证**：`step == total_step - 1` 会触发完整验证，看起来像"卡在退出"，实际约 1~2 分钟；已增加"训练循环结束，准备保存最终 checkpoint"日志用于区分，`--max-steps 1/2` 均验证 exit code 0。
15. **Adience 脏数据**：19,370 条中剔除性别未知 1,878、年龄无效 748（两者重叠 708），保留 17,452 条；年龄区间取中点，`(60,100)` 的中点 80 仍属粗标签噪声。
16. **AffectNet 类别映射**：8 类顺序已用逐类拼图核对，Contempt（索引 7）丢弃；映射后所有标签落在 RAF 的 `0~6`。
17. **四任务统一三方划分**：MS1M 83,742/1,000/1,000 身份（val/test 各 6,000 对）；UTK 19,302/2,400/2,400；Adience 10,716/3,291/3,445；RAF 11,046/1,225/test。训练期 `best_model.pt` 只用 val 选型；`--eval-only` 四个任务全部使用 test 做最终一次性评估。
18. **RandAugment 强度**：torchvision 默认 31 分箱，已将 `num_magnitude_bins` 显式设为 11，`magnitude=9` 对应 0~10 语义下的 90% 强度，与配置注释一致。
19. **日志口径**：训练日志输出窗口平均损失、当前/目标遍数、backbone/head 学习率、步速与 ETA；验证日志单行输出关键指标并标注 `val`；`--eval-only` 标注"最终测试集"。
20. **缓存版本**：MS1M 索引版本升到 2、UTK 划分版本升到 2；旧的 `ms1m_cache.pkl` / `utk_cache.pkl` 会自动重建（首次启动会重新扫描 MS1M，耗时较长）。
21. **FaceID 推理与建库**：`faceid_infer.py` 使用 insightface `buffalo_s` 检测+5 点对齐，再用 `faceid_db/edge_onnx.py` 跑 MobileNetV2 ONNX；支持 1:N、可视化、CSV、metrics.json、contact sheet。默认阈值 0.80 需按实际数据标定；`--fallback-whole` 用于已裁剪人脸。
22. **NIR 域偏移**：当前模型只在 RGB 数据上训练。100 张车内 NIR 实测 top-1 0.711 / EER 0.386，明显弱于 buffalo_s 的 top-1 1.000 / EER 0.145；接入车载 NIR 前需要 NIR 微调/域适应，并重新标定阈值与重建人脸库。

---

## 十、分支与提交

- 分支：`feature/edge-mobilenetv2-4task`
- 未合并到 `main`，未推送远端
- 主要提交：设计文档 → 14 个实施任务 → 两轮独立代码审查修复 → OVM 算子兼容 → 识别头 3×3 替换 → 审查遗留修复
