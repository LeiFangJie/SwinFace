# SUMMARY — SwinFace 轻量化改造（MobileNetV2 边缘端 4 任务模型）

> 日期：2026-12-05（更新 2026-12-09）  
> 分支：`feature/edge-mobilenetv2-4task`（基于 `main`，未合并）  
> 设计文档：`docs/superpowers/specs/2026-12-04-mobilenetv2-multitask-edge-design.md`、`docs/superpowers/specs/2026-12-09-rgb-and-underage-filter-design.md`  
> 实施计划：`docs/superpowers/plans/2026-12-04-mobilenetv2-multitask-edge.md`、`docs/superpowers/plans/2026-12-09-rgb-and-underage-filter.md`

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
| 总 batch | 140（识别 80 + 年龄/性别 20 + 表情 40） |
| 识别采样 | 每身份最多 10 张，保留全部 83,742 个训练身份 → 826,449 张 |
| 优化器 | AdamW，`lr=1e-3`，`weight_decay=3e-4`，backbone 学习率 ×0.5 |
| 调度 | 余弦退火 + 线性 warmup（`warmup_step=1250`），最小 lr 1e-5 |
| 精度 | FP16（`torch.amp` 新 API） |
| 步数 | `total_step=25,000`，日志每 200 步，验证每 2000 步，保存每 2000 步 |
| 数据增强 | 识别/年龄性别：ColorJitter 0.4、RandAugment(2 ops, magnitude 9, 11 bins)、RandomErasing 0.25、bicubic；表情：RAF 不做几何形变，AffectNet 加轻度 RandomAffine(±5° / 平移 2% / 缩放 0.98~1.02)，其余同上 |
| 表情采样 | RAF-DB : AffectNet = **50 : 50**（`WeightedRandomSampler`，按数据集总权重归一、替换采样） |
| 损失 | 识别 CosFace(s=64, m=1.0/0.0/0.4)；年龄 LDSLoss(sigma=3)；性别 CE(0.05)；表情 CE(0.1)（focal 开关默认关闭） |
| 训练损失权重 | 识别 1.0 / 年龄 0.05 / 性别 1.0 / 表情 2.0（直接作用于反传） |
| 最佳模型评分 | `0.40*rec_acc + 0.20*gender_acc + 0.20*expr_acc1 + 0.20*max(0, 1-age_mae/20)`；仅用于 val 选型，不反传；`expr_acc1` 为 RAF/AffectNet 按数据集 50:50 等权 |
| 训练时长 | 约 7.8 小时（2026-12-07 14:37 → 22:25，含每 2000 步验证；稳态约 0.7~1.2 秒/步） |

**数据淹没处理**

训练时长统一用步数表达（不用 epoch，三路数据长度不同会产生歧义）：

| 任务 | 每步图片 | 每遍步数 | 25,000 步时遍数 |
|---|---|---|---|
| 识别 | 80 | 10,330 | 2.4 遍 |
| 年龄/性别 | 20 | 1,500 | 16.7 遍 |
| 表情 | 40 | 1,120 | 22.3 遍 |

- 每步三路都参与，梯度份额稳定；不是按频率稀疏采样；
- 总步数与各任务遍数在启动日志打印，便于核对数据覆盖情况；
- 表情训练池 44,834 张（RAF 11,046 + AffectNet 33,788）按数据集 50:50 采样，实际覆盖约 **RAF 45 遍、AffectNet 15 遍**；
- 识别:年龄/性别 = 4:1、识别:表情 = 2:1（按每步图片数），属性与表情任务不会因识别池大而被淹没。

**显存与速度**

- 8GB 显存卡上，总 batch 超过约 160 会触发系统内存回退：
  - 总 batch 320：forward 峰值 13.7GB，约 **24 秒/步**；
  - 总 batch 140：峰值约 **7GB**，约 **0.7~1.2 秒/步**。
- 第一步约 54 秒（CUDA/驱动初始化），后续稳态约 0.7~1.2 秒/步；
- 验证约 60~120 秒（最终 test 约 145 秒）；
- 每次验证前清空梯度并 `torch.cuda.empty_cache()`，避免训练态约 7GB 缓存与验证分配叠加，导致第二次验证从 68 秒劣化到 11 分钟。

**Windows 适配要点**
- 识别集 `num_workers=0`（MS1MV2 路径表巨大，spawn 子进程会复制数百万路径导致内存耗尽）；UTK/Adience/RAF/AffectNet 用 2 个 worker；
- 验证图一次性预加载为 `uint8` 数组（约 431MB），训练期两次验证实测约 60~120 秒；
- 不安装任何新依赖（无 pytest / timm / mxnet / pandas），测试均为纯 Python 脚本。

---

## 五、ONNX 导出与 OVM 算子核对

### 5.1 导出规格
- 默认：`opset=9`、固定 `batch=1`、TorchScript 导出器（`dynamo=False`，不依赖 onnxscript）；
- 输入 `input [1,3,112,112]`；输出 `embedding [1,512]`、`age [1,1]`、`gender [1,2]`、`expression [1,7]`；
- 文件路径 `output/mobilenetv2_edge/faceid.onnx`，大小 **15.99MB**，与 PyTorch 最大误差 **≈2.15e-06**；
- 预处理：`(x/255 - 0.5)/0.5`，NCHW float32；`config.input_grayscale=True` 时先转灰度再复制 3 通道，开关写入 ONNX 元数据供建库/推理自动读取。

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
| `swinface_project/edge/` | **边缘端 4 任务的唯一代码包**（与原版 SwinFace 解耦，原版文件保持原名不改动） |
| `swinface_project/edge/backbones.py` | MobileNetV2 + ResNet34 多尺度主干（BN 探测在 eval 模式进行） |
| `swinface_project/edge/model.py` | YOLOPANNeck + 4 个解耦 Head + `EdgeMultiTaskFaceNet` + `build_edge_model` |
| `swinface_project/edge/classifier.py` | 单卡 MarginSoftmaxHead（8.5 万类） |
| `swinface_project/edge/datasets.py` | UTK/RAF/MS1M 数据集、年龄段映射与 +5 岁缓冲、缓存划分 |
| `swinface_project/edge/dataloaders.py` | 四路 transform 与 DataLoader 工厂 |
| `swinface_project/edge/evaluate.py` | 识别 TAR@FAR（10 折 + 全局）、UTK 二分类评估、RAF 评估、KPI 自检 |
| `swinface_project/edge/train.py` | 单卡 4 任务训练入口（步数计划、数据/模型/训练/评估/保存分函数） |
| `swinface_project/edge/export_onnx.py` | 单 ONNX 导出、图简化、OVM 校验、数值校验 |
| `swinface_project/edge/tests/` | 19 个纯 Python 测试脚本（`test_edge_*.py`） |
| `edge_faceid_infer.py` | 单文件 FaceID 推理：检测 → 112 对齐 → ONNX 4 任务 → 1:N → 可视化/CSV/指标；年龄按年龄段输出，表情只显示 top1；多人场景标签按列布局 + 自适应字号 + 上下避让 |
| `edge_faceid_db/edge_build_db.py` | 用边缘 ONNX 建库（SQLite） |
| `edge_faceid_db/edge_onnx.py` | 共享 ONNX 推理封装（embedding/年龄段/性别/表情） |
| `edge_faceid_db/edge_faceid.db` | 5 人 × 24 张 NIR 建库向量（120 条）；**当前为旧模型 embedding，新模型必须重建** |
| `swinface_project/configs/edge_mobilenetv2.py` | 边缘端训练配置（逐行注释、真实本地路径、纯步数表达） |
| `swinface_project/configs/edge_resnet34.py` | ResNet34 试验配置（**EXPERIMENTAL**：默认不启用、无已训练权重，仅显式 `--config` 指定时生效） |
| ~~`swinface_project/analysis/edge_model.py`~~ | **已删除**（2026-12-09 清理）：旧年龄回归版模型，无人引用，由 `edge/model.py` 取代 |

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

## 七、常用命令（训练/导出在 `swinface_project` 内；FaceID 命令在仓库根目录运行）

```powershell
$py = "C:\Users\admin\miniforge3\envs\insightface\python.exe"

# 训练（正式）
& $py edge\train.py --config configs/edge_mobilenetv2

# 冒烟训练（10 步）
& $py edge\train.py --config configs/edge_mobilenetv2 --max-steps 10

# 断点续训
& $py edge\train.py --config configs/edge_mobilenetv2 --resume

# 只评估（默认加载 best_model.pt）
& $py edge\train.py --config configs/edge_mobilenetv2 --eval-only
& $py edge\train.py --config configs/edge_mobilenetv2 --eval-only --weight output\mobilenetv2_edge\checkpoint_step_0.pt

# 导出单 ONNX（opset9 / batch1）
& $py edge\export_onnx.py --config configs/edge_mobilenetv2 `
    --weight output\mobilenetv2_edge\best_model.pt `
    --output output\mobilenetv2_edge\faceid.onnx

# 全部测试
foreach ($t in Get-ChildItem edge\tests\test_*.py) { & $py $t.FullName }
```

**FaceID 相关命令（仓库根目录）**
```powershell
# 建库（默认输出 edge_faceid_db/edge_faceid.db）
& $py edge_faceid_db\edge_build_db.py --data-dir "D:\Annotation\object_detecttion\recognition_test_data" --reset

# 推理 + 1:N + 可视化 + 指标（默认输出 outputs/）
# 年龄默认只显示年龄段（不显示回归值），表情只显示 top1
& $py edge_faceid_infer.py --images "D:\Annotation\object_detecttion\face_eyes_26_9_9\images" `
    --n 100 --out outputs\faceid_edge --sheet

# 调整年龄段判定阈值（默认 0.55，P(中老年)>=阈值 判为中老年）
& $py edge_faceid_infer.py --images "D:\Annotation\object_detecttion\face_eyes_26_9_9\images" `
    --n 100 --out outputs\faceid_edge --age-older-threshold 0.5

# 说明：不要用 Windows 的 py 启动器，它会绕过当前 conda 环境导致
# ModuleNotFoundError: No module named 'insightface'；请用 python 或上面的 $py 绝对路径。
```

---

## 八、验证结果

| 项目 | 结果 |
|---|---|
| 单元/冒烟测试 | **19/19 通过**（`swinface_project/edge/tests/`） |
| 数据管线 | 识别 826,449、年龄/性别 30,018、表情 44,834；三路 batch 形状正确 |
| 三方划分 | MS1M 83,742/1,000/1,000；UTK 19,302/2,400/2,400；Adience 10,716/3,291/3,445；RAF 11,046/1,225/test |
| 训练计划 | 25,000 步；识别 2.4 遍、年龄/性别 16.7 遍、表情 22.3 遍；warmup 1,250 步 |
| 评估集 | val：识别 6,000 对 / 年龄 5,691 / 表情 1,923；test：识别 6,000 对 / 年龄 5,845 / 表情 5,867 |
| 正式训练 | 25,000 步完成，`best_model.pt` @ step 24,999（val score 0.8512） |
| val 指标（新模型） | rec 0.9317 / age_mae 5.87 / gender 0.9411 / expr 0.7449（RAF 0.8694, AffectNet 0.6203） |
| test 指标（新模型） | rec 0.9317 / age_mae 6.03 / gender 0.9105 / expr 0.7391（RAF 0.8686, AffectNet 0.6095）/ score 0.8423 |
| test 对比 baseline | rec 0.9242→**0.9317**（+0.75pt）；gender 0.9013→**0.9105**（+0.92pt）；expr 0.7098→**0.7391**（+2.93pt，RAF +4.43pt / AffectNet +1.43pt）；age_mae 5.96→6.03（-0.07）；score 0.8323→**0.8423**（+1.00pt） |
| 1/2 步冒烟 | 通过，loss 有限，checkpoint 正常保存，进程正常退出（exit 0） |
| 训练步速 | 稳态约 0.7~1.2 秒/步（总 batch 140，峰值显存约 7GB） |
| 验证耗时 | 训练期约 60~120 秒；最终 test 约 145 秒（验证前清空梯度 + `empty_cache`） |
| 断点续训 | 4 步 → 恢复自 step 3 → 训练至 step 6，通过 |
| `--eval-only` | 四个任务全部使用 test 划分做最终评估 |
| FaceID NIR 实测（旧模型） | 100 张同分布 NIR：MobileNetV2 top-1 0.711 / EER 0.386；buffalo_s top-1 1.000 / EER 0.145 |
| FaceID 阈值标定（旧模型） | 200 张 NIR：genuine 均值 0.814 / p50 0.817；impostor 均值 0.757 / p50 0.793；EER **0.427 @ 0.806**；阈值 0.4 时 FDIR 代理 **98.9%**，会把所有人都判为已知；新模型需重建库并重新标定 |
| FaceID 年龄分段 | `0-2 / 3-9 / 10-19 / 20-29 / 30-39 / 40-49 / 50-59 / 60+`；边界 2.9→0-2、3.0→3-9、59.9→50-59、60→60+，测试通过 |
| 多人标签布局 | 3 人图三块标签两两重叠面积为 0、不越界、不遮挡其他人脸框；上方会压框时自动转下方；21 人极端场景矩形仍有效；`test_edge_faceid_infer.py` 新增 3 个用例，全部通过 |
| ONNX 导出 | opset 9、batch 1、15.99MB，与 PyTorch 最大误差 2.15e-06 |
| ONNX 算子核对 | 仅 Add/Clip/Concat/Conv/Flatten/Gemm/GlobalAveragePool/Upsample |
| 双后端推理 | PyTorch 与 ONNX 输出一致 |
| 零注意力审计 | 无 Attention / LayerNorm / Transformer / CBAM 等 |
| 函数长度规范 | 全部函数 ≤50 行 |

---

## 九、注意事项与遗留事项

1. **正式训练已完成**：`output/mobilenetv2_edge/best_model.pt` 为 step 24,999（25,000 步完整训练），val score 0.8512；旧一轮 17,216 步模型完整保留在 `output/mobilenetv2_edge_baseline/`，仅用于对比，不要与当前模型混用。
2. **旧结构 checkpoint 不兼容**：7×7 GDConv 版本的冒烟权重已归档到 `output/mobilenetv2_edge/_legacy_gdconv/`，不能用于新结构。
3. **未写 TensorBoard**：目前仅文本日志 + `training.log`；如需曲线需补充 `SummaryWriter`。
4. **`--device cpu` 未适配**：AMP 设备固定为 `cuda`，该参数仅供调试。
5. **调度器续训**：checkpoint 中的 `num_steps` 会覆盖当前配置的总步数；若改变 `total_step` 续训，请先删除调度器状态或调整配置。
6. **缓存不检测同目录内容变化**：同一数据根目录下增删图片不会触发重建，需手动删除 `output/dataset_cache/*.pkl`；`rec_max_images_per_id` 在 dataset 层从完整索引中抽样，修改它**不需要**重建缓存。
7. **识别数据单进程加载**：完整 MS1M 索引约 575 万条路径，Windows 下不能 spawn；按身份抽样后训练样本 82.6 万，当前识别 batch 80，整步实测约 0.7~1.2 秒（含识别数据读取）。
8. **验证内存占用**：验证图预加载常驻约 431MB；训练期验证约 60~120 秒，最终 test 约 145 秒。
9. **checkpoint 体积**：包含模型、8.5 万类识别分类头、优化器与调度器状态，实测约 540MB（`565,540,027` 字节）。
10. **opset 9 的 Upsample**：PyTorch 会提示 opset 11 前插值行为差异的通用警告；本模型为整数倍 nearest，实测数值一致，但需确认目标工具链接受 opset 9 `Upsample`。
11. **原版 SwinFace 路径**：`train.py` / `pretrain.py` / `swin_t` 未删除，但依赖 `timm`，当前环境未安装；`model.py` 已改为按需延迟导入。
12. **性别标签映射**：UTK-Face 文件名 gender `0`=Male、`1`=Female；Adience 的 `m→0 / f→1` 已统一到该约定，推理脚本按此映射。
13. **8GB 显存红线**：总 batch 超过约 160 会触发系统内存回退（总 batch 320 时 forward 峰值 13.7GB、约 24 秒/步）；当前总 batch 140、峰值约 7GB、约 0.7~1.2 秒/步。修改任一 batch 后需重算 `total_step` 并核对启动日志。
14. **最后一步验证**：`step == total_step - 1` 会触发完整验证，看起来像"卡在退出"，实际约 1~2 分钟；已增加"训练循环结束，准备保存最终 checkpoint"日志用于区分，`--max-steps 1/2` 均验证 exit code 0。
15. **Adience 脏数据**：19,370 条中剔除性别未知 1,878、年龄无效 748（两者重叠 708），保留 17,452 条；年龄区间取中点，`(60,100)` 的中点 80 仍属粗标签噪声。
16. **AffectNet 类别映射**：8 类顺序已用逐类拼图核对，Contempt（索引 7）丢弃；映射后所有标签落在 RAF 的 `0~6`。
17. **四任务统一三方划分**：MS1M 83,742/1,000/1,000 身份（val/test 各 6,000 对）；UTK 19,302/2,400/2,400；Adience 10,716/3,291/3,445；RAF 11,046/1,225/test。训练期 `best_model.pt` 只用 val 选型；`--eval-only` 四个任务全部使用 test 做最终一次性评估。
18. **RandAugment 强度**：torchvision 默认 31 分箱，已将 `num_magnitude_bins` 显式设为 11，`magnitude=9` 对应 0~10 语义下的 90% 强度，与配置注释一致。
19. **日志口径**：训练日志输出窗口平均损失、当前/目标遍数、backbone/head 学习率、步速与 ETA；验证日志单行输出关键指标并标注 `val`；`--eval-only` 标注"最终测试集"。
20. **缓存版本**：MS1M 索引版本升到 2、UTK 划分版本升到 2；旧的 `ms1m_cache.pkl` / `utk_cache.pkl` 会自动重建（首次启动会重新扫描 MS1M，耗时较长）。
21. **FaceID 推理与建库**：`edge_faceid_infer.py` 使用 insightface `buffalo_s` 检测+5 点对齐，再用 `edge_faceid_db/edge_onnx.py` 跑 MobileNetV2 ONNX；支持 1:N、可视化、CSV（新增 `age_range` 列）、metrics.json、contact sheet。模型年龄输出仍是回归值，标注默认显示年龄段（`--age-range` 开启，不显示连续值），`--no-age-range` 时只显示回归值；表情只显示 top1。默认阈值 0.80 是**旧模型 embedding 分布**下的实测 EER 点（EER 0.427 @ 0.806），仅适合闭环演示；人脸库已用新模型重建，但阈值仍需在新 embedding 分布上重新标定；`--fallback-whole` 用于已裁剪人脸。
22. **NIR 域偏移**：旧模型只在 RGB 数据上训练。100 张车内 NIR 实测 top-1 0.711 / EER 0.386，明显弱于 buffalo_s 的 top-1 1.000 / EER 0.145；200 张标定中阈值 0.4 时 FDIR 代理 98.9%，说明**降低阈值不能解决域偏移**，只会让未知脸全部被接受。接入车载 NIR 前需要 NIR 微调/域适应，并重新标定阈值与重建人脸库。
23. **FaceID 年龄分段**：默认 `0-2 / 3-9 / 10-19 / 20-29 / 30-39 / 40-49 / 50-59 / 60+`，采用半开区间 `[low, high)`（2.9→0-2、3.0→3-9）。依据是 test 集 age MAE 约 6.0 岁、val 约 5.9 岁：成人段宽小于 10 岁没有区分意义，儿童单独细分便于车载 OMS 使用；分段表集中在 `edge_faceid_infer.py` 的 `AGE_BINS`，修改后无需重建模型。
24. **运行解释器**：Windows 的 `py` 启动器指向系统 Python 3.12（无 insightface），即使已激活 conda 环境也可能报 `ModuleNotFoundError`；请用 `python` 或 `C:\Users\admin\miniforge3\envs\insightface\python.exe`。
25. **多人标签布局**：原 `draw_face` 逐脸独立放置标签且字号固定 1.1，块宽可达 496px，多人场景必然互相压盖。现改为 `draw_faces` 汇总全部人脸后，按中心 x 均分列宽，标签块限制在本列内并自适应字号（1.1→最低 0.35）；优先放框上方，若压到其它人脸框则按重叠面积改放框下方；人脸数极多导致列宽退化时矩形夹取到图像范围内。`draw_face` 仍可单独调用（`x_limits` / `avoid_boxes` 均为可选参数）。
26. **表情采样与评估口径**：训练时 RAF:AffectNet = 50:50（按数据集总权重归一）。验证/测试**不抽样**；`expr_acc1` 为两个数据集各自 acc1 的等权平均（RAF/AffectNet 各占 50%），不是样本加权。原因是 val 为 RAF 1,225 / AffectNet 698、test 为 RAF 3,068 / AffectNet 2,799，样本加权会让选型偏向 RAF；日志同时保留 `expr_acc1_weighted` 和分数据集 `raf` / `aff`，便于核对。
27. **训练损失权重 ≠ 选型权重**：训练反传用识别 1.0 / 年龄 0.05 / 性别 1.0 / 表情 2.0；`score_weights=(0.40,0.20,0.20,0.20)` 只用于 val 选 checkpoint，不反传。年龄 0.05 是因为 LDSLoss 单位为「年²」、raw loss 天然在几十到几百，需压低到与其他任务同量级；它不是「年龄只占 5% 重要性」，年龄的 20% 体现在选型分数里。
28. **新模型部署迁移**：`output/mobilenetv2_edge/faceid.onnx` 是新模型导出；`edge_faceid_db/edge_faceid.db` 已用该 ONNX 重建（120 条向量，与旧库逐条不同）；旧阈值 0.80 不能直接沿用，需在新 embedding 分布上重新标定 genuine/impostor 阈值。

---

## 十、分支与提交

- 分支：`feature/edge-mobilenetv2-4task`
- 未合并到 `main`，未推送远端
- 主要提交：设计文档 → 14 个实施任务 → 两轮独立代码审查修复 → OVM 算子兼容 → 识别头 3×3 替换 → 审查遗留修复 → 25,000 步全量重训（表情 50:50 采样 + 评估口径修正）→ 灰度输入开关

---

## 十一、灰度输入开关（2026-12-08）

### 任务目标

用 RGB 转灰度近似车载红外（NIR）灰度图，并保证训练、验证、1:1 评估、ONNX 导出、建库/推理整条链路使用同一灰度口径；由 `config.input_grayscale` 一个开关控制是否启用。

### 实现

| 环节 | 文件 | 行为 |
|---|---|---|
| 训练/验证 transform | `swinface_project/analysis/__init__.py` | `_maybe_gray` 在四条 transform 首位插入 `Grayscale(3)`（PIL `convert("L")`，ITU-R 601-2） |
| 1:1 评估读图 | `swinface_project/eval/verification.py` | `load_pair_arrays(..., input_grayscale=False)`，开启时 `convert("L").convert("RGB")` |
| 训练装载 | `swinface_project/edge/train.py` | `build_data` 把 `cfg.input_grayscale` 传入 `load_pair_arrays` |
| 导出 | `swinface_project/export_onnx.py` | `set_preprocess_metadata` 把开关写入 ONNX `metadata_props["input_grayscale"]` |
| 部署推理 | `edge_faceid_db/edge_onnx.py` | `EdgeOnnxRecognizer` 从 ONNX 元数据读取；旧模型缺省按 RGB |
| 开关 | `swinface_project/configs/edge_mobilenetv2.py` | `config.input_grayscale = True` |

模型结构、ONNX 输入形状 `[1,3,112,112]`、OVM 算子表均不变；灰度通过复制 3 通道实现。

### 验证结果

| 测试 | 结果 |
|---|---|
| `edge/tests/test_edge_grayscale_input.py` | PASS（四条 transform、dataset 链路、`load_pair_arrays`、ONNX blob、PIL/cv2 亮度最大差 1） |
| `edge/tests/test_edge_pairs_verification.py` | PASS |
| `edge/tests/test_edge_onnx_export.py` | PASS（ONNX 元数据 `input_grayscale=1`，opset 9 / batch 1，数值误差 3.19e-16） |

### 注意事项

1. 开启灰度后必须用同一开关重新训练、重新导出 ONNX、重建 `faceid_db` 向量库并重新标定阈值；不同口径的向量空间不可混用。
2. 旧 ONNX 没有 `input_grayscale` 元数据，部署侧按 RGB 处理（保持旧行为）。
3. 训练侧用 PIL `convert("L")`，部署侧用 `cv2.COLOR_BGR2GRAY`，系数相同，逐像素最大差 1。
4. 已删除此前的预处理契约文件、checkpoint 口径校验、库/模型一致性检查与 `--grayscale` 参数，避免过度防御。

---

## 十二、切回 RGB 输入与 DMS 未成年人过滤（2026-12-09）

### 任务目标

1. 关闭灰度输入开关（`config.input_grayscale = False`），恢复 RGB 模式训练与评估；推理和部署脚本保持不动。
2. 面向车载 DMS 成年人场景，在年龄/性别任务（UTK-Face 与 Adience）加载前过滤 `< 18` 岁数据，并在配置文件中提供一键开关，且 `train` / `val` / `test` 同步过滤以保证训练与评估口径一致。

### 关键修改

| 模块 | 文件 | 修改内容 |
|---|---|---|
| 训练配置 | `swinface_project/configs/edge_mobilenetv2.py` | `config.input_grayscale = False`；新增 `config.filter_underage = True` 与 `config.min_age = 18`（本地 `total_step` 已调整为 `30000`） |
| 数据集划分与加载 | `swinface_project/analysis/datasets.py` | `build_utk_split`、`UTKFaceAlignedDataset`、`build_adience_items`、`AdienceDataset` 新增 `min_age=None` 参数；过滤 `age < min_age` 样本，并在 `utk_cache.pkl` 写入及校验 `min_age` 实现缓存隔离 |
| DataLoader 工厂 | `swinface_project/analysis/__init__.py` | `_build_edge_age_gender_datasets` 读取 `config.filter_underage` / `config.min_age`，向 `train` / `val` / `test` 同步透传 `min_age`（未配置时默认不启用，保持向后兼容） |
| 单元测试 | `swinface_project/tests/test_config_build.py`、`test_analysis_datasets.py`、`test_adience_affectnet_datasets.py`、`test_edge_dataloaders.py` | 补充配置默认值、UTK/Adience `min_age` 边界值（18 岁保留、17/17.5 岁过滤）、缓存隔离及开关关闭回归测试 |

### 验证结果

- `test_config_build.py`、`test_analysis_datasets.py`、`test_adience_affectnet_datasets.py`、`test_edge_dataloaders.py`、`test_edge_grayscale_input.py`、`test_bad_image_fallback.py` 共 6 项测试全部 `PASS`（`C:\Users\admin\miniforge3\envs\insightface\python.exe`）。
- 全分支代码审查结论：`Ready to merge: Yes`（0 Critical / 0 Important）。

### 注意事项

1. **缓存自动隔离**：`utk_cache.pkl` 已纳入 `min_age` 校验，切换 `filter_underage` 或修改 `min_age` 后首次启动会自动重建缓存。
2. **RGB 向量库迁移**：推理与部署脚本未作改动；后续使用 RGB 重新训练并导出 ONNX 后，需重新生成 `faceid_db` 向量库并标定匹配阈值，切勿与旧灰度向量库混用。
3. **Adience 区间过滤规则**：Adience 年龄区间标注按中点数值过滤（如 `(15, 20)` 中点 `17.5 < 18` 会被剔除）。

