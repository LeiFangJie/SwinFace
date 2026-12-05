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
4. 使用本地数据集（MS1MV2 / UTK-Face_aligned_112 / RAF-DB）在 Windows 单卡训练；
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
| MS1MV2 | `E:\ov4600_models\facial-provider\archive\ms1m-arcface` | 85,742 个身份 | 按身份互斥：84,742 身份训练 / 1,000 身份验证；验证身份内生成 6,000 对（3,000 正 + 3,000 负）1:1 样本 |
| UTK-Face | `...\Facial-Profiler\data\source_data\UTK-Face_aligned_112` | 24,102 张（112×112） | 按 `(gender, age_bin)` 分层 90%/10% → 21,701 训练 / 2,401 验证；标签解析自文件名 |
| RAF-DB | `...\Facial-Profiler\data\source_data\raf` | 12,271 训练 / 3,068 测试 | 官方 `train_labels.csv` / `test_labels.csv`；标签 `1~7` 映射为 `0~6` |

- 索引/划分清单缓存于 `swinface_project/output/dataset_cache/`（`ms1m_cache.pkl`、`utk_cache.pkl`），首次扫描后启动即加载；
- 缓存记录 `version` / `root` / `seed` 等参数，不匹配时自动重建；
- 损坏图片会在样本级跳过并回退到相邻样本，且**使用实际读取样本的标签**，不会产生错标签；
- 人脸验证对预加载时会自动丢弃含坏图的样本对。

---

## 四、训练配置

| 项目 | 值 |
|---|---|
| 总 batch | 128（识别 64 + UTK 32 + RAF 32） |
| 优化器 | AdamW，`lr=1e-3`，`weight_decay=1e-4`，backbone 学习率 ×0.5 |
| 调度 | 余弦退火 + 线性 warmup（`warmup_step=4000`，构造即进入 warmup 起点） |
| 精度 | FP16（`torch.amp` 新 API） |
| 步数 | `total_step=80000`，日志每 2000 步，验证每 5000 步，保存每 4000 步 |
| 损失 | 识别 CosFace(s=64, m=1.0/0.0/0.4)；年龄 `AgeLoss(sigma=3)`；性别 CE(0.05)；表情 CE(0.1) |
| 损失权重 | 识别 1.0 / 年龄 0.05 / 性别 1.0 / 表情 1.5 |
| 最佳模型评分 | `0.40*rec_acc + 0.25*gender_acc + 0.25*expr_acc1 + 0.10*max(0, 1-age_mae/20)` |

**Windows 适配要点**
- 识别集 `num_workers=0`（MS1MV2 路径表巨大，spawn 子进程会复制数百万路径导致内存耗尽）；UTK/RAF 用 2 个 worker；
- 验证图一次性预加载为 `uint8` 数组（约 450MB），评估稳定在约 90 秒；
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
| `swinface_project/train_edge.py` | 单卡 4 任务训练入口（数据/模型/训练/评估/保存分函数） |
| `swinface_project/export_onnx.py` | 单 ONNX 导出、图简化、OVM 校验、数值校验 |
| `swinface_project/inference_edge.py` | PyTorch / ONNX 双后端单图推理 |
| `swinface_project/configs/config_mobilenetv2.py` | 边缘端训练配置（含真实本地路径） |
| `swinface_project/tests/*.py` | 15 个纯 Python 测试脚本 |

**修改**
| 文件 | 说明 |
|---|---|
| `swinface_project/model.py` | `build_model` 按 `cfg.network` 分发；原 SwinFace 分支延迟导入 |
| `swinface_project/backbones/__init__.py` | 注册 `mobilenetv2` |
| `swinface_project/dataset.py` | 延迟导入 mxnet；新增 `MS1MImageFolderDataset`、`build_ms1m_index` |
| `swinface_project/analysis/datasets.py` | 新增 UTK / RAF 数据集与分层划分；坏图标签一致性 |
| `swinface_project/analysis/__init__.py` | 去 timm 依赖；识别专用增强；4 任务 DataLoader 工厂；单卡 worker 解析 |
| `swinface_project/analysis/verification.py` | 去 timm；UTK/RAF 评估函数；单卡 rank 兼容 |
| `swinface_project/eval/verification.py` | 去 mxnet 顶层依赖；路径对验证；预加载；XNorm 修正 |
| `swinface_project/lr_scheduler.py` | 纯 PyTorch 余弦 Warmup；兼容旧格式状态 |
| `swinface_project/.gitignore` | 忽略 output/、缓存、编辑器目录 |

---

## 七、常用命令（工作目录 `swinface_project`）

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

# 单图推理
& $py inference_edge.py --weight output\mobilenetv2_edge\face_multitask.onnx --img test.jpg --backend onnx

# 全部测试
foreach ($t in Get-ChildItem tests\test_*.py) { & $py $t.FullName }
```

---

## 八、验证结果

| 项目 | 结果 |
|---|---|
| 单元/冒烟测试 | **15/15 通过** |
| 1 步 / 10 步训练 | 通过，loss 有限，checkpoint 正常保存 |
| 断点续训 | 4 步 → 恢复自 step 3 → 训练至 step 6，通过 |
| `--eval-only` | 正确加载 `best_model.pt`，四任务指标正常输出（约 90 秒） |
| ONNX 导出 | opset 9、batch 1、15.92MB，与 PyTorch 误差约 8.9e-16 |
| ONNX 算子核对 | 仅 Add/Clip/Concat/Conv/Flatten/Gemm/GlobalAveragePool/Upsample |
| 双后端推理 | PyTorch 与 ONNX 输出一致 |
| 零注意力审计 | 无 Attention / LayerNorm / Transformer / CBAM 等 |
| 函数长度规范 | 全部函数 ≤50 行 |

---

## 九、注意事项与遗留事项

1. **正式训练尚未开始**：当前 `best_model.pt` 来自 1 步冒烟，指标无实际意义；开始正式训练前可删除 `output/mobilenetv2_edge/*.pt`。
2. **旧结构 checkpoint 不兼容**：7×7 GDConv 版本的冒烟权重已归档到 `output/mobilenetv2_edge/_legacy_gdconv/`，不能用于新结构。
3. **未写 TensorBoard**：目前仅文本日志 + `training.log`；如需曲线需补充 `SummaryWriter`。
4. **`--device cpu` 未适配**：AMP 设备固定为 `cuda`，该参数仅供调试。
5. **调度器续训**：checkpoint 中的 `num_steps` 会覆盖当前配置的总步数；若改变 `total_step` 续训，请先删除调度器状态或调整配置。
6. **缓存不检测同目录内容变化**：同一数据根目录下增删图片不会触发重建，需手动删除 `output/dataset_cache/*.pkl`。
7. **识别数据单进程加载**：约 0.5 秒/步；换 NVMe 后可提高 `recognition_num_workers`。
8. **验证内存占用**：预加载验证图常驻约 450MB。
9. **checkpoint 体积**：包含模型、分类头、优化器与调度器状态，实测约 182MB（1 步冒烟）至 545MB（多步训练后）。
10. **opset 9 的 Upsample**：PyTorch 会提示 opset 11 前插值行为差异的通用警告；本模型为整数倍 nearest，实测数值一致，但需确认目标工具链接受 opset 9 `Upsample`。
11. **原版 SwinFace 路径**：`train.py` / `pretrain.py` / `swin_t` 未删除，但依赖 `timm`，当前环境未安装；`model.py` 已改为按需延迟导入。
12. **性别标签映射**：UTK-Face 文件名 gender `0`=Male、`1`=Female，推理脚本按此映射。

---

## 十、分支与提交

- 分支：`feature/edge-mobilenetv2-4task`
- 未合并到 `main`，未推送远端
- 主要提交：设计文档 → 14 个实施任务 → 两轮独立代码审查修复 → OVM 算子兼容 → 识别头 3×3 替换 → 审查遗留修复
