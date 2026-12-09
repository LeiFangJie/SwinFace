# SwinFace 轻量化改造设计文档（MobileNetV2 边缘端 4 任务单 ONNX 模型）

> ⚠️ 历史文档：文中命令与文件名在 2026-12-09 的 edge/ 重构后已失效，现行命令以仓库根目录 SUMMARY.md 为准。

> 日期：2026-12-04  
> 工作目录：`E:\ov4600_models\facial-provider\SwinFace`  
> 运行环境：`C:\Users\admin\miniforge3\envs\insightface`（Windows 11 + 单卡 NVIDIA GeForce RTX 5060 Laptop GPU，PyTorch 2.14.0+cu130，torchvision 0.29.0+cu130，onnx 1.23.2，onnxruntime 1.32.0，cv2 5.1.0，sklearn 1.9.1，tensorboard 2.21.0；未安装 `timm`、`mxnet`、`pandas`）

---

## 1. 意图与背景

原版 SwinFace 使用 Swin Transformer 主干与 11 分支 FAM（含 CBAM 通道注意力）+ TSS + OM，面向 43 项人脸任务，参数量大、包含对边缘 NPU 不友好的多头自注意力/LayerNorm/CBAM 等算子，且训练脚本强依赖 Linux `nccl`、`mxnet`、`timm` 与多套未提供的外部数据集。

本次改造以本地 SwinFace 官方源码为基础，构建一个面向边缘端部署的轻量化多任务人脸模型：
- 共享 **MobileNetV2（width_mult=1.0）** 主干；
- **零注意力机制**（不使用 FAM、CBAM、SE、ECA 等任何注意力模块）；
- 采用类似 YOLO 的**纯卷积多尺度 Neck + 解耦多任务 Head**，单次前向推理同时完成 **4 项任务**：
  1. 人脸识别（Face Recognition，512 维特征向量）
  2. 年龄估计（Age Estimation，连续值回归）
  3. 性别识别（Gender Classification，2 分类）
  4. 表情识别（Facial Expression Recognition，7 分类）
- 仅使用本地已有的三个数据集（MS1MV2、UTK-Face_aligned_112、RAF-DB）在本机 Windows 单卡从头/基于 ImageNet 预训练重启训练；
- 最终导出为**单个 ONNX 文件**，一次前向推理同时输出 4 个任务的结果；
- 遵循最小侵入原则：不删除原仓库文件，不大规模重写无关模块，优先复用并扩展 SwinFace 现有的数据集管理、损失函数、采样、验证与训练回调框架。

---

## 2. 目标、非目标与反目标

### 目标（Goals）
1. **模型轻量化与边缘算子友好**：仅使用标准卷积（Conv2d / Depthwise Conv2d / Pointwise Conv2d，**卷积核不超过 3×3**）、BatchNorm、ReLU6、Nearest 上采样（`Upsample(scale_factor=2, mode="nearest")`）、Concat、AdaptiveAvgPool2d（导出为 GlobalAveragePool）、Flatten、Linear（导出为 Gemm）算子；不含任何注意力机制、Transformer、LayerNorm、Bilinear/Bicubic 插值。
2. **输入与输出规格明确**：输入 `[B, 3, 112, 112]` RGB 归一化至 `[-1, 1]`；单次前向输出 `embedding [B, 512]`、`age [B, 1]`、`gender [B, 2]`、`expression [B, 7]`。
3. **数据集完全本地可用且防泄露**：三个数据集均要有清晰的训练/验证划分（特别是 MS1MV2 严格按身份 ID 划分训练与验证，杜绝身份泄露），并具备索引缓存以消除重复全盘扫描耗时。
4. **Windows 单卡可稳定开跑且零额外安装包**：完全移除对 `timm`、`mxnet`、`pandas` 与 Linux `nccl` 的硬依赖，在当前 `miniforge/insightface` 环境中直接可训练、可验证、可断点续训、可导出 ONNX 并完成 ONNXRuntime 一致性校验。
5. **保持与原项目代码风格和接口习惯一致**：保留原有 `swin_t` 与原脚本不删除，通过新增模块/分支开关（如 `cfg.network = "mobilenetv2"`）无缝集成到 `backbones/`、`model.py`、`analysis/`、`configs/`、`train.py`、`inference.py`、`torch2onnx.py`。

### 非目标（Non-goals）
- 不支持 CelebA 其余 39 项面部属性（仅保留人脸识别、年龄、性别、表情 4 项任务）。
- 不做边缘芯片厂商私有工具链转换（如 RKNN/TensorRT 量化校准脚本），本次交付到标准可验证的单 ONNX 文件为止。
- 不删除原有 SwinTransformer、FAM/CBAM、pretrain.py、eval_ijbc.py 等文件。

### 反目标（Anti-goals，出现即视为失败）
- 网络中混入任何注意力算子（SE/CBAM/ECA/FAM/Self-Attention）。
- 人脸识别按图片随机切分导致同身份出现在训练和验证集（数据泄露）。
- 导出多个 ONNX 文件，或 ONNX 无法通过 `onnxruntime` 验证，或 PyTorch 与 ONNX 输出存在明显数值偏差（max abs diff > 1e-4）。
- 代码在未安装 `timm`/`mxnet`/`pandas` 的当前环境中因顶层 `import` 直接崩溃。

---

## 3. 备选方案与已选方案

前期讨论并评估了三个架构方案：
- **方案 A：极简单尺度 4-Head**：MobileNetV2 输出单尺度 `7×7×1280`，4 个 Head 直接接在最后一层。优点是体积最小（~2.8M），缺点是年龄与表情无法利用浅中层局部纹理（皱纹、嘴角、眼部细节）。
- **方案 B（用户已选）：YOLO 风格轻量 FPN+PAN 颈部（Nearest 上采样 + 步长卷积下采样）+ 4 个解耦 Head**：MobileNetV2 提取多尺度特征 `C3/C4/C5`，经过经典的 YOLO 风格自顶向下（FPN，`nearest` 上采样）与自底向上（PAN，步长卷积下采样）双向纯卷积融合，输出 `P4_out [14×14]` 与 `P5_out [7×7]` 供人脸分析解耦 Head 使用，同时人脸识别 Head 直接从深层 `C5` 走 `1×1 降维 + 3×3 深度卷积 + GAP` 分支。兼顾边缘端纯卷积零注意力约束与多任务（尤其细粒度表情/年龄）精度，参数量约 ~4.0M。
- **方案 C：保留原版 `ModelBox` 四段式仅去 CBAM**：改动小但保留了臃肿的 `512→512` 连续全连接层，不符合 YOLO 风格轻量化多头设计且导出 ONNX 不直观。

**结论**：采用 **方案 B**。

---

## 4. 模型架构详细设计（方案 B）

### 4.1 共享 Backbone：`MobileNetV2Backbone`（新增于 `swinface_project/backbones/mobilenetv2.py`）
- 基于 `torchvision.models.mobilenet_v2` 架构，宽度固定为 `width_mult=1.0`（不暴露宽度倍率参数，避免配置与实际不符），并在 `backbones/__init__.py` 注册 `name == "mobilenetv2"`。
- **针对 `112×112` 人脸输入的关键适配**：
  - 将首层 stem 卷积（`features[0][0]`）的步长从 `stride=2` 改为 `stride=1`（保留 `3×3, 3→32, padding=1`）。
  - 这样在 `112×112` 输入下，后续 4 次下采样后最终特征图空间尺寸为 **`7×7`**（与原版 SwinFace 和 MobileFaceNet 对齐），避免 `stride=2` 导致最终压缩到 `4×4` 丢失人脸细节。
- **预训练权重初始化（默认开启，可配置关闭）**：
  - 支持加载 `torchvision` 官方 `MobileNet_V2_Weights.IMAGENET1K_V1`（所有卷积核形状完全一致，改 `stride=1` 不影响权重加载）；若离线环境下载失败或 `cfg.pretrained=False`，则安全回退到随机初始化（Kaiming 初始化）并记录日志，不中断训练。
- **多尺度特征提取点**（输入 `112×112×3`，`features` 共 19 层 `0..18`）：
  - `C3`：`features[:7]` 输出，形状 `[B, 32, 28, 28]`（下采样 4×，中浅层局部纹理）
  - `C4`：`features[:14]` 输出，形状 `[B, 96, 14, 14]`（下采样 8×，中层部件语义）
  - `C5`：`features[:19]` 输出，形状 `[B, 1280, 7, 7]`（下采样 16×，高层全局语义）

### 4.2 零注意力 YOLO 风格 FPN+PAN 颈部：`YOLOPANNeck`（Nearest 上采样 + 步长卷积下采样，零注意力）
采用 YOLO 风格的轻量双向特征金字塔（Top-Down FPN + Bottom-Up PAN），所有融合块均为深度可分离卷积（DWConv3×3 + PWConv1×1）+ BN + ReLU6，**上采样严格使用 `nn.Upsample(scale_factor=2, mode="nearest")`**（无 bilinear/bicubic，边缘 NPU 原生友好）：

1. **通道对齐（Lateral Projections）**：
   - `L3 = Conv1×1(32→64) + BN + ReLU6` (`C3 → [B, 64, 28, 28]`)
   - `L4 = Conv1×1(96→128) + BN + ReLU6` (`C4 → [B, 128, 14, 14]`)
   - `L5 = Conv1×1(1280→256) + BN + ReLU6` (`C5 → [B, 256, 7, 7]`)
2. **Top-Down 路径（FPN，`nearest` 上采样注入高层语义）**：
   - `U4 = Upsample(scale_factor=2, mode="nearest")(L5)` (`[B, 256, 14, 14]`)
   - `P4_td = DSConvBlock(Concat([L4, U4]) [384→128])` (`[B, 128, 14, 14]`)
   - `U3 = Upsample(scale_factor=2, mode="nearest")(P4_td)` (`[B, 128, 28, 28]`)
   - `P3_out = DSConvBlock(Concat([L3, U3]) [192→64])` (`[B, 64, 28, 28]`)
3. **Bottom-Up 路径（PAN，步长卷积下采样回传浅层纹理细节）**：
   - `D4 = DWConv3×3(s=2) + PWConv1×1(64→128) + BN + ReLU6 (P3_out)` (`[B, 128, 14, 14]`)
   - `P4_out = DSConvBlock(Concat([P4_td, D4]) [256→192])` (`[B, 192, 14, 14]`)
   - `D5 = DWConv3×3(s=2) + PWConv1×1(192→256) + BN + ReLU6 (P4_out)` (`[B, 256, 7, 7]`)
   - `P5_out = DSConvBlock(Concat([L5, D5]) [512→512])` (`[B, 512, 7, 7]`)

其中 `DSConvBlock(in_c → out_c)` 为 `DWConv3×3(in_c, s=1, groups=in_c, bias=False) + BN + ReLU6 + Conv1×1(in_c→out_c, bias=False) + BN + ReLU6`。

> 设计说明：完整保留 YOLO FPN+PAN 双向特征交互，让高分辨率浅层细节（皱纹、嘴角/眼周微表情）与深层全局语义双向融合；全部上采样仅用 `nearest`，无任何注意力算子与动态 shape 操作。

### 4.3 4 个解耦多任务 Head（Decoupled Heads）

1. **人脸识别头（RecognitionHead）** — 独立走 Backbone 深层 `C5 [B, 1280, 7, 7]`（保护身份特征免受分析任务冲突，并保留空间位置敏感性）：
   - `Conv1×1(1280→512, bias=False) + BN2d + ReLU6` → `[B, 512, 7, 7]`
   - `DWConv3×3(512, groups=512, padding=1, bias=False) + BN2d + ReLU6` → `[B, 512, 7, 7]`（替代原 7×7 GDConv，满足 OVM “卷积核不超过 3×3 才可被 NPU 加速”的约束）
   - `AdaptiveAvgPool2d(1, 1) → Flatten(1)` → `Linear(512→512, bias=False) + BN1d(512, eps=2e-5)` → 输出 `embedding [B, 512]`
   - 说明：与 ArcFace / MobileFaceNet 惯例一致，推理输出的 `embedding` 为 BN 后 512 维特征（计算余弦相似度时由下游或验证代码做 L2 归一化；训练时 `PartialFC` 内部也会做 `F.normalize`）。导出时 `Linear + BN1d` 会融合为带偏置的单个 `Gemm`。

2. **年龄回归头（AgeHead）** — 接 `P5_out [B, 512, 7, 7]`（经 FPN+PAN 双向融合后的全尺度语义+肤质细节特征）：
   - `DWConv3×3(512, s=1) + BN + ReLU6 + Conv1×1(512→256) + BN + ReLU6`
   - `AdaptiveAvgPool2d(1, 1) → Flatten(1) → Dropout(0.2) → Linear(256→1)` → 输出 `age [B, 1]`（连续年龄值，单位：岁；eval/ONNX 模式下 Dropout 自动恒等消除）。

3. **性别分类头（GenderHead）** — 接 `P5_out [B, 512, 7, 7]`（全局脸型结构 + 多尺度融合特征）：
   - `DWConv3×3(512, s=1) + BN + ReLU6 + Conv1×1(512→128) + BN + ReLU6`
   - `AdaptiveAvgPool2d(1, 1) → Flatten(1) → Dropout(0.2) → Linear(128→2)` → 输出 `gender [B, 2]`（logits，对应 UTK-Face 标签 `0: Male`, `1: Female`）。

4. **表情分类头（ExpressionHead）** — 接 `P4_out [B, 192, 14, 14]`（经 FPN+PAN 语义增强后的 `14×14` 中高分辨率特征，保留眉眼/嘴角等微表情空间细节）：
   - `DWConv3×3(192, s=1) + BN + ReLU6 + Conv1×1(192→256) + BN + ReLU6`
   - `AdaptiveAvgPool2d(1, 1) → Flatten(1) → Dropout(0.2) → Linear(256→7)` → 输出 `expression [B, 7]`（logits，对应 RAF-DB 类别 0~6，即原标签 1~7 减 1：0=Surprise, 1=Fear, 2=Disgust, 3=Happiness, 4=Sadness, 5=Anger, 6=Neutral）。

### 4.4 统一模型封装：`EdgeMultiTaskFaceNet`（位于 `swinface_project/analysis/edge_model.py`，由 `model.py` 的 `build_model(cfg)` 构建）
- 为了与 SwinFace 现有训练/验证习惯兼容，`EdgeMultiTaskFaceNet` 支持 `set_output_type(output_type)`：
  - `"Dict"`（默认，用于推理）：返回 `{"Recognition": embedding, "Age": age, "Gender": gender, "Expression": expression}`
  - `"Tuple"`（用于 ONNX 导出与高速训练前向）：按固定顺序返回元组 `(embedding, age, gender, expression)`
  - `"Recognition"` / `"Age"` / `"Gender"` / `"Expression"` / `"AgeGender"`（用于各任务验证回调，直接无缝复用现有验证接口）
- **单次前向 ONNX 导出**：导出时令 `output_type = "Tuple"`（或专用薄封装），确保 ONNX 图内无 Python 字典/分支控制流，单次前向严格输出 4 个张量：
  - 输入名：`["input"]`，shape `["batch", 3, 112, 112]`（或固定 `[1, 3, 112, 112]` 可通过命令行参数 `--dynamic-batch` 切换，默认支持动态 batch）
  - 输出名：`["embedding", "age", "gender", "expression"]`，对应 shape `[B, 512]`, `[B, 1]`, `[B, 2]`, `[B, 7]`。

---

## 5. 数据集处理、划分与复用策略

三个本地数据集的具体位置与处理方案如下（全部统一归一化：`mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]`，输入尺寸 `112×112`）：

### 5.1 MS1MV2（人脸识别）
- **路径**：`E:\ov4600_models\facial-provider\archive\ms1m-arcface`
- **现状**：25,175 个按身份命名的文件夹，内部为已对齐 `112×112` JPG 图像，无 `.rec/.idx` 与 `.bin` 验证文件。
- **ID 级严格训练/验证划分（核心防泄露设计）**：
  - 首次加载时扫描目录并生成本地 JSON/NPZ 索引缓存文件（保存到 `cfg.cache_dir`，默认 `swinface_project/output/dataset_cache/`），后续启动秒级加载，无需再次遍历 25,175 个文件夹。
  - 使用固定随机种子（`seed=2048`）对全部有效身份目录排序并打乱：
    - 筛选图片数 `>= 2` 的身份，随机划出 **`val_num_ids = 1000` 个独立身份**作为验证身份池（绝不进入训练集）；
    - 剩余 **~24,175 个身份**全部划为训练集，类别索引连续重映射到 `[0, num_train_classes - 1]`，`cfg.num_classes` 与 `cfg.num_image` 在运行期从缓存动态同步，确保 `PartialFC` 类别数 100% 精确。
  - **1:1 人脸验证对构造（对齐 LFW 协议）**：
    - 仅从验证身份池（1,000 个未见身份）中用固定种子生成 **`6,000` 对验证样本**（3,000 对同人正样本 + 3,000 对不同人负样本），结果同样落盘缓存。
    - 训练期验证直接复用 [eval/verification.py](swinface_project/eval/verification.py) 的 10 折交叉验证逻辑（去除其中顶层 `import mxnet` 硬依赖，改用 OpenCV/PIL 读图），输出 **Accuracy（原图 + 水平翻转融合）**、**TAR@FAR=1e-3** 与 **XNorm**；同时保留加载外部 `.bin` 文件的能力（若后续补充 `lfw.bin` 等可直接启用）。
- **数据增强**：随机水平翻转（`RandomHorizontalFlip(0.5)`）+ 轻量 `ColorJitter(0.15, 0.15, 0.15)`（识别任务不引入强几何形变）。

### 5.2 UTK-Face（年龄 + 性别）
- **路径**：`E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\UTK-Face_aligned_112`
- **现状**：24,102 张已对齐 `112×112` RGB 图像，分布在 `part1/part2/part3`，文件名 `{age}_{gender}_{race}_{timestamp}.jpg` 全部有效（0 异常，`age ∈ [1, 116]`，`gender ∈ {0, 1}`）。
- **训练/验证划分**：
  - 直接扫描 `UTK-Face_aligned_112` 解析文件名标签（不依赖指向旧目录的 `utk_face_labels.csv`）。
  - 使用固定随机种子（`seed=2048`）按 **`(gender, age_bin)` 分层抽样（Stratified Split）** 划分为 **90% 训练集（~21,692 张）/ 10% 验证集（~2,410 张）**，划分清单同样缓存到 `cfg.cache_dir` 保证复现性与跨断点一致。
- **采样对齐机制（复用 SwinFace 设计）**：
  - 复用 SwinFace 的多数据集长度对齐策略：由于训练循环按 `zip(rec_loader, utk_loader, raf_loader)` 或循环迭代器推进，相比原版将数百万条路径重复拷贝到 Python list 占用大量内存，改用**轻量索引循环采样（或对较小数据集使用 `itertools.cycle` / 取模索引）**，既保证每个 step 都能稳定采出对应 batch，又显著降低 Windows 下的内存占用与启动时间。
- **数据增强（训练）**：`RandomHorizontalFlip(0.5)` + `RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))` + `ColorJitter(0.2, 0.2, 0.2, 0.05)` + `RandomErasing(p=0.2)`（基于 `torchvision.transforms`，零 `timm` 依赖）。

### 5.3 RAF-DB（表情）
- **路径**：`E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\raf`
- **现状**：官方划分完备：
  - 训练集：`train_labels.csv`（12,271 张），图像位于 `DATASET/train/{label}/{image}`（`100×100` 对齐图）
  - 验证/测试集：`test_labels.csv`（3,068 张），图像位于 `DATASET/test/{label}/{image}`
  - 标签 `1~7` 统一减 1 映射为 `0~6`。
- **数据增强（训练）**：`Resize((112, 112))` + 与 UTK-Face 同等的 `torchvision` 增强（水平翻转、轻量仿射、色彩抖动、RandomErasing）；验证时仅 `Resize((112, 112))` + 标准化。

---

## 6. 训练流程、损失函数与工程适配

### 6.1 复用与改造策略
保留原 SwinFace 训练主循环的“**多任务分批拼接单次前向 + 按 `features_cut` 切分各任务输出算损失**”机制，并做如下必要改造：
1. **Windows 单卡原生运行（保留多卡扩展性）**：
   - 在 `train.py` 中：当未设置分布式环境变量（`WORLD_SIZE` 不存在或为 `1`）时，**不调用 `distributed.init_process_group("nccl")`**，直接以单卡模式运行；若在 Linux 多卡下通过 `torchrun` 启动，则自动走 DDP（支持 `nccl` / `gloo` 自动选择）。
   - `utils/utils_callbacks.py` 与 `analysis/verification.py` 统一通过 `utils.utils_distributed_sampler.get_dist_info()` 获取 `(rank, world_size)`，单卡下不触发 `distributed.all_reduce` / `distributed.get_rank()` 崩溃。
2. **识别分类头（`PartialFC` 适配单卡 + 修复原版 Bug）**：
   - 单卡环境下，MS1MV2 训练集约 `24,175` 类、`embedding_size=512`，全量权重矩阵仅 `24,175 × 512 × 4B ≈ 47 MB` 显存，非常轻量！
   - 因此提供单卡可直接运行的 `MarginSoftmaxHead`（或让 `PartialFC` / `PartialFCAdamW` 在单卡非分布式下自动跳过 `all_gather`、且支持 `sample_rate=1.0` 全类计算，同时修复原版 `partial_fc.py` 参数组必须放最后导致的索引覆写 bug）。全类 `sample_rate=1.0` 在 2.4 万类下收敛比采样更稳且显存开销极小。
3. **损失函数配置（4 项任务）**：
   - **人脸识别**：复用 `losses.py` 中的 `CombinedMarginLoss(s=64, m1=1.0, m2=0.0, m3=0.4)`（CosFace，同原版 SwinFace）。
   - **年龄回归**：复用 `analysis/losses.py` 中的 `AgeLoss(total_iter=cfg.total_step, sigma=3.0)`（前期偏 L2 快速收敛，后期过渡到抗离群点的高斯鲁棒损失），同时在验证期汇报真实 MAE（岁）。
   - **性别分类**：`nn.CrossEntropyLoss(label_smoothing=0.05)`。
   - **表情分类**：`nn.CrossEntropyLoss(label_smoothing=0.1)`（复用原版 `RAF_LABEL_SMOOTHING=0.1` 设定；同时可配置类别加权 `use_expression_class_weights` 应对 RAF-DB 类别不平衡，默认先不加权或温和开方加权，留作配置项）。
   - **多任务损失权重**（集中配置在新建的 `configs/config_mobilenetv2.py` 中）：
     - `recognition_loss_weight = 1.0`
     - `age_loss_weight = 0.05`（注：`AgeLoss` 初期量级为 `(y - \hat{y})^2 / 2`，年龄差 20 岁时 loss ≈ 200，若权重为 1.0 会完全淹没 CosFace（约 20~35）与 CE（约 0.7~2.0），因此按量级平衡设默认权重并支持自由调节，是防止梯度主导的关键最佳实践）
     - `gender_loss_weight = 1.0`
     - `expression_loss_weight = 1.5`
4. **优化器、学习率与混合精度（适配 RTX 5060 单卡 8GB 显存）**：
   - 优化器：`AdamW(lr=1e-3, weight_decay=1e-4)`（若加载 ImageNet 预训练权重，backbone 参数组可用 `lr * 0.5`，其余 Head 与 Margin 分类权重用 `lr`，便于快速适应人脸域）。
   - 学习率调度：在 `lr_scheduler.py` 中移除对 `timm` 的强依赖，使用纯 PyTorch 实现带线性 Warmup 的 `CosineWarmupScheduler`（兼容 `step_update` / `get_update_values` / `state_dict` / `load_state_dict` 原接口）。
   - 混合精度：采用 PyTorch 2.x 规范 API `torch.amp.autocast("cuda", enabled=cfg.fp16)` 与 `torch.amp.GradScaler("cuda", enabled=cfg.fp16)`，消除废弃 API 警告。
   - 默认 Batch Size（单卡总 batch=128，显存预计仅占 2~3 GB，留足余量）：
     - `recognition_bz = 64`（人脸识别类别多，给大比例 batch 更稳）
     - `age_gender_bz = 32`
     - `expression_bz = 32`
   - 步数与周期：`total_step = 80000`（可配），`warmup_step = 4000`，每 `verbose = 2000` 步运行全量 4 任务验证并写入 TensorBoard + `training.log`，每 `save_verbose = 4000` 步保存完整可续训 checkpoint，同时按综合指标自动额外保存 `best_model.pt`。
   - **实现方默认工程约定**：
     - 综合评分公式（`[0, 1]`，越大越好）：`score = 0.40 * rec_acc + 0.25 * gender_acc + 0.25 * exp_acc + 0.10 * max(0.0, 1.0 - age_mae / 20.0)`，各指标同时独立记录历史最优值。
     - `EdgeMultiTaskFaceNet` 的 checkpoint 统一使用 `"state_dict_model"` 保存完整模型权重（含 Backbone + Neck + 4 Heads），连同 `"state_dict_softmax_fc"`、`"state_optimizer"`、`"state_lr_scheduler"`、`"epoch"`、`"global_step"`、`"best_score"` 一起落盘；原版 `swin_t` 仍保持原有 4 分块键名兼容。
5. **验证回调闭环（复用并扩展 `analysis/verification.py` 与 `utils/utils_callbacks.py`）**：
   - **人脸识别验证**：MS1MV2 ID-disjoint 6,000 对验证集 → 输出 `Rec Acc (Flip)`、`TAR@FAR=1e-3`、`XNorm`。
   - **年龄与性别验证**：新增 `UTKFaceVerification`（仿照 `FGNetVerification` 风格）→ 同时输出 `Age MAE` 与 `Gender Acc@1`。
   - **表情验证**：复用 `RAFVerification`（移除 `timm.utils.accuracy` 依赖，用 5 行纯 PyTorch 实现 `compute_topk_accuracy`）→ 输出 `Expression Acc@1`、`Macro-F1`（可选补充）与 `Loss`。

---

## 7. 推理与单 ONNX 导出设计

### 7.1 单 ONNX 导出（`swinface_project/export_onnx.py`）
- 导出完整 4 任务 `EdgeMultiTaskFaceNet` 为单个 ONNX 文件：
  - 命令示例：`python export_onnx.py --config configs/config_mobilenetv2 --weight output/mobilenetv2_edge/best_model.pt --output output/mobilenetv2_edge/face_multitask.onnx`
  - 使用固定输入预处理规范：`RGB, 112×112, (x / 255.0 - 0.5) / 0.5`，`NCHW float32`。
  - **默认导出参数（面向 OVM 边缘工具链）**：`opset=9`、固定 `batch=1`、TorchScript 原生导出器（`dynamo=False`，不依赖 `onnxscript`）。如需动态 batch 显式加 `--dynamic-batch`。
  - **导出前处理**：识别头的 `Linear + BatchNorm1d` 融合为带偏置的单个 `Gemm`（数学恒等）。
  - **导出后图简化**：`Constant` 节点转为 initializer，`Identity` 节点通过重命名消除，保证图中只剩 OVM 支持的算子。
  - 导出后自动执行 **4 项校验**：
    1. `onnx.checker.check_model` 结构校验；
    2. `validate_ovm_graph` 算子白名单与参数校验（详见 7.3 节）；
    3. `onnxruntime.InferenceSession` 推理，确认输入 `[1,3,112,112]` 与输出节点名、形状严格为 `embedding [1,512]`、`age [1,1]`、`gender [1,2]`、`expression [1,7]`；
    4. 对比 PyTorch `eval()` 与 ONNXRuntime 输出的数值误差（断言 `max_abs_diff < 1e-4`），并打印模型参数量、ONNX 文件大小。

### 7.2 单图推理脚本（扩展 `swinface_project/inference.py`）
- 支持指定 `--backend pytorch` 或 `--backend onnx`，读取单张人脸图（如 `test.jpg`），统一执行 `112×112` 预处理与一次前向推理，直观打印：
  - 人脸识别 512 维特征的 L2 范数与前 8 维预览
  - 预测年龄（岁）
  - 预测性别（Male / Female 及置信度）
  - 预测表情（7 类中文/英文标签及置信度）

### 7.3 OVM 算子兼容性核对（Version 0.8 算子表）

目标边缘工具链只支持下表列出的 ONNX 算子（opset 9）。导出流程必须在 `validate_ovm_graph` 中通过以下全部约束，任一不满足即报错终止：

| 本模型使用的算子 | OVM 对应算子 | 约束 | 本模型实际情况 |
| :--- | :--- | :--- | :--- |
| `Conv` | OP_CONV | `group=1` 或 `group=C`；核大于 5×5 次优，group conv 仅 3×3 可被 NPU 加速 | 47 个 1×1 普通卷积 + 27 个 3×3 深度卷积 + 1 个 3×3 普通卷积，**无大于 3×3 的卷积** |
| `Clip` | OP_RELU6 | `min=0, max=6` | 58 个，全部 `min=0.0, max=6.0` |
| `Gemm` | OP_FULLYCONNECTED | `TransA=0, TransB=1, Alpha=1.0, Beta=1.0`，维度不超过 32K | 4 个（识别/年龄/性别/表情），全部 `transB=1, alpha=1.0, beta=1.0`，最大维度 512 |
| `Upsample` | OP_UPSAMPLE | 仅 nearest | 2 个，全部 `mode=nearest`（`scale_factor=2`） |
| `Concat` | OP_CONCAT | — | 4 个 |
| `Add` | OP_ADD | — | 10 个（MobileNetV2 残差连接） |
| `Flatten` | OP_FLATTEN | — | 4 个 |
| `GlobalAveragePool` | OP_GLOBAL_AVGPOOL | — | 4 个 |

**导出时被消除、最终图中不存在的算子**：

| 原始来源 | 处理方式 | 原因 |
| :--- | :--- | :--- |
| `MatMul`（识别头无偏置 `Linear`） | 与 `BatchNorm1d` 融合为带偏置 `Linear` → 导出为 `Gemm` | OVM 仅支持 `Gemm`，不支持 `MatMul` |
| `BatchNormalization`（识别头 BN1d） | 同上融合进 `Linear`；其余 Conv+BN 由 PyTorch 导出器自动融合 | 最终图中 BN 数量为 0 |
| `Constant`（Upsample 的 scales） | 转为 initializer | OVM 算子表不含 `Constant` |
| `Identity`（PyTorch 融合权重时产生的别名节点） | 重命名输入后删除 | OVM 算子表不含 `Identity` |

> 说明：`Upsample` 在 opset 9 下导出，PyTorch 会给出 “opset 11 之前插值行为可能不一致” 的通用警告。本模型上采样为整数倍 `nearest`，实测 ONNXRuntime 与 PyTorch 输出最大误差 `< 1e-6`，数值一致。转换时需确认目标工具链接受 opset 9 的 `Upsample`（`scales` 作为输入）。

---

## 8. 涉及修改与新增文件清单

严格遵守“**不删除原有文件、最小侵入复用**”原则：

| 文件路径 | 操作类型 | 说明 |
| :--- | :--- | :--- |
| `swinface_project/backbones/mobilenetv2.py` | 新增 | `MobileNetV2Backbone`（`width_mult=1.0`，`stride=1` 适配 `112×112`，输出 `C3/C4/C5`） |
| `swinface_project/backbones/__init__.py` | 修改 | 注册 `"mobilenetv2"`，保留 `"swin_t"` |
| `swinface_project/analysis/edge_model.py` | 新增 | 零注意力 YOLO 风格 `YOLOPANNeck`（Nearest 上采样 + 步长卷积下采样）+ 4 个解耦 Head + `EdgeMultiTaskFaceNet` |
| `swinface_project/model.py` | 修改 | 根据 `cfg.network` 分发构建 `EdgeMultiTaskFaceNet` 或原版 `ModelBox` |
| `swinface_project/configs/config_mobilenetv2.py` | 新增 | Windows 单卡 MobileNetV2 4 任务训练配置（含真实本地路径、超参、损失权重） |
| `swinface_project/dataset.py` | 修改 | 延迟导入 `mxnet`（无 `mxnet` 时不报错）；新增带索引缓存与 ID-disjoint 划分的 `MS1MImageFolderDataset` 及验证对生成器 |
| `swinface_project/analysis/datasets.py` | 修改 | 移除顶层 `timm` 硬依赖；新增 `UTKFaceAlignedDataset` 与适配本地 CSV 的 `RAFCSVDataset`，保留原数据集类 |
| `swinface_project/analysis/__init__.py` | 修改 | 延迟/条件导入 `timm`，用 `torchvision.transforms` 封装增强；支持 `recognition_folder` / `utk_face` / `raf_csv` 工厂分支 |
| `swinface_project/analysis/verification.py` | 修改 | 移除 `timm` 硬依赖、兼容单卡（无 DDP 时跳过 `all_reduce`）；新增 `UTKFaceVerification`、扩展 `RAFVerification` |
| `swinface_project/eval/verification.py` | 修改 | 延迟导入 `mxnet`；新增从本地图像路径对直接评估的 `load_pairs_dataset` / `test_pairs`，复用 10 折 ROC/TAR 计算 |
| `swinface_project/lr_scheduler.py` | 修改 | 移除 `timm` 硬依赖，新增纯 PyTorch `CosineWarmupScheduler`（保持原方法签名兼容） |
| `swinface_project/partial_fc.py` | 修改 | 兼容单卡非分布式模式，修复 `PartialFC` / `PartialFCAdamW` 参数组索引假设，支持单卡高效全类/采样 margin softmax |
| `swinface_project/utils/utils_callbacks.py` | 修改 | 兼容单卡与可配置任务列表（4 任务或原版 42 任务），支持 MS1M 验证对回调 |
| `swinface_project/train.py` | 修改 | 支持单卡 Windows 直接运行（同时保留 Linux DDP 兼容），适配 4 任务训练循环、checkpoint 保存/续训与 `best_model.pt` |
| `swinface_project/export_onnx.py` | 新增 | 导出 opset9 / 固定 batch1 单 ONNX，融合 Linear+BN，简化 Constant/Identity，并执行 OVM 算子校验 |
| `swinface_project/inference.py` | 修改 | 支持 PyTorch 与 ONNX 双后端单次前向推理 4 任务结果展示 |

---

## 9. 留给实施与验证阶段的具体决定（Builder 自由度）

- 具体模块内部命名、辅助函数拆分与中文 docstring / 类型注解按项目代码规范编写。
- UTK-Face 分层切分的具体年龄分桶边界（例如每 10 岁一桶）与索引缓存 JSON 结构。
- 实施完成后必须执行的端到端冒烟验证（使用 `C:\Users\admin\miniforge3\envs\insightface\python.exe`）：
  1. 三个数据集加载、划分无身份/样本泄露断言检查；
  2. 模型前向形状、参数量统计、零注意力算子结构审查；
  3. 实际跑通至少 5~10 step 单卡 GPU 训练 + 1 次全量 4 任务验证 + checkpoint 保存与 resume 加载；
  4. 导出单个 ONNX 文件，并用 `onnxruntime` 验证输出节点与 PyTorch 数值一致性（`max_abs_diff < 1e-4`）；
  5. 使用 `inference.py` 分别在 PyTorch 和 ONNX 模式下对 `test.jpg` 跑通单图推理。
