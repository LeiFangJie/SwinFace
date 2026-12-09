# SwinFace MobileNetV2 边缘端 4 任务改造实施计划

> ⚠️ 历史文档：文中命令与文件名在 2026-12-09 的 edge/ 重构后已失效，现行命令以仓库根目录 SUMMARY.md 为准。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有 SwinFace 源码基础上新增 MobileNetV2 + YOLO 风格 FPN/PAN 颈部 + 4 解耦 Head 的轻量化人脸模型，用本地 MS1MV2 / UTK-Face_aligned_112 / RAF-DB 在 Windows 单卡完成 4 任务联合训练，并导出单文件 ONNX（单次前向输出 embedding / age / gender / expression）。

**Architecture:** `MobileNetV2Backbone`（width=1.0，首层 stride=1，输出 C3/C4/C5）→ `YOLOPANNeck`（FPN 用 `nearest` 上采样 + PAN 用步长 DW/PW 卷积，零注意力）→ 4 个解耦 Head；识别头直连 C5，表情头接 P4_out（14×14），年龄/性别头接 P5_out（7×7）。训练为单进程单卡，3 个 DataLoader 循环采样后拼 batch 单次前向。

**Tech Stack:** PyTorch 2.14 + torchvision 0.29（当前 `C:\Users\admin\miniforge3\envs\insightface` 环境），onnx 1.23 / onnxruntime 1.32，Python 标准库实现数据集索引，不安装任何新依赖。

**Spec:** `docs/superpowers/specs/2026-12-04-mobilenetv2-multitask-edge-design.md`

## Global Constraints

- 解释器固定为 `C:\Users\admin\miniforge3\envs\insightface\python.exe`；**禁止安装任何新包**（无 pytest / timm / mxnet / pandas）。
- 所有测试为**纯 Python 脚本**：文件头插入
  `import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))`，
  用 `assert` 断言，末尾打印 `PASS`；失败抛异常退出码非 0。运行方式 `python tests\test_xxx.py`（工作目录 `swinface_project`）。
- 网络中禁止出现：自注意力/`MultiheadAttention`/`Transformer*`、`LayerNorm`、`ChannelGate`/`SpatialGate`/CBAM/SE/ECA/FAM、`Upsample(mode != "nearest")`。
- 输入 `[B, 3, 112, 112]`，归一化 `(x/255 - 0.5)/0.5`；输出 `embedding [B,512]`、`age [B,1]`、`gender [B,2]`、`expression [B,7]`。
- MS1MV2 训练/验证必须按身份目录互斥划分；UTK 标签来自文件名 `{age}_{gender}_{race}_{timestamp}.jpg`；RAF 标签 `1..7` 映射为 `0..6`。
- 不修改 `train.py`、`pretrain.py`、`torch2onnx.py`、`inference.py`、`partial_fc.py`、`utils/utils_callbacks.py`、`analysis/subnets.py`、`analysis/cbam.py`、`backbones/swin.py`（原 SwinFace 功能保持可用；新训练入口不依赖 DDP 回调）。
- 代码注释与 docstring 用中文；变量/函数名用英文；提交信息用中文并以空行结尾附 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。
- 所有新增/修改文件位于 `swinface_project/` 下，相对路径以该目录为根。

## Review Focus

1. **损坏或不可读的图片文件**（训练/验证中必然遇到）：`__getitem__` 必须跳过并回退到相邻样本，而不是抛异常中断训练。→ 测试挂在 Task 2、Task 4。
2. **MS1MV2 中空目录或单图身份**：空目录不得进入任何划分；单图身份不得进入验证身份池（无法构造正样本对）。→ 测试挂在 Task 2。
3. **缓存与真实数据不一致**（换了数据根目录或数据集内容变化）：缓存必须记录 `root` 与 `version`，不匹配时重建，否则会训练到不存在的路径。→ 测试挂在 Task 2、Task 4。
4. **Windows 多进程 DataLoader**：入口脚本必须有 `if __name__ == "__main__":` 保护，子进程不得执行训练主流程；`num_workers > 0` 下数据集对象必须可 pickle（不得持有不可序列化的文件句柄）。→ 验证挂在 Task 12。
5. **Resume 与训练配置不一致**（步数/学习率/batch 改变）：checkpoint 必须保存全局步数与调度器状态，加载时按当前 cfg 继续；缺键时给清晰报错。→ 验证挂在 Task 12。

---

### Task 0: 建立特性分支

**Files:** 无代码改动。

- [ ] **Step 1: 创建并切换到特性分支**

```powershell
cd E:\ov4600_models\facial-provider\SwinFace
git checkout -b feature/edge-mobilenetv2-4task
git status --short
```
Expected: 分支名为 `feature/edge-mobilenetv2-4task`；`docs/` 与 `.vscode/` 显示为未跟踪（保留不动，`docs/` 随计划提交）。

- [ ] **Step 2: 提交设计文档与计划**

```powershell
git add docs/superpowers
git commit -m "docs: 添加 MobileNetV2 边缘端 4 任务改造设计文档与实施计划

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 1: 纯 PyTorch 余弦 Warmup 学习率调度器

**Files:**
- Modify: `swinface_project/lr_scheduler.py`（整体替换为无 timm 依赖版本）
- Test: `swinface_project/tests/test_lr_scheduler.py`

**Interfaces:**
- Consumes: 无
- Produces: `build_scheduler(optimizer, lr_name, warmup_lr, min_lr, num_steps, warmup_steps, decay_steps=100, decay_rate=0.1)`；`lr_name == "cosine"` 时返回 `CosineWarmupScheduler`，具备 `get_update_values(step) -> list[float]`、`step_update(step) -> None`、`state_dict()`、`load_state_dict(sd)`。
  - 构造时记录每个参数组的初始 `lr` 为 `base_lrs`；令 `max_base = max(base_lrs)`、`warmup_ratio = warmup_lr / max_base`、`min_ratio = min_lr / max_base`。
  - `scale(t) = warmup_ratio + (1 - warmup_ratio) * t / warmup_steps`（`t < warmup_steps`）；否则 `min_ratio + (1 - min_ratio) * 0.5 * (1 + cos(pi * (t - warmup_steps) / (num_steps - warmup_steps)))`。
  - 第 g 组的 lr = `base_lrs[g] * scale(t)`。

- [ ] **Step 1: 写失败测试 `tests/test_lr_scheduler.py`**

```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from lr_scheduler import build_scheduler

p1 = torch.nn.Parameter(torch.zeros(2))
p2 = torch.nn.Parameter(torch.zeros(2))
opt = torch.optim.SGD([{"params": [p1], "lr": 1e-3},
                       {"params": [p2], "lr": 5e-4}], lr=0.0)
sch = build_scheduler(opt, "cosine", warmup_lr=5e-7, min_lr=5e-6,
                      num_steps=1000, warmup_steps=100)

lr0, lr1 = sch.get_update_values(0)
assert abs(lr0 - 5e-7) < 1e-9, lr0            # step 0 处于 warmup 起点
assert abs(lr1 - 2.5e-7) < 1e-9, lr1          # 参数组按各自 base 比例缩放
w = sch.get_update_values(100)
assert abs(w[0] - 1e-3) < 1e-9, w             # warmup 结束回到 base
end = sch.get_update_values(1000)
assert abs(end[0] - 5e-6) < 1e-9, end         # 结束到 min_lr
mid = sch.get_update_values(550)[0]
assert 5e-6 < mid < 1e-3 and mid < w[0], mid

sd = sch.state_dict()
sch2 = build_scheduler(torch.optim.SGD([{"params": [p1], "lr": 1e-3}], lr=0.0),
                       "cosine", warmup_lr=5e-7, min_lr=5e-6,
                       num_steps=1000, warmup_steps=100)
sch2.load_state_dict(sd)
assert abs(sch2.get_update_values(300)[0] - sch.get_update_values(300)[0]) < 1e-12

sch.step_update(50)
assert abs(opt.param_groups[0]["lr"] - sch.get_update_values(50)[0]) < 1e-12
print("PASS")
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
cd E:\ov4600_models\facial-provider\SwinFace\swinface_project
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_lr_scheduler.py
```
Expected: FAIL（`ModuleNotFoundError: No module named 'timm'` 或缺少 `CosineWarmupScheduler`）。

- [ ] **Step 3: 实现 `CosineWarmupScheduler` 并改造 `build_scheduler`**

`lr_scheduler.py` 删除 `from timm.scheduler...` 三行与 `LinearLRScheduler`；保留 `build_scheduler` 签名。`lr_name == "linear"` 或 `"step"` 抛 `ValueError("当前仅支持 cosine 调度器")`。`load_state_dict` 需恢复 `base_lrs` 与 `_last_step`。`get_update_values` 返回**全部参数组**的 lr 列表。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_lr_scheduler.py
```
Expected: 输出 `PASS`，退出码 0。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/lr_scheduler.py swinface_project/tests/test_lr_scheduler.py
git commit -m "feat: 用纯 PyTorch 实现余弦 Warmup 学习率调度器，移除 timm 依赖

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: MS1MV2 ImageFolder 数据集（索引缓存 + 身份互斥划分 + 验证对）

**Files:**
- Modify: `swinface_project/dataset.py`（`mxnet` 改为函数内延迟导入；新增下述类/函数）
- Test: `swinface_project/tests/test_ms1m_dataset.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `build_ms1m_index(root_dir: str, seed: int = 2048, cache_path: str | None = None, val_num_ids: int = 1000, num_val_pairs: int = 6000, force: bool = False) -> dict`
    字典键：`version`(int=1)、`root`(绝对路径)、`seed`、`val_ids`(list[str]，目录名)、`train_class_dirs`(list[str]，升序)、`train_files`(dict[str, list[str]] 目录名→文件名列表)、`val_files`(dict[str, list[str]])、`pairs`(list[tuple[str, str, bool]]，相对 root 的路径)。
    扫描用 `os.scandir`；只收集 `.jpg/.jpeg/.png`；跳过空目录；`val_ids` 只从文件数 `>= 2` 的身份中随机抽取 `val_num_ids` 个；正样本对从同一身份取两张不同图，负样本对取两个不同身份，正负各 `num_val_pairs // 2` 对，用 `random.Random(seed + 1)`。
  - `class MS1MImageFolderDataset(torch.utils.data.Dataset)`：`__init__(root_dir, split="train", seed=2048, cache_path=None, val_num_ids=1000, num_val_pairs=6000, transform=None)`；训练集 `__getitem__(idx) -> (Tensor[3,112,112], int label)`，label 为 `train_class_dirs` 的下标（连续 0..N-1）；`__len__` 为全部训练图片数；验证集 `__getitem__ -> (Tensor[3,112,112], int label)`，label 为该身份在 `val_ids` 中的下标。
  - 属性：`num_classes`、`num_images`、`class_dirs`、`paths`（list[str] 绝对路径）、`labels`（list[int]，与 `paths` 对齐）。
  - 损坏图片处理：`_load_image(path)` 使用 `Image.open().convert("RGB")`，异常时向后退最多 5 个索引重试，全部失败返回全零张量（并 `logging.warning` 一次）。

- [ ] **Step 1: 写失败测试 `tests/test_ms1m_dataset.py`**

```python
import os, sys, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
import torch
from dataset import build_ms1m_index, MS1MImageFolderDataset

def make_img(path):
    Image.new("RGB", (112, 112), (10, 20, 30)).save(path)

root = tempfile.mkdtemp()
try:
    for cid, n in [("0", 2), ("1", 3), ("2", 1), ("10", 2), ("11", 4)]:
        os.makedirs(os.path.join(root, cid))
        for k in range(n):
            make_img(os.path.join(root, cid, f"{k}.jpg"))
    os.makedirs(os.path.join(root, "empty"))
    with open(os.path.join(root, "2", "bad.jpg"), "wb") as f:
        f.write(b"not-an-image")
    cache = os.path.join(root, "cache.pkl")
    idx = build_ms1m_index(root, seed=7, cache_path=cache, val_num_ids=2, num_val_pairs=4)
    assert len(idx["val_ids"]) == 2, idx["val_ids"]
    assert set(idx["val_ids"]).isdisjoint(set(idx["train_class_dirs"]))
    assert "empty" not in idx["train_class_dirs"]
    assert all(len(idx["val_files"][v]) >= 2 for v in idx["val_ids"])
    assert len(idx["pairs"]) == 4
    assert sum(1 for p in idx["pairs"] if p[2]) == 2
    for a, b, same in idx["pairs"]:
        assert os.path.exists(os.path.join(root, a)) and os.path.exists(os.path.join(root, b))
        assert (a.split(os.sep)[0] == b.split(os.sep)[0]) == same

    idx2 = build_ms1m_index(root, seed=7, cache_path=cache, val_num_ids=2, num_val_pairs=4)
    assert idx2["val_ids"] == idx["val_ids"] and idx2["train_class_dirs"] == idx["train_class_dirs"]

    ds = MS1MImageFolderDataset(root, split="train", cache_path=cache, val_num_ids=2, num_val_pairs=4)
    assert ds.num_classes + len(idx["val_ids"]) == 5, ds.num_classes
    assert set(ds.labels) == set(range(ds.num_classes))
    img, label = ds[0]
    assert tuple(img.shape) == (3, 112, 112) and isinstance(label, int)
    bad_idx = ds.paths.index(os.path.join(root, "2", "bad.jpg"))
    img2, _ = ds[bad_idx]                     # 损坏图片必须回退，不得抛异常
    assert tuple(img2.shape) == (3, 112, 112)
    ds_val = MS1MImageFolderDataset(root, split="val", cache_path=cache, val_num_ids=2, num_val_pairs=4)
    assert len(ds_val) == sum(len(idx["val_files"][v]) for v in idx["val_ids"])
    imgv, labelv = ds_val[0]
    assert tuple(imgv.shape) == (3, 112, 112)
    # 缓存失效重建：伪造不同 root
    idx3 = build_ms1m_index(root, seed=7, cache_path=cache, val_num_ids=2, num_val_pairs=4, force=True)
    assert idx3["root"].endswith(os.path.basename(root))
finally:
    shutil.rmtree(root, ignore_errors=True)
print("PASS")
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_ms1m_dataset.py
```
Expected: FAIL（`ImportError: cannot import name 'build_ms1m_index'`；`dataset.py` 若先触发 `import mxnet` 也会失败）。

- [ ] **Step 3: 实现索引构建与数据集类**

在 `dataset.py`：
- 将 `import mxnet as mx` 移到 `get_dataloader`/`MXFaceDataset`/`dali_data_iter`/`load_bin` 相关函数内部，或 `try: import mxnet as mx; except ImportError: mx = None` 并在使用时抛出明确错误。
- 实现 `build_ms1m_index`、`MS1MImageFolderDataset`。训练集初始化时把 `train_files` 展开为 `self.paths`（绝对路径）与 `self.labels`（int32 list），避免每次 `__getitem__` 拼接。
- 缓存用 `pickle` 读写；写缓存前对比 `version` + `root`，不一致则重建。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_ms1m_dataset.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/dataset.py swinface_project/tests/test_ms1m_dataset.py
git commit -m "feat: 新增 MS1MV2 ImageFolder 数据集，支持索引缓存与身份互斥验证划分

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: analysis 包依赖解耦（去 timm / 单卡兼容）

**Files:**
- Modify: `swinface_project/analysis/__init__.py:1-23`（顶层导入）
- Modify: `swinface_project/analysis/verification.py:1-12`（timm 与 rank）
- Modify: `swinface_project/analysis/datasets.py:1-8`（timm 常量）
- Test: `swinface_project/tests/test_imports.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `analysis/__init__.py` 顶层不再导入 `timm`；`get_analysis_train_dataloader` 使用 `torchvision.transforms` 组合实现与 `timm.data.create_transform` 等价的增强（`ColorJitter`、`RandomErasing`、`RandomHorizontalFlip`、`RandomAffine`），参数仍读取 `config.AUG_*` 字段。
  - `analysis/verification.py` 提供 `compute_topk_accuracy(output, target, topk=(1, 5)) -> list[Tensor]`（类别数不足时 `k = min(k, num_classes)`，返回百分比数值的张量，如 `[50.0, 100.0]`）；`reduce_tensor(t)` 在 `get_dist_info()[1] == 1` 时直接返回 `t`；所有 `distributed.get_rank()` 调用改为 `get_dist_info()[0]`。
  - `analysis/datasets.py` 删除 `from timm.data.constants import ...` 行。

- [ ] **Step 1: 写失败测试 `tests/test_imports.py`**

```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
assert "timm" not in sys.modules
import analysis
assert "timm" not in sys.modules, "analysis 顶层仍导入 timm"
assert "mxnet" not in sys.modules, "analysis 顶层仍导入 mxnet"
from analysis.verification import compute_topk_accuracy
import torch
out = torch.tensor([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
tgt = torch.tensor([0, 2])
top1, top5 = compute_topk_accuracy(out, tgt, topk=(1, 5))
assert abs(top1.item() - 50.0) < 1e-6, top1
assert abs(top5.item() - 100.0) < 1e-6, top5
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_imports.py
```
Expected: FAIL（`ModuleNotFoundError: No module named 'timm'`）。

- [ ] **Step 3: 改造三个文件的顶层导入与 rank 获取**

`analysis/__init__.py` 中 `get_analysis_train_dataloader` 的 `create_transform(...)` 替换为内部函数：

```python
def build_train_transform(config):
    """构建训练期数据增强（torchvision，零 timm 依赖）"""
    ops = [transforms.RandomHorizontalFlip(),
           transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
           transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
           transforms.Resize([config.img_size, config.img_size]),
           transforms.ToTensor(),
           transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])]
    if getattr(config, "AUG_REPROB", 0) > 0:
        ops.append(transforms.RandomErasing(p=config.AUG_REPROB, value=0))
    return transforms.Compose(ops)
```
`get_mixup_fn` 直接 `return None` 并保留函数名（本项目不使用 mixup）。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_imports.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/analysis/__init__.py swinface_project/analysis/verification.py swinface_project/analysis/datasets.py swinface_project/tests/test_imports.py
git commit -m "refactor: analysis 包移除 timm/mxnet 硬依赖并兼容单卡运行

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: UTK-Face 与 RAF-DB 数据集

**Files:**
- Modify: `swinface_project/analysis/datasets.py`（文件末尾追加两个类与划分函数）
- Test: `swinface_project/tests/test_analysis_datasets.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `build_utk_split(root_dir: str, val_ratio: float = 0.1, seed: int = 2048, cache_path: str | None = None, force: bool = False) -> dict`
    键：`version`(1)、`root`、`train`(list[tuple[relpath, age:int, gender:int]])、`val`(同结构)。
    分层键 `(gender, min(age // 10, 11))`；按键分组后每组 `random.Random(seed)` 打乱，取 `max(1, int(len * val_ratio))` 进验证；年龄裁剪到 `[1, 116]`，非法文件名跳过。
  - `class UTKFaceAlignedDataset(Dataset)`：`__init__(root_dir, split="train", val_ratio=0.1, seed=2048, cache_path=None, transform=None)`；`__getitem__ -> (Tensor[3,112,112], Tensor[1] float32 age, Tensor long gender)`。
  - `class RAFCSVDataset(Dataset)`：`__init__(raf_dir, split="train", transform=None)`；读取 `{raf_dir}/{split}_labels.csv`（表头 `image,label`），图片路径 `{raf_dir}/DATASET/{split}/{label}/{image}`；`__getitem__ -> (Tensor[3,112,112], Tensor long label)`，label ∈ 0..6。

- [ ] **Step 1: 写失败测试 `tests/test_analysis_datasets.py`**

```python
import os, sys, tempfile, shutil, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
import torch
from analysis.datasets import build_utk_split, UTKFaceAlignedDataset, RAFCSVDataset

def make_img(path, size=(112, 112)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, (1, 2, 3)).save(path)

root = tempfile.mkdtemp()
try:
    utk = os.path.join(root, "utk")
    samples = [(5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
               (15, 1), (16, 1), (17, 1), (18, 1), (19, 1),
               (25, 0), (26, 0), (27, 0), (28, 0), (29, 0),
               (35, 1), (36, 1), (37, 1), (38, 1), (39, 1)]
    for i, (a, g) in enumerate(samples):
        make_img(os.path.join(utk, "part1", f"{a}_{g}_0_{i}.jpg"))
    make_img(os.path.join(utk, "part1", "not_valid.jpg"))
    with open(os.path.join(utk, "part1", "7_0_0_999.jpg"), "wb") as f:
        f.write(b"not-an-image")          # 文件名合法但内容损坏
    cache = os.path.join(root, "utk_cache.pkl")
    sp = build_utk_split(utk, val_ratio=0.2, seed=3, cache_path=cache)
    # 4 个 (gender, age_bin) 桶，每桶 5~6 张，每桶取 1 张进验证
    assert len(sp["val"]) == 4 and len(sp["train"]) == 17, (len(sp["train"]), len(sp["val"]))
    assert set(p for p, _, _ in sp["train"]).isdisjoint(set(p for p, _, _ in sp["val"]))
    tr = UTKFaceAlignedDataset(utk, "train", val_ratio=0.2, seed=3, cache_path=cache)
    va = UTKFaceAlignedDataset(utk, "val", val_ratio=0.2, seed=3, cache_path=cache)
    img, age, gender = tr[0]
    assert tuple(img.shape) == (3, 112, 112)
    assert tuple(age.shape) == (1,) and age.dtype == torch.float32
    assert gender.dtype == torch.long and int(gender) in (0, 1)
    for ds in (tr, va):                    # 遍历全部样本，损坏图片必须回退不报错
        for i in range(len(ds)):
            im, a, g = ds[i]
            assert tuple(im.shape) == (3, 112, 112) and tuple(a.shape) == (1,)
    sp2 = build_utk_split(utk, val_ratio=0.2, seed=3, cache_path=cache)
    assert sp2["val"] == sp["val"]

    raf = os.path.join(root, "raf")
    for split in ["train", "test"]:
        with open(os.path.join(raf, f"{split}_labels.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["image", "label"])
            for lab in [1, 7]:
                fn = f"{split}_0001_aligned.jpg"
                make_img(os.path.join(raf, "DATASET", split, str(lab), fn), (100, 100))
                w.writerow([fn, lab])
    tr_r = RAFCSVDataset(raf, "train")
    assert len(tr_r) == 2
    img, lab = tr_r[0]
    assert tuple(img.shape) == (3, 112, 112) and lab.dtype == torch.long
    assert set(int(tr_r[i][1]) for i in range(2)) == {0, 6}
finally:
    shutil.rmtree(root, ignore_errors=True)
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_analysis_datasets.py
```
Expected: FAIL（`ImportError: cannot import name 'build_utk_split'`）。

- [ ] **Step 3: 实现 `build_utk_split`、`UTKFaceAlignedDataset`、`RAFCSVDataset`**

要点：缓存使用 `pickle`，记录 `version` 与 `root`；`UTKFaceAlignedDataset` 的 `__len__` 返回当前 split 样本数；默认 `transform` 为 `Resize([112,112]) + ToTensor + Normalize([0.5]*3,[0.5]*3)`；图片加载失败时回退到下一个样本（最多 5 次），全失败返回零张量。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_analysis_datasets.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/analysis/datasets.py swinface_project/tests/test_analysis_datasets.py
git commit -m "feat: 新增 UTK-Face 分层划分数据集与 RAF-DB CSV 数据集

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: 训练/验证 DataLoader 工厂

**Files:**
- Modify: `swinface_project/analysis/__init__.py`（追加工厂函数）
- Test: `swinface_project/tests/test_edge_dataloaders.py`

**Interfaces:**
- Consumes: `MS1MImageFolderDataset`（Task 2）、`UTKFaceAlignedDataset`/`RAFCSVDataset`（Task 4）、`build_train_transform`（Task 3）。
- Produces:
  - `get_edge_train_dataloader(data_choose: str, config, local_rank: int = 0) -> DataLoader`
    - `"recognition"`：MS1M 训练集，`batch_size=config.recognition_bz`，`shuffle=True`，`drop_last=True`；
    - `"utk_face"`：UTK 训练集，`batch_size=config.age_gender_bz`，`shuffle=True`；
    - `"expression"`：RAF 训练集，`batch_size=config.expression_bz`，`shuffle=True`；
    - 三者均 `num_workers=config.num_workers`、`pin_memory=True`、`persistent_workers=config.num_workers > 0`。
  - `get_edge_val_dataloader(data_choose: str, config) -> DataLoader`
    - `"utk_face"`：UTK 验证集，`batch_size=config.val_batch_size`，`shuffle=False`；
    - `"expression"`：RAF test 集，同上。
  - `build_val_transform(config) -> transforms.Compose`（`Resize + ToTensor + Normalize`）。

- [ ] **Step 1: 写失败测试 `tests/test_edge_dataloaders.py`**

```python
import os, sys, tempfile, shutil, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from easydict import EasyDict as edict
from analysis import get_edge_train_dataloader, get_edge_val_dataloader

def make_img(path, size=(112, 112)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, (5, 6, 7)).save(path)

root = tempfile.mkdtemp()
try:
    rec = os.path.join(root, "rec")
    for cid in ["0", "1", "2"]:
        for k in range(3):
            make_img(os.path.join(rec, cid, f"{k}.jpg"))
    utk = os.path.join(root, "utk")
    samples = [(5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
               (15, 1), (16, 1), (17, 1), (18, 1), (19, 1),
               (25, 0), (26, 0), (27, 0), (28, 0), (29, 0),
               (35, 1), (36, 1), (37, 1), (38, 1), (39, 1)]
    for i, (a, g) in enumerate(samples):
        make_img(os.path.join(utk, "part1", f"{a}_{g}_0_{i}.jpg"))
    raf = os.path.join(root, "raf")
    for split in ["train", "test"]:
        with open(os.path.join(raf, f"{split}_labels.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["image", "label"])
            for lab in [1, 7]:
                fn = f"{split}_0001_aligned.jpg"
                make_img(os.path.join(raf, "DATASET", split, str(lab), fn), (100, 100))
                w.writerow([fn, lab])
    cfg = edict(rec=rec, utk_data=utk, raf_dir=raf, img_size=112,
                recognition_bz=2, age_gender_bz=2, expression_bz=2,
                val_batch_size=4, num_workers=0, seed=2048,
                cache_dir=os.path.join(root, "cache"),
                val_num_ids=1, num_val_pairs=2, utk_val_ratio=0.2,
                AUG_REPROB=0.0)
    dl_rec = get_edge_train_dataloader("recognition", cfg)
    x, y = next(iter(dl_rec))
    assert tuple(x.shape) == (2, 3, 112, 112) and y.dtype.name == "int64"
    dl_utk = get_edge_train_dataloader("utk_face", cfg)
    x, age, gender = next(iter(dl_utk))
    assert tuple(x.shape) == (2, 3, 112, 112) and tuple(age.shape) == (2, 1)
    dl_raf = get_edge_train_dataloader("expression", cfg)
    x, lab = next(iter(dl_raf))
    assert tuple(x.shape) == (2, 3, 112, 112) and lab.max() <= 6
    xv, agev, genderv = next(iter(get_edge_val_dataloader("utk_face", cfg)))
    assert xv.shape[1:] == (3, 112, 112)
    xr, labr = next(iter(get_edge_val_dataloader("expression", cfg)))
    assert xr.shape[1:] == (3, 112, 112) and labr.max() <= 6
finally:
    shutil.rmtree(root, ignore_errors=True)
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_edge_dataloaders.py
```
Expected: FAIL（`ImportError: cannot import name 'get_edge_train_dataloader'`）。

- [ ] **Step 3: 实现工厂函数**

缓存路径统一为 `os.path.join(config.cache_dir, "<name>_cache.pkl")`，`os.makedirs(config.cache_dir, exist_ok=True)`。识别数据集直接用 `build_ms1m_index` 的逻辑（由数据集内部处理）。**不要**在 DataLoader 上设置 `worker_init_fn`（无分布式需求）。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_edge_dataloaders.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/analysis/__init__.py swinface_project/tests/test_edge_dataloaders.py
git commit -m "feat: 新增 4 任务训练与验证 DataLoader 工厂

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6: MobileNetV2 主干

**Files:**
- Create: `swinface_project/backbones/mobilenetv2.py`
- Modify: `swinface_project/backbones/__init__.py`
- Test: `swinface_project/tests/test_mobilenetv2.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `class MobileNetV2Backbone(torch.nn.Module)`
    - `__init__(self, num_features: int = 512, width_mult: float = 1.0, pretrained: bool = True)`
    - `forward(x: Tensor[B,3,112,112]) -> tuple[Tensor[B,32,28,28], Tensor[B,96,14,14], Tensor[B,1280,7,7]]`（C3、C4、C5）
    - 属性 `out_channels -> tuple[int,int,int]`；`num_features` 仅作 API 兼容保留。
    - 预训练加载失败（离线/无网）时 `logging.warning` 后继续随机初始化，不抛异常。
  - `backbones.get_model("mobilenetv2", num_features=512, width_mult=1.0, pretrained=True)`。

- [ ] **Step 1: 写失败测试 `tests/test_mobilenetv2.py`**

```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from backbones import get_model

m = get_model("mobilenetv2", num_features=512, width_mult=1.0, pretrained=False)
m.eval()
c3, c4, c5 = m(torch.randn(2, 3, 112, 112))
assert tuple(c3.shape) == (2, 32, 28, 28), c3.shape
assert tuple(c4.shape) == (2, 96, 14, 14), c4.shape
assert tuple(c5.shape) == (2, 1280, 7, 7), c5.shape
assert m.out_channels == (32, 96, 1280)
assert m.features[0][0].stride == (1, 1)
assert sum(p.numel() for p in m.parameters()) > 2_000_000
assert get_model("swin_t", num_features=512) is not None
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_mobilenetv2.py
```
Expected: FAIL（`get_model` 对 `"mobilenetv2"` 抛 `ValueError`）。

- [ ] **Step 3: 实现主干并注册**

`mobilenetv2.py` 中：
```python
import logging
import torch
import torch.nn as nn
import torchvision

class MobileNetV2Backbone(nn.Module):
    """MobileNetV2 多尺度主干（首层 stride=1，适配 112x112 输入）"""
    def __init__(self, num_features=512, width_mult=1.0, pretrained=True):
        super().__init__()
        self.num_features = num_features
        self.width_mult = width_mult
        model = self._build(pretrained)
        self.features = model.features
        self.features[0][0].stride = (1, 1)   # 避免 112 输入被压到 4x4
        # 用一次假输入探测各尺度通道数（支持任意 width_mult）
        with torch.no_grad():
            c3, c4, c5 = self._extract(torch.zeros(1, 3, 112, 112))
        self._out_channels = (c3.shape[1], c4.shape[1], c5.shape[1])
```
`_extract(x)` 依次跑 `features[:7]`、`features[7:14]`、`features[14:]`；`forward` 直接返回 `self._extract(x)`。宽度非 1.0 时通道数自动适配（默认 `1.0` 时仍为 `(32, 96, 1280)`）。

`_build(pretrained)` 实现：`pretrained=True` 时尝试 `torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)`，捕获 `Exception`（离线/下载失败）后 `logging.warning` 并回退为 `weights=None`；`pretrained=False` 直接 `weights=None`。

`backbones/__init__.py` 增加 `mobilenetv2` 分支（其它分支保持原样）。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_mobilenetv2.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/backbones/mobilenetv2.py swinface_project/backbones/__init__.py swinface_project/tests/test_mobilenetv2.py
git commit -m "feat: 新增 MobileNetV2 多尺度主干并注册到 backbones

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 7: YOLO 风格颈部与 4 解耦 Head

**Files:**
- Create: `swinface_project/analysis/edge_model.py`
- Test: `swinface_project/tests/test_edge_model.py`

**Interfaces:**
- Consumes: `MobileNetV2Backbone`（Task 6）。
- Produces:
  - `class DepthwiseSeparableConv(nn.Module)`：`__init__(in_ch, out_ch, stride=1)`；`DWConv3x3(stride, padding=1, groups=in_ch) + BN + ReLU6 + PWConv1x1 + BN + ReLU6`。
  - `class YOLOPANNeck(nn.Module)`：`__init__(in_channels=(32,96,1280), p3_ch=64, p4_ch=128, p5_ch=256, p4_out_ch=192, p5_out_ch=512)`；`forward(c3, c4, c5) -> (p4_out, p5_out)`，通道/尺寸为 `[B,192,14,14]`、`[B,512,7,7]`；上采样一律 `nn.Upsample(scale_factor=2, mode="nearest")`。
  - `class RecognitionHead(nn.Module)`：`__init__(in_ch=1280, embedding_size=512)`；`forward(c5) -> Tensor[B, embedding_size]`。
  - `class AuxiliaryHead(nn.Module)`：`__init__(in_ch, hidden_ch, out_dim, drop=0.2)`；`forward(feat) -> Tensor[B, out_dim]`。
  - `class EdgeMultiTaskFaceNet(nn.Module)`：`__init__(backbone, embedding_size=512, output_type="Dict")`；`set_output_type(output_type)`；`forward(x)`。
    - `"Tuple"` → `(embedding, age, gender, expression)`；
    - `"Dict"` → `{"Recognition":..., "Age":..., "Gender":..., "Expression":...}`；
    - `"Recognition"/"Age"/"Gender"/"Expression"` → 对应单个张量；
    - `"AgeGender"` → `(age, gender)`。
    - 识别头吃 `C5`；表情头吃 `p4_out`；年龄/性别头吃 `p5_out`。
  - `build_edge_model(cfg) -> EdgeMultiTaskFaceNet`：读取 `cfg.network`、`cfg.embedding_size`、`cfg.width_mult`（默认 1.0）、`cfg.pretrained`（默认 True）。

- [ ] **Step 1: 写失败测试 `tests/test_edge_model.py`**

```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn
from backbones.mobilenetv2 import MobileNetV2Backbone
from analysis.edge_model import (DepthwiseSeparableConv, YOLOPANNeck,
                                 RecognitionHead, AuxiliaryHead, EdgeMultiTaskFaceNet)

c3, c4, c5 = torch.randn(1, 32, 28, 28), torch.randn(1, 96, 14, 14), torch.randn(1, 1280, 7, 7)
neck = YOLOPANNeck().eval()
p4, p5 = neck(c3, c4, c5)
assert tuple(p4.shape) == (1, 192, 14, 14), p4.shape
assert tuple(p5.shape) == (1, 512, 7, 7), p5.shape
assert tuple(RecognitionHead().eval()(c5).shape) == (1, 512)
assert tuple(AuxiliaryHead(192, 256, 7).eval()(p4).shape) == (1, 7)
assert tuple(AuxiliaryHead(512, 1, 1).eval()(p5).shape) == (1, 1)

bb = MobileNetV2Backbone(pretrained=False)
model = EdgeMultiTaskFaceNet(bb).eval()
x = torch.randn(2, 3, 112, 112)
model.set_output_type("Tuple")
emb, age, gender, expr = model(x)
assert tuple(emb.shape) == (2, 512) and tuple(age.shape) == (2, 1)
assert tuple(gender.shape) == (2, 2) and tuple(expr.shape) == (2, 7)
model.set_output_type("Dict")
d = model(x)
assert set(d.keys()) == {"Recognition", "Age", "Gender", "Expression"}
model.set_output_type("AgeGender")
a, g = model(x)
assert tuple(a.shape) == (2, 1) and tuple(g.shape) == (2, 2)

forbidden_types = (nn.MultiheadAttention, nn.LayerNorm, nn.TransformerEncoderLayer)
for name, mod in model.named_modules():
    assert not isinstance(mod, forbidden_types), f"发现禁用算子: {name} {type(mod)}"
    cls = type(mod).__name__.lower()
    for kw in ["attention", "channelgate", "spatialgate", "cbam", "seblock", "ecablock", "lanet"]:
        assert kw not in cls, f"发现注意力模块: {name} {type(mod)}"
    if isinstance(mod, nn.Upsample):
        assert mod.mode == "nearest", f"上采样必须为 nearest: {name}"

n_params = sum(p.numel() for p in model.parameters())
assert 2_000_000 < n_params < 8_000_000, n_params
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_edge_model.py
```
Expected: FAIL（`ModuleNotFoundError: No module named 'analysis.edge_model'`）。

- [ ] **Step 3: 实现 `edge_model.py`**

按设计文档 4.2/4.3/4.4 的通道与算子逐层实现。注意点：
- `YOLOPANNeck` 的 `L3/L4/L5` 用 `Conv2d(..., bias=False)+BN+ReLU6`；融合块用 `DepthwiseSeparableConv`；PAN 下采样用 `DWConv3x3(stride=2)+BN+ReLU6+PWConv1x1+BN+ReLU6`（独立小类 `DownsampleBlock`）。
- `RecognitionHead`：`Conv1x1(1280,512,bias=False)+BN+ReLU6` → `GDConv(512,7,groups=512,bias=False)+BN` → `Flatten` → `Linear(512,512,bias=False)+BN1d(512, eps=2e-5)`。
- 所有 `BN` 用 `nn.BatchNorm2d`，最后一层用 `nn.BatchNorm1d`。
- `EdgeMultiTaskFaceNet.forward` 每次前向都执行完整 4 任务计算（保证单 ONNX 单次前向），输出类型只影响返回方式。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_edge_model.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/analysis/edge_model.py swinface_project/tests/test_edge_model.py
git commit -m "feat: 新增 YOLO 风格 FPN+PAN 颈部与 4 任务解耦 Head

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 8: 模型分发与训练配置

**Files:**
- Modify: `swinface_project/model.py`
- Create: `swinface_project/configs/config_mobilenetv2.py`
- Test: `swinface_project/tests/test_config_build.py`

**Interfaces:**
- Consumes: `build_edge_model`（Task 7）。
- Produces:
  - `build_model(cfg)`：`cfg.network == "mobilenetv2"` 时返回 `build_edge_model(cfg)`，否则保持原 `ModelBox` 路径。
  - `config_mobilenetv2.config` 至少包含以下键（值以本计划为准）：
    - 路径：`rec`、`utk_data`、`raf_dir`、`cache_dir`、`output`
    - 模型：`network="mobilenetv2"`、`embedding_size=512`、`width_mult=1.0`、`pretrained=True`
    - 数据：`img_size=112`、`recognition_bz=64`、`age_gender_bz=32`、`expression_bz=32`、`val_batch_size=128`、`num_workers=4`、`seed=2048`、`val_num_ids=1000`、`num_val_pairs=6000`、`utk_val_ratio=0.1`
    - 优化：`optimizer="adamw"`、`lr=1e-3`、`weight_decay=1e-4`、`backbone_lr_scale=0.5`、`warmup_lr=1e-6`、`min_lr=1e-5`、`fp16=True`
    - 步数：`total_step=80000`、`warmup_step=4000`、`verbose=2000`、`save_verbose=4000`
    - 损失：`margin_s=64`、`margin_list=(1.0, 0.0, 0.4)`、`age_sigma=3.0`、`gender_label_smoothing=0.05`、`expression_label_smoothing=0.1`、`recognition_loss_weight=1.0`、`age_loss_weight=0.05`、`gender_loss_weight=1.0`、`expression_loss_weight=1.5`
    - 评估：`score_weights=(0.40, 0.25, 0.25, 0.10)`、`age_mae_scale=20.0`
    - 兼容键（原分析流程读取）：`AUG_REPROB=0.25`、`AUG_COLOR_JITTER=0.2`、`AUG_SCALE_SET=False`

- [ ] **Step 1: 写失败测试 `tests/test_config_build.py`**

```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils_config import get_config
from model import build_model
from analysis.edge_model import EdgeMultiTaskFaceNet

cfg = get_config("configs/config_mobilenetv2")
assert cfg.network == "mobilenetv2"
assert cfg.embedding_size == 512
assert cfg.rec.endswith("ms1m-arcface")
assert "UTK-Face_aligned_112" in cfg.utk_data
assert cfg.recognition_bz + cfg.age_gender_bz + cfg.expression_bz == 128
cfg.pretrained = False
model = build_model(cfg)
assert isinstance(model, EdgeMultiTaskFaceNet)
model.set_output_type("Tuple")
import torch
emb, age, gender, expr = model.eval()(torch.randn(1, 3, 112, 112))
assert emb.shape[1] == 512 and age.shape[1] == 1 and gender.shape[1] == 2 and expr.shape[1] == 7
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_config_build.py
```
Expected: FAIL（找不到 `configs/config_mobilenetv2`）。

- [ ] **Step 3: 实现 `model.py` 分发与配置文件**

`configs/config_mobilenetv2.py` 中路径使用原始字符串与 `os.path`，例如：
```python
config.rec = r"E:\ov4600_models\facial-provider\archive\ms1m-arcface"
config.utk_data = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\UTK-Face_aligned_112"
config.raf_dir = r"E:\ov4600_models\facial-provider\Facial-Profiler\data\source_data\raf"
config.cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "dataset_cache")
config.output = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "mobilenetv2_edge")
```
`model.py` 在函数内延迟导入 `analysis.edge_model`，避免影响原路径。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_config_build.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/model.py swinface_project/configs/config_mobilenetv2.py swinface_project/tests/test_config_build.py
git commit -m "feat: build_model 支持 mobilenetv2 分支并新增边缘端训练配置

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 9: 单卡 Margin Softmax 分类头

**Files:**
- Create: `swinface_project/edge_classifier.py`
- Test: `swinface_project/tests/test_margin_head.py`

**Interfaces:**
- Consumes: `losses.CombinedMarginLoss`（现有文件，不改）。
- Produces:
  - `class MarginSoftmaxHead(torch.nn.Module)`：`__init__(margin_loss, embedding_size: int, num_classes: int)`；
    - `forward(embeddings: Tensor[B,D], labels: Tensor[B]) -> Tensor`（标量损失）：`logits = F.linear(F.normalize(emb), F.normalize(self.weight)).clamp(-1, 1)` → `margin_loss(logits, labels.long())` → `F.cross_entropy`。
    - `weight` 形状 `[num_classes, embedding_size]`，初始化 `torch.normal(0, 0.01, ...)`。
    - 提供 `state_dict`/`load_state_dict` 默认实现（依赖 `nn.Module`），权重键名为 `"weight"`。

- [ ] **Step 1: 写失败测试 `tests/test_margin_head.py`**

```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from losses import CombinedMarginLoss
from edge_classifier import MarginSoftmaxHead

loss_fn = CombinedMarginLoss(64, 1.0, 0.0, 0.4, 0)
head = MarginSoftmaxHead(loss_fn, embedding_size=16, num_classes=10)
emb = torch.randn(4, 16, requires_grad=True)
labels = torch.tensor([0, 3, 5, 9])
loss = head(emb, labels)
assert loss.dim() == 0 and torch.isfinite(loss)
loss.backward()
assert emb.grad is not None and head.weight.grad is not None
assert tuple(head.weight.shape) == (10, 16)
sd = head.state_dict()
assert "weight" in sd
head2 = MarginSoftmaxHead(loss_fn, 16, 10)
head2.load_state_dict(sd)
assert torch.allclose(head2.weight, head.weight)
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_margin_head.py
```
Expected: FAIL（`No module named 'edge_classifier'`）。

- [ ] **Step 3: 实现 `MarginSoftmaxHead`**

`label` 需 `.long()`；对 `-1`（忽略标签）不出现，直接使用全部样本。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_margin_head.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/edge_classifier.py swinface_project/tests/test_margin_head.py
git commit -m "feat: 新增单卡可运行的 MarginSoftmax 分类头

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 10: 路径对（Pairs）人脸验证

**Files:**
- Modify: `swinface_project/eval/verification.py`（`mxnet` 延迟导入 + 新增路径对评估）
- Test: `swinface_project/tests/test_pairs_verification.py`

**Interfaces:**
- Consumes: `build_ms1m_index` 产出的 `pairs`（Task 2）。
- Produces:
  - `test_pairs(model, pairs: list[tuple[str, str, bool]], batch_size: int = 128, device: str = "cuda", image_size: int = 112) -> dict`
    返回键：`acc`(float)、`acc_std`(float)、`xnorm`(float)、`tar_far_1e-3`(float)。
    流程：按 batch 读取每对的两张图（PIL → `Resize` → `to tensor` 数值缩放到 `[0,255]`）→ 两轮前向（原图、水平翻转）→ 每次输出取 `embedding`（若返回 tuple 取第 0 项；若 dict 取 `"Recognition"`）→ L2 归一化 → 两轮平均后再归一化 → 调用现有 `evaluate(embeddings, issame, nrof_folds=10)`，`acc=mean(accuracy)`，`tar_far_1e-3=val`。
  - `load_bin(path, image_size)` 内的 `mxnet` 改为函数内导入，缺少时抛出 `RuntimeError("加载 .bin 需要安装 mxnet")`。

- [ ] **Step 1: 写失败测试 `tests/test_pairs_verification.py`**

```python
import os, sys, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn
from PIL import Image
from eval.verification import test_pairs

def make_img(path, color):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (112, 112), color).save(path)

class StubModel(nn.Module):
    def forward(self, x):
        emb = x.mean(dim=(2, 3))            # [B,3]
        emb = emb.repeat(1, 4)[:, :12]      # [B,12]
        return emb, torch.zeros(x.size(0), 1), torch.zeros(x.size(0), 2), torch.zeros(x.size(0), 7)

root = tempfile.mkdtemp()
try:
    p = lambda n, c: os.path.join(root, n)
    make_img(p("a1.jpg", (200, 10, 10)), (200, 10, 10))
    make_img(p("a2.jpg", (200, 10, 10)), (200, 10, 10))
    make_img(p("b1.jpg", (10, 10, 200)), (10, 10, 200))
    make_img(p("b2.jpg", (10, 10, 200)), (10, 10, 200))
    pairs = [(p("a1.jpg", 0), p("a2.jpg", 0), True),
             (p("b1.jpg", 0), p("b2.jpg", 0), True),
             (p("a1.jpg", 0), p("b1.jpg", 0), False),
             (p("a2.jpg", 0), p("b2.jpg", 0), False)] * 10
    res = test_pairs(StubModel().eval(), pairs, batch_size=8, device="cpu")
    assert set(res.keys()) == {"acc", "acc_std", "xnorm", "tar_far_1e-3"}
    assert 0.0 <= res["acc"] <= 1.0
    assert res["acc"] > 0.9, res
finally:
    shutil.rmtree(root, ignore_errors=True)
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_pairs_verification.py
```
Expected: FAIL（`ImportError: cannot import name 'test_pairs'` 或 `ModuleNotFoundError: mxnet`）。

- [ ] **Step 3: 实现 `test_pairs` 并改造 `load_bin`**

`test_pairs` 中图片张量构造：
```python
img = Image.open(path).convert("RGB").resize((image_size, image_size))
arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)  # [3,H,W], 0~255
```
水平翻转用 `np.flip(arr, axis=2).copy()`。批量拼成 `[B,3,H,W]` 后 `torch.from_numpy`，模型前向前置 `model.eval()` 由调用方负责（本函数内部 `with torch.no_grad()`）。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_pairs_verification.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/eval/verification.py swinface_project/tests/test_pairs_verification.py
git commit -m "feat: 新增基于图像路径对的人脸验证评估并移除 mxnet 顶层依赖

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 11: UTK / RAF 验证评估函数

**Files:**
- Modify: `swinface_project/analysis/verification.py`（追加评估函数）
- Test: `swinface_project/tests/test_eval_functions.py`

**Interfaces:**
- Consumes: `compute_topk_accuracy`（Task 3）。
- Produces:
  - `@torch.no_grad() evaluate_utk_face(model, data_loader, device="cuda") -> dict`：键 `age_mae`(float，岁)、`gender_acc`(float，0~1)。
  - `@torch.no_grad() evaluate_raf(model, data_loader, device="cuda") -> dict`：键 `expression_loss`、`expression_acc1`、`expression_acc5`。
  - 两个函数都能接受返回 tuple 或 dict 的模型；内部用 `_to_dict(out)` 归一化（tuple 时按 `(embedding, age, gender, expression)` 顺序映射）。
  - `evaluate_raf` 的 label 均值按样本数加权。

- [ ] **Step 1: 写失败测试 `tests/test_eval_functions.py`**
```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from analysis.verification import evaluate_utk_face, evaluate_raf

class StubModel(nn.Module):
    def forward(self, x):
        b = x.size(0)
        emb = torch.zeros(b, 8)
        age = torch.full((b, 1), 30.0)
        gender = torch.tensor([[2.0, 0.0]]).repeat(b, 1)
        expr = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]]).repeat(b, 1)
        return emb, age, gender, expr

imgs = torch.randn(6, 3, 112, 112)
ages = torch.full((6, 1), 30.0)
genders = torch.zeros(6, dtype=torch.long)
for drop_last in [False]:
    dl = DataLoader(TensorDataset(imgs, ages, genders), batch_size=4, drop_last=drop_last)
    res = evaluate_utk_face(StubModel(), dl, device="cpu")
    assert abs(res["age_mae"] - 0.0) < 1e-6, res
    assert abs(res["gender_acc"] - 1.0) < 1e-6, res

expr_dl = DataLoader(TensorDataset(imgs, torch.full((6,), 6, dtype=torch.long)), batch_size=4)
res = evaluate_raf(StubModel(), expr_dl, device="cpu")
assert abs(res["expression_acc1"] - 1.0) < 1e-6, res
assert "expression_loss" in res and res["expression_loss"] >= 0.0
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_eval_functions.py
```
Expected: FAIL（`ImportError: cannot import name 'evaluate_utk_face'`）。

- [ ] **Step 3: 实现两个评估函数**

`evaluate_utk_face`：`age_pred` 与 `age_gt` 均为 `[B,1]`，`mae = (pred - gt).abs().mean()`，按样本数加权累加；`gender_acc = (pred.argmax(1) == gt).float().mean()`。`evaluate_raf`：`loss = F.cross_entropy(out, gt)`，`acc1/acc5` 用 `compute_topk_accuracy`。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_eval_functions.py
```
Expected: `PASS`。

- [ ] **Step 5: 提交**

```powershell
git add swinface_project/analysis/verification.py swinface_project/tests/test_eval_functions.py
git commit -m "feat: 新增 UTK 年龄/性别与 RAF 表情评估函数

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 12: 训练入口 `train_edge.py`

**Files:**
- Create: `swinface_project/train_edge.py`
- Test: 冒烟训练（10 step）+ 断点续训（2 step）

**Interfaces:**
- Consumes: `get_edge_train_dataloader`/`get_edge_val_dataloader`（Task 5）、`build_model`（Task 8）、`MarginSoftmaxHead`（Task 9）、`test_pairs`（Task 10）、`evaluate_utk_face`/`evaluate_raf`（Task 11）、`build_scheduler`（Task 1）。
- Produces:
  - CLI：`python train_edge.py configs/config_mobilenetv2 [--max-steps N] [--resume] [--device cuda]`
  - `class CycleLoader`：包装 DataLoader，`__iter__` 无限循环（迭代器耗尽后重建），不得缓存 batch。
  - `build_optimizer(model, head, cfg)`：`AdamW`，参数组：`backbone`（`lr * cfg.backbone_lr_scale`）、`neck+heads`（`lr`）、`head.weight`（`lr`）。
  - `evaluate_all(model, cfg, val_loaders, pairs, device) -> dict`：返回 `rec_acc`、`rec_tar_far_1e-3`、`age_mae`、`gender_acc`、`expr_acc1`、`score`（按 `score_weights` 与 `age_mae_scale` 计算）。
  - checkpoint 内容：`state_dict_model`、`state_dict_softmax_fc`、`state_optimizer`、`state_lr_scheduler`、`epoch`、`global_step`、`best_score`；文件 `checkpoint_step_{step}.pt` 与 `best_model.pt`。**循环结束（含 `--max-steps` 提前退出与 `KeyboardInterrupt`）时必定保存一次 checkpoint**，保证可续训。
  - 启动时打印数据统计（MS1M 训练身份数/图片数、UTK 训练/验证数、RAF 训练/验证数）。

- [ ] **Step 1: 运行基线确认当前不可训练**

```powershell
cd E:\ov4600_models\facial-provider\SwinFace\swinface_project
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" train_edge.py configs/config_mobilenetv2 --max-steps 1
```
Expected: FAIL（文件不存在）。

- [ ] **Step 2: 实现 `train_edge.py`**

主循环伪代码（实现按此结构）：
```python
rec_dl = get_edge_train_dataloader("recognition", cfg)
utk_dl = CycleLoader(get_edge_train_dataloader("utk_face", cfg))
raf_dl = CycleLoader(get_edge_train_dataloader("expression", cfg))
...
for step in range(start_step, cfg.total_step):
    rec_img, rec_lab = next(rec_it)
    utk_img, utk_age, utk_gender = next(utk_it)
    raf_img, raf_lab = next(raf_it)
    imgs = torch.cat([rec_img, utk_img, raf_img], 0).cuda()
    emb, age_pred, gender_pred, expr_pred = model(imgs)
    n_r, n_u = rec_img.size(0), utk_img.size(0)
    rec_loss = head(emb[:n_r], rec_lab.cuda())
    age_loss = age_criterion(age_pred[n_r:n_r+n_u], utk_age.cuda(), step)
    gender_loss = gender_criterion(gender_pred[n_r:n_r+n_u], utk_gender.cuda())
    expr_loss = expr_criterion(expr_pred[n_r+n_u:], raf_lab.cuda())
    loss = w_r*rec_loss + w_a*age_loss + w_g*gender_loss + w_e*expr_loss
```
- 入口用 `if __name__ == "__main__": main(...)` 保护；`torch.backends.cudnn.benchmark = True`。
- 先 `model.set_output_type("Tuple")` 再训练；评估时同一设置。
- 每 `cfg.verbose` 步评估；每 `cfg.save_verbose` 步保存；`try/except KeyboardInterrupt` 时保存一次。
- 加载 checkpoint 时若 `state_dict_model` 键缺失，抛 `KeyError("checkpoint 格式不兼容: 缺少 state_dict_model")`。

- [ ] **Step 3: 首次运行建立 MS1M 索引缓存（耗时数分钟，一次即可）**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" train_edge.py configs/config_mobilenetv2 --max-steps 1
```
Expected: 打印 MS1M 扫描进度后开始训练并在 1 step 后退出；`output/dataset_cache/ms1m_cache.pkl` 生成。

- [ ] **Step 4: 冒烟训练 10 step**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" train_edge.py configs/config_mobilenetv2 --max-steps 10
```
Expected: 10 个 step 正常完成，loss 有限（非 NaN），退出码 0。

- [ ] **Step 5: 断点续训验证**

第一次运行在 `--max-steps 4` 结束时自动保存 `checkpoint_step_3.pt`（或按实现记录的步数命名），第二次用 `--resume` 加载最新 checkpoint：
```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" train_edge.py configs/config_mobilenetv2 --max-steps 4
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" train_edge.py configs/config_mobilenetv2 --max-steps 6 --resume
```
Expected: 第二次日志显示从 step 4 继续到 6，无报错。

- [ ] **Step 6: 提交**

```powershell
git add swinface_project/train_edge.py
git commit -m "feat: 新增单卡 4 任务联合训练入口与循环采样训练循环

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 13: 单 ONNX 导出与校验

**Files:**
- Create: `swinface_project/export_onnx.py`
- Test: `swinface_project/tests/test_onnx_export.py`

**Interfaces:**
- Consumes: `build_model`（Task 8）。
- Produces:
  - CLI：`python export_onnx.py --config configs/config_mobilenetv2 --weight <ckpt> --output <onnx> [--opset 13] [--static-batch 1]`
  - `export_edge_onnx(cfg, weight_path, output_path, opset=13, dynamic_batch=True) -> dict`：返回 `{"onnx_path", "max_abs_diff", "num_params", "file_size_mb", "inputs", "outputs"}`。
  - 输入名 `input`，输出名固定为 `embedding`、`age`、`gender`、`expression`。

- [ ] **Step 1: 写失败测试 `tests/test_onnx_export.py`**

```python
import os, sys, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from utils.utils_config import get_config
from model import build_model
import export_onnx

cfg = get_config("configs/config_mobilenetv2")
cfg.pretrained = False
tmp = tempfile.mkdtemp()
try:
    ckpt = os.path.join(tmp, "ckpt.pt")
    model = build_model(cfg)
    torch.save({"state_dict_model": model.state_dict()}, ckpt)
    out = os.path.join(tmp, "face.onnx")
    info = export_onnx.export_edge_onnx(cfg, ckpt, out, opset=13, dynamic_batch=True)
    assert os.path.exists(out)
    assert info["max_abs_diff"] < 1e-4, info
    assert info["outputs"] == ["embedding", "age", "gender", "expression"], info
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("PASS")
```

- [ ] **Step 2: 运行确认失败**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_onnx_export.py
```
Expected: FAIL（`No module named 'export_onnx'`）。

- [ ] **Step 3: 实现 `export_onnx.py`**

要点：
- `state_dict_model` 缺失时兼容直接是 `state_dict` 的情况（判断键是否以 `"backbone."` 开头）。
- 导出前 `model.eval()`、`model.set_output_type("Tuple")`；用 `torch.no_grad()` 与随机输入 `[1,3,112,112]`。
- `torch.onnx.export(..., input_names=["input"], output_names=["embedding","age","gender","expression"], opset_version=opset, do_constant_folding=True, dynamic_axes=...)`；`dynamic_axes` 仅在 `dynamic_batch=True` 时传入。
- 校验：`onnx.checker.check_model`；`onnxruntime.InferenceSession` 用同一随机输入跑两次（batch=1 与 batch=2，后者仅在动态 batch 时），比较 4 个输出与 PyTorch 的 `max_abs_diff`。
- 打印参数量、文件大小（MB）。

- [ ] **Step 4: 运行测试确认通过**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" tests\test_onnx_export.py
```
Expected: `PASS`（`max_abs_diff` 通常 `< 1e-5`）。

- [ ] **Step 5: 用真实（冒烟）权重导出一次**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" export_onnx.py --config configs/config_mobilenetv2 --weight output\mobilenetv2_edge\best_model.pt --output output\mobilenetv2_edge\face_multitask.onnx
```
Expected: 成功生成 `face_multitask.onnx` 并通过数值校验。（若 Task 12 未产生 `best_model.pt`，先用任一 `checkpoint_step_*.pt`。）

- [ ] **Step 6: 提交**

```powershell
git add swinface_project/export_onnx.py swinface_project/tests/test_onnx_export.py
git commit -m "feat: 支持导出 4 任务单文件 ONNX 并内置 onnxruntime 数值校验

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 14: 单图推理与端到端验收

**Files:**
- Create: `swinface_project/inference_edge.py`
- Test: 真实数据端到端验收清单

**Interfaces:**
- Consumes: `build_model`（Task 8）、ONNX 文件（Task 13）。
- Produces:
  - CLI：`python inference_edge.py --weight <ckpt|onnx> --img <path> --backend pytorch|onnx`
  - 输出：识别特征 L2 范数与前 8 维、预测年龄（保留 1 位小数）、性别（Male/Female + 置信度）、表情（7 类英文名 + 置信度）。
  - 表情标签常量：`["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]`。

- [ ] **Step 1: 运行基线确认不可用**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" inference_edge.py --weight output\mobilenetv2_edge\best_model.pt --img test.jpg --backend pytorch
```
Expected: FAIL（文件不存在）。

- [ ] **Step 2: 实现 `inference_edge.py`**

PyTorch 后端：`build_model(cfg)`（`cfg.pretrained=False`），加载 `state_dict_model`，`.eval()`，`set_output_type("Dict")`，单图 `[1,3,112,112]`（`cv2.imread` + BGR→RGB + resize 112 + `(x/255-0.5)/0.5`）。ONNX 后端：`onnxruntime.InferenceSession`，读取 `embedding/age/gender/expression` 四个输出。

- [ ] **Step 3: PyTorch 后端推理**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" inference_edge.py --weight output\mobilenetv2_edge\best_model.pt --img test.jpg --backend pytorch
```
Expected: 打印 4 个任务结果，退出码 0。

- [ ] **Step 4: ONNX 后端推理**

```powershell
& "C:\Users\admin\miniforge3\envs\insightface\python.exe" inference_edge.py --weight output\mobilenetv2_edge\face_multitask.onnx --img test.jpg --backend onnx
```
Expected: 与 PyTorch 结果接近（年龄差 < 0.01，分类类别一致）。

- [ ] **Step 5: 端到端验收清单（逐项运行并记录结果）**

1. 数据划分防泄露：加载缓存并断言 `set(val_ids).isdisjoint(set(train_class_dirs))`；UTK `train/val` 路径集合不相交；RAF `train/test` 文件名不相交。
2. 模型审计：跑 `tests/test_edge_model.py`（形状、参数量、零注意力）。
3. 训练：`train_edge.py --max-steps 10` 正常；`--resume` 正常。
4. 验证：打印 4 个任务指标，`score` 有限。
5. ONNX：`test_onnx_export.py` 通过，真实权重导出通过（`max_abs_diff < 1e-4`）。
6. 推理：PyTorch 与 ONNX 双后端 `test.jpg` 结果一致。

- [ ] **Step 6: 提交**

```powershell
git add swinface_project/inference_edge.py
git commit -m "feat: 新增 PyTorch/ONNX 双后端单图 4 任务推理脚本

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## 完成标准

- 上述 14 个任务全部完成，每个任务自身测试通过并已提交。
- 在 `swinface_project` 用 `insightface` 环境可直接运行：`train_edge.py`（10 step 冒烟 + resume）、`export_onnx.py`（单 ONNX + 数值校验）、`inference_edge.py`（双后端）。
- 原 SwinFace 文件（`train.py`、`pretrain.py`、`torch2onnx.py`、`inference.py`、`swin.py`、`subnets.py`、`cbam.py`、`partial_fc.py`）保持未被修改。
