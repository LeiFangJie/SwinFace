# 边缘端 MS1M 纯识别预训练 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新增一个可独立启动的 MS1M 纯识别预训练脚本与配置，产出可被现有四任务混合训练 `--init-weight` 直接加载的权重。

**Architecture:** 第一阶段复用 `build_model`、`MarginSoftmaxHead`、`CombinedMarginLoss`、`get_edge_train_dataloader` 与 `evaluate_recognition_pairs`，只把 backbone + recognition_head + margin FC 放入优化器，模型以 `Recognition` 输出前向以跳过 neck/辅助头。第二阶段不改代码，只新增一份继承基础配置的 `edge_mobilenetv2_stage2.py`。

**Tech Stack:** PyTorch、torchvision、EasyDict、现有 `swinface_project` 模块。

**Spec:** `docs/superpowers/specs/2026-12-11-edge-rec-pretrain-two-stage-design.md`

## Global Constraints

- 第一阶段全量图片：`rec_max_images_per_id = None`。
- 第一阶段主干完全放开：`backbone_lr_scale = 1.0`。
- 目标训练量：5 遍（`pretrain_passes = 5`），总步数由 `len(train_loader) * pretrain_passes` 换算。
- 权重文件必须包含 `state_dict_model` 与 `state_dict_softmax_fc` 两个键，保持与 `edge/train.py::load_init_weights` 兼容。
- 不修改 `edge/train.py`、`edge/model.py`、`edge/dataloaders.py`。
- 中文注释与日志。

## Review Focus

- 优化器意外包含 neck/辅助头参数，导致第一阶段训练了不该训练的分支。
- 第一阶段保存的 `state_dict_model` 与第二阶段模型结构不一致，`--init-weight` 加载报错。
- `pretrain_passes` 换算总步数时与 dataloader 长度不一致，导致 cosine 调度提前结束。
- 输出目录复用旧目录会覆盖基线权重（用户已做好备份，接受复用 `output/mobilenetv2_edge`）。
- 断点续训时 step 与 scheduler 状态不一致。

---

### Task 1: 第一阶段配置

**Files:**
- Create: `swinface_project/configs/edge_mobilenetv2_rec_pretrain.py`

**Interfaces:**
- Consumes: `configs.edge_mobilenetv2.config`
- Produces: 模块级 `config`（EasyDict），含 `rec_max_images_per_id=None`、`backbone_lr_scale=1.0`、`pretrain_passes=5`、`output`、`warmup_step=2000`、`eval_every_steps=2000`、`save_every_steps=20000`、`recognition_bz=128`。

- [ ] **Step 1: 写配置文件**

```python
"""边缘端第一阶段：MS1M 纯识别预训练配置（全量图片、主干全放开）"""

from easydict import EasyDict as edict

from configs.edge_mobilenetv2 import config as base_config

config = edict(base_config)

# 全量图片：不按每身份 10 张截断
config.rec_max_images_per_id = None
# 主干完全放开
config.backbone_lr_scale = 1.0
# 目标遍数，启动时换算为 total_step
config.pretrain_passes = 5
# 首轮 lr=1e-3 在 warmup 后出现范数爆炸，峰值降到 5e-4 并加长 warmup
config.lr = 5e-4
config.warmup_step = 5000
config.eval_every_steps = 2000
config.save_every_steps = 20000
config.recognition_bz = 128
config.output = r"E:\ov4600_models\facial-provider\SwinFace\swinface_project\output\mobilenetv2_edge_rec_pretrain_full"
```

- [ ] **Step 2: 验证可加载**

Run: `cd swinface_project && python -c "from utils.utils_config import get_config; c=get_config('configs/edge_mobilenetv2_rec_pretrain.py'); print(c.rec_max_images_per_id, c.backbone_lr_scale, c.pretrain_passes, c.total_step)"`
Expected: `None 1.0 5 <基础配置的 20000>`

---

### Task 2: 预训练脚本

**Files:**
- Create: `swinface_project/edge/pretrain_rec.py`
- Test: `swinface_project/edge/tests/test_edge_pretrain_rec.py`

**Interfaces:**
- Consumes: Task 1 的配置字段；`model.build_model(cfg)`; `edge.classifier.MarginSoftmaxHead`; `losses.CombinedMarginLoss`; `lr_scheduler.build_scheduler`; `edge.dataloaders.get_edge_train_dataloader("recognition", cfg)`; `edge.evaluate.evaluate_recognition_pairs`; `dataset.build_ms1m_index`; `eval.verification.load_pair_arrays`。
- Produces:
  - `build_recognition_optimizer(model, head, cfg) -> torch.optim.AdamW`
  - `save_checkpoint(path, model, head, optimizer, scheduler, step, best_score) -> None`
  - `load_checkpoint(path, model, head, optimizer, scheduler) -> tuple[int, float]`
  - `find_latest_checkpoint(output_dir) -> str | None`
  - `build_val_data(cfg) -> tuple[np.ndarray, list[bool]]`
  - CLI: `python edge/pretrain_rec.py configs/edge_mobilenetv2_rec_pretrain.py [--max-steps N] [--resume] [--device cuda]`

- [ ] **Step 1: 写失败测试**

`swinface_project/edge/tests/test_edge_pretrain_rec.py`：构造一个带 `backbone / recognition_head / neck / age_head` 的小模型，断言优化器参数 id 只覆盖 backbone 与 recognition_head；再用 `MarginSoftmaxHead(num_classes=4, embedding_size=8)` 做一次 checkpoint 存取往返，断言 step、best_score 与权重一致。

```python
"""第一阶段预训练工具测试：优化器范围与 checkpoint 兼容性"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn

from edge.classifier import MarginSoftmaxHead
from edge.pretrain_rec import (
    build_recognition_optimizer,
    load_checkpoint,
    save_checkpoint,
)
from losses import CombinedMarginLoss
from lr_scheduler import build_scheduler
from types import SimpleNamespace


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 8)
        self.recognition_head = nn.Linear(8, 8)
        self.neck = nn.Linear(8, 8)
        self.age_head = nn.Linear(8, 2)


def _cfg():
    return SimpleNamespace(lr=1e-3, backbone_lr_scale=1.0, weight_decay=3e-4,
                           warmup_lr=1e-6, min_lr=1e-5, total_step=10, warmup_step=2)


def test_optimizer_only_covers_recognition_branch(tmp_path):
    model, head, cfg = DummyModel(), MarginSoftmaxHead(CombinedMarginLoss(64, 1.0, 0.0, 0.4), 8, 4), _cfg()
    optimizer = build_recognition_optimizer(model, head, cfg)
    trained = {id(p) for group in optimizer.param_groups for p in group["params"]}
    expected = {id(p) for p in model.backbone.parameters()}
    expected |= {id(p) for p in model.recognition_head.parameters()}
    expected |= {id(p) for p in head.parameters()}
    assert trained == expected


def test_checkpoint_roundtrip(tmp_path):
    model, head, cfg = DummyModel(), MarginSoftmaxHead(CombinedMarginLoss(64, 1.0, 0.0, 0.4), 8, 4), _cfg()
    optimizer = build_recognition_optimizer(model, head, cfg)
    scheduler = build_scheduler(optimizer, "cosine", cfg.warmup_lr, cfg.min_lr, cfg.total_step, cfg.warmup_step)
    path = str(tmp_path / "best_rec.pt")
    save_checkpoint(path, model, head, optimizer, scheduler, 7, 0.5)

    model2 = DummyModel()
    head2 = MarginSoftmaxHead(CombinedMarginLoss(64, 1.0, 0.0, 0.4), 8, 4)
    optimizer2 = build_recognition_optimizer(model2, head2, cfg)
    scheduler2 = build_scheduler(optimizer2, "cosine", cfg.warmup_lr, cfg.min_lr, cfg.total_step, cfg.warmup_step)
    step, best = load_checkpoint(path, model2, head2, optimizer2, scheduler2)

    assert (step, best) == (7, 0.5)
    for key, value in model.state_dict().items():
        assert torch.equal(value, model2.state_dict()[key])
```

- [ ] **Step 2: 运行测试确认失败**

Run: `cd swinface_project && python edge/tests/test_edge_pretrain_rec.py`
Expected: FAIL（`ModuleNotFoundError: edge.pretrain_rec`）

- [ ] **Step 3: 实现 `edge/pretrain_rec.py`**

实现要求：

1. 文件头插入 `_PROJECT_DIR` 到 `sys.path`，与 `edge/train.py` 一致。
2. `build_recognition_optimizer`：AdamW，参数组仅 `model.backbone`（lr=`cfg.lr * cfg.backbone_lr_scale`）、`model.recognition_head`（`cfg.lr`）、`head`（`cfg.lr`）。
3. `save_checkpoint`：保存 `global_step`、`state_dict_model`、`state_dict_softmax_fc`、`state_optimizer`、`state_lr_scheduler`、`best_score`。
4. `load_checkpoint`：校验四个必需键后加载，返回 `(step, best_score)`。
5. `find_latest_checkpoint`：从 `output_dir` 中找 `checkpoint_step_*.pt` 最大步数。
6. `build_val_data`：用 `build_ms1m_index` 的 `pairs` 与 `load_pair_arrays` 预加载验证图，保持 `seed/val_num_ids/test_num_ids` 与第二阶段一致。
7. `train_step`：`scheduler.step_update(step)` → 前向（`Recognition` 输出）→ margin head loss → AMP 反传 → 裁剪 5.0 → optimizer step。
8. `run_evaluation`：`evaluate_recognition_pairs` 得到 `tar_far_1e-3_global`，超过 `best_score` 时保存 `best_rec.pt`。
9. `main`：
   - `get_config` / `init_logging` / `setup_seed`；
   - 构建 dataloader，`steps_per_pass = len(train_loader)`，`cfg.total_step = steps_per_pass * cfg.pretrain_passes`，`--max-steps` 取 min；
   - 构建模型并 `set_output_type("Recognition")`；
   - `--resume` 从最新 checkpoint 恢复；
   - 每 `save_every_steps` 存 checkpoint，每 `eval_every_steps` 验证，`KeyboardInterrupt` 时保存后退出。

- [ ] **Step 4: 运行测试确认通过**

Run: `cd swinface_project && python edge/tests/test_edge_pretrain_rec.py`
Expected: `PASS`

---

### Task 3: 第二阶段配置（直接修改现有配置）

**Files:**
- Modify: `swinface_project/configs/edge_mobilenetv2.py`

**Interfaces:**
- Produces: `configs/edge_mobilenetv2.py` 中 `backbone_lr_scale=0.1`、`warmup_step=500`，`output` 保持 `output/mobilenetv2_edge`（用户已备份旧基线）。

- [ ] **Step 1: 修改配置**

把 `config.backbone_lr_scale` 从 `0.5` 改为 `0.1`，`config.warmup_step` 从 `1700` 改为 `500`；`config.output` 保持不变。

- [ ] **Step 2: 验证可加载**

Run: `cd swinface_project && python -c "from utils.utils_config import get_config; c=get_config('configs/edge_mobilenetv2.py'); print(c.backbone_lr_scale, c.warmup_step, c.total_step, c.rec_max_images_per_id)"`
Expected: `0.1 500 20000 10`

---

### Task 4: 冒烟验证

**Files:**
- 无新增

- [ ] **Step 1: 编译检查**

Run: `cd swinface_project && python -m py_compile edge/pretrain_rec.py configs/edge_mobilenetv2_rec_pretrain.py configs/edge_mobilenetv2_stage2.py`
Expected: 退出码 0

- [ ] **Step 2: 真实数据小步冒烟（需 GPU，约 2~3 分钟）**

Run: `cd swinface_project && python edge/pretrain_rec.py configs/edge_mobilenetv2_rec_pretrain.py --max-steps 50`
Expected: 日志出现训练步数、`best_rec.pt` 被保存、进程正常结束。

- [ ] **Step 3: 第二阶段加载验证**

Run: `cd swinface_project && python edge/train.py configs/edge_mobilenetv2.py --init-weight output/mobilenetv2_edge_rec_pretrain_full/best_rec.pt --max-steps 1`
Expected: 日志出现「已加载初始化权重（模型 + 识别分类头）」，无 shape mismatch。

- [ ] **Step 4: 提交**

```bash
git add swinface_project/edge/pretrain_rec.py swinface_project/configs/edge_mobilenetv2_rec_pretrain.py swinface_project/configs/edge_mobilenetv2.py swinface_project/edge/tests/test_edge_pretrain_rec.py docs/superpowers/
git commit -m "feat(edge): 新增 MS1M 纯识别预训练与两阶段训练配置"
```
