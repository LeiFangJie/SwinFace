# RGB 输入切换与 18 岁以下数据过滤实施计划

> ⚠️ 历史文档：文中命令与文件名在 2026-12-09 的 edge/ 重构后已失效，现行命令以仓库根目录 SUMMARY.md 为准。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 MobileNetV2 边缘端训练与评估配置切回 RGB 输入，并在年龄/性别数据管线（UTK-Face 与 Adience）中增加可一键开关的未成年人（`< 18` 岁）过滤规则，同时保持推理与部署脚本不变。

**Architecture:** 在 `config_mobilenetv2.py` 中关闭 `input_grayscale` 并新增 `filter_underage` / `min_age` 配置项；在 `analysis/datasets.py` 的 `build_utk_split`、`UTKFaceAlignedDataset`、`build_adience_items`、`AdienceDataset` 中支持可选的 `min_age` 下限过滤及缓存隔离；最后在 `analysis/__init__.py` 的 `_build_edge_age_gender_datasets` 中将配置开关透传给 train/val/test 三个阶段。

**Tech Stack:** Python 3, PyTorch, torchvision, EasyDict, PIL

**Spec:** [2026-12-09-rgb-and-underage-filter-design.md](file:///e:/ov4600_models/facial-provider/SwinFace/docs/superpowers/specs/2026-12-09-rgb-and-underage-filter-design.md)

## Global Constraints

- 禁止修改推理与部署脚本（如 `faceid_infer.py`、`faceid_db/edge_onnx.py`、`swinface_project/export_onnx.py`、`faceid_db/build_db.py`）。
- 仅在 `swinface_project/configs/config_mobilenetv2.py` 中关闭灰度（`input_grayscale = False`）并增加一键过滤开关。
- 过滤规则对 `train`、`val`、`test` 全量同步生效，保证训练与评估口径一致。
- 默认保持向后兼容：`min_age=None` 时不过滤；未显式设置 `filter_underage=True` 的配置对象默认不开启过滤，以免破坏旧测试。
- 所有新增代码注释、文档字符串使用中文。

## Review Focus

- **缓存污染风险**：`utk_cache.pkl` 之前已存在全年龄段缓存，切换 `filter_underage` 或修改 `min_age` 后必须自动失效并重建，不能误用旧缓存。
- **边界年龄精度**：恰好 `18` 岁（`age == 18`）的样本必须保留，`< 18`（如 `17`、`17.5`）必须过滤；Adience 区间如 `(15, 20)` 中点为 `17.5` 应被过滤，`(25, 32)` 中点为 `28.5` 应保留。
- **极小样本分桶空集**：过滤后若部分年龄桶样本数 `< 3`，`_bucket_split_counts` 仍应正常工作不崩溃且至少保留训练样本。
- **默认配置向后兼容**：旧测试构造的 `edict` 中不含 `filter_underage` / `min_age` 时，`_build_edge_age_gender_datasets` 不应报错且保持全年龄段。
- **RGB 开关联动**：`config_mobilenetv2.py` 将 `input_grayscale` 设为 `False` 后，四条 transform 链路不应插入 `Grayscale` 算子。

---

### Task 1: 关闭灰度开关并新增年龄过滤配置项

**Files:**
- Modify: `swinface_project/configs/config_mobilenetv2.py:57-61`
- Test: `swinface_project/tests/test_config_build.py`

**Interfaces:**
- Produces:
  - `config.input_grayscale = False`
  - `config.filter_underage = True`
  - `config.min_age = 18`

- [ ] **Step 1: 在 `test_config_build.py` 添加配置断言（先写失败测试）**

在 `swinface_project/tests/test_config_build.py` 的 `main()` 函数中添加断言：

```python
    assert cfg.input_grayscale is False
    assert cfg.filter_underage is True
    assert cfg.min_age == 18
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python swinface_project/tests/test_config_build.py`
Expected: FAIL (`AssertionError` because `cfg.input_grayscale` is `True` and `filter_underage` does not exist)

- [ ] **Step 3: 修改 `swinface_project/configs/config_mobilenetv2.py`**

将 `config.input_grayscale = True` 改为 `False`，并在其下方新增 DMS 年龄过滤开关（附中文注释）：
- `config.filter_underage = True`
- `config.min_age = 18`

- [ ] **Step 4: 运行测试确认通过**

Run: `python swinface_project/tests/test_config_build.py`
Expected: `PASS`

- [ ] **Step 5: Commit**

```bash
git add swinface_project/configs/config_mobilenetv2.py swinface_project/tests/test_config_build.py
git commit -m "feat: 关闭灰度输入并在配置中新增未成年人过滤开关"
```

---

### Task 2: 在 UTK-Face 与 Adience 数据集中支持 `min_age` 过滤与缓存隔离

**Files:**
- Modify: `swinface_project/analysis/datasets.py:583-658, 861-927`
- Test: `swinface_project/tests/test_analysis_datasets.py`
- Test: `swinface_project/tests/test_adience_affectnet_datasets.py`

**Interfaces:**
- Produces:
  - `build_utk_split(root_dir: str, val_ratio: float = 0.1, test_ratio: float = 0.1, seed: int = 2048, cache_path: str = None, force: bool = False, min_age: float = None) -> dict`
  - `UTKFaceAlignedDataset(..., min_age: float = None)`
  - `build_adience_items(root_dir: str, val_fold: int = 3, test_fold: int = 4, min_age: float = None)`
  - `AdienceDataset(..., min_age: float = None)`

- [ ] **Step 1: 在 `test_analysis_datasets.py` 和 `test_adience_affectnet_datasets.py` 编写年龄过滤及缓存隔离测试**

在 `swinface_project/tests/test_analysis_datasets.py` 的 `main()` 中补充：
- 使用同一个 `cache` 路径先构建 `min_age=None`，再构建 `min_age=18` 的 `build_utk_split` 和 `UTKFaceAlignedDataset`（覆盖 `train`/`val`/`test`）。
- 断言过滤后 `sp_adult` 的全部样本年龄均 `>= 18`，`18` 岁样本被保留，`17` 岁及以下样本被剔除，且不会误命中之前的 `cache`。

在 `swinface_project/tests/test_adience_affectnet_datasets.py` 中新增测试函数 `test_adience_min_age_filter(root)`（并在脚本入口调用）：
- 构造包含 `(15, 20)`（中点 `17.5`）、`17`、`18`、`(25, 32)`（中点 `28.5`）的折数据。
- 断言传入 `min_age=18` 后，`train`/`val`/`test` 中 `17.5` 和 `17.0` 被过滤，`18.0` 和 `28.5` 被保留。

- [ ] **Step 2: 运行测试确认失败**

Run: `python swinface_project/tests/test_analysis_datasets.py` 与 `python swinface_project/tests/test_adience_affectnet_datasets.py`
Expected: FAIL (`TypeError: unexpected keyword argument 'min_age'`)

- [ ] **Step 3: 实现 `datasets.py` 中的 `min_age` 过滤与缓存校验**

1. 在 `build_utk_split` 增加参数 `min_age: float = None`：
   - 缓存校验条件增加 `and cached.get("min_age") == min_age`。
   - 解析出 `age, gender` 后增加 `if min_age is not None and age < min_age: continue`。
   - 返回及落盘的 `split` 字典中增加 `"min_age": min_age`。
2. 在 `UTKFaceAlignedDataset.__init__` 增加 `min_age=None` 并传给 `build_utk_split`。
3. 在 `build_adience_items` 增加参数 `min_age: float = None`：
   - 解析出 `age = _parse_adience_age(age_text)` 后增加 `if min_age is not None and age < min_age: continue`。
4. 在 `AdienceDataset.__init__` 增加 `min_age=None` 并传给 `build_adience_items`。

- [ ] **Step 4: 运行测试确认通过**

Run: `python swinface_project/tests/test_analysis_datasets.py` 与 `python swinface_project/tests/test_adience_affectnet_datasets.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add swinface_project/analysis/datasets.py swinface_project/tests/test_analysis_datasets.py swinface_project/tests/test_adience_affectnet_datasets.py
git commit -m "feat: UTK-Face 与 Adience 数据集支持 min_age 过滤与缓存隔离"
```

---

### Task 3: 在 DataLoader 工厂联动年龄过滤开关并完成全量回归验证

**Files:**
- Modify: `swinface_project/analysis/__init__.py:261-282`
- Test: `swinface_project/tests/test_edge_dataloaders.py`

**Interfaces:**
- Consumes:
  - `UTKFaceAlignedDataset(..., min_age=...)`
  - `AdienceDataset(..., min_age=...)`
  - `config.filter_underage`, `config.min_age`

- [ ] **Step 1: 在 `test_edge_dataloaders.py` 添加开关开启/关闭的联动测试**

在 `swinface_project/tests/test_edge_dataloaders.py` 末尾补充断言：
- 当 `cfg.filter_underage = True`、`cfg.min_age = 18` 时，分别通过 `get_edge_train_dataloader("age_gender", cfg)`、`get_edge_val_dataloader("age_gender", cfg, split="val")`、`get_edge_val_dataloader("age_gender", cfg, split="test")` 遍历所有样本，断言全部年龄 `>= 18`。
- 当 `cfg.filter_underage = False` 时，断言仍包含 `< 18` 的样本。
- 当 `cfg` 为 `config_mobilenetv2`（`input_grayscale=False`）时，确认 `rec_ops` 与 `utk_ops` 中不包含 `"Grayscale"`。

- [ ] **Step 2: 运行测试确认失败**

Run: `python swinface_project/tests/test_edge_dataloaders.py`
Expected: FAIL (当 `filter_underage=True` 时仍返回了 `< 18` 岁的样本)

- [ ] **Step 3: 修改 `swinface_project/analysis/__init__.py` 中的 `_build_edge_age_gender_datasets`**

在 `_build_edge_age_gender_datasets(config, split, transform)` 中计算：
```python
filter_underage = getattr(config, "filter_underage", False)
min_age = getattr(config, "min_age", 18) if filter_underage else None
```
并将 `min_age=min_age` 传入 `UTKFaceAlignedDataset` 和 `AdienceDataset`。

- [ ] **Step 4: 运行全量相关测试确认通过**

依次运行：
- `python swinface_project/tests/test_config_build.py`
- `python swinface_project/tests/test_analysis_datasets.py`
- `python swinface_project/tests/test_adience_affectnet_datasets.py`
- `python swinface_project/tests/test_edge_dataloaders.py`
- `python swinface_project/tests/test_edge_grayscale_input.py`
- `python swinface_project/tests/test_bad_image_fallback.py`

Expected: 全部 PASS

- [ ] **Step 5: Commit**

```bash
git add swinface_project/analysis/__init__.py swinface_project/tests/test_edge_dataloaders.py
git commit -m "feat: DataLoader 工厂接入未成年人过滤配置开关"
```
