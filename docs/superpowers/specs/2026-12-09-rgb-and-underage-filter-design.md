# 关闭灰度输入与训练前过滤 18 岁以下数据设计

> ⚠️ 历史文档：文中命令与文件名在 2026-12-09 的 edge/ 重构后已失效，现行命令以仓库根目录 SUMMARY.md 为准。

## 目标
1. 将训练与评估链路从灰度模式切回 RGB（`config.input_grayscale = False`），保持推理与部署脚本不变。
2. 针对 DMS 成年人场景，在年龄/性别任务（UTK-Face 与 Adience）数据加载阶段增加可一键开关的未成年人过滤规则（默认过滤 `< 18` 岁样本），且 `train` / `val` / `test` 同步过滤以保证训练与评估口径一致。

## 方案与权衡
- **采用方案 A（train / val / test 全量同步过滤）**：验证集与测试集的 `age_mae` 和性别准确率能够真实反映 DMS 成年人场景表现，避免儿童样本干扰模型选型。
- **未选方案 B（仅过滤 train）**：会导致验证集仍包含大量儿童样本，评估指标与训练目标脱节。

## 改动范围
1. `swinface_project/configs/config_mobilenetv2.py`
   - `config.input_grayscale = False`
   - 新增 `config.filter_underage = True` 与 `config.min_age = 18`
2. `swinface_project/analysis/datasets.py`
   - `build_utk_split` 与 `UTKFaceAlignedDataset` 新增 `min_age=None` 参数；过滤 `age < min_age` 的样本，并在缓存结构中加入 `min_age` 校验，切换开关时自动重建缓存。
   - `build_adience_items` 与 `AdienceDataset` 新增 `min_age=None` 参数；过滤 `age < min_age` 的样本（区间标注按解析后的中点判断）。
3. `swinface_project/analysis/__init__.py`
   - `_build_edge_age_gender_datasets` 读取 `config.filter_underage` 与 `config.min_age`，将 `min_age` 传递给 UTK 与 Adience 数据集；未配置 `filter_underage` 时默认不启用，保持向后兼容。
4. 单元测试
   - 更新 `test_config_build.py` 断言配置默认值。
   - 在 `test_analysis_datasets.py`、`test_adience_affectnet_datasets.py`、`test_edge_dataloaders.py` 补充年龄过滤、边界值（18 岁保留、17.5/17 岁过滤）、缓存隔离及开关关闭兼容性测试。
