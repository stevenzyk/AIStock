---
name: qlib-factor-pipeline
description: >-
  在本地高内存 Windows PC 上执行 Alpha158 特征工程、PIT 通达信财务融合、LightGBM Huber Walk-Forward 训练并同步模型产物。
  当用户要求重训选股模型、调整因子/标签构造、检查训练特征因果对齐或同步 lgb_model.txt 至云端时使用。
---

# 技能：特征工程与 LightGBM 滚动建模流水线

## 执行协议
全市场训练必须在 **本地高内存 Windows PC** 执行（`< 2500 MB` 云主机已在 `src/utils/system_guard.py` 硬拦截以防 OOM）。

### 1. 数据准备与流式推理约定
- **训练面板**：`data/kline_panel.parquet` + 通达信 PIT 财务宽表 `data/finance_parquet/finance_panel.parquet`（备选 `finance_indicators.parquet`）；
- **线上海量读盘约束**：线上预测 `src/strategy/prediction_service.py` 必须通过 `_load_market_panel_pruned()` 流式裁剪最近交易日，禁止全量读盘。

### 2. 特征工程与严格因果对齐
1. `src/factors/alpha158.py` 计算 34 维无未来函数量价特征（全部显式 `.shift(1)`）；
2. `src/factors/fundamental.py` 按财报实际披露日 `effective_date` 对齐融合通达信基本面因子；
3. 标签构造（`scripts/train_model.py`）：`T+1 开盘买入 -> T+5 收盘卖出` 可买入样本截面超额收益（Huber 损失 + 5 日 Purge Walk-Forward + 截面标准化）；
4. 筹码分布 CYQ 与资金流 CMF-20（`src/factors/chip_flow.py`）基于本地 Parquet 流式计算，仅用于结果透视风险标注。

### 3. 本地训练与模型同步
```powershell
$pyCandidate = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
$py = if (Test-Path $pyCandidate) { $pyCandidate } else { "python" }
& $py scripts/train_model.py
```
训练产物保存至 `storage/models/lgb_model.txt`，本地验证 RankIC 与 `pytest tests/test_model_and_strategy.py` 通过后，再增量同步模型文件至云端。
