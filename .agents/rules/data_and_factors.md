---
trigger: model_decision
description: "编写或修改行情采集、AkShare/BaoStock/TDX 双源对账、PIT 财务宽表、Alpha158/筹码资金流因子、24h 舆情排雷、LightGBM 训练流水线或 LLM 离线网关时加载。"
---

# 数据治理、因子工程与建模规范

## 1. 数据真实性与三道物理防线
1. **零伪造与禁止静默降级**：严禁擅自捏造测试或业务行情；接口 `403/429`、超时或对账超限必须 Fail-Fast 显式告警，禁止悄悄读取过时本地 mock 文件伪装成功。
2. **盘后 17:30 双源交叉对账**：AkShare 主源 vs BaoStock / 通达信 (`mootdx`) 校验；收盘价偏差 `> 0.2%` 立即熔断并推送飞书告警，暂停自动打分。
3. **盘中实时快照退避**：腾讯/新浪 HTTP 实时快照时间戳滞后系统时间 `> 180 秒` 判定为失真状态，禁止触发止损/调仓（仍需维持清晰降级提示）。
4. **本地流式筹码与资金流 (`src/factors/chip_flow.py`)**：因云机房 IP 访问东财筹码接口易遭 WAF 断开，CYQ 获利盘/90% 筹码集中度与 CMF-20 统一基于本地 Parquet 流式计算，仅作高回撤风险展示，不做一刀切硬过滤。
5. **24h 舆情负向排雷 (`src/risk/intelligence_client.py`)**：仅采集巨潮资讯官方公告与东方财富 7x24 快讯（已淘汰 404 的旧 CLS URL），严格校验 `T_now - T_publish <= 24h` 与 90 天指纹去重，仅作一票否决排雷，不驱动买入；巨潮查询必须通过 `szse_stock.json`（7 天缓存）携带 `"{code},{orgId}"`，且响应解析强制校验 `ann["secCode"] == code`，任何股票代码不匹配的公告一律物理丢弃。
6. **外部接口真机契约与主体强校验铁律**：新增或修改任何第三方 HTTP / 行情 / 公告抓取接口时，禁止仅依赖 Mock 单测放行——必须执行至少 1 次真实公网接口冒烟探针核对原始字段结构；按股票代码查询外部接口时，必须以响应体自身标识字段（如 `secCode` / `code`）与查询代码做二次校验，杜绝“静默忽略过滤参数导致跨股串台”。
7. **交易所前缀与品种强校验（防指股撞码铁律）**：任何行情采集、复权计算或历史面板构建脚本，在剥离 `.SH`/`.SZ`/`.BJ` 或 `sh`/`sz`/`bj` 前缀**之前**，必须先调用 `is_valid_a_share_symbol` 按交易所与代码段做合法性配对过滤（沪市 A 股仅允许 `600/601/603/605/688/689`，严禁 `000xxx.SH` 上证指数混入；深市 A 股仅允许 `000/001/002/003/300/301`，严禁 `399xxx.SZ` 深证指数混入），严禁先去前缀再 `drop_duplicates`。
8. **OHLC 物理不变量、禁猜字段缩写与“写盘+训前”双闸门**：
   - 接入或修改任何第三方行情接口时，**严禁凭拼音缩写猜测字段含义**（例如腾讯 `stock_zh_a_spot_tx` 的 `zd` 是涨跌额而非 `low`，且缺少 `open`/`high`），必须先用真机样本核对原始列名与数值量级；
   - **写盘闸门**：落盘 `daily_*.parquet` 或调用 `append_daily_to_panel` 前必须通过 `validate_ohlc_dataframe`（拦截 `open/high/low/close <= 0`、`high < max(open, close)`、`low > min(open, close)`，且活跃成交股 `open == high == close` 占比 `> 50%` 直接抛错阻断入库）；
   - **训前闸门**：`train_pipeline()` 与消融回测脚本入口必须先调用 `validate_panel_health_for_training()`，拦截历史存量中的坏 OHLC、连续平盘退化日线及 `000xxx` 异常高价撞码标的，严禁带毒完成重训或回测上线。

## 2. 无未来函数与向量化计算规范
1. **严格 `.shift(1)`**：所有滚动窗口与衍生特征计算（`src/factors/alpha158.py`）必须基于 `t-1` 日及之前已知数据；截面标准化仅在独立截面/训练窗内进行，禁止全样本穿越。
2. **PIT 财务时间对齐 (`src/factors/fundamental.py`)**：通达信专业财务因子（ROE_TTM、扣非净利增速、资产负债率等）必须按实际披露日 `effective_date` 向后对齐截断，绝不提前使用未披露季报/年报。
3. **禁止行级 Python 循环**：禁止对全市场 `DataFrame` 使用 `iterrows()` / `itertuples()`；统一采用 Pandas / NumPy 向量化运算与 `float32` 内存压缩；`kline_panel.parquet` 推理读取必须使用 PyArrow 流式分块与列裁剪。

## 3. LightGBM 训练与离线 LLM 边界
1. **共享低内存熔断**：`scripts/train_model.py` 的 `train_pipeline()` 入口必须先调用 `check_retrain_ram_guard()` 拦截 `< 2500 MB` 主机；训练目标为 `T+1 开盘 -> T+5 收盘` 可买入样本超额收益（Huber 损失 + 5 日 Purge Walk-Forward）。
2. **SQLite 与编码**：SQLite 连接显式声明 `timeout=10`；`scripts/` 下脚本入口在 Windows 启用 `stdout/stderr` UTF-8 重配置。
3. **离线 LLM 网关 (`src/services/llm_gateway.py`)**：严格禁止 LLM 直接预测连续股价或下单，仅限周末 RD-Agent 因子启发与长文本公告审计；HTTP 超时 `>= 180s`，注意捕获 `reasoning_content`，单元测试必须 Mock 隔离。
