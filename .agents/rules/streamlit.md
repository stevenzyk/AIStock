---
trigger: glob
globs: "src/web/**/*.py, scripts/web_*.py"
description: "修改或审查 Streamlit 8601 量化控制台（src/web/ 与 scripts/web_*.py）的页面结构、账本原子写、流式读盘与 session_state 规范时自动加载。"
---

# Streamlit 量化控制台开发与避坑规范

## 1. 服务定位与网络绑定
- `src/web/app.py`（启动脚本 `scripts/web_trade_confirm.py`）为全生命周期 100% 纯 Web 控制台，显式绑定 `--server.port 8601 --server.address 0.0.0.0`（支持局域网手机浏览器访问）。
- 六大核心功能标签页：
  1. **Tab 1 资产看板与持仓雷达**：总资产/盈亏、`MarketLight` 三大指数 20MA 熔断仪、T+1 锁定标签、盘中监控开关；
  2. **Tab 2 系统参数与策略配置**：股价上限、双票/行业互斥开关、`-8%` 止损线、飞书 Webhook 测试与热保存；
  3. **Tab 3 AI 选股与截面预测透视**：全市场 Top-20 候选榜、CYQ 筹码/CMF-20 提示、多策略共振与买卖原因说明；
  4. **Tab 4 调仓执行与回执确认中心**：待办清单加载、成交状态与实际价量录入（强制 100 股整手校验）、代码自动匹配简称/行业、成交后即时刷新现价；
  5. **Tab 5 数据管理与通达信对账中心**：行情/财务入库状态、双源对账偏差看板、手动同步与重训（`< 2500 MB` 主机自动禁用重训按钮并提示本机训练同步）；
  6. **Tab 6 任务调度与运行日志监控**：APScheduler 8 阶段任务状态表与实时日志流。

## 2. 账本写入、性能与 Streamlit 避坑铁律
1. **原子落盘写账本**：修改 `storage/portfolio/live_portfolio.json` 前必须通过 `atomic_write_json`（先写 `.tmp` 再原子替换）并校验资金不透支、股数整手合法。
2. **禁止全量阻塞读盘**：严禁在 Web 回调内无列裁剪读取完整 `kline_panel.parquet`；单股诊断（`Check-Ticker`）须复用 `_load_market_panel_pruned(..., max_dates=40)`；重训按钮须通过 `src.utils.system_guard.check_retrain_ram_guard()` 校验并在 `< 2500 MB` 时禁用。
3. **`session_state` 顺序规则**：禁止在控件实例化之后直接改写同一 `key` 的 `st.session_state`（应写入 `_pending_*` 临时键，在下次 `st.rerun()` 控件创建前注入）。
4. **PyArrow 类型兼容**：包含混合类型（如数字 + `"None"` / 字符串）的列传入 `st.dataframe` 前必须统一 `.astype(str)`，避免 `ArrowTypeError`；常规表格设置 `hide_index=True`。
