# AIStock 项目工程与量化铁律 (AGENTS.md)

中国 A 股开源 AI 量化系统（LightGBM + Alpha158 + PIT 通达信财务），服务于 5 万元小资金实战与模拟沙盒。**所有通用协作与跨平台规范见全局 `GEMINI.md`；具体数值阈值以 `src/config.py` 为唯一真相源。**

---

## 1. 代码地图与核心产物
- **核心包 (`src/`)**：
  - `src/config.py`：全局参数与路径配置真相源；
  - `src/data/`：AkShare / BaoStock / TDX (`mootdx`) 行情与 PIT 财务同步、双源对账、`history_panel.py`；
  - `src/factors/`：`alpha158.py`（34 维量价特征）、`fundamental.py`（PIT 财务融合）、`chip_flow.py`（本地流式 CYQ + CMF-20）；
  - `src/models/`：`lgb_model.py`（LightGBM Huber 本地 CPU 排序器）；
  - `src/strategy/`：`prediction_service.py`（全市场准入、申万一级行业互斥、动态缓冲带与打分）；
  - `src/risk/`：`circuit_breaker.py`（三大指数 `MarketLight` 系统性熔断）、`intelligence_client.py`（东财 7x24 / 巨潮 24h 负向排雷）；
  - `src/execution/` & `src/notify/`：纸面/实盘账本校验、`signal_outcomes` 流式回填、飞书四大场景卡片、退避重试/节流与日/周/月/年四级简报；
  - `src/scheduler/daemon.py`：APScheduler 10 阶段常驻守护进程；
  - `src/web/app.py`：Streamlit 6-Tab 全功能控制台（端口 `8601`）；
  - `src/utils/system_guard.py`：共享底层系统资源与 `< 2500 MB` 低内存熔断护栏。
- **脚本与账本**：
  - 所有可执行运维/训练/测试脚本统一归口在 `scripts/`（`sync_data.py`、`train_model.py`、`run_paper_trading.py`、`trade_confirm.py`、`web_trade_confirm.py`、`notify_feishu.py`、`run_scheduler.py`、`run_e2e_test.py`）；
  - 运行时状态：`storage/portfolio/live_portfolio.json`、`pending_orders.json`、`simulation_portfolio.json`、`storage/portfolio.db`、`storage/models/lgb_model.txt`。

---

## 2. 本机测试、云端低内存红线与增量部署
1. **本机环境 (Windows)**：
   - 固定使用本机 C 盘 Python 3.13 运行测试与编译检查（回退 `python`），不依赖失效或缓慢的 `G:\` `.venv`：
     `& (if (Test-Path "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe") { "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" } else { "python" }) -m pytest tests/ -q --basetemp="$env:TEMP\aistock_pytest"`
   - 本机脚本与日志流显式强制 `encoding="utf-8"`；SQLite 连接必须带 `timeout=10`。
2. **云端 1.7 GB 低内存物理红线（`<CLOUD_HOST>:<SSH_PORT>`，2 vCPU / 1707 MB RAM）**：
   - **严禁在云主机执行全市场重训或重型 `pytest`**：`train_pipeline()` 已在共享底层 `src/utils/system_guard.py` 硬拦截 `< 2500 MB` 主机，Web Tab 5 与 Daemon 自动继承；全量重训仅在本地高内存 PC 完成后同步 `lgb_model.txt`；
   - **严禁全量读盘 `kline_panel.parquet`**：业务代码与 Web 查询必须使用 `pyarrow.parquet.ParquetFile.iter_batches` 流式列裁剪（或复用 `_load_market_panel_pruned`），将峰值 Python 内存控制在 `< 120 MB`；
   - 部署前本地先 `pytest` 通过，再打包 Base64 zip 增量覆盖 `/root/AIStock`，重启 `aistock-daemon` / `aistock-web` 并做轻量健康探针（`http://127.0.0.1:8601/_stcore/health`）。
3. **中间件极简与境内网络**：
   - 坚持 Parquet + SQLite + 原子 JSON + APScheduler，禁止引入 MySQL / Redis / Celery / Kafka；
   - 生产与抓取必须部署在中国大陆境内网络环境。

---

## 3. 六条不可违背的量化铁律 (Domain Invariants)
1. **严格因果与无未来函数**：全部驱动交易的特征必须使用 `.shift(1)`；财报因子必须按披露日 PIT 向后截断对齐；回测保留退市标的防幸存者偏差。
2. **实盘选股唯 LightGBM**：实盘截面打分与排序仅使用本地 CPU 运行的 LightGBM；离线 LLM（经 `src/services/llm_gateway.py`）仅用于只读公告排雷与因子研究，绝不直接打分或驱动下单。
3. **5 万元小资金摩擦与行业互斥**：A 股佣金最低 5 元起收，优先配置 2 只跨申万一级行业标的（单票目标约 2.45 万元，整手 100 股向下取整），单笔低于 15,000 元须强制告警；候选池须满足股价 `<= 30.0` 元、流动性/振幅/上市满 180 日/ST 及 TDX 财务排雷门禁。
4. **周频缓冲带与 09:26 集合竞价校准**：保留 Top-8 / 跌出 Top-15 动态缓冲带降换手；周一 `09:26` 基于腾讯实时开盘快照执行跳空幅度校准（`<= -3%` 或 `>= +5%` 拦截并跨行业顺延替补）。
5. **T+1 止损两路分流与三大指数 `MarketLight`**：个股 `-8%` 硬止损区分历史底仓（盘中 60s 轮询即刻市价清仓）与当日新仓（T+1 日 `09:15` 集合竞价强平）；每日 `18:02` 错峰核算三大指数 20MA `MarketLight` 状态（冻结买入 + 共振破位强平/逆势强股缩紧至 `-4%`）；不使用已证伪会腰斩收益的强制移动止盈。
6. **数据三道物理防线与透明报错**：17:30 双源收盘价偏差 `> 0.2%` 立即熔断；盘中快照滞后 `> 180s` 暂停触发止损并推降级告警；CYQ 与 CMF-20 本地流式计算仅作风险展示；24h 舆情仅作负向排雷；严禁静默降级或未授权造数。

---

## 4. 模块化按需规则与 Git 规范
- **按需规则**（`.agents/rules/`）：修改 Web 控制台时自动加载 `streamlit.md`；修改数据/因子/模型时按需加载 `data_and_factors.md`；修改选股/风控/飞书/账本时按需加载 `strategy_and_risk.md`。
- **Git 提交**：`feat|fix|refactor|chore|docs(<scope>): ...`（`scope` 可选 `data/factor/model/strategy/risk/notify/execution`）；严禁提交 `.env`、券商凭证、Webhook、API Key 及 `storage/*.json` / `storage/*.db`。
