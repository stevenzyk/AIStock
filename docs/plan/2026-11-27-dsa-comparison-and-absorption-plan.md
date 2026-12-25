# AIStock vs daily_stock_analysis (DSA) 全景深度对比审计与能力吸收工程实施方案

> **文档状态**: 待用户评审拍板第 6 部分关键决策后转入分阶段实施（Stage B Master Plan）  
> **参考项目基线**: `ZhuLinsen/daily_stock_analysis` (`main` 分支，Commit `79142ac24b56363ada4b591668402dad49fc15e7`，短 SHA `79142ac`，提交时间 `2026-11-27T21:42:54+08:00`)  
> **目标项目基线**: `AIStock`（`AIStock`），聚焦中国 A 股（沪深主板 + 创业板）5 万元小资金实战量化体系  
> **治理基准**: 严格遵循 [AGENTS.md](../../AGENTS.md)、[data_governance.md](../../.agents/rules/data_governance.md)、[risk_and_execution.md](../../.agents/rules/risk_and_execution.md)、[llm.md](../../.agents/rules/llm.md) 与 `no_silent_http_swallow.md`  
> **核验基线**: 本方案所有数据均基于 5 路独立源码审计与交叉核验成果（[REPO_READY.json](../../storage/tmp_pytest/dsa_swarm_audit/REPO_READY.json)、[verified_synthesis_notes.md](../../storage/tmp_pytest/dsa_swarm_audit/verified_synthesis_notes.md)），100% 覆盖 DSA 全仓 **1,376 / 1,376** 个文件与 AIStock 全部核心源码，**绝不引入任何虚构路径、未观测符号或违背 5 万元实战约束的过度工程**。

---

## 第 1 部分：全景代码审计基线与核心范式对比

### 1.1 仓库基线与版本信息

| 维度 | `daily_stock_analysis` (DSA · 参考项目) | `AIStock` (目标落地项目) |
| :--- | :--- | :--- |
| **本地路径** | `docs/reference/daily_stock_analysis` | `AIStock` |
| **版本/Commit** | 分支 `main` · `79142ac24b56363ada4b591668402dad49fc15e7`（`79142ac`） | 当前工作区（Stage 1 已建基座，待 Stage 2 深度强化） |
| **Commit 时间** | `2026-11-27T21:42:54+08:00` | 2026-10-10 ~ 2026-11-27 演进基线 |
| **代码体量** | **1,376** 个文件 / **164** 个目录 / **105,264,506** 字节（不含 `.git/`） | 精炼单栈：**53** 个核心源码/脚本/规则/测试文件（不含缓存与参考仓） |
| **开源协议** | MIT License（选股引擎部分继承 AlphaSift Apache-2.0） | 开源私有实战研究项目 |

### 1.2 DSA 全仓 1,376 文件覆盖统计矩阵（100% 核验闭环）

本次审计通过 5 个专业切片（`audit_01` ~ `audit_05`）与 `verifier` 独立交叉核验，覆盖 DSA 全仓 **30 个目录/文件族、共计 1,376 个文件**，未遗漏任何目录：

| 目录 / 文件族 | 实测文件数 | 负责切片与审计报告 | 覆盖方式 | 吸收处置总纲 |
| :--- | ---: | :--- | :--- | :--- |
| `<root>` (`main.py`, `pyproject.toml`, `README.md`, `LICENSE` 等) | 17 | Slice 5 ([audit_05](../../storage/tmp_pytest/dsa_swarm_audit/audit_05_eval_platform.md)) | 全量精读 / AST | 参考协议与环境变量规范，拒绝多入口启动器 |
| `data_provider/` | 24 | Slice 1 ([audit_01](../../storage/tmp_pytest/dsa_swarm_audit/audit_01_data.md)) | 100% 精读 | 吸收 `CircuitBreaker`、800 根截断守卫、spawn 超时、筹码/资金流契约 |
| `src/data/` | 3 | Slice 1 ([audit_01](../../storage/tmp_pytest/dsa_swarm_audit/audit_01_data.md)) | 100% 精读 | 参考 `stock_index_loader` 指数与个股歧义校验 |
| `src/patches/` | 2 | Slice 1 ([audit_01](../../storage/tmp_pytest/dsa_swarm_audit/audit_01_data.md)) | 100% 精读 | **拒绝启用**全局阻塞 `eastmoney_patch.py`（避免 1–4s sleep 拖垮全市场） |
| `src/repositories/` | 11 | Slice 1 ([audit_01](../../storage/tmp_pytest/dsa_swarm_audit/audit_01_data.md)) | 100% 精读 | 吸收 `BEGIN IMMEDIATE` 锁重试与 `dedup_hash` 幂等模式 |
| `src/core/` (`trading_calendar`, `config_manager`, `etf_rotation`, `backtest_engine` 等) | 14 | Slices 1, 3, 5 | 100% 精读 | **高 ROI 吸收**：`trading_calendar`、`BacktestEngine`、`etf_rotation` 滞后语义 |
| `src/services/` (`screening/` 含 10 YAML, `market_*`, `decision_signal_*`, `portfolio_*` 等) | 103 | Slices 1–5 | 核心精读 + 全量 AST | **高 ROI 吸收**：两阶段筛选、Check-Ticker、T+N 归因、CSV 导入、SSRF 防护 |
| `src/agent/` | 59 | Slice 4 ([audit_04](../../storage/tmp_pytest/dsa_swarm_audit/audit_04_agent_intel.md)) | 100% 覆盖 | 仅吸收 `RiskOverridePlan`、`news_evidence`、单向风控锁；**拒绝 ReAct/Chat** |
| `src/llm/` | 12 | Slice 4 ([audit_04](../../storage/tmp_pytest/dsa_swarm_audit/audit_04_agent_intel.md)) | 100% 覆盖 | 仅吸收 `<think>` 剥离与参数自愈至可选 `llm_gateway.py`；拒绝 Local CLI/Hermes |
| `src/schemas/` | 10 | Slices 2, 3, 4, 5 | 100% 覆盖 | 吸收 `MarketLightSnapshot`、`SniperPoints`、`price_stale` 契约 |
| `src/notification_sender/` | 15 | Slice 5 ([audit_05](../../storage/tmp_pytest/dsa_swarm_audit/audit_05_eval_platform.md)) | 100% 覆盖 | 仅吸收 `feishu_sender.py` 加签/宽屏/20KB 分页；拒绝其余 13 个通知通道 |
| `src/utils/` | 8 | Slices 2, 3, 5 | 100% 覆盖 | 吸收 `rsi.py`、`sniper_points.py`、`sanitize.py` |
| `src/brokers/` & `src/assets/` | 2 | Slice 5 ([audit_05](../../storage/tmp_pytest/dsa_swarm_audit/audit_05_eval_platform.md)) | 100% 覆盖 | 拒绝富途外盘券商绑定与海报二维码资产 |
| `src/` 根模块 (`analyzer.py`, `market_analyzer.py`, `search_service.py`, `storage.py` 等) | 33 | Slices 1–5 | 100% 覆盖 | 吸收 `bias_ma5` 纪律、宽度背离、多格式日期/官方源过滤、WAL/防噪状态机 |
| `strategies/` (20 套 YAML + README) | 21 | Slice 4 ([audit_04](../../storage/tmp_pytest/dsa_swarm_audit/audit_04_agent_intel.md)) | 100% 精读 | **全部转化为确定性 CPU `shift(1)` 量价特征与多策略共振标签** |
| `templates/` | 4 | Slice 5 ([audit_05](../../storage/tmp_pytest/dsa_swarm_audit/audit_05_eval_platform.md)) | 100% 覆盖 | 不引入 Jinja2 邮件/网页海报模板 |
| `docs/` (含 `assets/`, `bot/`, `examples/`, `architecture/`, `docker/`) | 138 | Slices 1–5 | 业务规范精读 + 清单核验 | 吸收 `screening-engine.md`、`multi-strategy-contract.md` 契约化测试理念 |
| `evals/` (`agent_trajectory/`) | 4 | Slice 4 ([audit_04](../../storage/tmp_pytest/dsa_swarm_audit/audit_04_agent_intel.md)) | 100% 覆盖 | 参考无 API Key 确定性单测设计 |
| `api/` | 44 | Slice 5 ([audit_05](../../storage/tmp_pytest/dsa_swarm_audit/audit_05_eval_platform.md)) | AST / 端点扫描 | **拒绝引入**（AIStock 坚守 Streamlit 8601 单栈） |
| `apps/` (`dsa-web` 366, `dsa-desktop` 9, `dsa-site` 41) | 416 | Slice 5 ([audit_05](../../storage/tmp_pytest/dsa_swarm_audit/audit_05_eval_platform.md)) | 目录/源码扫描 | **拒绝引入**（拒绝 React SPA / Electron / Astro 栈膨胀） |
| `bot/` | 23 | Slice 5 ([audit_05](../../storage/tmp_pytest/dsa_swarm_audit/audit_05_eval_platform.md)) | AST / 核心扫描 | **拒绝引入**（AIStock 回执统一走 Web 8601 + 飞书单向卡片） |
| `scripts/` & `docker/` & `.github/` | 54 | Slice 5 ([audit_05](../../storage/tmp_pytest/dsa_swarm_audit/audit_05_eval_platform.md)) | 关键精读 + AST | 参考 AST 检查；**严禁**用 GitHub Actions 触发实盘（须遵守境内网络红线） |
| `.agents/`, `.claude/`, `.claude-plugin/`, `plugin/` | 13 | Slices 4–5 | 100% 覆盖 | 不引入外部仓库协同插件 |
| `tests/` (含 `agent/` 6, `fixtures/` 6, 其余 334) | 346 | Slices 1–5 | 关键精读 + 全量 AST | 复刻其无未来函数、时效过滤、三态空新闻、并发锁等回归单测矩阵 |
| **合计 (Total)** | **1,376** | **Slices 1–5 全部通过** | **100% 吻合 `dsa_manifest.txt`** | **保持轻量核心，精准吸收 4 大能力抓手** |

### 1.3 顶层定位与技术架构对比

| 架构维度 | `daily_stock_analysis` (DSA) | `AIStock` (当前与演进目标) | 核心差异与融合方向 |
| :--- | :--- | :--- | :--- |
| **顶层定位** | 面向个人投研的**多市场多智能体个股分析 + 条件选股桌面/Web 平台** | 面向中国 A 股 **5 万元小资金实战的确定性 AI 量化闭环交易系统** | DSA 强在“单股深研、多维护栏、回测归因与工程健壮”；AIStock 强在“全市场横截面排序、小资金免 5 微观约束与 T+1 实盘风控”。 |
| **选股核心大脑** | 规则评分 (`scorer.py`) + LLM 重排 (`ranker.py`) + 多 Agent 协同 (`orchestrator.py`) | **本地 CPU LightGBM 决策树**（0% 在线大模型依赖） | 坚决保留 LightGBM 截面排序为唯一主大脑；将 DSA 20 套策略 YAML 与因子数学规则转化为无未来函数 `shift(1)` 特征与共振标签。 |
| **标的范围与资金约束** | 跨 CN/HK/US/JP/KR/TW 六市场；单票不限价；无最低 5 元佣金平衡约束 | **仅限沪深主板 + 创业板**；`Price <= 30.0`；**双票均衡（~24,500 元/票）跨越 2 万元免 5 线**；申万一级行业硬互斥 | 严守 `AGENTS.md` 2.3–2.5 所有微观硬约束，拒绝跨市场代码膨胀与 5 票分散磨损。 |
| **数据与存储引擎** | 9 路爬虫/HTTP 源按需拉取 -> **SQLite SQLAlchemy (17+ 张 ORM 表)**，含 `CircuitBreaker` 与 `trading_calendar` | TDX `gpcw` 离线包 + AkShare/BaoStock -> **Parquet / Qlib + 原子 JSON + 轻量 `sqlite3`** | 保留 AIStock 列式 Parquet + TDX 0 元财务宽表优势；吸收 DSA `XSHG` 交易日历、`CircuitBreaker`、SQLite WAL/`BEGIN IMMEDIATE` 与跨平台文件锁。 |
| **风控与择时** | `MarketLight` 三维红黄绿灯 + 宽度背离 + `Sniper Points` + `bias_ma5 > 5%` 防追高 + `alert_indicators` | 三指数 20MA 熔断 + 创业板 -8% T+1 两路分流 + 15% 浮盈回撤 5% 止盈 + 60 秒轮询 | **黄金互补**：将三大指数 20MA 与 `MarketLight` 宽度/情绪融合，黄灯执行 **1 票 24,500 元**；吸收 `bias_ma5`、ATR 狙击止盈止损与 Fail-Closed 报价护栏。 |
| **交互与通知底座** | FastAPI + React SPA + Electron + Astro + 4 平台 Bot + 14 渠道通知 | **Streamlit 单栈 (`0.0.0.0:8601`) 6-Tab** + **飞书自定义机器人** + APScheduler 8 阶段守护 | 拒绝 DSA 重前端与多 Bot；仅吸收飞书 HMAC-SHA256 加签、宽屏分页、降噪状态机与 Tab 4 券商 CSV/成交文本解析。 |
| **验证闭环** | `BacktestEngine` + `DecisionSignalOutcomeService` (T+1/3/5/10, MAE) + `SkillOpinionWeightService` | `PaperTradingSandbox`（仅单日撮合，无历史 Walk-Forward 回测与胜率统计） | 融合构建 A 股真实费率（万 2.5 最低 5 元 + 千 0.5 印花税 + 0.1% 滑点 + T+1）的 **Purged Walk-Forward 回测与 T+N 归因引擎**。 |

### 1.4 全链路架构对比图 (Mermaid)

```mermaid
flowchart LR
    subgraph DSA["DSA (daily_stock_analysis) 多市场智能投研范式"]
        D1["9路数据源 + 筹码/资金流<br/>(SQLite ORM + WAL)"] --> D2["XSHG交易日历 + MarketLight<br/>(宽度/涨跌停/背离诊断)"]
        D2 --> D3["两阶段硬过滤 + 20套YAML<br/>+ bias_ma5 + Sniper点位"]
        D3 --> D4["ReAct多Agent + LLM重排<br/>+ RiskAgent单向刹车"]
        D4 --> D5["BacktestEngine + T+N归因<br/>+ Beta-Binomial校准"]
        D4 --> D6["FastAPI + React + Bot<br/>+ 14渠道(Feishu加签/降噪)"]
    end

    subgraph AISTOCK["AIStock 目标融合架构 (5万元 A股确定性实战闭环)"]
        A1["BaoStock/AkShare 5年QFQ面板<br/>+ TDX gpcw PIT财务 + 0.2%对账<br/>(Parquet + WAL/文件锁)"] --> A2["XSHG日历 + 双维红黄绿灯<br/>(三指数20MA 50% + 宽度情绪 50%)"]
        A2 --> A3["9项物理/财务硬门禁 + 30+ shift(1)特征<br/>+ LightGBM截面排序(T+1开盘->T+5)"]
        A3 --> A4["申万行业硬互斥 + Buffer Zone(8/15/1.5%)<br/>+ Bias/Sniper护栏 + 确定性/可选离线排雷"]
        A4 --> A5["Streamlit 8601 6-Tab + 飞书加签4卡<br/>+ 60秒Fail-Closed风控 + T+1分流止损"]
        A3 --> A6["Purged Walk-Forward真实免5回测<br/>+ T+1/3/5/10胜率与MAE归因监控"]
    end

    D2 -. "吸收: 宽度背离/日历/Partial-Bar" .-> A2
    D3 -. "吸收: 量价因子/YAML规则/Check-Ticker" .-> A3
    D4 -. "仅吸收: RiskOverride/三态新闻/SSRF" .-> A4
    D5 -. "吸收: 指标引擎/T+N归因/Beta平滑" .-> A6
    D6 -. "仅吸收: Feishu加签分页/CSV导入/脱敏" .-> A5
```

---

## 第 2 部分：两项目深度优劣势剖析与 AIStock 现存实盘瓶颈诊断

### 2.1 AIStock 现存实盘瓶颈与源码级缺陷诊断（已逐行核实）

> 以下 8 项 P0 级缺陷与 6 项 P1 级缺陷均由 `verifier` 在 AIStock 当前源码中逐行复核确认，直接解释了当前系统在历史训练、选股精准度、盘中风控与实盘一致性上的真实阻塞。

#### P0 级高危缺陷（直接造成训练退化、未来函数、风控失真或凭据泄露）

1. **[P0-1] 单日快照抓取导致 5 年历史面板缺失与训练目标退化**
   * **源码位置**：[akshare_provider.py#L7-L29](../../src/data/akshare_provider.py#L7-L29)、[baostock_provider.py#L27-L89](../../src/data/baostock_provider.py#L27-L89)、[sync.py#L13-L80](../../src/data/sync.py#L13-L80)、[train_model.py#L48-L56](../../scripts/train_model.py#L48-L56), [L109-L123](../../scripts/train_model.py#L109-L123)
   * **实测问题**：
     * `fetch_akshare_daily(trade_date)` 与 `fetch_baostock_daily(trade_date)` **完全忽略 `trade_date` 形参**，仅抓当日现货且缺失 `open`/`high`/`low` 字段（`baostock_provider.py` 甚至只抽样 `BENCHMARK_BASKET[:5]`）；
     * `sync_daily_market_data` 在双源 0.2% 对账异常时仅记录 warning（`sync.py:55-56`），未执行物理熔断阻断入库；
     * `train_model.py:54` 仅加载最新单个文件 `parquet_files[-1]`，导致 `df["date"].nunique() < 6` 触发人工合成线性目标（`0.30 * roe_rank + 0.25 * net_profit_growth_rank + ...`），LightGBM 退化为用 100 棵树拟合硬编码线性公式，完全未在真实未来收益上学习；且其多日分支 `df.groupby("code")["close"].pct_change(5).shift(-5)`（L112）脱离分组执行 `shift(-5)`，造成末尾 5 天跨股未来函数泄漏！

2. **[P0-2] `alpha158.py` 仅 4 因子且存在跨股票 `shift(1)` 边界泄漏**
   * **源码位置**：[alpha158.py#L3-L10](../../src/factors/alpha158.py#L3-L10)、[train_model.py#L82-L84](../../scripts/train_model.py#L82-L84)、[prediction_service.py#L116-L117](../../src/strategy/prediction_service.py#L116-L117)
   * **实测问题**：
     * 仅计算 4 个简陋特征（`ret_1d`、`ret_5d`、`vol_ma5`、`close_ma20`），严重欠缺多周期动量、波动率、ATR、量比、RSI、MACD、乖离率与突破回踩结构特征；
     * `df.groupby("code")["volume"].rolling(5).mean().reset_index(0, drop=True).shift(1)` 与 `pct_change().shift(1)` 均作用于脱离 `groupby("code")` 后的扁平序列，多股面板下下一只股票首行会错读上一只股票末行数值；
     * 未按 `["code", "date"]` 升序排列，`fillna(0.0)` 把未预热窗口填为 0；当 `ret_1d == 0` 时还用当日 `change_pct / 100.0` 覆盖，混杂滞后口径。

3. **[P0-3] TDX 财务宽表丢失报告期与 `ann_date`，造成 Point-in-Time 财务未来函数**
   * **源码位置**：[tdx_provider.py#L150-L185](../../src/data/tdx_provider.py#L150-L185)、[fundamental.py#L4-L32](../../src/factors/fundamental.py#L4-L32)
   * **实测问题**：
     * `_extract_and_save_indicators` 第 156 行执行 `df_clean.drop_duplicates(subset=["code"], keep="last")`，丢弃了历史报告期与实际公告日 `ann_date`；
     * `merge_fundamental_features` 第 27 行静态 `pd.merge(price_df, fin, on="code", how="left")` 并 `fillna(0.0)`。一旦接入 5 年历史日线，2021 年样本将直接偷看最新一期财报数据，且缺失财务被误填为 `0.0`。

4. **[P0-4] `prediction_service.py` 准入门禁“假默认值”绕过与行业排他失效**
   * **源码位置**：[prediction_service.py#L80-L92](../../src/strategy/prediction_service.py#L80-L92), [L104](../../src/strategy/prediction_service.py#L104), [L184](../../src/strategy/prediction_service.py#L184)、[universe.py#L56](../../src/strategy/universe.py#L56), [L63-L68](../../src/strategy/universe.py#L63-L68)
   * **实测问题**：
     * 若行情缺失 `amount_20d_rank_pct`、`list_days`、`is_st`、`is_consecutive_down_limit`、`amplitude_5d_rank_pct`、`debt_to_assets`、`goodwill_to_net_assets`、`is_consecutive_loss`，`prediction_service.py` 强制填入“全部合规”的硬编码默认值（`0.5`、`300`、`False`、`0.45`、`0.10`），导致次新、流动性枯竭、ST 及极端振幅标的静默绕过拦截；
     * `universe.py` 未从股票名称兜底拦截 `ST/*ST/退`，且财务列缺失时 `fillna(0.0)` 放行；
     * `prediction_service.py:184` 将 `"其他"/"未知"` 排除在行业互斥之外，且未复用 `industry_filter.py`，同时在 Top-30 截断循环（L208）下遇到高价大盘股霸榜时可能选不满 2 只合规股票。

5. **[P0-5] `circuit_breaker.py` 跨指数空值覆盖 & `daemon.py` 误将 `PARTIAL_MELT` 升级为全面禁买**
   * **源码位置**：[circuit_breaker.py#L138-L145](../../src/risk/circuit_breaker.py#L138-L145), [L16-L34](../../src/risk/circuit_breaker.py#L16-L34), [L90-L102](../../src/risk/circuit_breaker.py#L90-L102)、[daemon.py#L176](../../src/scheduler/daemon.py#L176), [L251](../../src/scheduler/daemon.py#L251)
   * **实测问题**：
     * 某单指数拉取失败时用 `cyb_close`/`sz_close` 点位覆写 `sh_close`（2000 点冒充 3300 点），扭曲 `index_status.json`；
     * `get_circuit_breaker_status(force_refresh=False)` 未校验 `data["date"]` 是否为最新收盘交易日；`_fetch_index_bars` 未过滤未收盘的盘中 K 线，盘中点击刷新会污染 20MA 基准；
     * `daemon.py:176, 251` 使用 `idx_data.get("freeze_buying", False) or idx_data.get("is_melted", False)`，把单指数走弱（`PARTIAL_MELT`，本应 `freeze_buying=False, max_position_limit=0.7`）直接误伤为 `0%` 全面禁买。

6. **[P0-6] 周频调仓未接入 `buffer_zone.py`，且 `evaluate_holding_defensive_branch` 为死代码**
   * **源码位置**：[daemon.py#L165-L238](../../src/scheduler/daemon.py#L165-L238), [L413-L438](../../src/scheduler/daemon.py#L413-L438)、[buffer_zone.py#L4-L26](../../src/strategy/buffer_zone.py#L4-L26)、[monitor.py#L153-L187](../../src/risk/monitor.py#L153-L187)
   * **实测问题**：
     * `job_weekly_decision` 从未读取 `live_portfolio.json` 在手持仓，也未调用 `evaluate_buffer_zone_rebalancing`，导致周调仓 `SELL`/`HOLD` 永远为空、每周无脑全换；且 `buffer_zone.py` 自身未接入 `BUFFER_BUY_MARGIN = 0.015` 与单票替换行业继承；
     * `evaluate_holding_defensive_branch` 全局仅在单测中被调用，生产中 `job_next_day_auction` 未触发场景 4 共振破位清仓卡片，逆势强势股 `-4%` 动态收紧止损线也未写回 `live_portfolio.json`，且函数内 `>= 30000.0` else 分支与注释 `< 25,000` 存在区间定义不一致。

7. **[P0-7] `monitor.py` 盘中报价失效静默回退收盘价并伪报 `HEALTHY`**
   * **源码位置**：[monitor.py#L219-L256](../../src/risk/monitor.py#L219-L256), [L339-L346](../../src/risk/monitor.py#L339-L346)
   * **实测问题**：`TdxProvider.fetch_realtime_prices` 异常时 `except Exception: pass`（L227-228），随后回退 `daily_*.parquet` 收盘价或账本旧价，却以 `datetime.now()` 刷新 `timestamp` 并写入 `"status": "HEALTHY"`，违背 180 秒行情陈旧熔断红线及 `no_silent_http_swallow.md` 规则。

8. **[P0-8] 安全凭据泄露与交易账本记账一致性缺陷**
   * **源码位置**：[deploy_remote.py#L6](../../scripts/deploy_remote.py#L6)、[trade_confirm.py#L40-L85](../../scripts/trade_confirm.py#L40-L85)、[paper_trading.py#L35-L56](../../src/execution/paper_trading.py#L35-L56)
   * **实测问题**：
     * `scripts/deploy_remote.py` 第 6 行在代码中明文硬编码服务器 IP、端口与 root 密码，违反 `AGENTS.md 2.1`；
     * `scripts/trade_confirm.py` CLI 买入/卖出完全未扣除万 2.5（最低 5 元）佣金、过户费及千 0.5 印花税，与 Web Tab 4 记账不一致；
     * `PaperTradingSandbox.execute_order` 加仓直接用新价覆盖 `cost_price`（未算加权平均成本），且卖出未校验 T+1 `available_shares`。

#### P1 级重要工程与体验缺口

| 编号 | 模块与位置 | 实测问题 | 实盘影响 |
| :--- | :--- | :--- | :--- |
| **P1-1** | [market_time.py#L4-L18](../../src/utils/market_time.py#L4-L18) | 仅判断 `weekday() >= 5`，无 A 股法定节假日表与 `is_partial_bar` | 国庆/春节工作日照常调度，盘中同步污染日线 |
| **P1-2** | [db.py#L1-L54](../../src/storage/db.py#L1-L54)、[json_storage.py#L5-L23](../../src/storage/json_storage.py#L5-L23) | SQLite 缺 WAL/`busy_timeout`/`BEGIN IMMEDIATE` 重试，`daily_nav.trade_date` 全局唯一；JSON 写使用固定 `.tmp` 无进程锁 | Web 8601 与守护进程并发写入易 `database is locked` 或踩踏 `.tmp`；`daily_nav` 无法隔离模拟盘与实盘 |
| **P1-3** | [sentiment.py#L1-L94](../../src/risk/sentiment.py#L1-L94) | 未接入主链路；仅 10 词缺减持/问询函/非标审计且无否定消歧；`seen_simhashes` 非持久；单一 `strptime`；缺三态披露 | 排雷在生产链路空转；澄清/解除冻结易误杀；空抓与失败混淆 |
| **P1-4** | [capital.py#L17-L39](../../src/strategy/capital.py#L17-L39)、[daemon.py#L213](../../src/scheduler/daemon.py#L213) | `daemon.py` 硬编码 `24500`；`capital.py` 未检验整手取整后 `cost < 20,000` 免 5 线与费用预留 | 降仓时易误拆成双票 1.225 万触发最低 5 元佣金惩罚 |
| **P1-5** | [monitor.py#L287-L302](../../src/risk/monitor.py#L287-L302)、[daemon.py#L352-L361](../../src/scheduler/daemon.py#L352-L361) | 追踪止盈触发时未做 `available_shares > 0` vs `== 0` T+1 分流 | T 日冲高回落发送不可执行的盘中卖出指令 |
| **P1-6** | [feishu.py#L1-L341](../../src/notify/feishu.py#L1-L341)、[app.py#L167](../../src/web/app.py#L167) | 飞书缺 `FEISHU_SECRET` 加签、`wide_screen_mode`、>20KB 分页与持久化降噪；Tab 1 仍写 `"双指数20MA"`；`.agents/skills/` 2 处残留 `<= 35.0` 元旧口径 | 安全加签未闭环、长卡有拒收风险、口径不统一 |

### 2.2 AIStock 领先于 DSA 的核心壁垒（必须坚定保留与放大）

1. **5 万元小资金“免 5”微观结构壁垒**（[capital.py](../../src/strategy/capital.py)、[universe.py](../../src/strategy/universe.py)）：
   * 明确推导出 $V^* = 5 / 0.00025 = 20,000$ 元单笔免罚门槛，强制 **优先 2 票（~24,500 元/票）+ `Price <= 30.0` 元 + 整手向下取整 + 物理剔除科创板/北交所**，实现 96%+ 资金利用率与最低万 2.5 佣金。DSA 对此完全缺失。
2. **申万一级行业强制互斥排他**（[industry_filter.py](../../src/strategy/industry_filter.py)）：
   * 硬性保证 Top-2 标的分属不同申万一级行业，防止 AI 模型对热门赛道扎堆买入导致的“伪分散双杀”；远胜 DSA `risk.py` 中 `-4` 分软惩罚。
3. **创业板 $\pm 20\%$ 与 T+1 止损两路时效分流**（[monitor.py#L5-L41](../../src/risk/monitor.py#L5-L41)）：
   * 精准区分历史底仓（盘中即时市价清仓）与 T 日锁定新仓（次日 09:15–09:25 集合竞价市价/跌停价全额挂单强平），贴合 A 股交易制度痛点。
4. **通达信 0 元免安装 `gpcw*.zip` 全市场财务底座 + Parquet 列式高速计算**（[tdx_provider.py](../../src/data/tdx_provider.py)）：
   * 零 API 积分/HTTP 限流即可一次性解码全市场 5,000+ 只股票财报，结合 Parquet + LightGBM 毫秒级推理，性能比 DSA 的单股循环 + SQLite 行存高出 1–2 个数量级。
5. **安全精简的单机操作闭环**（[app.py](../../src/web/app.py)、[auth.py](../../src/web/auth.py)）：
   * PBKDF2-HMAC-SHA256 鉴权 + Streamlit 8601 6-Tab 全功能界面，零 Node/Docker/消息队列运维负担。

### 2.3 DSA 的核心工程优势与自身短板

* **DSA 高 ROI 优势**：
  1. 工业级时间安全底座（`exchange-calendars XSHG`、`MarketPhaseContext`、`effective_daily_bar_date`、`is_partial_bar`）；
  2. 健全的防御型弹性工程（三态 `CircuitBreaker`、`HALF_OPEN` + `record_inconclusive`、spawn 超时进程强杀、800 根截断守卫、SQLite WAL + `BEGIN IMMEDIATE`）；
  3. 丰富的 A 股确定性量化组件（20+ 无未来函数形态因子、20 套策略 YAML、`MarketLight` 宽度评分与背离诊断、`bias_ma5` 防追高与 `Sniper Points` 校验、`Check-Ticker` 单股诊断器）；
  4. 严格的验证与降噪闭环（`BacktestEngine` 指标集、`DecisionSignalOutcomeService` T+1/3/5/10 + MAE、Beta-Binomial 校准、三态 `NewsEvidenceStatus`、`RiskOverridePlan` 审计链、`FeishuSender` 加签与分页、`PortfolioImportService` 券商 CSV 解析）。
* **DSA 自身短板**：无 A 股 5 元最低佣金/印花税/T+1 约束；日线拉取围绕单股自选设计；`BacktestEngine` 停留在单票历史信号点位评估，未做实盘资金组合级 Walk-Forward 回测；存在重型前后端分离、多平台 Bot 与在线 LLM 幻觉漂移风险。

---

## 第 3 部分：四大核心能力吸收设计方案（荐股 / 判断 / 盈利率 / 工程底座）

### 3.1 提升【荐股能力 (Alpha & Screening)】

#### 1) 5 年真实 `qfq` 日线面板与统一数据契约
* **架构改造**：在 `src/data/` 新增历史面板引擎 `src/data/history_panel.py`，统一输出 `data/kline_panel.parquet`（2021-01-01 至今全市场前复权 OHLCV + 保留已退市标的以防御幸存者偏差），供 `train_model.py` 与 `walk_forward_backtest.py` 直接读取。
* **多源拉取与复权铁律**：
  * 历史初始化主链：**BaoStock (`adjustflag="2"` 前复权) + AkShare EM/Sina/Tencent (`adjust="qfq"`)**，吸收 DSA [tencent_fetcher.py#L191-L221](../../docs/reference/daily_stock_analysis/data_provider/tencent_fetcher.py#L191-L221) 的 **800 根 `XSHG` 截断守卫**与 [akshare_fetcher.py#L339-L402](../../docs/reference/daily_stock_analysis/data_provider/akshare_fetcher.py#L339-L402) 的 **`spawn` 子进程强杀超时**；
  * 盘后增量同步（15:05 / 17:30）：TDX L1 日线 + AkShare 东财/新浪日线 + BaoStock，严格对账 `close`/`amount` 偏差 `<= 0.2%`，**任一超限物理返回 `False` 并推飞书红色警报，严禁污染 Parquet**；
  * **严禁复权混拼**：禁止将 `pytdx` 不复权日线直接混入 `qfq` 面板（仅允许基于 `xdxr` 除权除息表校准或用于当日未除权增量校验）；同时单独维护 `index_sh000001.parquet`、`index_sz399001.parquet`、`index_sz399102.parquet`（创业板综指全历史）。

#### 2) 扩展 30+ 无未来函数特征工程（严格 `groupby("code")` + `.shift(1)`）
* **重构 [alpha158.py](../../src/factors/alpha158.py) 并新增 `src/factors/dsa_strategies.py`**：
  * 函数入口强制 `df = df.sort_values(["code", "date"]).reset_index(drop=True)`；
  * **双层因果隔离法则**：先在每只股票 `groupby("code", sort=False)` 内计算 $t$ 日原始指标，**再对最终特征矩阵统一执行 `df.groupby("code", sort=False)[feat_cols].shift(1)`**（保证任何截面特征绝不偷看交易日 $t$ 当天的 `open/high/low/close/volume`，且绝不跨股票错行）；未预热期保留 `np.nan` 交由 LightGBM 原生缺失分支处理。
  * **核心 32 维特征矩阵清单（吸收 DSA [daily.py](../../docs/reference/daily_stock_analysis/src/services/screening/daily.py#L1178-L1310)、[quant_factors.py](../../docs/reference/daily_stock_analysis/src/quant_factors.py#L304-L636) 与 20 套 `strategies/*.yaml`）**：

| 特征大类 | 衍生因子列名（均为 $t-1$ 日及以前可观测） | 核心数学定义 / 来源策略 |
| :--- | :--- | :--- |
| **动量与反转 (6)** | `ret_1d`, `ret_3d`, `ret_5d`, `ret_10d`, `ret_20d`, `ret_60d` | 对数/简单区间收益率 + 截面去极值 Rank |
| **均线结构与乖离 (6)** | `bias_ma5`, `bias_ma10`, `bias_ma20`, `bias_ma60`, `ma_bullish_flag`, `ma20_slope_5d` | `(close - maN)/maN`；`MA5>MA10>MA20`；吸收 `bull_trend` / `shrink_pullback` |
| **形态突破与收缩 (7)** | `breakout_20d_pct`, `consolidation_days_20d`, `body_pct`, `upper_shadow_pct`, `box_pos_60d`, `vcp_contraction_ratio`, `boll_bandwidth_pct` | 对比 `prev_high_20d = high.shift(1).rolling(20).max()`；`one_yang_three_yin_score`；VCP 近10/前20振幅比 |
| **量价协同与资金流 (6)** | `volume_ratio_5d`, `volume_ratio_20d`, `turn_ratio_5_20`, `obv_slope_10d`, `vwap_bias_20d`, `mfi_14` | 量比、换手率扩张度（`emotion_cycle` 过热惩罚）、VWAP 20日成本偏离、MFI 资金流指标 |
| **波动与下行风控 (4)** | `atr_14_pct`, `volatility_20d_pct`, `max_drawdown_20d_pct`, `dist_from_high_60_pct` | 真实波幅占比、`turtle_donchian` / `low_volatility_quality` 回撤控制 |
| **趋势震荡与行业 Alpha (5)** | `rsi_6`, `rsi_14`, `macd_hist`, `adx_14`, `stock_minus_ind_ret_5d` | Wilder SMMA RSI（吸收 `utils/rsi.py`）、`rsi_mean_reversion` (`adx<25`)、个股剔除申万一级行业均值后的残差 Alpha（`dragon_head`） |

  * **Top-20 候选终选轻量筹码/资金流增强**：不在 5 年历史回测矩阵引入（防缺失/前视偏差），仅在周一 09:12 对通过准入的 **Top-20** 高分候选实时调用 DSA 契约化的 `ChipDistribution`（`profit_ratio`, `concentration_90`, 反全零防呆）与 `AkshareFundamentalAdapter.get_capital_flow`（主力净流入，严格 `NaN`/空值不造假），作为 Tab 3 辅助排雷与高套牢预警标签。

#### 3) TDX `gpcw*.zip` 多期 Point-in-Time (PIT) 财务截断
* **改造 [tdx_provider.py](../../src/data/tdx_provider.py) 与 [fundamental.py](../../src/factors/fundamental.py)**：
  * 批量解析近 5–6 年全部历史季度 `gpcw*.zip` 包，不再执行 `drop_duplicates(subset=["code"], keep="last")`，而是保留 `code` + `report_date` + **保守可见生效日 `effective_date`**（若包内含真实公告日 `ann_date` 则取 `ann_date`，否则按法定最晚披露日截断：一季报 `04-30`、半年报 `08-31`、三季报 `10-31`、年报次年 `04-30`），落盘至 `data/finance_parquet/finance_panel.parquet`；
  * 增加结构化断言与分母 `> 0` 保护（`equity > 0`、`total_assets > 0`，防止资不抵债股商誉比出现负值穿透）；
  * `merge_fundamental_features` 改用 **`pd.merge_asof(price_df.sort_values("date"), fin_df.sort_values("effective_date"), left_on="date", right_on="effective_date", by="code", direction="backward")`**；
  * 新增 `growth_quality.yaml` 纸面富贵排雷因子：`ocf_to_np`、`rev_np_gap`（`net_profit_growth - revenue_growth`）及估值倒数 `ep_ttm = 1/PE_ttm`、`bp = 1/PB`；缺失字段保持 `np.nan`（严禁 `fillna(0.0)`）。

#### 4) LightGBM 训练目标与时序验证重构
* **改造 [lgb_model.py](../../src/models/lgb_model.py) 与 [train_model.py](../../scripts/train_model.py)**：
  * 彻底删除 `df["date"].nunique() < 6` 人工合成线性目标逻辑（不足 60 个交易日直接显式报错拒绝训练）；
  * 构造严格可执行标签（**$T+1$ 日开盘买入至 $T+5$ 日收盘卖出**，剔除 $T+1$ 日一字涨停或停牌无法买入样本）：
    $$y_{i,t} = \frac{\text{Close}_{i,t+5}}{\text{Open}_{i,t+1}} - 1$$
    分组计算 `y_rank_t`（每交易日截面 0–30 分位数离散标签供 `lambdarank` 使用，或截面去极值 MAD Z-Score 供 `huber` 回归使用，见第 6 部分决策 1）；
  * 严格锁定 `seed=42, deterministic=True, n_jobs=8`，引入 **Purged Walk-Forward（训练/验证间设 `5` 个交易日 Purge 隔离带）+ Early Stopping (`stopping_rounds=50`)**。

#### 5) 补全 9 项真实准入门禁与 Tab 3 Check-Ticker 体检器
* **改造 [universe.py](../../src/strategy/universe.py) 与 [prediction_service.py](../../src/strategy/prediction_service.py)**：
  * **彻底删除 `prediction_service.py:80-92` 的“假合法默认值”**；
  * 从 5 年历史日线面板现算真实 `amount_20d_rank_pct`、`amplitude_5d_rank_pct`、`list_days`、`is_consecutive_down_limit` 及停牌过滤（`volume > 0 & amount > 0`），并兜底检测 `name` 正则 `ST|\*ST|退|PT`；
  * 财务门禁对缺失 `debt_to_assets`、`goodwill_to_net_assets` 的标的不再 `fillna(0.0)` 默许通过，而是标记为 `missing_financial` 并默认保守拦截（可配置严格模式）；
  * 修正 `industry_filter.py` 复用：行业值为 `"其他"/"未知"/""` 时视为独立不明确标签或禁止同组双选；消除 `rank >= 30` 过早截断导致选不满 2 票的风险；
  * 移植 DSA [filter.py#L125-L374](../../docs/reference/daily_stock_analysis/src/services/screening/filter.py#L125-L374) 的 **`check_hard_filters`（无短路单股体检器，区分 `pass`/`fail`/`missing`）** 与 **`hard_filter_waterfall`（各门禁淘汰漏斗统计）** 至 Web Tab 3。

---

### 3.2 提升【判断能力 (Regime & Multi-Perspective Vetting)】

#### 1) 升级三大指数 20MA 为“A 股双维红黄绿灯仓位状态机”
* **修复 P0 缺陷 + 吸收 DSA `MarketLight` & `market_sentiment`**：
  * 删除 [circuit_breaker.py#L138-L145](../../src/risk/circuit_breaker.py#L138-L145) 跨指数空值覆盖，缺失指数保留 `None` 并置 `data_quality="partial"`；修复 [daemon.py#L176,L251](../../src/scheduler/daemon.py#L176) 逻辑冲突，严格区分 `freeze_buying` 与 `is_melted`；
  * 复用每日全市场 `daily_YYYY-MM-DD.parquet`（零新增付费源）聚合全市场涨跌家数、涨跌停数量与两市总成交额，新增 `src/risk/market_light.py`，计算 100 分制大盘温度 $S_{\text{mkt}}$：
    1. **趋势维（50% 权重，上证 000001.SH、深证成指 399001.SZ、创业板综指 399102.SZ）**：每指数站稳 20MA 且 `MA5 >= MA20` 得 `33.3` 分，站稳 20MA 但 `MA5 < MA20` 得 `20` 分，跌破 20MA 但 `MA5 >= MA20` 得 `10` 分，双破空头排列得 `0` 分；
    2. **广度与情绪维（50% 权重）**：
       * 上涨家数占比分（25%）：$\text{clip}(\frac{\text{up}}{\text{up}+\text{down}} \times 100,\ 0,\ 100)$；
       * 涨跌停强弱分（15%）：$\text{clip}(\frac{\text{limit\_up}}{\text{limit\_up}+\text{limit\_down}} \times 100,\ 0,\ 100)$；
       * 量能与权重背离修正（10%）：两市成交额 / 20 日均量 $\ge 1.05$ 加分，$< 0.75$ 扣分；若触发 DSA [market_analyzer.py#L1587-L1680](../../docs/reference/daily_stock_analysis/src/market_analyzer.py#L1587-L1680) 的**“三大指数平均涨 $\ge +0.3\%$ 但上涨家数占比 $\le 45\%$”权重护盘背离**，$S_{\text{mkt}}$ 强制封顶 `55` 分（亮黄灯）。
  * **红黄绿灯仓位动作（严格死守 5 万元免 5 平衡线）**：
    * 🟢 **绿灯（$S_{\text{mkt}} \ge 60$ 且非 `FULL_MELT`）**：目标 **2 票满仓（~96%）**，单票 ~24,500 元，严格申万一级行业互斥；
    * 🟡 **黄灯（$40 \le S_{\text{mkt}} < 60$ 或 `PARTIAL_MELT`）**：目标仓位 **50%**，**禁止 2 票各买 1.225 万（会触犯 5 元最低佣金惩罚），强制执行“仅持有 1 只最高分标的（~24,500 元，稳过 2 万免 5 线）+ 50% 现金防守”**；若在手 2 只则保留较强者 1 只、建议平仓较弱者 1 只；
    * 🔴 **红灯（$S_{\text{mkt}} < 40$ 或三大指数共振空头破位 `FULL_MELT`）**：买入端全面冻结（0 只买入），对在手持仓激活 `evaluate_holding_defensive_branch`（破位次日竞价清仓；逆势强势收紧止损至 `-4%` 写回账本），闲置现金默认停留现金/券商自动天添利（仅在用户确认场内货币 ETF 免 5 且空仓预计超 1 个月时可选 `511880` 银华日利）。

#### 2) DSA 策略共振标签与多视角解释归因
* 在 `prediction_service.py` 选出 Top-2 与 Top-20 备选后，基于确定性规则自动匹配并附加多策略共振标签（如 `🟢 缩量回踩(shrink_pullback)`、`🟢 放量突破(volume_breakout)`、`🟢 VCP收缩`、`🟡 布林挤压`、`⚠️ 行业退潮警告`），并吸收 [screening-explanations.md](../../docs/reference/daily_stock_analysis/docs/screening-explanations.md) 的 `observed`/`inferred`/`unknown` 来源归因与 `invalidation_conditions`（逻辑失效条件），杜绝 0 值与缺失值混淆。

#### 3) 舆情与公告排雷全链路重构（确定性主内核 + 可选国产 LLM 只读审计）
* **重构 [sentiment.py](../../src/risk/sentiment.py) 并接入主链路**：
  1. **三态诚实披露（吸收 `news_evidence.py` + `empty_news.py`）**：结构化输出 `NewsEvidenceStatus`（`UNCONFIGURED` / `FETCH_FAILED` / `EMPTY` / `AVAILABLE`）与整数 `news_result_count`；抓取失败（HTTP 403/429/超时）**绝不返回“无利空”**，必须向 Web Tab 1/3 与飞书周调仓卡片输出红色警戒横幅；
  2. **90 天 SQLite SimHash 去重 & 多格式时间解析**：在 `storage/portfolio.db` 建表 `news_intel_fingerprint`，保存 90 天指纹（Hamming 相似度 $\ge 0.85$ 去重），移植 `_normalize_news_publish_date` 兼容 ISO-8601/RFC2822/Unix/中文日期/相对时间，保留 24 小时硬截断，官方域（`cninfo.com.cn`/`sse.com.cn`/`szse.cn`）优先不被聚合站无日期拷贝覆盖；
  3. **免费中文一手信源 + SSRF 防护（吸收 `intelligence_service.py` + `search_stock_events`）**：聚焦周频入围 **Top-15 候选 + 在手 2 票** 定向拉取巨潮公告、财联社 `cls-hot`、东财 7×24 快讯（防止全市场 800 只触发 WAF 429），内嵌内网 IP/重定向 SSRF 拦截与 URL 密钥脱敏；
  4. **Tier-1 / Tier-2 分级词典 + 12 字否定词窗**：
     * Tier-1（硬一票否决 `VETO_BUY`）：`立案调查/财务造假/退市风险/*ST/无法表示意见/否定意见/占用资金/违规担保/实控人留置/刑拘/重大违法/暂停上市/行政处罚事先告知书`；
     * Tier-2（降级观察 `DOWNGRADE_WATCH`，超额换仓门槛由 `1.5%` 提至 `3.0%`）：`减持计划/拟减持/限售股解禁/问询函/关注函/监管函/商誉减值/业绩预亏/由盈转亏/大幅下修/高比例质押/冻结/重组终止`；
     * 前后 12 字匹配 `不存在|未发现|澄清|不实|谣言|解除|撤销|取消|终止减持|已解决` 且无转折词时豁免误杀；标题/前 200 字必须命中目标代码或简称（防串股）；
  5. **确定性 `RiskOverridePlan` 状态机 + RiskAgent 单向锁（吸收 `risk_override.py` + `disagreement.py`）**：
     * 严守“只准踩刹车、绝不踩油门”；记录 `evidence_present`、`override_trigger_present`、`applied` 与 `from_signal -> to_signal` 审计跃迁；
  6. **可选离线国产 LLM 辅助深度排雷网关（`src/services/llm_gateway.py`，遵循 [llm.md](../../.agents/rules/llm.md)）**：
     * 仅在 **周日 20:15**（重训后 Top-15 公告）与 **周一 08:45**（飞书推单前 Top-4 公告）可选运行，**盘中 60 秒轮询严禁调用**；
     * 仅支持 DeepSeek / Qwen OpenAI-compatible 接口（`timeout >= 180s`），吸收 DSA `strip_leading_think_wrapper`、`reasoning_content` 提取与 `temperature` 参数自愈重试；仅允许输出 `veto_buy` / `risk_level` 负向 JSON（无 `evidence_titles` 判无效，绝不推翻确定性硬规则），API 不可用时零阻塞退回确定性内核。

---

### 3.3 提升【盈利率能力 (Execution Timing, Dynamic Exit & Outcome Loop)】

#### 1) 周一建仓防追高与确定性 Sniper Points
* **5 日乖离率防追高门禁（吸收 [stock_analyzer.py#L620-L667](../../docs/reference/daily_stock_analysis/src/stock_analyzer.py#L620-L667)）**：
  * 计算 $\text{bias\_ma5} = \frac{\text{Close}_{t-1} - \text{MA5}_{t-1}}{\text{MA5}_{t-1}} \times 100\%$；
  * 当 `bias_ma5 > 5.0%`（或 `> 6.5%` 极端过热）时触发防追高保护，拒绝市价无脑追高，结合第 6 部分用户决策执行“Sniper 限价低吸挂单”或“顺延健康形态备选股”。
* **确定性 Sniper 四维交易点位（吸收 [sniper_points.py](../../docs/reference/daily_stock_analysis/src/utils/sniper_points.py#L14-L123) 与 `quant_factors.py`，100% 纯数值计算）**：
  * `ideal_buy`：`round(prev_close, 2)`（若 `-2% <= bias_ma5 <= 2%`）或 `round(min(prev_close * 0.99, ma5 * 1.015), 2)`；
  * `secondary_buy`：`round(ma10 * 1.005, 2)`；
  * **波动率自适应 + 刚性 -8% 双底线止损**（取两者更严者，不放宽 `-8%` 刚性硬止损）：
    $$\text{stop\_loss} = \text{round}\Big(\max\big(\text{entry} \times (1 + \text{STOP\_LOSS\_THRESHOLD}),\ \text{entry} - 2.0 \times \text{ATR}_{14}\big),\ 2\Big)$$
  * `take_profit`：$\max(\text{entry} + 4.0 \times \text{ATR}_{14},\ \text{prev\_high}_{20})$，并强制校验盈亏比 $R:R = \frac{\text{take\_profit} - \text{entry}}{\text{entry} - \text{stop\_loss}} \ge 1.5$（覆盖 A 股双边摩擦成本）。

#### 2) 完整贯通 `buffer_zone.py` 周调仓闭环与 `capital.py` 免 5 实付校验
* **升级 [buffer_zone.py](../../src/strategy/buffer_zone.py) 并接入 `daemon.py:job_weekly_decision`**：
  * 在手持仓 `rank <= 8` 维持 `HOLD`（0 磨损）；`rank > 15` 触发 `SELL`；处于 `[9, 15]` 时，仅当申万一级行业不冲突的最佳外部新候选满足 $\Delta\text{Score} \ge \text{BUFFER\_BUY\_MARGIN} (0.015)$（若新股命中 Tier-2 舆情警示则提高至 `0.030`）时才发起 `SELL` + `BUY`；
  * 若只卖 1 留 1，新买入候选**强制继承剔除保留标的所属的申万一级行业**。
* **增强 [capital.py](../../src/strategy/capital.py)**：
  * 不再硬编码 `24500`，基于真实 `available_cash` + 拟卖出释放净现金（扣除万 2.5 佣金 + 千 0.5 印花税 + 万 0.08 过户费 + 预留买入佣金缓冲）及红黄绿灯仓位目标（绿灯 2 票 / 黄灯 1 票）动态分配；
  * 整手向下取整后**同时校核真实成交额 `cost = shares * price`**：若 `cost < 20,000` 标注实际惩罚佣金率 `max(5.0, cost * 0.00025) / cost` 告警，`< 15,000` 强制阻断告警。

#### 3) 盘中动态退出与 Fail-Closed 护栏
* **修复 [monitor.py](../../src/risk/monitor.py) & [daemon.py](../../src/scheduler/daemon.py)**：
  * 实时行情采集记录 `fetched_at` 与 `quote_source`；超过 **180 秒** 或全通道失败时置 `status = "DEGRADED_STALE_QUOTE"` + `price_stale = True`，推送飞书异常告警，严禁回退历史收盘价伪报 `HEALTHY`；
  * `evaluate_holding_defensive_branch` 修复区间空白（统一 `< 30,000` 或按配置阈值收紧为 `-4%` 并原子写回 `live_portfolio.json` 的 `stop_loss_price`），并在 `job_next_day_auction` 真正派发场景 4 共振破位清仓卡片；
  * 追踪止盈（`>= +15%` 回撤 `5%`）补齐 T+1 `available_shares > 0` vs `== 0` 两路分流；
  * 吸收 [alert_indicators.py](../../docs/reference/daily_stock_analysis/src/services/alert_indicators.py#L136-L501) 的 `_drop_partial_today` 与边沿触发预警（如在手个股跌破 `MA20` 预警），并将 300s 冷却记录持久化至 SQLite。

#### 4) Purged Walk-Forward 真实费率回测与 T+N 归因闭环
* **修复 [paper_trading.py](../../src/execution/paper_trading.py) 并新增 `src/execution/walk_forward_backtest.py` + `src/execution/outcome_eval.py`**：
  * 修复 `PaperTradingSandbox`：买入加仓采用加权平均成本，卖出强制校检 T+1 `available_shares`（盘后/次日日终结算自动解锁）；
  * **融合 DSA [backtest_engine.py](../../docs/reference/daily_stock_analysis/src/core/backtest_engine.py#L52-L1071) + [etf_rotation.py](../../docs/reference/daily_stock_analysis/src/core/etf_rotation.py#L36-L62) + [decision_signal_outcome_service.py](../../docs/reference/daily_stock_analysis/src/services/decision_signal_outcome_service.py#L62-L953)**：
    * 构建 5 年 Purged Walk-Forward 周频真实回测器：严格 $T$ 日收盘选股 $\rightarrow T+1$ 日开盘（买 $+0.1\%$ 滑点、卖 $-0.1\%$ 滑点、万 2.5 最低 5 元佣金、千 0.5 印花税、万 0.08 过户费、一字涨跌停不可成交、T+1 锁定、红黄绿灯仓位切换、`-8%` / `2*ATR14` 止损且盘中同根 K 线同时触及止损与止盈时采用 `AMBIGUOUS` 止损优先原则）；
    * 输出全套量化绩效：`Sharpe`、`Sortino`、`Calmar`、`Max Drawdown`、`Profit Factor`、`Payoff Ratio`、`Expectancy`、年化换手率与费率损耗占比；
    * 构建 **T+1 / T+3 / T+5 / T+10 荐股信号事后归因与 MAE 审计表**，并引入 DSA `SkillOpinionWeightService`（`Beta(15, 15)` 平滑、`MIN_SAMPLE_SIZE = 30`、裁剪 `[0.83, 1.20]`）监控各因子组（量价 vs 财务）样本外衰减度（仅作审计告警，不自动改写实盘硬规则）。

---

### 3.4 夯实【项目发展底座 (Engineering & UX)】

1. **A 股法定交易日历与 Partial-Bar 隔离（吸收 [trading_calendar.py](../../docs/reference/daily_stock_analysis/src/core/trading_calendar.py)）**：
   * 升级 [market_time.py](../../src/utils/market_time.py)，引入 `exchange-calendars` (`XSHG`) + `ZoneInfo("Asia/Shanghai")`，实现 7 态 `MarketPhase`（含 `14:57–15:00` `CLOSING_AUCTION` 与 `NON_TRADING` 节假日）、`effective_daily_bar_date` 与 `is_partial_bar` 判定；
   * 守护进程 `daemon.py` 所有 `mon-fri` 定时任务在入口检查 `is_trading_day(today)`，节假日静默跳过不推送误导卡片；`circuit_breaker.py` 与 `sync.py` 在 `is_partial_bar=True` 时禁止把盘中未收盘价格写入正式日线或覆盖 `index_status.json`。
2. **数据源熔断器、超时隔离与 Tab 5 健康看板（吸收 `CircuitBreaker` + `data_capability_service`）**：
   * 为 `src/data/` 接入线程安全三态 `CircuitBreaker`（连续失败 3 次冷却 300s，`HALF_OPEN` + `record_inconclusive` 防停牌股误杀）、`TdxProvider` 15 秒连接冷却 + 多前置机轮询、`BoundedSemaphore` 超时线程隔离（Quarantine），并在 Web **Tab 5** 暴露各源实时状态与熔断倒计时（绝不泄露密钥）。
3. **存储并发锁、Atomic Claim 与日志脱敏（吸收 `storage.py` / `config_manager.py` / `scheduled_analysis_claim.py` / `sanitize.py`）**：
   * 改造 [db.py](../../src/storage/db.py)：保留轻量原生 `sqlite3`（不引 SQLAlchemy），连接注入 `PRAGMA journal_mode=WAL;` 与 `PRAGMA busy_timeout=5000;`，写事务封装 `BEGIN IMMEDIATE` + 锁冲突指数退避重试；修复 `daily_nav` 联合唯一键 `UNIQUE(trade_date, account_type)` 并新增 `news_intel_fingerprint`、`signal_outcomes`、`notify_noise_state`、`job_claims` 4 张轻量表；
   * 改造 [json_storage.py](../../src/storage/json_storage.py) & [config.py](../../src/config.py)：引入跨平台文件锁（Windows `msvcrt.locking` / Linux `fcntl.flock`）+ PID 独立临时文件原子 `os.replace`；
   * 守护进程关键任务（周决策/周调仓/日终对账）接入 SQLite `job_claims(occurrence, workload)` 原子占位，防 Windows/Linux 双开重复推单；
   * Web Tab 6 实时日志流接入 `sanitize_diagnostic_text` 脱敏，遮蔽 Webhook Token、密钥与本地敏感路径。
4. **飞书安全加签、宽屏长卡、字节分页与持久化降噪（升级 [feishu.py](../../src/notify/feishu.py)）**：
   * 接入 `FEISHU_SECRET` 官方 HMAC-SHA256 Base64 签名（`timestamp + "\n" + secret`）；
   * 所有卡片补齐 `"config": {"wide_screen_mode": True}`；
   * 超过 18KB（留 2KB 安全余量于 Webhook 20KB 限额）自动按块分页投递；
   * 移植 `notification_noise.py` in-flight 并发占位 + SQLite 持久化冷却/免打扰时段，**发送失败立即释放占位（严防漏报硬止损）**。
5. **Tab 4 券商成交文本/CSV 一键解析 + CLI 扣费修复 + 安全与口径清理**：
   * Web Tab 4 新增“券商交割单 CSV（支持 GBK/UTF-8）/ 成交回报文本粘贴解析器”（吸收 `PortfolioImportService` + `dedup_hash` 防重复提交），解析后仍走整手校验、免 5 税费试算与确认提交闭环；
   * 修复 [trade_confirm.py](../../scripts/trade_confirm.py) CLI 扣费与 `PaperTradingSandbox` 口径对齐；
   * 立即清理 [deploy_remote.py#L6](../../scripts/deploy_remote.py#L6) 硬编码凭证为环境变量读取；修正 [app.py#L167](../../src/web/app.py#L167) `"双指数20MA"` 文案及 `.agents/skills/*.md` 残留 `35.0` 元表述；在 `.gitignore` 追加 `docs/reference/` 防止误提交 1,376 个参考仓文件。

---

## 第 4 部分：严禁照搬的反向红线清单 (Anti-Goals)

> 遵循 `AGENTS.md` 法则 2（简单优先）与 §2.12（本地 CPU LightGBM、Streamlit 8601、飞书单通道、极简中间件、大陆境内网络），以下 10 类 DSA 模块/模式**明确禁止引入 AIStock**：

| 编号 | 严禁引入的 DSA 模块 / 设计 | DSA 代码位置 | 违背的 AIStock 核心红线与危害 |
| :---: | :--- | :--- | :--- |
| **AG-1** | `selection_variant.py` (`variant_seed` SHA-256 随机轮换) | [selection_variant.py](../../docs/reference/daily_stock_analysis/src/services/screening/selection_variant.py#L22-L168) | 对近分候选做伪随机轮换，破坏 LightGBM 排序确定性与周频 `buffer_zone` 连续性，在 5 万双票下人为制造无意义换手与最低 5 元佣金损耗。 |
| **AG-2** | 在线 LLM 重排打分 (`ranker.py`)、多轮 ReAct Agent 选股 (`orchestrator.py`) 与 LLM 生成买点 (`analyzer.py`) | [ranker.py](../../docs/reference/daily_stock_analysis/src/services/screening/ranker.py#L122-L246)、[orchestrator.py](../../docs/reference/daily_stock_analysis/src/agent/orchestrator.py) | 违背 `AGENTS.md §2.12`“实盘核心 0% 依赖外部 AI 网络”。对 600–900 股在线调 LLM 耗时不可控、不可回测且存在幻觉与提示词注入风险。 |
| **AG-3** | FastAPI + React SPA + Electron + Astro 重型前后端分离栈 | `api/` (44)、`apps/dsa-web/` (366)、`apps/dsa-desktop/` (9)、`apps/dsa-site/` (41) | 共计 **460 个文件**。AIStock 的 Streamlit `8601` 6-Tab 已完全覆盖单人实盘需求，引入 Node/React/Electron 会使运维复杂度呈指数级膨胀。 |
| **AG-4** | 4 平台双向交互 Bot 与 13 个冗余通知渠道 | `bot/` (23)、`src/notification_sender/` (除 `feishu_sender.py` 外) | AIStock 确立飞书群机器人为唯一推送端、Web 8601 为唯一回执端，拒绝企微/钉钉/Telegram/Discord 指令机器人与长连接攻击面。 |
| **AG-5** | 全局阻塞型 `eastmoney_patch.py` Monkey-Patch | [eastmoney_patch.py](../../docs/reference/daily_stock_analysis/src/patches/eastmoney_patch.py#L1-L182) | 全局拦截 `requests.Session.request` 并强制 `sleep(1~4s)`，将导致全市场同期同步与 60 秒盘中风控彻底卡死阻塞。 |
| **AG-6** | 美/港/日/韩/台外盘适配器、海外社交爬虫与多语言海报 | `yfinance/longbridge/futu/finnhub/alphavantage`、[social_sentiment_service.py](../../docs/reference/daily_stock_analysis/src/services/social_sentiment_service.py)、`share_image.py` | 违背中国 A 股沪深创定位与大陆境内网络部署红线（`AGENTS.md §2.12`），Reddit/X/YFinance 零价值且易触发跨境网络故障。 |
| **AG-7** | 近万行配置注册中心与 SQLAlchemy 重型 ORM 存 K 线 | [config_registry.py](../../docs/reference/daily_stock_analysis/src/core/config_registry.py) (5480L)、[system_config_service.py](../../docs/reference/daily_stock_analysis/src/services/system_config_service.py) (5813L)、[storage.py](../../docs/reference/daily_stock_analysis/src/storage.py) | 5 年 × 5,000 股 K 线与因子必须坚持 **Parquet + Qlib** 列式存储；配置保持轻量 `.env` + `Settings`。 |
| **AG-8** | 4,700 行对话意图解析、Local CLI 后端 (`codex`/`claude`) 与 `SKILL.md` | `web_intent_*.py`、[local_cli_backend.py](../../docs/reference/daily_stock_analysis/src/llm/local_cli_backend.py) (3006L) | 属于对话产品外壳，与表格化、按钮化的确定性量化控制台正交。 |
| **AG-9** | 行业软惩罚 (`apply_portfolio_overlay`) 与 5 票组合模板 (`max_output: 5`, `price_max: 80~220`) | [risk.py#L86-L139](../../docs/reference/daily_stock_analysis/src/services/screening/risk.py#L86-L139)、`strategies/*.yaml` | 直接破坏 `AGENTS.md §2.3–2.5` 的 5 万双票免 5 平衡线、30 元资金离散度约束与申万一级行业硬互斥。 |
| **AG-10** | GitHub Actions 公网触发每日分析 (`00-daily-analysis.yml`) | [.github/workflows/00-daily-analysis.yml](../../docs/reference/daily_stock_analysis/.github/workflows/00-daily-analysis.yml) | 违背 `AGENTS.md §2.12` 境内网络硬性红线（海外 Runner 触发 A 股接口必遭 WAF 封禁）。 |

---

## 第 5 部分：分阶段外科手术式实施工作计划（M1 ~ M5 里程碑）

> **实施纪律**：严守 Karpathy 法则 3（外科手术式改动）与 `AGENTS.md §2.1–2.2`（所有脚本收口于 `scripts/`，每个里程碑必须通过新增与全量回归单测及 `python scripts/run_e2e_test.py` 实测方可提交 Conventional Commit）。

### 里程碑 M1：P0 安全止血、A 股法定交易日历与存储/熔断并发底座

* **目标**：消除安全泄露、节假日误调度、盘中残缺 bar 污染、跨指数空值覆写、静默报价假安全与并发锁竞争，筑牢实盘可靠性地基。
* **涉及文件（新建 / 修改）**：
  * 修改：`.gitignore`、`requirements.txt`（新增 `exchange-calendars>=4.5`）、[scripts/deploy_remote.py](../../scripts/deploy_remote.py)
  * 修改：[src/utils/market_time.py](../../src/utils/market_time.py)、[src/storage/db.py](../../src/storage/db.py)、[src/storage/json_storage.py](../../src/storage/json_storage.py)、[src/config.py](../../src/config.py)
  * 修改：[src/risk/circuit_breaker.py](../../src/risk/circuit_breaker.py)、[src/risk/monitor.py](../../src/risk/monitor.py)、[src/scheduler/daemon.py](../../src/scheduler/daemon.py)、[scripts/trade_confirm.py](../../scripts/trade_confirm.py)、[src/execution/paper_trading.py](../../src/execution/paper_trading.py)
  * 测试：新建 `tests/test_trading_calendar_cn.py`；扩充 `tests/test_storage.py`、`tests/test_risk_monitor.py`、`tests/test_trade_confirm.py`、`tests/test_paper_trading.py`
* **核心签名与关键设计**：
  * `src/utils/market_time.py`：
    * `enum MarketPhase`: `PREMARKET`, `INTRADAY`, `LUNCH_BREAK`, `CLOSING_AUCTION` (`14:57–15:00`), `POSTMARKET` (`>=15:00`), `NON_TRADING`, `UNKNOWN`
    * `get_market_phase_context(dt: Optional[datetime] = None) -> MarketPhaseContext`（含 `is_trading_day`, `effective_daily_bar_date`, `is_partial_bar`, `warnings`）
    * `is_trading_day(d: Optional[date] = None) -> bool`（接入 `exchange_calendars.get_calendar("XSHG")` + `ZoneInfo("Asia/Shanghai")`，库异常 fail-closed）
  * `src/storage/db.py` & `json_storage.py`：
    * `get_db_connection` 注入 `PRAGMA journal_mode=WAL;` + `PRAGMA busy_timeout=5000;`；新增 `run_write_tx(db_path, fn)`（`BEGIN IMMEDIATE` + 3 次指数退避重试）；`daily_nav` 联合约束 `UNIQUE(trade_date, account_type)`；新增 `job_claims(occurrence, workload, claimed_at)` 防多开；
    * `atomic_write_json` 使用跨平台 `.lock`（`msvcrt.locking` / `fcntl.flock`）+ `f"{file_path}.{os.getpid()}.{uuid4().hex[:6]}.tmp"`。
  * `src/risk/circuit_breaker.py` & `monitor.py`：
    * 删除 `L138-145` 跨指数赋值，保留 `None` 与 `data_quality="partial"`；`_fetch_index_bars` 按 `effective_daily_bar_date` 截断盘中未收盘 bar；`get_circuit_breaker_status` 校验 `date == latest_closed_session`；
    * `check_portfolio_risk_and_update` 为每笔报价记录 `fetched_at` 与 `quote_source`；超过 180 秒或拉取失败置 `status = "DEGRADED_STALE_QUOTE"` + `price_stale = True`，严禁回退历史价伪报 `HEALTHY`；
    * `daemon.py:176, 251` 改为 `bool(idx_data.get("freeze_buying", False))`。
  * `trade_confirm.py` & `paper_trading.py`：
    * CLI 买/卖严格扣除万 2.5（最低 5 元）、千 0.5 印花税、万 0.08 过户费；`PaperTradingSandbox.execute_order` 改用加权平均 `cost_price`，卖出校核 `available_shares >= shares`，新增 `settle_t_plus_one()` 解锁前日持仓。
* **核心单元测试断言**：
  * 国庆/春节工作日返回 `MarketPhase.NON_TRADING`；14:58 返回 `CLOSING_AUCTION` 且 `is_partial_bar=True`、`effective_daily_bar_date == previous_session`；
  * `sh_close=None` 时 `sh_index` 绝不被 `cyb_close` 覆写；`PARTIAL_MELT` 下 `daemon` 不得触发 `freeze_buying`；
  * 模拟报价滞后 `181s` 返回 `DEGRADED_STALE_QUOTE` 且不触发误止损；
  * 模拟 `PaperTradingSandbox` 当日买入卖出抛出/拒绝（T+1 阻断），CLI 买入 24,500 元实扣佣金 `6.13` 元。
* **验收与提交**：`python scripts/run_e2e_test.py` 全绿；`git commit -m "fix(risk): harden trading calendar, Fail-Closed monitor, storage locks and deploy secrets"`

---

### 里程碑 M2：5 年真实历史面板、Point-in-Time 财务宽表与 30+ 无未来函数因子

* **目标**：彻底治愈“单日快照退化”、“4 因子匮乏”、“跨股 `shift(1)` 泄漏”和“财务无 `ann_date` 未来函数”四大模型级致命伤。
* **涉及文件（新建 / 修改）**：
  * 新建：`src/data/circuit_breaker.py`（数据源三态熔断器 + 超时线程 Quarantine）、`src/data/history_panel.py`（5 年 `qfq` 全市场面板 + 指数面板构造器）、`src/factors/dsa_strategies.py`（DSA 20 套 YAML 确定性定量特征 & 共振标签）
  * 修改：[src/data/akshare_provider.py](../../src/data/akshare_provider.py)、[src/data/baostock_provider.py](../../src/data/baostock_provider.py)、[src/data/tdx_provider.py](../../src/data/tdx_provider.py)、[src/data/sync.py](../../src/data/sync.py)、[scripts/sync_data.py](../../scripts/sync_data.py)
  * 修改：[src/factors/alpha158.py](../../src/factors/alpha158.py)、[src/factors/fundamental.py](../../src/factors/fundamental.py)
  * 测试：新建 `tests/test_history_panel_and_pit.py`、`tests/test_no_lookahead_factors.py`；扩充 `tests/test_data_sync.py`、`tests/test_tdx_provider.py`、`tests/test_fundamental_factors.py`
* **核心签名与公式**：
  * `src/data/history_panel.py`：
    * `sync_historical_panel(start_date: str = "2021-01-01", end_date: Optional[str] = None, max_workers: int = 8) -> Path`（输出 `data/kline_panel.parquet`，严格同口径 `qfq`，带 800 根截断校验与 `spawn` 硬超时）
    * `sync_daily_market_data(trade_date: str, ...)`: 双源偏差 `> 0.002` 时返回 `False` 并调用 `feishu` 报警，**禁止写盘污染**。
  * `src/data/tdx_provider.py` & `src/factors/fundamental.py`：
    * `TdxProvider.fetch_and_parse_historical_financials() -> pd.DataFrame`（遍历历史 `gpcw*.zip`，保留 `code, report_date, effective_date`，校验 `equity > 0, total_assets > 0`，输出 `data/finance_parquet/finance_panel.parquet`）
    * `merge_fundamental_features(price_df: pd.DataFrame, finance_df: Optional[pd.DataFrame]) -> pd.DataFrame`（强制 `pd.merge_asof(..., left_on="date", right_on="effective_date", by="code", direction="backward")`，缺失保持 `np.nan`）
  * `src/factors/alpha158.py` & `dsa_strategies.py`：
    * `compute_alpha_features(df: pd.DataFrame) -> pd.DataFrame`（返回 32 维特征，所有滚动与滞后严格在 `groupby("code", sort=False)` 内完成并对输出特征统一 `groupby("code", sort=False).shift(1)`）
    * `compute_strategy_resonance_tags(row_features: Dict[str, float]) -> List[str]`（映射 `shrink_pullback`/`volume_breakout`/`vcp_breakout`/`bollinger_squeeze`/`dragon_head` 等确定性共振标签）
* **核心单元测试断言（无未来函数铁律）**：
  * **双股边界污染对抗测试**：构造股票 A 与 B 拼接面板，修改股票 B 任一日或股票 A 末日数据，断言另一只股票所有特征值 100% 不变；
  * **未来截断不变性测试 (Prefix-Invariance Test)**：对面板截断至 $T$ 日与保留至 $T+20$ 日分别调用 `compute_alpha_features` 与 `merge_fundamental_features`，断言对任意 $t \le T$ 日特征矩阵逐元素完全相等（`atol=1e-12`，且 2022-03-01 行绝不可见 2022-04-28 才披露的年报数据）；
  * **双源 0.2% 熔断测试**：模拟 AkShare 与 BaoStock 收盘价偏差 `0.5%`，断言 `sync_daily_market_data` 返回 `False` 且目标 Parquet 文件未生成/未覆盖。
* **验收与提交**：`python scripts/run_e2e_test.py` 全绿；`git commit -m "feat(factor): build 5y qfq panel, PIT TDX financials and 32 lookahead-free factors"`

---

### 里程碑 M3：LightGBM 排序重构、9 项真实准入门禁、Buffer Zone 与 Walk-Forward 闭环

* **目标**：消除选股门禁“假默认值”漏洞，重构 LightGBM 为 $T+1 \to T+5$ 真实超额收益模型，打通周频缓冲带与免 5 校验，并落地 5 年 Purged Walk-Forward 真实费率回测与 T+N 归因闭环。
* **涉及文件（新建 / 修改）**：
  * 修改：[src/models/lgb_model.py](../../src/models/lgb_model.py)、[scripts/train_model.py](../../scripts/train_model.py)
  * 修改：[src/strategy/universe.py](../../src/strategy/universe.py)、[src/strategy/prediction_service.py](../../src/strategy/prediction_service.py)、[src/strategy/buffer_zone.py](../../src/strategy/buffer_zone.py)、[src/strategy/capital.py](../../src/strategy/capital.py)
  * 新建：`src/execution/walk_forward_backtest.py`、`src/execution/outcome_eval.py`
  * 测试：新建 `tests/test_walk_forward_backtest.py`、`tests/test_sniper_and_bias_gate.py`；扩充 `tests/test_universe.py`、`tests/test_capital.py`、`tests/test_model_and_strategy.py`
* **核心签名与公式**：
  * `scripts/train_model.py` & `lgb_model.py`：
    * `build_forward_target(df: pd.DataFrame, horizon: int = 5) -> pd.Series`: $y_{i,t} = \frac{\text{Close}_{i,t+5}}{\text{Open}_{i,t+1}} - 1$（严格 `groupby("code")` 内 `shift(-1)` / `shift(-5)`，剔除 $t+1$ 日涨停/停牌样本）；
    * `QuantLGBModel.train_walk_forward(panel_df, feature_cols, target_col, objective=..., purge_days=5)`（支持 `lambdarank` 或 `huber`，固定 `seed=42, deterministic=True`）。
  * `src/strategy/universe.py`：
    * `check_hard_filters(row, settings) -> Dict[str, Any]`（无短路单股体检器，返回每条门禁 `pass`/`fail`/`missing` 与原因）
    * `hard_filter_waterfall(df) -> Dict[str, Any]`（输出 9 项门禁漏斗统计）
    * 强制移除 `prediction_service.py:80-92` 假默认值，名称兜底 `ST|\*ST|退|PT`，停牌 `amount <= 0` 剔除，`"其他"/"未知"` 行业禁止同组双选。
  * `src/strategy/buffer_zone.py` & `capital.py`：
    * `evaluate_buffer_zone_rebalancing(current_holdings, scored_candidates, keep_top=8, drop_top=15, buy_margin=0.015, max_positions=2) -> Dict[str, Any]`（整合 Top-8/15、1.5% 超额边际、保留票行业继承互斥，产出 `holds`/`sells`/`buys`）
    * `compute_sniper_plan(row, atr_14, stop_loss_pct=-0.08) -> Dict[str, float]`（`bias_ma5` 校验、`ideal_buy`、`secondary_buy`、`stop_loss = max(entry*(1+stop_loss_pct), entry - 2*atr_14)`、`take_profit` 与 `R:R >= 1.5`）
    * `allocate_positions`：校验 `cost = shares * price >= 20,000` 免 5 平衡线与 `>= 15,000` 强制告警，预留买入手续费。
  * `src/execution/walk_forward_backtest.py` & `outcome_eval.py`：
    * `run_walk_forward_backtest(panel_df, model_preds, config) -> BacktestSummary`（扣除万 2.5 最低 5 元、千 0.5 印花税、万 0.08 过户费、0.1% 滑点，执行 `AMBIGUOUS` 止损优先与 T+1 限制，产出 `sharpe`, `sortino`, `calmar`, `payoff_ratio`, `profit_factor`, `expectancy_pct`, `max_drawdown_pct`, `turnover_pct`）
    * `evaluate_signal_outcomes(signals_df, kline_panel) -> OutcomeReport`（T+1/3/5/10 胜率、MAE、Beta(15, 15) 因子组权重审计，样本 `<30` 隐含告警）。
* **核心单元测试断言**：
  * 缺失 `amount_20d_rank_pct` 或股票名为 `*ST测试` 时 `apply_universe_admission_gates` 必拦截，绝不放行；
  * 2 票单票分配 `19,000` 元（`< 20,000`）输出免 5 罚金警告；`14,000` 元（`< 15,000`）触发 `is_fee_warning=True`；
  * 缓冲带测试：旧持仓 Rank 11，外部最佳新候选超额 `0.010 (< 0.015)` -> 保持 `HOLD` 零换手；超额 `0.020 (>= 0.015)` -> 换仓且新票与留存票不同申万一级行业；
  * 回测引擎在同根 K 线同时触及止损价与止盈价时 100% 判定 `AMBIGUOUS_STOP_LOSS_FIRST`。
* **验收与提交**：`python scripts/run_e2e_test.py` 全绿；`git commit -m "feat(strategy): upgrade LGB ranker, strict universe gates, buffer zone and walk-forward backtest"`

---

### 里程碑 M4：双维红黄绿灯大盘状态机与多维舆情/公告排雷集成

* **目标**：落地“20MA 趋势 + 全市场宽度/情绪”红黄绿灯仓位控制（黄灯严格单票 24,500 元保免 5），打通确定性 + 可选离线 LLM 的舆情公告排雷与风控覆写闭环，并激活盘中动态分流与指标预警。
* **涉及文件（新建 / 修改）**：
  * 新建：`src/risk/market_light.py`、`src/services/llm_gateway.py`（遵循 `llm.md`）、`src/risk/intelligence_client.py`（CNINFO / NewsNow `cls-hot` / 东财 7×24 + SSRF 防护）
  * 修改：[src/risk/circuit_breaker.py](../../src/risk/circuit_breaker.py)、[src/risk/monitor.py](../../src/risk/monitor.py)、[src/risk/sentiment.py](../../src/risk/sentiment.py)、[src/strategy/prediction_service.py](../../src/strategy/prediction_service.py)、[src/scheduler/daemon.py](../../src/scheduler/daemon.py)
  * 测试：新建 `tests/test_market_light.py`、`tests/test_llm_gateway.py`；扩充 `tests/test_sentiment.py`、`tests/test_risk_monitor.py`、`tests/test_scheduler.py`
* **核心签名与设计**：
  * `src/risk/market_light.py`：
    * `evaluate_market_light(index_status: Dict, market_daily_df: pd.DataFrame) -> MarketLightResult`（50% 三指数均线结构 + 50% 涨跌占比/涨跌停比/量能与背离封顶 55 分，输出 `GREEN` [2票 ~96%] / `YELLOW` [1票 24,500 元 + 50% 现金] / `RED` [0买 + 防守]）
  * `src/risk/sentiment.py` & `intelligence_client.py`：
    * `NewsEvidenceStatus` 四态枚举 + `news_result_count`；SQLite 90 天 SimHash 表读写；Tier-1/Tier-2 + 12 字否定词消歧窗；
    * `apply_risk_override(candidates, news_evidence, tdx_warnings, llm_audit=None) -> Tuple[List, List[RiskOverrideApplication]]`（RiskAgent 单向刹车锁，`applied=True` 时断言信号必变更）。
  * `src/services/llm_gateway.py`：
    * `audit_risk_announcements(code, name, docs, timeout_sec=180) -> Optional[Dict]`（Mock 模式支持、`<think>` 剥离、`reasoning_content` 提取、`temperature` 参数自愈、无 `evidence_titles` 拒收、超时/无 Key 平滑退回确定性内核）。
  * `src/scheduler/daemon.py` & `monitor.py`：
    * 周日 `20:15` / 周一 `08:45` 增加可选离线排雷节点；
    * `job_weekly_decision` 真正联动 `evaluate_market_light` + `evaluate_buffer_zone_rebalancing` + `apply_risk_override` + `allocate_positions`；
    * `job_next_day_auction` 接入 `evaluate_holding_defensive_branch` 派发场景 4 清仓/减仓卡片，逆势强势股 `-4%` 止损价写回 `live_portfolio.json`；追踪止盈补齐 T+1 `available_shares` 分流；新增 MA20 破位边沿触发预警（带 `_drop_partial_today` 与 SQLite 持久冷却）。
* **核心单元测试断言**：
  * 黄灯状态（`S_mkt = 50` 或 `PARTIAL_MELT`）下 `target_positions` 自动收口为 **1 只 24,500 元**（绝不出现 2 只各 12,250 元触发免 5 惩罚）；
  * 抓取通道抛出 `429` 时 `NewsEvidenceStatus == FETCH_FAILED`（`count=None`），绝不返回“无风险”；
  * “公司澄清财务造假传闻”与“股东终止减持计划”不被误杀；“实控人被留置”触发 Tier-1 `VETO_BUY` 并由不同申万行业顺位替补；
  * `LLMGateway` Mock 返回 `content=""` + `reasoning_content` 含 JSON 时正确解析；返回 `veto_buy=true` 但 `evidence_titles=[]` 时被单向护栏驳回。
* **验收与提交**：`python scripts/run_e2e_test.py` 全绿；`git commit -m "feat(risk): add MarketLight regime state machine, tri-state sentiment and risk override"`

---

### 里程碑 M5：飞书安全加签与降噪、Streamlit Tab 1–6 全景升级与文档收口

* **目标**：完成飞书安全签名与防刷屏分页，升级 Web 8601 六大 Tab（Check-Ticker、回测绩效、成交文本/CSV 一键解析、数据源诊断、脱敏日志），并同步文档口径。
* **涉及文件（新建 / 修改）**：
  * 新建：`src/execution/receipt_parser.py`（券商 CSV / 粘贴文本解析 + `dedup_hash` 去重）、`src/utils/sanitize.py`（日志脱敏）
  * 修改：[src/notify/feishu.py](../../src/notify/feishu.py)、[src/web/app.py](../../src/web/app.py)、`.agents/skills/eval-runner.md`、`.agents/skills/qlib-factor-pipeline.md`
  * 测试：扩充 `tests/test_feishu_notify.py`、`tests/test_web_console.py`、`tests/test_e2e.py`；新建 `tests/test_receipt_parser.py`
* **核心设计与改动**：
  * `src/notify/feishu.py`：新增 `FEISHU_SECRET` HMAC-SHA256 Base64 签名字段（`timestamp` + `sign`）；所有卡片统一 `"config": {"wide_screen_mode": True}`；>18KB 自动分页发送；接入 SQLite 持久化的 `evaluate_notification_noise`（in-flight 占位、免打扰时段、失败立即释放防漏报）；
  * `src/web/app.py` 6-Tab 升级：
    * **Tab 1**：修正 `"双指数20MA"` 文案，展示红黄绿灯状态仪、总资产/Sharpe/Calmar/最大回撤、`price_stale` 状态角标与实时行情健康度；
    * **Tab 2**：增加红黄绿灯、Sniper 乖离率上限、飞书 `FEISHU_SECRET`、可选离线排雷开关热配置；
    * **Tab 3**：集成 9 项门禁漏斗统计条、单股 `Check-Ticker` 体检输入、策略共振标签、T+5/T+10 历史回测绩效与 MAE 归因面板；
    * **Tab 4**：集成券商交割单 CSV（GBK/UTF-8）/ 成交文本一键解析填入表单，`dedup_hash` 防重复记账；
    * **Tab 5**：新增数据源熔断冷却监控与覆盖率健康看板；
    * **Tab 6**：接入 `sanitize_diagnostic_text` 日志脱敏与原子调度锁状态展示；
  * 同步修正 `.agents/skills/eval-runner.md` 与 `qlib-factor-pipeline.md` 中的 `35.0` 元旧口径至 `30.0` 元。
* **核心单元测试断言**：
  * `FEISHU_SECRET` 签名算法与飞书官方测试向量字节级一致；超 20KB 负载正确拆分为多页卡片；发送异常时释放降噪占位；
  * 模拟华泰/中信 GBK 交割单 CSV 与粘贴文本正确提取代码、成交价、整手股数并拦截重复 `dedup_hash`；
  * 日志脱敏将 Webhook URL 与密钥完全替换为 `<redacted>`。
* **验收与提交**：`python scripts/run_e2e_test.py` 全绿；`git commit -m "feat(notify,web): add Feishu HMAC signing/noise control and 6-tab Web UX upgrades"`

---

## 第 6 部分：需用户拍板的金融工程关键决策项 (Karpathy 法则 1)

> 根据 `AGENTS.md §1 法则 1`（存在多种金融工程或算法设计方案时，必须列出供用户选择，严禁自行默许决策），在启动 M1–M5 编码前，请您对以下 **7 项核心金融工程与策略边界问题** 明确拍板：

| 决策项 | 可选方案对比 | 推荐方案与量化依据 |
| :--- | :--- | :--- |
| **1. LightGBM 训练目标函数选择**（M3） | **A. `lambdarank` 截面排序**（每日横截面按未来 5 日收益分 0–30 档排序，直接优化 Top-K 排序相对位置）<br>**B. 去极值截面 Z-Score `huber` 回归**（直接预测超额收益数值，自然保留候选之间 $\Delta\text{Score} \ge 1.5\%$ 绝对分差） | **推荐 B（或 A 排序 + 分位数校准映射）**：因为 `buffer_zone.py` 需要比较“新候选与在手标的预测超额边际 $\Delta\text{Score} \ge 1.5\%$”，`huber` 回归预测值天然具备百分比超额收益量纲，且抗极端涨跌停离群点；若选 `lambdarank`，则需用验证集截面得分映射至预期超额收益再比对 `1.5%`。 |
| **2. 周一 `bias_ma5 > 5%` 防追高触发时的处置动作**（M3） | **A. 顺延备选股**：直接跳过 `bias_ma5 > 5%`（或 `> 6.5%`）的过热标的，按申万行业互斥顺延至下一只形态健康的优质股（如 `shrink_pullback`）<br>**B. 限价低吸挂单**：仍保留该 Top 标的，在飞书卡片与 `pending_orders.json` 给出 `Sniper ideal_buy` 限价回调挂单区间，未回踩则本周部分空仓 | **推荐 A（顺延健康备选股）为主、附带 B 参考价**：5 万元上班族半自动实盘下，周一 09:15 挂限价回调单若未成交易导致本周踏空或周中反复盯盘；在 600–900 只标的池中直接过滤 `bias_ma5 > 6.0%` 并顺延至形态健康的 Top 标的，既能防止 T+1 套牢触发 `-8%` 止损，又能保持周频纪律简洁。 |
| **3. 红灯全面空仓期闲置现金停泊方式**（M4） | **A. 纯现金 / 券商自动天添利理财**（零交易操作、零佣金门槛）<br>**B. 手动切入场内货币 ETF `511880`（银华日利）或国债逆回购** | **推荐默认 A，仅在确认国投证券场内 ETF 免 5 后开启 B**：按每笔最低 5 元佣金测算，5 万元停泊 `511880` 2 周利息仅 ~28 元，双边 10 元佣金将吞噬 >35% 利息；若确认您的券商账户对货币 ETF 零佣金，则可选 B。 |
| **4. 周日 20:15 / 周一 08:45 离线大模型排雷网关**（M4） | **A. 仅启用 0 成本确定性核验内核**（Tier-1/2 分级词典 + 否定词窗 + TDX Skillhub + 官方公告）<br>**B. 开启可选国产 LLM 辅助深度审计**（`src/services/llm_gateway.py` 接 DeepSeek/Qwen API，仅对 Top-15/Top-4 公告做只读负向 JSON 排雷，无 Key 自动退回 A） | **推荐 B（默认配置开关可控、无 Key 自动平滑退回 A）**：每周仅对 4–15 只候选调用一次，月度 API 成本几乎为零（数毛钱），却能识别“表面盈利实则关联应收暴涨”等正则盲区；同时 100% 锁定“只准踩刹车、绝不加分”单向锁。 |
| **5. 5 年历史面板初始化主数据源优先级**（M2） | **A. BaoStock (`adjustflag="2"` 前复权) 为全市场批量基座 + AkShare/TDX 对账**<br>**B. AkShare 东财/新浪 `qfq` 为主 + BaoStock 对账**<br>**C. TDX `mootdx` 日线 + `xdxr` 本地计算前复权** | **推荐 A（BaoStock `qfq` 初始化 + 盘后 TDX/AkShare 增量对账）**：BaoStock 5 年历史前复权稳定无 WAF 429 封禁，适合一次性拉齐 2021 至今 5,000 股（含退市股）基座；盘后每日 15:05/17:30 仍由 TDX L1 + AkShare + BaoStock 实时更新并对账。 |
| **6. 特征截面标准化口径**（M3） | **A. 全市场合格池统一截面 Rank / Z-Score**<br>**B. 分申万一级行业内中性化后再排序** | **推荐 A（全市场截面排序 + 输入行业相对强弱残差特征 `stock_minus_ind_ret_5d`）**：部分申万一级行业在 `Price <= 30.0` 过滤后仅余几只股票，行业内中性化小样本噪声过大；全市场截面标准化配合行业残差特征与末尾的申万互斥硬约束更稳健。 |
| **7. 周一 Top-20 候选终选是否实时拉取筹码与个股资金流**（M2/M3） | **A. 启用**（周一 09:12 对通过门禁的 Top-20 候选拉取东财筹码分布 `ChipDistribution` 与近日主力资金流，作为高套牢/主力净流出风险警示标签）<br>**B. 暂不启用**（仅使用本地 Parquet 计算的 `vwap_bias_20d` / `mfi_14` / `obv_slope_10d` 量价代理，0 外部东财爬虫请求） | **推荐 A（仅限 Top-20 且带 600s 独立熔断，失败零阻塞降级至 B）**：20 次轻量查询耗时约 3–5 秒，可有效规避“上方 90% 筹码套牢密集成交区”的技术陷阱；且独立熔断确保即使东财限流也不会拖垮周调仓主流程。 |

---

> **后续执行指令**：请您审阅本方案并针对第 6 部分 1–7 项给出明确决策。决策确认后，我将严格按 **M1 $\to$ M2 $\to$ M3 $\to$ M4 $\to$ M5** 顺序，结合 `subagent-driven-development` 与独立 `CodeReviewerAgent` 逐里程碑推进实施与回归验证。
