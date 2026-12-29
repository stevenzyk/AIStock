# AIStock — 中国 A 股 5 万元小资金开源 AI 量化系统

面向中国 A 股（沪深主板 + 创业板）5 万元小资金实战与模拟沙盒的轻量级开源 AI 量化交易系统。以本地 CPU 运行的 **LightGBM (Huber)** 为核心截面排序大脑，融合 **Alpha158 量价因子**、**通达信 PIT 财务宽表**与**三大指数 `MarketLight` 系统性风控**，配套 **7-Tab Streamlit 可视化控制台**与**飞书实时推送**，零重型中间件，可稳定常驻运行于 1.7 GB 低内存云主机。

> **免责声明**：本项目仅供量化投研与工程学习交流，不构成任何投资建议。股市有风险，实盘需谨慎。

---

## 核心设计理念与六大特色

1. **5 万元小资金微观结构约束**
   - 严格建模 A 股佣金最低 5 元起收（万分之 2.5 名义佣金下，单笔 ≥ 20,000 元方跨过“免 5”门槛），默认配置 **2 只跨申万一级行业标的**（单票约 2.45 万元，100 股整手向下取整），单笔低于 15,000 元强制告警。
   - 事前准入硬门禁：股价 `<= 30.0` 元、流动性/振幅/上市满 180 日、剔除 ST 及通达信财务高风险标的（资产负债率 `> 70%`、商誉占净资产 `> 30%` 等）。

2. **严格无未来函数与 PIT 财务融合**
   - 全部驱动交易的量价特征严格执行 `.shift(1)` 因果滞后，回测保留退市标的防范幸存者偏差。
   - 通过纯 Python TCP（`mootdx` / `pytdx`）免客户端直连通达信财务数据，按披露日 PIT（Point-in-Time）向后截断对齐。
   - 多源行情容灾：AkShare / BaoStock / TDX / 同花顺 (`hithink_provider.py`)，配合 17:30 双源收盘价偏差 `> 0.2%` 熔断校验与跨进程熔断健康状态持久化。

3. **LightGBM (Huber) 本地 CPU 排序内核**
   - 默认采用 `objective="huber"`、`huber_alpha=0.9`，以 `T+1 开盘 -> T+5 收盘` 可买入样本超额收益为预测目标，执行 **5 日 Purge 隔离带 Walk-Forward 验证**与**全市场截面标准化**。
   - **实盘选股唯 LightGBM**：可选离线 LLM 网关（`src/services/llm_gateway.py`）仅用于只读公告排雷与因子研究，绝不直接打分或驱动下单。

4. **立体化风控与执行闭环**
   - **三大指数 `MarketLight` 状态机**：每日 18:02 错峰核算 20MA 状态（避开整点网关洪峰，同步沉淀实盘 `daily_nav` 净值与 `signal_outcomes` 归因；冻结买入、共振破位强平、逆势强股缩紧止损至 `-4%`）。
   - **T+1 两路 `-8%` 止损分流**：历史底仓盘中 60s 轮询即刻市价清仓；当日新仓（T+1 锁定）于次日 `09:15` 集合竞价强平；结合保本止损单调锁定与盘中快照滞后 `> 180s` 暂停触发保护。
   - **执行优化与舆情排雷**：保留 Top-8 / 跌出 Top-15 动态缓冲带降换手、周一 `09:26` 集合竞价跳空校准（`<= -3%` 或 `>= +5%` 拦截替补）、周中补位机制、Sniper 四维狙击点位，以及东财 7x24 / 巨潮 24h 负向排雷与可溯源公告证据链。

5. **极简架构与 1.7 GB 低内存物理护栏**
   - 坚持 **Parquet + SQLite + 原子 JSON + APScheduler**，严禁引入 MySQL / Redis / Celery / Kafka。
   - 业务查询与推理通过 `pyarrow.parquet.ParquetFile.iter_batches` 流式列裁剪控制内存峰值（`< 120 MB`）。
   - 共享护栏 `src/utils/system_guard.py` 在 `< 2500 MB` 内存主机上硬拦截全量重训，配套 `scripts/sync_and_retrain_local.py` 实现“云端拉数 → 本机高内存重训 → 样本外 RankIC 质检 → 原子回传模型”闭环。

6. **全功能 7-Tab Web 控制台 + 飞书实时推送**
   - 8601 端口 Streamlit 控制台内置 PBKDF2-HMAC-SHA256 加盐认证、防爆破 5 次锁定 15 分钟与生产级 XSRF/CORS 加固。
   - 飞书机器人支持 HMAC-SHA256 加签、超大卡片字节切片、免打扰窗口（关键风控绝不静音）、`event_key` 幂等降噪、瞬时限流退避重试（HTTP `429` / `11232` / `11233` / `19006`）与 `1.2s` 发送节流、5 分钟持仓与自选股心跳播报、Grade-A 机会与狙击触发/失效告警，以及**每日收市日报 / 每周复盘周报 / 月末月报 / 年末年报**四级定期简报。

---

## 系统架构全景

<p align="center">
  <img src="docs/assets/architecture.svg" alt="AIStock 系统架构全景" width="100%" />
</p>

---

## 7 大 Web 控制台面板 (`src/web/app.py`)

默认监听端口 `8601`，需登录后访问：

| 编号 | 面板名称 | 核心能力 |
| :--- | :--- | :--- |
| <code>Tab&nbsp;1</code> | 📊&nbsp;资产看板 | 账户总资产/现金/浮盈看板、三大指数 `MarketLight` 状态、在手持仓 T+1 锁态与止损安全垫、盘中监控开关、自选股看板与体检证据 |
| <code>Tab&nbsp;2</code> | ⚙️&nbsp;参数配置 | 股价上限、目标仓位、止损阈值、缓冲带、周中补位、飞书 Webhook/关键词/心跳及同花顺/LLM 接口热配置与测试 |
| <code>Tab&nbsp;3</code> | 📈&nbsp;AI&nbsp;选股 | 全市场 Top-20 打分榜、排除原因透明标签、多策略共振与 Sniper 狙击点位、手动重打分及单票体检 |
| <code>Tab&nbsp;4</code> | 📰&nbsp;舆情风控 | 东财 7x24 / 巨潮 24h 公告排雷结果、自选股 A-D 评级与风控研判证据链溯源 |
| <code>Tab&nbsp;5</code> | 📝&nbsp;调仓回执 | 待办调仓清单、成交回执录入（整手校验与税费试算）、原子覆盖实盘账本与应急现金校准 |
| <code>Tab&nbsp;6</code> | 🛡️&nbsp;数据对账 | 行情与 PIT 财务同步状态、双源对账明细、熔断器健康面板及低内存安全重训提示 |
| <code>Tab&nbsp;7</code> | 📋&nbsp;调度日志 | 10 阶段定时任务执行状态追踪与运行日志实时查看 |

---

## 10 阶段 APScheduler 定时任务 (`src/scheduler/daemon.py`)

所有交易日任务自动对接中国 A 股法定交易日历（`exchange-calendars` `XSHG`）：

| 任务&nbsp;ID | 调度时间 | 频率 | 职责说明 |
| :--- | :--- | :--- | :--- |
| `weekend_retrain` | 周日&nbsp;<code>20:00</code> | 每周 | 校验可用内存（`< 2500 MB` 自动拦截），执行周末模型增量重训 |
| `weekly_report` | 周日&nbsp;<code>20:05</code> | 每周 | 聚合净值/回撤、成交磨损、灯态分布、信号 `T+5`/`T+10` 归因与模型哨兵结论并推送飞书周报 |
| `weekly_decision` | 工作日&nbsp;<code>09:12</code> | 交易日 | 截面打分、10 重门禁过滤、行业互斥与缓冲带计算，生成调仓建议 |
| `next_day_auction` | 工作日&nbsp;<code>09:15</code> | 交易日 | T 日新仓隔夜破位集合竞价强平指令推送 |
| `weekly_rebalance` | 工作日&nbsp;<code>09:26</code> | 交易日 | 基于实时开盘快照执行跳空幅度校准（`<= -3%` 或 `>= +5%` 拦截替补）并推送飞书卡片 |
| `intraday_monitor` | 盘中每&nbsp;<code>60s</code> | 实时轮询 | 持仓 `-8%` 硬止损守护、快照滞后检测、5 分钟心跳及自选股狙击触发/失效告警 |
| `tdx_sync_quotes` | 工作日&nbsp;<code>15:05</code> | 交易日 | 盘后通达信日线收盘行情快速落盘 |
| `sync_data` | 工作日&nbsp;<code>17:30</code> | 交易日 | 多源收盘数据同步、AkShare vs TDX 双源交叉对账（容差 `0.2%`）与财务更新 |
| `circuit_breaker_check` | 工作日&nbsp;<code>18:02</code> | 交易日 | 三大指数 20MA `MarketLight` 核算、实盘 `daily_nav` 净值沉淀、`signal_outcomes` 流式回填、持仓体检与公告排雷证据落盘、每日收市日报推送 |
| `periodic_close_reports` | 月末/年末最后交易日&nbsp;<code>18:08</code> | 每月/每年 | 最后交易日收盘后自动推送月度总结与年度投资风控总评（含按月收益拆解） |

---

## 目录结构

```text
AIStock/
├── config/
│   └── sw_industry.json               # 申万一级行业映射表
├── docs/
│   ├── assets/
│   │   └── architecture.svg           # 暗黑量化终端风系统架构全景图
│   ├── manual/                        # 用户操作手册
│   ├── plan/                          # 架构与迭代实施计划
│   └── superpowers/                   # Web 认证设计与实施规范
├── scripts/
│   ├── sync_data.py                   # 盘后数据同步与双源对账
│   ├── train_model.py                 # LightGBM Huber Walk-Forward 训练入口
│   ├── sync_and_retrain_local.py      # 本机高内存拉数→重训→质检→回传闭环
│   ├── run_scheduler.py               # 10 阶段 APScheduler 守护进程入口
│   ├── web_trade_confirm.py           # 8601 Web 控制台启动脚本
│   ├── run_paper_trading.py           # 5 万元模拟盘沙盒撮合
│   ├── trade_confirm.py               # CLI 成交回执确认
│   ├── notify_feishu.py               # 飞书推送测试
│   ├── set_admin_password.py          # Web 管理员密码重置工具
│   ├── ab_eval_lgb_v2.py              # LightGBM v2 消融与 A/B 评估
│   └── run_e2e_test.py                # 端到端回归断言脚本
├── src/
│   ├── config.py                      # 全局参数与 .env 热重载配置中心
│   ├── data/                          # AkShare / BaoStock / TDX / Hithink / 熔断器 / 对账
│   ├── factors/                       # Alpha158 / PIT 财务 / CYQ & CMF-20 / 策略共振
│   ├── models/                        # QuantLGBModel (Huber) / 模型守护
│   ├── strategy/                      # 选股准入 / 行业互斥 / 缓冲带 / 资金仓位 / Sniper 点位
│   ├── risk/                          # MarketLight / 止损监控 / 持仓体检 / 舆情审计 / 自选股评级
│   ├── execution/                     # 模拟盘 / 回执解析 / Walk-Forward 回测 / 自选股 / 信号归因流式回填 (outcome_eval)
│   ├── notify/                        # 飞书卡片模板、HMAC 加签、切片与降噪 / 退避重试与节流 / 日周月年定期简报 (periodic_reports)
│   ├── scheduler/                     # APScheduler 守护进程与任务追踪
│   ├── services/                      # 可选离线 LLM 只读排雷网关
│   ├── storage/                       # SQLite (timeout=10) 与原子 JSON 读写
│   ├── utils/                         # 低内存护栏 / 交易日历 / 日志 / 脱敏
│   └── web/                           # Streamlit 7-Tab 控制台与登录鉴权
└── tests/                             # pytest 单元测试与回归测试套件
```

---

## 快速开始

### 1. 环境要求
- **Python**: `3.10` ~ `3.13`（64 位）
- **操作系统**: Windows 10/11 或 Linux（Ubuntu / Debian 等无头服务器，通达信纯 Python 直连免客户端）
- **网络建议**: 建议部署于中国大陆境内网络环境，避免境内金融数据接口拦截或跨境超时

### 2. 安装依赖
```bash
# Windows PowerShell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Linux Bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. 配置环境变量与重置管理员密码
```bash
# 复制示例配置并按需填入飞书 Webhook、可选 API Key 等
cp .env.example .env

# 重置 Web 控制台管理员密码（生成随机盐与 PBKDF2 哈希并写入 .env）
python scripts/set_admin_password.py --username admin
```

> `.env`、`storage/`、`data/`、`docs/cloudEnvironment/` 均已被 `.gitignore` 忽略，请勿将真实凭证提交至代码仓库。

### 4. 启动服务与常用命令
```bash
# 1. 启动 7-Tab Web 控制台（默认 http://127.0.0.1:8601）
python scripts/web_trade_confirm.py
# 或直接调用 Streamlit：
# streamlit run src/web/app.py --server.port 8601 --server.address 0.0.0.0

# 2. 启动 10 阶段后台自动化守护进程
python scripts/run_scheduler.py

# 3. 盘后数据同步与双源对账 / 模拟盘沙盒
python scripts/sync_data.py
python scripts/run_paper_trading.py

# 4. 模型训练（须在可用内存 >= 2500 MB 的主机执行）
python scripts/train_model.py
# 云端低内存部署时，可在本地高内存 PC 上一键拉数重训并质检回传：
python scripts/sync_and_retrain_local.py --min-rank-ic 0.0

# 5. 运行全量单元测试与端到端校验
pytest tests/ -q
python scripts/run_e2e_test.py
```

---

## 更多文档

- [AIStock 用户操作手册](docs/manual/AIStock_User_Manual.md)
- [Web 控制台认证设计规范](docs/superpowers/specs/2026-10-13-web-auth-login-design.md)
- [工程约束与量化铁律 (AGENTS.md)](AGENTS.md)

---

## 风险提示与免责声明

- 本项目所涉因子、模型与风控策略仅针对公开历史数据与个人研究场景设计，**不保证未来收益**。
- 实盘交易涉及滑点、停牌、涨跌停流动性枯竭、数据接口限流/故障等现实风险，请务必先在模拟盘与小额资金下充分验证。
- 使用者应自行遵守相关交易所规定与开源依赖协议，因使用本软件造成的任何直接或间接损失由使用者自行承担。
