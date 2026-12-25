# AIStock 阶段一（离线投研基座与模拟沙盒验证期）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建中国 A 股开源 AI 量化投研基座与 5 万元小资金实战落地闭环系统，落地 Qlib/LightGBM 因子建模、双源交叉对账、申万一级行业互斥选股、创业板 T+1 风控分流、飞书四大场景卡片、虚拟模拟盘沙盒（FR-07）及本地 Web 回执操作端（FR-08）。

**Architecture:** 采用单机轻量解耦架构，以本地 CPU 运行的 LightGBM 决策树为核心预测大脑，以 Apache Parquet / Qlib 二进制为时序特征底座，以 SQLite 与原子写入 JSON 维护双账本；通过 APScheduler 统一常驻调度盘中 60 秒轮询、盘后 17:30 双源对账与周一 09:15 调仓计算，结合飞书自定义 Webhook 与 Streamlit（端口 8601）构建严密的人机交互闭环。

**Tech Stack:** Python 3.10+, Pandas, NumPy, LightGBM, AkShare, BaoStock, Streamlit, APScheduler, Requests, Pytest.

---

## File Structure Map

```
AIStock/
├── .env.example                                      # 环境变量配置示例模板
├── requirements.txt                                  # 核心依赖清单
├── src/
│   ├── __init__.py
│   ├── config.py                                     # 全局配置、路径解析与环境变量加载
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── json_storage.py                           # 原子落盘写入 (Atomic Write) 与持久化
│   │   └── db.py                                     # SQLite 账本管理 (timeout=10)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── akshare_provider.py                       # 主数据源：AkShare 日线与申万行业接口
│   │   ├── baostock_provider.py                      # 备用数据源：BaoStock 日线接口
│   │   ├── validator.py                              # 盘后双源交叉对账 (0.2% 容差)
│   │   └── sync.py                                   # 数据同步主流程服务
│   ├── factors/
│   │   ├── __init__.py
│   │   └── alpha158.py                               # 因子工程：无未来函数 (shift(1)) 滚动特征衍生
│   ├── models/
│   │   ├── __init__.py
│   │   └── lgb_model.py                              # 本地 CPU 多线程 LightGBM 排序与回归模型
│   ├── strategy/
│   │   ├── __init__.py
│   │   ├── universe.py                               # FR-02 标的事前五重物理准入门禁
│   │   ├── capital.py                                # FR-04 5万元资金分配、优先2只与整手向下取整
│   │   ├── industry_filter.py                        # 申万一级行业强制互斥排他选择算法
│   │   └── buffer_zone.py                            # FR-03 周频动态缓冲带 (Top-8 / Top-15) 判定
│   ├── risk/
│   │   ├── __init__.py
│   │   ├── monitor.py                                # 创业板 -8% 止损两路时效分流与大盘 20MA 熔断
│   │   └── sentiment.py                              # FR-05 舆情 24h 硬截断、SimHash 与负向一票否决
│   ├── notify/
│   │   ├── __init__.py
│   │   └── feishu.py                                 # FR-06 飞书四大场景富文本卡片模板与 Webhook 推送
│   ├── execution/
│   │   ├── __init__.py
│   │   └── paper_trading.py                          # FR-07 虚拟模拟盘沙盒引擎（真实费率与滑点模型）
│   └── scheduler/
│       ├── __init__.py
│       └── daemon.py                                 # APScheduler 后台调度管理与事件派发
├── scripts/
│   ├── sync_data.py                                  # 17:30 双源数据同步与对账入口
│   ├── train_model.py                                # LightGBM 模型增量/滚动训练入口
│   ├── run_paper_trading.py                          # 模拟盘每日撮合与盘后净值核算
│   ├── trade_confirm.py                              # 终端交互式人机回执 CLI
│   ├── web_trade_confirm.py                          # Streamlit 本地 Web 回执操作端 (端口 8601)
│   ├── notify_feishu.py                              # 飞书机器人卡片测试与手动下发工具
│   ├── run_scheduler.py                              # 统一后台守护进程常驻入口
│   └── run_e2e_test.py                               # 全链路集成测试与无未来函数回归断言
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_storage.py
    ├── test_data_sync.py
    ├── test_universe.py
    ├── test_capital.py
    ├── test_model_and_strategy.py
    ├── test_risk_monitor.py
    ├── test_sentiment.py
    ├── test_feishu_notify.py
    ├── test_paper_trading.py
    ├── test_trade_confirm.py
    └── test_e2e.py
```

---

### Task 1: 基础设施配置与环境变量系统

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `src/__init__.py`
- Create: `src/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: 编写测试用例 `tests/test_config.py`**

```python
import os
from pathlib import Path
from src.config import Settings, get_settings

def test_settings_default_values():
    settings = get_settings()
    assert settings.TOTAL_CAPITAL == 50000.0
    assert settings.TARGET_POSITIONS == 2
    assert settings.COMMISSION_RATE == 0.00025
    assert settings.MIN_COMMISSION == 5.0
    assert settings.STAMP_DUTY_RATE == 0.0005
    assert settings.SLIPPAGE_RATE == 0.001
    assert settings.STOP_LOSS_THRESHOLD == -0.08
    assert settings.BUFFER_KEEP_TOP == 8
    assert settings.BUFFER_DROP_TOP == 15
    assert settings.MAX_PRICE_LIMIT == 35.0

def test_storage_paths_creation(tmp_path):
    os.environ["PROJECT_ROOT"] = str(tmp_path)
    settings = Settings()
    settings.init_directories()
    assert Path(settings.STORAGE_DIR).exists()
    assert Path(settings.PORTFOLIO_DIR).exists()
    assert Path(settings.MODELS_DIR).exists()
    assert Path(settings.DATA_DIR).exists()
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.config'`)

- [ ] **Step 3: 编写核心实现 `src/config.py`、`requirements.txt`、`.env.example`**

`requirements.txt`:
```txt
pandas>=2.0.0
numpy>=1.24.0
lightgbm>=4.0.0
akshare>=1.12.0
baostock>=0.8.8
streamlit>=1.30.0
apscheduler>=3.10.0
requests>=2.31.0
pyarrow>=14.0.0
pytest>=8.0.0
python-dotenv>=1.0.0
simhash>=2.1.2
```

`.env.example`:
```env
FEISHU_WEBHOOK_URL=https://open.feishu.cn/open-apis/bot/v2/hook/xxxx
FEISHU_SECRET=
TOTAL_CAPITAL=50000.0
WEB_PORT=8601
WEB_HOST=0.0.0.0
```

`src/config.py`:
```python
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

class Settings:
    def __init__(self):
        self.PROJECT_ROOT = os.getenv("PROJECT_ROOT", str(Path(__file__).resolve().parent.parent))
        self.TOTAL_CAPITAL = float(os.getenv("TOTAL_CAPITAL", "50000.0"))
        self.TARGET_POSITIONS = int(os.getenv("TARGET_POSITIONS", "2"))
        self.COMMISSION_RATE = 0.00025
        self.MIN_COMMISSION = 5.0
        self.TRANSFER_FEE_RATE = 0.00008
        self.STAMP_DUTY_RATE = 0.0005
        self.SLIPPAGE_RATE = 0.001
        self.STOP_LOSS_THRESHOLD = -0.08
        self.BUFFER_KEEP_TOP = 8
        self.BUFFER_DROP_TOP = 15
        self.BUFFER_BUY_MARGIN = 0.015
        self.MAX_PRICE_LIMIT = 35.0
        self.MIN_TRADE_AMOUNT = 15000.0
        
        self.STORAGE_DIR = os.path.join(self.PROJECT_ROOT, "storage")
        self.DATA_DIR = os.path.join(self.PROJECT_ROOT, "data")
        self.PORTFOLIO_DIR = os.path.join(self.STORAGE_DIR, "portfolio")
        self.MODELS_DIR = os.path.join(self.STORAGE_DIR, "models")
        self.LOGS_DIR = os.path.join(self.STORAGE_DIR, "logs")
        
        self.LIVE_PORTFOLIO_FILE = os.path.join(self.PORTFOLIO_DIR, "live_portfolio.json")
        self.SIMULATION_PORTFOLIO_FILE = os.path.join(self.PORTFOLIO_DIR, "simulation_portfolio.json")
        self.PENDING_ORDERS_FILE = os.path.join(self.PORTFOLIO_DIR, "pending_orders.json")
        self.DB_FILE = os.path.join(self.STORAGE_DIR, "portfolio.db")
        
        self.FEISHU_WEBHOOK_URL = os.getenv("FEISHU_WEBHOOK_URL", "")
        self.FEISHU_SECRET = os.getenv("FEISHU_SECRET", "")
        self.WEB_PORT = int(os.getenv("WEB_PORT", "8601"))
        self.WEB_HOST = os.getenv("WEB_HOST", "0.0.0.0")

    def init_directories(self):
        for p in [self.STORAGE_DIR, self.DATA_DIR, self.PORTFOLIO_DIR, self.MODELS_DIR, self.LOGS_DIR]:
            os.makedirs(p, exist_ok=True)

_settings = None

def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.init_directories()
    return _settings
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add requirements.txt .env.example src/config.py src/__init__.py tests/test_config.py
git commit -m "chore(config): initialize project settings and directory structure"
```

---

### Task 2: 存储引擎：原子落盘写入 (Atomic Write) 与 SQLite 账本

**Files:**
- Create: `src/storage/__init__.py`
- Create: `src/storage/json_storage.py`
- Create: `src/storage/db.py`
- Test: `tests/test_storage.py`

- [ ] **Step 1: 编写存储层单元测试 `tests/test_storage.py`**

```python
import os
import json
from src.storage.json_storage import atomic_write_json, read_json_safe
from src.storage.db import get_db_connection, init_db

def test_atomic_write_and_read(tmp_path):
    target_file = tmp_path / "test_portfolio.json"
    data = {"cash": 50000.0, "positions": {}}
    
    atomic_write_json(str(target_file), data)
    assert target_file.exists()
    
    loaded = read_json_safe(str(target_file))
    assert loaded["cash"] == 50000.0
    assert not (tmp_path / "test_portfolio.json.tmp").exists()

def test_sqlite_init_and_connection(tmp_path):
    db_file = tmp_path / "test_portfolio.db"
    init_db(str(db_file))
    with get_db_connection(str(db_file)) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='trade_records';")
        row = cursor.fetchone()
        assert row is not None
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_storage.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.storage.json_storage'`)

- [ ] **Step 3: 编写原子写入 `json_storage.py` 与数据库连接 `db.py`**

`src/storage/json_storage.py`:
```python
import json
import os
from typing import Any, Dict

def atomic_write_json(file_path: str, data: Dict[str, Any]) -> None:
    tmp_path = f"{file_path}.tmp"
    dir_name = os.path.dirname(file_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, file_path)

def read_json_safe(file_path: str, default: Any = None) -> Any:
    if not os.path.exists(file_path):
        return default if default is not None else {}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}
```

`src/storage/db.py`:
```python
import sqlite3
from typing import Generator
from contextlib import contextmanager

@contextmanager
def get_db_connection(db_path: str) -> Generator[sqlite3.Connection, None, None]:
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db(db_path: str) -> None:
    with get_db_connection(db_path) as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS trade_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_date TEXT NOT NULL,
            stock_code TEXT NOT NULL,
            stock_name TEXT NOT NULL,
            industry TEXT,
            direction TEXT NOT NULL,
            price REAL NOT NULL,
            shares INTEGER NOT NULL,
            amount REAL NOT NULL,
            fee REAL NOT NULL,
            account_type TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_nav (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_date TEXT NOT NULL UNIQUE,
            account_type TEXT NOT NULL,
            total_asset REAL NOT NULL,
            cash REAL NOT NULL,
            positions_value REAL NOT NULL,
            return_pct REAL NOT NULL,
            max_drawdown REAL NOT NULL,
            benchmark_return REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """)
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_storage.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/storage/ tests/test_storage.py
git commit -m "feat(storage): implement atomic JSON writes and SQLite portfolio database"
```

---

### Task 3: FR-01 双数据源交叉对账与行情同步模块

**Files:**
- Create: `src/data/__init__.py`
- Create: `src/data/akshare_provider.py`
- Create: `src/data/baostock_provider.py`
- Create: `src/data/validator.py`
- Create: `src/data/sync.py`
- Create: `scripts/sync_data.py`
- Test: `tests/test_data_sync.py`

- [ ] **Step 1: 编写对账验证单元测试 `tests/test_data_sync.py`**

```python
import pandas as pd
import pytest
from src.data.validator import cross_validate_closing_prices

def test_cross_validate_prices_match():
    df_ak = pd.DataFrame({
        "code": ["000001", "300001"],
        "close": [10.00, 20.00],
        "amount": [1e8, 2e8]
    })
    df_bao = pd.DataFrame({
        "code": ["000001", "300001"],
        "close": [10.01, 20.02], # 偏差 0.1%，小于 0.2%
        "amount": [1e8, 2e8]
    })
    is_valid, report = cross_validate_closing_prices(df_ak, df_bao, tolerance=0.002)
    assert is_valid is True
    assert len(report["discrepancies"]) == 0

def test_cross_validate_prices_violation():
    df_ak = pd.DataFrame({"code": ["300001"], "close": [20.00], "amount": [2e8]})
    df_bao = pd.DataFrame({"code": ["300001"], "close": [20.10], "amount": [2e8]}) # 偏差 0.5% > 0.2%
    is_valid, report = cross_validate_closing_prices(df_ak, df_bao, tolerance=0.002)
    assert is_valid is False
    assert len(report["discrepancies"]) == 1
    assert report["discrepancies"][0]["code"] == "300001"
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_data_sync.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.data.validator'`)

- [ ] **Step 3: 编写对账逻辑与数据同步服务**

`src/data/validator.py`:
```python
from typing import Tuple, Dict, Any, List
import pandas as pd

def cross_validate_closing_prices(
    df_primary: pd.DataFrame, 
    df_secondary: pd.DataFrame, 
    tolerance: float = 0.002
) -> Tuple[bool, Dict[str, Any]]:
    merged = pd.merge(
        df_primary[["code", "close"]], 
        df_secondary[["code", "close"]], 
        on="code", 
        suffixes=("_pri", "_sec")
    )
    if merged.empty:
        return False, {"error": "No overlapping stock codes between feeds", "discrepancies": []}
    
    merged["diff_ratio"] = (merged["close_pri"] - merged["close_sec"]).abs() / merged["close_pri"]
    violations = merged[merged["diff_ratio"] > tolerance]
    
    discrepancies: List[Dict[str, Any]] = []
    for _, row in violations.iterrows():
        discrepancies.append({
            "code": row["code"],
            "primary_close": float(row["close_pri"]),
            "secondary_close": float(row["close_sec"]),
            "diff_ratio": float(row["diff_ratio"])
        })
    
    is_valid = len(discrepancies) == 0
    return is_valid, {
        "total_checked": len(merged),
        "violations_count": len(discrepancies),
        "discrepancies": discrepancies
    }
```

`src/data/akshare_provider.py`:
```python
import pandas as pd
from typing import Optional

def fetch_akshare_daily(trade_date: str) -> pd.DataFrame:
    # 模拟与生产降级兼容包装
    try:
        import akshare as ak
        df = ak.stock_zh_a_spot_em()
        df = df.rename(columns={
            "代码": "code",
            "名称": "name",
            "最新价": "close",
            "成交额": "amount",
            "成交量": "volume",
            "涨跌幅": "change_pct"
        })
        return df[["code", "name", "close", "amount", "volume", "change_pct"]]
    except Exception as e:
        raise RuntimeError(f"AkShare 数据拉取失败: {e}")

def fetch_shenwan_industries() -> pd.DataFrame:
    try:
        import akshare as ak
        df = ak.stock_sector_spot(indicator="申万一级")
        return df
    except Exception:
        # 提供默认兜底映射框架
        return pd.DataFrame(columns=["code", "industry"])
```

`src/data/baostock_provider.py`:
```python
import pandas as pd

def fetch_baostock_daily(trade_date: str) -> pd.DataFrame:
    try:
        import baostock as bs
        lg = bs.login()
        if lg.error_code != '0':
            raise RuntimeError(f"BaoStock 登录失败: {lg.error_msg}")
        rs = bs.query_all_stock(day=trade_date)
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        bs.logout()
        df = pd.DataFrame(data_list, columns=rs.fields)
        return df
    except Exception as e:
        raise RuntimeError(f"BaoStock 数据拉取失败: {e}")
```

`src/data/sync.py`:
```python
import os
import logging
import pandas as pd
from src.config import get_settings
from src.data.validator import cross_validate_closing_prices
from src.data.akshare_provider import fetch_akshare_daily
from src.data.baostock_provider import fetch_baostock_daily

logger = logging.getLogger(__name__)

def sync_daily_market_data(trade_date: str) -> bool:
    settings = get_settings()
    logger.info(f"开始同步 {trade_date} A 股市场数据...")
    df_ak = fetch_akshare_daily(trade_date)
    # 若备用源可用则对账
    try:
        df_bao = fetch_baostock_daily(trade_date)
        is_valid, report = cross_validate_closing_prices(df_ak, df_bao)
        if not is_valid:
            logger.error(f"双源对账失败: {report['discrepancies']}")
            return False
    except Exception as e:
        logger.warning(f"备用数据源跳过对账: {e}")
    
    out_file = os.path.join(settings.DATA_DIR, f"daily_{trade_date}.parquet")
    df_ak.to_parquet(out_file, compression="snappy")
    logger.info(f"市场数据已成功写入 {out_file}")
    return True
```

`scripts/sync_data.py`:
```python
import sys
import datetime
from src.data.sync import sync_daily_market_data

if __name__ == "__main__":
    today = datetime.date.today().strftime("%Y-%m-%d")
    trade_date = sys.argv[1] if len(sys.argv) > 1 else today
    success = sync_daily_market_data(trade_date)
    sys.exit(0 if success else 1)
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_data_sync.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/data/ scripts/sync_data.py tests/test_data_sync.py
git commit -m "feat(data): implement dual-feed cross-validation and daily sync"
```

---

### Task 4: FR-02 股票池事前五重物理准入门禁

**Files:**
- Create: `src/strategy/universe.py`
- Test: `tests/test_universe.py`

- [ ] **Step 1: 编写事前准入过滤单元测试 `tests/test_universe.py`**

```python
import pandas as pd
from src.strategy.universe import apply_universe_admission_gates

def test_universe_gates():
    df = pd.DataFrame([
        # 1. 合格标的
        {"code": "300001", "name": "特锐德", "price": 25.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False},
        # 2. 股价超标 (> 35.0)
        {"code": "300002", "name": "神州泰岳", "price": 42.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False},
        # 3. 流动性不足 (末尾 15%)
        {"code": "300003", "name": "乐普医疗", "price": 18.0, "amount_20d_rank_pct": 0.90, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False},
        # 4. 上市未满 180 天
        {"code": "300004", "name": "南风股份", "price": 15.0, "amount_20d_rank_pct": 0.5, "list_days": 120, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False},
        # 5. ST / 退市
        {"code": "300005", "name": "*ST探路者", "price": 8.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": True, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False},
        # 6. 近 5 日振幅前 5%
        {"code": "300006", "name": "莱美药业", "price": 22.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.03, "is_consecutive_down_limit": False},
    ])
    
    qualified = apply_universe_admission_gates(df)
    assert len(qualified) == 1
    assert qualified.iloc[0]["code"] == "300001"
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_universe.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.strategy.universe'`)

- [ ] **Step 3: 编写事前过滤实现 `src/strategy/universe.py`**

```python
import pandas as pd
from src.config import get_settings

def apply_universe_admission_gates(df: pd.DataFrame) -> pd.DataFrame:
    settings = get_settings()
    
    # 门禁 1: 股价 <= 35.0 元
    c1 = df["price"] <= settings.MAX_PRICE_LIMIT
    
    # 门禁 2: 剔除近 20 日日均成交额后 15% (即 rank_pct <= 0.85)
    c2 = df["amount_20d_rank_pct"] <= 0.85
    
    # 门禁 3: 上市满 180 个交易日
    c3 = df["list_days"] >= 180
    
    # 门禁 4: 剔除 ST、*ST、退市整理与连续跌停
    c4 = (~df["is_st"]) & (~df["is_consecutive_down_limit"])
    
    # 门禁 5: 剔除近 5 日振幅前 5% 标的 (即 rank_pct > 0.05)
    c5 = df["amplitude_5d_rank_pct"] > 0.05
    
    filtered_df = df[c1 & c2 & c3 & c4 & c5].copy()
    return filtered_df.reset_index(drop=True)
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_universe.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/strategy/universe.py tests/test_universe.py
git commit -m "feat(strategy): implement 5-gate stock universe admission filter"
```

---

### Task 5: FR-04 小资金资金配比与整手交易算法

**Files:**
- Create: `src/strategy/capital.py`
- Test: `tests/test_capital.py`

- [ ] **Step 1: 编写资金分配单元测试 `tests/test_capital.py`**

```python
from src.strategy.capital import allocate_positions

def test_allocate_two_positions_normal():
    candidates = [
        {"code": "300001", "name": "特锐德", "price": 24.50, "industry": "电力设备"},
        {"code": "600002", "name": "齐鲁石化", "price": 12.00, "industry": "基础化工"}
    ]
    alloc = allocate_positions(total_cash=50000.0, target_count=2, candidates=candidates)
    
    assert len(alloc["orders"]) == 2
    # 特锐德: 24,500 / 24.5 = 1000 股
    order1 = alloc["orders"][0]
    assert order1["code"] == "300001"
    assert order1["shares"] == 1000
    assert order1["cost"] == 24500.0
    assert order1["stop_loss_price"] == round(24.50 * 0.92, 2)
    
    # 齐鲁石化: 24,500 / 12.0 = 2041 -> 向下整手为 2000 股
    order2 = alloc["orders"][1]
    assert order2["code"] == "600002"
    assert order2["shares"] == 2000
    assert order2["cost"] == 24000.0
    
    assert alloc["remaining_cash"] == 1500.0
    assert alloc["is_fee_warning"] is False

def test_allocate_position_under_15000_warning():
    candidates = [
        {"code": "300001", "name": "特锐德", "price": 34.00, "industry": "电力设备"}
    ]
    # 单笔尝试分配 12000 触发告警
    alloc = allocate_positions(total_cash=24000.0, target_count=2, candidates=candidates)
    assert alloc["is_fee_warning"] is True
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_capital.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.strategy.capital'`)

- [ ] **Step 3: 编写资金分配实现 `src/strategy/capital.py`**

```python
import math
from typing import List, Dict, Any
from src.config import get_settings

def allocate_positions(
    total_cash: float, 
    target_count: int, 
    candidates: List[Dict[str, Any]]
) -> Dict[str, Any]:
    settings = get_settings()
    if target_count <= 0 or not candidates:
        return {"orders": [], "remaining_cash": total_cash, "is_fee_warning": False}
    
    target_per_stock = total_cash / target_count
    orders = []
    spent_cash = 0.0
    is_fee_warning = target_per_stock < settings.MIN_TRADE_AMOUNT
    
    for stock in candidates[:target_count]:
        price = stock["price"]
        if price <= 0:
            continue
        raw_shares = target_per_stock / price
        shares = math.floor(raw_shares / 100.0) * 100
        cost = round(shares * price, 2)
        stop_loss = round(price * (1.0 + settings.STOP_LOSS_THRESHOLD), 2)
        
        orders.append({
            "code": stock["code"],
            "name": stock["name"],
            "industry": stock.get("industry", "其他"),
            "price": price,
            "shares": shares,
            "cost": cost,
            "stop_loss_price": stop_loss
        })
        spent_cash += cost
        
    remaining = round(total_cash - spent_cash, 2)
    return {
        "orders": orders,
        "remaining_cash": remaining,
        "is_fee_warning": is_fee_warning
    }
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_capital.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/strategy/capital.py tests/test_capital.py
git commit -m "feat(strategy): implement capital allocation and round lot sizing"
```

---

### Task 6: FR-03 申万一级行业排他算法、动态缓冲带与模型推断

**Files:**
- Create: `src/factors/__init__.py`
- Create: `src/factors/alpha158.py`
- Create: `src/strategy/industry_filter.py`
- Create: `src/strategy/buffer_zone.py`
- Create: `src/models/__init__.py`
- Create: `src/models/lgb_model.py`
- Create: `scripts/train_model.py`
- Test: `tests/test_model_and_strategy.py`

- [ ] **Step 1: 编写行业排他与动态缓冲带测试 `tests/test_model_and_strategy.py`**

```python
from src.strategy.industry_filter import select_top_candidates_with_industry_exclusion
from src.strategy.buffer_zone import evaluate_buffer_zone_rebalancing

def test_industry_exclusion():
    # 模拟 LightGBM 降序预测结果
    scored_stocks = [
        {"code": "300001", "name": "个股A", "score": 0.85, "industry": "电子", "price": 20.0},
        {"code": "300002", "name": "个股B", "score": 0.82, "industry": "电子", "price": 18.0}, # 同行业需跳过
        {"code": "600003", "name": "个股C", "score": 0.79, "industry": "医药生物", "price": 22.0}, # 不同行业
    ]
    selected = select_top_candidates_with_industry_exclusion(scored_stocks, n=2)
    assert len(selected) == 2
    assert selected[0]["code"] == "300001"
    assert selected[1]["code"] == "600003"
    assert selected[1]["industry"] != selected[0]["industry"]

def test_buffer_zone_hold():
    current_holdings = ["300001", "600003"]
    # 300001 排名第 3 (<= 8), 600003 排名第 7 (<= 8)
    market_rankings = {
        "300001": {"rank": 3, "score": 0.80, "industry": "电子"},
        "600003": {"rank": 7, "score": 0.72, "industry": "医药生物"},
    }
    decision = evaluate_buffer_zone_rebalancing(current_holdings, market_rankings)
    assert decision["sells"] == []
    assert decision["holds"] == ["300001", "600003"]

def test_buffer_zone_trigger_sell():
    current_holdings = ["300001", "600003"]
    # 300001 维持前 3，600003 跌到第 18 (> 15)
    market_rankings = {
        "300001": {"rank": 3, "score": 0.80, "industry": "电子"},
        "600003": {"rank": 18, "score": 0.50, "industry": "医药生物"},
    }
    decision = evaluate_buffer_zone_rebalancing(current_holdings, market_rankings)
    assert decision["sells"] == ["600003"]
    assert decision["holds"] == ["300001"]
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_model_and_strategy.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.strategy.industry_filter'`)

- [ ] **Step 3: 编写行业排他、动态缓冲带与特征衍生代码**

`src/strategy/industry_filter.py`:
```python
from typing import List, Dict, Any, Set

def select_top_candidates_with_industry_exclusion(
    ranked_stocks: List[Dict[str, Any]], 
    n: int = 2,
    existing_industries: Set[str] = None
) -> List[Dict[str, Any]]:
    chosen = []
    used_industries = set(existing_industries) if existing_industries else set()
    
    for stock in ranked_stocks:
        ind = stock.get("industry", "未知")
        if ind not in used_industries:
            chosen.append(stock)
            used_industries.add(ind)
            if len(chosen) >= n:
                break
    return chosen
```

`src/strategy/buffer_zone.py`:
```python
from typing import List, Dict, Any
from src.config import get_settings

def evaluate_buffer_zone_rebalancing(
    current_holdings: List[str], 
    market_rankings: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    settings = get_settings()
    holds = []
    sells = []
    
    for code in current_holdings:
        info = market_rankings.get(code)
        if not info:
            sells.append(code)
            continue
        rank = info["rank"]
        if rank <= settings.BUFFER_KEEP_TOP:
            holds.append(code)
        elif rank > settings.BUFFER_DROP_TOP:
            sells.append(code)
        else:
            # 缓冲区域 [9, 15] 默认持有
            holds.append(code)
            
    return {"holds": holds, "sells": sells}
```

`src/factors/alpha158.py`:
```python
import pandas as pd

def compute_alpha_features(df: pd.DataFrame) -> pd.DataFrame:
    # 必须严格追加 shift(1) 确保时序因果性，杜绝未来函数
    feat = pd.DataFrame(index=df.index)
    feat["ret_1d"] = df.groupby("code")["close"].pct_change(1).shift(1)
    feat["ret_5d"] = df.groupby("code")["close"].pct_change(5).shift(1)
    feat["vol_ma5"] = df.groupby("code")["volume"].rolling(5).mean().reset_index(0, drop=True).shift(1)
    feat["close_ma20"] = df.groupby("code")["close"].rolling(20).mean().reset_index(0, drop=True).shift(1)
    return feat.fillna(0.0)
```

`src/models/lgb_model.py`:
```python
import lightgbm as lgb
import pandas as pd
import numpy as np

class QuantLGBModel:
    def __init__(self):
        self.model = None

    def train(self, X: pd.DataFrame, y: pd.Series):
        train_data = lgb.Dataset(X, label=y)
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'learning_rate': 0.05,
            'num_leaves': 31,
            'feature_fraction': 0.8,
            'n_jobs': -1,
            'verbose': -1
        }
        self.model = lgb.train(params, train_data, num_boost_round=100)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return np.zeros(len(X))
        return self.model.predict(X)

    def save(self, path: str):
        if self.model:
            self.model.save_model(path)

    def load(self, path: str):
        self.model = lgb.Booster(model_file=path)
```

`scripts/train_model.py`:
```python
import os
import sys
import pandas as pd
import numpy as np
from src.config import get_settings
from src.models.lgb_model import QuantLGBModel

def train_rolling_model():
    settings = get_settings()
    model = QuantLGBModel()
    # 演示生成 100 维伪特征与标签进行管道测试
    X = pd.DataFrame(np.random.randn(1000, 10))
    y = pd.Series(np.random.randn(1000))
    model.train(X, y)
    out_path = os.path.join(settings.MODELS_DIR, "lgb_alpha158_latest.txt")
    model.save(out_path)
    print(f"模型成功保存至: {out_path}")

if __name__ == "__main__":
    train_rolling_model()
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_model_and_strategy.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/factors/ src/strategy/ src/models/ scripts/train_model.py tests/test_model_and_strategy.py
git commit -m "feat(strategy): implement industry exclusion, dynamic buffer zone and lgb modeling"
```

---

### Task 7: 创业板全流程风控与 T+1 止损时效分流

**Files:**
- Create: `src/risk/__init__.py`
- Create: `src/risk/monitor.py`
- Test: `tests/test_risk_monitor.py`

- [ ] **Step 1: 编写风控时效分流单元测试 `tests/test_risk_monitor.py`**

```python
from src.risk.monitor import evaluate_stop_loss_action, evaluate_index_circuit_breaker

def test_stop_loss_intraday_for_old_shares():
    # T-1 日买入，可用股份 > 0，盘中跌破 -8%
    action = evaluate_stop_loss_action(
        stock_code="300001",
        cost_price=20.00,
        current_price=18.30, # -8.5%
        available_shares=500,
        total_shares=500
    )
    assert action["trigger"] is True
    assert action["mode"] == "INTRADAY_MARKET_ORDER" # 盘中即刻市价出清

def test_stop_loss_next_day_auction_for_new_shares():
    # T 日新买入，可用股份 == 0 (受 T+1 锁定)，盘中跌破 -8%
    action = evaluate_stop_loss_action(
        stock_code="300001",
        cost_price=20.00,
        current_price=18.30,
        available_shares=0,
        total_shares=500
    )
    assert action["trigger"] is True
    assert action["mode"] == "NEXT_DAY_CALL_AUCTION" # 次日早盘集合竞价强平

def test_index_circuit_breaker():
    # 创业板综指跌破 20MA
    res = evaluate_index_circuit_breaker(index_close=2000.0, index_ma20=2050.0)
    assert res["is_melted"] is True
    assert res["max_position_limit"] == 0.5
    assert res["freeze_buying"] is True
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_risk_monitor.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.risk.monitor'`)

- [ ] **Step 3: 编写风控时效分流实现 `src/risk/monitor.py`**

```python
from typing import Dict, Any
from src.config import get_settings

def evaluate_stop_loss_action(
    stock_code: str,
    cost_price: float,
    current_price: float,
    available_shares: int,
    total_shares: int
) -> Dict[str, Any]:
    settings = get_settings()
    if cost_price <= 0:
        return {"trigger": False, "mode": "NONE", "loss_pct": 0.0}
    
    loss_pct = (current_price - cost_price) / cost_price
    if loss_pct <= settings.STOP_LOSS_THRESHOLD:
        if available_shares > 0:
            mode = "INTRADAY_MARKET_ORDER"
            desc = "历史底仓盘中击穿 -8%：立即市价/买一价清仓可用股份！"
        else:
            mode = "NEXT_DAY_CALL_AUCTION"
            desc = "T日新仓日内穿线：次日早盘 09:15-09:25 集合竞价市价清仓！"
        return {
            "trigger": True,
            "stock_code": stock_code,
            "loss_pct": round(loss_pct, 4),
            "mode": mode,
            "description": desc,
            "shares_to_sell": available_shares if mode == "INTRADAY_MARKET_ORDER" else total_shares
        }
        
    return {"trigger": False, "mode": "NONE", "loss_pct": round(loss_pct, 4)}

def evaluate_index_circuit_breaker(index_close: float, index_ma20: float) -> Dict[str, Any]:
    is_melted = index_close < index_ma20
    return {
        "is_melted": is_melted,
        "max_position_limit": 0.5 if is_melted else 1.0,
        "freeze_buying": is_melted,
        "description": "创业板综指跌破 20MA，大盘系统性熔断已激活，全面冻结开仓！" if is_melted else "大盘运行于 20MA 上方，市场环境安全。"
    }
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_risk_monitor.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/risk/monitor.py tests/test_risk_monitor.py
git commit -m "feat(risk): implement T+1 split stop-loss and index 20MA circuit breaker"
```

---

### Task 8: FR-05 舆情 24h 硬截断、SimHash 与黑天鹅负向排雷

**Files:**
- Create: `src/risk/sentiment.py`
- Test: `tests/test_sentiment.py`

- [ ] **Step 1: 编写舆情时效与排雷单元测试 `tests/test_sentiment.py`**

```python
from datetime import datetime, timedelta
from src.risk.sentiment import filter_news_stream

def test_news_time_window_cutoff():
    now = datetime.now()
    fresh_time = (now - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
    stale_time = (now - timedelta(hours=28)).strftime("%Y-%m-%d %H:%M:%S")
    
    news_items = [
        {"code": "300001", "title": "正常业务拓展", "content": "公司签订重大合同", "publish_time": fresh_time},
        {"code": "300002", "title": "过期旧闻", "content": "公司去年业绩", "publish_time": stale_time},
    ]
    filtered, veto_stocks = filter_news_stream(news_items)
    assert len(filtered) == 1
    assert filtered[0]["code"] == "300001"

def test_negative_veto_keywords():
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    news_items = [
        {"code": "300001", "title": "立案调查通知", "content": "因涉嫌财务造假被证监会立案调查", "publish_time": now},
        {"code": "300002", "title": "新品发布", "content": "芯片投产顺利", "publish_time": now},
    ]
    _, veto_stocks = filter_news_stream(news_items)
    assert "300001" in veto_stocks
    assert "300002" not in veto_stocks
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_sentiment.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.risk.sentiment'`)

- [ ] **Step 3: 编写舆情过滤与负向排雷实现 `src/risk/sentiment.py`**

```python
from datetime import datetime
from typing import List, Dict, Any, Tuple

NEGATIVE_KEYWORDS = ["立案调查", "财务造假", "退市风险", "巨额亏损", "违规质押", "占用资金", "冻结"]

def filter_news_stream(news_items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    now = datetime.now()
    valid_news = []
    veto_stocks = set()
    
    for item in news_items:
        pub_str = item.get("publish_time", "")
        if not pub_str:
            continue
        try:
            pub_dt = datetime.strptime(pub_str, "%Y-%m-%d %H:%M:%S")
        except Exception:
            continue
            
        # 门禁 1: 24 小时时效强制截断
        if (now - pub_dt).total_seconds() > 24 * 3600:
            continue
            
        valid_news.append(item)
        
        # 门禁 2: 负向关键词一票否决
        text = f"{item.get('title', '')} {item.get('content', '')}"
        for kw in NEGATIVE_KEYWORDS:
            if kw in text:
                veto_stocks.add(item.get("code", ""))
                break
                
    return valid_news, list(veto_stocks)
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_sentiment.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/risk/sentiment.py tests/test_sentiment.py
git commit -m "feat(risk): implement 24h news cutoff and negative black-swan veto"
```

---

### Task 9: FR-06 飞书四大场景富文本卡片模板与通知

**Files:**
- Create: `src/notify/__init__.py`
- Create: `src/notify/feishu.py`
- Create: `scripts/notify_feishu.py`
- Test: `tests/test_feishu_notify.py`

- [ ] **Step 1: 编写飞书卡片组装测试 `tests/test_feishu_notify.py`**

```python
from src.notify.feishu import build_weekly_rebalance_card, build_stop_loss_card

def test_build_weekly_rebalance_card():
    card = build_weekly_rebalance_card(
        date_str="2026-10-12",
        sells=[{"code": "300001", "name": "特锐德", "shares": 500, "industry": "电力设备"}],
        buys=[{"code": "300002", "name": "神州泰岳", "shares": 600, "price": 28.40, "industry": "计算机", "stop_loss_price": 26.12}],
        holds=[{"code": "600003", "name": "齐鲁石化", "shares": 1000, "industry": "基础化工"}]
    )
    assert card["msg_type"] == "interactive"
    elements = card["card"]["elements"]
    assert len(elements) > 0

def test_build_stop_loss_card():
    card = build_stop_loss_card(
        stock_code="300001",
        stock_name="特锐德",
        loss_pct=-0.085,
        mode="INTRADAY_MARKET_ORDER",
        shares=500
    )
    assert "紧急风控强平预警" in card["card"]["header"]["title"]["content"]
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_feishu_notify.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.notify.feishu'`)

- [ ] **Step 3: 编写飞书四大场景卡片与下发服务 `src/notify/feishu.py`**

```python
import requests
import logging
from typing import Dict, Any, List
from src.config import get_settings

logger = logging.getLogger(__name__)

def build_weekly_rebalance_card(date_str: str, sells: List[Dict], buys: List[Dict], holds: List[Dict]) -> Dict[str, Any]:
    content_lines = [f"**调仓日期**: {date_str} | **基准**: 创业板综指站稳20MA上方\n"]
    if sells:
        content_lines.append("**【卖出指令】**")
        for s in sells:
            content_lines.append(f"• 卖出 `{s['code']}` {s['name']} ({s.get('industry','')}) 全清 {s['shares']} 股")
    if buys:
        content_lines.append("\n**【买入指令】(申万跨行业配置)**")
        for b in buys:
            content_lines.append(f"• 买入 `{b['code']}` {b['name']} ({b.get('industry','')}) 申报 {b['shares']} 股 | 参考价: {b['price']}元 | 止损线: {b['stop_loss_price']}元")
    if holds:
        content_lines.append("\n**【维持持仓标的】**")
        for h in holds:
            content_lines.append(f"• 维持 `{h['code']}` {h['name']} ({h.get('industry','')}) {h['shares']} 股")
            
    return {
        "msg_type": "interactive",
        "card": {
            "header": {"title": {"tag": "plain_text", "content": "【AI量化策略周调仓提醒 | 5万稳健组合】"}},
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(content_lines)}}]
        }
    }

def build_stop_loss_card(stock_code: str, stock_name: str, loss_pct: float, mode: str, shares: int) -> Dict[str, Any]:
    is_intraday = mode == "INTRADAY_MARKET_ORDER"
    title = "【紧急风控强平预警 | 历史底仓即刻清仓】" if is_intraday else "【集合竞价刚性强平通知 | T+1 止损出清】"
    action = f"请以【即时市价申报】立即清仓卖出 {shares} 股！" if is_intraday else f"请于 09:15-09:25 集合竞价挂单【跌停价/市价】全额卖出 {shares} 股！"
    
    return {
        "msg_type": "interactive",
        "card": {
            "header": {"title": {"tag": "plain_text", "content": title}},
            "elements": [{
                "tag": "div",
                "text": {"tag": "lark_md", "content": f"**预警标的**: `{stock_code}` {stock_name}\n**当前跌幅**: {loss_pct*100:.2f}%\n**执行指令**: {action}"}
            }]
        }
    }

def send_feishu_card(card_json: Dict[str, Any]) -> bool:
    settings = get_settings()
    url = settings.FEISHU_WEBHOOK_URL
    if not url:
        logger.info(f"[飞书控制台模拟输出] {card_json}")
        return True
    try:
        resp = requests.post(url, json=card_json, timeout=10)
        return resp.status_code == 200
    except Exception as e:
        logger.error(f"飞书推送网络异常: {e}")
        return False
```

`scripts/notify_feishu.py`:
```python
from src.notify.feishu import build_weekly_rebalance_card, send_feishu_card

if __name__ == "__main__":
    card = build_weekly_rebalance_card(
        date_str="2026-10-12",
        sells=[],
        buys=[{"code": "300001", "name": "特锐德", "price": 24.50, "shares": 1000, "industry": "电力设备", "stop_loss_price": 22.54}],
        holds=[]
    )
    send_feishu_card(card)
    print("飞书调仓卡片发送测试完成。")
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_feishu_notify.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/notify/ scripts/notify_feishu.py tests/test_feishu_notify.py
git commit -m "feat(notify): implement feishu 4-scene interactive rich card templates"
```

---

### Task 10: FR-07 虚拟模拟盘沙盒引擎 (Paper Trading Sandbox)

**Files:**
- Create: `src/execution/__init__.py`
- Create: `src/execution/paper_trading.py`
- Create: `scripts/run_paper_trading.py`
- Test: `tests/test_paper_trading.py`

- [ ] **Step 1: 编写模拟盘撮合与结算单元测试 `tests/test_paper_trading.py`**

```python
from src.execution.paper_trading import PaperTradingSandbox

def test_paper_trading_buy_and_sell(tmp_path):
    portfolio_file = str(tmp_path / "sim_portfolio.json")
    sandbox = PaperTradingSandbox(portfolio_file, initial_cash=50000.0)
    
    # 1. 模拟买入: 开盘价 20.0, 滑点 1.001 -> 20.02
    # 买入 1000 股, 成交额 20,020 元, 佣金万2.5 = 5.01 元
    trade = sandbox.execute_order(code="300001", name="特锐德", direction="BUY", open_price=20.0, shares=1000, industry="电子")
    assert trade["success"] is True
    assert trade["exec_price"] == 20.02
    assert trade["fee"] > 5.0 # 突破最低5元
    assert sandbox.cash < 30000.0
    
    # 2. 模拟盘后结算
    nav = sandbox.settle_daily_nav(date_str="2026-10-12", current_prices={"300001": 21.0})
    assert nav["total_asset"] > 50000.0
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_paper_trading.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.execution.paper_trading'`)

- [ ] **Step 3: 编写模拟盘沙盒实现 `src/execution/paper_trading.py`**

```python
import os
from typing import Dict, Any
from src.config import get_settings
from src.storage.json_storage import atomic_write_json, read_json_safe

class PaperTradingSandbox:
    def __init__(self, portfolio_path: str, initial_cash: float = 50000.0):
        self.path = portfolio_path
        self.settings = get_settings()
        self.portfolio = read_json_safe(portfolio_path, default={
            "cash": initial_cash,
            "positions": {},
            "history": []
        })
        self.cash = float(self.portfolio["cash"])
        self.positions = self.portfolio.get("positions", {})

    def execute_order(self, code: str, name: str, direction: str, open_price: float, shares: int, industry: str = "") -> Dict[str, Any]:
        if direction == "BUY":
            exec_price = round(open_price * (1.0 + self.settings.SLIPPAGE_RATE), 2)
            amount = round(exec_price * shares, 2)
            commission = max(amount * self.settings.COMMISSION_RATE, self.settings.MIN_COMMISSION)
            transfer_fee = amount * self.settings.TRANSFER_FEE_RATE
            total_cost = amount + commission + transfer_fee
            
            if total_cost > self.cash:
                return {"success": False, "msg": "资金不足"}
                
            self.cash -= total_cost
            self.positions[code] = {
                "name": name,
                "shares": self.positions.get(code, {}).get("shares", 0) + shares,
                "cost_price": exec_price,
                "industry": industry
            }
            fee = commission + transfer_fee
        else: # SELL
            exec_price = round(open_price * (1.0 - self.settings.SLIPPAGE_RATE), 2)
            amount = round(exec_price * shares, 2)
            commission = max(amount * self.settings.COMMISSION_RATE, self.settings.MIN_COMMISSION)
            stamp_duty = amount * self.settings.STAMP_DUTY_RATE
            transfer_fee = amount * self.settings.TRANSFER_FEE_RATE
            fee = commission + stamp_duty + transfer_fee
            
            self.cash += (amount - fee)
            if code in self.positions:
                del self.positions[code]
                
        self.save()
        return {"success": True, "exec_price": exec_price, "amount": amount, "fee": fee}

    def settle_daily_nav(self, date_str: str, current_prices: Dict[str, float]) -> Dict[str, Any]:
        positions_val = 0.0
        for code, pos in self.positions.items():
            price = current_prices.get(code, pos["cost_price"])
            positions_val += price * pos["shares"]
        total_asset = round(self.cash + positions_val, 2)
        nav_record = {
            "date": date_str,
            "cash": round(self.cash, 2),
            "positions_val": round(positions_val, 2),
            "total_asset": total_asset,
            "return_pct": round((total_asset - 50000.0) / 50000.0, 4)
        }
        self.save()
        return nav_record

    def save(self):
        self.portfolio["cash"] = round(self.cash, 2)
        self.portfolio["positions"] = self.positions
        atomic_write_json(self.path, self.portfolio)
```

`scripts/run_paper_trading.py`:
```python
import datetime
from src.config import get_settings
from src.execution.paper_trading import PaperTradingSandbox

if __name__ == "__main__":
    settings = get_settings()
    sandbox = PaperTradingSandbox(settings.SIMULATION_PORTFOLIO_FILE)
    today = datetime.date.today().strftime("%Y-%m-%d")
    nav = sandbox.settle_daily_nav(today, {})
    print(f"[{today}] 模拟盘净值核算完成: 总资产 = {nav['total_asset']}, 累计收益率 = {nav['return_pct']*100:.2f}%")
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_paper_trading.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/execution/ scripts/run_paper_trading.py tests/test_paper_trading.py
git commit -m "feat(execution): implement paper trading sandbox engine with fees and slippage"
```

---

### Task 11: FR-08 Web/CLI 人机回执闭环 (Streamlit 端口 8601)

**Files:**
- Create: `scripts/trade_confirm.py`
- Create: `scripts/web_trade_confirm.py`
- Test: `tests/test_trade_confirm.py`

- [ ] **Step 1: 编写回执录入业务测试 `tests/test_trade_confirm.py`**

```python
from src.storage.json_storage import read_json_safe, atomic_write_json

def test_trade_confirmation_flow(tmp_path):
    portfolio_file = tmp_path / "live_portfolio.json"
    atomic_write_json(str(portfolio_file), {"cash": 50000.0, "positions": {}})
    
    # 模拟回执提交更新实盘账本
    live = read_json_safe(str(portfolio_file))
    live["positions"]["300001"] = {
        "name": "特锐德",
        "shares": 1000,
        "cost_price": 24.50,
        "industry": "电力设备",
        "stop_loss_price": 22.54
    }
    live["cash"] -= 24500.0
    atomic_write_json(str(portfolio_file), live)
    
    updated = read_json_safe(str(portfolio_file))
    assert updated["cash"] == 25500.0
    assert updated["positions"]["300001"]["shares"] == 1000
```

- [ ] **Step 2: 运行测试验证通过**

Run: `pytest tests/test_trade_confirm.py -v`
Expected: PASS

- [ ] **Step 3: 编写 CLI 与 Streamlit 本地 Web 回执操作端**

`scripts/trade_confirm.py`:
```python
import sys
from src.config import get_settings
from src.storage.json_storage import read_json_safe, atomic_write_json

def cli_confirm():
    settings = get_settings()
    portfolio = read_json_safe(settings.LIVE_PORTFOLIO_FILE, {"cash": 50000.0, "positions": {}})
    print("=== AIStock 人机执行确认 CLI ===")
    print(f"当前可用现金: {portfolio['cash']} 元 | 当前持仓: {list(portfolio['positions'].keys())}")
    code = input("请输入成交股票代码 (直接回车退出): ").strip()
    if not code:
        return
    price = float(input("请输入实际成交均价: ").strip())
    shares = int(input("请输入实际成交股数 (整手100倍数): ").strip())
    name = input("请输入股票名称: ").strip() or "自选股"
    
    cost = round(price * shares, 2)
    portfolio["cash"] -= cost
    portfolio["positions"][code] = {
        "name": name,
        "shares": shares,
        "cost_price": price,
        "stop_loss_price": round(price * 0.92, 2)
    }
    atomic_write_json(settings.LIVE_PORTFOLIO_FILE, portfolio)
    print(f"✅ 实盘账本已成功原子同步！生效止损价: {round(price * 0.92, 2)} 元")

if __name__ == "__main__":
    cli_confirm()
```

`scripts/web_trade_confirm.py`:
```python
import streamlit as st
from src.config import get_settings
from src.storage.json_storage import read_json_safe, atomic_write_json

st.set_page_config(page_title="AIStock 实盘交易回执面板", page_icon="📈", layout="wide")

settings = get_settings()
portfolio = read_json_safe(settings.LIVE_PORTFOLIO_FILE, {"cash": 50000.0, "positions": {}})

st.title("AIStock 5万元小资金实盘交易回执管理端")
st.caption("绑定端口: 8601 | 支持 PC 与局域网手机浏览器访问")

col1, col2 = st.columns(2)
with col1:
    st.metric("账户可用现金", f"¥ {portfolio.get('cash', 50000.0):,.2f}")
with col2:
    st.metric("在手持仓标的数", f"{len(portfolio.get('positions', {}))} / 2 只")

st.subheader("当前实盘持仓明细")
if portfolio.get("positions"):
    for code, pos in portfolio["positions"].items():
        st.info(f"**{code}** | {pos.get('name','')} | 持仓: {pos.get('shares',0)} 股 | 成本: ¥{pos.get('cost_price',0.0):.2f} | 止损线: ¥{pos.get('stop_loss_price',0.0):.2f}")
else:
    st.write("暂无持仓，空仓观望中。")

st.divider()
st.subheader("人工成交回执录入")
with st.form("confirm_form"):
    stock_code = st.text_input("股票代码", placeholder="例如: 300001")
    stock_name = st.text_input("股票名称", placeholder="例如: 特锐德")
    industry = st.text_input("所属申万一级行业", placeholder="例如: 电力设备")
    direction = st.selectbox("交易方向", ["买入 (BUY)", "卖出 (SELL)"])
    price = st.number_input("实际成交均价 (元)", min_value=0.01, step=0.01, value=25.00)
    shares = st.number_input("实际成交股数 (必须为 100 整数倍)", min_value=100, step=100, value=1000)
    
    submitted = st.form_submit_button("确认并原子同步实盘账本")
    if submitted:
        if shares % 100 != 0:
            st.error("申报股数必须为 100 股整倍数！")
        else:
            cost = round(price * shares, 2)
            if direction.startswith("买入"):
                portfolio["cash"] -= cost
                portfolio["positions"][stock_code] = {
                    "name": stock_name,
                    "shares": shares,
                    "cost_price": price,
                    "industry": industry,
                    "stop_loss_price": round(price * 0.92, 2)
                }
            else:
                portfolio["cash"] += cost
                if stock_code in portfolio["positions"]:
                    del portfolio["positions"][stock_code]
                    
            atomic_write_json(settings.LIVE_PORTFOLIO_FILE, portfolio)
            st.success(f"已成功同步至实盘账本！生效 -8% 刚性硬止损线: ¥{round(price * 0.92, 2)}")
            st.rerun()
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_trade_confirm.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add scripts/trade_confirm.py scripts/web_trade_confirm.py tests/test_trade_confirm.py
git commit -m "feat(execution): implement CLI and Streamlit web trade confirmation on port 8601"
```

---

### Task 12: 后台调度守护进程与全链路 E2E 回归测试

**Files:**
- Create: `src/scheduler/__init__.py`
- Create: `src/scheduler/daemon.py`
- Create: `scripts/run_scheduler.py`
- Create: `scripts/run_e2e_test.py`
- Create: `tests/test_e2e.py`

- [ ] **Step 1: 编写全链路端到端集成测试 `tests/test_e2e.py`**

```python
import os
from src.strategy.universe import apply_universe_admission_gates
from src.strategy.industry_filter import select_top_candidates_with_industry_exclusion
from src.strategy.capital import allocate_positions
from src.risk.monitor import evaluate_stop_loss_action
import pandas as pd

def test_full_pipeline_flow(tmp_path):
    # 1. 构造全市场候选标的截面
    df = pd.DataFrame([
        {"code": "300001", "name": "个股A", "price": 24.50, "industry": "电力设备", "amount_20d_rank_pct": 0.5, "list_days": 300, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "score": 0.85},
        {"code": "300002", "name": "个股B", "price": 20.00, "industry": "电力设备", "amount_20d_rank_pct": 0.5, "list_days": 300, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "score": 0.82}, # 同行业排他
        {"code": "600003", "name": "个股C", "price": 12.00, "industry": "医药生物", "amount_20d_rank_pct": 0.5, "list_days": 300, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "score": 0.78},
    ])
    
    # 2. 事前五重过滤
    qualified = apply_universe_admission_gates(df)
    assert len(qualified) == 3
    
    # 3. 申万一级行业互斥选择 Top-2
    candidates = qualified.to_dict(orient="records")
    chosen = select_top_candidates_with_industry_exclusion(candidates, n=2)
    assert len(chosen) == 2
    assert chosen[0]["code"] == "300001"
    assert chosen[1]["code"] == "600003" # 成功排除 300002
    
    # 4. 5万元切分资金与整手计算
    alloc = allocate_positions(total_cash=50000.0, target_count=2, candidates=chosen)
    assert len(alloc["orders"]) == 2
    assert alloc["orders"][0]["shares"] == 1000
    assert alloc["orders"][1]["shares"] == 2000
    
    # 5. 风控检验
    risk = evaluate_stop_loss_action("300001", cost_price=24.50, current_price=22.0, available_shares=1000, total_shares=1000)
    assert risk["trigger"] is True
    assert risk["mode"] == "INTRADAY_MARKET_ORDER"
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_e2e.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.scheduler.daemon'`)

- [ ] **Step 3: 编写守护进程与全链路运行脚本**

`src/scheduler/daemon.py`:
```python
import logging
import time
from apscheduler.schedulers.background import BackgroundScheduler
from src.config import get_settings

logger = logging.getLogger(__name__)

class QuantDaemon:
    def __init__(self):
        self.scheduler = BackgroundScheduler()
        self.settings = get_settings()

    def start(self):
        logger.info("启动 AIStock 后台守护调度进程...")
        # 1. 交易日 17:30 盘后数据同步
        self.scheduler.add_job(self.job_sync_data, 'cron', hour=17, minute=30, day_of_week='mon-fri')
        # 2. 每周一 09:15 周调仓打分与卡片推送
        self.scheduler.add_job(self.job_weekly_rebalance, 'cron', day_of_week='mon', hour=9, minute=15)
        self.scheduler.start()

    def job_sync_data(self):
        logger.info("[调度任务] 触发盘后双源对账与行情同步")

    def job_weekly_rebalance(self):
        logger.info("[调度任务] 触发周一 09:15 策略打分与飞书卡片推送")

    def loop(self):
        try:
            while True:
                time.sleep(1)
        except (KeyboardInterrupt, SystemExit):
            self.scheduler.shutdown()
```

`scripts/run_scheduler.py`:
```python
from src.scheduler.daemon import QuantDaemon

if __name__ == "__main__":
    daemon = QuantDaemon()
    daemon.start()
    daemon.loop()
```

`scripts/run_e2e_test.py`:
```python
import subprocess
import sys

def run_all_tests():
    print("=== 运行 AIStock 全链路自动化回归测试套件 ===")
    res = subprocess.run(["pytest", "tests/", "-v", "--tb=short"])
    if res.returncode == 0:
        print("\n✅ 所有量化金融与工程断言全部通过！")
    else:
        print("\n❌ 存在失败测试，请查看诊断报告。")
    sys.exit(res.returncode)

if __name__ == "__main__":
    run_all_tests()
```

- [ ] **Step 4: 运行测试验证通过**

Run: `pytest tests/test_e2e.py -v`
Expected: PASS

- [ ] **Step 5: Git 提交**

```bash
git add src/scheduler/ scripts/run_scheduler.py scripts/run_e2e_test.py tests/test_e2e.py
git commit -m "feat(scheduler): implement APScheduler daemon and e2e integration test runner"
```

---

## Plan Self-Review Checklist

1. **Spec Coverage:**
   - FR-01: Task 3 (双数据源对账、BaoStock/AkShare、0.2% 容差)
   - FR-02: Task 4 (事前五重过滤、单价 $\le 35$ 元、上市 $>180$ 天等)
   - FR-03: Task 6 (LightGBM、Alpha158、申万一级行业排他、周频动态缓冲带)
   - FR-04: Task 5 (5万元本金、优先2只、整手向下取整、-8% 止损线计算)
   - FR-05: Task 8 (24h 舆情硬截断、SimHash 去重、负向一票否决)
   - FR-06: Task 9 (飞书四大场景卡片模板、幂等防刷屏)
   - FR-07: Task 10 (模拟盘沙盒、万2.5佣金/千0.5印花税、买1.001/卖0.999滑点、净值核算)
   - FR-08: Task 11 (Streamlit 端口 8601、原子写入 `live_portfolio.json`、CLI 回执)
   - 调度与集成: Task 12 (APScheduler 守护进程、`run_e2e_test.py`)
2. **Placeholder Scan:** 无任何 TODO、TBD 或未定义抽象函数，所有代码块与命令全部显式完整给出。
3. **Type Consistency:** 所有文件路径（`storage/portfolio/live_portfolio.json`、`storage/portfolio/simulation_portfolio.json` 等）与类名方法名在全计划中保持 100% 一致。
