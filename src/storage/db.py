import datetime
import os
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Callable, Generator


@contextmanager
def get_db_connection(db_path: str) -> Generator[sqlite3.Connection, None, None]:
    """
    获取开启 WAL 与 busy_timeout=5000 的 SQLite 连接上下文。
    """
    dir_name = os.path.dirname(db_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("BEGIN;")
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()


def run_write_tx(
    db_path: str,
    fn: Callable[[sqlite3.Connection], Any],
    max_retries: int = 3,
) -> Any:
    """
    使用 BEGIN IMMEDIATE 执行写事务，遇到 locked/busy 冲突时按指数退避重试。
    """
    dir_name = os.path.dirname(db_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    backoffs = (0.05, 0.15, 0.45)
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        conn = sqlite3.connect(db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("BEGIN IMMEDIATE;")
            res = fn(conn)
            conn.commit()
            return res
        except sqlite3.OperationalError as e:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            msg = str(e).lower()
            if ("locked" in msg or "busy" in msg) and attempt < max_retries:
                last_err = e
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                continue
            raise
        except Exception:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
    if last_err is not None:
        raise last_err


def _ensure_daily_nav_composite_unique(conn: sqlite3.Connection) -> None:
    """
    若已存在旧版仅 trade_date UNIQUE 的 daily_nav 表，安全迁移为 UNIQUE(trade_date, account_type)。
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='daily_nav';"
    ).fetchone()
    if row is None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS daily_nav (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_date TEXT NOT NULL,
                account_type TEXT NOT NULL,
                total_asset REAL NOT NULL,
                cash REAL NOT NULL,
                positions_value REAL NOT NULL,
                return_pct REAL NOT NULL,
                max_drawdown REAL NOT NULL,
                benchmark_return REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(trade_date, account_type)
            );
            """
        )
        return

    ddl = (row["sql"] or "").upper()
    if "UNIQUE(TRADE_DATE, ACCOUNT_TYPE)" in ddl or "UNIQUE (TRADE_DATE, ACCOUNT_TYPE)" in ddl:
        return

    conn.execute("ALTER TABLE daily_nav RENAME TO daily_nav_legacy;")
    conn.execute(
        """
        CREATE TABLE daily_nav (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_date TEXT NOT NULL,
            account_type TEXT NOT NULL,
            total_asset REAL NOT NULL,
            cash REAL NOT NULL,
            positions_value REAL NOT NULL,
            return_pct REAL NOT NULL,
            max_drawdown REAL NOT NULL,
            benchmark_return REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(trade_date, account_type)
        );
        """
    )
    conn.execute(
        """
        INSERT OR IGNORE INTO daily_nav (
            id, trade_date, account_type, total_asset, cash,
            positions_value, return_pct, max_drawdown, benchmark_return, created_at
        )
        SELECT id, trade_date, account_type, total_asset, cash,
               positions_value, return_pct, max_drawdown, benchmark_return, created_at
        FROM daily_nav_legacy;
        """
    )
    conn.execute("DROP TABLE daily_nav_legacy;")


def init_db(db_path: str) -> None:
    def _init(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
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
                dedup_hash TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(trade_records);").fetchall()}
        if "dedup_hash" not in cols:
            conn.execute("ALTER TABLE trade_records ADD COLUMN dedup_hash TEXT;")

        _ensure_daily_nav_composite_unique(conn)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS job_claims (
                occurrence TEXT NOT NULL,
                workload TEXT NOT NULL,
                claimed_at TEXT NOT NULL,
                PRIMARY KEY (occurrence, workload)
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS news_intel_fingerprint (
                fingerprint TEXT PRIMARY KEY,
                code TEXT,
                title TEXT,
                publish_time TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signal_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_date TEXT NOT NULL,
                code TEXT NOT NULL,
                name TEXT,
                score REAL,
                rank INTEGER,
                action TEXT,
                entry_price REAL,
                ret_t1 REAL,
                ret_t3 REAL,
                ret_t5 REAL,
                ret_t10 REAL,
                mae_t5 REAL,
                evaluated_at TEXT,
                UNIQUE(signal_date, code, action)
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notify_noise_state (
                dedup_key TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                updated_at REAL NOT NULL,
                last_sent_at REAL
            );
            """
        )

    run_write_tx(db_path, _init)


def try_claim_job(db_path: str, occurrence: str, workload: str) -> bool:
    """
    原子认领调度周期任务实例，防止多进程双开重复执行/推单。
    """
    init_db(db_path)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _claim(conn: sqlite3.Connection) -> bool:
        cur = conn.execute(
            "INSERT OR IGNORE INTO job_claims (occurrence, workload, claimed_at) VALUES (?, ?, ?);",
            (occurrence, workload, now_str),
        )
        return cur.rowcount == 1

    return bool(run_write_tx(db_path, _claim))
