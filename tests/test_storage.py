import os
import json
from src.storage.json_storage import atomic_write_json, read_json_safe
from src.storage.db import get_db_connection, init_db, run_write_tx, try_claim_job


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
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        # 验证 daily_nav 复合唯一键允许同一交易日同时记录 live 与 paper 账户净值
        for acct in ("live", "paper"):
            conn.execute(
                """
                INSERT INTO daily_nav (trade_date, account_type, total_asset, cash, positions_value, return_pct, max_drawdown, benchmark_return)
                VALUES (?, ?, 50000.0, 50000.0, 0.0, 0.0, 0.0, 0.0);
                """,
                ("2026-10-14", acct),
            )
        cnt = conn.execute("SELECT COUNT(*) FROM daily_nav WHERE trade_date='2026-10-14';").fetchone()[0]
        assert cnt == 2


def test_try_claim_job_idempotency(tmp_path):
    db_file = str(tmp_path / "claims.db")
    assert try_claim_job(db_file, "2026-10-14", "weekly_decision") is True
    assert try_claim_job(db_file, "2026-10-14", "weekly_decision") is False
    assert try_claim_job(db_file, "2026-10-15", "weekly_decision") is True

