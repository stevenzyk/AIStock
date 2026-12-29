from __future__ import annotations

import datetime
import os
import sqlite3

from src.notify.feishu import build_eod_holding_health_card, build_periodic_digest_card
from src.notify.periodic_reports import build_period_report_data, record_live_daily_nav
from src.scheduler.daemon import QuantDaemon
from src.scheduler.task_tracker import TaskExecutionTracker
from src.storage.db import init_db, run_write_tx
from src.storage.json_storage import atomic_write_json
from src.utils import market_time


def _make_isolated_daemon(monkeypatch, tmp_path):
    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    s = daemon.settings
    portfolio_dir = tmp_path / "portfolio"
    data_dir = tmp_path / "data"
    os.makedirs(portfolio_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    monkeypatch.setattr(s, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(s, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(s, "PORTFOLIO_DIR", str(portfolio_dir))
    monkeypatch.setattr(s, "LIVE_PORTFOLIO_FILE", str(portfolio_dir / "live_portfolio.json"))
    monkeypatch.setattr(s, "PENDING_ORDERS_FILE", str(portfolio_dir / "pending_orders.json"))
    monkeypatch.setattr(s, "WATCHLIST_FILE", str(portfolio_dir / "watchlist.json"))
    monkeypatch.setattr(s, "INTELLIGENCE_AUDIT_FILE", str(portfolio_dir / "intelligence_audit.json"))
    monkeypatch.setattr(s, "EOD_EXIT_PLAN_FILE", str(portfolio_dir / "eod_exit_plan.json"))
    monkeypatch.setattr(s, "MARKET_LIGHT_HISTORY_FILE", str(portfolio_dir / "market_light_history.json"))
    monkeypatch.setattr(s, "MIDWEEK_FILLIN_PLAN_FILE", str(portfolio_dir / "midweek_fillin_plan.json"))
    monkeypatch.setattr(s, "COOLDOWN_LOCKS_FILE", str(portfolio_dir / "cooldown_locks.json"))
    monkeypatch.setattr(s, "DB_FILE", str(tmp_path / "portfolio.db"))
    monkeypatch.setattr(s, "reload_from_env", lambda force=False: False)
    return daemon


def test_last_trading_day_helpers():
    # 2026-12-30 (Wed) 不是月末也不是年末
    assert market_time.is_last_trading_day_of_month(datetime.date(2026, 12, 30)) is False
    assert market_time.is_last_trading_day_of_year(datetime.date(2026, 12, 30)) is False
    # 2026-12-31 (Thu) 既是月末也是年末（2027-01-01 元旦休市）
    assert market_time.is_last_trading_day_of_month(datetime.date(2026, 12, 31)) is True
    assert market_time.is_last_trading_day_of_year(datetime.date(2026, 12, 31)) is True
    # 2026-11-30 (Mon) 是月末但不是年末
    assert market_time.is_last_trading_day_of_month(datetime.date(2026, 11, 30)) is True
    assert market_time.is_last_trading_day_of_year(datetime.date(2026, 11, 30)) is False
    # 周末恒 False
    assert market_time.is_last_trading_day_of_month(datetime.date(2026, 10, 31)) is False
    assert market_time.is_last_trading_day_of_year(datetime.date(2026, 10, 31)) is False


def test_record_live_daily_nav_idempotent_and_drawdown(tmp_path):
    db_path = str(tmp_path / "nav.db")
    r1 = record_live_daily_nav(
        db_path,
        "2026-12-28",
        {"cash": 30000.0, "positions": {"600685": {"total_shares": 400, "current_price": 25.0}}},
        benchmark_return=-0.5,
    )
    assert r1["total_asset"] == 40000.0
    assert r1["position_ratio_pct"] == 25.0
    assert r1["prev_asset"] is None
    assert r1["day_pnl"] == 0.0
    assert r1["max_drawdown_pct"] == 0.0

    # 次日上涨到 42000 (+5%)
    r2 = record_live_daily_nav(
        db_path,
        "2026-12-29",
        {"cash": 30000.0, "positions": {"600685": {"total_shares": 400, "current_price": 30.0}}},
        benchmark_return=1.0,
    )
    assert r2["total_asset"] == 42000.0
    assert r2["day_pnl"] == 2000.0
    assert r2["day_return_pct"] == 5.0
    assert r2["max_drawdown_pct"] == 0.0

    # 同日重复写入幂等更新且回撤从峰值 42000 计算
    r3 = record_live_daily_nav(
        db_path,
        "2026-12-30",
        {"cash": 30000.0, "positions": {"600685": {"total_shares": 400, "current_price": 24.75}}},
        benchmark_return=-1.2,
    )
    assert r3["total_asset"] == 39900.0
    assert r3["max_drawdown_pct"] == round(((39900.0 - 42000.0) / 42000.0) * 100.0, 2)

    r3_dup = record_live_daily_nav(
        db_path,
        "2026-12-30",
        {"cash": 30000.0, "positions": {"600685": {"total_shares": 400, "current_price": 24.75}}},
        benchmark_return=-1.0,
    )
    assert r3_dup["total_asset"] == 39900.0
    conn = sqlite3.connect(db_path)
    cnt = conn.execute("SELECT COUNT(*) FROM daily_nav WHERE account_type='LIVE'").fetchone()[0]
    conn.close()
    assert cnt == 3


def test_build_period_report_data_empty_and_populated(monkeypatch, tmp_path):
    daemon = _make_isolated_daemon(monkeypatch, tmp_path)
    s = daemon.settings
    atomic_write_json(s.LIVE_PORTFOLIO_FILE, {"cash": 38000.0, "positions": {}})

    # 空 daily_nav 时不造数，仅展示当前资产
    empty_rep = build_period_report_data("MONTHLY", as_of_date="2026-12-29", settings=s)
    assert empty_rep["nav"]["nav_days"] == 0
    assert empty_rep["nav"]["end_asset"] == 38000.0
    assert empty_rep["nav"]["period_return_pct"] is None
    empty_card = build_periodic_digest_card(empty_rep)
    assert "尚未积累该周期数据" in empty_card["card"]["elements"][0]["text"]["content"]

    # 填充真实 NAV、成交、信号归因、灯态、哨兵、观察池
    record_live_daily_nav(s.DB_FILE, "2026-11-30", {"cash": 40000.0, "positions": {}}, benchmark_return=0.2)
    record_live_daily_nav(s.DB_FILE, "2026-12-28", {"cash": 42000.0, "positions": {}}, benchmark_return=1.0)
    record_live_daily_nav(s.DB_FILE, "2026-12-29", {"cash": 41000.0, "positions": {}}, benchmark_return=-0.5)

    init_db(s.DB_FILE)

    def _seed(conn):
        conn.execute(
            """
            INSERT INTO trade_records (trade_date, stock_code, stock_name, industry, direction, price, shares, amount, fee, account_type, status, dedup_hash, created_at)
            VALUES ('2026-12-25', '600685', '中船防务', '国防军工', 'BUY', 22.97, 200, 4594.0, 5.37, 'LIVE', '全部成交', 'h1', '2026-12-25 10:00:00')
            """
        )
        conn.execute(
            """
            INSERT INTO signal_outcomes (signal_date, code, name, score, rank, action, entry_price, ret_t5, ret_t10, mae_t5, evaluated_at)
            VALUES
                ('2026-12-28', '000612', '焦作万方', 0.08, 1, 'BUY', 10.0, 0.05, 0.08, -0.02, '2026-12-29 18:02:00'),
                ('2026-12-28', '300302', '同有科技', 0.07, 2, 'FREEZE_SHADOW', 20.0, -0.03, NULL, -0.05, '2026-12-29 18:02:00')
            """
        )

    run_write_tx(s.DB_FILE, _seed)
    atomic_write_json(s.MARKET_LIGHT_HISTORY_FILE, [
        {"date": "2026-12-28", "light": "RED", "score": 22.0},
        {"date": "2026-12-29", "light": "YELLOW", "score": 50.0},
    ])
    atomic_write_json(os.path.join(s.PORTFOLIO_DIR, "model_health.json"), {
        "status": "watch",
        "status_label": "🟡 观察预警 (WATCH)",
        "mean_rank_ic": 0.0209,
        "model_trained_date": "2026-12-22",
        "advice": "关注下周表现",
    })
    atomic_write_json(s.WATCHLIST_FILE, {
        "items": {
            "300450": {"code": "300450", "name": "先导智能", "grade": "C", "midterm_score": 87.0, "ideal_buy": 28.5}
        }
    })

    ann = build_period_report_data("ANNUAL", as_of_date="2026-12-29", settings=s)
    assert ann["nav"]["nav_days"] == 3
    assert ann["nav"]["period_return_pct"] == 2.5  # (41000 - 40000) / 40000
    assert ann["trades"]["trade_count"] == 1
    assert ann["trades"]["small_order_count"] == 1
    assert ann["market_light_stats"] == {"green_days": 0, "yellow_days": 1, "red_days": 1, "total_light_days": 2}
    assert ann["signals"]["live"]["win_rate_t5"] == 100.0
    assert ann["signals"]["shadow"]["win_rate_t5"] == 0.0
    assert len(ann["monthly_breakdown"]) == 2

    ann_card = build_periodic_digest_card(ann)
    body = ann_card["card"]["elements"][0]["text"]["content"]
    assert "年度投资与风控总评" in ann_card["card"]["header"]["title"]["content"]
    assert "按月收益分布" in body
    assert "实盘信号 (BUY)" in body
    assert "红灯影子 (SHADOW)" in body

    wk_card = build_periodic_digest_card(build_period_report_data("WEEKLY", as_of_date="2026-12-29", settings=s))
    assert "每周投资复盘周报" in wk_card["card"]["header"]["title"]["content"]
    assert "先导智能" in wk_card["card"]["elements"][0]["text"]["content"]

    eod_empty = build_eod_holding_health_card(
        date_str="2026-12-29",
        market_light="RED",
        items=[],
        account_summary={"total_asset": 38000.0, "cash": 38000.0, "position_ratio_pct": 0.0, "prev_asset": 37900.0, "day_pnl": 100.0, "day_return_pct": 0.26},
        watchlist_items={"300450": {"code": "300450", "name": "先导智能", "grade": "C", "midterm_score": 87.0, "ideal_buy": 28.5}},
        outcome_summary="更新 2 条 (T+5胜率 50.0%)",
        fillin_summary="红灯禁买不补位",
    )
    eod_body = eod_empty["card"]["elements"][0]["text"]["content"]
    assert "当前空仓防守" in eod_body
    assert "总资产 ¥38,000.00" in eod_body
    assert "先导智能" in eod_body
    assert "信号归因" in eod_body


def test_daemon_registers_and_dispatches_periodic_reports(monkeypatch, tmp_path):
    daemon = _make_isolated_daemon(monkeypatch, tmp_path)
    s = daemon.settings
    atomic_write_json(s.LIVE_PORTFOLIO_FILE, {"cash": 50000.0, "positions": {}})

    # 1. 注册定时任务检查
    added_jobs = {}
    monkeypatch.setattr(daemon.scheduler, "add_job", lambda func, trigger, **kw: added_jobs.setdefault(kw["id"], kw))
    monkeypatch.setattr(daemon.scheduler, "start", lambda: None)
    daemon.start()
    assert added_jobs["weekly_report"]["day_of_week"] == "sun"
    assert added_jobs["weekly_report"]["hour"] == 20
    assert added_jobs["weekly_report"]["minute"] == 5
    assert added_jobs["weekly_report"]["kwargs"]["claim_slot"] is True
    assert added_jobs["periodic_close_reports"]["hour"] == 18
    assert added_jobs["periodic_close_reports"]["minute"] == 8
    assert added_jobs["periodic_close_reports"]["kwargs"]["claim_slot"] is True

    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append((card, kw)) or True)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)

    # 2. 18:02 即使空仓也落库 daily_nav 并推送每日收市日报
    monkeypatch.setattr(
        "src.risk.circuit_breaker.update_circuit_breaker_status",
        lambda: {
            "date": "2026-12-29",
            "status": "FULL_MELT",
            "freeze_buying": True,
            "max_position_limit": 0.0,
            "market_light": {"light": "RED", "score": 25.0},
            "sh_index": {"code": "000001.SH", "close": 3550.0, "ma20": 3610.0, "change_pct": -0.2, "is_melted": True},
        },
    )
    daemon.job_circuit_breaker_check()
    conn = sqlite3.connect(s.DB_FILE)
    nav_cnt = conn.execute("SELECT COUNT(*) FROM daily_nav WHERE trade_date='2026-12-29'").fetchone()[0]
    conn.close()
    assert nav_cnt == 1
    assert len(sent_cards) == 1
    assert "当前空仓防守" in sent_cards[0][0]["card"]["elements"][0]["text"]["content"]

    # 3. 周报推送
    sent_cards.clear()
    daemon.job_weekly_report()
    assert len(sent_cards) == 1
    assert "每周投资复盘周报" in sent_cards[0][0]["card"]["header"]["title"]["content"]

    # 4. 非月末/年末 (2026-12-29) 跳过；2026-12-31 同时发月报 + 年报
    sent_cards.clear()

    class _FakeDateNonEnd(datetime.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 29)

    monkeypatch.setattr("src.scheduler.daemon.datetime.date", _FakeDateNonEnd)
    res_skip = daemon.job_periodic_close_reports(only_trading_day=True)
    assert "跳过" in res_skip[0]
    assert sent_cards == []

    class _FakeDateYearEnd(datetime.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 31)

    monkeypatch.setattr("src.scheduler.daemon.datetime.date", _FakeDateYearEnd)
    daemon.job_periodic_close_reports(only_trading_day=True)
    assert len(sent_cards) == 2
    titles = [c[0]["card"]["header"]["title"]["content"] for c in sent_cards]
    assert any("月度账户与策略总结 (2026-12)" in t for t in titles)
    assert any("年度投资与风控总评 (2026)" in t for t in titles)
