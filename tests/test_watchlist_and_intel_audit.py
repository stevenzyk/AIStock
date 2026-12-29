from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.config import get_settings
from src.execution.watchlist import (
    load_watchlist,
    refresh_watchlist_prices,
    remove_watchlist_item,
    update_watchlist_risk_notes,
    upsert_watchlist_item,
)
from src.risk.intelligence_audit import (
    evaluate_news_item_audit_detail,
    load_intelligence_audit,
    record_intelligence_audit_run,
)
from src.storage.json_storage import atomic_write_json, read_json_safe


def _patch_settings_dirs(monkeypatch, tmp_path: Path):
    settings = get_settings()
    storage_dir = tmp_path / "storage"
    data_dir = tmp_path / "data"
    portfolio_dir = storage_dir / "portfolio"
    models_dir = storage_dir / "models"
    logs_dir = storage_dir / "logs"
    finance_dir = data_dir / "finance_parquet"
    for p in (storage_dir, data_dir, portfolio_dir, models_dir, logs_dir, finance_dir):
        p.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setattr(settings, "_env_signature", None)
    monkeypatch.setattr(settings, "STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(settings, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(settings, "PORTFOLIO_DIR", str(portfolio_dir))
    monkeypatch.setattr(settings, "MODELS_DIR", str(models_dir))
    monkeypatch.setattr(settings, "LOGS_DIR", str(logs_dir))
    monkeypatch.setattr(settings, "LOG_DIR", str(logs_dir))
    monkeypatch.setattr(settings, "FINANCE_DIR", str(finance_dir))
    monkeypatch.setattr(settings, "LIVE_PORTFOLIO_FILE", str(portfolio_dir / "live_portfolio.json"))
    monkeypatch.setattr(settings, "SIMULATION_PORTFOLIO_FILE", str(portfolio_dir / "simulation_portfolio.json"))
    monkeypatch.setattr(settings, "PENDING_ORDERS_FILE", str(portfolio_dir / "pending_orders.json"))
    monkeypatch.setattr(settings, "COOLDOWN_LOCKS_FILE", str(portfolio_dir / "cooldown_locks.json"))
    monkeypatch.setattr(settings, "EOD_EXIT_PLAN_FILE", str(portfolio_dir / "eod_exit_plan.json"))
    monkeypatch.setattr(settings, "MARKET_LIGHT_HISTORY_FILE", str(portfolio_dir / "market_light_history.json"))
    monkeypatch.setattr(settings, "MIDWEEK_FILLIN_PLAN_FILE", str(portfolio_dir / "midweek_fillin_plan.json"))
    monkeypatch.setattr(settings, "WATCHLIST_FILE", str(portfolio_dir / "watchlist.json"))
    monkeypatch.setattr(settings, "INTELLIGENCE_AUDIT_FILE", str(portfolio_dir / "intelligence_audit.json"))
    monkeypatch.setattr(settings, "DB_FILE", str(storage_dir / "portfolio.db"))
    monkeypatch.setattr(settings, "FEISHU_WEBHOOK_URL", "")
    return settings


def test_watchlist_crud_and_isolation(monkeypatch, tmp_path):
    settings = _patch_settings_dirs(monkeypatch, tmp_path)
    atomic_write_json(settings.LIVE_PORTFOLIO_FILE, {
        "cash": 33287.90,
        "total_equity": 38189.90,
        "positions": {"600685": {"name": "中船防务", "shares": 200, "total_shares": 200, "cost_price": 23.65, "current_price": 24.51}},
    })
    live_before = read_json_safe(settings.LIVE_PORTFOLIO_FILE, {})

    it_manual = upsert_watchlist_item(
        "300450",
        name="先导智能",
        industry="电力设备",
        source="MANUAL",
        watch_price=27.10,
        current_price=29.81,
        added_date="2026-12-09",
        note="观察锂电设备",
        settings=settings,
    )
    assert it_manual["source"] == "MANUAL"
    assert it_manual["added_date"] == "2026-12-09"
    assert it_manual["change_pct"] == 10.0

    # 二次更新保留原 added_date 与 watch_price
    it_manual2 = upsert_watchlist_item("300450", note="更新备注", settings=settings)
    assert it_manual2["added_date"] == "2026-12-09"
    assert it_manual2["watch_price"] == 27.10
    assert it_manual2["note"] == "更新备注"

    it_ai = upsert_watchlist_item(
        "000028",
        name="国药一致",
        industry="医药生物",
        source="AI_RECOMMENDED",
        watch_price=21.0,
        ai_score=0.0091,
        ai_rank=2,
        settings=settings,
    )
    assert it_ai["source"] == "AI_RECOMMENDED"
    assert it_ai["ai_rank"] == 2

    ref = refresh_watchlist_prices(
        settings=settings,
        quote_fetcher=lambda codes, timeout=4.0: {
            "300450": {"price": 30.00, "source": "TENCENT_LIVE"},
            "000028": {"price": 22.05, "source": "TENCENT_LIVE"},
        },
    )
    assert ref["updated"] == 2
    wl = load_watchlist(settings)
    assert wl["items"]["300450"]["current_price"] == 30.0
    assert wl["items"]["000028"]["change_pct"] == 5.0

    touched = update_watchlist_risk_notes(
        {"300450": {"risk_override": "DOWNGRADE_WATCH", "risk_reason": "公告/舆情Tier-2(股东减持)"}},
        settings=settings,
    )
    assert touched == 1
    assert load_watchlist(settings)["items"]["300450"]["latest_risk_override"] == "DOWNGRADE_WATCH"

    assert remove_watchlist_item("000028", settings=settings) is True
    assert remove_watchlist_item("999999", settings=settings) is False
    assert list(load_watchlist(settings)["items"].keys()) == ["300450"]

    # 确保全程未触碰实盘账本
    assert read_json_safe(settings.LIVE_PORTFOLIO_FILE, {}) == live_before


def test_evaluate_news_item_audit_detail_five_states():
    now_dt = datetime.datetime(2026, 12, 21, 14, 0, 0)
    recent_ts = "2026-12-21 10:00:00"
    stale_ts = "2026-12-18 10:00:00"

    r_veto = evaluate_news_item_audit_detail(
        {"title": "关于收到证监会立案调查通知书的公告", "publish_time": recent_ts}, now_dt=now_dt
    )
    assert r_veto["verdict"] == "VETO_BUY"
    assert r_veto["matched_keyword"] == "立案调查"
    assert r_veto["in_24h"] is True

    r_down = evaluate_news_item_audit_detail(
        {"title": "大股东拟减持不超过2%股份公告", "publish_time": recent_ts}, now_dt=now_dt
    )
    assert r_down["verdict"] == "DOWNGRADE_WATCH"
    assert r_down["matched_keyword"] == "拟减持"

    r_exempt = evaluate_news_item_audit_detail(
        {"title": "澄清公告：公司不涉及立案调查事项", "publish_time": recent_ts}, now_dt=now_dt
    )
    assert r_exempt["verdict"] == "NEGATION_EXEMPT"
    assert r_exempt["matched_keyword"] == "立案调查"

    r_stale = evaluate_news_item_audit_detail(
        {"title": "关于收到证监会立案调查通知书的公告", "publish_time": stale_ts}, now_dt=now_dt
    )
    assert r_stale["verdict"] == "STALE_SKIPPED"
    assert r_stale["in_24h"] is False

    r_pass = evaluate_news_item_audit_detail(
        {"title": "关于召开2026年临时股东大会的通知", "publish_time": recent_ts}, now_dt=now_dt
    )
    assert r_pass["verdict"] == "PASS"
    assert r_pass["in_24h"] is True


def test_record_intelligence_audit_run_retention_and_flashes(monkeypatch, tmp_path):
    settings = _patch_settings_dirs(monkeypatch, tmp_path)
    base_now = datetime.datetime(2026, 12, 21, 14, 0, 0)

    # 先写入一条过期批次（10天前）
    record_intelligence_audit_run(
        run_type="EOD_HEALTH",
        target_stocks=[{"code": "600685", "name": "中船防务"}],
        news_evidence={"status": "EMPTY", "items": [], "errors": [], "sources_used": ["cninfo.com.cn"], "market_flashes": []},
        settings=settings,
        now_dt=base_now - datetime.timedelta(days=10),
    )
    # 写入最新批次
    run = record_intelligence_audit_run(
        run_type="MANUAL_CHECK",
        target_stocks=[{"code": "600685", "name": "中船防务"}],
        news_evidence={
            "status": "AVAILABLE",
            "sources_used": ["cninfo.com.cn", "eastmoney.com"],
            "errors": [],
            "items": [
                {
                    "code": "600685",
                    "title": "关于召开临时股东大会的通知",
                    "publish_time": "2026-12-21 11:00:00",
                    "source": "cninfo.com.cn",
                    "url": "http://www.cninfo.com.cn/example",
                }
            ],
            "market_flashes": [
                {
                    "title": "工信部发布造船业高质量发展通知，涉及中船防务等企业",
                    "publish_time": "2026-12-21 13:30:00",
                    "source": "eastmoney.com",
                    "url": "https://finance.eastmoney.com/a/123.html",
                    "matched_codes": ["600685"],
                }
            ],
        },
        stock_roles={"600685": "实盘"},
        settings=settings,
        now_dt=base_now,
        retention_days=7,
    )
    assert run["stats"]["target_count"] == 1
    assert run["stats"]["market_flash_count"] == 1
    store = load_intelligence_audit(settings)
    assert len(store["runs"]) == 1
    assert store["runs"][0]["run_type"] == "MANUAL_CHECK"
    assert store["runs"][0]["stock_summaries"][0]["role"] == "实盘"


def test_daemon_eod_isolates_watchlist_from_exit_plan_and_records_audit(monkeypatch, tmp_path):
    settings = _patch_settings_dirs(monkeypatch, tmp_path)
    atomic_write_json(settings.LIVE_PORTFOLIO_FILE, {
        "cash": 33287.90,
        "total_equity": 38189.90,
        "positions": {
            "600685": {
                "name": "中船防务",
                "stock_name": "中船防务",
                "industry": "国防军工",
                "shares": 200,
                "total_shares": 200,
                "cost_price": 23.65,
                "current_price": 24.51,
            }
        },
    })
    upsert_watchlist_item("300450", name="先导智能", industry="电力设备", watch_price=27.10, settings=settings)

    today_str = datetime.date.today().strftime("%Y-%m-%d")
    now_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fake_cb = {
        "date": today_str,
        "status": "NORMAL",
        "max_position_limit": 1.0,
        "freeze_buying": False,
        "description": "正常多头",
        "market_light": {"light": "GREEN", "score": 72.0, "target_positions": 2, "max_position_limit": 1.0, "freeze_buying": False},
    }
    fake_ev = {
        "status": "AVAILABLE",
        "sources_used": ["cninfo.com.cn"],
        "errors": [],
        "market_flashes": [],
        "items": [
            {
                "code": "600685",
                "title": "关于中船防务日常经营公告",
                "publish_time": now_ts,
                "source": "cninfo.com.cn",
                "url": "http://www.cninfo.com.cn/600685",
            },
            {
                "code": "300450",
                "title": "先导智能收到证监会立案调查通知书",
                "publish_time": now_ts,
                "source": "cninfo.com.cn",
                "url": "http://www.cninfo.com.cn/300450",
            },
        ],
    }

    from src.scheduler.daemon import QuantDaemon
    from src.scheduler.task_tracker import TaskExecutionTracker
    d = QuantDaemon()
    d.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    d.settings = settings

    with (
        patch("src.risk.circuit_breaker.update_circuit_breaker_status", return_value=fake_cb),
        patch("src.risk.intelligence_client.fetch_stock_intelligence_bundle", return_value=fake_ev),
        patch("src.execution.watchlist.refresh_watchlist_prices", return_value={"updated": 0, "failed": 0, "errors": []}),
        patch("src.scheduler.daemon.notify_task_finished"),
        patch("src.notify.feishu.send_feishu_card", return_value=True),
    ):
        d.job_circuit_breaker_check(only_trading_day=False, claim_slot=False)

    exit_plan = read_json_safe(settings.EOD_EXIT_PLAN_FILE, {})
    assert exit_plan.get("exits") == [], "观察股即使命中利空也绝不能写入实盘 eod_exit_plan.json"

    wl = load_watchlist(settings)
    assert wl["items"]["300450"]["latest_risk_override"] == "VETO_BUY"

    audit = load_intelligence_audit(settings)
    assert len(audit["runs"]) == 1
    roles = {s["code"]: s["role"] for s in audit["runs"][0]["stock_summaries"]}
    assert roles == {"600685": "实盘", "300450": "观察"}


def test_web_console_renders_watchlist_and_intel_audit_tab(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    settings = _patch_settings_dirs(monkeypatch, tmp_path)
    atomic_write_json(settings.LIVE_PORTFOLIO_FILE, {
        "cash": 33287.90,
        "total_equity": 38189.90,
        "positions": {
            "600685": {
                "name": "中船防务",
                "industry": "国防军工",
                "shares": 200,
                "total_shares": 200,
                "available_shares": 200,
                "cost_price": 23.65,
                "current_price": 24.51,
                "stop_loss_price": 21.76,
            }
        },
    })
    upsert_watchlist_item("300450", name="先导智能", industry="电力设备", source="MANUAL", watch_price=27.10, current_price=29.98, settings=settings)
    record_intelligence_audit_run(
        run_type="MANUAL_CHECK",
        target_stocks=[{"code": "600685", "name": "中船防务"}, {"code": "300450", "name": "先导智能"}],
        news_evidence={
            "status": "AVAILABLE",
            "sources_used": ["cninfo.com.cn", "eastmoney.com"],
            "errors": [],
            "items": [
                {
                    "code": "600685",
                    "title": "关于中船防务常规公告",
                    "publish_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "source": "cninfo.com.cn",
                    "url": "http://www.cninfo.com.cn/600685",
                }
            ],
            "market_flashes": [],
        },
        stock_roles={"600685": "实盘", "300450": "观察"},
        settings=settings,
    )

    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "src" / "web" / "app.py"), default_timeout=15)
    at.session_state["authenticated"] = True
    at.session_state["current_user"] = "admin"
    at.run()
    assert len(at.exception) == 0, f"AppTest exceptions: {at.exception}"
    assert len(at.tabs) == 7
