from __future__ import annotations

import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.config import get_settings
from src.execution.watchlist import load_watchlist, update_watchlist_ratings, upsert_watchlist_item
from src.notify.feishu import build_watchlist_opportunity_card
from src.risk.watchlist_advisor import evaluate_watchlist_ratings
from src.storage.json_storage import atomic_write_json, read_json_safe


def _patch_dirs(monkeypatch, tmp_path: Path):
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
    monkeypatch.setattr(settings, "WATCHLIST_ALERT_ENABLED", True)
    monkeypatch.setattr(settings, "WATCHLIST_GRADE_A_TOP_PCT", 0.10)
    return settings


def _make_hist(code: str, closes: list[float], *, close_strong: bool = True) -> pd.DataFrame:
    dates = pd.date_range("2026-10-01", periods=len(closes))
    rows = []
    for d, cl in zip(dates, closes):
        hi = cl * 1.015
        lo = cl * 0.985
        # close_strong=True -> CMF20 明显为正 (收盘靠近日内高位)
        eff_cl = cl if close_strong else lo + (hi - lo) * 0.2
        rows.append({
            "code": code,
            "date": d.strftime("%Y-%m-%d"),
            "open": cl * 0.99,
            "high": hi,
            "low": lo,
            "close": eff_cl,
            "volume": 500000.0,
            "turn": 2.5,
        })
    return pd.DataFrame(rows)


def _base_candidate(code: str, rank: int, price: float, **overrides):
    row = {
        "code": code,
        "name": f"测试_{code}",
        "industry": "电力设备",
        "rank": rank,
        "score": 0.012,
        "price": price,
        "roe_ttm": "16.5%",
        "np_growth": "+22.0%",
        "amount_20d_rank_pct": 0.30,
        "list_days": 500,
        "amplitude_5d_rank_pct": 0.40,
        "debt_to_assets": 0.40,
        "goodwill_to_net_assets": 0.05,
        "cashflow_to_assets": 0.06,
        "is_consecutive_loss": False,
        "risk_override": "PASS",
        "strategy_tags": "🟢 多头趋势",
    }
    row.update(overrides)
    return row


def test_dual_track_grades_a_b_c_d_and_whitehorse_not_vetoed_by_5d_rank(monkeypatch, tmp_path):
    settings = _patch_dirs(monkeypatch, tmp_path)
    up_closes = [20.0 + i * 0.05 for i in range(35)]      # 稳步站稳MA20、多头排列、斜率向上
    high_px_closes = [40.0 + i * 0.10 for i in range(35)] # > 30元但趋势与质地优秀
    down_closes = [25.0 - i * 0.15 for i in range(35)]    # 跌破MA20
    hot_closes = [20.0] * 30 + [20.5, 21.0, 21.8, 22.8, 24.5]  # bias_ma5 > 5%

    hist = pd.concat([
        _make_hist("300450", high_px_closes, close_strong=True),
        _make_hist("600690", up_closes, close_strong=True),
        _make_hist("002241", down_closes, close_strong=False),
        _make_hist("000028", up_closes, close_strong=True),
        _make_hist("300500", hot_closes, close_strong=True),
        _make_hist("600111", up_closes, close_strong=True),
    ], ignore_index=True)

    wl_items = {
        "300450": {"code": "300450", "name": "先导智能", "industry": "电力设备", "source": "MANUAL", "current_price": high_px_closes[-1]},
        "600690": {"code": "600690", "name": "海尔智家", "industry": "家用电器", "source": "MANUAL", "current_price": up_closes[-1]},
        "002241": {"code": "002241", "name": "歌尔股份", "industry": "电子", "source": "MANUAL", "current_price": down_closes[-1]},
        "000028": {"code": "000028", "name": "国药一致", "industry": "医药生物", "source": "AI_RECOMMENDED", "current_price": up_closes[-1]},
        "300500": {"code": "300500", "name": "启迪设计", "industry": "建筑装饰", "source": "MANUAL", "current_price": hot_closes[-1]},
        "600111": {"code": "600111", "name": "高债标的", "industry": "有色金属", "source": "MANUAL", "current_price": up_closes[-1]},
    }
    candidates = [
        _base_candidate("300450", rank=5, price=high_px_closes[-1]),      # >30元且质地趋势强 -> A级 + 提示
        _base_candidate("600690", rank=90, price=up_closes[-1]),          # 5日短线排后10%(90/100)，但基本面+趋势+资金全优 -> 仍获 A级！
        _base_candidate("002241", rank=4, price=down_closes[-1]),         # 破MA20 -> C级
        _base_candidate("000028", rank=3, price=up_closes[-1], risk_override="VETO_BUY"),  # 重大利空 -> D级
        _base_candidate("300500", rank=2, price=hot_closes[-1]),          # 乖离过热 -> B级
        _base_candidate("600111", rank=1, price=up_closes[-1], debt_to_assets=0.88),       # 负债超70% -> D级
    ]
    cb_green = {
        "status": "NORMAL",
        "freeze_buying": False,
        "market_light": {"light": "GREEN", "freeze_buying": False},
        "sh_index": {"is_melted": False},
        "cyb_index": {"is_melted": False},
    }

    res = evaluate_watchlist_ratings(
        watchlist_items=wl_items,
        candidates=candidates,
        waterfall={"total": 100, "admitted": 50},
        cb_status=cb_green,
        history_df=hist,
        settings=settings,
        today_str="2026-12-21",
    )
    ratings = res["ratings"]
    assert ratings["300450"]["grade"] == "A", "股价>30元应仅提示不判D"
    assert "30元" in ratings["300450"]["price_cap_hint"]
    assert ratings["600690"]["grade"] == "A", "双轨中线评分下，优质趋势白马不得再被5日模型排名一票打成C级"
    assert ratings["600690"]["midterm_score"] >= 75.0
    assert set(ratings["600690"]["score_breakdown"].keys()) == {"fundamental", "trend", "capital", "entry_model"}
    assert ratings["002241"]["grade"] == "C"
    assert ratings["000028"]["grade"] == "D"
    assert ratings["300500"]["grade"] == "B"
    assert ratings["600111"]["grade"] == "D"
    assert sorted(p["code"] for p in res["promoted_to_a"]) == ["300450", "600690"]

    # 大盘红灯压制 A -> C
    cb_red = {
        "status": "FULL_MELT",
        "freeze_buying": True,
        "market_light": {"light": "RED", "freeze_buying": True},
    }
    res_red = evaluate_watchlist_ratings(
        watchlist_items={"300450": wl_items["300450"]},
        candidates=candidates,
        waterfall={"total": 100},
        cb_status=cb_red,
        history_df=hist,
        settings=settings,
        today_str="2026-12-21",
    )
    assert res_red["ratings"]["300450"]["grade"] == "C"


def test_advisor_alert_dedup(monkeypatch, tmp_path):
    settings = _patch_dirs(monkeypatch, tmp_path)
    up_closes = [20.0 + i * 0.05 for i in range(35)]
    hist = _make_hist("300450", up_closes, close_strong=True)
    upsert_watchlist_item("300450", name="先导智能", industry="电力设备", watch_price=21.0, current_price=up_closes[-1], settings=settings)

    cb_green = {"status": "NORMAL", "freeze_buying": False, "market_light": {"light": "GREEN", "freeze_buying": False}}
    cand_a = [_base_candidate("300450", rank=2, price=up_closes[-1])]
    res_first = evaluate_watchlist_ratings(
        watchlist_items=load_watchlist(settings)["items"],
        candidates=cand_a,
        waterfall={"total": 100},
        cb_status=cb_green,
        history_df=hist,
        settings=settings,
        today_str="2026-12-21",
    )
    assert len(res_first["promoted_to_a"]) == 1
    update_watchlist_ratings(res_first["ratings"], alerted_codes={"300450"}, alert_date="2026-12-21", settings=settings)

    res_repeat = evaluate_watchlist_ratings(
        watchlist_items=load_watchlist(settings)["items"],
        candidates=cand_a,
        waterfall={"total": 100},
        cb_status=cb_green,
        history_df=hist,
        settings=settings,
        today_str="2026-12-21",
    )
    assert res_repeat["promoted_to_a"] == []


def test_build_watchlist_opportunity_card_fields():
    card = build_watchlist_opportunity_card(
        date_str="2026-12-21",
        market_light="GREEN",
        promoted_items=[{
            "code": "300450",
            "name": "先导智能",
            "industry": "电力设备",
            "source": "MANUAL",
            "current_price": 32.50,
            "midterm_score": 84.5,
            "score_breakdown": {"fundamental": 26, "trend": 30, "capital": 17, "entry_model": 11.5},
            "ideal_buy": 32.10,
            "secondary_buy": 31.20,
            "stop_loss": 29.90,
            "model_rank": 12,
            "model_total": 5000,
            "model_rank_pct": 0.0024,
            "model_score": 0.0112,
            "ma20": 30.80,
            "cmf20": 0.12,
            "strategy_tags": "🟢 多头趋势",
            "price_cap_hint": "⚠️ 股价>30元(超5万小资金精细分仓上限)",
        }],
    )
    text = str(card)
    assert card["msg_type"] == "interactive"
    assert "300450" in text
    assert "84.5/100" in text
    assert "不会自动下单" in text
    assert "30元" in text


def test_daemon_eod_rates_watchlist_and_sends_grade_a_card_without_polluting_exit_plan(monkeypatch, tmp_path):
    settings = _patch_dirs(monkeypatch, tmp_path)
    atomic_write_json(settings.LIVE_PORTFOLIO_FILE, {
        "cash": 33287.90,
        "total_equity": 38189.90,
        "positions": {
            "600685": {"name": "中船防务", "industry": "国防军工", "shares": 200, "total_shares": 200, "cost_price": 23.65, "current_price": 24.51}
        },
    })
    up_closes = [20.0 + i * 0.05 for i in range(35)]
    hist = _make_hist("300450", up_closes, close_strong=True)
    hist.to_parquet(settings.DATA_DIR + "/kline_panel.parquet", index=False)

    upsert_watchlist_item("300450", name="先导智能", industry="电力设备", watch_price=20.0, current_price=up_closes[-1], settings=settings)
    atomic_write_json(str(Path(settings.PORTFOLIO_DIR) / "ai_candidates.json"), [_base_candidate("300450", rank=2, price=up_closes[-1])])
    atomic_write_json(str(Path(settings.PORTFOLIO_DIR) / "filter_waterfall.json"), {"total": 100, "admitted": 50})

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
            {"code": "600685", "title": "常规公告", "publish_time": now_ts, "source": "cninfo.com.cn", "url": "http://www.cninfo.com.cn/600685"},
            {"code": "300450", "title": "常规公告", "publish_time": now_ts, "source": "cninfo.com.cn", "url": "http://www.cninfo.com.cn/300450"},
        ],
    }

    sent_cards = []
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
        patch("src.notify.feishu.send_feishu_card", side_effect=lambda card, **kw: sent_cards.append(card) or True),
    ):
        d.job_circuit_breaker_check(only_trading_day=False, claim_slot=False)

    wl = load_watchlist(settings)
    assert wl["items"]["300450"]["grade"] == "A"
    assert wl["items"]["300450"]["midterm_score"] >= 75.0
    assert wl["items"]["300450"]["last_alerted_date"] == today_str
    assert any("观察池买点机会提醒" in str(c) for c in sent_cards)
    assert read_json_safe(settings.EOD_EXIT_PLAN_FILE, {}).get("exits") == []


def test_web_tab1_renders_dual_track_ratings_without_error(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    settings = _patch_dirs(monkeypatch, tmp_path)
    atomic_write_json(settings.LIVE_PORTFOLIO_FILE, {
        "cash": 33287.90,
        "total_equity": 38189.90,
        "positions": {"600685": {"name": "中船防务", "industry": "国防军工", "shares": 200, "total_shares": 200, "available_shares": 200, "cost_price": 23.65, "current_price": 24.51}},
    })
    upsert_watchlist_item("300450", name="先导智能", industry="电力设备", watch_price=27.10, current_price=29.97, settings=settings)
    update_watchlist_ratings(
        {
            "300450": {
                "grade": "A",
                "grade_badge": "🟢 A级",
                "midterm_score": 82.0,
                "score_breakdown": {"fundamental": 25, "trend": 29, "capital": 17, "entry_model": 11},
                "model_rank": 4606,
                "model_total": 5583,
                "model_rank_pct": 0.825,
                "admitted_rank": 1800,
                "admitted_total": 2233,
                "admitted_rank_pct": 0.806,
                "model_score": 0.0024,
                "ideal_buy": 29.20,
                "secondary_buy": 28.50,
                "stop_loss": 27.57,
                "take_profit": 34.00,
                "rr_ratio": 1.67,
                "ma20": 28.10,
                "cmf20": 0.38,
                "strategy_tags": "🟢 多头趋势",
                "gate_summary": "质量门禁全过",
                "grade_reasons": ["测试理由"],
                "advice": "🟢 建议关注买入",
            }
        },
        settings=settings,
    )

    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "src" / "web" / "app.py"), default_timeout=15)
    at.session_state["authenticated"] = True
    at.session_state["current_user"] = "admin"
    at.run()
    assert len(at.exception) == 0, f"AppTest exceptions: {at.exception}"
    assert len(at.tabs) == 7


def test_watchlist_intraday_sniper_state_machine_trigger_chase_and_break():
    from src.risk.watchlist_advisor import evaluate_watchlist_intraday_sniper

    base_items = {
        "300450": {
            "code": "300450", "name": "先导智能", "industry": "电力设备",
            "grade": "A", "grade_badge": "🟢 A级", "midterm_score": 87.0,
            "watch_price": 29.0, "ideal_buy": 30.0, "stop_loss": 27.6,
            "latest_risk_override": "PASS",
        },
        "600690": {
            "code": "600690", "name": "海尔智家", "industry": "家用电器",
            "grade": "B", "grade_badge": "🔵 B级", "midterm_score": 80.0,
            "watch_price": 23.0, "ideal_buy": 22.0, "stop_loss": 20.5,
            "latest_risk_override": "PASS",
        },
        "002241": {
            "code": "002241", "name": "歌尔股份", "industry": "电子",
            "grade": "C", "grade_badge": "🟡 C级", "midterm_score": 62.0,
            "watch_price": 23.0, "ideal_buy": 22.5, "stop_loss": 21.0,
            "latest_risk_override": "PASS",
        },
    }
    green_cb = {"freeze_buying": False, "market_light": {"light": "GREEN"}, "sh_index": {"is_melted": False}, "cyb_index": {"is_melted": False}}
    morning = datetime.datetime(2026, 12, 25, 9, 35, 0)

    # 1. 红灯期绝不触发买入提醒
    red_cb = {"freeze_buying": True, "market_light": {"light": "RED"}}
    r_red = evaluate_watchlist_intraday_sniper(
        base_items,
        {"300450": {"price": 30.0, "last_close": 30.0}},
        cb_status=red_cb,
        now_dt=morning,
    )
    assert r_red["trigger_alerts"] == []
    assert next(x for x in r_red["watchlist_details"] if x["code"] == "300450")["status_tag"] == "🚫 红灯禁买"

    # 2. 14:30 后绝不触发买入提醒
    r_late = evaluate_watchlist_intraday_sniper(
        base_items,
        {"300450": {"price": 30.0, "last_close": 30.0}},
        cb_status=green_cb,
        now_dt=datetime.datetime(2026, 12, 25, 14, 35, 0),
    )
    assert r_late["trigger_alerts"] == []
    assert next(x for x in r_late["watchlist_details"] if x["code"] == "300450")["status_tag"] == "⌛ 尾盘窗口已过"

    # 3. 失真报价绝不触发买入提醒
    r_stale = evaluate_watchlist_intraday_sniper(
        base_items,
        {"300450": {"price": 30.0, "last_close": 30.0}},
        cb_status=green_cb,
        now_dt=morning,
        price_stale=True,
    )
    assert r_stale["trigger_alerts"] == []

    # 4. 绿灯下 300450(A) 与 600690(B) 入狙击区触发；002241(C) 不触发
    r1 = evaluate_watchlist_intraday_sniper(
        base_items,
        {
            "300450": {"price": 30.10, "last_close": 30.0},
            "600690": {"price": 22.05, "last_close": 22.2},
            "002241": {"price": 22.40, "last_close": 22.5},
        },
        cb_status=green_cb,
        now_dt=morning,
    )
    trig_codes = {a["code"] for a in r1["trigger_alerts"]}
    assert trig_codes == {"300450", "600690"}
    assert next(x for x in r1["watchlist_details"] if x["code"] == "002241")["status_tag"] == "🟡 C级观望"

    # 应用状态更新，仍在狙击区不再重复触发
    items_active = {k: dict(v, **r1["state_updates"].get(k, {})) for k, v in base_items.items()}
    r2 = evaluate_watchlist_intraday_sniper(
        items_active,
        {
            "300450": {"price": 30.05, "last_close": 30.0},
            "600690": {"price": 22.00, "last_close": 22.2},
        },
        cb_status=green_cb,
        now_dt=datetime.datetime(2026, 12, 25, 10, 0, 0),
    )
    assert r2["trigger_alerts"] == [] and r2["invalidation_alerts"] == []
    assert next(x for x in r2["watchlist_details"] if x["code"] == "300450")["status_tag"] == "🎯 仍在狙击区"

    # 5. 下午 300450 拉飞超 +2% (30.80 > 30.60) -> 已拉高勿追；600690 日内急跌 -4.5% -> 破位/急跌勿接
    r3 = evaluate_watchlist_intraday_sniper(
        items_active,
        {
            "300450": {"price": 30.80, "last_close": 30.0},
            "600690": {"price": 21.20, "last_close": 22.2},
        },
        cb_status=green_cb,
        now_dt=datetime.datetime(2026, 12, 25, 13, 30, 0),
    )
    inv_map = {a["code"]: a for a in r3["invalidation_alerts"]}
    assert inv_map["300450"]["invalidation_type"] == "已拉高勿追"
    assert inv_map["600690"]["invalidation_type"] == "破位/急跌勿接"

    # 6. 进入终态后不再反复触发或撤回
    items_done = {k: dict(v, **r3["state_updates"].get(k, {})) for k, v in items_active.items()}
    r4 = evaluate_watchlist_intraday_sniper(
        items_done,
        {
            "300450": {"price": 30.00, "last_close": 30.0},
            "600690": {"price": 22.00, "last_close": 22.2},
        },
        cb_status=green_cb,
        now_dt=datetime.datetime(2026, 12, 25, 14, 0, 0),
    )
    assert r4["trigger_alerts"] == [] and r4["invalidation_alerts"] == []


def test_intraday_heartbeat_card_includes_watchlist_and_sniper_cards():
    from src.notify.feishu import build_intraday_heartbeat_card, build_watchlist_sniper_alert_card

    hb = build_intraday_heartbeat_card(
        timestamp_str="2026-12-25 10:00:00",
        total_asset=33287.9,
        cash=33287.9,
        positions_details=[],
        watchlist_details=[{
            "code": "300450",
            "name": "先导智能",
            "grade_badge": "🟢 A级",
            "midterm_score": 87.0,
            "current_price": 30.0,
            "day_change_pct": 0.5,
            "watch_change_pct": 3.4,
            "ideal_buy": 29.9,
            "stop_loss": 27.6,
            "dist_to_buy_pct": 0.33,
            "status_tag": "🎯 仍在狙击区",
        }],
        market_light="GREEN",
    )
    body = hb["card"]["elements"][0]["text"]["content"]
    assert "当前空仓防守" in body
    assert "自选观察池实时跟踪" in body
    assert "300450" in body and "先导智能" in body and "🎯 仍在狙击区" in body

    trig_card = build_watchlist_sniper_alert_card({
        "code": "300450", "name": "先导智能", "industry": "电力设备",
        "grade_badge": "🟢 A级", "midterm_score": 87.0,
        "current_price": 30.0, "day_change_pct": 0.5,
        "ideal_buy": 30.0, "entry_upper": 30.15, "chase_cap": 30.60, "stop_loss": 27.6,
        "market_light": "GREEN", "price_cap_hint": "股价超30元小资金提示", "timestamp": "2026-12-25 09:35:00",
    }, mode="TRIGGER")
    assert trig_card["card"]["header"]["template"] == "green"
    assert "有效买价区间" in trig_card["card"]["elements"][0]["text"]["content"]
    assert "30.60" in trig_card["card"]["elements"][0]["text"]["content"]

    inv_card = build_watchlist_sniper_alert_card({
        "code": "300450", "name": "先导智能", "industry": "电力设备",
        "grade_badge": "🟢 A级", "midterm_score": 87.0,
        "current_price": 30.9, "day_change_pct": 3.0, "trigger_price": 30.0,
        "invalidation_type": "已拉高勿追", "market_light": "GREEN",
        "reason": "现价涨超防追高上限", "timestamp": "2026-12-25 13:30:00",
    }, mode="INVALIDATE")
    assert inv_card["card"]["header"]["template"] == "orange"
    assert "请勿跟进追高或抄底" in inv_card["card"]["elements"][0]["text"]["content"]


def test_daemon_intraday_heartbeat_wires_watchlist_and_persists_state(monkeypatch, tmp_path):
    import datetime as _dt
    import types
    from src.scheduler.daemon import QuantDaemon
    from src.scheduler.task_tracker import TaskExecutionTracker

    # 冻结盘中时钟至 10:30:00，避免 14:30 后尾盘禁买截断导致墙钟漂移假失败
    class _FixedDateTime(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return _dt.datetime(2026, 12, 29, 10, 30, 0, tzinfo=tz)

    monkeypatch.setattr(
        "src.scheduler.daemon.datetime",
        types.SimpleNamespace(
            datetime=_FixedDateTime,
            date=_dt.date,
            timedelta=_dt.timedelta,
            timezone=_dt.timezone,
        ),
    )

    settings = _patch_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "INTRADAY_HEARTBEAT_ENABLED", True)
    monkeypatch.setattr(settings, "INTRADAY_HEARTBEAT_INTERVAL_MINUTES", 5)

    atomic_write_json(settings.LIVE_PORTFOLIO_FILE, {"cash": 33287.9, "positions": {}})
    atomic_write_json(str(tmp_path / "storage" / "index_status.json"), {
        "date": "2026-12-25",
        "freeze_buying": False,
        "market_light": {"light": "GREEN", "score": 78.0},
        "sh_index": {"is_melted": False},
        "cyb_index": {"is_melted": False},
    })
    atomic_write_json(settings.WATCHLIST_FILE, {
        "updated_at": "",
        "items": {
            "300450": {
                "code": "300450", "name": "先导智能", "industry": "电力设备",
                "source": "MANUAL", "watch_price": 29.0, "current_price": 29.9,
                "grade": "A", "grade_badge": "🟢 A级", "midterm_score": 87.0,
                "ideal_buy": 30.0, "stop_loss": 27.6, "latest_risk_override": "PASS",
            }
        },
    })

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    daemon.settings = settings
    monkeypatch.setattr(settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.market_time.is_trading_time", lambda now: True)
    monkeypatch.setattr("src.risk.monitor.check_portfolio_risk_and_update", lambda: {"updated": True, "status": "HEALTHY", "alerts": [], "portfolio": {"cash": 33287.9, "total_equity": 33287.9, "positions": {}}})

    quote_state = {"px": 30.0}
    monkeypatch.setattr("src.scheduler.daemon._fetch_auction_open_quotes", lambda codes, timeout=4.0: {"300450": {"price": quote_state["px"], "last_close": 29.9, "source": "TENCENT"}})
    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append((card, kw)) or True)

    # 第 1 次心跳：触发狙击提醒 + 播报卡片含观察股
    daemon._last_heartbeat_ts = 0.0
    daemon.job_intraday_monitor()
    titles_1 = [c["card"]["header"]["title"]["content"] for c, _ in sent_cards]
    assert any("盘中狙击区触发" in t for t in titles_1)
    assert any("盘中持仓巡检播报" in t for t in titles_1)
    assert load_watchlist(settings)["items"]["300450"]["intraday_sniper_state"] == "ACTIVE_SNIPER"
    assert read_json_safe(settings.LIVE_PORTFOLIO_FILE, {})["positions"] == {}

    # 第 2 次心跳：股价拉飞到 30.9 -> 补发失效撤回提醒 + 终态落盘
    sent_cards.clear()
    quote_state["px"] = 30.9
    daemon._last_heartbeat_ts = 1.0  # 强制满足 5 分钟间隔
    daemon.job_intraday_monitor()
    titles_2 = [c["card"]["header"]["title"]["content"] for c, _ in sent_cards]
    assert any("狙击失效请勿跟进" in t for t in titles_2)
    assert any("盘中持仓巡检播报" in t for t in titles_2)
    assert load_watchlist(settings)["items"]["300450"]["intraday_sniper_state"] == "INVALIDATED_CHASE"
    assert read_json_safe(settings.LIVE_PORTFOLIO_FILE, {})["positions"] == {}


def test_watchlist_bank_stock_not_penalized_by_debt_gate(monkeypatch, tmp_path):
    settings = _patch_dirs(monkeypatch, tmp_path)
    up_closes = [42.0 + i * 0.08 for i in range(35)]
    hist = _make_hist("600036", up_closes, close_strong=True)
    wl_items = {
        "600036": {"code": "600036", "name": "招商银行", "industry": "银行", "watch_price": up_closes[-1], "current_price": up_closes[-1]},
    }
    cand = _base_candidate(
        "600036",
        rank=5214,
        price=up_closes[-1],
        industry="银行",
        debt_to_assets=0.91,
        roe_ttm="12.0%",
        np_growth="+2.3%",
        cashflow_to_assets=0.02,
    )
    ev = evaluate_watchlist_ratings(
        watchlist_items=wl_items,
        candidates=[cand],
        history_df=hist,
        settings=settings,
        cb_status={"freeze_buying": False, "market_light": {"light": "GREEN"}},
        data_dir="",
        finance_dir="",
    )
    r = ev["ratings"]["600036"]
    assert r["grade"] in ("A", "B"), f"Expected healthy bank not to be penalized to D, got {r}"
    assert "质量门禁全过" in r["gate_summary"]
    assert "股价>30元" in r["price_cap_hint"]
