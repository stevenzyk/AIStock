"""
P0 与 P1 升级专项单元测试：
- P0:
  1. 追踪止盈开关 ENABLE_TRAILING_TAKE_PROFIT 默认关闭、开启时恢复触发
  2. get_next_trading_day / is_first_trading_day_of_week (含周一法定节假日顺延)
  3. midweek_fillin 状态机 Option A 全分支 (红转绿防一日游 2 日确认 vs 单日 >=65 强翻绿 / 黄转绿 / 免5底线 / 账户连亏 / 周五不抢跑下周一)
  4. QuantDaemon 调度集成: 周一休市顺延周二跑全量周调仓; 周中补位 fill_only=True 不卖老仓只跨行业补空槽; 09:26 消费计划防重发; 无计划工作日静默跳过
- P1:
  5. llm_gateway 芒格逆向红线 (INVERSION_RED_LINES)、信息充分度三态、缺证据否决驳回与旧格式兼容
  6. sentiment.apply_risk_override 透传 LLM 逆向红线与灰区元数据
  7. holding_health.build_entry_anchor / evaluate_thesis_drift 四态与飞书体检卡片渲染
"""

from __future__ import annotations

import datetime as dt
import os

import pandas as pd

from src.config import get_settings
from src.notify.feishu import (
    build_eod_holding_health_card,
    build_weekly_predecision_card,
    build_weekly_rebalance_card,
)
from src.risk.holding_health import (
    build_entry_anchor,
    evaluate_holdings_eod_health,
    evaluate_thesis_drift,
)
from src.risk.midweek_fillin import (
    evaluate_midweek_fillin_trigger,
    update_market_light_history,
)
from src.risk.monitor import check_portfolio_risk_and_update
from src.risk.sentiment import apply_risk_override
from src.scheduler.daemon import QuantDaemon
from src.scheduler.task_tracker import TaskExecutionTracker
from src.services.llm_gateway import INVERSION_RED_LINES, audit_risk_announcements
from src.storage.json_storage import atomic_write_json, read_json_safe
from src.utils.market_time import get_next_trading_day, is_first_trading_day_of_week


def test_p0_trailing_take_profit_switch_default_off_and_opt_in(monkeypatch, tmp_path):
    settings = get_settings()
    pf_file = tmp_path / "live_portfolio.json"
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "LIVE_PORTFOLIO_FILE", str(pf_file))
    monkeypatch.setattr(settings, "LOG_DIR", str(log_dir))
    monkeypatch.setattr(settings, "LOGS_DIR", str(log_dir))
    monkeypatch.setattr(settings, "BREAKEVEN_TRIGGER_GAIN_PCT", 0.0)  # 隔离保本止损，单测追踪止盈开关

    atomic_write_json(str(pf_file), {
        "cash": 25000.0,
        "positions": {
            "600685": {
                "name": "中船防务",
                "entry_date": "2026-12-01",
                "cost_price": 20.0,
                "current_price": 24.0,
                "max_price_since_entry": 24.0,  # +20% 浮盈
                "stop_loss_price": 18.4,
                "total_shares": 1000,
                "available_shares": 1000,
                "lock_status": "UNLOCKED",
            }
        },
    })

    # 默认关闭：回撤 5.4% (24.0 -> 22.7) 不触发 TRAILING_TAKE_PROFIT
    monkeypatch.setattr(settings, "ENABLE_TRAILING_TAKE_PROFIT", False)
    res_off = check_portfolio_risk_and_update(price_map={"600685": 22.7})
    assert all(a.get("type") != "TRAILING_TAKE_PROFIT" for a in res_off["alerts"])

    # 显式开启：应触发 TRAILING_TAKE_PROFIT
    monkeypatch.setattr(settings, "ENABLE_TRAILING_TAKE_PROFIT", True)
    res_on = check_portfolio_risk_and_update(price_map={"600685": 22.7})
    assert any(a.get("type") == "TRAILING_TAKE_PROFIT" for a in res_on["alerts"])


def test_p0_market_time_next_day_and_first_trading_day_of_week():
    # 2026-05-01(周五)、2026-05-04(周一)、2026-05-05(周二) 为五一休市日（_FALLBACK_CN_HOLIDAYS / XSHG）
    assert is_first_trading_day_of_week(dt.date(2026, 5, 4)) is False
    assert is_first_trading_day_of_week(dt.date(2026, 5, 5)) is False
    assert is_first_trading_day_of_week(dt.date(2026, 5, 6)) is True   # 周三顺延为本周首个交易日
    assert is_first_trading_day_of_week(dt.date(2026, 5, 7)) is False  # 周四不是

    # 普通周：2026-12-21 周一为首个交易日，2026-12-22 周二不是
    assert is_first_trading_day_of_week(dt.date(2026, 12, 21)) is True
    assert is_first_trading_day_of_week(dt.date(2026, 12, 22)) is False
    assert get_next_trading_day(dt.date(2026, 12, 18)) == dt.date(2026, 12, 21)
    assert get_next_trading_day(dt.date(2026, 12, 21)) == dt.date(2026, 12, 22)


def test_p0_midweek_fillin_trigger_option_a_branches(tmp_path):
    hist_file = str(tmp_path / "market_light_history.json")
    h = update_market_light_history("2026-12-21", "RED", 30.0, hist_file)
    h = update_market_light_history("2026-12-22", "YELLOW", 52.0, hist_file)
    assert len(h) == 2

    cb_yellow = {
        "date": "2026-12-22",
        "freeze_buying": False,
        "market_light": {"light": "YELLOW", "score": 52.0, "target_positions": 1, "max_position_limit": 0.5, "freeze_buying": False},
    }
    # 1. 红转黄仅 1 日且未达 65 分强势阈值 -> 防一日游拦截
    r1 = evaluate_midweek_fillin_trigger(
        signal_date="2026-12-22", cb_status=cb_yellow, positions={}, cash=50000.0,
        light_history=h, enabled=True, confirm_days=2, strong_score=65.0, min_cash=20000.0,
    )
    assert r1["trigger_ready"] is False
    assert "防一日游" in r1["reason"]

    # 2. 红转黄连续第 2 日非红灯站稳 -> 放行 (target=2026-12-24)
    h2 = update_market_light_history("2026-12-23", "YELLOW", 55.0, hist_file)
    cb_yellow_d2 = {
        "date": "2026-12-23",
        "freeze_buying": False,
        "market_light": {"light": "YELLOW", "score": 55.0, "target_positions": 1, "max_position_limit": 0.5, "freeze_buying": False},
    }
    r2 = evaluate_midweek_fillin_trigger(
        signal_date="2026-12-23", cb_status=cb_yellow_d2, positions={}, cash=50000.0,
        light_history=h2, enabled=True, confirm_days=2, strong_score=65.0, min_cash=20000.0,
    )
    assert r2["trigger_ready"] is True
    assert r2["target_trade_date"] == "2026-12-24"
    assert r2["open_slots"] == 1
    assert r2["budget_cash"] == 25000.0

    # 3. 红灯次日直接强势翻绿 (score 68 >= 65) -> 直接放行
    cb_strong_green = {
        "date": "2026-12-22",
        "freeze_buying": False,
        "market_light": {"light": "GREEN", "score": 68.0, "target_positions": 2, "max_position_limit": 1.0, "freeze_buying": False},
    }
    r3 = evaluate_midweek_fillin_trigger(
        signal_date="2026-12-22", cb_status=cb_strong_green, positions={}, cash=50000.0,
        light_history=[{"date": "2026-12-21", "light": "RED", "score": 28.0}],
        enabled=True, confirm_days=2, strong_score=65.0, min_cash=20000.0,
    )
    assert r3["trigger_ready"] is True
    assert r3["open_slots"] == 2
    assert "强势翻绿" in r3["reason"]

    # 4. 黄转绿补 1 个空槽位（已有 1 票市值 25000，现金 25000）
    held_one = {"600001": {"current_price": 25.0, "total_shares": 1000}}
    r4 = evaluate_midweek_fillin_trigger(
        signal_date="2026-12-23",
        cb_status={"date": "2026-12-23", "freeze_buying": False, "market_light": {"light": "GREEN", "score": 72.0, "target_positions": 2, "max_position_limit": 1.0, "freeze_buying": False}},
        positions=held_one, cash=25000.0,
        light_history=[{"date": "2026-12-21", "light": "YELLOW", "score": 50.0}, {"date": "2026-12-22", "light": "YELLOW", "score": 55.0}],
        enabled=True, confirm_days=2, strong_score=65.0, min_cash=20000.0,
    )
    assert r4["trigger_ready"] is True
    assert r4["open_slots"] == 1
    assert r4["budget_cash"] == 25000.0

    # 5. 免 5 现金不足 (< 20000) -> 拦截
    r5 = evaluate_midweek_fillin_trigger(
        signal_date="2026-12-23", cb_status=cb_strong_green, positions=held_one, cash=15000.0,
        light_history=[{"date": "2026-12-22", "light": "GREEN", "score": 70.0}],
        enabled=True, confirm_days=2, strong_score=65.0, min_cash=20000.0,
    )
    assert r5["trigger_ready"] is False
    assert "免5底线" in r5["reason"]

    # 6. 账户连亏冷却 -> 拦截
    r6 = evaluate_midweek_fillin_trigger(
        signal_date="2026-12-23", cb_status=cb_strong_green, positions={}, cash=50000.0,
        light_history=[{"date": "2026-12-22", "light": "GREEN", "score": 70.0}],
        account_guard={"triggered": True, "reason": "近15日亏损2次"},
        enabled=True, confirm_days=2, strong_score=65.0, min_cash=20000.0,
    )
    assert r6["trigger_ready"] is False
    assert "连亏冷却" in r6["reason"]

    # 7. 周五盘后 18:00：下一交易日是下周一 -> 不抢跑常规周调仓
    r7 = evaluate_midweek_fillin_trigger(
        signal_date="2026-12-18", cb_status=cb_strong_green, positions={}, cash=50000.0,
        light_history=[{"date": "2026-12-17", "light": "GREEN", "score": 72.0}],
        enabled=True, confirm_days=2, strong_score=65.0, min_cash=20000.0,
    )
    assert r7["trigger_ready"] is False
    assert "常规周调仓" in r7["reason"]


def test_p0_daemon_holiday_rollover_and_midweek_fillin_flow(monkeypatch, tmp_path):
    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    pdir = tmp_path / "portfolio"
    pdir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(daemon.settings, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(pdir))
    monkeypatch.setattr(daemon.settings, "PENDING_ORDERS_FILE", str(pdir / "pending_orders.json"))
    monkeypatch.setattr(daemon.settings, "LIVE_PORTFOLIO_FILE", str(pdir / "live_portfolio.json"))
    monkeypatch.setattr(daemon.settings, "MIDWEEK_FILLIN_PLAN_FILE", str(pdir / "midweek_fillin_plan.json"))
    monkeypatch.setattr(daemon.settings, "MARKET_LIGHT_HISTORY_FILE", str(pdir / "market_light_history.json"))
    monkeypatch.setattr(daemon.settings, "COOLDOWN_LOCKS_FILE", str(pdir / "cooldown_locks.json"))
    monkeypatch.setattr(daemon.settings, "DB_FILE", str(tmp_path / "portfolio.db"))
    monkeypatch.setattr(daemon.settings, "MIDWEEK_FILLIN_ENABLED", True)
    monkeypatch.setattr(daemon.settings, "MIDWEEK_FILLIN_MIN_CASH", 20000.0)
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda stocks, timeout=4.0: {"status": "EMPTY", "items": [], "errors": []},
    )
    monkeypatch.setattr("src.scheduler.daemon._fetch_auction_open_quotes", lambda codes, timeout=5.0: {})

    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append((card, kw)) or True)

    atomic_write_json(str(tmp_path / "index_status.json"), {
        "status": "BULL_SAFE",
        "freeze_buying": False,
        "market_light": {"light": "GREEN", "score": 74.0, "target_positions": 2, "max_position_limit": 1.0, "freeze_buying": False},
    })
    # 在手持有 1 只电子股（排名第 30，普通周调仓会卖掉，但周中补位 fill_only 绝不能卖掉它！）
    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {
        "cash": 25000.0,
        "positions": {
            "600100": {
                "name": "老持仓电子",
                "industry": "电子",
                "cost_price": 25.0,
                "current_price": 25.0,
                "stop_loss_price": 23.0,
                "total_shares": 1000,
                "available_shares": 1000,
            }
        },
    })
    mock_cands = [
        {"rank": 1, "code": "600101", "name": "同业电子A", "status": "✅ 选入组合 (Top-1)", "price": 10.0, "industry": "电子", "score": 0.10},
        {"rank": 2, "code": "600202", "name": "跨业机械B", "status": "✅ 跨行业选入 (Top-2)", "price": 12.0, "industry": "机械设备", "score": 0.08},
        {"rank": 30, "code": "600100", "name": "老持仓电子", "status": "备选池 (Rank 30)", "price": 25.0, "industry": "电子", "score": 0.01},
    ]
    monkeypatch.setattr("src.strategy.prediction_service.run_cross_sectional_prediction", lambda **kw: mock_cands)

    # 1. 普通周三 (2026-12-23) 无补位计划 -> 静默跳过，不发飞书
    class WedDate(dt.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 23)

    monkeypatch.setattr("src.scheduler.daemon.datetime.date", WedDate)
    res_skip = daemon.job_weekly_decision(only_trading_day=True)
    assert "自动跳过" in res_skip[0]
    assert sent_cards == []

    # 2. 写入针对 2026-12-23 的周中补位计划 -> 09:12 仅补 1 只跨行业股 (600202 机械设备)，不卖 600100
    atomic_write_json(daemon.settings.MIDWEEK_FILLIN_PLAN_FILE, {
        "trigger_ready": True,
        "signal_date": "2026-12-22",
        "target_trade_date": "2026-12-23",
        "market_light": "GREEN",
        "open_slots": 1,
        "budget_cash": 25000.0,
    })
    daemon.job_weekly_decision(only_trading_day=True)
    pending = read_json_safe(daemon.settings.PENDING_ORDERS_FILE, {})
    assert pending["mode"] == "MIDWEEK_FILLIN"
    assert pending["fill_only"] is True
    actions = {(o["action"], o["code"]) for o in pending["orders"]}
    assert ("SELL", "600100") not in actions
    assert ("HOLD", "600100") in actions
    assert ("BUY", "600202") in actions
    assert ("BUY", "600101") not in actions  # 电子行业互斥跳过
    assert "周中补建仓" in sent_cards[0][0]["card"]["header"]["title"]["content"]

    # 3. 09:26 校准推送 -> 标明补建仓且消费计划防重发
    sent_cards.clear()
    daemon.job_weekly_rebalance(only_trading_day=True)
    assert len(sent_cards) == 1
    assert "周中空槽位补建仓" in sent_cards[0][0]["card"]["header"]["title"]["content"]
    assert read_json_safe(daemon.settings.MIDWEEK_FILLIN_PLAN_FILE, {})["trigger_ready"] is False

    # 4. 周一法定休市顺延至周三 (2026-05-06) -> 执行全量 WEEKLY 轮动（应卖出 rank=30 老持仓）
    class PostMayDayWed(dt.date):
        @classmethod
        def today(cls):
            return cls(2026, 5, 6)

    monkeypatch.setattr("src.scheduler.daemon.datetime.date", PostMayDayWed)
    sent_cards.clear()
    daemon.job_weekly_decision(only_trading_day=True)
    pending_wk = read_json_safe(daemon.settings.PENDING_ORDERS_FILE, {})
    assert pending_wk["mode"] == "WEEKLY"
    assert any(o["action"] == "SELL" and o["code"] == "600100" for o in pending_wk["orders"])
    assert "周调仓初选预决策" in sent_cards[0][0]["card"]["header"]["title"]["content"]


def test_p1_llm_gateway_inversion_redlines_and_info_sufficiency():
    docs = [{"title": "关于收到中国证监会立案告知书的公告", "publish_time": "2026-12-20 09:00:00"}]

    # 1. 新结构完整字段 + 过滤非法 redline 代码
    res = audit_risk_announcements(
        "300001", "示例股", docs,
        mock_response={
            "content": (
                '{"veto_buy": true, "risk_level": "HIGH", '
                '"evidence_titles": ["关于收到中国证监会立案告知书的公告"], '
                '"inversion_flags": ["FRAUD_OR_INVESTIGATION", "UNKNOWN_FLAG"], '
                '"info_sufficiency": "SUFFICIENT", "gray_zone_note": "", "summary": "立案调查"}'
            )
        },
    )
    assert res["status"] == "ok"
    assert res["inversion_flags"] == ["FRAUD_OR_INVESTIGATION"]
    assert res["info_sufficiency"] == "SUFFICIENT"
    assert "FRAUD_OR_INVESTIGATION" in INVERSION_RED_LINES

    # 2. 旧格式兼容（缺省 inversion_flags / info_sufficiency）
    res_legacy = audit_risk_announcements(
        "300001", "示例股", docs,
        mock_response={"content": '{"veto_buy": false, "risk_level": "NONE", "evidence_titles": [], "summary": "无重大风险"}'},
    )
    assert res_legacy["status"] == "ok"
    assert res_legacy["inversion_flags"] == []
    assert res_legacy["info_sufficiency"] == "SUFFICIENT"

    # 3. 无原文证据否决仍被驳回且标注 GRAY_ZONE
    res_bad = audit_risk_announcements(
        "300001", "示例股", docs,
        mock_response={"content": '{"veto_buy": true, "risk_level": "HIGH", "evidence_titles": [], "inversion_flags": ["DELISTING_OR_ST"]}'},
    )
    assert res_bad["status"] == "rejected_missing_evidence"
    assert res_bad["veto_buy"] is False
    assert res_bad["info_sufficiency"] == "GRAY_ZONE"

    # 4. sentiment.apply_risk_override 透传逆向红线与灰区元数据
    ov = apply_risk_override(
        candidates=[{"code": "300001", "score": 0.08, "status": "✅ 选入组合 (Top-1)"}],
        news_evidence={"status": "EMPTY", "items": []},
        llm_audits={"300001": res},
    )
    cand_out = ov["candidates"][0]
    assert cand_out["risk_override"] == "VETO_BUY"
    assert cand_out["llm_inversion_flags"] == ["FRAUD_OR_INVESTIGATION"]
    assert cand_out["llm_info_sufficiency"] == "SUFFICIENT"
    assert "FRAUD_OR_INVESTIGATION" in cand_out["risk_reason"]


def test_p1_entry_anchor_and_thesis_drift_four_states_and_card(tmp_path):
    from types import SimpleNamespace

    pdir = tmp_path / "portfolio"
    pdir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(pdir / "ai_candidates.json"), [
        {
            "code": "600685",
            "rank": 2,
            "score": 0.085,
            "roe_ttm": "12.3%",
            "np_growth": "+24.1%",
            "debt_to_assets": 0.45,
            "cashflow_to_assets": 0.06,
            "strategy_tags": "多头共振",
            "status": "✅ 选入组合 (Top-2)",
        }
    ])
    fake_settings = SimpleNamespace(PORTFOLIO_DIR=str(pdir), PENDING_ORDERS_FILE=str(pdir / "pending_orders.json"))
    anchor = build_entry_anchor("600685", fake_settings, entry_price=20.0, entry_date="2026-12-14")
    assert anchor["rank"] == 2
    assert anchor["roe_ttm"] == "12.3%"
    assert anchor["strategy_tags"] == "多头共振"

    base_pos = {"entry_date": "2026-12-14", "cost_price": 20.0, "entry_anchor": anchor}

    # INTACT: 盈利且健康
    td_intact = evaluate_thesis_drift(base_pos, close_p=21.0, ma20=20.0, cmf20=0.05, risk_override="PASS", latest_cand={"rank": 4, "status": "备选池"})
    assert td_intact["status"] == "INTACT"

    # PRICE_NOISE: 小亏但站稳 MA20、资金未净流出、无利空
    td_noise = evaluate_thesis_drift(base_pos, close_p=19.2, ma20=19.0, cmf20=0.02, risk_override="PASS", latest_cand={"rank": 6, "status": "备选池"})
    assert td_noise["status"] == "PRICE_NOISE"
    assert "价格波动" in td_noise["badge"]

    # WATCH_DRIFT: 入场 Top-2 跌出 Top-15
    td_watch = evaluate_thesis_drift(base_pos, close_p=20.5, ma20=20.0, cmf20=0.01, risk_override="PASS", latest_cand={"rank": 22, "status": "备选池"})
    assert td_watch["status"] == "WATCH_DRIFT"
    assert "跌出Top-15" in td_watch["summary"]

    # THESIS_BROKEN: 破 MA20 + CMF20 派发共振
    td_broken = evaluate_thesis_drift(base_pos, close_p=18.5, ma20=20.0, cmf20=-0.10, risk_override="PASS", latest_cand={"rank": 30, "status": "备选池"})
    assert td_broken["status"] == "THESIS_BROKEN"

    # 集成到 evaluate_holdings_eod_health + 飞书卡片
    dates = pd.bdate_range("2026-10-01", periods=25)
    hist_df = pd.DataFrame([
        {"code": "600685", "date": d.strftime("%Y-%m-%d"), "open": 20.0, "high": 20.2, "low": 19.0, "close": 19.2 if i == 24 else 19.0, "volume": 1e6, "turn": 2.0}
        for i, d in enumerate(dates)
    ])
    health = evaluate_holdings_eod_health(
        {"600685": {**base_pos, "name": "中船防务", "total_shares": 1000, "current_price": 19.2}},
        data_dir=str(tmp_path),
        date_str="2026-12-21",
        market_light="GREEN",
        news_evidence={"status": "EMPTY", "items": [], "errors": []},
        history_df=hist_df,
        candidates_by_code={"600685": {"rank": 5, "status": "备选池"}},
    )
    assert health["items"][0]["thesis_drift"]["status"] == "PRICE_NOISE"

    card = build_eod_holding_health_card("2026-12-21", "GREEN", health["items"])
    assert "逻辑核验" in card["card"]["elements"][0]["text"]["content"]
    assert "价格波动" in card["card"]["elements"][0]["text"]["content"]

    pre_card = build_weekly_predecision_card("2026-12-23", sells=[], buys=[], holds=[], mode="MIDWEEK_FILLIN")
    reb_card = build_weekly_rebalance_card("2026-12-23", sells=[], buys=[], holds=[], mode="MIDWEEK_FILLIN")
    assert "周中补建仓" in pre_card["card"]["header"]["title"]["content"]
    assert "周中空槽位补建仓" in reb_card["card"]["header"]["title"]["content"]
