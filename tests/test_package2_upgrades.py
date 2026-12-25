"""
套餐 2 四项升级回归测试：
- A2: 阶梯保本止损 (浮盈 >= +10% 单调上移止损至成本保本位，不封顶，保本离场不计入连亏冷却)
- B2: 账户级连亏冷却护栏 (近 15 交易日亏损离场 >= 2 次暂停周频新开仓，绝不阻塞既有持仓卖出/止损)
- C : 经营现金流质量准入门禁 (PIT cashflow_to_assets >= -0.04，缺失中性放行，全入口一致)
- P1: 模型健康哨兵 Guardian (流式低内存评估近 4 周样本外 RankIC，三态分级并接入周日巡检)
"""

from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pandas as pd

from src.models.guardian import classify_model_health, evaluate_model_health
from src.models.lgb_model import QuantLGBModel
from src.notify.feishu import (
    build_model_guardian_card,
    build_stop_loss_card,
    build_weekly_predecision_card,
    build_weekly_rebalance_card,
)
from src.risk.cooldown_lock import (
    check_account_stoploss_guard,
    get_active_cooldown_codes,
    record_account_loss_exit,
)
from src.risk.monitor import check_portfolio_risk_and_update
from src.scheduler.daemon import QuantDaemon
from src.scheduler.task_tracker import TaskExecutionTracker
from src.storage.json_storage import atomic_write_json, read_json_safe
from src.strategy.universe import apply_universe_admission_gates, check_hard_filters


def test_a2_monotonic_breakeven_stop_and_non_loss_accounting(monkeypatch, tmp_path):
    """验证 A2：非入场日浮盈 >= +10% 后止损单调升至成本位；回落保本离场不记入连亏计数与单票冷静期。"""
    from src.config import get_settings

    settings = get_settings()
    pf_file = tmp_path / "live_portfolio.json"
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "LIVE_PORTFOLIO_FILE", str(pf_file))
    monkeypatch.setattr(settings, "LOG_DIR", str(log_dir))
    monkeypatch.setattr(settings, "LOGS_DIR", str(log_dir))
    monkeypatch.setattr(settings, "STOP_LOSS_THRESHOLD", -0.08)
    monkeypatch.setattr(settings, "BREAKEVEN_TRIGGER_GAIN_PCT", 0.10)
    monkeypatch.setattr(settings, "BREAKEVEN_LOCK_STOP_PCT", 0.00)

    today_str = dt.date.today().strftime("%Y-%m-%d")

    # 1. 入场当日 (T+1 锁定且 entry_date == today) 即使盘中冲高 +12% 也不提前锁定保本
    atomic_write_json(str(pf_file), {
        "cash": 25000.0,
        "positions": {
            "600685": {
                "name": "中船防务",
                "entry_date": today_str,
                "cost_price": 20.0,
                "current_price": 20.0,
                "stop_loss_price": 18.4,
                "max_price_since_entry": 20.0,
                "total_shares": 1000,
                "available_shares": 0,
                "lock_status": "T1_LOCKED",
            }
        },
    })
    res_t0 = check_portfolio_risk_and_update(price_map={"600685": 22.5})
    assert res_t0["alerts"] == []
    pos_t0 = read_json_safe(str(pf_file))["positions"]["600685"]
    assert not pos_t0.get("breakeven_locked")
    assert pos_t0["stop_loss_price"] == 18.4

    # 2. 次日解锁 (available_shares > 0) 后，浮盈达 +12% -> 止损单调上移至 20.00 保本位
    pos_t0["available_shares"] = 1000
    pos_t0["lock_status"] = "UNLOCKED"
    pos_t0["entry_date"] = "2026-12-01"
    atomic_write_json(str(pf_file), {"cash": 25000.0, "positions": {"600685": pos_t0}})

    res_up = check_portfolio_risk_and_update(price_map={"600685": 22.4})
    assert res_up["alerts"] == []
    pos_up = read_json_safe(str(pf_file))["positions"]["600685"]
    assert pos_up["breakeven_locked"] is True
    assert pos_up["stop_loss_price"] == 20.0

    # 3. 价格继续回落至 21.0 (+5%)：止损仍单调锁定在 20.0，不触发止损且不封顶
    res_mid = check_portfolio_risk_and_update(price_map={"600685": 21.0})
    assert res_mid["alerts"] == []
    assert read_json_safe(str(pf_file))["positions"]["600685"]["stop_loss_price"] == 20.0

    # 4. 回落至 19.95 (<= 成本 20.0)：触发保本止损，且标记 is_breakeven=True
    res_be = check_portfolio_risk_and_update(price_map={"600685": 19.95})
    assert len(res_be["alerts"]) == 1
    be_alert = res_be["alerts"][0]
    assert be_alert["type"] == "STOP_LOSS"
    assert be_alert["is_breakeven"] is True

    # 5. 通过 job_intraday_monitor 派发：发送保本卡片，且绝不记入单票冷静期或账户连亏计数
    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    lock_file = str(tmp_path / "portfolio" / "cooldown_locks.json")
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(tmp_path / "portfolio"))
    monkeypatch.setattr(daemon.settings, "DB_FILE", str(tmp_path / "portfolio.db"))
    monkeypatch.setattr(daemon.settings, "COOLDOWN_LOCKS_FILE", lock_file)
    monkeypatch.setattr(daemon.settings, "INTRADAY_HEARTBEAT_ENABLED", False)
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.utils.market_time.is_trading_time", lambda now=None: True)
    monkeypatch.setattr("src.risk.monitor.check_portfolio_risk_and_update", lambda: res_be)

    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append(card) or True)

    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 1
    assert "保本止损离场提醒" in sent_cards[0]["card"]["header"]["title"]["content"]
    assert get_active_cooldown_codes(lock_file=lock_file) == {}
    guard = check_account_stoploss_guard(lock_file=lock_file)
    assert guard["loss_count"] == 0
    assert guard["triggered"] is False


def test_b2_account_stoploss_guard_pauses_buys_but_keeps_sells(monkeypatch, tmp_path):
    """验证 B2：近 15 交易日亏损离场 >= 2 次时，09:12 与 09:26 暂停新开仓并提示护栏，但不阻塞既有卖出。"""
    lock_file = str(tmp_path / "portfolio" / "cooldown_locks.json")

    # 保本离场 (pnl_pct >= 0) 不计入亏损离场
    assert record_account_loss_exit("600001", "BREAKEVEN", pnl_pct=0.0, trade_date="2026-12-01", lock_file=lock_file) is None
    assert check_account_stoploss_guard(as_of_date="2026-12-14", lock_file=lock_file)["loss_count"] == 0

    # 记录 2 次真实亏损离场（且同日同标的去重）
    record_account_loss_exit("600685", "INTRADAY_STOP_LOSS", pnl_pct=-0.082, trade_date="2026-12-08", lock_file=lock_file)
    record_account_loss_exit("600685", "INTRADAY_STOP_LOSS", pnl_pct=-0.085, trade_date="2026-12-08", lock_file=lock_file)
    assert check_account_stoploss_guard(as_of_date="2026-12-14", lock_file=lock_file)["triggered"] is False

    record_account_loss_exit("300450", "EOD_BREAKDOWN_CMF", pnl_pct=-0.041, trade_date="2026-12-11", lock_file=lock_file)
    guard_res = check_account_stoploss_guard(as_of_date="2026-12-14", lock_file=lock_file)
    assert guard_res["triggered"] is True
    assert guard_res["loss_count"] == 2

    # 接入 job_weekly_decision：已有持仓 600690 跌出缓冲带应照常生成 SELL，但绝不生成新 BUY
    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    monkeypatch.setattr(daemon.settings, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(tmp_path / "portfolio"))
    monkeypatch.setattr(daemon.settings, "PENDING_ORDERS_FILE", str(tmp_path / "portfolio" / "pending_orders.json"))
    monkeypatch.setattr(daemon.settings, "LIVE_PORTFOLIO_FILE", str(tmp_path / "portfolio" / "live_portfolio.json"))
    monkeypatch.setattr(daemon.settings, "COOLDOWN_LOCKS_FILE", lock_file)
    monkeypatch.setattr(daemon.settings, "DB_FILE", str(tmp_path / "portfolio.db"))
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda stocks, timeout=4.0: {"status": "EMPTY", "items": [], "errors": []},
    )

    class FixedDate(dt.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 14)

    monkeypatch.setattr("src.scheduler.daemon.datetime.date", FixedDate)

    atomic_write_json(str(tmp_path / "index_status.json"), {
        "status": "NORMAL",
        "freeze_buying": False,
        "market_light": {"light": "GREEN", "target_positions": 2, "max_position_limit": 1.0, "freeze_buying": False},
    })
    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {
        "cash": 25000.0,
        "positions": {
            "600690": {
                "name": "海尔智家",
                "industry": "家用电器",
                "cost_price": 25.0,
                "current_price": 24.5,
                "stop_loss_price": 23.0,
                "total_shares": 1000,
                "available_shares": 1000,
            }
        },
    })
    mock_cands = [
        {"rank": 1, "code": "000612", "name": "焦作万方", "status": "✅ 选入组合 (Top-1)", "price": 10.0, "industry": "有色金属", "score": 0.09},
        {"rank": 2, "code": "300302", "name": "同有科技", "status": "✅ 跨行业选入 (Top-2)", "price": 18.0, "industry": "计算机", "score": 0.08},
        {"rank": 120, "code": "600690", "name": "海尔智家", "status": "备选池 (Rank 120)", "price": 24.5, "industry": "家用电器", "score": 0.001},
    ]
    monkeypatch.setattr("src.strategy.prediction_service.run_cross_sectional_prediction", lambda **kw: mock_cands)

    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append(card) or True)

    summary, metrics = daemon.job_weekly_decision()
    assert metrics["账户连亏护栏"] == "🛡️ 暂停新开仓"
    pending = read_json_safe(daemon.settings.PENDING_ORDERS_FILE, {})
    assert pending["account_guard_warning"]
    actions = [o["action"] for o in pending["orders"]]
    assert "SELL" in actions
    assert "BUY" not in actions
    assert len(sent_cards) == 1
    assert "账户级连亏冷却护栏" in sent_cards[0]["card"]["elements"][0]["text"]["content"]

    # 09:26 终审卡片也透传护栏提示
    daemon.job_weekly_rebalance()
    assert len(sent_cards) == 2
    assert "账户级连亏冷却护栏" in sent_cards[1]["card"]["elements"][0]["text"]["content"]


def test_c_cashflow_quality_admission_gate():
    """验证 C：经营现金流/总资产 < -4% 在批量过滤与单股 Check-Ticker 体检中均被拦截，缺失中性放行。"""
    base = {
        "price": 15.0,
        "amount_20d_rank_pct": 0.4,
        "list_days": 400,
        "amplitude_5d_rank_pct": 0.5,
        "volume": 10000.0,
        "amount": 150000.0,
        "debt_to_assets": 0.40,
        "goodwill_to_net_assets": 0.05,
        "is_consecutive_loss": False,
    }
    df = pd.DataFrame([
        {**base, "code": "600101", "name": "健康现金流", "cashflow_to_assets": 0.03},
        {**base, "code": "600102", "name": "边界合格股", "cashflow_to_assets": -0.04},
        {**base, "code": "600103", "name": "缺失中性股", "cashflow_to_assets": np.nan},
        {**base, "code": "600104", "name": "失血排雷股", "cashflow_to_assets": -0.08},
    ])
    admitted = apply_universe_admission_gates(df)
    assert set(admitted["code"].tolist()) == {"600101", "600102", "600103"}

    diag_fail = check_hard_filters({**base, "code": "600104", "name": "失血排雷股", "cashflow_to_assets": -0.08})
    assert diag_fail["passed"] is False
    cfa_chk = next(c for c in diag_fail["checks"] if c["field"] == "cashflow_to_assets")
    assert cfa_chk["status"] == "fail"
    assert "经营现金流失血" in cfa_chk["reason"]

    diag_na = check_hard_filters({**base, "code": "600103", "name": "缺失中性股"})
    assert diag_na["passed"] is True
    cfa_na = next(c for c in diag_na["checks"] if c["field"] == "cashflow_to_assets")
    assert cfa_na["status"] == "pass"


def test_p1_model_guardian_classification_and_weekend_integration(monkeypatch, tmp_path):
    """验证 P1：模型健康哨兵三态分类、端到端流式 RankIC 计算以及低内存云主机周日巡检集成。"""
    # 1. 纯函数三态判定
    h = classify_model_health([
        {"date": "2026-11-16", "rank_ic": 0.04, "samples": 100},
        {"date": "2026-11-23", "rank_ic": 0.03, "samples": 100},
        {"date": "2026-11-30", "rank_ic": -0.01, "samples": 100},
        {"date": "2026-12-07", "rank_ic": 0.05, "samples": 100},
    ])
    assert h["status"] == "healthy"
    assert h["needs_retrain"] is False

    w = classify_model_health([
        {"date": "2026-11-16", "rank_ic": 0.03, "samples": 100},
        {"date": "2026-11-23", "rank_ic": -0.005, "samples": 100},
        {"date": "2026-11-30", "rank_ic": -0.002, "samples": 100},
        {"date": "2026-12-07", "rank_ic": 0.02, "samples": 100},
    ])
    assert w["status"] == "watch"

    r = classify_model_health([
        {"date": "2026-11-16", "rank_ic": -0.02, "samples": 100},
        {"date": "2026-11-23", "rank_ic": -0.01, "samples": 100},
        {"date": "2026-11-30", "rank_ic": -0.03, "samples": 100},
        {"date": "2026-12-07", "rank_ic": 0.01, "samples": 100},
    ])
    assert r["status"] == "retired"
    assert r["needs_retrain"] is True

    card = build_model_guardian_card("2026-12-14", "retired", r["mean_rank_ic"], r["weekly_ics"])
    assert card["card"]["header"]["template"] == "red"
    assert "sync_and_retrain_local.py" in card["card"]["elements"][0]["text"]["content"]

    # 2. 合成面板 + 轻量 LightGBM 模型端到端流式 RankIC 评估
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-08-01", periods=55)
    rows = []
    for i in range(30):
        code = f"600{i:03d}"
        price = 10.0 + i * 0.2
        for d in dates:
            ret = float(rng.normal(0.001, 0.02))
            open_p = max(1.0, price * (1.0 + float(rng.normal(0.0, 0.005))))
            close_p = max(1.0, open_p * (1.0 + ret))
            hi = max(open_p, close_p) * 1.01
            lo = min(open_p, close_p) * 0.99
            rows.append({
                "code": code,
                "date": d.strftime("%Y-%m-%d"),
                "open": round(open_p, 3),
                "high": round(hi, 3),
                "low": round(lo, 3),
                "close": round(close_p, 3),
                "volume": 100000.0 + i * 1000.0,
                "amount": close_p * (100000.0 + i * 1000.0),
                "industry": "电子" if i % 2 == 0 else "机械设备",
            })
            price = close_p

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(data_dir / "kline_panel.parquet", index=False)

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_file = models_dir / "lgb_model.txt"
    X_tr = pd.DataFrame({"ret_5d": rng.normal(0, 1, 80), "ret_20d": rng.normal(0, 1, 80)})
    y_tr = pd.Series(0.5 * X_tr["ret_5d"] - 0.2 * X_tr["ret_20d"] + rng.normal(0, 0.1, 80))
    m = QuantLGBModel()
    m.train(X_tr, y_tr, num_boost_round=10)
    m.save(str(model_file))

    out_json = tmp_path / "model_health.json"
    rep = evaluate_model_health(
        data_dir=str(data_dir),
        model_path=str(model_file),
        lookback_weeks=4,
        output_path=str(out_json),
        min_samples_per_date=10,
    )
    assert rep["status"] in ("healthy", "watch", "retired")
    assert rep["weeks_evaluated"] == 4
    assert out_json.exists()

    # 3. 集成进 job_weekend_retrain：低内存跳过重训时仍执行哨兵并在 retired 时推送飞书提醒
    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    monkeypatch.setattr(daemon.settings, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(daemon.settings, "MODELS_DIR", str(models_dir))
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(tmp_path / "portfolio"))
    monkeypatch.setattr(daemon.settings, "LIVE_PORTFOLIO_FILE", str(tmp_path / "portfolio" / "live_portfolio.json"))
    monkeypatch.setattr(daemon.settings, "DB_FILE", str(tmp_path / "portfolio.db"))
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)
    monkeypatch.setattr("src.scheduler.daemon.get_system_total_ram_mb", lambda: 1707.0)
    monkeypatch.setattr(
        "src.models.guardian.evaluate_model_health",
        lambda **kw: {
            **r,
            "evaluated_at": "2026-12-14 20:00:00",
        },
    )
    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append(card) or True)

    summary, metrics = daemon.job_weekend_retrain()
    assert metrics["重训状态"] == "已跳过 (低内存保护)"
    assert "RETIRED" in metrics["模型健康状态"]
    assert metrics["近4周RankIC"] == f"{r['mean_rank_ic']:+.4f}"
    assert len(sent_cards) == 1
    assert "模型健康哨兵预警" in sent_cards[0]["card"]["header"]["title"]["content"]


def test_red_melt_tighten_never_lowers_breakeven_stop(monkeypatch, tmp_path):
    """验证红灯 -4% 收紧止损遵守单调铁律：绝不反向拉低已锁定的 A2 保本止损价 (0%)。"""
    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    monkeypatch.setattr(daemon.settings, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(tmp_path / "portfolio"))
    monkeypatch.setattr(daemon.settings, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(daemon.settings, "LIVE_PORTFOLIO_FILE", str(tmp_path / "portfolio" / "live_portfolio.json"))
    monkeypatch.setattr(daemon.settings, "EOD_EXIT_PLAN_FILE", str(tmp_path / "portfolio" / "eod_exit_plan.json"))
    monkeypatch.setattr(daemon.settings, "DB_FILE", str(tmp_path / "portfolio.db"))
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: True)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda targets, timeout=4.0: {"status": "EMPTY", "items": [], "errors": []},
    )

    # 600685 已锁定保本止损 (cost=20.0, stop=20.0, breakeven_locked=True)，且逆势站上 MA5/MA20 且市值 < 3万
    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {
        "cash": 25000.0,
        "positions": {
            "600685": {
                "name": "中船防务",
                "cost_price": 20.0,
                "current_price": 22.5,
                "stop_loss_price": 20.0,
                "breakeven_locked": True,
                "breakeven_stop_pct": 0.0,
                "total_shares": 1000,
                "available_shares": 1000,
                "ma5": 22.0,
                "ma20": 21.0,
            }
        },
    })
    monkeypatch.setattr(
        "src.risk.circuit_breaker.update_circuit_breaker_status",
        lambda: {
            "date": "2026-12-14",
            "status": "FULL_MELT",
            "freeze_buying": True,
            "max_position_limit": 0.5,
            "market_light": {"light": "RED"},
            "cyb_index": {"close": 2000.0, "ma20": 2100.0},
        },
    )

    daemon.job_circuit_breaker_check()
    updated = read_json_safe(daemon.settings.LIVE_PORTFOLIO_FILE, {})
    pos = updated["positions"]["600685"]
    assert pos["stop_loss_price"] == 20.0
    assert pos.get("breakeven_locked") is True
    assert pos.get("tightened_stop_loss_pct") is None

