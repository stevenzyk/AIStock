import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.risk.cooldown_lock import get_active_cooldown_codes, is_symbol_in_cooldown, record_symbol_cooldown
from src.risk.holding_health import evaluate_holdings_eod_health
from src.risk.monitor import check_portfolio_risk_and_update
from src.strategy.buffer_zone import evaluate_buffer_zone_rebalancing
from src.notify.feishu import (
    build_eod_auction_exit_card,
    build_eod_holding_health_card,
    build_stop_loss_near_card,
)
from src.storage.json_storage import atomic_write_json, read_json_safe


def _make_hist_df(code: str, closes, *, clv_bias: float = 0.5) -> pd.DataFrame:
    """构造单股历史 OHLCV，通过 clv_bias 控制 CMF-20 正负（>0 净流入，<0 净流出）。"""
    dates = pd.bdate_range("2026-10-01", periods=len(closes))
    rows = []
    for d, c in zip(dates, closes):
        hi = c * 1.03
        lo = c * 0.97
        # 调整 close 在 [lo, hi] 内位置以精确控制 CLV 方向，同时保持收盘价等于目标值
        if clv_bias < 0:
            hi = c * 1.06
            lo = c * 0.995
        elif clv_bias > 0:
            hi = c * 1.005
            lo = c * 0.94
        rows.append({
            "code": code,
            "date": d.strftime("%Y-%m-%d"),
            "open": c,
            "high": hi,
            "low": lo,
            "close": c,
            "volume": 1_000_000.0,
            "turn": 2.0,
        })
    return pd.DataFrame(rows)


def test_intraday_three_state_stop_loss_near_edge_trigger_and_hysteresis(monkeypatch, tmp_path):
    from src.config import get_settings

    settings = get_settings()
    pf_file = tmp_path / "live_portfolio.json"
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "LIVE_PORTFOLIO_FILE", str(pf_file))
    monkeypatch.setattr(settings, "LOG_DIR", str(log_dir))
    monkeypatch.setattr(settings, "LOGS_DIR", str(log_dir))
    monkeypatch.setattr(settings, "STOP_LOSS_THRESHOLD", -0.08)
    monkeypatch.setattr(settings, "STOP_LOSS_NEAR_RATIO", 0.8)

    atomic_write_json(str(pf_file), {
        "cash": 25000.0,
        "positions": {
            "600685": {
                "name": "中船防务",
                "cost_price": 100.0,
                "current_price": 99.0,
                "stop_loss_price": 92.0,
                "total_shares": 200,
                "available_shares": 200,
                "lock_status": "UNLOCKED",
            }
        },
    })

    # 1. SAFE -> NEAR：首次触发 STOP_LOSS_NEAR (-6.5% <= -6.4%)
    res1 = check_portfolio_risk_and_update(price_map={"600685": 93.5})
    assert len(res1["alerts"]) == 1
    assert res1["alerts"][0]["type"] == "STOP_LOSS_NEAR"
    assert read_json_safe(str(pf_file))["positions"]["600685"]["stop_alert_state"] == "NEAR"

    # 2. 留在 NEAR 区 (-6.6%) 再次轮询：边沿去重，绝不重复刷屏
    res2 = check_portfolio_risk_and_update(price_map={"600685": 93.4})
    assert res2["alerts"] == []

    # 3. 微弱反弹到 -6.1%（仍在 0.5% 迟滞带内）：维持 NEAR，再跌回 -6.5% 也不重复刷屏
    check_portfolio_risk_and_update(price_map={"600685": 93.9})
    assert read_json_safe(str(pf_file))["positions"]["600685"]["stop_alert_state"] == "NEAR"
    assert check_portfolio_risk_and_update(price_map={"600685": 93.5})["alerts"] == []

    # 4. 明确反弹回 -5.0% -> 重置 SAFE，再跌到 -6.5% 可重新触发黄牌
    check_portfolio_risk_and_update(price_map={"600685": 95.0})
    assert read_json_safe(str(pf_file))["positions"]["600685"]["stop_alert_state"] == "SAFE"
    res4 = check_portfolio_risk_and_update(price_map={"600685": 93.5})
    assert len(res4["alerts"]) == 1 and res4["alerts"][0]["type"] == "STOP_LOSS_NEAR"

    # 5. 跌穿 -8.2% -> BREACH 并触发刚性 STOP_LOSS
    res5 = check_portfolio_risk_and_update(price_map={"600685": 91.8})
    assert any(a["type"] == "STOP_LOSS" for a in res5["alerts"])
    assert read_json_safe(str(pf_file))["positions"]["600685"]["stop_alert_state"] == "BREACH"

    near_card = build_stop_loss_near_card("600685", "中船防务", -0.065, 93.5, 92.0, -0.08)
    assert near_card["card"]["header"]["template"] == "orange"
    assert "逼近止损黄牌预警" in near_card["card"]["header"]["title"]["content"]


def test_eod_holding_health_distinguishes_washout_vs_distribution_and_news_veto(tmp_path):
    # A: 破 MA20 + 资金净流出 (CMF20 < -0.05) -> HIGH_RISK
    df_a = _make_hist_df("600001", [20.0] * 25 + [18.0], clv_bias=-1.0)
    # B: 破 MA20 但资金净流入 (缩量洗盘) -> WATCH（严防洗盘误杀）
    df_b = _make_hist_df("600002", [20.0] * 25 + [19.0], clv_bias=+1.0)
    # C: 技术健康但 24h 立案调查公告 -> HIGH_RISK (EOD_NEWS_VETO)
    df_c = _make_hist_df("600003", [20.0] * 25 + [21.0], clv_bias=+1.0)
    # D: 一切健康 -> HEALTHY
    df_d = _make_hist_df("600004", [20.0] * 25 + [21.5], clv_bias=+1.0)
    hist_df = pd.concat([df_a, df_b, df_c, df_d], ignore_index=True)

    positions = {
        "600001": {"name": "破位派发股", "cost_price": 19.5, "current_price": 18.0, "total_shares": 200},
        "600002": {"name": "洗盘观察股", "cost_price": 19.5, "current_price": 19.0, "total_shares": 200},
        "600003": {"name": "黑天鹅公告股", "cost_price": 20.0, "current_price": 21.0, "total_shares": 200},
        "600004": {"name": "健康持仓股", "cost_price": 20.0, "current_price": 21.5, "total_shares": 200},
    }
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    news_ev = {
        "status": "AVAILABLE",
        "items": [
            {"code": "600003", "title": "关于收到中国证监会立案调查告知书的公告", "publish_time": now_str, "source": "cninfo"}
        ],
        "errors": [],
    }
    res = evaluate_holdings_eod_health(
        positions,
        data_dir=str(tmp_path),
        date_str="2026-12-14",
        market_light="GREEN",
        news_evidence=news_ev,
        history_df=hist_df,
    )
    by_code = {it["code"]: it for it in res["items"]}
    assert by_code["600001"]["level"] == "HIGH_RISK"
    assert by_code["600002"]["level"] == "WATCH"
    assert "洗盘观察" in " ".join(by_code["600002"]["reasons"])
    assert by_code["600003"]["level"] == "HIGH_RISK"
    assert by_code["600004"]["level"] == "HEALTHY"

    exit_codes = {ex["code"] for ex in res["high_risk_exits"]}
    assert exit_codes == {"600001", "600003"}

    card = build_eod_holding_health_card("2026-12-14", "GREEN", res["items"])
    assert card["card"]["header"]["template"] == "red"
    assert "高危 2 只" in card["card"]["elements"][0]["text"]["content"]
    assert "09:15" in card["card"]["elements"][0]["text"]["content"]

    auc_card = build_eod_auction_exit_card("2026-12-14", res["high_risk_exits"])
    assert auc_card["card"]["header"]["template"] == "red"
    assert "600001" in auc_card["card"]["elements"][0]["text"]["content"]
    assert "600003" in auc_card["card"]["elements"][0]["text"]["content"]


def test_cooldown_lock_lifecycle_and_daemon_eod_to_auction_linkage(monkeypatch, tmp_path):
    from src.scheduler.daemon import QuantDaemon
    from src.scheduler.task_tracker import TaskExecutionTracker

    lock_file = str(tmp_path / "cooldown_locks.json")
    rec = record_symbol_cooldown("600685", reason="INTRADAY_STOP_LOSS", cooldown_days=5, trade_date="2026-12-14", lock_file=lock_file)
    assert rec is not None and rec["unlock_date"] > "2026-12-14"
    assert is_symbol_in_cooldown("600685", as_of_date="2026-12-15", lock_file=lock_file) is True
    assert is_symbol_in_cooldown("600685", as_of_date="2027-01-10", lock_file=lock_file) is False
    # 过期清理验证
    assert get_active_cooldown_codes(as_of_date="2027-01-10", lock_file=lock_file) == {}

    # 验证 18:00 体检写入 eod_exit_plan.json -> 次日 09:15 推送强平提醒并自动写冷静期锁 + 清空计划
    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    monkeypatch.setattr(daemon.settings, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(tmp_path / "portfolio"))
    monkeypatch.setattr(daemon.settings, "DATA_DIR", str(tmp_path / "data"))
    Path(daemon.settings.PORTFOLIO_DIR).mkdir(parents=True, exist_ok=True)
    Path(daemon.settings.DATA_DIR).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(daemon.settings, "LIVE_PORTFOLIO_FILE", str(tmp_path / "portfolio" / "live_portfolio.json"))
    monkeypatch.setattr(daemon.settings, "EOD_EXIT_PLAN_FILE", str(tmp_path / "portfolio" / "eod_exit_plan.json"))
    monkeypatch.setattr(daemon.settings, "COOLDOWN_LOCKS_FILE", str(tmp_path / "portfolio" / "cooldown_locks.json"))
    monkeypatch.setattr(daemon.settings, "DB_FILE", str(tmp_path / "portfolio.db"))
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)

    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {
        "cash": 25000.0,
        "positions": {
            "600001": {"name": "破位派发股", "cost_price": 19.5, "current_price": 18.0, "total_shares": 200, "available_shares": 200}
        },
    })
    df_a = _make_hist_df("600001", [20.0] * 25 + [18.0], clv_bias=-1.0)
    df_a.to_parquet(Path(daemon.settings.DATA_DIR) / "kline_panel.parquet", index=False)

    monkeypatch.setattr(
        "src.risk.circuit_breaker.update_circuit_breaker_status",
        lambda: {"date": "2026-12-14", "status": "BULL_SAFE", "freeze_buying": False, "max_position_limit": 1.0, "market_light": {"light": "GREEN"}},
    )
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda targets, timeout=4.0: {"status": "EMPTY", "items": [], "errors": []},
    )
    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append((card, kw)) or True)

    _, cb_metrics = daemon.job_circuit_breaker_check()
    assert cb_metrics["盘后体检高危数"] == 1
    assert len(sent_cards) == 1
    assert "18:00 持仓盘后体检·高危预警" in sent_cards[0][0]["card"]["header"]["title"]["content"]
    eod_plan = read_json_safe(daemon.settings.EOD_EXIT_PLAN_FILE, {})
    assert len(eod_plan["exits"]) == 1 and eod_plan["exits"][0]["code"] == "600001"

    # 次日 09:15 集合竞价下发离场提醒卡 + 清空计划 + 写入冷静期锁
    sent_cards.clear()
    _, auc_metrics = daemon.job_next_day_auction()
    assert auc_metrics["强平/防守指令数"] == 1
    assert len(sent_cards) == 1
    assert "09:15 高危持仓集合竞价离场提醒" in sent_cards[0][0]["card"]["header"]["title"]["content"]
    assert read_json_safe(daemon.settings.EOD_EXIT_PLAN_FILE, {})["exits"] == []
    assert is_symbol_in_cooldown("600001", lock_file=daemon.settings.COOLDOWN_LOCKS_FILE) is True


def test_buffer_zone_joint_rerank_prevents_sell_high_buy_low_and_respects_veto():
    # B(rank 1, 电子) 保留；A(rank 18, 军工, score=0.07) 跌出 Top-15，但跨行业替补 C(机械) score 仅 0.04 < 0.07 -> 保留 A
    rankings = {
        "B": {"rank": 1, "code": "B", "industry": "电子", "score": 0.12},
        "A": {"rank": 18, "code": "A", "industry": "国防军工", "score": 0.07},
    }
    scored = [
        {"rank": 1, "code": "B", "industry": "电子", "score": 0.12},
        {"rank": 2, "code": "D", "industry": "电子", "score": 0.11},  # 同行业被互斥跳过
        {"rank": 10, "code": "C", "industry": "机械设备", "score": 0.04},  # 跨行业但得分不如旧仓 A
    ]
    res = evaluate_buffer_zone_rebalancing(
        current_holdings=["B", "A"],
        market_rankings=rankings,
        scored_candidates=scored,
        max_positions=2,
    )
    assert set(res["holds"]) == {"B", "A"}
    assert res["sells"] == []
    assert res["buys"] == []

    # 若 B 触发 24h 负向公告一票否决 (VETO_BUY)，即使 rank=1 也强制卖出（mfs 覆盖缓冲带）
    rankings_veto = {
        "B": {"rank": 1, "code": "B", "industry": "电子", "score": 0.12, "risk_override": "VETO_BUY"},
    }
    res_v = evaluate_buffer_zone_rebalancing(
        current_holdings=["B"],
        market_rankings=rankings_veto,
        scored_candidates=[{"rank": 2, "code": "C", "industry": "机械设备", "score": 0.05}],
        max_positions=1,
    )
    assert res_v["sells"] == ["B"]
    assert res_v["holds"] == []


def test_holding_defensive_branch_option_a_cmf20_washout_guard():
    from src.risk.monitor import evaluate_holding_defensive_branch

    # 1. 破位但资金未净流出 (CMF20=+0.63 >= -0.05) -> 防洗盘暂不清仓，收紧止损至 -4%
    r_wash = evaluate_holding_defensive_branch("600685", close=22.98, ma5=24.14, ma20=24.18, holding_market_value=4596.0, cmf20=0.63)
    assert r_wash["action"] == "HOLD_TIGHTEN_STOP_LOSS"
    assert r_wash["new_stop_loss_pct"] == -0.04
    assert r_wash["washout_guard"] is True
    assert "CMF20=+0.63" in r_wash["description"]

    # 2. 破位且资金净流出 (CMF20=-0.12 < -0.05) -> 集合竞价全额清仓
    r_dist = evaluate_holding_defensive_branch("600685", close=22.98, ma5=24.14, ma20=24.18, holding_market_value=4596.0, cmf20=-0.12)
    assert r_dist["action"] == "AUCTION_CLEAR"
    assert r_dist["washout_guard"] is False
    assert "资金净流出" in r_dist["description"]

    # 3. CMF20 缺失 -> 保守兜底集合竞价清仓
    r_none = evaluate_holding_defensive_branch("600685", close=22.98, ma5=24.14, ma20=24.18, holding_market_value=4596.0, cmf20=None)
    assert r_none["action"] == "AUCTION_CLEAR"
    assert r_none["washout_guard"] is False


def test_circuit_breaker_card_shows_three_indices_and_exec_window():
    from src.notify.feishu import build_circuit_breaker_card

    indices = {
        "sh_index": {"close": 3583.72, "ma20": 3627.47, "is_melted": True, "change_pct": 0.14},
        "sz_index": {"close": 10437.28, "ma20": 10756.03, "is_melted": True, "change_pct": -1.73},
        "cyb_index": {"close": 2910.43, "ma20": 3022.93, "is_melted": True, "change_pct": -2.63},
    }
    ml = {"light": "RED", "score": 30.26, "limit_up_count": 65, "limit_down_count": 30, "limit_break_count": 22}
    card = build_circuit_breaker_card(
        date_str="2026-12-24",
        index_close=2910.43,
        index_ma20=3022.93,
        actions=[{
            "stock_code": "600685",
            "name": "中船防务",
            "action": "HOLD_TIGHTEN_STOP_LOSS",
            "washout_guard": True,
            "description": "资金未净流出，防洗盘暂不清仓",
        }],
        indices=indices,
        market_light=ml,
        exec_date_str="2026-12-25",
    )
    body = card["card"]["elements"][0]["text"]["content"]
    assert "核算基准日**: 2026-12-24 盘后 | **执行窗口**: 今日 (2026-12-25) 09:15–09:25 集合竞价" in body
    assert "上证指数" in body and "3583.72" in body and "3627.47" in body
    assert "深证成指" in body and "10437.28" in body and "10756.03" in body
    assert "创业板综指" in body and "2910.43" in body and "3022.93" in body
    assert "30.3 分" in body and "涨停 65 / 跌停 30 / 炸板 22" in body
    assert "新买入全面冻结 (0%)" in body and "上限 50%" in body
    assert "提级风控至 -4%（防洗盘暂不清仓）" in body


def test_red_light_washout_stock_unified_between_1800_and_0915(monkeypatch, tmp_path):
    from src.scheduler.daemon import QuantDaemon
    from src.scheduler.task_tracker import TaskExecutionTracker

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    monkeypatch.setattr(daemon.settings, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(tmp_path / "portfolio"))
    monkeypatch.setattr(daemon.settings, "DATA_DIR", str(tmp_path / "data"))
    Path(daemon.settings.PORTFOLIO_DIR).mkdir(parents=True, exist_ok=True)
    Path(daemon.settings.DATA_DIR).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(daemon.settings, "LIVE_PORTFOLIO_FILE", str(tmp_path / "portfolio" / "live_portfolio.json"))
    monkeypatch.setattr(daemon.settings, "EOD_EXIT_PLAN_FILE", str(tmp_path / "portfolio" / "eod_exit_plan.json"))
    monkeypatch.setattr(daemon.settings, "COOLDOWN_LOCKS_FILE", str(tmp_path / "portfolio" / "cooldown_locks.json"))
    monkeypatch.setattr(daemon.settings, "DB_FILE", str(tmp_path / "portfolio.db"))
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)

    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {
        "cash": 33287.9,
        "positions": {
            "600685": {
                "name": "中船防务",
                "cost_price": 23.65,
                "current_price": 22.98,
                "stop_loss_price": 21.76,
                "total_shares": 200,
                "available_shares": 200,
            }
        },
    })
    df_wash = _make_hist_df("600685", [24.2] * 25 + [22.98], clv_bias=+1.0)
    df_wash.to_parquet(Path(daemon.settings.DATA_DIR) / "kline_panel.parquet", index=False)

    red_cb = {
        "date": "2026-12-24",
        "status": "FULL_MELT",
        "freeze_buying": True,
        "max_position_limit": 0.5,
        "sh_index": {"code": "000001.SH", "close": 3583.72, "ma20": 3627.47, "is_melted": True, "change_pct": 0.14},
        "sz_index": {"code": "399001.SZ", "close": 10437.28, "ma20": 10756.03, "is_melted": True, "change_pct": -1.73},
        "cyb_index": {"code": "399102.SZ", "close": 2910.43, "ma20": 3022.93, "is_melted": True, "change_pct": -2.63},
        "market_light": {"light": "RED", "score": 30.26, "limit_up_count": 65, "limit_down_count": 30, "limit_break_count": 22},
    }
    monkeypatch.setattr("src.risk.circuit_breaker.update_circuit_breaker_status", lambda: red_cb)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda targets, timeout=4.0: {"status": "EMPTY", "items": [], "errors": []},
    )
    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append((card, kw)) or True)

    _, cb_metrics = daemon.job_circuit_breaker_check()
    assert cb_metrics["盘后体检高危数"] == 0
    assert "新买 0% / 存量防守 50%" in cb_metrics["总仓位上限"]
    assert "上证 3583.72<3627.47(破)" in cb_metrics["三大指数 20MA"]

    eod_body = sent_cards[0][0]["card"]["elements"][0]["text"]["content"]
    assert "上证指数" in eod_body and "深证成指" in eod_body and "创业板综指" in eod_body
    assert "大盘红灯下硬止损已收紧至 ¥22.70" in eod_body

    live_after = read_json_safe(daemon.settings.LIVE_PORTFOLIO_FILE, {})
    assert live_after["positions"]["600685"]["stop_loss_price"] == 22.70
    assert live_after["positions"]["600685"]["tightened_stop_loss_pct"] == -0.04

    def_plan = read_json_safe(str(tmp_path / "portfolio" / "defensive_plan.json"), {})
    assert def_plan["actions"][0]["action"] == "HOLD_TIGHTEN_STOP_LOSS"
    assert def_plan["actions"][0]["washout_guard"] is True
    assert "sh_index" in def_plan["indices"] and "sz_index" in def_plan["indices"]

    # 次日 09:15 卡片不再提示清仓，且完整展示三大指数
    sent_cards.clear()
    daemon.job_next_day_auction()
    assert len(sent_cards) == 1
    auc_body = sent_cards[0][0]["card"]["elements"][0]["text"]["content"]
    assert "集合竞价全额清仓" not in auc_body
    assert "防洗盘暂不清仓" in auc_body
    assert "上证指数" in auc_body and "深证成指" in auc_body and "创业板综指" in auc_body


def test_red_light_distribution_stock_dedups_0915_cards(monkeypatch, tmp_path):
    from src.scheduler.daemon import QuantDaemon
    from src.scheduler.task_tracker import TaskExecutionTracker

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    monkeypatch.setattr(daemon.settings, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(tmp_path / "portfolio"))
    monkeypatch.setattr(daemon.settings, "DATA_DIR", str(tmp_path / "data"))
    Path(daemon.settings.PORTFOLIO_DIR).mkdir(parents=True, exist_ok=True)
    Path(daemon.settings.DATA_DIR).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(daemon.settings, "LIVE_PORTFOLIO_FILE", str(tmp_path / "portfolio" / "live_portfolio.json"))
    monkeypatch.setattr(daemon.settings, "EOD_EXIT_PLAN_FILE", str(tmp_path / "portfolio" / "eod_exit_plan.json"))
    monkeypatch.setattr(daemon.settings, "COOLDOWN_LOCKS_FILE", str(tmp_path / "portfolio" / "cooldown_locks.json"))
    monkeypatch.setattr(daemon.settings, "DB_FILE", str(tmp_path / "portfolio.db"))
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)

    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {
        "cash": 25000.0,
        "positions": {
            "600001": {"name": "破位派发股", "cost_price": 19.5, "current_price": 18.0, "total_shares": 200, "available_shares": 200}
        },
    })
    df_dist = _make_hist_df("600001", [20.0] * 25 + [18.0], clv_bias=-1.0)
    df_dist.to_parquet(Path(daemon.settings.DATA_DIR) / "kline_panel.parquet", index=False)

    red_cb = {
        "date": "2026-12-24",
        "status": "FULL_MELT",
        "freeze_buying": True,
        "max_position_limit": 0.5,
        "sh_index": {"code": "000001.SH", "close": 3583.72, "ma20": 3627.47, "is_melted": True},
        "sz_index": {"code": "399001.SZ", "close": 10437.28, "ma20": 10756.03, "is_melted": True},
        "cyb_index": {"code": "399102.SZ", "close": 2910.43, "ma20": 3022.93, "is_melted": True},
        "market_light": {"light": "RED", "score": 25.0},
    }
    monkeypatch.setattr("src.risk.circuit_breaker.update_circuit_breaker_status", lambda: red_cb)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda targets, timeout=4.0: {"status": "EMPTY", "items": [], "errors": []},
    )
    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append((card, kw)) or True)

    daemon.job_circuit_breaker_check()
    def_plan = read_json_safe(str(tmp_path / "portfolio" / "defensive_plan.json"), {})
    eod_plan = read_json_safe(daemon.settings.EOD_EXIT_PLAN_FILE, {})
    assert def_plan["actions"][0]["action"] == "AUCTION_CLEAR"
    assert len(eod_plan["exits"]) == 1

    # 次日 09:15 仅下发 1 张场景 4 熔断清仓卡（不重复发场景 5 卡），但冷静期锁仍落盘且 eod_exit_plan 清空
    sent_cards.clear()
    _, auc_metrics = daemon.job_next_day_auction()
    assert len(sent_cards) == 1
    assert "大盘系统性熔断启动" in sent_cards[0][0]["card"]["header"]["title"]["content"]
    assert auc_metrics["强平/防守指令数"] == 1
    assert read_json_safe(daemon.settings.EOD_EXIT_PLAN_FILE, {})["exits"] == []
    assert is_symbol_in_cooldown("600001", lock_file=daemon.settings.COOLDOWN_LOCKS_FILE) is True
