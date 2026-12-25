from src.risk.monitor import (
    evaluate_stop_loss_action,
    evaluate_index_circuit_breaker,
    evaluate_trailing_stop_profit,
    evaluate_holding_defensive_branch
)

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

def test_dual_index_circuit_breaker():
    from src.risk.monitor import evaluate_dual_index_circuit_breaker
    
    # 1. 全市场多头安全
    safe_res = evaluate_dual_index_circuit_breaker(sh_close=3300.0, sh_ma20=3200.0, cyb_close=2200.0, cyb_ma20=2100.0)
    assert safe_res["status"] == "BULL_SAFE"
    assert safe_res["is_melted"] is False
    assert safe_res["freeze_buying"] is False
    assert safe_res["max_position_limit"] == 1.0

    # 2. 上证跌破，创业板安全 (主板结构性走弱)
    sh_melt_res = evaluate_dual_index_circuit_breaker(sh_close=3100.0, sh_ma20=3200.0, cyb_close=2200.0, cyb_ma20=2100.0)
    assert sh_melt_res["status"] == "PARTIAL_MELT_SH"
    assert sh_melt_res["sh_melted"] is True
    assert sh_melt_res["cyb_melted"] is False
    assert sh_melt_res["max_position_limit"] == 0.7

    # 3. 创业板跌破，上证安全 (成长结构性走弱)
    cyb_melt_res = evaluate_dual_index_circuit_breaker(sh_close=3300.0, sh_ma20=3200.0, cyb_close=2000.0, cyb_ma20=2100.0)
    assert cyb_melt_res["status"] == "PARTIAL_MELT_CYB"
    assert cyb_melt_res["sh_melted"] is False
    assert cyb_melt_res["cyb_melted"] is True
    assert cyb_melt_res["max_position_limit"] == 0.7

    # 4. 双破 20MA (系统性共振熔断)
    full_melt_res = evaluate_dual_index_circuit_breaker(sh_close=3100.0, sh_ma20=3200.0, cyb_close=2000.0, cyb_ma20=2100.0)
    assert full_melt_res["status"] == "FULL_MELT"
    assert full_melt_res["is_full_melted"] is True
    assert full_melt_res["freeze_buying"] is True
    assert full_melt_res["max_position_limit"] == 0.5

def test_trailing_stop_profit():
    # 浮动盈利曾超 15% (最高达 24.0，成本 20.0，盈利 20%)，回撤 5% (当前价格 <= 22.8)
    action = evaluate_trailing_stop_profit(
        stock_code="300001",
        cost_price=20.0,
        current_price=22.7,
        highest_price=24.0
    )
    assert action["trigger"] is True
    assert action["mode"] == "TRAILING_TAKE_PROFIT"

def test_holding_defensive_branch_breakdown():
    # 大盘熔断时，个股跌破 20MA (共振破位)
    res = evaluate_holding_defensive_branch(
        stock_code="300001",
        close=18.0,
        ma5=18.5,
        ma20=19.0,
        holding_market_value=24000.0
    )
    assert res["action"] == "AUCTION_CLEAR" # 集合竞价全额清仓

def test_holding_defensive_branch_strong():
    # 大盘熔断时，个股仍高于 5MA/20MA (逆势走强)，市值 < 30,000，提级至 -4% 止损
    res = evaluate_holding_defensive_branch(
        stock_code="300001",
        close=22.0,
        ma5=21.5,
        ma20=20.0,
        holding_market_value=24000.0
    )
    assert res["action"] == "HOLD_TIGHTEN_STOP_LOSS"
    assert res["new_stop_loss_pct"] == -0.04


def test_circuit_breaker_missing_index_not_overwritten(monkeypatch, tmp_path):
    from src.risk import circuit_breaker as cb_mod
    from src.config import get_settings

    settings = get_settings()
    orig_storage = settings.STORAGE_DIR
    settings.STORAGE_DIR = str(tmp_path)
    try:
        def fake_fetch(symbol_tdx, symbol_ak, date_str):
            if symbol_ak == "sh000001":
                return None, None
            if symbol_ak == "sz399001":
                return 10500.0, 10200.0
            return 2200.0, 2100.0

        monkeypatch.setattr(cb_mod, "_fetch_index_bars", fake_fetch)
        res = cb_mod.update_circuit_breaker_status()
        assert res["data_quality"] == "partial"
        assert "000001.SH" in res["missing_indices"]
        assert res["sh_index"]["close"] is None
        assert res["sh_index"]["ma20"] is None
    finally:
        settings.STORAGE_DIR = orig_storage


def test_stale_quote_fail_closed_in_monitor(tmp_path, monkeypatch):
    import datetime
    from src.risk.monitor import check_portfolio_risk_and_update
    from src.storage.json_storage import atomic_write_json
    from src.config import get_settings

    settings = get_settings()
    orig_log = settings.LOG_DIR
    settings.LOG_DIR = str(tmp_path)
    try:
        p_file = tmp_path / "live_portfolio.json"
        atomic_write_json(str(p_file), {
            "cash": 25000.0,
            "positions": {
                "300001": {
                    "stock_name": "特锐德",
                    "entry_date": "2026-10-10",
                    "total_shares": 1000,
                    "available_shares": 1000,
                    "cost_price": 24.0,
                    "current_price": 24.0,
                    "max_price_since_entry": 24.0,
                    "lock_status": "UNLOCKED",
                }
            }
        })

        # 报价滞后 181 秒 (> 180s) 即使低于止损线也不得误触发，且必须标为 DEGRADED_STALE_QUOTE
        stale_ts = datetime.datetime.now() - datetime.timedelta(seconds=181)
        res = check_portfolio_risk_and_update(
            portfolio_path=str(p_file),
            price_map={"300001": 21.0},
            quote_timestamps={"300001": stale_ts},
        )
        assert res["price_stale"] is True
        assert res["status"] == "DEGRADED_STALE_QUOTE"
        assert res["alerts"] == []

        # 全通道 (TDX + HTTP 备源) 均失败且无 price_map 时绝不静默伪报 HEALTHY
        monkeypatch.setattr(
            "src.data.tdx_provider.TdxProvider.fetch_realtime_prices",
            lambda self, syms: (_ for _ in ()).throw(RuntimeError("TDX timeout")),
        )
        monkeypatch.setattr(
            "src.risk.monitor._fetch_fallback_realtime_quotes",
            lambda syms, timeout=3.0: {},
        )
        res2 = check_portfolio_risk_and_update(portfolio_path=str(p_file), price_map=None)
        assert res2["price_stale"] is True
        assert res2["status"] == "DEGRADED_STALE_QUOTE"
        assert res2["alerts"] == []

        # TDX 超时但备源 (腾讯/同花顺) 接管成功 -> HEALTHY，不误发行情失真告警
        monkeypatch.setattr(
            "src.risk.monitor._fetch_fallback_realtime_quotes",
            lambda syms, timeout=3.0: {"300001": {"price": 24.10, "source": "TENCENT_LIVE"}},
        )
        res3 = check_portfolio_risk_and_update(portfolio_path=str(p_file), price_map=None)
        assert res3["price_stale"] is False
        assert res3["status"] == "HEALTHY"
        assert res3["portfolio"]["positions"]["300001"]["quote_source"] == "TENCENT_LIVE"
        assert res3["portfolio"]["positions"]["300001"]["current_price"] == 24.10
    finally:
        settings.LOG_DIR = orig_log


def test_partial_melt_does_not_freeze_buying_in_daemon(monkeypatch, tmp_path):
    from src.scheduler.daemon import QuantDaemon
    daemon = QuantDaemon()
    daemon.settings.PENDING_ORDERS_FILE = str(tmp_path / "pending_orders.json")
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: True)

    mock_idx = {
        "status": "PARTIAL_MELT_SH",
        "freeze_buying": False,
        "is_melted": True,
        "max_position_limit": 0.7,
    }
    monkeypatch.setattr("src.storage.json_storage.read_json_safe", lambda path, def_val=None: mock_idx if "index_status" in str(path) else def_val)
    mock_candidates = [
        {"rank": 1, "code": "300302", "name": "同有科技", "status": "✅ 选入组合 (Top-1)", "price": 24.0, "industry": "计算机"}
    ]
    monkeypatch.setattr("src.strategy.prediction_service.run_cross_sectional_prediction", lambda: mock_candidates)
    summary, metrics = daemon.job_weekly_decision()
    assert "全面物理冻结" not in summary
    assert "300302 同有科技" in summary

