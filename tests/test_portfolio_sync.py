import os
import pandas as pd
import pytest
from unittest.mock import patch
from src.storage.json_storage import read_json_safe, atomic_write_json
from src.data.sync import update_portfolio_from_market_data
from src.risk.monitor import check_portfolio_risk_and_update

def test_update_portfolio_from_market_data(tmp_path):
    portfolio_file = tmp_path / "live_portfolio.json"
    initial_portfolio = {
        "cash": 42794.42,
        "total_equity": 49994.42,
        "total_asset": 49994.42,
        "updated_at": "2026-10-13 09:30:00",
        "positions": {
            "300302": {
                "name": "同有科技",
                "stock_name": "同有科技",
                "entry_date": "2026-10-12",
                "shares": 300,
                "total_shares": 300,
                "available_shares": 0,
                "cost_price": 24.0,
                "current_price": 24.0,
                "stop_loss_price": 22.08,
                "max_price_since_entry": 24.0,
                "lock_status": "T1_LOCKED"
            }
        }
    }
    atomic_write_json(str(portfolio_file), initial_portfolio)

    df_market = pd.DataFrame([
        {"code": "300302", "name": "同有科技", "close": 24.01, "amount": 3.3e8}
    ])

    res = update_portfolio_from_market_data(
        trade_date="2026-10-13",
        df_market=df_market,
        portfolio_path=str(portfolio_file)
    )
    assert res is True

    updated = read_json_safe(str(portfolio_file))
    pos = updated["positions"]["300302"]
    # 验证最新价更新为 24.01 元
    assert pos["current_price"] == 24.01
    assert pos["max_price_since_entry"] == 24.01
    # 验证跨交易日 T+1 解锁
    assert pos["available_shares"] == 300
    assert pos["lock_status"] == "UNLOCKED"
    # 验证总资产重新核算: 42794.42 + 300 * 24.01 = 49997.42
    assert updated["total_equity"] == 49997.42
    assert updated["total_asset"] == 49997.42

def test_update_portfolio_preserves_higher_max_price(tmp_path):
    portfolio_file = tmp_path / "live_portfolio.json"
    initial_portfolio = {
        "cash": 20000.0,
        "positions": {
            "300302.SZ": {
                "entry_date": "2026-10-13",
                "total_shares": 1000,
                "available_shares": 0,
                "cost_price": 24.0,
                "current_price": 24.0,
                "max_price_since_entry": 26.50, # 曾经冲高至 26.50
                "lock_status": "T1_LOCKED"
            }
        }
    }
    atomic_write_json(str(portfolio_file), initial_portfolio)

    # 今日收盘 25.00，低于历史最高 26.50
    df_market = pd.DataFrame([{"code": "300302", "close": 25.00}])
    update_portfolio_from_market_data("2026-10-13", df_market, portfolio_path=str(portfolio_file))

    updated = read_json_safe(str(portfolio_file))
    pos = updated["positions"]["300302.SZ"]
    assert pos["current_price"] == 25.00
    assert pos["max_price_since_entry"] == 26.50 # 历史最高不被低价冲掉
    assert pos["lock_status"] == "T1_LOCKED" # 当日买入依然锁定

def test_check_portfolio_risk_and_update_stop_loss(tmp_path):
    portfolio_file = tmp_path / "live_portfolio.json"
    initial_portfolio = {
        "cash": 25000.0,
        "positions": {
            "300302": {
                "stock_name": "同有科技",
                "entry_date": "2026-10-10",
                "total_shares": 1000,
                "available_shares": 1000,
                "cost_price": 24.0,
                "current_price": 24.0,
                "max_price_since_entry": 24.0,
                "lock_status": "UNLOCKED"
            }
        }
    }
    atomic_write_json(str(portfolio_file), initial_portfolio)

    # 模拟盘中跌破 -8% (现价 22.00，成本 24.00，跌幅 -8.33%)
    price_map = {"300302": 22.00}
    res = check_portfolio_risk_and_update(portfolio_path=str(portfolio_file), price_map=price_map)

    assert "alerts" in res
    assert len(res["alerts"]) == 1
    alert = res["alerts"][0]
    assert alert["type"] == "STOP_LOSS"
    assert alert["stock_code"] == "300302"
    assert alert["mode"] == "INTRADAY_MARKET_ORDER"

    # 验证账本中的 current_price 已更新为 22.00
    updated = read_json_safe(str(portfolio_file))
    assert updated["positions"]["300302"]["current_price"] == 22.00
    assert updated["total_equity"] == round(25000.0 + 1000 * 22.00, 2)

def test_check_portfolio_risk_and_update_trailing_profit(monkeypatch, tmp_path):
    from src.config import get_settings

    settings = get_settings()
    portfolio_file = tmp_path / "live_portfolio.json"
    initial_portfolio = {
        "cash": 25000.0,
        "positions": {
            "300302": {
                "stock_name": "同有科技",
                "entry_date": "2026-10-10",
                "total_shares": 1000,
                "available_shares": 1000,
                "cost_price": 20.0,
                "current_price": 23.5,
                "max_price_since_entry": 24.0, # 曾涨至 24.0 (收益 20% > 15%)
                "lock_status": "UNLOCKED"
            }
        }
    }
    atomic_write_json(str(portfolio_file), initial_portfolio)

    # 默认关闭追踪止盈 (对齐 4 年 Walk-Forward 实测结论)
    price_map = {"300302": 22.70}
    monkeypatch.setattr(settings, "ENABLE_TRAILING_TAKE_PROFIT", False)
    res_off = check_portfolio_risk_and_update(portfolio_path=str(portfolio_file), price_map=price_map)
    assert res_off["alerts"] == []

    # 显式开启后，当前价格从最高 24.0 回撤至 22.7 (回撤 5.42% > 5%) 正常触发追踪止盈
    monkeypatch.setattr(settings, "ENABLE_TRAILING_TAKE_PROFIT", True)
    res = check_portfolio_risk_and_update(portfolio_path=str(portfolio_file), price_map=price_map)

    assert len(res["alerts"]) == 1
    alert = res["alerts"][0]
    assert alert["type"] == "TRAILING_TAKE_PROFIT"
    assert alert["stock_code"] == "300302"

def test_check_portfolio_risk_fetches_realtime_tdx_when_no_price_map(tmp_path):
    portfolio_file = tmp_path / "live_portfolio.json"
    initial_portfolio = {
        "cash": 42794.42,
        "positions": {
            "300302": {
                "stock_name": "同有科技",
                "entry_date": "2026-10-13",
                "total_shares": 300,
                "available_shares": 0,
                "cost_price": 24.0,
                "current_price": 24.01,
                "max_price_since_entry": 24.01,
                "lock_status": "T1_LOCKED"
            }
        }
    }
    atomic_write_json(str(portfolio_file), initial_portfolio)

    with patch("src.data.tdx_provider.TdxProvider.fetch_realtime_prices", return_value={"300302": 23.83}):
        res = check_portfolio_risk_and_update(portfolio_path=str(portfolio_file), price_map=None)
        assert res["updated"] is True
        pos = res["portfolio"]["positions"]["300302"]
        assert pos["current_price"] == 23.83
        assert res["portfolio"]["total_equity"] == round(42794.42 + 300 * 23.83, 2)

