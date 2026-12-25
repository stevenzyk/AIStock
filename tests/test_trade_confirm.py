import os
from src.storage.json_storage import read_json_safe, atomic_write_json

def test_trade_confirmation_flow(tmp_path):
    portfolio_file = tmp_path / "live_portfolio.json"
    atomic_write_json(str(portfolio_file), {
        "updated_at": "2026-10-12 15:05:00",
        "cash": 50000.0,
        "total_asset": 50000.0,
        "positions": {}
    })
    
    # 模拟买入回执提交更新实盘账本 (符合 v5 Schema)
    live = read_json_safe(str(portfolio_file))
    live["positions"]["300001.SZ"] = {
        "stock_name": "特锐德",
        "industry_sw1": "电力设备",
        "entry_date": "2026-10-12",
        "total_shares": 1000,
        "available_shares": 0,
        "cost_price": 24.50,
        "stop_loss_price": 22.54,
        "max_price_since_entry": 24.50,
        "lock_status": "T1_LOCKED"
    }
    live["cash"] -= 24500.0
    live["total_asset"] = 50000.0
    atomic_write_json(str(portfolio_file), live)
    
    updated = read_json_safe(str(portfolio_file))
    assert updated["cash"] == 25500.0
    pos = updated["positions"]["300001.SZ"]
    assert pos["total_shares"] == 1000
    assert pos["available_shares"] == 0
    assert pos["lock_status"] == "T1_LOCKED"
    assert pos["max_price_since_entry"] == 24.50

    # 模拟卖出回执
    live["cash"] += 26000.0
    del live["positions"]["300001.SZ"]
    live["total_asset"] = 51500.0
    atomic_write_json(str(portfolio_file), live)

    updated_after_sell = read_json_safe(str(portfolio_file))
    assert updated_after_sell["cash"] == 51500.0
    assert "300001.SZ" not in updated_after_sell["positions"]

def test_pending_orders_schema(tmp_path):
    pending_file = tmp_path / "pending_orders.json"
    pending_data = {
        "batch_id": "20261012_WEEKLY_REBALANCE",
        "created_at": "2026-10-12 09:15:00",
        "status": "PENDING_CONFIRM",
        "orders": [
            {
                "order_id": "ORD_001",
                "stock_code": "300001.SZ",
                "stock_name": "特锐德",
                "industry_sw1": "电力设备",
                "action": "BUY",
                "suggested_price": 24.50,
                "suggested_shares": 1000,
                "actual_price": None,
                "actual_shares": None,
                "execution_status": "UNCONFIRMED",
                "reason": "AI打分第一，财务质地达标"
            }
        ]
    }
    atomic_write_json(str(pending_file), pending_data)
    loaded = read_json_safe(str(pending_file))
    assert loaded["batch_id"] == "20261012_WEEKLY_REBALANCE"
    assert len(loaded["orders"]) == 1
    assert loaded["orders"][0]["execution_status"] == "UNCONFIRMED"


def test_cli_trade_confirmation_deducts_fees_and_weighted_cost():
    import pytest
    from scripts.trade_confirm import apply_cli_trade_confirmation

    portfolio = {"cash": 50000.0, "total_asset": 50000.0, "positions": {}}
    # 买入 1000 股 @ 24.50 = 24,500 元 -> 万2.5佣金 round(6.125,2)=6.12 + 万0.08过户费 1.96 = 8.08 元
    res1 = apply_cli_trade_confirmation(
        portfolio, code="300001", action="B", price=24.50, shares=1000,
        name="特锐德", industry="电力设备", trade_date="2026-10-12"
    )
    assert res1["fee"] == 8.08
    assert portfolio["cash"] == round(50000.0 - 24500.0 - 8.08, 2)

    # 当日 T+1 锁定状态下禁止卖出
    with pytest.raises(ValueError, match="T\\+1 锁定拦截"):
        apply_cli_trade_confirmation(
            portfolio, code="300001", action="S", price=25.00, shares=1000, trade_date="2026-10-12"
        )

    # 模拟次日 T+1 解锁后再卖出 1000 股 @ 25.00 = 25,000 元 -> 佣金 6.25 + 印花税 12.50 + 过户费 2.00 = 20.75 元
    portfolio["positions"]["300001"]["available_shares"] = 1000
    portfolio["positions"]["300001"]["lock_status"] = "UNLOCKED"
    res2 = apply_cli_trade_confirmation(
        portfolio, code="300001", action="S", price=25.00, shares=1000, trade_date="2026-10-13"
    )
    assert res2["fee"] == 20.75
    assert "300001" not in portfolio["positions"]


def test_cli_trade_confirmation_t1_sell_guard_and_addon_buy_preserves_fields():
    import pytest
    from scripts.trade_confirm import apply_cli_trade_confirmation

    portfolio = {
        "cash": 30000.0,
        "total_asset": 50000.0,
        "positions": {
            "300001": {
                "name": "特锐德",
                "stock_name": "特锐德",
                "industry": "电力设备",
                "industry_sw1": "电力设备",
                "entry_date": "2026-10-12",
                "shares": 1000,
                "total_shares": 1000,
                "available_shares": 1000,
                "cost_price": 20.0,
                "current_price": 21.0,
                "stop_loss_price": 18.4,
                "max_price_since_entry": 21.5,
                "lock_status": "UNLOCKED",
            }
        },
    }

    # 次日加仓买入 500 股 @ 22.0：应保留原 entry_date、原 available_shares=1000 及 UNLOCKED 状态
    apply_cli_trade_confirmation(
        portfolio,
        code="300001",
        action="B",
        price=22.0,
        shares=500,
        name="特锐德",
        industry="电力设备",
        trade_date="2026-10-13",
    )
    pos = portfolio["positions"]["300001"]
    assert pos["entry_date"] == "2026-10-12"
    assert pos["total_shares"] == 1500
    assert pos["available_shares"] == 1000
    assert pos["lock_status"] == "UNLOCKED"
    assert pos["cost_price"] == round((20.0 * 1000 + 22.0 * 500) / 1500, 4)

    # 卖出超过 available_shares (1200 > 1000) 即使 <= total_shares (1500) 也必须拦截
    with pytest.raises(ValueError, match="T\\+1 锁定拦截"):
        apply_cli_trade_confirmation(
            portfolio, code="300001", action="S", price=22.0, shares=1200, trade_date="2026-10-13"
        )

    # 卖出可用的 1000 股后，剩余 500 股新仓变为 T1_LOCKED
    apply_cli_trade_confirmation(
        portfolio, code="300001", action="S", price=22.0, shares=1000, trade_date="2026-10-13"
    )
    assert portfolio["positions"]["300001"]["total_shares"] == 500
    assert portfolio["positions"]["300001"]["available_shares"] == 0
    assert portfolio["positions"]["300001"]["lock_status"] == "T1_LOCKED"


