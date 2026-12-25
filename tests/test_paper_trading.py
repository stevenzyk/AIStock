from src.execution.paper_trading import PaperTradingSandbox

def test_paper_trading_buy_and_sell(tmp_path):
    portfolio_file = str(tmp_path / "sim_portfolio.json")
    sandbox = PaperTradingSandbox(portfolio_file, initial_cash=50000.0)
    
    # 1. 模拟买入: 开盘价 20.0, 滑点 1.001 -> 20.02
    # 买入 1000 股, 成交额 20,020 元, 佣金万2.5 = 5.01 元 (突破最低5元)
    trade = sandbox.execute_order(code="300001", name="特锐德", direction="BUY", open_price=20.0, shares=1000, industry="电子")
    assert trade["success"] is True
    assert trade["exec_price"] == 20.02
    assert trade["fee"] > 5.0 # 突破最低5元
    assert sandbox.cash < 30000.0
    
    # 2. 模拟盘后结算
    nav = sandbox.settle_daily_nav(date_str="2026-10-12", current_prices={"300001": 21.0})
    assert nav["total_asset"] > 50000.0

    # 3. 模拟卖出: 开盘价 21.0, 滑点 0.999 -> 20.98
    trade_sell = sandbox.execute_order(code="300001", name="特锐德", direction="SELL", open_price=21.0, shares=1000, industry="电子")
    assert trade_sell["success"] is True
    assert trade_sell["exec_price"] == 20.98
    assert "300001" not in sandbox.positions
    assert sandbox.cash > 50000.0


def test_paper_trading_t_plus_one_and_weighted_cost(tmp_path):
    portfolio_file = str(tmp_path / "sim_t1.json")
    sandbox = PaperTradingSandbox(portfolio_file, initial_cash=50000.0)

    b1 = sandbox.execute_order(code="300001", name="特锐德", direction="BUY", open_price=20.0, shares=500, industry="电力设备", trade_date="2026-10-12")
    assert b1["success"] is True

    # 当日 T+1 锁定状态下严禁卖出
    s_blocked = sandbox.execute_order(code="300001", name="特锐德", direction="SELL", open_price=21.0, shares=500)
    assert s_blocked["success"] is False
    assert "T+1" in s_blocked["msg"]

    # 解锁后加仓 500 股 @ 22.0 -> 校验加权平均成本
    sandbox.settle_t_plus_one()
    b2 = sandbox.execute_order(code="300001", name="特锐德", direction="BUY", open_price=22.0, shares=500, industry="电力设备", trade_date="2026-10-13")
    assert b2["success"] is True
    expected_avg = round((b1["exec_price"] * 500 + b2["exec_price"] * 500) / 1000, 4)
    assert sandbox.positions["300001"]["cost_price"] == expected_avg
    assert sandbox.positions["300001"]["available_shares"] == 500  # 新买 500 仍锁定，仅昨仓 500 可卖

