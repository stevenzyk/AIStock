import os
import pandas as pd
from src.strategy.universe import apply_universe_admission_gates
from src.strategy.industry_filter import select_top_candidates_with_industry_exclusion
from src.strategy.capital import allocate_positions
from src.risk.monitor import evaluate_stop_loss_action
from src.scheduler.daemon import QuantDaemon

def test_full_pipeline_flow(tmp_path):
    # 1. 构造全市场候选标的截面 (含财务字段、创业板与超限标的，验证默认仅沪深主板准入)
    df = pd.DataFrame([
        {"code": "600001", "name": "个股A", "price": 24.50, "industry": "电力设备", "amount_20d_rank_pct": 0.5, "list_days": 300, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.45, "goodwill_to_net_assets": 0.10, "is_consecutive_loss": False, "score": 0.85},
        {"code": "600002", "name": "个股B", "price": 20.00, "industry": "电力设备", "amount_20d_rank_pct": 0.5, "list_days": 300, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.50, "goodwill_to_net_assets": 0.15, "is_consecutive_loss": False, "score": 0.82}, # 同行业排他
        {"code": "600003", "name": "个股C", "price": 12.00, "industry": "医药生物", "amount_20d_rank_pct": 0.5, "list_days": 300, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False, "score": 0.78},
        {"code": "300001", "name": "创业板D", "price": 22.00, "industry": "计算机", "amount_20d_rank_pct": 0.5, "list_days": 300, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False, "score": 0.91}, # 默认 ALLOW_CHINEXT=false 拦截
        {"code": "600004", "name": "高价股D", "price": 32.00, "industry": "电子", "amount_20d_rank_pct": 0.5, "list_days": 300, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "score": 0.90}, # > 30元被硬门禁拦截
        {"code": "600005", "name": "高负债股E", "price": 15.00, "industry": "电子", "amount_20d_rank_pct": 0.5, "list_days": 300, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.85, "score": 0.88}, # 资产负债率>70%被财务门禁拦截
    ])
    
    # 2. 事前 12 重硬过滤与财务质地初筛 (默认仅沪深主板)
    qualified = apply_universe_admission_gates(df)
    assert len(qualified) == 3
    assert set(qualified["code"]) == {"600001", "600002", "600003"}
    
    # 3. 申万一级行业互斥选择 Top-2
    candidates = qualified.to_dict(orient="records")
    chosen = select_top_candidates_with_industry_exclusion(candidates, n=2)
    assert len(chosen) == 2
    assert chosen[0]["code"] == "600001"
    assert chosen[1]["code"] == "600003" # 成功排除同属电力设备的 600002
    
    # 4. 5万元切分资金与整手计算 (优先2只，整手向下取整)
    alloc = allocate_positions(total_cash=50000.0, target_count=2, candidates=chosen)
    assert len(alloc["orders"]) == 2
    assert alloc["orders"][0]["shares"] == 1000
    assert alloc["orders"][1]["shares"] == 2000
    
    # 5. 风控检验
    risk = evaluate_stop_loss_action("600001", cost_price=24.50, current_price=22.0, available_shares=1000, total_shares=1000)
    assert risk["trigger"] is True
    assert risk["mode"] == "INTRADAY_MARKET_ORDER"

def test_daemon_scheduler_init():
    daemon = QuantDaemon()
    daemon.start()
    jobs = daemon.scheduler.get_jobs()
    # 验证 v5 规范中的 8 阶段核心任务 + 周报 + 月末/年末收盘总结全部注册 (共 10 项)
    assert len(jobs) == 10
    job_ids = [j.id for j in jobs]
    assert "tdx_sync_quotes" in job_ids
    assert "sync_data" in job_ids
    assert "circuit_breaker_check" in job_ids
    assert "weekend_retrain" in job_ids
    assert "weekly_decision" in job_ids
    assert "weekly_rebalance" in job_ids
    assert "intraday_monitor" in job_ids
    assert "next_day_auction" in job_ids
    assert "weekly_report" in job_ids
    assert "periodic_close_reports" in job_ids
    daemon.scheduler.shutdown(wait=False)

def test_is_trading_time():
    import datetime
    from src.utils.market_time import is_trading_time

    # 周三 10:00 (交易时段)
    t_open_am = datetime.datetime(2026, 10, 14, 10, 0, 0)
    assert is_trading_time(t_open_am) is True

    # 周三 14:00 (交易时段)
    t_open_pm = datetime.datetime(2026, 10, 14, 14, 0, 0)
    assert is_trading_time(t_open_pm) is True

    # 周三 12:00 (午间休市)
    t_lunch = datetime.datetime(2026, 10, 14, 12, 0, 0)
    assert is_trading_time(t_lunch) is False

    # 周三 19:52 (晚间休市)
    t_night = datetime.datetime(2026, 10, 14, 19, 52, 0)
    assert is_trading_time(t_night) is False

    # 周日 10:00 (周末休市)
    t_weekend = datetime.datetime(2026, 10, 18, 10, 0, 0)
    assert is_trading_time(t_weekend) is False

def test_job_intraday_monitor_skips_outside_trading_hours(monkeypatch):
    import datetime
    daemon = QuantDaemon()
    called = False

    def mock_check():
        nonlocal called
        called = True
        return {"updated": False, "alerts": []}

    monkeypatch.setattr("src.risk.monitor.check_portfolio_risk_and_update", mock_check)
    # 模拟晚上 19:52
    monkeypatch.setattr("src.utils.market_time.is_trading_time", lambda dt=None: False)

    daemon.job_intraday_monitor(force=False)
    assert called is False, "非交易时段不应执行盘中轮询"

    daemon.job_intraday_monitor(force=True)
    assert called is True, "force=True 时应强制执行一次"

