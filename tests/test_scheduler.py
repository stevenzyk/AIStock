import os
import pytest
from src.scheduler.task_tracker import TaskExecutionTracker
from src.notify.feishu import (
    build_task_completion_card,
    build_task_error_card,
    notify_task_finished
)
from src.scheduler.daemon import QuantDaemon


def test_task_tracker_lifecycle(tmp_path):
    status_file = tmp_path / "task_status.json"
    tracker = TaskExecutionTracker(status_file=str(status_file))

    # 1. 记录启动
    tracker.record_task_start("test_task", "测试任务", "每日 12:00")
    st = tracker.get_task_status("test_task")
    assert st["status"] == "RUNNING"
    assert st["task_name"] == "测试任务"

    # 2. 记录成功
    tracker.record_task_success("test_task", duration_sec=1.23, summary="计算成功完成", detail_log="log output")
    st = tracker.get_task_status("test_task")
    assert st["status"] == "SUCCESS"
    assert st["duration_sec"] == 1.23
    assert st["summary"] == "计算成功完成"
    assert st["detail_log"] == "log output"

    # 3. 记录失败
    tracker.record_task_failure("test_task", duration_sec=0.55, error_msg="网络连接超时", detail_log="traceback lines")
    st = tracker.get_task_status("test_task")
    assert st["status"] == "FAILED"
    assert "网络连接超时" in st["summary"]
    assert st["error_msg"] == "网络连接超时"


def test_feishu_task_cards(monkeypatch):
    from src.config import get_settings
    monkeypatch.setattr(get_settings(), "FEISHU_KEYWORD", "AIStock")
    # 测试成功卡片构建
    card_ok = build_task_completion_card(
        task_id="circuit_breaker_check",
        task_name="三大指数 20MA 联动熔断核算",
        duration_sec=2.45,
        summary="大盘熔断核算完成: 正常状态",
        metrics={"熔断状态": "NORMAL", "总仓位上限": "100%"}
    )
    assert card_ok["msg_type"] == "interactive"
    card_str = str(card_ok)
    assert "AIStock" in card_str
    assert "三大指数 20MA 联动熔断核算" in card_str
    assert "2.45" in card_str
    assert "NORMAL" in card_str

    # 测试失败告警卡片构建
    card_err = build_task_error_card(
        task_id="sync_data",
        task_name="双源交叉对账与行情入库",
        error_msg="ConnectionRefusedError: TDX Server down",
        detail_trace="Traceback: line 42 in sync_data"
    )
    assert card_err["msg_type"] == "interactive"
    err_str = str(card_err)
    assert "AIStock" in err_str
    assert "双源交叉对账与行情入库" in err_str
    assert "ConnectionRefusedError" in err_str


def test_daemon_execute_task_wrapper(monkeypatch, tmp_path):
    status_file = tmp_path / "task_status.json"
    tracker = TaskExecutionTracker(status_file=str(status_file))

    daemon = QuantDaemon()
    daemon.tracker = tracker

    # 1. 模拟成功执行
    def fake_success():
        return "执行成功摘要", {"指标1": 100}

    res = daemon.execute_task("test_job", "模拟测试任务", "每分钟", fake_success, send_feishu_on_success=False)
    assert res == ("执行成功摘要", {"指标1": 100})
    st = tracker.get_task_status("test_job")
    assert st["status"] == "SUCCESS"
    assert st["summary"] == "执行成功摘要"

    # 2. 模拟抛出异常
    def fake_failure():
        raise ValueError("模拟异常中断")

    with pytest.raises(ValueError, match="模拟异常中断"):
        daemon.execute_task("test_job_err", "模拟失败任务", "每小时", fake_failure, send_feishu_on_success=False)

    st_err = tracker.get_task_status("test_job_err")
    assert st_err["status"] == "FAILED"
    assert "模拟异常中断" in st_err["error_msg"]


def test_job_weekly_decision_freezes_during_circuit_breaker(monkeypatch, tmp_path):
    """验证大盘系统性熔断状态下，周频调仓决策严禁建议买入标的"""
    daemon = QuantDaemon()
    daemon.settings.PENDING_ORDERS_FILE = str(tmp_path / "pending_orders.json")
    notify_calls = []
    sent_cards = []
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: notify_calls.append(kw))
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append((card, kw)) or True)
    
    # 模拟大盘共振熔断状态
    mock_idx = {
        "status": "FULL_MELT",
        "freeze_buying": True,
        "is_melted": True,
        "max_position_limit": 0.5
    }
    monkeypatch.setattr("src.storage.json_storage.read_json_safe", lambda path, def_val=None: mock_idx if "index_status" in str(path) else def_val)
    
    # 模拟全市场候选预测结果 (包含被门禁拦截与准入标的)
    mock_candidates = [
        {"rank": 1, "code": "603986", "name": "兆易创新", "status": "⛔ 单价超过 30.0元门禁拦截", "price": 120.0},
        {"rank": 2, "code": "688331", "name": "荣昌生物", "status": "⛔ 科创板标的拦截 (需50万门槛)", "price": 60.0},
        {"rank": 3, "code": "000612", "name": "焦作万方", "status": "✅ 选入组合 (Top-1)", "price": 6.5, "industry": "有色金属"},
        {"rank": 4, "code": "300302", "name": "同有科技", "status": "✅ 跨行业选入 (Top-2)", "price": 24.0, "industry": "计算机"}
    ]
    monkeypatch.setattr("src.strategy.prediction_service.run_cross_sectional_prediction", lambda: mock_candidates)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda stocks, timeout=4.0: {"status": "EMPTY", "items": [], "errors": []},
    )

    summary, metrics = daemon.job_weekly_decision()
    
    # 断言：熔断状态下严禁输出买入建议
    assert "大盘系统性共振熔断生效中" in summary
    assert "买入端已全面物理冻结" in summary
    assert metrics["买入建议标的数"] == "0 只 (全面禁买)"
    assert metrics["通过准入股票数"] == 2  # 只有焦作万方和同有科技通过准入，不含被⛔拦截的标的
    assert notify_calls == []
    assert len(sent_cards) == 1
    assert "09:12 周调仓初选预决策" in sent_cards[0][0]["card"]["header"]["title"]["content"]
    assert "大盘系统性熔断生效中" in sent_cards[0][0]["card"]["elements"][0]["text"]["content"]


def test_job_weekly_decision_selects_admitted_picks_when_normal(monkeypatch, tmp_path):
    """验证大盘正常状态下，周频决策仅提取真正选入组合的标的，杜绝截面盲目切片"""
    daemon = QuantDaemon()
    daemon.settings.PENDING_ORDERS_FILE = str(tmp_path / "pending_orders.json")
    notify_calls = []
    sent_cards = []
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: notify_calls.append(kw))
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append((card, kw)) or True)
    
    # 模拟大盘正常
    mock_idx = {
        "status": "NORMAL",
        "freeze_buying": False,
        "is_melted": False,
        "max_position_limit": 1.0
    }
    monkeypatch.setattr("src.storage.json_storage.read_json_safe", lambda path, def_val=None: mock_idx if "index_status" in str(path) else def_val)
    
    mock_candidates = [
        {"rank": 1, "code": "603986", "name": "兆易创新", "status": "⛔ 单价超过 30.0元门禁拦截", "price": 120.0},
        {"rank": 2, "code": "688331", "name": "荣昌生物", "status": "⛔ 科创板标的拦截 (需50万门槛)", "price": 60.0},
        {"rank": 3, "code": "000612", "name": "焦作万方", "status": "✅ 选入组合 (Top-1)", "price": 6.5, "industry": "有色金属"},
        {"rank": 4, "code": "300302", "name": "同有科技", "status": "✅ 跨行业选入 (Top-2)", "price": 24.0, "industry": "计算机"}
    ]
    monkeypatch.setattr("src.strategy.prediction_service.run_cross_sectional_prediction", lambda: mock_candidates)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda stocks, timeout=4.0: {"status": "EMPTY", "items": [], "errors": []},
    )

    summary, metrics = daemon.job_weekly_decision()
    
    # 断言：正确提取 Top-1 焦作万方 与 Top-2 同有科技，彻底排除兆易创新与荣昌生物
    assert "000612 焦作万方" in summary
    assert "300302 同有科技" in summary
    assert "603986" not in summary
    assert "688331" not in summary
    assert metrics["首选标的 1"].startswith("000612 焦作万方")
    assert metrics["跨行业标的 2"].startswith("300302 同有科技")
    assert metrics["通过准入股票数"] == 2
    assert notify_calls == []
    assert len(sent_cards) == 1
    assert "09:12 周调仓初选预决策" in sent_cards[0][0]["card"]["header"]["title"]["content"]
    assert "000612" in sent_cards[0][0]["card"]["elements"][0]["text"]["content"]
    assert "300302" in sent_cards[0][0]["card"]["elements"][0]["text"]["content"]
    assert sent_cards[0][1]["event_key"].startswith("weekly_decision_")


def test_job_intraday_monitor_periodic_heartbeat_and_alerts(monkeypatch, tmp_path):
    """验证盘中 60 秒轮询：持仓每 5 分钟心跳播报 + 空仓/休市静默 + 止损/追踪止盈 5 分钟去重路由"""
    import datetime as dt
    status_file = tmp_path / "task_status.json"
    tracker = TaskExecutionTracker(status_file=str(status_file))
    daemon = QuantDaemon()
    daemon.tracker = tracker
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(tmp_path / "portfolio"))
    monkeypatch.setattr(daemon.settings, "COOLDOWN_LOCKS_FILE", str(tmp_path / "portfolio" / "cooldown_locks.json"))
    monkeypatch.setattr(daemon.settings, "INTRADAY_HEARTBEAT_ENABLED", True)
    monkeypatch.setattr(daemon.settings, "INTRADAY_HEARTBEAT_INTERVAL_MINUTES", 5)
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    is_trading = [False]
    monkeypatch.setattr("src.utils.market_time.is_trading_time", lambda now=None: is_trading[0])

    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, webhook_url=None, **kwargs: sent_cards.append(card) or True)

    base_dt = dt.datetime(2026, 11, 26, 10, 0, 0)
    current_dt = [base_dt]

    class FakeDateTime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return current_dt[0]

    monkeypatch.setattr("src.scheduler.daemon.datetime.datetime", FakeDateTime)

    mock_portfolio = {
        "cash": 43838.19,
        "total_equity": 48466.19,
        "positions": {
            "600685": {
                "name": "中船防务",
                "cost_price": 23.65,
                "current_price": 23.16,
                "total_shares": 200,
                "available_shares": 200,
                "stop_loss_price": 21.76,
                "lock_status": "UNLOCKED",
            }
        },
    }

    # 0a. 非交易时段 -> 直接跳过，不发任何飞书消息
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 0

    # 0b. 交易时段但空仓 (positions={}) -> 静默跳过，不发心跳播报
    is_trading[0] = True
    monkeypatch.setattr(
        "src.risk.monitor.check_portfolio_risk_and_update",
        lambda: {"updated": False, "alerts": [], "portfolio": {"cash": 50000.0, "positions": {}}}
    )
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 0

    # 切换为持仓状态
    monkeypatch.setattr(
        "src.risk.monitor.check_portfolio_risk_and_update",
        lambda: {"updated": True, "alerts": [], "portfolio": mock_portfolio}
    )

    # 1. 首次盘中扫描 (10:00) -> 应立即发送 1 条盘中巡检心跳卡片
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 1
    assert "盘中持仓巡检播报 (每5分钟)" in sent_cards[0]["card"]["header"]["title"]["content"]

    # 2. 2 分钟后 (10:02) -> 未到 5 分钟间隔，不应重复推送
    current_dt[0] = base_dt + dt.timedelta(minutes=2)
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 1

    # 3. 5 分钟后 (10:05) -> 到达 5 分钟间隔，应推送第 2 条心跳卡片
    current_dt[0] = base_dt + dt.timedelta(minutes=5)
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 2

    # 4. 关闭心跳开关后，再过 10 分钟 (10:15) 不再发送心跳卡片
    monkeypatch.setattr(daemon.settings, "INTRADAY_HEARTBEAT_ENABLED", False)
    current_dt[0] = base_dt + dt.timedelta(minutes=15)
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 2

    # 5. 触发 -8% 止损预警 -> 推送紧急强平卡片，2 分钟内冷却去重，满 5 分钟后再次推送
    monkeypatch.setattr(
        "src.risk.monitor.check_portfolio_risk_and_update",
        lambda: {
            "updated": True,
            "alerts": [{
                "type": "STOP_LOSS",
                "stock_code": "600685",
                "name": "中船防务",
                "mode": "INTRADAY_MARKET_ORDER",
                "loss_pct": -0.085,
                "shares_to_sell": 200,
                "description": "跌破-8%止损"
            }],
            "portfolio": mock_portfolio
        }
    )
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 3
    assert "紧急风控强平预警" in sent_cards[2]["card"]["header"]["title"]["content"]

    current_dt[0] = base_dt + dt.timedelta(minutes=17)
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 3  # 5 分钟冷却窗口内去重

    current_dt[0] = base_dt + dt.timedelta(minutes=20)
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 4  # 满 5 分钟后再次推送

    # 6. 触发追踪止盈预警 -> 应下发追踪止盈卡片而非 -8% 止损卡片
    monkeypatch.setattr(
        "src.risk.monitor.check_portfolio_risk_and_update",
        lambda: {
            "updated": True,
            "alerts": [{
                "type": "TRAILING_TAKE_PROFIT",
                "stock_code": "600685",
                "name": "中船防务",
                "mode": "TRAILING_TAKE_PROFIT",
                "max_gain_pct": 0.18,
                "drawdown_pct": 0.055,
                "description": "触发追踪止盈"
            }],
            "portfolio": mock_portfolio
        }
    )
    daemon.job_intraday_monitor(force=False)
    assert len(sent_cards) == 5
    assert "追踪止盈平仓提醒" in sent_cards[4]["card"]["header"]["title"]["content"]


def test_m4_market_light_yellow_allocation_and_defensive_tighten(monkeypatch, tmp_path):
    """验证 M4: 黄灯 1 票分配 (约24,500元防免5) 与 红灯逆势强股 -4% 止损回写"""
    from src.storage.json_storage import atomic_write_json, read_json_safe

    daemon = QuantDaemon()
    daemon.settings.STORAGE_DIR = str(tmp_path)
    daemon.settings.PORTFOLIO_DIR = str(tmp_path / "portfolio")
    daemon.settings.PENDING_ORDERS_FILE = str(tmp_path / "portfolio" / "pending_orders.json")
    daemon.settings.LIVE_PORTFOLIO_FILE = str(tmp_path / "portfolio" / "live_portfolio.json")
    daemon.settings.DB_FILE = str(tmp_path / "portfolio.db")
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: True)
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda stocks, timeout=4.0: {"status": "EMPTY", "items": [], "errors": []},
    )

    # 1. 黄灯状态下应仅买 1 只（金额 ~24500 <= 25000）
    yellow_idx = {
        "status": "PARTIAL_MELT_SH",
        "freeze_buying": False,
        "market_light": {"light": "YELLOW", "target_positions": 1, "max_position_limit": 0.5, "freeze_buying": False},
    }
    atomic_write_json(str(tmp_path / "index_status.json"), yellow_idx)
    mock_cands = [
        {"rank": 1, "code": "000612", "name": "焦作万方", "status": "✅ 选入组合 (Top-1)", "price": 10.0, "industry": "有色金属", "score": 0.08},
        {"rank": 2, "code": "300302", "name": "同有科技", "status": "✅ 跨行业选入 (Top-2)", "price": 24.0, "industry": "计算机", "score": 0.07},
    ]
    monkeypatch.setattr("src.strategy.prediction_service.run_cross_sectional_prediction", lambda: mock_cands)

    summary, metrics = daemon.job_weekly_decision()
    assert "YELLOW" in metrics["市场灯态"]
    pending = read_json_safe(daemon.settings.PENDING_ORDERS_FILE, {})
    assert len(pending["orders"]) == 1
    assert pending["orders"][0]["code"] == "000612"
    assert pending["orders"][0]["target_shares"] == 2500

    # 2. 红灯熔断核算对逆势强股 (<3万) 自动回写 -4% 收紧止损
    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {
        "cash": 26000.0,
        "positions": {
            "000612": {"name": "焦作万方", "cost_price": 10.0, "current_price": 10.5, "total_shares": 2400, "available_shares": 2400, "ma5": 10.3, "ma20": 10.0, "stop_loss_price": 9.2}
        },
    })
    red_cb = {
        "date": "2026-12-02",
        "status": "FULL_MELT",
        "freeze_buying": True,
        "max_position_limit": 0.5,
        "market_light": {"light": "RED"},
        "cyb_index": {"close": 2000.0, "ma20": 2100.0},
    }
    monkeypatch.setattr("src.risk.circuit_breaker.update_circuit_breaker_status", lambda: red_cb)
    daemon.job_circuit_breaker_check()
    updated_live = read_json_safe(daemon.settings.LIVE_PORTFOLIO_FILE, {})
    assert updated_live["positions"]["000612"]["tightened_stop_loss_pct"] == -0.04
    assert updated_live["positions"]["000612"]["stop_loss_price"] == 9.6


def test_intraday_monitor_degraded_stale_quote_alert_and_cooldown(monkeypatch, tmp_path, caplog):
    """验证 DEGRADED_STALE_QUOTE (含 updated=True 部分陈旧) 触发告警日志与 300s 冷却关键飞书通知"""
    import datetime as dt
    import logging
    from src.scheduler.task_tracker import TaskExecutionTracker

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    daemon.settings.DB_FILE = str(tmp_path / "portfolio.db")
    monkeypatch.setattr(daemon.settings, "INTRADAY_HEARTBEAT_ENABLED", False)
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.utils.market_time.is_trading_time", lambda now=None: True)

    sent_calls = []
    monkeypatch.setattr(
        "src.notify.feishu.send_feishu_card",
        lambda card, **kwargs: sent_calls.append((card, kwargs)) or True,
    )

    base_dt = dt.datetime(2026, 12, 2, 10, 0, 0)
    current_dt = [base_dt]

    class FakeDateTime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return current_dt[0]

    monkeypatch.setattr("src.scheduler.daemon.datetime.datetime", FakeDateTime)

    # 1. 部分标的行情陈旧：monitor 返回 updated=True 且 status == DEGRADED_STALE_QUOTE
    monkeypatch.setattr(
        "src.risk.monitor.check_portfolio_risk_and_update",
        lambda: {
            "updated": True,
            "status": "DEGRADED_STALE_QUOTE",
            "price_stale": True,
            "warnings": ["300001 实时报价滞后 240s (> 180s)"],
            "alerts": [],
            "portfolio": {
                "cash": 25000.0,
                "positions": {"300001": {"name": "特锐德", "cost_price": 20.0, "current_price": 20.0, "total_shares": 1000}},
            },
        },
    )

    with caplog.at_level(logging.WARNING):
        daemon.job_intraday_monitor(force=False)

    assert "DEGRADED_STALE_QUOTE" in caplog.text
    assert len(sent_calls) == 1
    stale_card, stale_kw = sent_calls[0]
    assert "DEGRADED_STALE_QUOTE" in str(stale_card)
    assert stale_kw["priority"] == "critical"
    assert stale_kw["event_key"] == "intraday_DEGRADED_STALE_QUOTE"
    assert stale_kw["db_path"] == daemon.settings.DB_FILE

    # 2. 2 分钟内全量陈旧 (updated=False, status=DEGRADED_STALE_QUOTE) -> 300s 冷却期内不重复推飞书
    current_dt[0] = base_dt + dt.timedelta(minutes=2)
    monkeypatch.setattr(
        "src.risk.monitor.check_portfolio_risk_and_update",
        lambda: {
            "updated": False,
            "status": "DEGRADED_STALE_QUOTE",
            "price_stale": True,
            "warnings": ["300001 实时报价缺失"],
            "alerts": [],
            "portfolio": {"cash": 25000.0, "positions": {"300001": {"name": "特锐德"}}},
        },
    )
    daemon.job_intraday_monitor(force=False)
    assert len(sent_calls) == 1

    # 3. 满 5 分钟后再次触发 -> 允许再次推送
    current_dt[0] = base_dt + dt.timedelta(minutes=5)
    daemon.job_intraday_monitor(force=False)
    assert len(sent_calls) == 2


def test_next_day_auction_clears_defensive_plan(monkeypatch, tmp_path):
    """验证次日 09:15 集合竞价下发场景4熔断防守卡片后清空 defensive_plan.json，防次日重复下发"""
    from src.storage.json_storage import atomic_write_json, read_json_safe
    from src.scheduler.task_tracker import TaskExecutionTracker

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    daemon.settings.STORAGE_DIR = str(tmp_path)
    daemon.settings.PORTFOLIO_DIR = str(tmp_path / "portfolio")
    daemon.settings.LIVE_PORTFOLIO_FILE = str(tmp_path / "portfolio" / "live_portfolio.json")
    daemon.settings.DB_FILE = str(tmp_path / "portfolio.db")
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)

    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {"cash": 25000.0, "positions": {}})
    plan_file = tmp_path / "portfolio" / "defensive_plan.json"
    atomic_write_json(str(plan_file), {
        "date": "2026-12-01",
        "index_close": 1980.0,
        "index_ma20": 2050.0,
        "actions": [{"stock_code": "300001", "name": "特锐德", "action": "AUCTION_CLEAR"}],
    })

    sent_calls = []
    monkeypatch.setattr(
        "src.notify.feishu.send_feishu_card",
        lambda card, **kwargs: sent_calls.append((card, kwargs)) or True,
    )

    summary, metrics = daemon.job_next_day_auction()
    assert len(sent_calls) == 1
    assert sent_calls[0][1]["priority"] == "critical"
    assert metrics["强平/防守指令数"] == 1

    cleared_plan = read_json_safe(str(plan_file), {})
    assert cleared_plan["actions"] == []
    assert cleared_plan["dispatched_count"] == 1

    # 再次执行不应重发已清空的防守指令
    daemon.job_next_day_auction()
    assert len(sent_calls) == 1


def test_execute_task_claim_slot_idempotency_and_start_kwargs(monkeypatch, tmp_path):
    """验证 execute_task claim_slot=True 幂等锁与默认 claim_slot=False 向后兼容"""
    from src.scheduler.task_tracker import TaskExecutionTracker

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    daemon.settings.DB_FILE = str(tmp_path / "claims.db")
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)

    calls = [0]

    def _work():
        calls[0] += 1
        return "ok", {"n": calls[0]}

    # claim_slot=False (默认): 允许重复执行
    daemon.execute_task("weekly_decision", "测试周决策", "09:12", _work, send_feishu_on_success=False)
    daemon.execute_task("weekly_decision", "测试周决策", "09:12", _work, send_feishu_on_success=False)
    assert calls[0] == 2

    # claim_slot=True: 同周期仅首次执行，第二次幂等跳过
    res1 = daemon.execute_task("weekly_decision", "测试周决策", "09:12", _work, send_feishu_on_success=False, claim_slot=True)
    res2 = daemon.execute_task("weekly_decision", "测试周决策", "09:12", _work, send_feishu_on_success=False, claim_slot=True)
    assert calls[0] == 3
    assert res1 == ("ok", {"n": 3})
    assert "已认领跳过" in res2[0]

    # 验证 start() 为 cron 任务注册 claim_slot=True，而盘中轮询不启用单次锁
    added_jobs = {}
    monkeypatch.setattr(daemon.scheduler, "add_job", lambda func, trigger, **kw: added_jobs.setdefault(kw["id"], kw))
    monkeypatch.setattr(daemon.scheduler, "start", lambda: None)
    daemon.start()
    for jid in ("tdx_sync_quotes", "sync_data", "circuit_breaker_check", "weekend_retrain", "weekly_decision", "weekly_rebalance", "next_day_auction"):
        assert added_jobs[jid]["kwargs"]["claim_slot"] is True
    assert "kwargs" not in added_jobs["intraday_monitor"]


def test_circuit_breaker_check_loads_ma_from_kline_panel(monkeypatch, tmp_path):
    """验证大盘熔断核算从 kline_panel.parquet 加载真实 MA5/MA20，在个股破位时正确触发 AUCTION_CLEAR"""
    import pandas as pd
    from src.storage.json_storage import atomic_write_json, read_json_safe
    from src.scheduler.task_tracker import TaskExecutionTracker

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    daemon.settings.STORAGE_DIR = str(tmp_path)
    daemon.settings.DATA_DIR = str(tmp_path / "data")
    daemon.settings.PORTFOLIO_DIR = str(tmp_path / "portfolio")
    daemon.settings.LIVE_PORTFOLIO_FILE = str(tmp_path / "portfolio" / "live_portfolio.json")
    daemon.settings.DB_FILE = str(tmp_path / "portfolio.db")
    os.makedirs(daemon.settings.DATA_DIR, exist_ok=True)
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)

    # 构造 25 天连续下跌的 kline_panel.parquet：前 20 天均价 > 20，最新收盘跌破至 17.0
    dates = pd.date_range("2026-10-20", periods=25, freq="B").strftime("%Y-%m-%d").tolist()
    closes = [22.0] * 15 + [21.0, 20.5, 20.0, 19.5, 19.0, 18.5, 18.0, 17.6, 17.3, 17.0]
    panel_df = pd.DataFrame({"date": dates, "code": ["300001"] * 25, "close": closes})
    panel_df.to_parquet(os.path.join(daemon.settings.DATA_DIR, "kline_panel.parquet"), index=False)

    # live_portfolio.json 不含 ma5/ma20 字段（真实账本口径）
    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {
        "cash": 30000.0,
        "positions": {
            "300001": {"name": "特锐德", "cost_price": 18.0, "current_price": 17.0, "total_shares": 1000, "available_shares": 1000}
        },
    })
    monkeypatch.setattr(
        "src.risk.circuit_breaker.update_circuit_breaker_status",
        lambda: {
            "date": dates[-1],
            "status": "FULL_MELT",
            "freeze_buying": True,
            "max_position_limit": 0.0,
            "market_light": {"light": "RED"},
            "cyb_index": {"close": 1950.0, "ma20": 2050.0},
        },
    )

    daemon.job_circuit_breaker_check()
    plan = read_json_safe(os.path.join(daemon.settings.PORTFOLIO_DIR, "defensive_plan.json"), {})
    assert len(plan["actions"]) == 1
    assert plan["actions"][0]["stock_code"] == "300001"
    assert plan["actions"][0]["action"] == "AUCTION_CLEAR"


def test_weekly_decision_chip_flow_sell_fees_and_rebalance_warning(monkeypatch, tmp_path):
    """验证周决策透传 include_chip_flow、扣减卖出税费、记录 warning，并由周调仓卡片展示"""
    from src.storage.json_storage import atomic_write_json, read_json_safe
    from src.scheduler.task_tracker import TaskExecutionTracker

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    daemon.settings.STORAGE_DIR = str(tmp_path)
    daemon.settings.PORTFOLIO_DIR = str(tmp_path / "portfolio")
    daemon.settings.PENDING_ORDERS_FILE = str(tmp_path / "portfolio" / "pending_orders.json")
    daemon.settings.LIVE_PORTFOLIO_FILE = str(tmp_path / "portfolio" / "live_portfolio.json")
    daemon.settings.DB_FILE = str(tmp_path / "portfolio.db")
    daemon.settings.ENABLE_TOP20_CHIP_FLOW = True
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)

    atomic_write_json(str(tmp_path / "index_status.json"), {
        "status": "NORMAL",
        "freeze_buying": False,
        "market_light": {"light": "GREEN", "target_positions": 2, "max_position_limit": 1.0, "freeze_buying": False},
    })
    # 持有 1 只将被调出的标的 (1000 股 @ 10.0 = 10,000 -> 卖出税费: max(2.5, 5)=5 + 印花税 5 + 过户费 0.8 = 10.8 元)
    atomic_write_json(daemon.settings.LIVE_PORTFOLIO_FILE, {
        "cash": 10000.0,
        "positions": {
            "000001": {"name": "平安银行", "industry": "银行", "cost_price": 10.0, "current_price": 10.0, "total_shares": 1000, "available_shares": 1000}
        },
    })

    captured_chip_flag = []

    def fake_predict(include_chip_flow=False):
        captured_chip_flag.append(include_chip_flow)
        return [
            {"rank": 1, "code": "000612", "name": "焦作万方", "status": "✅ 选入组合 (Top-1)", "price": 10.0, "industry": "有色金属", "score": 0.09},
            {"rank": 2, "code": "300302", "name": "同有科技", "status": "✅ 跨行业选入 (Top-2)", "price": 10.0, "industry": "计算机", "score": 0.08},
            {"rank": 25, "code": "000001", "name": "平安银行", "status": "✅ 通过准入", "price": 10.0, "industry": "银行", "score": 0.01},
        ]

    monkeypatch.setattr("src.strategy.prediction_service.run_cross_sectional_prediction", fake_predict)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_stock_intelligence_bundle",
        lambda stocks, timeout=4.0: {"status": "FETCH_FAILED", "items": [], "errors": ["cls timeout"]},
    )

    captured_budget = []
    from src.strategy import capital as cap_mod
    orig_alloc = cap_mod.allocate_positions

    def spy_alloc(total_cash, target_count, candidates):
        captured_budget.append(total_cash)
        return orig_alloc(total_cash=total_cash, target_count=target_count, candidates=candidates)

    monkeypatch.setattr("src.strategy.capital.allocate_positions", spy_alloc)
    pre_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: pre_cards.append((card, kw)) or True)

    summary, metrics = daemon.job_weekly_decision()
    assert len(pre_cards) == 1
    pre_body = pre_cards[0][0]["card"]["elements"][0]["text"]["content"]
    assert "09:26" in pre_body and "备选" in pre_body
    assert captured_chip_flag == [True]
    # 10,000 + (10,000 - 10.8) = 19,989.20
    assert round(captured_budget[0], 2) == 19989.20
    assert metrics["is_fee_warning"] is True
    assert "cls timeout" in metrics["evidence_warning"]

    pending = read_json_safe(daemon.settings.PENDING_ORDERS_FILE, {})
    assert pending["is_fee_warning"] is True
    assert "cls timeout" in pending["evidence_warning"]

    sent_cards = []
    monkeypatch.setattr("src.scheduler.daemon._fetch_auction_open_quotes", lambda codes, timeout=5.0: {})
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append(card) or True)
    daemon.job_weekly_rebalance()
    assert len(sent_cards) == 1
    body = sent_cards[0]["card"]["elements"][0]["text"]["content"]
    assert "cls timeout" in body
    assert "免5佣金磨损提示" in body
    assert "排名第25位" in body
    assert "GREEN绿灯" in body


def test_auction_open_calibration_skips_gap_down_and_substitutes(monkeypatch, tmp_path):
    """验证 09:26 集合竞价大幅低开 (<= -3%) 触发熔断跳过并跨行业递补下一只合格标的，且重算真实开盘价/止损线"""
    from src.storage.json_storage import atomic_write_json, read_json_safe
    from src.scheduler.task_tracker import TaskExecutionTracker

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    daemon.settings.STORAGE_DIR = str(tmp_path)
    daemon.settings.PORTFOLIO_DIR = str(tmp_path / "portfolio")
    daemon.settings.PENDING_ORDERS_FILE = str(tmp_path / "portfolio" / "pending_orders.json")
    daemon.settings.LIVE_PORTFOLIO_FILE = str(tmp_path / "portfolio" / "live_portfolio.json")
    daemon.settings.DB_FILE = str(tmp_path / "portfolio.db")
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)

    atomic_write_json(str(tmp_path / "index_status.json"), {
        "status": "BULL_SAFE",
        "freeze_buying": False,
        "market_light": {"light": "YELLOW", "target_positions": 1, "max_position_limit": 0.5, "freeze_buying": False},
    })
    atomic_write_json(daemon.settings.PENDING_ORDERS_FILE, {
        "date": "2026-12-07",
        "market_light": "YELLOW",
        "target_positions": 1,
        "budget_cash": 25000.0,
        "evidence_status": "AVAILABLE",
        "evidence_warning": "",
        "is_fee_warning": False,
        "candidate_pool": [
            {"code": "603706", "name": "东方环宇", "industry": "公用事业", "price": 21.25, "score": 0.0145, "take_profit": 30.26},
            {"code": "603358", "name": "华达科技", "industry": "汽车", "price": 17.36, "score": 0.0105, "take_profit": 21.00},
        ],
        "orders": [
            {
                "order_id": "ORD_2026-12-07_600685_SELL",
                "date": "2026-12-07",
                "code": "600685",
                "name": "中船防务",
                "industry": "国防军工",
                "action": "SELL",
                "target_shares": 200,
                "order_price": 23.83,
                "stop_loss_price": 21.76,
                "reason": "排名第120位(得分0.0010)，跌出Top-15缓冲带",
                "status": "PENDING",
            },
            {
                "order_id": "ORD_2026-12-07_603706_BUY",
                "date": "2026-12-07",
                "code": "603706",
                "name": "东方环宇",
                "industry": "公用事业",
                "action": "BUY",
                "target_shares": 1100,
                "order_price": 21.25,
                "stop_loss_price": 19.55,
                "status": "PENDING",
            },
        ],
    })

    # 模拟 09:26 集合竞价行情：603706 低开 -4.99% (20.19 vs 21.25)，603358 平开 +0.23% (17.40 vs 17.36)
    monkeypatch.setattr(
        "src.scheduler.daemon._fetch_auction_open_quotes",
        lambda codes, timeout=5.0: {
            "603706": {"open": 20.19, "last_close": 21.25, "price": 20.19},
            "603358": {"open": 17.40, "last_close": 17.36, "price": 17.40},
        },
    )
    sent_cards = []
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: sent_cards.append(card) or True)

    daemon.job_weekly_rebalance()

    updated = read_json_safe(daemon.settings.PENDING_ORDERS_FILE, {})
    buys = [o for o in updated["orders"] if o["action"] == "BUY"]
    assert len(buys) == 1
    assert buys[0]["code"] == "603358"
    assert buys[0]["order_price"] == 17.40
    assert buys[0]["open_calibrated"] is True
    assert buys[0]["stop_loss_price"] == round(17.40 * 0.92, 2)
    assert buys[0]["target_shares"] == 1400  # int(25000 / 17.40 / 100) * 100

    assert len(sent_cards) == 1
    body = sent_cards[0]["card"]["elements"][0]["text"]["content"]
    assert "YELLOW黄灯" in body
    assert "跳过 `603706` 东方环宇" in body
    assert "603358" in body
    assert "今开校准价: 17.4元" in body
    assert "排名第120位" in body


def test_weekend_retrain_low_ram_and_switch_guard(monkeypatch, tmp_path, caplog):
    """验证低内存 (<2500MB) 与 WEEKEND_RETRAIN_ENABLED=False 时自动跳过重训防 OOM，大内存时正常执行"""
    import logging
    from types import SimpleNamespace
    from src.scheduler.daemon import get_system_total_ram_mb
    from src.scheduler.task_tracker import TaskExecutionTracker

    # 本机真实内存检测应返回正数
    assert get_system_total_ram_mb() > 0.0

    daemon = QuantDaemon()
    daemon.tracker = TaskExecutionTracker(status_file=str(tmp_path / "task_status.json"))
    monkeypatch.setattr(daemon.settings, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(daemon.settings, "MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(daemon.settings, "PORTFOLIO_DIR", str(tmp_path / "portfolio"))
    monkeypatch.setattr(daemon.settings, "LIVE_PORTFOLIO_FILE", str(tmp_path / "portfolio" / "live_portfolio.json"))
    monkeypatch.setattr(daemon.settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr("src.scheduler.daemon.notify_task_finished", lambda **kw: None)
    monkeypatch.setattr("src.notify.feishu.send_feishu_card", lambda card, **kw: True)

    train_calls = [0]

    def fake_train():
        train_calls[0] += 1
        return SimpleNamespace(summary={"objective": "huber", "oos_rank_ic": 0.06})

    monkeypatch.setattr("scripts.train_model.train_pipeline", fake_train)

    # 1. 模拟 893 MB 云主机：应跳过 train_pipeline()
    monkeypatch.setattr("src.scheduler.daemon.get_system_total_ram_mb", lambda: 893.0)
    daemon.settings.WEEKEND_RETRAIN_ENABLED = True
    with caplog.at_level(logging.WARNING):
        summary1, metrics1 = daemon.job_weekend_retrain()
    assert train_calls[0] == 0
    assert metrics1["重训状态"] == "已跳过 (低内存保护)"
    assert "跳过本地重训" in caplog.text

    # 2. 大内存 4096 MB 但 WEEKEND_RETRAIN_ENABLED=False：同样跳过
    monkeypatch.setattr("src.scheduler.daemon.get_system_total_ram_mb", lambda: 4096.0)
    daemon.settings.WEEKEND_RETRAIN_ENABLED = False
    summary2, metrics2 = daemon.job_weekend_retrain()
    assert train_calls[0] == 0
    assert metrics2["重训状态"] == "已跳过 (开关关闭)"

    # 3. 大内存 4096 MB 且 WEEKEND_RETRAIN_ENABLED=True：正常调用 train_pipeline()
    daemon.settings.WEEKEND_RETRAIN_ENABLED = True
    summary3, metrics3 = daemon.job_weekend_retrain()
    assert train_calls[0] == 1
    assert metrics3["重训状态"] == "已完成"
    assert metrics3["样本外 RankIC"] == 0.06



