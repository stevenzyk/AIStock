import os
from pathlib import Path
import pandas as pd
import numpy as np

from src.config import get_settings
from src.storage.json_storage import atomic_write_json
from src.strategy.prediction_service import run_cross_sectional_prediction
from src.risk.circuit_breaker import get_circuit_breaker_status

def test_web_app_file_structure_and_no_mock_data():
    root = Path(__file__).resolve().parent.parent
    web_app = root / "src" / "web" / "app.py"
    web_script = root / "scripts" / "web_trade_confirm.py"
    
    assert web_app.exists()
    assert web_script.exists()
    
    content = web_app.read_text(encoding="utf-8")
    # 验证 7 大 Tab 标签页全部包含在 Web 控制台内
    assert "📊 资产看板与持仓雷达" in content
    assert "⚙️ 系统参数与策略配置" in content
    assert "📈 AI 选股与截面预测透视" in content
    assert "📰 舆情公告与风控研判台" in content
    assert "📝 调仓执行与回执确认中心" in content
    assert "🛡️ 数据管理与通达信对账中心" in content
    assert "📋 任务调度与运行日志监控" in content
    assert "0.0.0.0" in content
    assert "LIVE_PORTFOLIO_FILE" in content
    assert "load_watchlist" in content
    assert "load_intelligence_audit" in content
    assert "WATCHLIST_ALERT_ENABLED" in content
    assert "MIN_ORDER_AMOUNT_LIMIT" in content
    assert "@st.fragment" in content, "Web控制台必须采用 st.fragment 实现无感自动刷新"
    assert "render_intraday_monitor_widget" in content
    assert "INTRADAY_HEARTBEAT_ENABLED" in content
    assert "save_env_updates" in content
    assert "_push_portfolio_sync_notice" in content
    
    # 刚性治理红线：严禁在 Web 控制台写死任何 Mock 假数据
    assert "mock_candidates" not in content, "Web控制台严禁包含 mock_candidates 假数据"
    assert "mock_checks" not in content, "Web控制台严禁包含 mock_checks 假数据"
    assert "mock_index_close" not in content, "Web控制台严禁包含 mock_index_close 假点位"
    assert "3.85%" not in content, "Web控制台严禁硬编码 3.85% 伪造回撤"

def test_prediction_service_execution(tmp_path):
    settings = get_settings()
    data_file = tmp_path / "daily_test.parquet"
    model_file = tmp_path / "model_test.txt"
    
    # 构造真实日线模拟测试截面 (覆盖沪主板 600、深主板 000、创业板 300、科创板 688)
    dates = pd.date_range("2026-09-01", periods=25)
    records = []
    codes = ["600000", "000001", "300001", "300004", "688001"]
    industries = ["银行", "银行", "电力设备", "电子", "机械设备"]
    for code, ind in zip(codes, industries):
        for d in dates:
            records.append({
                "date": d,
                "code": code,
                "name": f"标的_{code}",
                "industry": ind,
                "close": 24.50 if code != "300004" else 55.0, # 300004 超过 30 元上限
                "volume": 200000.0,
                "amount_20d_rank_pct": 0.5,
                "list_days": 365,
                "is_st": False,
                "is_consecutive_down_limit": False,
                "amplitude_5d_rank_pct": 0.5,
                "debt_to_assets": 0.40,
                "goodwill_to_net_assets": 0.10,
                "is_consecutive_loss": False
            })
    df = pd.DataFrame(records)
    df.to_parquet(data_file)
    
    # 执行预测服务
    results = run_cross_sectional_prediction(
        data_path=str(data_file),
        model_path=str(model_file)
    )
    
    assert len(results) > 0
    # 验证板块标记字段
    boards = {r["code"]: r["board"] for r in results}
    assert boards.get("600000") == "沪主板"
    assert boards.get("000001") == "深主板"
    assert boards.get("300001") == "创业板"
    assert boards.get("688001") == "科创板"

    # 验证科创板被门禁拦截
    stk_688 = next((r for r in results if r["code"] == "688001"), None)
    assert stk_688 is not None
    assert "科创板标的拦截" in stk_688["status"]

def test_circuit_breaker_cache_reading(tmp_path):
    # 测试大盘熔断状态读取真实缓存
    settings = get_settings()
    status_file = tmp_path / "index_status.json"
    cache_record = {
        "index_code": "399102.SZ",
        "close": 2150.0,
        "ma20": 2110.0,
        "is_melted": False,
        "date": "2026-10-12"
    }
    atomic_write_json(str(status_file), cache_record)
    
    # 注入临时目录环境
    original_storage = settings.STORAGE_DIR
    settings.STORAGE_DIR = str(tmp_path)
    try:
        res = get_circuit_breaker_status(force_refresh=False)
        assert res is not None
        assert res["close"] == 2150.0
        assert res["is_melted"] is False
    finally:
        settings.STORAGE_DIR = original_storage

def test_streamlit_app_executes_without_errors():
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parent.parent
    web_app = root / "src" / "web" / "app.py"
    at = AppTest.from_file(str(web_app), default_timeout=10).run()
    assert len(at.exception) == 0, f"Streamlit app threw unhandled exceptions: {at.exception}"

def test_streamlit_security_config():
    root = Path(__file__).resolve().parent.parent
    config_file = root / ".streamlit" / "config.toml"
    assert config_file.exists(), ".streamlit/config.toml 必须存在"
    
    content = config_file.read_text(encoding="utf-8")
    assert "port = 8601" in content
    assert "enableCORS = false" in content
    assert "enableXsrfProtection = true" in content
    assert "gatherUsageStats = false" in content
    assert "showErrorDetails = false" in content

def test_web_app_auth_gate_integration():
    root = Path(__file__).resolve().parent.parent
    app_file = root / "src" / "web" / "app.py"
    content = app_file.read_text(encoding="utf-8")
    
    # 验证引入了认证守卫
    assert "from src.web.auth import render_login_gate" in content
    assert "render_login_gate()" in content
    assert "render_logout_button" in content
    # 验证飞书 Webhook 密码框脱敏
    assert 'type="password"' in content


def test_streamlit_app_authenticated_executes_all_tabs():
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parent.parent
    web_app = root / "src" / "web" / "app.py"
    at = AppTest.from_file(str(web_app), default_timeout=15)
    at.session_state["authenticated"] = True
    at.session_state["current_user"] = "admin"
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 7


def test_web_app_m5_ux_features_present():
    root = Path(__file__).resolve().parent.parent
    content = (root / "src" / "web" / "app.py").read_text(encoding="utf-8")
    assert "刷新双指数20MA" not in content
    assert "MarketLight" in content
    assert "Check-Ticker" in content
    assert "FEISHU_SECRET" in content
    assert "sanitize_diagnostic_text" in content
    assert "parse_broker_csv" in content
    assert "DATA_SOURCE_BREAKERS" in content
    assert "mock_" not in content.lower(), "Web控制台严禁包含任何 mock_* 标识符"
    assert "finance_panel.parquet" in content
    assert "DEGRADED_STALE_QUOTE" in content
    assert "job_claims" in content
    assert "dedup_hash" in content
    assert "len(df_panel)" not in content


def _override_settings_paths(monkeypatch, tmp_path: Path):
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
    monkeypatch.setattr(settings, "WATCHLIST_FILE", str(portfolio_dir / "watchlist.json"))
    monkeypatch.setattr(settings, "INTELLIGENCE_AUDIT_FILE", str(portfolio_dir / "intelligence_audit.json"))
    monkeypatch.setattr(settings, "DB_FILE", str(storage_dir / "portfolio.db"))
    monkeypatch.setattr(settings, "FEISHU_WEBHOOK_URL", "")
    return settings


def test_web_tab1_stale_quote_and_evidence_warning_and_tab6_job_claims(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from src.storage.db import try_claim_job

    settings = _override_settings_paths(monkeypatch, tmp_path)
    atomic_write_json(
        os.path.join(settings.LOG_DIR, "intraday_monitor_status.json"),
        {
            "timestamp": "2026-12-02 10:05:00",
            "status": "DEGRADED_STALE_QUOTE",
            "price_stale": True,
            "warnings": ["300001 实时报价滞后 360s (> 180s)，判定行情失真"],
            "positions_count": 1,
            "details": [
                {
                    "code": "300001",
                    "name": "特锐德",
                    "current_price": 24.5,
                    "stop_loss_price": 22.54,
                    "buffer_pct": 8.0,
                    "price_stale": True,
                }
            ],
            "alerts": [],
        },
    )
    atomic_write_json(
        settings.LIVE_PORTFOLIO_FILE,
        {
            "cash": 25500.0,
            "total_equity": 50000.0,
            "total_asset": 50000.0,
            "price_stale": True,
            "positions": {
                "300001": {
                    "name": "特锐德",
                    "industry": "电力设备",
                    "entry_date": "2026-12-01",
                    "total_shares": 1000,
                    "available_shares": 1000,
                    "cost_price": 24.5,
                    "current_price": 24.5,
                    "stop_loss_price": 22.54,
                    "price_stale": True,
                    "lock_status": "UNLOCKED",
                }
            },
        },
    )
    atomic_write_json(
        settings.PENDING_ORDERS_FILE,
        {
            "date": "2026-12-02",
            "evidence_status": "FETCH_FAILED",
            "evidence_warning": "巨潮公告接口超时 (FETCH_FAILED)",
            "orders": [],
        },
    )
    try_claim_job(settings.DB_FILE, "2026-12-02", "weekly_decision")

    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "src" / "web" / "app.py"), default_timeout=15)
    at.session_state["authenticated"] = True
    at.session_state["current_user"] = "admin"
    at.run()

    assert len(at.exception) == 0
    all_warnings = " ".join(w.value for w in at.warning)
    all_errors = " ".join(e.value for e in at.error)
    assert "DEGRADED_STALE_QUOTE" in all_errors
    assert "DEGRADED_STALE_QUOTE" in all_warnings
    assert "FETCH_FAILED" in all_warnings

    claimed_frames = [df.value for df in at.dataframe if "workload" in df.value.columns]
    assert len(claimed_frames) == 1
    assert "weekly_decision" in set(claimed_frames[0]["workload"].tolist())


def test_web_tab3_check_ticker_hydration_and_manual_predict_flag(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    settings = _override_settings_paths(monkeypatch, tmp_path)
    df_daily = pd.DataFrame([
        {
            "date": "2026-12-01",
            "code": "300002",
            "name": "神州泰岳",
            "industry": "传媒",
            "close": 12.5,
            "volume": 500000.0,
            "amount": 6250000.0,
            "amount_20d_rank_pct": 0.25,
            "list_days": 500,
            "is_st": False,
            "is_consecutive_down_limit": False,
            "amplitude_5d_rank_pct": 0.45,
        }
    ])
    df_daily.to_parquet(Path(settings.DATA_DIR) / "daily_2026-12-01.parquet", index=False)

    df_fin = pd.DataFrame([
        {
            "code": "300002",
            "effective_date": "2026-10-31",
            "debt_to_assets": 0.25,
            "goodwill_to_net_assets": 0.05,
            "is_consecutive_loss": False,
            "roe": 12.0,
            "net_profit_growth": 18.0,
        }
    ])
    df_fin.to_parquet(Path(settings.FINANCE_DIR) / "finance_panel.parquet", index=False)

    captured_calls = []
    import src.strategy.prediction_service as pred_mod

    def _fake_predict(**kwargs):
        captured_calls.append(kwargs)
        return []

    monkeypatch.setattr(pred_mod, "run_cross_sectional_prediction", _fake_predict)
    monkeypatch.setattr(settings, "ENABLE_TOP20_CHIP_FLOW", True)
    monkeypatch.setattr(settings, "ALLOW_CHINEXT", True)

    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "src" / "web" / "app.py"), default_timeout=15)
    at.session_state["authenticated"] = True
    at.session_state["current_user"] = "admin"
    at.run()
    assert len(at.exception) == 0

    metric_deltas = [m.delta for m in at.metric]
    assert "finance_panel.parquet" in metric_deltas

    # Check-Ticker 从 parquet 回填并全部门禁通过
    at.text_input(key="check_ticker_code").set_value("300002")
    chk_btn = next(b for b in at.button if "Check-Ticker" in b.label)
    chk_btn.click()
    at.run()
    assert len(at.exception) == 0
    assert any("全部门禁通过" in md.value for md in at.markdown)

    # Check-Ticker 优先从 ai_candidates.json 门禁指标水合
    atomic_write_json(
        os.path.join(settings.PORTFOLIO_DIR, "ai_candidates.json"),
        [
            {
                "rank": 1,
                "code": "300001",
                "name": "特锐德",
                "board": "创业板",
                "industry": "电力设备",
                "score": 0.92,
                "price": 24.5,
                "volume": 300000.0,
                "amount_20d_rank_pct": 0.2,
                "list_days": 600,
                "amplitude_5d_rank_pct": 0.4,
                "is_st": False,
                "is_consecutive_down_limit": False,
                "debt_to_assets": 0.45,
                "goodwill_to_net_assets": 0.05,
                "is_consecutive_loss": False,
                "status": "✅ 选入组合 (Top-1)",
            }
        ],
    )
    at.text_input(key="check_ticker_code").set_value("300001")
    next(b for b in at.button if "Check-Ticker" in b.label).click()
    at.run()
    assert len(at.exception) == 0
    assert any("300001" in md.value and "全部门禁通过" in md.value for md in at.markdown)

    # Manual Predict 透传 include_chip_flow
    pred_btn = next(b for b in at.button if "Manual Predict" in b.label)
    pred_btn.click()
    at.run()
    assert len(at.exception) == 0
    assert captured_calls and captured_calls[0].get("include_chip_flow") is True


def test_web_tab4_prefill_dedup_addon_buy_and_t1_sell_guard(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from src.storage.json_storage import read_json_safe
    from src.storage.db import get_db_connection

    settings = _override_settings_paths(monkeypatch, tmp_path)
    atomic_write_json(
        settings.LIVE_PORTFOLIO_FILE,
        {
            "cash": 30000.0,
            "total_equity": 50000.0,
            "total_asset": 50000.0,
            "positions": {
                "300001": {
                    "name": "特锐德",
                    "stock_name": "特锐德",
                    "industry": "电力设备",
                    "industry_sw1": "电力设备",
                    "entry_date": "2026-11-25",
                    "shares": 1000,
                    "total_shares": 1000,
                    "available_shares": 1000,
                    "cost_price": 20.0,
                    "current_price": 22.0,
                    "stop_loss_price": 18.4,
                    "max_price_since_entry": 22.5,
                    "lock_status": "UNLOCKED",
                }
            },
        },
    )

    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "src" / "web" / "app.py"), default_timeout=15)
    at.session_state["authenticated"] = True
    at.session_state["current_user"] = "admin"
    at.run()
    assert len(at.exception) == 0

    # 1. 解析成交回报并一键回填表单（加仓 500 股 @ 23.00）
    at.text_area(key="receipt_quick_text").set_value("2026-12-01 买入 300001 特锐德 500股 成交均价 23.00")
    at.run()
    prefill_btn = next(b for b in at.button if b.key == "btn_prefill_receipt")
    prefill_btn.click()
    at.run()
    assert at.session_state["confirm_stock_code"] == "300001"
    assert at.session_state["confirm_exec_shares"] == 500
    assert at.session_state["confirm_exec_price"] == 23.0

    # 2. 提交加仓买入，验证加权成本、保留 entry_date 与 available_shares、写入 dedup_hash
    commit_btn = next(b for b in at.button if "Commit" in b.label)
    commit_btn.click()
    at.run()
    assert len(at.exception) == 0

    saved = read_json_safe(settings.LIVE_PORTFOLIO_FILE, {})
    pos = saved["positions"]["300001"]
    assert pos["total_shares"] == 1500
    assert pos["available_shares"] == 1000
    assert pos["entry_date"] == "2026-11-25"
    assert pos["cost_price"] == 21.0

    with get_db_connection(settings.DB_FILE) as conn:
        rows = conn.execute("SELECT direction, shares, price, dedup_hash FROM trade_records").fetchall()
    assert len(rows) == 1
    assert rows[0]["direction"] == "BUY"
    assert rows[0]["shares"] == 500
    assert rows[0]["dedup_hash"]

    # 3. 再次一键回填并提交完全相同的回执 -> 必须被 dedup_hash 拦截
    at.text_area(key="receipt_quick_text").set_value("2026-12-01 买入 300001 特锐德 500股 成交均价 23.00")
    at.run()
    next(b for b in at.button if b.key == "btn_prefill_receipt").click()
    at.run()
    next(b for b in at.button if "Commit" in b.label).click()
    at.run()
    assert any("重复成交回执" in w.value for w in at.warning)
    assert read_json_safe(settings.LIVE_PORTFOLIO_FILE, {})["positions"]["300001"]["total_shares"] == 1500

    # 4. 尝试卖出 1200 股（超过 available_shares=1000，虽然 <= total_shares=1500）-> 触发 T+1 拦截
    at.text_input(key="confirm_stock_code").set_value("300001")
    at.selectbox(key="confirm_direction").set_value("卖出 (SELL)")
    at.number_input(key="confirm_exec_shares").set_value(1200)
    at.number_input(key="confirm_exec_price").set_value(23.5)
    next(b for b in at.button if "Commit" in b.label).click()
    at.run()
    assert any("T+1" in e.value for e in at.error)
    assert read_json_safe(settings.LIVE_PORTFOLIO_FILE, {})["positions"]["300001"]["total_shares"] == 1500

    # 5. 卖出 1000 股（<= available_shares=1000）-> 放行并扣减 available_shares 与 total_shares
    at.number_input(key="confirm_exec_shares").set_value(1000)
    next(b for b in at.button if "Commit" in b.label).click()
    at.run()
    assert len(at.exception) == 0
    pos_after_sell = read_json_safe(settings.LIVE_PORTFOLIO_FILE, {})["positions"]["300001"]
    assert pos_after_sell["total_shares"] == 500
    assert pos_after_sell["available_shares"] == 0


def test_web_tab5_sync_historical_panel_returns_path_no_typeerror(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import src.data.history_panel as hp_mod

    settings = _override_settings_paths(monkeypatch, tmp_path)
    out_parquet = Path(settings.DATA_DIR) / "kline_panel.parquet"
    pd.DataFrame([{"code": "300001", "date": "2026-12-01", "close": 24.5}]).to_parquet(out_parquet, index=False)

    monkeypatch.setattr(hp_mod, "sync_historical_panel", lambda: out_parquet)

    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "src" / "web" / "app.py"), default_timeout=15)
    at.session_state["authenticated"] = True
    at.session_state["current_user"] = "admin"
    at.run()
    assert len(at.exception) == 0

    hist_btn = next(b for b in at.button if "--history" in b.label)
    hist_btn.click()
    at.run()
    assert len(at.exception) == 0
    assert any("kline_panel.parquet" in s.value for s in at.success)


def test_web_tab5_disables_retrain_and_history_buttons_on_low_ram(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import src.utils.system_guard as sg_mod

    _override_settings_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(sg_mod, "get_system_total_ram_mb", lambda: 1707.0)

    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "src" / "web" / "app.py"), default_timeout=15)
    at.session_state["authenticated"] = True
    at.session_state["current_user"] = "admin"
    at.run()
    assert len(at.exception) == 0

    retrain_btn = next(b for b in at.button if "增量重训" in b.label)
    hist_btn = next(b for b in at.button if "--history" in b.label)
    assert retrain_btn.disabled is True
    assert hist_btn.disabled is True


def test_build_candidate_action_advice_covers_melt_yellow_and_holdings():
    from src.web.app import _build_candidate_action_advice

    cyb_melt_idx = {
        "status": "PARTIAL_MELT_CYB",
        "freeze_buying": False,
        "cyb_index": {"is_melted": True},
        "market_light": {"light": "YELLOW", "target_positions": 1, "freeze_buying": False},
    }
    green_idx = {
        "status": "BULL_SAFE",
        "freeze_buying": False,
        "market_light": {"light": "GREEN", "target_positions": 2, "freeze_buying": False},
    }
    red_idx = {
        "status": "FULL_MELT",
        "freeze_buying": True,
        "market_light": {"light": "RED", "target_positions": 0, "freeze_buying": True},
    }

    # 1. 创业板局部熔断时，创业板 Top-1 应提示暂不买入
    adv_cyb = _build_candidate_action_advice(
        {"rank": 3, "code": "301096", "board": "创业板", "status": "✅ 选入组合 (Top-1)", "chip_warning": "⚠️ 筹码发散(高回撤风险)"},
        idx_data=cyb_melt_idx,
        positions={},
    )
    assert "暂不买入" in adv_cyb and "创业板综指跌破20MA" in adv_cyb

    # 2. 黄灯限 1 只时，沪主板 Top-2 提示暂不买入
    adv_yellow_t2 = _build_candidate_action_advice(
        {"rank": 4, "code": "605100", "board": "沪主板", "status": "✅ 跨行业选入 (Top-2)", "chip_warning": "⚪ 正常"},
        idx_data=cyb_melt_idx,
        positions={},
    )
    assert "暂不买入" in adv_yellow_t2 and "黄灯" in adv_yellow_t2

    # 3. 绿灯正常入选且带筹码发散提示 -> 建议关注买入并提醒严守-8%止损
    adv_buy = _build_candidate_action_advice(
        {"rank": 1, "code": "605100", "board": "沪主板", "status": "✅ 选入组合 (Top-1)", "chip_warning": "⚠️ 筹码发散(高回撤风险)"},
        idx_data=green_idx,
        positions={},
    )
    assert "建议关注买入" in adv_buy and "严守-8%止损" in adv_buy

    # 4. 红灯全面禁买
    adv_red = _build_candidate_action_advice(
        {"rank": 1, "code": "605100", "board": "沪主板", "status": "✅ 选入组合 (Top-1)", "chip_warning": "⚪ 正常"},
        idx_data=red_idx,
        positions={},
    )
    assert "暂不买入" in adv_red and "红灯熔断" in adv_red

    # 5. 在手持仓跌出 Top-15 缓冲带 -> 建议卖出
    adv_sell = _build_candidate_action_advice(
        {"rank": 120, "code": "600685", "board": "沪主板", "status": "备选池 (Rank 120)", "chip_warning": "⚪ 正常"},
        idx_data=green_idx,
        positions={"600685": {"shares": 200}},
    )
    assert "建议卖出" in adv_sell and "Top-15" in adv_sell


def test_hydrate_check_ticker_backfills_cashflow_even_from_legacy_candidates(tmp_path):
    """验证旧版 ai_candidates.json 仅含 9 项旧门禁字段时，Check-Ticker 仍会触发回填 cashflow_to_assets。"""
    from types import SimpleNamespace
    import pandas as pd
    from src.web.app import _hydrate_check_ticker_row
    from src.strategy.universe import check_hard_filters

    data_dir = tmp_path / "data"
    fin_dir = data_dir / "finance_parquet"
    fin_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "code": "600888",
            "effective_date": "2026-10-30",
            "debt_to_assets": 0.45,
            "goodwill_to_net_assets": 0.05,
            "cashflow_to_assets": -0.09,
            "is_consecutive_loss": False,
        }
    ]).to_parquet(fin_dir / "finance_panel.parquet", index=False)

    legacy_candidates = [{
        "code": "600888",
        "name": "旧缓存失血股",
        "price": 15.0,
        "amount_20d_rank_pct": 0.3,
        "list_days": 500,
        "amplitude_5d_rank_pct": 0.4,
        "debt_to_assets": 0.45,
        "goodwill_to_net_assets": 0.05,
        "is_st": False,
        "is_consecutive_down_limit": False,
        "is_consecutive_loss": False,
        "volume": 100000.0,
    }]
    fake_settings = SimpleNamespace(DATA_DIR=str(data_dir), FINANCE_DIR=str(fin_dir))
    hydrated = _hydrate_check_ticker_row("600888", legacy_candidates, fake_settings)
    assert hydrated["cashflow_to_assets"] == -0.09
    diag = check_hard_filters(hydrated)
    assert diag["passed"] is False
    cfa_item = next(c for c in diag["checks"] if c["field"] == "cashflow_to_assets")
    assert cfa_item["status"] == "fail"




