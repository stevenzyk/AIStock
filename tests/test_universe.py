import pandas as pd
from src.strategy.universe import apply_universe_admission_gates, get_stock_board

def test_stock_board_identification():
    assert get_stock_board("600519") == "沪主板"
    assert get_stock_board("601398.SH") == "沪主板"
    assert get_stock_board("000001") == "深主板"
    assert get_stock_board("002594.SZ") == "深主板"
    assert get_stock_board("300750") == "创业板"
    assert get_stock_board("301001.SZ") == "创业板"
    assert get_stock_board("688981") == "科创板"
    assert get_stock_board("830946") == "北交所"

def test_universe_gates(monkeypatch):
    from src.config import get_settings
    monkeypatch.setattr(get_settings(), "ALLOW_CHINEXT", False)

    df = pd.DataFrame([
        # 1. 创业板 300001 (默认 ALLOW_CHINEXT=False 时拦截)
        {"code": "300001", "name": "特锐德", "price": 25.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.45, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 2. 合格标的 (沪市主板 600000, 股价 <= 30.0, 财务健康)
        {"code": "600000", "name": "浦发银行", "price": 9.50, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.45, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 3. 合格标的 (深市主板 000001, 股价 <= 30.0, 财务健康)
        {"code": "000001", "name": "平安银行", "price": 11.20, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.45, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 4. 板块拦截: 科创板 (688001 - 需50万门槛)
        {"code": "688001", "name": "华兴源创", "price": 25.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.45, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 5. 板块拦截: 北交所 (830946 - 需50万门槛)
        {"code": "830946", "name": "森萱医药", "price": 10.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.45, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 6. 股价超标 (> 30.0，如 32.0)
        {"code": "600002", "name": "超价股", "price": 32.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 7. 流动性不足 (末尾 15%)
        {"code": "600003", "name": "低流动性", "price": 18.0, "amount_20d_rank_pct": 0.90, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 8. 上市未满 180 天
        {"code": "600004", "name": "次新股", "price": 15.0, "amount_20d_rank_pct": 0.5, "list_days": 120, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 9. ST / 退市
        {"code": "600005", "name": "*ST探路者", "price": 8.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": True, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 10. 近 5 日振幅前 5%
        {"code": "600006", "name": "高振幅股", "price": 22.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.03, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 11. 财务排雷: 资产负债率 > 70%
        {"code": "600007", "name": "高负债股", "price": 20.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.85, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 12. 财务排雷: 商誉占净资产 > 30%
        {"code": "600008", "name": "高商誉股", "price": 20.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.40, "goodwill_to_net_assets": 0.45, "is_consecutive_loss": False},
        # 13. 财务排雷: 连续亏损
        {"code": "600009", "name": "连亏股", "price": 20.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.40, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": True},
    ])

    qualified = apply_universe_admission_gates(df)
    assert set(qualified["code"].tolist()) == {"600000", "000001"}
    assert set(qualified["board"].tolist()) == {"沪主板", "深主板"}

    # 开启 ALLOW_CHINEXT=True 时 300001 放行
    monkeypatch.setattr(get_settings(), "ALLOW_CHINEXT", True)
    qualified_chi = apply_universe_admission_gates(df)
    assert set(qualified_chi["code"].tolist()) == {"300001", "600000", "000001"}
    assert set(qualified_chi["board"].tolist()) == {"创业板", "沪主板", "深主板"}


def test_universe_strict_missing_financials_st_name_and_suspended(monkeypatch):
    from src.strategy.universe import check_hard_filters, hard_filter_waterfall
    from src.strategy.industry_filter import select_top_candidates_with_industry_exclusion

    df = pd.DataFrame([
        {"code": "600010", "name": "健康股", "price": 15.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "amount": 15000.0, "debt_to_assets": 0.4, "goodwill_to_net_assets": 0.05},
        {"code": "600011", "name": "ST名称陷阱", "price": 10.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "amount": 10000.0, "debt_to_assets": 0.4, "goodwill_to_net_assets": 0.05},
        {"code": "600012", "name": "停牌股", "price": 10.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 0.0, "amount": 0.0, "debt_to_assets": 0.4, "goodwill_to_net_assets": 0.05},
        {"code": "600013", "name": "缺财报股", "price": 12.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "amount": 12000.0, "debt_to_assets": None, "goodwill_to_net_assets": None},
    ])
    qualified = apply_universe_admission_gates(df)
    assert qualified["code"].tolist() == ["600010"]

    waterfall = hard_filter_waterfall(df)
    assert waterfall["total"] == 4
    assert waterfall["admitted"] == 1
    assert len(waterfall["stages"]) == 12

    diag = check_hard_filters({"code": "600013", "name": "缺财报股", "price": 12.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0})
    assert diag["passed"] is False
    statuses = {c["field"]: c["status"] for c in diag["checks"]}
    assert statuses["debt_to_assets"] == "missing"
    assert statuses["goodwill_to_net_assets"] == "missing"
    assert statuses["cashflow_to_assets"] == "pass"

    # 默认 ALLOW_CHINEXT=False 时创业板诊断明确给出原因
    diag_chi = check_hard_filters({"code": "300001", "name": "特锐德", "price": 15.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "debt_to_assets": 0.4, "goodwill_to_net_assets": 0.05})
    assert diag_chi["passed"] is False
    board_chk = next(c for c in diag_chi["checks"] if c["field"] == "board")
    assert board_chk["status"] == "fail"
    assert "ALLOW_CHINEXT=false" in board_chk["reason"]

    # 未知/其他行业不能被同时选入两次
    picks = select_top_candidates_with_industry_exclusion([
        {"code": "300021", "industry": "其他"},
        {"code": "300022", "industry": "未知"},
        {"code": "300023", "industry": "计算机"},
    ], n=2)
    assert [p["code"] for p in picks] == ["300021", "300023"]


def test_financial_sector_exempt_from_debt_ratio_gate():
    from src.strategy.universe import check_hard_filters

    df = pd.DataFrame([
        {"code": "600036", "name": "招商银行", "industry": "银行", "price": 25.0, "amount_20d_rank_pct": 0.1, "list_days": 5000, "is_st": False, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "amount": 25000.0, "debt_to_assets": 0.91, "goodwill_to_net_assets": 0.02, "is_consecutive_loss": False},
        {"code": "601318", "name": "中国平安", "industry": "非银金融", "price": 20.0, "amount_20d_rank_pct": 0.1, "list_days": 5000, "is_st": False, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "amount": 20000.0, "debt_to_assets": 0.82, "goodwill_to_net_assets": 0.02, "is_consecutive_loss": False},
        {"code": "300007", "name": "高负债制造", "industry": "机械设备", "price": 20.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "amount": 20000.0, "debt_to_assets": 0.85, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
    ])
    admitted = apply_universe_admission_gates(df)
    assert admitted["code"].tolist() == ["600036", "601318"]

    d_bank = check_hard_filters(df.iloc[0].to_dict())
    assert d_bank["passed"] is True
    bank_debt_chk = next(c for c in d_bank["checks"] if c["field"] == "debt_to_assets")
    assert bank_debt_chk["status"] == "pass"
    assert bank_debt_chk["threshold"] == "金融业豁免"

    d_mfg = check_hard_filters(df.iloc[2].to_dict())
    assert d_mfg["passed"] is False
    mfg_debt_chk = next(c for c in d_mfg["checks"] if c["field"] == "debt_to_assets")
    assert mfg_debt_chk["status"] == "fail"


def test_low_price_tiered_and_crash_bar_5d_gates(monkeypatch):
    from src.config import get_settings
    from src.strategy.universe import check_hard_filters
    monkeypatch.setattr(get_settings(), "ALLOW_CHINEXT", True)

    base = {
        "amount_20d_rank_pct": 0.4,
        "list_days": 500,
        "is_st": False,
        "amplitude_5d_rank_pct": 0.5,
        "is_consecutive_down_limit": False,
        "volume": 10000.0,
        "amount": 100000.0,
        "debt_to_assets": 0.40,
        "goodwill_to_net_assets": 0.05,
        "is_consecutive_loss": False,
    }
    df = pd.DataFrame([
        {**base, "code": "000517", "name": "荣安地产", "price": 1.32, "roe": 10.0, "min_ret_5d": -3.0},
        {**base, "code": "600111", "name": "低价亏损", "price": 2.50, "roe": -2.0, "min_ret_5d": -3.0},
        {**base, "code": "600112", "name": "低价缺ROE", "price": 2.50, "roe": None, "min_ret_5d": -3.0},
        {**base, "code": "600113", "name": "低价盈利", "price": 2.50, "roe": 6.5, "min_ret_5d": -3.0},
        {**base, "code": "600114", "name": "中价微亏放行", "price": 12.0, "roe": -5.0, "min_ret_5d": -3.0},
        {**base, "code": "600115", "name": "主板巨阴拦", "price": 12.0, "roe": 8.0, "min_ret_5d": -9.8},
        {**base, "code": "600116", "name": "主板正常", "price": 12.0, "roe": 8.0, "min_ret_5d": -9.0},
        {**base, "code": "300553", "name": "集智股份", "price": 27.18, "roe": 0.96, "min_ret_5d": -16.58},
        {**base, "code": "300554", "name": "创业板正常", "price": 18.0, "roe": 5.0, "min_ret_5d": -10.5},
        {**base, "code": "600117", "name": "缺min_ret_5d中性", "price": 10.0, "roe": 5.0, "min_ret_5d": None},
    ])
    admitted = apply_universe_admission_gates(df)
    assert set(admitted["code"].tolist()) == {"600113", "600114", "600116", "300554", "600117"}

    # Check-Ticker 区分“股价上限”与“低价困境排雷”及“5日单日巨阴”
    d_high = check_hard_filters({**base, "code": "601088", "name": "中国神华", "price": 52.49, "roe": 12.0, "min_ret_5d": -1.5})
    high_map = {c["gate"]: c["status"] for c in d_high["checks"]}
    assert high_map["股价上限"] == "fail"
    assert high_map["低价困境排雷"] == "pass"

    d_penny = check_hard_filters({**base, "code": "000517", "name": "荣安地产", "price": 1.32, "roe": -5.08, "min_ret_5d": -6.16})
    penny_map = {c["gate"]: c["status"] for c in d_penny["checks"]}
    assert penny_map["股价上限"] == "pass"
    assert penny_map["低价困境排雷"] == "fail"

    d_crash = check_hard_filters({**base, "code": "300553", "name": "集智股份", "price": 27.18, "roe": 0.96, "min_ret_5d": -16.58})
    crash_chk = next(c for c in d_crash["checks"] if c["gate"] == "5日单日巨阴")
    assert crash_chk["status"] == "fail"
    assert "-16.58%" in crash_chk["reason"]

    d_na_mr5 = check_hard_filters({**base, "code": "600117", "name": "缺min_ret_5d中性", "price": 10.0, "roe": 5.0})
    na_chk = next(c for c in d_na_mr5["checks"] if c["gate"] == "5日单日巨阴")
    assert na_chk["status"] == "pass"
