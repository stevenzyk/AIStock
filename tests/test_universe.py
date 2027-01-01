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

def test_universe_gates():
    df = pd.DataFrame([
        # 1. 合格标的 (创业板 300001, 股价 <= 30.0, 财务健康)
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
        {"code": "300002", "name": "神州泰岳", "price": 32.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 7. 流动性不足 (末尾 15%)
        {"code": "300003", "name": "乐普医疗", "price": 18.0, "amount_20d_rank_pct": 0.90, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 8. 上市未满 180 天
        {"code": "300004", "name": "南风股份", "price": 15.0, "amount_20d_rank_pct": 0.5, "list_days": 120, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 9. ST / 退市
        {"code": "300005", "name": "*ST探路者", "price": 8.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": True, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 10. 近 5 日振幅前 5%
        {"code": "300006", "name": "莱美药业", "price": 22.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.03, "is_consecutive_down_limit": False, "debt_to_assets": 0.35, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 11. 财务排雷: 资产负债率 > 70%
        {"code": "300007", "name": "高负债股", "price": 20.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.85, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": False},
        # 12. 财务排雷: 商誉占净资产 > 30%
        {"code": "300008", "name": "高商誉股", "price": 20.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.40, "goodwill_to_net_assets": 0.45, "is_consecutive_loss": False},
        # 13. 财务排雷: 连续亏损
        {"code": "300009", "name": "连亏股", "price": 20.0, "amount_20d_rank_pct": 0.5, "list_days": 500, "is_st": False, "amplitude_5d_rank_pct": 0.5, "is_consecutive_down_limit": False, "debt_to_assets": 0.40, "goodwill_to_net_assets": 0.05, "is_consecutive_loss": True},
    ])
    
    qualified = apply_universe_admission_gates(df)
    # 应有 3 只合格标的：300001 (创业板), 600000 (沪市主板), 000001 (深市主板)
    assert len(qualified) == 3
    codes = set(qualified["code"].tolist())
    assert codes == {"300001", "600000", "000001"}
    # 验证板块标记字段
    boards = set(qualified["board"].tolist())
    assert boards == {"创业板", "沪主板", "深主板"}


def test_universe_strict_missing_financials_st_name_and_suspended(monkeypatch):
    from src.strategy.universe import check_hard_filters, hard_filter_waterfall
    from src.strategy.industry_filter import select_top_candidates_with_industry_exclusion

    df = pd.DataFrame([
        {"code": "300010", "name": "健康股", "price": 15.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "amount": 15000.0, "debt_to_assets": 0.4, "goodwill_to_net_assets": 0.05},
        {"code": "300011", "name": "ST名称陷阱", "price": 10.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "amount": 10000.0, "debt_to_assets": 0.4, "goodwill_to_net_assets": 0.05},
        {"code": "300012", "name": "停牌股", "price": 10.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 0.0, "amount": 0.0, "debt_to_assets": 0.4, "goodwill_to_net_assets": 0.05},
        {"code": "300013", "name": "缺财报股", "price": 12.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0, "amount": 12000.0, "debt_to_assets": None, "goodwill_to_net_assets": None},
    ])
    qualified = apply_universe_admission_gates(df)
    assert qualified["code"].tolist() == ["300010"]

    waterfall = hard_filter_waterfall(df)
    assert waterfall["total"] == 4
    assert waterfall["admitted"] == 1
    assert len(waterfall["stages"]) == 10

    diag = check_hard_filters({"code": "300013", "name": "缺财报股", "price": 12.0, "amount_20d_rank_pct": 0.4, "list_days": 400, "amplitude_5d_rank_pct": 0.5, "volume": 1000.0})
    assert diag["passed"] is False
    statuses = {c["field"]: c["status"] for c in diag["checks"]}
    assert statuses["debt_to_assets"] == "missing"
    assert statuses["goodwill_to_net_assets"] == "missing"
    assert statuses["cashflow_to_assets"] == "pass"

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
