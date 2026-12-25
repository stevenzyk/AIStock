import numpy as np
import pandas as pd
import pytest

from src.data.circuit_breaker import DataSourceCircuitBreaker
from src.data.tdx_provider import TdxProvider, compute_pit_effective_date
from src.factors.fundamental import merge_fundamental_features


def test_pit_effective_date_statutory_cutoffs():
    assert compute_pit_effective_date("2024-03-31") == "2024-04-30"
    assert compute_pit_effective_date("2024-06-30") == "2024-08-31"
    assert compute_pit_effective_date("2024-09-30") == "2024-10-31"
    assert compute_pit_effective_date("2024-12-31") == "2025-04-30"
    assert compute_pit_effective_date("2024-12-31", ann_date_str="2025-03-28") == "2025-03-28"


def test_merge_fundamental_features_pit_no_future_leak():
    price_df = pd.DataFrame({
        "code": ["300001", "300001", "300001"],
        "date": ["2024-03-01", "2024-05-06", "2024-09-02"],
        "close": [18.0, 19.0, 20.0],
    })
    fin_df = pd.DataFrame([
        {"code": "300001", "report_date": "2022-12-31", "effective_date": "2023-04-30", "roe": 10.0, "net_profit_growth": 5.0, "debt_to_assets": 0.40, "revenue_growth": 6.0, "cashflow_to_assets": 0.05},
        {"code": "300001", "report_date": "2023-12-31", "effective_date": "2024-04-30", "roe": 22.0, "net_profit_growth": 40.0, "debt_to_assets": 0.35, "revenue_growth": 30.0, "cashflow_to_assets": 0.12},
        {"code": "300001", "report_date": "2024-06-30", "effective_date": "2024-08-31", "roe": 28.0, "net_profit_growth": 55.0, "debt_to_assets": 0.30, "revenue_growth": 35.0, "cashflow_to_assets": 0.15},
    ])

    merged = merge_fundamental_features(price_df, fin_df)
    # 2024-03-01 只能看见 2023-04-30 生效的 2022 年报，绝不能偷看 2024-04-30 才披露的 2023 年报！
    assert merged.loc[0, "roe"] == 10.0
    assert merged.loc[1, "roe"] == 22.0
    assert merged.loc[2, "roe"] == 28.0


def test_tdx_denominator_guard_insolvent_stock():
    provider = TdxProvider()
    # 按 Affair.parse() 原始列偏移构造（index="code", reset_index 后整体列向右移 1 位）
    wide = pd.DataFrame(0.0, index=["300001", "300002"], columns=range(215))
    wide.index.name = "code"
    wide.iloc[:, 6] = [15.0, -20.0]       # reset_index 后为 col 7: roe
    wide.iloc[:, 7] = [0.5, -0.2]         # col 8: ocf_ps
    wide.iloc[:, 35] = [1e8, 5e8]         # col 36: goodwill
    wide.iloc[:, 40] = [1e9, 0.0]         # col 41: total_assets (002 异常为 0)
    wide.iloc[:, 64] = [1e8, 1e8]         # col 65: shares
    wide.iloc[:, 73] = [5e8, -2e8]        # col 74: equity (002 资不抵债为负)
    wide.iloc[:, 94] = [2e7, -1e7]        # col 95: net_profit
    wide.iloc[:, 183] = [12.0, -5.0]      # col 184: rev_growth
    wide.iloc[:, 191] = [18.0, -30.0]     # col 192: np_growth
    wide.iloc[:, 210] = [45.0, 110.0]     # col 211: debt_ratio %

    res = provider._extract_indicators_frame(wide, report_date="2024-06-30")
    assert res.loc[0, "effective_date"] == "2024-08-31"
    assert res.loc[0, "goodwill_to_net_assets"] == pytest.approx(0.2)
    # 300002 资不抵债 (equity <= 0, total_assets <= 0) 必须输出 NaN 而不是负值穿透
    assert pd.isna(res.loc[1, "goodwill_to_net_assets"])
    assert pd.isna(res.loc[1, "cashflow_to_assets"])


def test_data_source_circuit_breaker_lifecycle():
    br = DataSourceCircuitBreaker("test_src", failure_threshold=2, cooldown_sec=60)
    assert br.can_execute() is True
    br.record_failure("err1")
    assert br.can_execute() is True
    br.record_failure("err2")
    assert br.get_snapshot()["state"] == "OPEN"
    assert br.can_execute() is False
    br.reset()
    assert br.can_execute() is True
