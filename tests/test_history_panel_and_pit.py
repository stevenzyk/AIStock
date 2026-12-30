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


def test_is_valid_a_share_symbol_blocks_sh_and_sz_indices():
    from src.data.history_panel import is_valid_a_share_symbol

    # 沪市指数 (000xxx.SH / sh.000xxx / sh000xxx) 与深市指数 (399xxx.SZ) 必须拦截
    for bad in ("000049.SH", "sh.000001", "sh000300", "000016.SH", "399001.SZ", "sz399102", "sz.399006"):
        assert is_valid_a_share_symbol(bad, include_bj=True) is False, f"应拦截指数撞码: {bad}"

    # 合法 A 股必须放行
    for good in ("000049.SZ", "sz.000001", "sz000049", "600519.SH", "sh.600519", "300750.SZ", "688256.SH", "000049"):
        assert is_valid_a_share_symbol(good, include_bj=True) is True, f"应放行合法 A 股: {good}"

    assert is_valid_a_share_symbol("830799.BJ", include_bj=True) is True
    assert is_valid_a_share_symbol("830799.BJ", include_bj=False) is False


def test_validate_ohlc_and_append_blocks_zd_corruption(tmp_path):
    from src.data.history_panel import append_daily_to_panel, validate_ohlc_dataframe

    # 模拟腾讯 zd->low 负低价脏数据（必须硬拦截）
    n = 60
    df_bad_low = pd.DataFrame({
        "code": [f"6000{i:02d}" for i in range(n)],
        "date": ["2026-12-29"] * n,
        "open": [19.0] * n,
        "high": [19.0] * n,
        "low": [-0.33] * n,
        "close": [19.0] * n,
        "volume": [100000.0] * n,
    })
    panel_file = tmp_path / "kline_panel.parquet"
    with pytest.raises(ValueError, match="OHLC"):
        append_daily_to_panel(df_bad_low, "2026-12-29", panel_path=str(panel_file), allow_partial=True)

    # 模拟全市场 open == high == close 退化平盘脏数据（必须硬拦截）
    df_flat = pd.DataFrame({
        "code": [f"6000{i:02d}" for i in range(n)],
        "date": ["2026-12-29"] * n,
        "open": [19.0] * n,
        "high": [19.0] * n,
        "low": [19.0] * n,
        "close": [19.0] * n,
        "volume": [100000.0] * n,
    })
    with pytest.raises(ValueError, match="退化"):
        validate_ohlc_dataframe(df_flat, strict=True)

    # 停牌股 (volume == 0 且 close > 0) 允许将 0/NaN OHLC 归一为 close
    df_susp = pd.DataFrame({
        "code": ["600519", "000049"],
        "date": ["2026-12-29", "2026-12-29"],
        "open": [0.0, 18.90],
        "high": [0.0, 19.29],
        "low": [0.0, 18.68],
        "close": [1532.0, 19.09],
        "volume": [0.0, 3594200.0],
    })
    cleaned = validate_ohlc_dataframe(df_susp, strict=True)
    assert float(cleaned.loc[0, "open"]) == 1532.0
    assert float(cleaned.loc[0, "low"]) == 1532.0
    assert float(cleaned.loc[1, "low"]) == 18.68


def test_validate_panel_health_blocks_index_collision_and_flat_bars():
    from src.data.history_panel import validate_panel_health_for_training

    rows = []
    dates = pd.date_range("2026-11-02", periods=30, freq="B").strftime("%Y-%m-%d").tolist()
    # 构造 200 只正常股票 × 30 天 = 6000 行
    for i in range(200):
        c = f"60{i:04d}"
        for d in dates:
            rows.append({"code": c, "date": d, "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2, "volume": 10000.0})
    df_ok = pd.DataFrame(rows)
    res_ok = validate_panel_health_for_training(df_ok, context="unit")
    assert res_ok["checked"] is True and res_ok["bad_ohlc"] == 0 and res_ok["collided_000_codes"] == 0

    # 注入指股撞码 (000049 连续 10 天 close=1700)
    coll_rows = [{"code": "000049", "date": d, "open": 1690.0, "high": 1720.0, "low": 1680.0, "close": 1700.0, "volume": 1e9} for d in dates[:10]]
    with pytest.raises(ValueError, match="撞码"):
        validate_panel_health_for_training(pd.concat([df_ok, pd.DataFrame(coll_rows)], ignore_index=True))

    # 注入坏 OHLC (low=-0.33 > 50 行)
    df_bad = df_ok.copy()
    df_bad.loc[:60, "low"] = -0.33
    with pytest.raises(ValueError, match="坏 OHLC"):
        validate_panel_health_for_training(df_bad)
