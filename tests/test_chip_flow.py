import numpy as np
import pandas as pd

from src.factors.chip_flow import (
    compute_local_cyq,
    compute_cmf,
    format_chip_flow_summary,
    compute_local_chip_and_flow_for_panel,
)


def test_local_cyq_dense_vs_dispersed_and_profit_ratio():
    # 1. 窄幅震荡 -> 筹码极度密集 (concentration_90 <= 0.066)
    n = 40
    close_dense = np.linspace(10.0, 10.3, n)
    high_dense = close_dense + 0.1
    low_dense = close_dense - 0.1
    vol_dense = np.full(n, 1e6)
    turn_dense = np.full(n, 3.0)

    res_dense = compute_local_cyq(high_dense, low_dense, close_dense, vol_dense, turn=turn_dense)
    assert res_dense["profit_ratio"] is not None and res_dense["profit_ratio"] >= 70.0
    assert res_dense["concentration_90"] is not None and res_dense["concentration_90"] <= 0.066
    assert 9.9 <= res_dense["avg_cost"] <= 10.4

    # 2. 宽幅剧烈震荡 -> 筹码极度发散 (concentration_90 > 0.16)
    t = np.linspace(0, 4 * np.pi, n)
    close_disp = 15.0 + 5.0 * np.sin(t)
    high_disp = close_disp + 1.0
    low_disp = close_disp - 1.0
    res_disp = compute_local_cyq(high_disp, low_disp, close_disp, vol_dense, turn=np.full(n, 2.0))
    assert res_disp["concentration_90"] is not None and res_disp["concentration_90"] > 0.16

    # 3. 缺失 turn 时自动用成交量估算，不抛异常
    res_no_turn = compute_local_cyq(high_dense, low_dense, close_dense, vol_dense, turn=None)
    assert res_no_turn["profit_ratio"] is not None


def test_cmf_20_direction_and_flat_bar_safety():
    # 持续收在最高点 -> CMF20 应接近 +1.0
    n = 25
    low = np.full(n, 10.0)
    high = np.full(n, 11.0)
    close_hi = np.full(n, 11.0)
    close_lo = np.full(n, 10.0)
    vol = np.full(n, 1e5)

    assert compute_cmf(high, low, close_hi, vol, window=20) == 1.0
    assert compute_cmf(high, low, close_lo, vol, window=20) == -1.0

    # 一字板 (high == low) 不触发除零警告，返回 0.0
    flat = np.full(n, 10.0)
    assert compute_cmf(flat, flat, flat, vol, window=20) == 0.0


def test_format_chip_flow_summary_empirical_thresholds():
    s_disp = format_chip_flow_summary({"profit_ratio": 15.0, "concentration_90": 0.19, "cmf_20": -0.18})
    assert "⚠️ 筹码发散(高回撤风险)" in s_disp
    assert "获利15%" in s_disp and "集中19.0%" in s_disp and "CMF20 -0.18" in s_disp

    s_dense = format_chip_flow_summary({"profit_ratio": 68.0, "concentration_90": 0.055, "cmf_20": 0.08})
    assert "🟢 筹码密集(低回撤)" in s_dense
    assert "集中5.5%" in s_dense

    s_norm = format_chip_flow_summary({"profit_ratio": 45.0, "concentration_90": 0.11, "cmf_20": -0.02})
    assert "⚪ 正常" in s_norm


def test_compute_local_chip_and_flow_for_panel_and_no_lookahead():
    dates = pd.date_range("2026-09-01", periods=30, freq="B").strftime("%Y-%m-%d").tolist()
    df_base = pd.DataFrame({
        "code": ["600685"] * 30,
        "date": dates,
        "high": np.linspace(20.5, 22.5, 30),
        "low": np.linspace(19.5, 21.5, 30),
        "close": np.linspace(20.0, 22.0, 30),
        "volume": np.full(30, 5e6),
        "turn": np.full(30, 2.5),
    })
    res1 = compute_local_chip_and_flow_for_panel(df_base, ["600685"])
    assert "600685" in res1
    assert res1["600685"]["warning"] != ""
    assert res1["600685"]["cmf_20"] is not None

    # 因果断言：修改最后一根 bar 之后的未来数据（未传入），截取到倒数第 2 天应完全一致
    df_cut_a = df_base.iloc[:-1].copy()
    df_cut_b = df_base.copy()
    df_cut_b.loc[df_cut_b.index[-1], ["high", "low", "close"]] = [99.0, 90.0, 95.0]
    res_a = compute_local_chip_and_flow_for_panel(df_cut_a, ["600685"])
    res_b = compute_local_chip_and_flow_for_panel(df_cut_b.iloc[:-1], ["600685"])
    assert res_a == res_b
