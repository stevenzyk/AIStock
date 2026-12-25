import numpy as np
import pandas as pd

from src.factors.alpha158 import compute_alpha_features
from src.factors.dsa_strategies import compute_strategy_resonance_features, compute_strategy_resonance_tags


def _make_two_stock_panel(n_days: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B").strftime("%Y-%m-%d").tolist()
    rows = []
    for code, base, ind in [("000001", 10.0, "银行"), ("300001", 20.0, "电力设备")]:
        for i, d in enumerate(dates):
            c = base * (1.0 + 0.002 * i + 0.01 * np.sin(i / 3.0))
            rows.append({
                "code": code,
                "date": d,
                "industry": ind,
                "open": c * 0.995,
                "high": c * 1.02,
                "low": c * 0.985,
                "close": c,
                "volume": 100000.0 + i * 500.0,
                "amount": c * (100000.0 + i * 500.0),
            })
    return pd.DataFrame(rows)


def test_two_stock_boundary_isolation_no_cross_leak():
    df = _make_two_stock_panel(80)
    feat_orig = compute_alpha_features(df)

    # 验证首行无未来函数且至少生成 32 维特征
    assert feat_orig.shape[1] >= 32
    assert pd.isna(feat_orig["ret_1d"].iloc[0])
    # 第 2 只股票 (index 80) 首行也必须为 NaN，绝不串读第 1 只股票末行
    assert pd.isna(feat_orig["ret_1d"].iloc[80])
    assert pd.isna(feat_orig["close_ma5"].iloc[80])

    # 篡改第 1 只股票末日收盘价，断言第 2 只股票全部特征纹丝不动
    df_mod = df.copy()
    df_mod.loc[79, "close"] = 999.0
    feat_mod = compute_alpha_features(df_mod)

    single_stock_cols = [c for c in feat_orig.columns if c != "stock_minus_ind_ret_5d"]
    pd.testing.assert_frame_equal(
        feat_orig.iloc[80:][single_stock_cols],
        feat_mod.iloc[80:][single_stock_cols],
        atol=1e-12,
    )


def test_prefix_invariance_no_future_leakage():
    full_df = _make_two_stock_panel(80)
    cutoff_date = full_df["date"].unique()[59]  # 前 60 天 vs 全量 80 天
    prefix_df = full_df[full_df["date"] <= cutoff_date].copy()

    feat_full = compute_alpha_features(full_df)
    feat_prefix = compute_alpha_features(prefix_df)

    mask_full = full_df["date"] <= cutoff_date
    pd.testing.assert_frame_equal(
        feat_full.loc[mask_full].reset_index(drop=True),
        feat_prefix.reset_index(drop=True),
        atol=1e-12,
    )


def test_dsa_strategy_resonance_features_and_tags():
    df = _make_two_stock_panel(80)
    feat = compute_alpha_features(df)
    sig_df = compute_strategy_resonance_features(feat)
    assert "strategy_resonance_count" in sig_df.columns
    tags = compute_strategy_resonance_tags({"sig_shrink_pullback": 1.0, "bias_ma5": 0.06})
    assert "🟢 缩量回踩" in tags
    assert "⚠️ 5日乖离>5%防追高" in tags
