from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.train_model import build_forward_target
from src.factors.alpha158 import MODEL_EXCLUDED_RAW_SCALE_COLS, compute_alpha_features
from src.models.lgb_model import QuantLGBModel, cross_sectional_standardize
from src.strategy.prediction_service import run_cross_sectional_prediction


def test_alpha158_v2_dimensionless_features_and_excluded_cols():
    dates = pd.date_range("2026-01-01", periods=40, freq="B").strftime("%Y-%m-%d")
    df = pd.DataFrame({
        "code": ["600690"] * 40,
        "date": dates,
        "open": np.linspace(20.0, 22.0, 40),
        "high": np.linspace(20.3, 22.3, 40),
        "low": np.linspace(19.8, 21.8, 40),
        "close": np.linspace(20.1, 22.1, 40),
        "volume": [100000.0] * 40,
        "amount": np.linspace(20.1, 22.1, 40) * 100000.0,
        "turn": [1.5] * 40,
    })
    feat = compute_alpha_features(df)
    for col in ("macd_hist_pct", "consolidation_rel_20d", "turn_ma5", "turn_ratio_20d"):
        assert col in feat.columns
    for ex_col in ("close_ma5", "vol_ma5", "macd_hist", "consolidation_days_20d"):
        assert ex_col in MODEL_EXCLUDED_RAW_SCALE_COLS
    # 因果性：首行必须保持 NaN
    assert pd.isna(feat["macd_hist_pct"].iloc[0])
    assert pd.isna(feat["turn_ma5"].iloc[0])


def test_cross_sectional_standardize_skips_binary_01_columns():
    df = pd.DataFrame({
        "flag": [0.0, 1.0, 1.0, 0.0, 1.0, np.nan, 0.0, 0.0],
        "cont": [1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 15.0, 16.0],
    })
    dates = pd.Series(["2026-12-01"] * 4 + ["2026-12-02"] * 4)

    out_multi = cross_sectional_standardize(df, dates=dates)
    pd.testing.assert_series_equal(out_multi["flag"], df["flag"])
    assert not np.allclose(out_multi["cont"].to_numpy(), df["cont"].to_numpy())

    out_single = cross_sectional_standardize(df.iloc[:4])
    pd.testing.assert_series_equal(out_single["flag"], df.iloc[:4]["flag"])


def test_lgb_huber_alpha_and_regularization_passed_to_booster():
    assert QuantLGBModel().huber_alpha == 0.9
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(120, 4)), columns=["f1", "f2", "f3", "f4"])
    y = pd.Series(rng.normal(0.0, 0.04, size=120))
    m = QuantLGBModel(objective="huber", huber_alpha=0.05, lambda_l2=1.5, min_child_samples=20)
    m.train(X, y, num_boost_round=10)
    dump = m.model.model_to_string()
    assert "alpha: 0.05" in dump
    assert "lambda_l2: 1.5" in dump


def test_build_forward_target_st_limit_and_size_neutralization():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-05", periods=25, freq="B").strftime("%Y-%m-%d")
    rows = []
    for idx in range(10):
        code = f"60000{idx}"
        is_st = (idx == 0)
        amt_scale = 1e6 * (2 ** idx)
        for di, d in enumerate(dates):
            base = 10.0 + 0.05 * di
            # 让 ST 在第 10 日 T+1 开盘一字涨停 (+5% >= 4.5%)
            open_p = base * 1.055 if (is_st and di == 11) else base
            rows.append({
                "code": code,
                "name": "*ST测试" if is_st else f"股票{idx}",
                "is_st": is_st,
                "date": d,
                "open": open_p,
                "close": base * (1.0 + 0.002 * idx + rng.normal(0, 0.005)),
                "volume": 100000.0,
                "amount": amt_scale,
            })
    df = pd.DataFrame(rows)
    y_raw = build_forward_target(df, horizon=5, neutralize_size=False)
    st_t1_unbuyable_idx = df.index[(df["code"] == "600000") & (df["date"] == dates[10])][0]
    assert pd.isna(y_raw.loc[st_t1_unbuyable_idx]), "ST 股次日 5% 涨停必须判定不可买入"

    y_neut = build_forward_target(df, horizon=5, neutralize_size=True)
    d20_mask = (df["date"] == dates[18]) & y_neut.notna()
    corr_neut = abs(float(pd.Series(y_neut[d20_mask]).corr(np.log1p(df.loc[d20_mask, "amount"]))))
    assert corr_neut < 0.25


def test_prediction_service_outputs_admitted_rank(tmp_path):
    dates = pd.date_range("2026-09-01", periods=25)
    records = []
    for code, ind, px in [("600000", "银行", 10.0), ("000001", "医药生物", 15.0), ("688001", "电子", 12.0), ("300001", "电力设备", 55.0)]:
        for d in dates:
            records.append({
                "date": d,
                "code": code,
                "name": f"标_{code}",
                "industry": ind,
                "close": px,
                "volume": 200000.0,
                "amount_20d_rank_pct": 0.4,
                "list_days": 365,
                "is_st": False,
                "is_consecutive_down_limit": False,
                "amplitude_5d_rank_pct": 0.4,
                "debt_to_assets": 0.4,
                "goodwill_to_net_assets": 0.1,
                "is_consecutive_loss": False,
            })
    data_file = tmp_path / "daily_test.parquet"
    model_file = tmp_path / "model_test.txt"
    pd.DataFrame(records).to_parquet(data_file, index=False)
    results = run_cross_sectional_prediction(data_path=str(data_file), model_path=str(model_file))
    by_code = {r["code"]: r for r in results}
    assert by_code["600000"]["admitted_total"] == 2
    assert by_code["600000"]["admitted_rank"] in (1, 2)
    assert by_code["688001"]["admitted_rank"] is None
    assert by_code["300001"]["admitted_rank"] is None
