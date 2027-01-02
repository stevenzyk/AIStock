from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.train_model import build_forward_target
from src.factors.alpha158 import (
    MODEL_ENSEMBLE_ACCEL_EXTRA_COLS,
    MODEL_EXCLUDED_RAW_SCALE_COLS,
    compute_alpha_features,
)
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
    for ex_col in (
        "close_ma5",
        "vol_ma5",
        "macd_hist",
        "consolidation_days_20d",
        "days_since_filing",
        "roe_qoq_change",
        "net_profit_growth_accel",
        "roe_yoy_change",
        "overnight_ret_5d",
        "intraday_ret_5d",
        "overnight_ret_20d",
        "intraday_ret_20d",
        "overnight_minus_intraday_20d",
        "cpv_corr_20d",
        "turn_ma5",
        "turn_ratio_20d",
    ):
        assert ex_col in MODEL_EXCLUDED_RAW_SCALE_COLS
    assert "net_profit_growth_accel" in MODEL_ENSEMBLE_ACCEL_EXTRA_COLS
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


def test_alpha158_v3_overnight_cpv_no_lookahead():
    rng = np.random.default_rng(123)
    dates = pd.date_range("2026-01-01", periods=45, freq="B").strftime("%Y-%m-%d")
    rows = []
    for code, base in [("600690", 20.0), ("000001", 10.0)]:
        prev = base
        for _ in dates:
            op = prev * (1.0 + rng.normal(0.001, 0.01))
            cl = op * (1.0 + rng.normal(0.0005, 0.015))
            hi = max(op, cl) * 1.01
            lo = min(op, cl) * 0.99
            vol = float(100000.0 * (1.0 + abs(rng.normal(0.0, 0.5))))
            rows.append({
                "code": code,
                "date": _,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": vol,
                "amount": cl * vol,
            })
            prev = cl
    df = pd.DataFrame(rows)
    feat = compute_alpha_features(df)

    new_cols = (
        "overnight_ret_5d",
        "intraday_ret_5d",
        "overnight_ret_20d",
        "intraday_ret_20d",
        "overnight_minus_intraday_20d",
        "cpv_corr_20d",
    )
    for col in new_cols:
        assert col in feat.columns
        # 严格因果：两只股票的首行均必须为 NaN
        assert pd.isna(feat[col].iloc[0])
        assert pd.isna(feat[col].iloc[45])

    # 手工校验第 1 只股票末行 cpv_corr_20d 与 t-20..t-1 窗的相关系数一致
    s0 = df.iloc[:45].copy().reset_index(drop=True)
    ret_1d_s0 = s0["close"].pct_change()
    lvol_s0 = np.log1p(s0["volume"])
    manual_corr = float(ret_1d_s0.iloc[24:44].corr(lvol_s0.iloc[24:44]))
    assert np.isclose(float(feat["cpv_corr_20d"].iloc[44]), manual_corr, atol=1e-6)

    # 手工校验 overnight_minus_intraday_20d 严格等于差值
    diff_chk = feat["overnight_ret_20d"].iloc[44] - feat["intraday_ret_20d"].iloc[44]
    assert np.isclose(float(feat["overnight_minus_intraday_20d"].iloc[44]), float(diff_chk), atol=1e-6)


def test_train_walk_forward_multifold_purged_embargo():
    rng = np.random.default_rng(99)
    dates_list = pd.date_range("2026-01-02", periods=90, freq="B").strftime("%Y-%m-%d").tolist()
    date_to_idx = {d: i for i, d in enumerate(dates_list)}
    rows = []
    for d in dates_list:
        for k in range(12):
            f1 = float(rng.normal())
            f2 = float(rng.normal())
            y = 0.02 * f1 - 0.01 * f2 + float(rng.normal(0.0, 0.01))
            rows.append((d, f1, f2, y))
    df_syn = pd.DataFrame(rows, columns=["date", "f1", "f2", "y"])
    m = QuantLGBModel(objective="huber", huber_alpha=0.9, min_child_samples=10)
    metrics = m.train_walk_forward(
        df_syn[["f1", "f2"]],
        df_syn["y"],
        df_syn["date"],
        purge_days=5,
        embargo_days=2,
        n_splits=4,
        num_boost_round=40,
        early_stopping_rounds=15,
    )
    assert metrics["n_splits_used"] == 4
    assert len(metrics["fold_metrics"]) == 4
    assert metrics["oos_samples"] > 0
    assert metrics["oos_rank_ic"] > 0.3
    assert metrics["oos_rank_icir"] > 0.5
    assert metrics["oos_fold_positive_ratio"] == 1.0
    for fm in metrics["fold_metrics"]:
        gap = date_to_idx[fm["val_start"]] - date_to_idx[fm["train_end"]] - 1
        assert gap >= 7, f"预期严格隔离 >= purge(5)+embargo(2)=7 天，实际 gap={gap}"
        assert fm["gap_days"] >= 7


def test_build_forward_target_industry_neutralization():
    dates = pd.date_range("2026-01-05", periods=15, freq="B").strftime("%Y-%m-%d")
    rows = []
    # 银行(4只) 未来 5 日整体涨 +10%，医药(4只) 整体跌 -10%，小行业电子(2只) 涨 +20% 应回退全市场中位数
    spec = [
        ("600001", "银行", 0.02),
        ("600002", "银行", 0.02),
        ("600003", "银行", 0.02),
        ("600004", "银行", 0.02),
        ("000001", "医药生物", -0.02),
        ("000002", "医药生物", -0.02),
        ("000003", "医药生物", -0.02),
        ("000004", "医药生物", -0.02),
        ("300001", "电子", 0.04),
        ("300002", "电子", 0.04),
    ]
    for code, ind, drift in spec:
        px = 10.0
        for d in dates:
            rows.append({
                "code": code,
                "name": f"股_{code}",
                "industry": ind,
                "date": d,
                "open": px,
                "close": px * (1.0 + drift),
                "volume": 100000.0,
                "amount": px * 100000.0,
            })
            px = px * (1.0 + drift)
    df = pd.DataFrame(rows)
    y_neut = build_forward_target(df, horizon=5, neutralize_size=False, neutralize_industry=True)
    d5_mask = df["date"] == dates[5]
    sub = df.loc[d5_mask].copy()
    sub["y"] = y_neut.loc[d5_mask].values
    # 大行业 (count>=3) 中位数应被归零
    assert abs(float(sub.loc[sub["industry"] == "银行", "y"].median())) < 1e-6
    assert abs(float(sub.loc[sub["industry"] == "医药生物", "y"].median())) < 1e-6
    # 小行业 (count=2<3) 回退全市场中位数（全市场中位数接近银行/医药之间，因此电子超额显著为正）
    assert float(sub.loc[sub["industry"] == "电子", "y"].median()) > 0.05


def test_lgb_ensemble_50_50_rank_save_load_and_multiday_predict(tmp_path):
    import json

    rng = np.random.default_rng(2026)
    dates_list = pd.date_range("2026-01-02", periods=90, freq="B").strftime("%Y-%m-%d").tolist()
    rows = []
    for d in dates_list:
        for _ in range(12):
            f1 = float(rng.normal())
            f2 = float(rng.normal())
            fa = float(rng.normal())
            y = 0.02 * f1 - 0.01 * f2 + 0.015 * fa + float(rng.normal(0.0, 0.01))
            rows.append((d, f1, f2, fa, y))
    df_syn = pd.DataFrame(rows, columns=["date", "f1", "f2", "net_profit_growth_accel", "y"])
    g1_cols = ["f1", "f2"]
    g2_cols = ["f1", "f2", "net_profit_growth_accel"]

    m = QuantLGBModel(objective="huber", huber_alpha=0.9, min_child_samples=10)
    metrics = m.train_walk_forward_ensemble(
        df_syn[g2_cols],
        df_syn["y"],
        df_syn["date"],
        feature_groups=[("V2_base", 0.5, g1_cols), ("V3b_accel", 0.5, g2_cols)],
        seeds=(42, 1024, 2026),
        purge_days=5,
        embargo_days=2,
        n_splits=4,
        num_boost_round=35,
        early_stopping_rounds=15,
        blend_method="cross_sectional_rank_equal",
    )
    assert m.is_ensemble is True
    assert metrics["n_splits_used"] == 4
    assert metrics["oos_rank_ic"] > 0.3
    assert metrics["oos_fold_positive_ratio"] == 1.0
    assert m.get_expected_features() == g2_cols
    assert m.get_num_trees() >= 20
    imp = m.get_feature_importance()
    assert set(imp.keys()) == set(g2_cols)

    model_file = tmp_path / "lgb_model.txt"
    m.save(str(model_file))
    payload = json.loads(model_file.read_text(encoding="utf-8"))
    assert payload["format"] == "aistock_lgb_ensemble_v1"
    assert len(payload["groups"]) == 2
    assert sum(len(g["models"]) for g in payload["groups"]) == 6

    reloaded = QuantLGBModel()
    reloaded.load(str(model_file))
    assert reloaded.is_ensemble is True
    assert reloaded.get_expected_features() == g2_cols
    assert len(reloaded.ensemble_groups) == 2
    assert sum(len(g["boosters"]) for g in reloaded.ensemble_groups) == 6

    # 单日截面预测严格落在 (0, 1] 且等于 0.5 * rank(g1) + 0.5 * rank(g2)
    X_day = df_syn.loc[df_syn["date"] == dates_list[-1], g2_cols].reset_index(drop=True)
    p_day = reloaded.predict(X_day)
    assert p_day.shape == (len(X_day),)
    assert np.all((p_day > 0.0) & (p_day <= 1.0))

    g1_raw = np.mean([b.predict(X_day[g1_cols]) for b in reloaded.ensemble_groups[0]["boosters"]], axis=0)
    g2_raw = np.mean([b.predict(X_day[g2_cols]) for b in reloaded.ensemble_groups[1]["boosters"]], axis=0)
    expected_day = 0.5 * pd.Series(g1_raw).rank(pct=True).to_numpy() + 0.5 * pd.Series(g2_raw).rank(pct=True).to_numpy()
    np.testing.assert_allclose(p_day, expected_day, atol=1e-12)

    # 多日预测按日期独立做截面百分位 Rank 融合
    sub_multi = df_syn[df_syn["date"].isin(dates_list[-3:])].reset_index(drop=True)
    p_multi = reloaded.predict(sub_multi[g2_cols], dates=sub_multi["date"])
    assert p_multi.shape == (len(sub_multi),)
    for d in dates_list[-3:]:
        d_mask = (sub_multi["date"] == d).to_numpy()
        p_single_d = reloaded.predict(sub_multi.loc[d_mask, g2_cols])
        np.testing.assert_allclose(p_multi[d_mask], p_single_d, atol=1e-12)


def test_lgb_ensemble_tail_veto_hinge30_and_acklam_ppf(tmp_path):
    from scipy.stats import norm
    from src.models.lgb_model import _norm_ppf_approx

    probs = np.array([1e-5, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-5], dtype=np.float64)
    np.testing.assert_allclose(_norm_ppf_approx(probs), norm.ppf(probs), atol=1e-7)

    rng = np.random.default_rng(777)
    dates_list = pd.date_range("2026-01-02", periods=90, freq="B").strftime("%Y-%m-%d").tolist()
    rows = []
    for d in dates_list:
        for _ in range(15):
            f1 = float(rng.normal())
            f2 = float(rng.normal())
            fa = float(rng.normal())
            y = 0.02 * f1 - 0.01 * f2 + 0.015 * fa + float(rng.normal(0.0, 0.01))
            rows.append((d, f1, f2, fa, y))
    df_syn = pd.DataFrame(rows, columns=["date", "f1", "f2", "net_profit_growth_accel", "y"])
    g1_cols = ["f1", "f2"]
    g2_cols = ["f1", "f2", "net_profit_growth_accel"]

    m = QuantLGBModel(objective="huber", huber_alpha=0.9, min_child_samples=10)
    m.train_walk_forward_ensemble(
        df_syn[g2_cols],
        df_syn["y"],
        df_syn["date"],
        feature_groups=[("V2_base", 0.5, g1_cols), ("V3b_accel", 0.5, g2_cols)],
        seeds=(42, 1024, 2026),
        purge_days=5,
        embargo_days=2,
        n_splits=4,
        num_boost_round=30,
        early_stopping_rounds=10,
    )
    assert m.ensemble_meta["blend_method"] == "tail_veto_hinge30"
    assert m.ensemble_meta["blend_params"] == {"tau": 0.30, "lambda": 2.0}

    model_file = tmp_path / "lgb_veto.txt"
    m.save(str(model_file))
    reloaded = QuantLGBModel()
    reloaded.load(str(model_file))
    assert reloaded.ensemble_meta["blend_method"] == "tail_veto_hinge30"
    assert reloaded.ensemble_meta["blend_params"] == {"tau": 0.30, "lambda": 2.0}

    X_day = df_syn.loc[df_syn["date"] == dates_list[-1], g2_cols].reset_index(drop=True)
    p_day = reloaded.predict(X_day)
    g0_raw = np.mean([b.predict(X_day[g1_cols]) for b in reloaded.ensemble_groups[0]["boosters"]], axis=0)
    g1_raw = np.mean([b.predict(X_day[g2_cols]) for b in reloaded.ensemble_groups[1]["boosters"]], axis=0)
    n_d = len(X_day)
    z0 = norm.ppf(np.clip((pd.Series(g0_raw).rank(method="average").to_numpy() - 0.5) / n_d, 1e-6, 1.0 - 1e-6))
    r1 = pd.Series(g1_raw).rank(pct=True).to_numpy()
    expected = z0 - 2.0 * np.maximum(0.0, 0.30 - r1)
    np.testing.assert_allclose(p_day, expected, atol=1e-7)

    sub_multi = df_syn[df_syn["date"].isin(dates_list[-3:])].reset_index(drop=True)
    p_multi = reloaded.predict(sub_multi[g2_cols], dates=sub_multi["date"])
    for d in dates_list[-3:]:
        d_mask = (sub_multi["date"] == d).to_numpy()
        np.testing.assert_allclose(p_multi[d_mask], reloaded.predict(sub_multi.loc[d_mask, g2_cols]), atol=1e-12)


def test_lgb_ensemble_dual_tail_veto_and_cs_zscore(tmp_path):
    import json
    from scipy.stats import norm

    rng = np.random.default_rng(2027)
    dates_list = pd.date_range("2026-01-02", periods=90, freq="B").strftime("%Y-%m-%d").tolist()
    rows = []
    for d in dates_list:
        for _ in range(15):
            f1 = float(rng.normal())
            f2 = float(rng.normal())
            fa = float(rng.normal())
            y = 0.02 * f1 - 0.01 * f2 + 0.015 * fa + float(rng.normal(0.0, 0.01))
            rows.append((d, f1, f2, fa, y))
    df_syn = pd.DataFrame(rows, columns=["date", "f1", "f2", "net_profit_growth_accel", "y"])
    g1_cols = ["f1", "f2"]
    g2_cols = ["f1", "f2", "net_profit_growth_accel"]

    m = QuantLGBModel(objective="huber", huber_alpha=0.9, min_child_samples=10)
    metrics = m.train_walk_forward_ensemble(
        df_syn[g2_cols],
        df_syn["y"],
        df_syn["date"],
        feature_groups=[
            ("V2_base", 0.50, g1_cols, "raw"),
            ("V3b_accel", 0.25, g2_cols, "raw"),
            ("V2_TrueHuber", 0.25, g1_cols, "cs_zscore"),
        ],
        seeds=(42, 1024, 2026),
        purge_days=5,
        embargo_days=2,
        n_splits=4,
        num_boost_round=30,
        early_stopping_rounds=10,
        blend_method="dual_tail_veto",
        blend_params={"tau1": 0.30, "lambda1": 1.5, "tau2": 0.30, "lambda2": 1.5},
    )
    assert m.is_ensemble is True
    assert metrics["n_splits_used"] == 4
    assert metrics["oos_fold_positive_ratio"] == 1.0
    assert m.ensemble_meta["blend_method"] == "dual_tail_veto"
    assert m.ensemble_meta["blend_params"] == {"tau1": 0.30, "lambda1": 1.5, "tau2": 0.30, "lambda2": 1.5}
    assert len(m.ensemble_groups) == 3
    assert sum(len(g["boosters"]) for g in m.ensemble_groups) == 9
    assert m.ensemble_groups[2]["target_mode"] == "cs_zscore"

    model_file = tmp_path / "lgb_dual.txt"
    m.save(str(model_file))
    payload = json.loads(model_file.read_text(encoding="utf-8"))
    assert payload["format"] == "aistock_lgb_ensemble_v1"
    assert payload["blend_method"] == "dual_tail_veto"
    assert len(payload["groups"]) == 3
    assert sum(len(g["models"]) for g in payload["groups"]) == 9
    assert payload["groups"][2]["target_mode"] == "cs_zscore"

    reloaded = QuantLGBModel()
    reloaded.load(str(model_file))
    assert reloaded.is_ensemble is True
    assert reloaded.get_expected_features() == g2_cols
    assert reloaded.ensemble_meta["blend_method"] == "dual_tail_veto"
    assert reloaded.ensemble_meta["groups"][2]["target_mode"] == "cs_zscore"

    X_day = df_syn.loc[df_syn["date"] == dates_list[-1], g2_cols].reset_index(drop=True)
    p_day = reloaded.predict(X_day)
    g0_raw = np.mean([b.predict(X_day[g1_cols]) for b in reloaded.ensemble_groups[0]["boosters"]], axis=0)
    g1_raw = np.mean([b.predict(X_day[g2_cols]) for b in reloaded.ensemble_groups[1]["boosters"]], axis=0)
    g2_raw = np.mean([b.predict(X_day[g1_cols]) for b in reloaded.ensemble_groups[2]["boosters"]], axis=0)
    n_d = len(X_day)
    z0 = norm.ppf(np.clip((pd.Series(g0_raw).rank(method="average").to_numpy() - 0.5) / n_d, 1e-6, 1.0 - 1e-6))
    r1 = pd.Series(g1_raw).rank(pct=True).to_numpy()
    r2 = pd.Series(g2_raw).rank(pct=True).to_numpy()
    expected = z0 - 1.5 * np.maximum(0.0, 0.30 - r1) - 1.5 * np.maximum(0.0, 0.30 - r2)
    np.testing.assert_allclose(p_day, expected, atol=1e-7)

    sub_multi = df_syn[df_syn["date"].isin(dates_list[-3:])].reset_index(drop=True)
    p_multi = reloaded.predict(sub_multi[g2_cols], dates=sub_multi["date"])
    for d in dates_list[-3:]:
        d_mask = (sub_multi["date"] == d).to_numpy()
        np.testing.assert_allclose(p_multi[d_mask], reloaded.predict(sub_multi.loc[d_mask, g2_cols]), atol=1e-12)
