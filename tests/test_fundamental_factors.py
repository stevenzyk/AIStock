import numpy as np
import pandas as pd
from src.factors.fundamental import enrich_pit_fundamental_deltas, merge_fundamental_features

def test_merge_fundamental_features():
    price_df = pd.DataFrame({
        "code": ["300001", "300002"],
        "date": ["2024-03-01", "2024-03-01"],
        "close": [20.0, 15.0]
    })
    
    finance_df = pd.DataFrame({
        "code": ["300001", "300002"],
        "roe": [16.2, 5.5],
        "net_profit_growth": [38.0, 10.0],
        "debt_to_assets": [0.45, 0.60],
        "revenue_growth": [25.0, 8.0],
        "cashflow_to_assets": [0.12, 0.03],
        "goodwill_to_net_assets": [0.05, 0.15]
    })
    
    merged = merge_fundamental_features(price_df, finance_df)
    assert len(merged) == 2
    assert "roe" in merged.columns
    assert "net_profit_growth" in merged.columns
    assert merged.loc[merged["code"] == "300001", "roe"].values[0] == 16.2
    assert merged.loc[merged["code"] == "300002", "debt_to_assets"].values[0] == 0.60
    assert pd.isna(merged["roe_qoq_change"]).all()
    assert pd.isna(merged["net_profit_growth_accel"]).all()
    assert pd.isna(merged["days_since_filing"]).all()


def test_pit_fundamental_deltas_and_days_since_filing_no_lookahead():
    fin_df = pd.DataFrame({
        "code": ["600001", "600001", "600001", "000002"],
        "effective_date": ["2025-04-30", "2025-08-30", "2025-10-30", "2025-08-30"],
        "roe": [10.0, 14.0, 12.0, 8.0],
        "net_profit_growth": [5.0, 20.0, 15.0, 2.0],
        "debt_to_assets": [0.40, 0.38, 0.35, 0.50],
    })
    price_df = pd.DataFrame({
        "code": ["600001", "600001", "600001", "600001"],
        "date": ["2025-04-29", "2025-04-30", "2025-09-09", "2025-10-31"],
        "close": [10.0, 10.5, 11.0, 11.2],
    })

    merged = merge_fundamental_features(price_df, fin_df)
    # 2025-04-29 尚未披露任何财报，严禁穿越未来
    assert pd.isna(merged.loc[0, "roe"])
    assert pd.isna(merged.loc[0, "roe_qoq_change"])
    assert pd.isna(merged.loc[0, "days_since_filing"])

    # 2025-04-30 首期披露：无前期差值，days_since_filing = log1p(0) = 0.0
    assert merged.loc[1, "roe"] == 10.0
    assert pd.isna(merged.loc[1, "roe_qoq_change"])
    assert np.isclose(merged.loc[1, "days_since_filing"], 0.0, atol=1e-6)

    # 2025-09-09 对齐 2025-08-30：roe_qoq_change=+4.0, np_accel=+15.0, delta=10天
    assert merged.loc[2, "roe"] == 14.0
    assert np.isclose(merged.loc[2, "roe_qoq_change"], 4.0, atol=1e-6)
    assert np.isclose(merged.loc[2, "net_profit_growth_accel"], 15.0, atol=1e-6)
    assert np.isclose(merged.loc[2, "days_since_filing"], np.log1p(10), atol=1e-6)

    # 2025-10-31 对齐 2025-10-30：roe_qoq_change=-2.0, np_accel=-5.0, delta=1天
    assert np.isclose(merged.loc[3, "roe_qoq_change"], -2.0, atol=1e-6)
    assert np.isclose(merged.loc[3, "net_profit_growth_accel"], -5.0, atol=1e-6)
    assert np.isclose(merged.loc[3, "days_since_filing"], np.log1p(1), atol=1e-6)

    # 校验 prediction_service 推理端“先 enrich_pit_fundamental_deltas 再截断末期”与训练端 100% 同口径
    latest_dt = "2025-09-09"
    fin_cut = fin_df[fin_df["effective_date"] <= latest_dt].sort_values("effective_date")
    fin_cut = enrich_pit_fundamental_deltas(fin_cut).drop_duplicates(subset=["code"], keep="last")
    row_600001 = fin_cut[fin_cut["code"] == "600001"].iloc[0]
    assert np.isclose(row_600001["roe_qoq_change"], 4.0, atol=1e-6)
    assert np.isclose(row_600001["net_profit_growth_accel"], 15.0, atol=1e-6)
    assert pd.isna(fin_cut[fin_cut["code"] == "000002"].iloc[0]["roe_qoq_change"])

