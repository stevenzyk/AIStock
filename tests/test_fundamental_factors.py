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


def test_roe_yoy_change_same_period_and_0430_deterministic():
    # 故意打乱顺序：包含 2024 Q1/Q3/年报 与 2025 Q1（年报与次年 Q1 同为 04-30 披露）
    # 以及一条非因果样本（上年同报告期披露日晚于当年披露日），验证严格无未来函数。
    fin_df = pd.DataFrame({
        "code": ["600519", "600519", "600519", "600519", "000001", "000001"],
        "report_date": [
            "2025-03-31",
            "2024-12-31",
            "2024-09-30",
            "2024-03-31",
            "2024-03-31",
            "2025-03-31",
        ],
        "effective_date": [
            "2025-04-30",
            "2025-04-30",
            "2024-10-31",
            "2024-04-30",
            "2025-06-01",  # 模拟非因果重述：上年同报告期披露日晚于当年
            "2025-04-30",
        ],
        "roe": [10.39, 36.99, 25.59, 10.04, 8.00, 9.50],
        "net_profit_growth": [11.64, 15.37, 15.08, 15.75, 5.00, 6.00],
        "debt_to_assets": [0.15, 0.16, 0.14, 0.15, 0.90, 0.90],
    })
    price_df = pd.DataFrame({
        "code": ["600519", "600519", "000001"],
        "date": ["2024-05-06", "2025-05-06", "2025-05-06"],
        "close": [1700.0, 1550.0, 12.0],
    })

    merged = merge_fundamental_features(price_df, fin_df)
    # 2024-05-06 仅有 2024-03-31 一期，无去年同报告期 -> NaN
    assert np.isclose(merged.loc[0, "roe"], 10.04, atol=1e-6)
    assert pd.isna(merged.loc[0, "roe_yoy_change"])

    # 2025-05-06 04-30 同日确定性选中 Q1(2025-03-31, 10.39) 而非年报(36.99)
    # roe_yoy_change = 10.39 - 10.04 = +0.35（而非错误减 2024-09-30 得出 -15.20）
    assert np.isclose(merged.loc[1, "roe"], 10.39, atol=1e-6)
    assert np.isclose(merged.loc[1, "roe_yoy_change"], 0.35, atol=1e-6)

    # 非因果上年同报告期（prev_eff_dt > curr_eff_dt）必须置为 NaN
    assert np.isclose(merged.loc[2, "roe"], 9.50, atol=1e-6)
    assert pd.isna(merged.loc[2, "roe_yoy_change"])

    # 验证 prediction_service 推理端同口径（先按 effective_date, report_date 排序，再 enrich + drop_duplicates）
    fin_cut = fin_df[fin_df["effective_date"] <= "2025-05-06"].sort_values(["effective_date", "report_date"])
    fin_cut = enrich_pit_fundamental_deltas(fin_cut).drop_duplicates(subset=["code"], keep="last")
    row_mt = fin_cut[fin_cut["code"] == "600519"].iloc[0]
    assert np.isclose(row_mt["roe"], 10.39, atol=1e-6)
    assert np.isclose(row_mt["roe_yoy_change"], 0.35, atol=1e-6)
    assert pd.isna(fin_cut[fin_cut["code"] == "000001"].iloc[0]["roe_yoy_change"])

