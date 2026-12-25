import pandas as pd
from src.factors.fundamental import merge_fundamental_features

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
