import os
import pandas as pd
from unittest.mock import patch, MagicMock
from src.data.tdx_provider import TdxProvider

def test_tdx_provider_init():
    provider = TdxProvider()
    assert provider is not None

def test_tdx_parse_financial_indicators():
    provider = TdxProvider()
    # Mock financial raw record
    mock_df = pd.DataFrame([
        {
            "code": "300001",
            "roe": 16.2,
            "net_profit_growth": 38.0,
            "debt_to_assets": 0.45,
            "revenue_growth": 25.0,
            "cashflow_to_assets": 0.12,
            "goodwill_to_net_assets": 0.05
        },
        {
            "code": "300002",
            "roe": -5.0,
            "net_profit_growth": -80.0,
            "debt_to_assets": 0.78, # > 70% 需排雷
            "revenue_growth": -10.0,
            "cashflow_to_assets": -0.05,
            "goodwill_to_net_assets": 0.35 # > 30% 需排雷
        }
    ])
    
    cleaned = provider.clean_financial_indicators(mock_df)
    assert len(cleaned) == 2
    assert "roe" in cleaned.columns
    assert "debt_to_assets" in cleaned.columns
    assert cleaned.loc[cleaned["code"] == "300001", "roe"].values[0] == 16.2

def test_tdx_save_and_load_parquet(tmp_path):
    provider = TdxProvider()
    out_file = str(tmp_path / "finance_indicators.parquet")
    df = pd.DataFrame([
        {"code": "300001", "roe": 16.2, "debt_to_assets": 0.45, "goodwill_to_net_assets": 0.05}
    ])
    provider.save_finance_parquet(df, out_file)
    assert os.path.exists(out_file)
    
    loaded = provider.load_finance_parquet(out_file)
    assert len(loaded) == 1
    assert loaded["code"].iloc[0] == "300001"

def test_tdx_fetch_realtime_price_mock():
    provider = TdxProvider()
    mock_client = MagicMock()
    # 模拟分时返回 120 行数据，最后一行现价 23.83
    mock_df = pd.DataFrame([
        {"price": 23.50, "vol": 100},
        {"price": 23.83, "vol": 80}
    ])
    mock_client.minute.return_value = mock_df

    with patch.object(provider, "get_client", return_value=mock_client):
        price = provider.fetch_realtime_price("300302.SZ")
        assert price == 23.83

        # 批量获取
        prices = provider.fetch_realtime_prices(["300302", "000001"])
        assert prices.get("300302") == 23.83

        # 模拟异常或空数据降级
        mock_client.minute.return_value = pd.DataFrame()
        empty_p = provider.fetch_realtime_price("300302")
        assert empty_p is None

