import pandas as pd
import pytest
from src.data.validator import cross_validate_closing_prices

def test_cross_validate_prices_match():
    df_ak = pd.DataFrame({
        "code": ["000001", "300001"],
        "close": [10.00, 20.00],
        "amount": [1e8, 2e8]
    })
    df_bao = pd.DataFrame({
        "code": ["000001", "300001"],
        "close": [10.01, 20.02], # 偏差 0.1%，小于 0.2%
        "amount": [1e8, 2e8]
    })
    is_valid, report = cross_validate_closing_prices(df_ak, df_bao, tolerance=0.002)
    assert is_valid is True
    assert len(report["discrepancies"]) == 0

def test_cross_validate_prices_violation():
    df_ak = pd.DataFrame({"code": ["300001"], "close": [20.00], "amount": [2e8]})
    df_bao = pd.DataFrame({"code": ["300001"], "close": [20.10], "amount": [2e8]}) # 偏差 0.5% > 0.2%
    is_valid, report = cross_validate_closing_prices(df_ak, df_bao, tolerance=0.002)
    assert is_valid is False
    assert len(report["discrepancies"]) == 1
    assert report["discrepancies"][0]["code"] == "300001"


def test_sync_daily_market_data_aborts_write_on_reconcile_violation(tmp_path, monkeypatch):
    from src.config import get_settings
    from src.data import sync as sync_mod

    settings = get_settings()
    orig_data, orig_storage = settings.DATA_DIR, settings.STORAGE_DIR
    settings.DATA_DIR = str(tmp_path / "data")
    settings.STORAGE_DIR = str(tmp_path / "storage")
    try:
        df_ak = pd.DataFrame({"code": ["300001"], "name": ["特锐德"], "close": [20.00], "amount": [2e8], "volume": [1e7], "change_pct": [1.0]})
        df_bao = pd.DataFrame({"code": ["300001"], "name": ["特锐德"], "close": [20.20]})  # 偏差 1.0% > 0.2%
        monkeypatch.setattr(sync_mod, "fetch_akshare_daily", lambda td: df_ak)
        monkeypatch.setattr(sync_mod, "fetch_baostock_daily", lambda td: df_bao)

        ok = sync_mod.sync_daily_market_data("2026-10-14", sync_tdx=False)
        assert ok is False
        assert not (tmp_path / "data" / "daily_2026-10-14.parquet").exists()
    finally:
        settings.DATA_DIR = orig_data
        settings.STORAGE_DIR = orig_storage

