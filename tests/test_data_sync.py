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


def test_tencent_qt_ohlc_parser_extracts_real_ohlc(monkeypatch):
    from src.data.akshare_provider import _fetch_tencent_qt_ohlc_batch

    # 构造真实 qt.gtimg.cn 格式行：含合法 sz000049 与非法沪市指数 sh000049
    fields_49 = [""] * 45
    fields_49[1] = "德赛电池"
    fields_49[2] = "000049"
    fields_49[3] = "19.09"
    fields_49[4] = "18.90"
    fields_49[5] = "18.90"
    fields_49[6] = "35942"
    fields_49[32] = "1.01"
    fields_49[33] = "19.29"
    fields_49[34] = "18.68"
    fields_49[37] = "6822"
    fields_49[38] = "0.93"

    fields_idx = [""] * 45
    fields_idx[1] = "上证指数系列"
    fields_idx[2] = "000049"
    fields_idx[3] = "1700.00"
    fields_idx[5] = "1695.00"
    fields_idx[6] = "100000"
    fields_idx[33] = "1720.00"
    fields_idx[34] = "1680.00"

    body = (
        f'v_sz000049="{"~".join(fields_49)}";\n'
        f'v_sh000049="{"~".join(fields_idx)}";\n'
    )

    class _FakeResp:
        status_code = 200
        encoding = "gbk"
        text = body

    class _FakeSession:
        def get(self, url, headers=None, timeout=8.0, allow_redirects=False):
            return _FakeResp()
        def close(self):
            pass

    monkeypatch.setattr("src.data.akshare_provider.requests.Session", _FakeSession)
    df = _fetch_tencent_qt_ohlc_batch(["sz000049", "sh000049"], trade_date="2026-12-30")
    assert len(df) == 1
    row = df.iloc[0]
    assert row["code"] == "000049"
    assert row["open"] == 18.90
    assert row["high"] == 19.29
    assert row["low"] == 18.68
    assert row["close"] == 19.09
    assert row["volume"] == 3594200.0
    assert row["amount"] == 68220000.0
    assert row["turn"] == 0.93
    assert row["change_pct"] == 1.01

