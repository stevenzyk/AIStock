"""
P2 同花顺 Financial-API 适配器与生产容灾集成单元测试（全部 mock 网络，绝不依赖外网或真实密钥）：
1. to_thscode / date_to_shanghai_ms / is_hithink_configured
2. _hithink_get 错误透明上报：HTTP 429 rate_limited 退避 vs daily_limited 立即抛错 / HTTP 200 code!=0 / 3xx 重定向拦截 / SSRF 拦截 / 缺 Key 报错
3. fetch_hithink_limit_breadth + evaluate_market_light 融合真实涨跌停/炸板/封板率与高炸板率封顶
4. fetch_hithink_auction_open_quotes + daemon._fetch_auction_open_quotes 腾讯失败自动容灾补齐
5. fetch_hithink_announcements (含科学计数法时间戳解析) + intelligence_client 巨潮失败自动容灾切换
"""

from __future__ import annotations

from types import SimpleNamespace
import pytest

from src.data.circuit_breaker import DATA_SOURCE_BREAKERS
from src.data.hithink_provider import (
    HithinkApiError,
    _hithink_get,
    _parse_hithink_notice_time,
    date_to_shanghai_ms,
    fetch_hithink_announcements,
    fetch_hithink_auction_open_quotes,
    fetch_hithink_limit_breadth,
    is_hithink_configured,
    to_thscode,
)
from src.risk.intelligence_client import fetch_stock_intelligence_bundle
from src.risk.market_light import evaluate_market_light
from src.scheduler.daemon import _fetch_auction_open_quotes


@pytest.fixture(autouse=True)
def _reset_hithink_breaker():
    DATA_SOURCE_BREAKERS["hithink_api"].reset()
    yield
    DATA_SOURCE_BREAKERS["hithink_api"].reset()


class _FakeResp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


def _fake_settings(**kw):
    defaults = {
        "HITHINK_API_ENABLED": True,
        "HITHINK_API_BASE": "https://fuyao.aicubes.cn",
        "HITHINK_FINANCE_API_KEY": "sk-test-fake-key-do-not-leak",
    }
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def test_thscode_and_date_ms_and_configured():
    assert to_thscode("600519") == "600519.SH"
    assert to_thscode("000001") == "000001.SZ"
    assert to_thscode("300033") == "300033.SZ"
    assert to_thscode("430047") == "430047.BJ"
    assert to_thscode("920001") == "920001.BJ"
    assert to_thscode("sh600519") == "600519.SH"
    assert to_thscode("300033.SZ") == "300033.SZ"

    ms = date_to_shanghai_ms("2026-12-21")
    assert isinstance(ms, int) and ms > 0
    assert is_hithink_configured(_fake_settings()) is True
    assert is_hithink_configured(_fake_settings(HITHINK_API_ENABLED=False)) is False
    assert is_hithink_configured(_fake_settings(HITHINK_FINANCE_API_KEY="")) is False


def test_hithink_get_error_handling_and_security(monkeypatch):
    # 1. 缺 Key
    with pytest.raises(HithinkApiError, match="未配置"):
        _hithink_get("/api/a-share/prices/snapshot", settings=_fake_settings(HITHINK_FINANCE_API_KEY=""))

    # 2. SSRF 拦截
    with pytest.raises(ValueError, match="SSRF"):
        _hithink_get("/api/a-share/prices/snapshot", settings=_fake_settings(HITHINK_API_BASE="http://127.0.0.1:8080"))

    # 3. 3xx 重定向拦截
    monkeypatch.setattr("src.data.hithink_provider.requests.get", lambda *a, **kw: _FakeResp(status_code=302))
    with pytest.raises(HithinkApiError, match="重定向"):
        _hithink_get("/api/a-share/prices/snapshot", settings=_fake_settings())

    # 4. HTTP 200 但业务 code != 0 必须显式抛错（不得静默返回空）
    monkeypatch.setattr(
        "src.data.hithink_provider.requests.get",
        lambda *a, **kw: _FakeResp(status_code=200, payload={"code": 2003, "message": "invalid key", "request_id": "req-1", "data": None}),
    )
    with pytest.raises(HithinkApiError) as ei:
        _hithink_get("/api/a-share/prices/snapshot", settings=_fake_settings())
    assert ei.value.code == 2003
    assert "req-1" in str(ei.value)
    assert "sk-test-fake-key-do-not-leak" not in str(ei.value)

    # 5. daily_limited 不得重试，立即抛出
    daily_calls = [0]

    def _daily_429(*a, **kw):
        daily_calls[0] += 1
        return _FakeResp(status_code=429, payload={"code": 4001, "message": "daily_limited", "request_id": "req-d", "data": None})

    monkeypatch.setattr("src.data.hithink_provider.requests.get", _daily_429)
    with pytest.raises(HithinkApiError) as ei_d:
        _hithink_get("/api/a-share/prices/snapshot", max_retries=2, settings=_fake_settings())
    assert daily_calls[0] == 1
    assert ei_d.value.is_daily_limited is True

    # 6. 秒级 rate_limited 退避重试一次后成功（重置断路器以隔离前序 3 次故意失败）
    DATA_SOURCE_BREAKERS["hithink_api"].reset()
    rl_calls = [0]
    monkeypatch.setattr("src.data.hithink_provider.time.sleep", lambda s: None)

    def _rl_then_ok(*a, **kw):
        rl_calls[0] += 1
        if rl_calls[0] == 1:
            return _FakeResp(status_code=429, payload={"code": 4001, "message": "rate_limited", "request_id": "req-r", "data": None})
        return _FakeResp(status_code=200, payload={"code": 0, "message": "success", "request_id": "req-ok", "data": {"item": []}})

    monkeypatch.setattr("src.data.hithink_provider.requests.get", _rl_then_ok)
    ok_data = _hithink_get("/api/a-share/prices/snapshot", max_retries=2, settings=_fake_settings())
    assert rl_calls[0] == 2
    assert ok_data == {"item": []}


def test_hithink_limit_breadth_and_market_light_fusion(monkeypatch):
    def _fake_get(path, params=None, **kw):
        if "limit-up-pool" in path:
            return {"pagination": {"total": 20}, "item": []}
        if "limit-down-pool" in path:
            return {"pagination": {"total": 10}, "item": []}
        if "limit-break-pool" in path:
            return {"pagination": {"total": 30}, "item": []}
        raise AssertionError(f"unexpected path: {path}")

    monkeypatch.setattr("src.data.hithink_provider._hithink_get", _fake_get)
    breadth = fetch_hithink_limit_breadth(date_str="2026-12-21", settings=_fake_settings())
    assert breadth["limit_up_count"] == 20
    assert breadth["limit_down_count"] == 10
    assert breadth["limit_break_count"] == 30
    assert breadth["seal_rate"] == 0.4
    assert breadth["break_rate"] == 0.6

    idx = {
        "status": "BULL_SAFE",
        "is_full_melted": False,
        "sh_index": {"close": 3400.0, "ma20": 3300.0, "ma5": 3380.0, "change_pct": 0.4},
        "sz_index": {"close": 11000.0, "ma20": 10700.0, "ma5": 10950.0, "change_pct": 0.5},
        "cyb_index": {"close": 2300.0, "ma20": 2200.0, "ma5": 2280.0, "change_pct": 0.6},
    }
    ml = evaluate_market_light(idx, market_daily_df=None, limit_breadth=breadth)
    assert ml["limit_breadth_source"] == "hithink_fuyao"
    assert ml["limit_break_count"] == 30
    assert ml["high_break_rate_warning"] is True
    assert ml["breadth_score"] <= 60.0


def test_hithink_auction_fallback_in_daemon(monkeypatch):
    # 腾讯接口故障返回空，自动切换同花顺集合竞价快照补齐
    monkeypatch.setattr("requests.get", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("tencent timeout")))
    monkeypatch.setattr("src.data.hithink_provider.is_hithink_configured", lambda settings=None: True)

    def _fake_ht_get(path, params=None, **kw):
        if "auction/snapshot" in path:
            return {
                "item": [
                    {"thscode": "600519.SH", "ticker": "600519", "open_price": 1501.0, "pre_close_price": 1500.0, "last_price": 1502.0}
                ]
            }
        if "prices/snapshot" in path:
            return {
                "item": [
                    {"thscode": "000001.SZ", "ticker": "000001", "open_price": 11.20, "prev_price": 11.00, "last_price": 11.25}
                ]
            }
        raise AssertionError(f"unexpected path: {path}")

    monkeypatch.setattr("src.data.hithink_provider._hithink_get", _fake_ht_get)
    quotes = _fetch_auction_open_quotes(["600519", "000001"])
    assert quotes["600519"]["open"] == 1501.0
    assert quotes["600519"]["last_close"] == 1500.0
    assert quotes["600519"]["source"] == "hithink_fuyao"
    assert quotes["000001"]["open"] == 11.2
    assert quotes["000001"]["source"] == "hithink_fuyao"


def test_hithink_announcements_fallback_in_intelligence_bundle(monkeypatch):
    # 科学计数法时间戳解析
    parsed_ts = _parse_hithink_notice_time("1.792685248233885E9", "2026-10-23")
    assert parsed_ts.startswith("2026-10-")
    assert _parse_hithink_notice_time("", "2026-10-23") == "2026-10-23 00:00:00"

    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_cninfo_announcements",
        lambda codes, timeout=8.0: (_ for _ in ()).throw(RuntimeError("cninfo 429")),
    )
    monkeypatch.setattr("src.risk.intelligence_client.fetch_eastmoney_7x24", lambda timeout=8.0: [])
    monkeypatch.setattr("src.risk.intelligence_client.fetch_cls_7x24", lambda timeout=8.0: [])
    monkeypatch.setattr("src.data.hithink_provider.is_hithink_configured", lambda settings=None: True)
    monkeypatch.setattr(
        "src.data.hithink_provider._hithink_get",
        lambda path, params=None, **kw: {
            "items": [
                {
                    "seq": "60233885",
                    "title": "同花顺：2026年三季度报告",
                    "time": "1.792685248233885E9",
                    "date": "2026-10-23",
                    "pc_url": "http://news.10jqka.com.cn/field/sn/20261023/60233885.shtml",
                }
            ]
        },
    )

    bundle = fetch_stock_intelligence_bundle([{"code": "300033", "name": "同花顺"}])
    assert bundle["status"] == "AVAILABLE"
    assert len(bundle["items"]) == 1
    assert bundle["items"][0]["source"] == "10jqka.com.cn"
    assert bundle["items"][0]["code"] == "300033"
    assert any("已切换同花顺公告备源" in e for e in bundle["errors"])


def test_hithink_circuit_breaker_records_and_opens(monkeypatch):
    calls = [0]

    def _fail_500(*a, **kw):
        calls[0] += 1
        return _FakeResp(status_code=500, payload={"code": 5000, "message": "server boom", "request_id": "req-500"})

    monkeypatch.setattr("src.data.hithink_provider.requests.get", _fail_500)
    for _ in range(3):
        with pytest.raises(HithinkApiError, match="HTTP 500"):
            _hithink_get("/api/a-share/prices/snapshot", max_retries=0, settings=_fake_settings())

    snap_open = DATA_SOURCE_BREAKERS["hithink_api"].get_snapshot()
    assert snap_open["state"] == "OPEN"
    assert snap_open["failure_count"] == 3
    assert calls[0] == 3

    # 第 4 次调用必须被断路器快速拦截，不再发起 HTTP 请求
    with pytest.raises(HithinkApiError, match="熔断冷却期"):
        _hithink_get("/api/a-share/prices/snapshot", max_retries=0, settings=_fake_settings())
    assert calls[0] == 3

    # 重置后成功调用须记录 last_success_at 与 last_duration_ms
    DATA_SOURCE_BREAKERS["hithink_api"].reset()
    monkeypatch.setattr(
        "src.data.hithink_provider.requests.get",
        lambda *a, **kw: _FakeResp(status_code=200, payload={"code": 0, "message": "success", "data": {"item": []}}),
    )
    _hithink_get("/api/a-share/prices/snapshot", max_retries=0, settings=_fake_settings())
    snap_ok = DATA_SOURCE_BREAKERS["hithink_api"].get_snapshot()
    assert snap_ok["state"] == "CLOSED"
    assert snap_ok["failure_count"] == 0
    assert snap_ok["last_success_at"] is not None
    assert snap_ok["last_duration_ms"] is not None
