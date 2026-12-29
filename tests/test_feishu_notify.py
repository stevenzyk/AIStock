from src.notify.feishu import (
    build_weekly_predecision_card,
    build_weekly_rebalance_card,
    build_stop_loss_card,
    build_trailing_profit_card,
    build_intraday_heartbeat_card,
    build_circuit_breaker_card,
    build_portfolio_sync_card,
    send_feishu_card
)

def test_build_weekly_rebalance_card():
    card = build_weekly_rebalance_card(
        date_str="2026-10-12",
        sells=[{"code": "300001", "name": "特锐德", "shares": 500, "industry": "电力设备"}],
        buys=[{"code": "300002", "name": "神州泰岳", "shares": 600, "price": 28.40, "industry": "计算机", "stop_loss_price": 26.12}],
        holds=[{"code": "600003", "name": "齐鲁石化", "shares": 1000, "industry": "基础化工"}]
    )
    assert card["msg_type"] == "interactive"
    elements = card["card"]["elements"]
    assert len(elements) > 0

def test_build_stop_loss_card():
    card = build_stop_loss_card(
        stock_code="300001",
        stock_name="特锐德",
        loss_pct=-0.085,
        mode="INTRADAY_MARKET_ORDER",
        shares=500
    )
    assert "紧急风控强平预警" in card["card"]["header"]["title"]["content"]

def test_build_circuit_breaker_card():
    card = build_circuit_breaker_card(
        date_str="2026-10-12",
        index_close=2000.0,
        index_ma20=2050.0,
        actions=[{"code": "300001", "name": "特锐德", "action": "AUCTION_CLEAR"}]
    )
    assert "大盘系统性熔断" in card["card"]["header"]["title"]["content"]

def test_build_portfolio_sync_card():
    card = build_portfolio_sync_card(
        total_asset=50200.0,
        cash=25100.0,
        positions_count=1
    )
    assert "实盘账本同步成功" in card["card"]["header"]["title"]["content"]

def test_send_feishu_card_mock(monkeypatch):
    # If no FEISHU_WEBHOOK_URL is configured or webhook_url="", defaults to mock log return True without sending HTTP requests
    import requests
    def mock_post(*args, **kwargs):
        raise AssertionError("requests.post must never be called when webhook_url is empty!")
    monkeypatch.setattr(requests, "post", mock_post)

    card = {"msg_type": "interactive", "card": {"elements": []}}
    res = send_feishu_card(card, webhook_url="")
    assert res is True

def test_feishu_cards_contain_keyword(monkeypatch):
    from src.config import get_settings
    monkeypatch.setattr(get_settings(), "FEISHU_KEYWORD", "AIStock")
    card1 = build_weekly_rebalance_card("2026-10-12", [], [], [])
    card2 = build_stop_loss_card("300001", "特锐德", -0.085, "INTRADAY_MARKET_ORDER", 500)
    card3 = build_circuit_breaker_card("2026-10-12", 2000.0, 2050.0, [])
    card4 = build_portfolio_sync_card(50000.0, 50000.0, 0)

    for c in [card1, card2, card3, card4]:
        assert "AIStock" in c["card"]["header"]["title"]["content"]

def test_send_feishu_card_auto_inject_keyword_and_handles_api_error(monkeypatch):
    import requests
    from src.config import get_settings
    monkeypatch.setattr(get_settings(), "FEISHU_KEYWORD", "AIStock")

    sent_payload = None

    class MockResponse:
        status_code = 200
        def json(self):
            return {"code": 19024, "msg": "Key Words Not Found"}
        def raise_for_status(self):
            pass

    def mock_post(url, json=None, timeout=None):
        nonlocal sent_payload
        sent_payload = json
        return MockResponse()

    monkeypatch.setattr(requests, "post", mock_post)

    raw_card = {"msg_type": "text", "content": {"text": "plain message"}}
    import pytest
    with pytest.raises(RuntimeError, match="Feishu API Rejected: Key Words Not Found"):
        send_feishu_card(raw_card, webhook_url="https://open.feishu.cn/test")

    # 验证关键字已被自动注入到消息负载中
    assert "[AIStock]" in sent_payload["content"]["text"]


def test_build_intraday_heartbeat_and_trailing_profit_cards(monkeypatch):
    from src.config import get_settings
    monkeypatch.setattr(get_settings(), "FEISHU_KEYWORD", "AIStock")
    hb = build_intraday_heartbeat_card(
        timestamp_str="2026-11-26 10:05:00",
        total_asset=48466.19,
        cash=43838.19,
        positions_details=[{
            "code": "600685",
            "name": "中船防务",
            "current_price": 23.16,
            "cost_price": 23.65,
            "total_shares": 200,
            "stop_loss_price": 21.76,
            "buffer_pct": 6.04,
            "pnl_pct": -2.07,
            "pnl_amount": -98.0,
            "lock_status": "UNLOCKED",
            "is_alert": False,
        }],
        alerts_count=0,
        interval_minutes=5
    )
    assert hb["msg_type"] == "interactive"
    assert "盘中持仓巡检播报 (每5分钟)" in hb["card"]["header"]["title"]["content"]
    assert "AIStock" in hb["card"]["header"]["title"]["content"]
    body = hb["card"]["elements"][0]["text"]["content"]
    assert "600685" in body
    assert "中船防务" in body
    assert "全仓风控安全" in body

    tp = build_trailing_profit_card("300001", "特锐德", 0.18, 0.055, 500)
    assert "追踪止盈平仓提醒" in tp["card"]["header"]["title"]["content"]
    assert "AIStock" in tp["card"]["header"]["title"]["content"]

    sync_card = build_portfolio_sync_card(
        total_asset=48466.19,
        cash=43838.19,
        positions_count=1,
        action_desc="买入 `600685` 中船防务 200 股 @ ¥23.65",
        positions={"600685": {"name": "中船防务", "total_shares": 200, "cost_price": 23.65, "stop_loss_price": 21.76, "lock_status": "T1_LOCKED"}}
    )
    sync_body = sync_card["card"]["elements"][0]["text"]["content"]
    assert "买入 `600685` 中船防务" in sync_body
    assert "21.76" in sync_body


def test_feishu_hmac_signing_chunking_and_noise_control(monkeypatch, tmp_path):
    import base64
    import hashlib
    import hmac
    import pytest
    import requests
    from src.config import get_settings
    from src.notify.feishu import (
        _build_feishu_sign,
        _is_in_quiet_hours,
        split_feishu_card_if_oversized,
    )

    # 1. 官方 HMAC-SHA256 签名验证
    ts = "1700000000"
    secret = "SEC_test_secret_123"
    expected_digest = hmac.new(f"{ts}\n{secret}".encode("utf-8"), digestmod=hashlib.sha256).digest()
    assert _build_feishu_sign(ts, secret) == base64.b64encode(expected_digest).decode("utf-8")

    # 2. >18KB 超大卡片自动切片
    big_lines = [f"• `300{str(i).zfill(3)}` 测试股票名称很长很长_{i} | 得分 0.1234 | 止损 12.34元" for i in range(400)]
    big_card = {
        "msg_type": "interactive",
        "card": {
            "header": {"title": {"tag": "plain_text", "content": "【AIStock | 大卡片测试】"}},
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(big_lines)}}],
        },
    }
    parts = split_feishu_card_if_oversized(big_card, max_bytes=18000)
    assert len(parts) >= 2
    assert "[1/" in parts[0]["card"]["header"]["title"]["content"]

    # 3. 免打扰窗口：普通通知静音，关键风控止损卡片绝不静音
    import datetime as dt
    assert _is_in_quiet_hours("22:00-07:30", now=dt.datetime(2026, 12, 2, 23, 30)) is True
    assert _is_in_quiet_hours("22:00-07:30", now=dt.datetime(2026, 12, 2, 10, 0)) is False

    settings = get_settings()
    monkeypatch.setattr(settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr(settings, "FEISHU_QUIET_HOURS", "00:00-23:59")
    monkeypatch.setattr(settings, "FEISHU_SECRET", secret)

    posted_payloads = []
    class _OkResp:
        status_code = 200
        def json(self):
            return {"code": 0}
        def raise_for_status(self):
            pass

    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: posted_payloads.append(json) or _OkResp())

    normal_card = build_portfolio_sync_card(50000.0, 50000.0, 0)
    assert send_feishu_card(normal_card, webhook_url="https://open.feishu.cn/test") is True
    assert len(posted_payloads) == 0  # 普通消息在免打扰窗口被静默

    critical_card = build_stop_loss_card("300001", "特锐德", -0.085, "INTRADAY_MARKET_ORDER", 500)
    assert send_feishu_card(critical_card, webhook_url="https://open.feishu.cn/test", priority="critical") is True
    assert len(posted_payloads) == 1  # 关键风控卡片穿透免打扰并附带 HMAC 签名
    assert "sign" in posted_payloads[0] and "timestamp" in posted_payloads[0]

    # 4. SQLite notify_noise_state 失败释放 claim，重试仍能触发
    import src.notify.feishu as feishu_mod
    monkeypatch.setattr(feishu_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(feishu_mod, "_LAST_SEND_MONOTONIC", 0.0)
    monkeypatch.setattr(settings, "FEISHU_QUIET_HOURS", "")
    db_file = str(tmp_path / "notify.db")

    class _ErrResp:
        status_code = 429
        text = "rate limit"
    monkeypatch.setattr(requests, "post", lambda *a, **kw: _ErrResp())
    with pytest.raises(RuntimeError, match="429"):
        send_feishu_card(normal_card, webhook_url="https://open.feishu.cn/test", event_key="evt_1", db_path=db_file)

    posted_payloads.clear()
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: posted_payloads.append(json) or _OkResp())
    assert send_feishu_card(normal_card, webhook_url="https://open.feishu.cn/test", event_key="evt_1", db_path=db_file) is True
    assert len(posted_payloads) == 1
    # 冷却期内同 event_key 不重复推送
    assert send_feishu_card(normal_card, webhook_url="https://open.feishu.cn/test", event_key="evt_1", db_path=db_file) is True
    assert len(posted_payloads) == 1


def test_build_weekly_rebalance_card_with_warnings_and_trailing_critical():
    from src.notify.feishu import _is_critical_card

    card_plain = build_weekly_rebalance_card(
        date_str="2026-12-02",
        sells=[],
        buys=[{"code": "300002", "name": "神州泰岳", "shares": 600, "price": 28.40, "industry": "计算机", "stop_loss_price": 26.12}],
        holds=[],
    )
    plain_body = card_plain["card"]["elements"][0]["text"]["content"]
    assert "舆情/风险证据提示" not in plain_body
    assert "免5佣金磨损提示" not in plain_body

    card_warn = build_weekly_rebalance_card(
        date_str="2026-12-02",
        sells=[],
        buys=[{"code": "300002", "name": "神州泰岳", "shares": 400, "price": 28.40, "industry": "计算机", "stop_loss_price": 26.12}],
        holds=[],
        evidence_warning="舆情拉取失败 (FETCH_FAILED): timeout",
        fee_warning=True,
    )
    warn_body = card_warn["card"]["elements"][0]["text"]["content"]
    assert "舆情拉取失败 (FETCH_FAILED): timeout" in warn_body
    assert "免5佣金磨损提示" in warn_body

    tp_card = build_trailing_profit_card("300001", "特锐德", 0.18, 0.055, 500)
    assert _is_critical_card(tp_card, priority="normal") is True


def test_build_weekly_predecision_card_normal_and_freeze():
    card = build_weekly_predecision_card(
        date_str="2026-12-14",
        sells=[{"code": "600685", "name": "中船防务", "shares": 200, "industry": "国防军工", "reason": "跌出Top-15缓冲带"}],
        buys=[{
            "code": "300002",
            "name": "神州泰岳",
            "shares": 600,
            "price": 24.50,
            "industry": "计算机",
            "stop_loss_price": 22.54,
            "ideal_buy": 24.30,
            "chip_warning": "🟢 筹码集中",
        }],
        holds=[{"code": "600690", "name": "海尔智家", "shares": 200, "industry": "家用电器"}],
        backup_pool=[
            {"code": "300002", "name": "神州泰岳", "industry": "计算机", "price": 24.50, "score": 0.09},
            {"code": "000612", "name": "焦作万方", "industry": "有色金属", "price": 10.20, "score": 0.08},
        ],
        market_light="GREEN",
        target_positions=2,
        is_freeze_buying=False,
        evidence_warning="东财7x24暂无异常",
        fee_warning=False,
    )
    assert "09:12 周调仓初选预决策" in card["card"]["header"]["title"]["content"]
    assert card["card"]["header"]["template"] == "blue"
    body = card["card"]["elements"][0]["text"]["content"]
    assert "盘前初选参考（请勿提前挂单）" in body
    assert "09:26" in body
    assert "300002" in body and "神州泰岳" in body
    assert "000612" in body and "备选1" in body

    freeze_card = build_weekly_predecision_card(
        date_str="2026-12-14",
        sells=[],
        buys=[],
        holds=[],
        backup_pool=[],
        market_light="RED",
        target_positions=0,
        melt_status="FULL_MELT",
        is_freeze_buying=True,
    )
    assert freeze_card["card"]["header"]["template"] == "orange"
    assert "大盘系统性熔断生效中" in freeze_card["card"]["elements"][0]["text"]["content"]
    assert "RED红灯" in freeze_card["card"]["elements"][0]["text"]["content"]


def test_send_feishu_card_retries_transient_errors_and_paces(monkeypatch):
    import pytest
    import requests
    import src.notify.feishu as feishu_mod
    from src.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "reload_from_env", lambda force=False: False)
    monkeypatch.setattr(settings, "FEISHU_QUIET_HOURS", "")
    monkeypatch.setattr(settings, "FEISHU_SECRET", "SEC_retry_test")
    monkeypatch.setattr(settings, "FEISHU_KEYWORD", "AIStock")

    card = build_portfolio_sync_card(50000.0, 50000.0, 0)

    class _JsonResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

        def raise_for_status(self):
            raise requests.HTTPError(f"HTTP {self.status_code}")

    # 1. 瞬时 11232 -> 19006 -> 0：第 3 次成功，退避区间正确，且每次重算签名时间戳
    sleeps = []
    sent_payloads = []
    ts_values = iter([1700000100.0, 1700000103.0, 1700000109.0])
    responses_1 = iter([
        _JsonResp(200, {"code": 11232, "msg": "frequency limited"}),
        _JsonResp(200, {"code": 19006, "msg": "internal error"}),
        _JsonResp(200, {"code": 0, "msg": "success"}),
    ])
    monkeypatch.setattr(feishu_mod, "_LAST_SEND_MONOTONIC", 0.0)
    monkeypatch.setattr(feishu_mod.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(feishu_mod.time, "time", lambda: next(ts_values))
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: sent_payloads.append(json) or next(responses_1))

    assert send_feishu_card(card, webhook_url="https://open.feishu.cn/test", min_interval_sec=0.0) is True
    assert len(sent_payloads) == 3
    assert len(sleeps) == 2
    assert 2.2 <= sleeps[0] <= 2.8
    assert 5.2 <= sleeps[1] <= 5.8
    assert [p["timestamp"] for p in sent_payloads] == ["1700000100", "1700000103", "1700000109"]
    assert len({p["sign"] for p in sent_payloads}) == 3

    # 2. 持续 11233：耗尽 3 次重试（共 4 次请求）后必须抛出异常，严禁静默吞掉
    sleeps.clear()
    calls_2 = [0]
    monkeypatch.setattr(feishu_mod, "_LAST_SEND_MONOTONIC", 0.0)
    monkeypatch.setattr(feishu_mod.time, "time", lambda: 1700000200.0)

    def _always_11233(url, json=None, timeout=None):
        calls_2[0] += 1
        return _JsonResp(200, {"code": 11233, "msg": "chat rate limit"})

    monkeypatch.setattr(requests, "post", _always_11233)
    with pytest.raises(RuntimeError, match="chat rate limit"):
        send_feishu_card(card, webhook_url="https://open.feishu.cn/test", min_interval_sec=0.0)
    assert calls_2[0] == 4
    assert len(sleeps) == 3

    # 3. 不可重试错误 19024：仅 1 次请求、0 次重试 sleep
    sleeps.clear()
    calls_3 = [0]
    monkeypatch.setattr(feishu_mod, "_LAST_SEND_MONOTONIC", 0.0)

    def _err_19024(url, json=None, timeout=None):
        calls_3[0] += 1
        return _JsonResp(200, {"code": 19024, "msg": "Key Words Not Found"})

    monkeypatch.setattr(requests, "post", _err_19024)
    with pytest.raises(RuntimeError, match="Key Words Not Found"):
        send_feishu_card(card, webhook_url="https://open.feishu.cn/test", min_interval_sec=0.0)
    assert calls_3[0] == 1
    assert sleeps == []

    # 4. 连续两次发送间隔仅 0.2s 时，节流应补睡 ~1.0s
    sleeps.clear()
    mono_vals = iter([100.0, 100.0, 100.2, 101.2])
    monkeypatch.setattr(feishu_mod, "_LAST_SEND_MONOTONIC", 0.0)
    monkeypatch.setattr(feishu_mod.time, "monotonic", lambda: next(mono_vals))
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: _JsonResp(200, {"code": 0}))

    assert send_feishu_card(card, webhook_url="https://open.feishu.cn/test") is True
    assert send_feishu_card(card, webhook_url="https://open.feishu.cn/test") is True
    assert len(sleeps) == 1
    assert abs(sleeps[0] - (feishu_mod.FEISHU_MIN_SEND_INTERVAL_SEC - 0.2)) < 1e-6


