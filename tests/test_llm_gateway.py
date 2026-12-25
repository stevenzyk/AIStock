from src.config import get_settings
from src.services.llm_gateway import strip_leading_think_wrapper, audit_risk_announcements
from src.risk.sentiment import apply_risk_override


def test_strip_think_wrapper_and_fences():
    raw = '<think>\n内部推理...\n</think>\n```json\n{"veto_buy": true, "risk_level": "HIGH", "evidence_titles": ["立案通知"], "summary": "立案"}\n```'
    cleaned = strip_leading_think_wrapper(raw)
    assert cleaned.startswith("{")
    assert '"veto_buy": true' in cleaned


def test_llm_gateway_disabled_fallback(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "LLM_RISK_AUDIT_ENABLED", False)
    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    res = audit_risk_announcements("300001", "特锐德", [{"title": "测试", "publish_time": "2026-12-01"}])
    assert res["status"] == "disabled"
    assert res["veto_buy"] is False


def test_llm_gateway_rejects_missing_evidence_and_accepts_valid_veto():
    docs = [{"title": "关于收到中国证监会立案告知书的公告", "publish_time": "2026-12-01 09:00:00"}]

    bad = audit_risk_announcements(
        "300001", "示例股", docs,
        mock_response={"content": '{"veto_buy": true, "risk_level": "HIGH", "evidence_titles": [], "summary": "有风险"}'},
    )
    assert bad["status"] == "rejected_missing_evidence"
    assert bad["veto_buy"] is False

    good = audit_risk_announcements(
        "300001", "示例股", docs,
        mock_response={
            "content": '<think>推理</think>{"veto_buy": true, "risk_level": "HIGH", "evidence_titles": ["关于收到中国证监会立案告知书的公告"], "summary": "证监会立案调查"}'
        },
    )
    assert good["status"] == "ok"
    assert good["veto_buy"] is True

    # 单向负向刹车：LLM 即使在 summary 里胡说，也不可能提升得分，仅做 VETO_BUY / DOWNGRADE_WATCH
    override = apply_risk_override(
        candidates=[{"code": "300001", "score": 0.08, "status": "✅ 选入组合 (Top-1)"}],
        news_evidence={"status": "EMPTY", "items": []},
        llm_audits={"300001": good},
    )
    assert "300001" in override["vetoed"]
    assert override["candidates"][0]["risk_override"] == "VETO_BUY"
    assert override["candidates"][0]["score"] == 0.08
    assert override["candidates"][0]["status"].startswith("⛔")


def test_llm_gateway_http_429_graceful_fallback(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "LLM_RISK_AUDIT_ENABLED", True)
    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")

    class _FakeResp:
        status_code = 429
        text = "rate limited"

    monkeypatch.setattr("src.services.llm_gateway.requests.post", lambda *a, **kw: _FakeResp())
    res = audit_risk_announcements("300001", "特锐德", [{"title": "测试", "publish_time": "2026-12-01"}])
    assert res["status"] == "rate_limited_fallback"
    assert res["veto_buy"] is False


def test_llm_gateway_reasoning_fallback_and_temperature_400_retry(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "LLM_RISK_AUDIT_ENABLED", True)
    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(settings, "LLM_API_BASE", "https://api.deepseek.com/v1")

    docs = [{"title": "关于收到中国证监会立案告知书的公告", "publish_time": "2026-12-01 09:00:00"}]
    calls = []

    class _Resp400Then200:
        def __init__(self, status_code, text="", body=None):
            self.status_code = status_code
            self.text = text
            self._body = body or {}

        def json(self):
            return self._body

    def _fake_post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "payload": dict(json or {})})
        if len(calls) == 1:
            assert "temperature" in (json or {})
            return _Resp400Then200(400, text="temperature is not supported by reasoning model")
        assert "temperature" not in (json or {})
        return _Resp400Then200(
            200,
            body={
                "choices": [{
                    "message": {
                        "content": "",
                        "reasoning_content": (
                            '推理过程如下：参考公告。\n```json\n'
                            '{"veto_buy": true, "risk_level": "HIGH", '
                            '"evidence_titles": ["关于收到中国证监会立案告知书的公告"], '
                            '"summary": "存在证监会立案调查风险"}\n```'
                        ),
                    }
                }]
            },
        )

    monkeypatch.setattr("src.services.llm_gateway.requests.post", _fake_post)
    res = audit_risk_announcements("300001", "示例股", docs)
    assert len(calls) == 2
    assert res["status"] == "ok"
    assert res["veto_buy"] is True
    assert res["risk_level"] == "HIGH"
    assert res["evidence_titles"] == ["关于收到中国证监会立案告知书的公告"]


def test_llm_gateway_blocks_ssrf_endpoint(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "LLM_RISK_AUDIT_ENABLED", True)
    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(settings, "LLM_API_BASE", "http://127.0.0.1:8080/v1")

    called = False

    def _fail_if_called(*a, **kw):
        nonlocal called
        called = True
        raise AssertionError("SSRF endpoint must be blocked before requests.post")

    monkeypatch.setattr("src.services.llm_gateway.requests.post", _fail_if_called)
    res = audit_risk_announcements("300001", "示例股", [{"title": "测试", "publish_time": "2026-12-01"}])
    assert called is False
    assert res["status"] == "error_fallback"
    assert res["veto_buy"] is False
