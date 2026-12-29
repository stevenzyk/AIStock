from datetime import datetime, timedelta
from src.risk.sentiment import filter_news_stream, is_similar_news

def test_news_time_window_cutoff():
    now = datetime.now()
    fresh_time = (now - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
    stale_time = (now - timedelta(hours=28)).strftime("%Y-%m-%d %H:%M:%S")
    
    news_items = [
        {"code": "300001", "title": "正常业务拓展", "content": "公司签订重大合同", "publish_time": fresh_time},
        {"code": "300002", "title": "过期旧闻", "content": "公司去年业绩", "publish_time": stale_time},
    ]
    filtered, veto_stocks = filter_news_stream(news_items)
    assert len(filtered) == 1
    assert filtered[0]["code"] == "300001"

def test_negative_veto_keywords():
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    news_items = [
        {"code": "300001", "title": "立案调查通知", "content": "因涉嫌财务造假被证监会立案调查", "publish_time": now},
        {"code": "300002", "title": "新品发布", "content": "芯片投产顺利", "publish_time": now},
    ]
    _, veto_stocks = filter_news_stream(news_items)
    assert "300001" in veto_stocks
    assert "300002" not in veto_stocks

def test_simhash_deduplication():
    text1 = "公司涉嫌财务造假被证监会立案调查通知已收到"
    text2 = "公司涉嫌财务造假被证监会立案调查通知已正式收到"
    text3 = "今日天气晴朗无云适合外出春游踏青散步"
    assert is_similar_news(text1, text2) is True
    assert is_similar_news(text1, text3) is False

def test_tdx_skillhub_warnings():
    from src.risk.sentiment import filter_tdx_skillhub_warnings
    records = [
        {"code": "300001", "warning_type": "tdx-earnings-warning", "summary": "预计前三季度扣非净利润大幅增长30%"},
        {"code": "300002", "warning_type": "tdx-earnings-warning", "summary": "业绩预减：年度扣非大幅亏损并变脸"},
        {"code": "300003", "warning_type": "tdx-financial-quick-read", "summary": "涉及重大差错更正及立案调查风险"}
    ]
    vetoed = filter_tdx_skillhub_warnings(records)
    assert "300001" not in vetoed
    assert "300002" in vetoed
    assert "300003" in vetoed


def test_sentiment_tristate_negation_window_and_sqlite_simhash(tmp_path):
    from src.risk.sentiment import apply_risk_override, NewsEvidenceStatus, filter_news_stream

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # 澄清/否定词窗口不应误杀；Tier-2 大股东减持不应直接一票否决而是降级观察
    items = [
        {"code": "300001", "title": "澄清公告", "content": "公司不存在立案调查及违规担保情况", "publish_time": now_str, "source": "cninfo.com.cn"},
        {"code": "300002", "title": "减持提示", "content": "控股股东披露大股东减持计划", "publish_time": now_str, "source": "cninfo.com.cn"},
        {"code": "300003", "title": "立案公告", "content": "实控人被留置并收到证监会立案通知", "publish_time": now_str, "source": "cninfo.com.cn"},
    ]
    db_file = str(tmp_path / "intel.db")
    cands = [
        {"code": "300001", "score": 0.09, "status": "✅ 选入组合 (Top-1)"},
        {"code": "300002", "score": 0.08, "status": "✅ 跨行业选入 (Top-2)"},
        {"code": "300003", "score": 0.07, "status": "备选池 (Rank 3)"},
    ]
    res = apply_risk_override(cands, news_evidence={"status": "AVAILABLE", "items": items}, db_path=db_file)
    assert res["evidence_status"] == NewsEvidenceStatus.AVAILABLE.value
    by_c = {r["code"]: r for r in res["candidates"]}
    assert by_c["300001"]["risk_override"] == "PASS"
    assert by_c["300002"]["risk_override"] == "DOWNGRADE_WATCH"
    assert by_c["300002"]["required_buffer_margin"] == 0.030
    assert by_c["300003"]["risk_override"] == "VETO_BUY"

    # 跨次持久化 SimHash 90 天去重：同批新闻再次输入应被 SQLite 去重过滤
    valid_second, _ = filter_news_stream(items, db_path=db_file)
    assert len(valid_second) == 0

    # FETCH_FAILED 不允许伪装成无利空
    failed = apply_risk_override(cands, news_evidence={"status": "FETCH_FAILED", "items": [], "errors": ["HTTP 429"]})
    assert failed["evidence_status"] == NewsEvidenceStatus.FETCH_FAILED.value
    assert "抓取失败" in failed["evidence_warning"]


def test_intelligence_client_ssrf_and_429(monkeypatch):
    import pytest
    from src.risk.intelligence_client import validate_safe_public_url, fetch_cls_telegraph, IntelligenceFetchError

    with pytest.raises(ValueError, match="SSRF"):
        validate_safe_public_url("http://127.0.0.1:8080/internal")
    with pytest.raises(ValueError, match="SSRF"):
        validate_safe_public_url("http://192.168.1.10/secret")

    class _Resp429:
        status_code = 429
        text = "Too Many Requests"

    monkeypatch.setattr("src.risk.intelligence_client.requests.get", lambda *a, **kw: _Resp429())
    with pytest.raises(IntelligenceFetchError, match="429"):
        fetch_cls_telegraph()


def test_intelligence_bundle_empty_codes_unconfigured_and_cninfo_redirect(monkeypatch):
    import pytest
    from src.risk.intelligence_client import (
        fetch_stock_intelligence_bundle,
        fetch_cninfo_announcements,
        IntelligenceFetchError,
    )

    bundle = fetch_stock_intelligence_bundle([])
    assert bundle["status"] == "UNCONFIGURED"
    assert bundle["items"] == []

    class _Resp302:
        status_code = 302
        text = "Found"

    monkeypatch.setattr("src.risk.intelligence_client._get_cninfo_org_id_map", lambda timeout=8.0, force_refresh=False: {"300001": "9900012345"})
    monkeypatch.setattr("src.risk.intelligence_client.requests.post", lambda *a, **kw: _Resp302())
    with pytest.raises(IntelligenceFetchError, match="302"):
        fetch_cninfo_announcements(["300001"])


def test_eastmoney_7x24_parsing(monkeypatch):
    from src.risk.intelligence_client import fetch_eastmoney_7x24

    class _RespOK:
        status_code = 200
        def json(self):
            return {
                "code": "1",
                "data": {
                    "fastNewsList": [
                        {
                            "code": "20261207123456",
                            "title": "某公司收到监管警示函",
                            "summary": "603706 东方环宇收到监管关注",
                            "showTime": "2026-12-07 09:00:00",
                        }
                    ]
                },
            }

    monkeypatch.setattr("src.risk.intelligence_client.requests.get", lambda *a, **kw: _RespOK())
    items = fetch_eastmoney_7x24()
    assert len(items) == 1
    assert items[0]["source"] == "eastmoney.com"
    assert items[0]["publish_time"] == "2026-12-07 09:00:00"
    assert "20261207123456" in items[0]["url"]


def test_cninfo_orgid_and_seccode_anti_contamination_and_evidence_links(monkeypatch):
    """回归测试：巨潮查询必须携带 orgId 且强制校验 secCode==code 杜绝跨股串台，命中负向公告必须透传原标题与原文链接。"""
    from src.risk.intelligence_client import fetch_cninfo_announcements
    from src.risk.sentiment import apply_risk_override
    from src.notify.feishu import build_eod_holding_health_card

    captured_payloads = []

    class _RespCninfo:
        status_code = 200
        def json(self):
            now_ms = int(datetime.now().timestamp() * 1000)
            return {
                "announcements": [
                    # 串台公告：secCode 是 600999 而非查询的 600685，必须被物理丢弃！
                    {
                        "secCode": "600999",
                        "secName": "某退市股",
                        "orgId": "gssh0600999",
                        "announcementId": "999999",
                        "announcementTitle": "关于公司股票触及退市风险警示暨停牌的公告",
                        "announcementTime": now_ms,
                    },
                    # 真实公告：secCode == 600685，应保留并生成完整可点击原文链接
                    {
                        "secCode": "600685",
                        "secName": "中船防务",
                        "orgId": "gssh0600685",
                        "announcementId": "123456",
                        "announcementTitle": "中船防务关于收到监管警示函的公告",
                        "announcementTime": now_ms,
                    },
                ]
            }

    monkeypatch.setattr(
        "src.risk.intelligence_client._get_cninfo_org_id_map",
        lambda timeout=8.0, force_refresh=False: {"600685": "gssh0600685"},
    )

    def _fake_post(url, data=None, **kw):
        captured_payloads.append(data)
        return _RespCninfo()

    monkeypatch.setattr("src.risk.intelligence_client.requests.post", _fake_post)

    anns = fetch_cninfo_announcements(["600685"])
    assert captured_payloads and captured_payloads[0]["stock"] == "600685,gssh0600685"
    assert len(anns) == 1
    assert anns[0]["code"] == "600685"
    assert "监管警示函" in anns[0]["title"]
    assert "stockCode=600685" in anns[0]["url"] and "orgId=gssh0600685" in anns[0]["url"]

    ov = apply_risk_override(
        [{"code": "600685", "name": "中船防务", "status": "持仓"}],
        news_evidence={"status": "AVAILABLE", "items": anns},
    )
    row = ov["candidates"][0]
    assert row["risk_override"] == "DOWNGRADE_WATCH"
    assert len(row["risk_evidence"]) == 1
    assert row["risk_evidence"][0]["title"] == "中船防务关于收到监管警示函的公告"
    assert "cninfo.com.cn" in row["risk_evidence"][0]["url"]

    card = build_eod_holding_health_card(
        date_str="2026-12-14",
        market_light="GREEN",
        items=[{
            "code": "600685",
            "name": "中船防务",
            "close": 24.57,
            "pnl_pct": 3.89,
            "stop_buffer_pct": 11.4,
            "ma20": 23.5,
            "cmf20": 0.08,
            "level": "WATCH",
            "reasons": ["24h一般负向舆情(公告/舆情Tier-2(警示函))"],
            "advice": "观察",
            "risk_evidence": row["risk_evidence"],
        }],
    )
    body = card["card"]["elements"][0]["text"]["content"]
    assert "中船防务关于收到监管警示函的公告" in body
    assert "cninfo.com.cn" in body


def test_cls_7x24_parsing_and_sign_and_429(monkeypatch):
    import pytest
    from src.risk.intelligence_client import fetch_cls_7x24, IntelligenceFetchError

    captured = {}

    class _RespClsOK:
        status_code = 200
        def json(self):
            return {
                "errno": 0,
                "data": {
                    "roll_data": [
                        {
                            "id": 2575505,
                            "title": "某上市公司公告收到监管警示函",
                            "brief": "财联社电报摘要内容",
                            "content": "完整正文内容涉及 sh600519",
                            "ctime": 1798523096,
                            "shareurl": "https://api3.cls.cn/share/article/2575505?os=web&sv=8.4.6&app=CailianpressWeb",
                            "stock_list": [{"StockID": "sh600519"}, {"code": "000001.SZ"}],
                        }
                    ]
                },
            }

    def _fake_get(url, params=None, headers=None, timeout=8.0, allow_redirects=False):
        captured["url"] = url
        captured["params"] = params
        return _RespClsOK()

    monkeypatch.setattr("src.risk.intelligence_client.requests.get", _fake_get)
    items = fetch_cls_7x24(timeout=5.0, count=10)
    assert captured["url"] == "https://www.cls.cn/v1/roll/get_roll_list"
    assert "sign" in captured["params"] and len(captured["params"]["sign"]) == 32
    assert captured["params"]["rn"] == "10"
    assert len(items) == 1
    assert items[0]["source"] == "cls.cn"
    assert items[0]["url"].startswith("https://api3.cls.cn/share/article/2575505")
    assert items[0]["related_codes"] == ["600519", "000001"]
    assert len(items[0]["publish_time"]) == 19

    class _Resp429:
        status_code = 429
        text = "Too Many Requests"

    monkeypatch.setattr("src.risk.intelligence_client.requests.get", lambda *a, **kw: _Resp429())
    with pytest.raises(IntelligenceFetchError, match="429"):
        fetch_cls_7x24()


def test_intelligence_bundle_dual_fastnews_partial_failure_visible(monkeypatch):
    from src.risk.intelligence_client import fetch_stock_intelligence_bundle, IntelligenceFetchError

    monkeypatch.setattr("src.risk.intelligence_client.fetch_cninfo_announcements", lambda codes, timeout=8.0: [])

    def _em_429(timeout=8.0):
        raise IntelligenceFetchError("东财触发 HTTP 429 限流")

    monkeypatch.setattr("src.risk.intelligence_client.fetch_eastmoney_7x24", _em_429)
    monkeypatch.setattr(
        "src.risk.intelligence_client.fetch_cls_7x24",
        lambda timeout=8.0: [
            {
                "code": "",
                "title": "监管部门对相关企业出具警示函",
                "content": "涉及相关板块",
                "publish_time": "2026-12-29 12:30:00",
                "source": "cls.cn",
                "url": "https://api3.cls.cn/share/article/1001",
                "related_codes": ["600519"],
            }
        ],
    )

    bundle = fetch_stock_intelligence_bundle([{"code": "600519", "name": "贵州茅台"}])
    assert bundle["status"] == "AVAILABLE"
    assert "cls.cn" in bundle["sources_used"]
    assert "eastmoney.com" not in bundle["sources_used"]
    assert any("429" in e for e in bundle["errors"]), f"东财 429 错误必须显式透传: {bundle['errors']}"
    assert len(bundle["items"]) == 1
    assert bundle["items"][0]["code"] == "600519"
    assert bundle["items"][0]["source"] == "cls.cn"
    assert len(bundle["market_flashes"]) == 1


