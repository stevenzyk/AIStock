from src.execution.receipt_parser import (
    compute_receipt_dedup_hash,
    parse_receipt_text,
    parse_broker_csv,
)
from src.utils.sanitize import sanitize_diagnostic_text


def test_parse_receipt_text_and_dedup_hash():
    text = (
        "2026-12-01 买入 300001 特锐德 1000股 成交均价 24.50\n"
        "2026-12-01 卖出 600002 齐鲁石化 2000股 均价 12.15\n"
    )
    rows = parse_receipt_text(text)
    assert len(rows) == 2
    assert rows[0]["code"] == "300001"
    assert rows[0]["action"] == "BUY"
    assert rows[0]["shares"] == 1000
    assert rows[0]["price"] == 24.5
    assert rows[1]["action"] == "SELL"
    assert rows[1]["shares"] == 2000

    h1 = compute_receipt_dedup_hash("2026-12-01", "300001", "BUY", 1000, 24.50)
    h2 = compute_receipt_dedup_hash("2026-12-01", "300001.SZ", "buy", 1000, 24.5)
    assert h1 == h2


def test_parse_broker_csv_gbk_and_utf8():
    csv_body = "成交日期,证券代码,证券名称,买卖标志,成交数量,成交均价\n20261201,300001,特锐德,证券买入,1000,24.50\n"
    rows_utf8 = parse_broker_csv(csv_body.encode("utf-8-sig"))
    rows_gbk = parse_broker_csv(csv_body.encode("gbk"))
    assert len(rows_utf8) == 1
    assert rows_utf8 == rows_gbk
    assert rows_gbk[0]["date"] == "2026-12-01"
    assert rows_gbk[0]["code"] == "300001"
    assert rows_gbk[0]["action"] == "BUY"
    assert rows_gbk[0]["shares"] == 1000


def test_sanitize_diagnostic_text_redacts_secrets():
    raw = (
        "Webhook failed at https://open.feishu.cn/open-apis/bot/v2/hook/abc-123-secret-token "
        "Bearer sk-supersecretkey12345 "
        "FEISHU_SECRET=SEC987654321 "
        "?api_key=my_api_key_xyz"
    )
    sanitized = sanitize_diagnostic_text(raw)
    assert "abc-123-secret-token" not in sanitized
    assert "sk-supersecretkey12345" not in sanitized
    assert "SEC987654321" not in sanitized
    assert "my_api_key_xyz" not in sanitized
    assert "<redacted>" in sanitized
