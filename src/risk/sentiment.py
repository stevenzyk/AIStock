from __future__ import annotations

from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Tuple
from simhash import Simhash

from src.storage.db import init_db, run_write_tx, get_db_connection


class NewsEvidenceStatus(str, Enum):
    UNCONFIGURED = "UNCONFIGURED"
    FETCH_FAILED = "FETCH_FAILED"
    EMPTY = "EMPTY"
    AVAILABLE = "AVAILABLE"


OFFICIAL_DOMAINS = ("cninfo.com.cn", "sse.com.cn", "szse.cn", "csrc.gov.cn")

TIER1_VETO_KEYWORDS = [
    "立案调查", "证监会立案", "退市风险", "退市风险警示", "业绩变脸", "财务造假",
    "实控人被留置", "实际控制人被留置", "重大违法", "占用资金", "资金占用",
    "违规担保", "停牌核查", "破产重整", "债务违约", "冻结", "行政处罚", "黑天鹅",
]

TIER2_DOWNGRADE_KEYWORDS = [
    "股东减持", "大股东减持", "拟减持", "问询函", "关注函",
    "业绩预亏", "业绩预减", "巨额亏损", "商誉减值", "监管函", "警示函",
]

NEGATION_TOKENS = (
    "不涉及", "不存在", "未发生", "未收到", "无违规",
    "辟谣", "澄清", "系误读", "无重大影响", "已完成整改", "解除",
)

# 兼容旧引用
NEGATIVE_KEYWORDS = [
    "立案调查", "财务造假", "退市风险", "巨额亏损",
    "违规质押", "占用资金", "冻结", "行政处罚", "违规担保", "黑天鹅",
]


def _parse_publish_time(raw_val: Any) -> Optional[datetime]:
    """多格式时间解析，返回本地 naive datetime；缺失或无法解析一律返回 None。"""
    if raw_val is None or raw_val == "":
        return None
    if isinstance(raw_val, datetime):
        return raw_val.replace(tzinfo=None)
    if isinstance(raw_val, (int, float)):
        ts = float(raw_val)
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts)
        except (OSError, ValueError):
            return None

    s = str(raw_val).strip()
    if not s:
        return None
    if s.isdigit():
        return _parse_publish_time(float(s))

    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.replace(tzinfo=None)
    except ValueError:
        return None


def _has_negation_near(text: str, keyword: str, window: int = 12) -> bool:
    """在命中负向关键词前后 window 字符内检测否定/澄清词，避免误杀澄清公告。"""
    start = 0
    found_any = False
    while True:
        idx = text.find(keyword, start)
        if idx < 0:
            break
        found_any = True
        left = text[max(0, idx - window):idx]
        right = text[idx + len(keyword): idx + len(keyword) + window]
        snippet = left + right
        if not any(neg in snippet for neg in NEGATION_TOKENS):
            return False
        start = idx + len(keyword)
    return found_any


def _is_official_source(item: Dict[str, Any]) -> bool:
    src = f"{item.get('source', '')} {item.get('url', '')}".lower()
    return any(dom in src for dom in OFFICIAL_DOMAINS)


def _simhash_int64_signed(text: str) -> int:
    val = int(Simhash(text).value)
    return val - (1 << 64) if val >= (1 << 63) else val


def is_similar_news(text1: str, text2: str, threshold: float = 0.85) -> bool:
    """
    SimHash 85% 相似度去重判断:
    基于 64-bit 汉明距离计算相似度 = (64 - distance) / 64
    """
    if not text1 or not text2:
        return False
    if text1 == text2:
        return True
    try:
        sh1 = Simhash(text1)
        sh2 = Simhash(text2)
        dist = sh1.distance(sh2)
        similarity = (64 - dist) / 64.0
        return similarity >= threshold
    except Exception:
        return False


def check_and_record_simhash_sqlite(
    text: str,
    code: str = "",
    source: str = "",
    db_path: Optional[str] = None,
    retention_days: int = 90,
    threshold: float = 0.85,
    title: str = "",
    publish_time: str = "",
) -> bool:
    """
    基于 SQLite `news_intel_fingerprint` 实现跨周 90 天持久化 SimHash 去重。
    返回 True 表示 90 天内已有高相似重复舆情。
    """
    if not db_path or not text.strip():
        return False

    init_db(db_path)
    cur_sh = Simhash(text)
    fp_hex = f"{int(cur_sh.value) & ((1 << 64) - 1):016x}"
    now_dt = datetime.now()
    cutoff_str = (now_dt - timedelta(days=retention_days)).strftime("%Y-%m-%d %H:%M:%S")
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    max_dist = int((1.0 - threshold) * 64)

    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT fingerprint FROM news_intel_fingerprint WHERE created_at >= ?",
            (cutoff_str,),
        ).fetchall()

    for r in rows:
        try:
            prev_u64 = int(str(r[0]), 16)
        except (TypeError, ValueError):
            continue
        dist = bin(int(cur_sh.value) ^ prev_u64).count("1")
        if dist <= max_dist:
            return True

    def _insert(c):
        c.execute("DELETE FROM news_intel_fingerprint WHERE created_at < ?", (cutoff_str,))
        c.execute(
            "INSERT OR IGNORE INTO news_intel_fingerprint (fingerprint, code, title, publish_time, created_at) VALUES (?, ?, ?, ?, ?)",
            (fp_hex, str(code), (title or text[:80]), str(publish_time), now_str),
        )

    run_write_tx(db_path, _insert)
    return False


def classify_news_item_risk(item: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """
    对单条带时间戳舆情进行两级风险识别（含否定词窗口排误）：
    - Tier-1: 返回 ("VETO_BUY", matched_keyword)
    - Tier-2: 返回 ("DOWNGRADE_WATCH", matched_keyword)
    - Safe:   返回 ("PASS", None)
    """
    text = f"{item.get('title', '')} {item.get('content', '')}".strip()
    if not text:
        return "PASS", None

    for kw in TIER1_VETO_KEYWORDS + [k for k in NEGATIVE_KEYWORDS if k not in TIER1_VETO_KEYWORDS]:
        if kw in text and not _has_negation_near(text, kw):
            return "VETO_BUY", kw

    for kw in TIER2_DOWNGRADE_KEYWORDS:
        if kw in text and not _has_negation_near(text, kw):
            return "DOWNGRADE_WATCH", kw

    return "PASS", None


def filter_news_stream(
    news_items: List[Dict[str, Any]],
    db_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    FR-05 舆情 24h 硬截断与负向一票否决（兼容旧双返回值接口）:
    - 门禁 1: 必须具备可解析原生时间戳，硬性截断 T_now - T_publish <= 24 小时
    - 门禁 2: Tier-1 负向关键词一票否决（含 12 字否定词窗口防误杀澄清公告）
    - 门禁 3: 官方信源优先 + 内存 & SQLite 90 天 SimHash 去重
    """
    now = datetime.now()
    ordered = sorted(news_items or [], key=lambda x: 0 if _is_official_source(x) else 1)

    valid_news: List[Dict[str, Any]] = []
    veto_stocks = set()
    seen_simhashes: List[Simhash] = []

    for item in ordered:
        pub_dt = _parse_publish_time(item.get("publish_time", ""))
        if pub_dt is None:
            continue

        if (now - pub_dt).total_seconds() > 24 * 3600:
            continue

        text = f"{item.get('title', '')} {item.get('content', '')}".strip()
        is_duplicate = False
        if text:
            item_sh = Simhash(text)
            for prev_sh in seen_simhashes:
                if (64 - item_sh.distance(prev_sh)) / 64.0 >= 0.85:
                    is_duplicate = True
                    break
            if not is_duplicate and db_path:
                is_duplicate = check_and_record_simhash_sqlite(
                    text=text,
                    code=str(item.get("code", "")),
                    source=str(item.get("source", "")),
                    db_path=db_path,
                    title=str(item.get("title", "")),
                    publish_time=str(item.get("publish_time", "")),
                )
            if not is_duplicate:
                seen_simhashes.append(item_sh)

        if not is_duplicate:
            valid_news.append(item)

        tier, _ = classify_news_item_risk(item)
        if tier == "VETO_BUY" and item.get("code"):
            veto_stocks.add(str(item.get("code")))

    return valid_news, list(veto_stocks)


def filter_tdx_skillhub_warnings(skillhub_records: List[Dict[str, Any]]) -> List[str]:
    """
    接入通达信 TDX Skillhub / TdxClaw MCP 结构化预警 (v5 FR-05):
    - 针对 tdx-earnings-warning 与 tdx-financial-quick-read 暴露的结构化结果进行排雷
    """
    veto_stocks = set()
    risk_tags = ["业绩预减", "巨额亏损", "重大差错", "立案调查", "违规担保", "退市风险", "重组失败", "变脸"]
    for record in skillhub_records or []:
        code = record.get("code", "")
        warning_type = record.get("warning_type", "")
        summary = record.get("summary", "")
        combined = f"{warning_type} {summary}"
        for tag in risk_tags:
            if tag in combined and not _has_negation_near(combined, tag):
                veto_stocks.add(code)
                break
    return list(veto_stocks)


def apply_risk_override(
    candidates: List[Dict[str, Any]],
    news_evidence: Optional[Dict[str, Any]] = None,
    tdx_warnings: Optional[List[Dict[str, Any]]] = None,
    llm_audits: Optional[Dict[str, Dict[str, Any]]] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    单向负面排雷覆盖闸口 (One-way Brake Only — 决策 4-B):
    - 只能将候选标记为 VETO_BUY (移出可买) 或 DOWNGRADE_WATCH (缓冲门槛加倍至 0.030) 或 PASS
    - 绝不提升任何股票得分或诱导买入
    - 明确区分 UNCONFIGURED / FETCH_FAILED / EMPTY / AVAILABLE，绝不把拉取失败伪装成“无利空”
    """
    ev = news_evidence or {}
    raw_status = str(ev.get("status", NewsEvidenceStatus.UNCONFIGURED.value)).upper()
    try:
        ev_status = NewsEvidenceStatus(raw_status).value
    except ValueError:
        ev_status = NewsEvidenceStatus.FETCH_FAILED.value

    ev_errors = ev.get("errors") or []
    evidence_warning = ""
    if ev_status == NewsEvidenceStatus.FETCH_FAILED.value:
        evidence_warning = f"⚠️ 舆情/公告抓取失败（未降级为无利空）: {'; '.join(str(e) for e in ev_errors[:2])}"
    elif ev_status == NewsEvidenceStatus.UNCONFIGURED.value:
        evidence_warning = "ℹ️ 本轮未配置/未拉取外部舆情证据，仅依托量化硬门禁与本地财报排雷。"
    elif ev_errors:
        evidence_warning = f"⚠️ 部分舆情信源抓取出错: {'; '.join(str(e) for e in ev_errors[:2])}"

    items = ev.get("items") or []
    valid_items, _ = filter_news_stream(items, db_path=db_path)

    veto_reasons: Dict[str, List[str]] = {}
    downgrade_reasons: Dict[str, List[str]] = {}
    risk_evidence_map: Dict[str, List[Dict[str, Any]]] = {}

    for item in valid_items:
        code = str(item.get("code", "")).split(".")[0].zfill(6) if item.get("code") else ""
        if not code:
            continue
        tier, kw = classify_news_item_risk(item)
        if tier in ("VETO_BUY", "DOWNGRADE_WATCH"):
            ev_rec = {
                "title": str(item.get("title", "") or "")[:120],
                "publish_time": str(item.get("publish_time", "") or ""),
                "source": str(item.get("source", "") or ""),
                "url": str(item.get("url", "") or ""),
                "tier": tier,
                "keyword": str(kw or ""),
            }
            risk_evidence_map.setdefault(code, []).append(ev_rec)
        if tier == "VETO_BUY":
            veto_reasons.setdefault(code, []).append(f"公告/舆情Tier-1({kw})")
        elif tier == "DOWNGRADE_WATCH":
            downgrade_reasons.setdefault(code, []).append(f"公告/舆情Tier-2({kw})")

    for vcode in filter_tdx_skillhub_warnings(tdx_warnings or []):
        c = str(vcode).split(".")[0].zfill(6)
        if c:
            veto_reasons.setdefault(c, []).append("TDX结构化财报风险预警")

    llm_meta_map: Dict[str, Dict[str, Any]] = {}
    for code_key, audit in (llm_audits or {}).items():
        c = str(code_key).split(".")[0].zfill(6)
        if not isinstance(audit, dict) or audit.get("status") != "ok":
            continue
        inv_flags = [str(f).strip() for f in (audit.get("inversion_flags") or []) if str(f).strip()]
        info_suff = str(audit.get("info_sufficiency", "SUFFICIENT") or "SUFFICIENT").upper()
        gz_note = str(audit.get("gray_zone_note", "") or "")
        llm_meta_map[c] = {
            "llm_inversion_flags": inv_flags,
            "llm_info_sufficiency": info_suff,
            "llm_gray_zone_note": gz_note,
        }
        flag_suffix = f"[{','.join(inv_flags)}]" if inv_flags else ""
        if bool(audit.get("veto_buy")) and audit.get("evidence_titles"):
            veto_reasons.setdefault(c, []).append(f"LLM只读排雷{flag_suffix}({audit.get('summary', '')[:40]})")
        elif str(audit.get("risk_level", "NONE")).upper() == "MEDIUM":
            downgrade_reasons.setdefault(c, []).append(f"LLM只读警示{flag_suffix}(MEDIUM)")

    processed: List[Dict[str, Any]] = []
    vetoed_codes: List[str] = []
    downgraded_codes: List[str] = []

    for cand in candidates:
        row = dict(cand)
        c = str(row.get("code", "")).split(".")[0].zfill(6)
        row["risk_evidence"] = risk_evidence_map.get(c, [])
        if c in llm_meta_map:
            row.update(llm_meta_map[c])
        if c in veto_reasons:
            row["risk_override"] = "VETO_BUY"
            row["risk_reason"] = "; ".join(veto_reasons[c])
            if not str(row.get("status", "")).startswith("⛔"):
                row["status"] = f"⛔ 负向排雷一票否决 ({row['risk_reason']})"
            vetoed_codes.append(c)
        elif c in downgrade_reasons:
            row["risk_override"] = "DOWNGRADE_WATCH"
            row["risk_reason"] = "; ".join(downgrade_reasons[c])
            row["required_buffer_margin"] = 0.030
            downgraded_codes.append(c)
        else:
            row["risk_override"] = "PASS"
            row["risk_reason"] = ""
        processed.append(row)

    return {
        "candidates": processed,
        "vetoed": sorted(set(vetoed_codes)),
        "downgraded": sorted(set(downgraded_codes)),
        "evidence_status": ev_status,
        "evidence_warning": evidence_warning,
    }
