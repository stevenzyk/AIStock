"""
全链路舆情公告与风控研判透明审计模块 (storage/portfolio/intelligence_audit.json):
- 解决“系统在看哪些新闻/公告、为什么放行/豁免/降级/否决”的黑盒痛点
- 保留近 7 天、最多 30 次审计批次（轻量滚动 JSON，严控云端内存与磁盘占用）
- 仅记录客观证据与规则/LLM判定依据，绝不改变实盘交易逻辑
"""

from __future__ import annotations

import datetime
import os
from typing import Any, Dict, List, Optional

from src.config import get_settings
from src.risk.sentiment import (
    NEGATIVE_KEYWORDS,
    TIER1_VETO_KEYWORDS,
    TIER2_DOWNGRADE_KEYWORDS,
    _has_negation_near,
    _parse_publish_time,
)
from src.storage.json_storage import atomic_write_json, read_json_safe

_TIER1_ALL = list(dict.fromkeys(list(TIER1_VETO_KEYWORDS) + list(NEGATIVE_KEYWORDS)))


def _normalize_code(code: Any) -> str:
    s = str(code or "").strip().split(".")[0]
    return s.zfill(6) if s.isdigit() else s


def resolve_intelligence_audit_file(settings: Any = None) -> str:
    s = settings or get_settings()
    default_dir = os.path.join(s.PROJECT_ROOT, "storage", "portfolio")
    default_path = os.path.join(default_dir, "intelligence_audit.json")
    cfg_path = getattr(s, "INTELLIGENCE_AUDIT_FILE", default_path)
    if cfg_path == default_path and s.PORTFOLIO_DIR != default_dir:
        return os.path.join(s.PORTFOLIO_DIR, "intelligence_audit.json")
    return cfg_path


def evaluate_news_item_audit_detail(
    item: Dict[str, Any],
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """
    对单条公告/快讯给出透明五态判定:
    - VETO_BUY:        24h内命中Tier-1负向关键词且无否定澄清词
    - DOWNGRADE_WATCH: 24h内命中Tier-2负向关键词且无否定澄清词
    - NEGATION_EXEMPT: 24h内虽含负向关键词，但前后12字含澄清/否定词而豁免
    - STALE_SKIPPED:   发布时间缺失或超过24小时窗口，未纳入风控一票否决
    - PASS:            24h内未命中任何负向关键词，正常放行
    """
    ref_now = now_dt or datetime.datetime.now()
    title = str(item.get("title", "") or "").strip()
    content = str(item.get("content", "") or "").strip()
    text = f"{title} {content}".strip()
    pub_raw = str(item.get("publish_time", "") or "").strip()
    pub_dt = _parse_publish_time(pub_raw)

    age_hours: Optional[float] = None
    in_24h = False
    if pub_dt is not None:
        age_sec = (ref_now - pub_dt).total_seconds()
        age_hours = round(age_sec / 3600.0, 1)
        in_24h = age_sec <= 24 * 3600

    # 识别所有命中词（含被否定词豁免的关键词，以便透明解释）
    t1_active: Optional[str] = None
    t2_active: Optional[str] = None
    exempt_kw: Optional[str] = None
    exempt_tier: Optional[str] = None

    for kw in _TIER1_ALL:
        if kw in text:
            if _has_negation_near(text, kw):
                if exempt_kw is None:
                    exempt_kw = kw
                    exempt_tier = "Tier-1"
            else:
                t1_active = kw
                break

    if t1_active is None:
        for kw in TIER2_DOWNGRADE_KEYWORDS:
            if kw in text:
                if _has_negation_near(text, kw):
                    if exempt_kw is None:
                        exempt_kw = kw
                        exempt_tier = "Tier-2"
                else:
                    t2_active = kw
                    break

    if not in_24h:
        if pub_dt is None:
            reason = "发布时间缺失或无法解析，未纳入 24h 硬截断判定"
        else:
            reason = f"发布于 {age_hours:.1f} 小时前 (> 24h 窗口)，仅展示不触发风控拦截"
        if t1_active:
            reason += f"（历史文本含 {t1_active}）"
        elif t2_active:
            reason += f"（历史文本含 {t2_active}）"
        return {
            "in_24h": False,
            "age_hours": age_hours,
            "verdict": "STALE_SKIPPED",
            "verdict_label": "⏭️ 超24h跳过",
            "matched_keyword": t1_active or t2_active or exempt_kw or "",
            "reason": reason,
        }

    if t1_active:
        return {
            "in_24h": True,
            "age_hours": age_hours,
            "verdict": "VETO_BUY",
            "verdict_label": "🔴 一票否决",
            "matched_keyword": t1_active,
            "reason": f"24h内命中 Tier-1 重大负向词「{t1_active}」且前后12字无澄清/否定词",
        }

    if t2_active:
        return {
            "in_24h": True,
            "age_hours": age_hours,
            "verdict": "DOWNGRADE_WATCH",
            "verdict_label": "🟡 警示降级",
            "matched_keyword": t2_active,
            "reason": f"24h内命中 Tier-2 警示词「{t2_active}」（候选需更高缓冲边际，持仓转观察）",
        }

    if exempt_kw:
        return {
            "in_24h": True,
            "age_hours": age_hours,
            "verdict": "NEGATION_EXEMPT",
            "verdict_label": "⚪ 澄清豁免",
            "matched_keyword": exempt_kw,
            "reason": f"含{exempt_tier}词「{exempt_kw}」，但前后12字出现否定/澄清词，判定非实质利空并豁免",
        }

    return {
        "in_24h": True,
        "age_hours": age_hours,
        "verdict": "PASS",
        "verdict_label": "🟢 正常放行",
        "matched_keyword": "",
        "reason": "24h内未命中任何 Tier-1 / Tier-2 负向关键词",
    }


def _dedup_raw_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        key = (
            _normalize_code(it.get("code", "")),
            str(it.get("title", "") or "").strip()[:120],
            str(it.get("publish_time", "") or "").strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def build_intelligence_audit_run(
    *,
    run_type: str,
    target_stocks: List[Dict[str, str]],
    news_evidence: Optional[Dict[str, Any]] = None,
    override_res: Optional[Dict[str, Any]] = None,
    llm_audits: Optional[Dict[str, Dict[str, Any]]] = None,
    stock_roles: Optional[Dict[str, str]] = None,
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    ref_now = now_dt or datetime.datetime.now()
    ts_str = ref_now.strftime("%Y-%m-%d %H:%M:%S")
    date_str = ref_now.strftime("%Y-%m-%d")
    ev = news_evidence or {}
    roles = {_normalize_code(k): str(v) for k, v in (stock_roles or {}).items()}
    llm_map = {_normalize_code(k): v for k, v in (llm_audits or {}).items() if isinstance(v, dict)}

    name_map: Dict[str, str] = {}
    unique_targets: List[Dict[str, str]] = []
    seen_targets = set()
    for s in target_stocks or []:
        c = _normalize_code(s.get("code", ""))
        if not c:
            continue
        nm = str(s.get("name") or c).strip()
        name_map[c] = nm
        if c not in seen_targets:
            seen_targets.add(c)
            unique_targets.append({"code": c, "name": nm})

    cand_risk_map: Dict[str, Dict[str, Any]] = {}
    if isinstance(override_res, dict):
        for r in override_res.get("candidates") or []:
            if isinstance(r, dict) and r.get("code"):
                cand_risk_map[_normalize_code(r["code"])] = r

    deduped_items = _dedup_raw_items(ev.get("items") or [])
    audited_items: List[Dict[str, Any]] = []
    items_count_by_code: Dict[str, int] = {}
    in_24h_count = 0
    veto_count = 0
    downgrade_count = 0
    exempt_count = 0
    stale_count = 0

    for it in deduped_items:
        code = _normalize_code(it.get("code", ""))
        if code:
            items_count_by_code[code] = items_count_by_code.get(code, 0) + 1
        detail = evaluate_news_item_audit_detail(it, now_dt=ref_now)
        v = detail["verdict"]
        if detail["in_24h"]:
            in_24h_count += 1
        if v == "VETO_BUY":
            veto_count += 1
        elif v == "DOWNGRADE_WATCH":
            downgrade_count += 1
        elif v == "NEGATION_EXEMPT":
            exempt_count += 1
        elif v == "STALE_SKIPPED":
            stale_count += 1

        audited_items.append({
            "code": code,
            "name": name_map.get(code) or str(it.get("sec_name") or code),
            "role": roles.get(code, "AI候选"),
            "title": str(it.get("title", "") or "")[:160],
            "publish_time": str(it.get("publish_time", "") or ""),
            "source": str(it.get("source", "") or ""),
            "url": str(it.get("url", "") or ""),
            **detail,
        })

    # 排序：高危/警示/豁免/24h内放行优先，时间倒序
    priority = {
        "VETO_BUY": 0,
        "DOWNGRADE_WATCH": 1,
        "NEGATION_EXEMPT": 2,
        "PASS": 3,
        "STALE_SKIPPED": 4,
    }
    audited_items.sort(key=lambda x: (priority.get(x["verdict"], 9), "" if x["publish_time"] else "z", x["publish_time"]), reverse=False)
    # 同一优先级内按时间降序
    audited_items.sort(key=lambda x: x["publish_time"], reverse=True)
    audited_items.sort(key=lambda x: priority.get(x["verdict"], 9))

    stock_summaries: List[Dict[str, Any]] = []
    for t in unique_targets:
        c = t["code"]
        c_risk = cand_risk_map.get(c, {})
        c_llm = llm_map.get(c)
        c_items = [x for x in audited_items if x["code"] == c]
        ov = str(c_risk.get("risk_override") or "").upper()
        reason = str(c_risk.get("risk_reason") or "").strip()
        if not ov:
            if any(x["verdict"] == "VETO_BUY" for x in c_items):
                ov = "VETO_BUY"
                reason = "；".join(dict.fromkeys(x["matched_keyword"] for x in c_items if x["verdict"] == "VETO_BUY"))
            elif any(x["verdict"] == "DOWNGRADE_WATCH" for x in c_items):
                ov = "DOWNGRADE_WATCH"
                reason = "；".join(dict.fromkeys(x["matched_keyword"] for x in c_items if x["verdict"] == "DOWNGRADE_WATCH"))
            else:
                ov = "PASS"
        if not reason:
            if not c_items:
                reason = "未抓到相关公告或快讯"
            elif ov == "PASS":
                reason = "24h内无未澄清负向公告/快讯"

        stock_summaries.append({
            "code": c,
            "name": t["name"],
            "role": roles.get(c, "AI候选"),
            "risk_override": ov,
            "risk_reason": reason,
            "scanned_count": items_count_by_code.get(c, 0),
            "in_24h_count": sum(1 for x in c_items if x["in_24h"]),
            "llm_audit": (
                {
                    "status": c_llm.get("status"),
                    "risk_level": c_llm.get("risk_level"),
                    "veto_buy": bool(c_llm.get("veto_buy")),
                    "inversion_flags": list(c_llm.get("inversion_flags") or []),
                    "info_sufficiency": str(c_llm.get("info_sufficiency") or ""),
                    "gray_zone_note": str(c_llm.get("gray_zone_note") or ""),
                    "summary": str(c_llm.get("summary") or ""),
                    "evidence_titles": list(c_llm.get("evidence_titles") or []),
                }
                if c_llm
                else None
            ),
        })

    audited_flashes: List[Dict[str, Any]] = []
    for fl in (ev.get("market_flashes") or [])[:30]:
        if not isinstance(fl, dict):
            continue
        f_detail = evaluate_news_item_audit_detail(fl, now_dt=ref_now)
        audited_flashes.append({
            "title": str(fl.get("title", "") or "")[:160],
            "publish_time": str(fl.get("publish_time", "") or ""),
            "source": str(fl.get("source", "eastmoney.com") or "eastmoney.com"),
            "url": str(fl.get("url", "") or ""),
            "matched_codes": list(fl.get("matched_codes") or []),
            "verdict": f_detail["verdict"],
            "verdict_label": f_detail["verdict_label"],
            "matched_keyword": f_detail["matched_keyword"],
            "reason": f_detail["reason"],
        })

    settings = get_settings()
    llm_enabled = bool(getattr(settings, "LLM_RISK_AUDIT_ENABLED", False))
    run_id = f"{run_type}_{ref_now.strftime('%Y%m%d_%H%M%S')}"

    return {
        "run_id": run_id,
        "run_type": str(run_type),
        "timestamp": ts_str,
        "date": date_str,
        "evidence_status": str(ev.get("status") or "EMPTY"),
        "sources_used": list(ev.get("sources_used") or []),
        "errors": [str(e) for e in (ev.get("errors") or [])[:10]],
        "evidence_warning": str((override_res or {}).get("evidence_warning") or ""),
        "stats": {
            "target_count": len(unique_targets),
            "scanned_items_count": len(audited_items),
            "in_24h_count": in_24h_count,
            "veto_count": veto_count,
            "downgrade_count": downgrade_count,
            "exempt_count": exempt_count,
            "stale_count": stale_count,
            "market_flash_count": len(audited_flashes),
            "llm_enabled": llm_enabled,
            "llm_audited_count": sum(1 for v in llm_map.values() if v.get("status") == "ok"),
        },
        "stock_summaries": stock_summaries,
        "items": audited_items[:200],
        "market_flashes": audited_flashes,
    }


def load_intelligence_audit(
    settings: Any = None,
    file_path: Optional[str] = None,
) -> Dict[str, Any]:
    path = file_path or resolve_intelligence_audit_file(settings)
    raw = read_json_safe(path, None)
    if not isinstance(raw, dict):
        return {"updated_at": "", "runs": []}
    runs = raw.get("runs")
    if not isinstance(runs, list):
        runs = []
    return {
        "updated_at": str(raw.get("updated_at") or ""),
        "runs": runs,
    }


def record_intelligence_audit_run(
    *,
    run_type: str,
    target_stocks: List[Dict[str, str]],
    news_evidence: Optional[Dict[str, Any]] = None,
    override_res: Optional[Dict[str, Any]] = None,
    llm_audits: Optional[Dict[str, Dict[str, Any]]] = None,
    stock_roles: Optional[Dict[str, str]] = None,
    settings: Any = None,
    file_path: Optional[str] = None,
    max_runs: int = 30,
    retention_days: int = 7,
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    ref_now = now_dt or datetime.datetime.now()
    run_entry = build_intelligence_audit_run(
        run_type=run_type,
        target_stocks=target_stocks,
        news_evidence=news_evidence,
        override_res=override_res,
        llm_audits=llm_audits,
        stock_roles=stock_roles,
        now_dt=ref_now,
    )

    store = load_intelligence_audit(settings=settings, file_path=file_path)
    cutoff_str = (ref_now - datetime.timedelta(days=retention_days)).strftime("%Y-%m-%d %H:%M:%S")
    kept = [
        r for r in store["runs"]
        if isinstance(r, dict) and str(r.get("timestamp") or "") >= cutoff_str
    ]
    new_runs = [run_entry] + kept
    new_runs = new_runs[:max(1, int(max_runs))]

    path = file_path or resolve_intelligence_audit_file(settings)
    atomic_write_json(path, {
        "updated_at": ref_now.strftime("%Y-%m-%d %H:%M:%S"),
        "runs": new_runs,
    })
    return run_entry
