"""
独立自选观察池管理模块 (storage/portfolio/watchlist.json):
- 与实盘账本 live_portfolio.json 物理隔离，不占用实盘资金与持仓槽位
- 绝不触发 -8% 硬止损、T+1 强平、eod_exit_plan.json 或账户连亏冷却计数
- 支持两种来源: MANUAL (用户手动录入自选) 与 AI_RECOMMENDED (从 AI 选股推荐加入观察)
"""

from __future__ import annotations

import datetime
import logging
import os
from typing import Any, Callable, Dict, Optional

from src.config import get_settings
from src.storage.json_storage import atomic_write_json, read_json_safe

logger = logging.getLogger(__name__)


def _normalize_code(code: Any) -> str:
    s = str(code or "").strip().split(".")[0]
    return s.zfill(6) if s.isdigit() else s


def resolve_watchlist_file(settings: Any = None) -> str:
    s = settings or get_settings()
    default_dir = os.path.join(s.PROJECT_ROOT, "storage", "portfolio")
    default_path = os.path.join(default_dir, "watchlist.json")
    cfg_path = getattr(s, "WATCHLIST_FILE", default_path)
    if cfg_path == default_path and s.PORTFOLIO_DIR != default_dir:
        return os.path.join(s.PORTFOLIO_DIR, "watchlist.json")
    return cfg_path


def _calc_change_pct(watch_price: float, current_price: float) -> float:
    if watch_price > 0 and current_price > 0:
        return round(((current_price - watch_price) / watch_price) * 100.0, 2)
    return 0.0


def load_watchlist(settings: Any = None, file_path: Optional[str] = None) -> Dict[str, Any]:
    path = file_path or resolve_watchlist_file(settings)
    raw = read_json_safe(path, None)
    if not isinstance(raw, dict):
        return {"updated_at": "", "items": {}}
    items = raw.get("items")
    if not isinstance(items, dict):
        items = {}
    return {
        "updated_at": str(raw.get("updated_at") or ""),
        "items": items,
    }


def save_watchlist(
    data: Dict[str, Any],
    settings: Any = None,
    file_path: Optional[str] = None,
) -> str:
    path = file_path or resolve_watchlist_file(settings)
    items = data.get("items") if isinstance(data, dict) else {}
    if not isinstance(items, dict):
        items = {}
    payload = {
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "items": items,
    }
    atomic_write_json(path, payload)
    return path


def upsert_watchlist_item(
    code: str,
    *,
    name: str = "",
    industry: str = "",
    source: str = "MANUAL",
    watch_price: Optional[float] = None,
    current_price: Optional[float] = None,
    added_date: Optional[str] = None,
    note: str = "",
    ai_score: Optional[float] = None,
    ai_rank: Optional[int] = None,
    settings: Any = None,
    file_path: Optional[str] = None,
) -> Dict[str, Any]:
    clean_code = _normalize_code(code)
    if not clean_code:
        raise ValueError("观察股票代码不能为空")

    norm_source = str(source or "MANUAL").strip().upper()
    if norm_source not in ("MANUAL", "AI_RECOMMENDED"):
        norm_source = "MANUAL"

    data = load_watchlist(settings=settings, file_path=file_path)
    items = data["items"]
    existing = items.get(clean_code) if isinstance(items.get(clean_code), dict) else {}
    today_str = datetime.date.today().strftime("%Y-%m-%d")
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    eff_added_date = str(added_date or existing.get("added_date") or today_str)

    if watch_price is not None and float(watch_price) > 0:
        eff_watch_price = round(float(watch_price), 4)
    elif existing.get("watch_price") is not None and float(existing.get("watch_price") or 0.0) > 0:
        eff_watch_price = round(float(existing["watch_price"]), 4)
    elif current_price is not None and float(current_price) > 0:
        eff_watch_price = round(float(current_price), 4)
    else:
        eff_watch_price = 0.0

    if current_price is not None and float(current_price) > 0:
        eff_curr_price = round(float(current_price), 4)
    elif existing.get("current_price") is not None and float(existing.get("current_price") or 0.0) > 0:
        eff_curr_price = round(float(existing["current_price"]), 4)
    else:
        eff_curr_price = eff_watch_price

    eff_name = str(name or "").strip() or str(existing.get("name") or clean_code)
    eff_ind = str(industry or "").strip() or str(existing.get("industry") or "其他")
    eff_note = str(note).strip() if note else str(existing.get("note") or "")
    eff_score = ai_score if ai_score is not None else existing.get("ai_score")
    eff_rank = ai_rank if ai_rank is not None else existing.get("ai_rank")

    item: Dict[str, Any] = {
        "code": clean_code,
        "name": eff_name,
        "industry": eff_ind,
        "source": norm_source if not existing else (existing.get("source") or norm_source),
        "added_date": eff_added_date,
        "watch_price": eff_watch_price,
        "current_price": eff_curr_price,
        "change_pct": _calc_change_pct(eff_watch_price, eff_curr_price),
        "note": eff_note,
        "ai_score": round(float(eff_score), 4) if eff_score is not None else None,
        "ai_rank": int(eff_rank) if eff_rank is not None else None,
        "quote_source": str(existing.get("quote_source") or ""),
        "price_updated_at": str(existing.get("price_updated_at") or ""),
        "latest_risk_override": str(existing.get("latest_risk_override") or ""),
        "latest_risk_summary": str(existing.get("latest_risk_summary") or ""),
        "risk_updated_at": str(existing.get("risk_updated_at") or ""),
        "updated_at": now_str,
    }
    if source and not existing:
        item["source"] = norm_source
    elif source == "AI_RECOMMENDED" and existing.get("source") != "MANUAL":
        item["source"] = "AI_RECOMMENDED"

    items[clean_code] = item
    save_watchlist(data, settings=settings, file_path=file_path)
    return item


def remove_watchlist_item(
    code: str,
    settings: Any = None,
    file_path: Optional[str] = None,
) -> bool:
    clean_code = _normalize_code(code)
    data = load_watchlist(settings=settings, file_path=file_path)
    items = data["items"]
    if clean_code not in items:
        return False
    del items[clean_code]
    save_watchlist(data, settings=settings, file_path=file_path)
    return True


def refresh_watchlist_prices(
    settings: Any = None,
    file_path: Optional[str] = None,
    timeout: float = 4.0,
    quote_fetcher: Optional[Callable[..., Dict[str, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    data = load_watchlist(settings=settings, file_path=file_path)
    items = data["items"]
    if not items:
        return {"updated": 0, "failed": 0, "errors": [], "items": items}

    codes = list(items.keys())
    fetcher = quote_fetcher
    if fetcher is None:
        from src.scheduler.daemon import _fetch_auction_open_quotes
        fetcher = _fetch_auction_open_quotes

    errors = []
    quotes: Dict[str, Dict[str, Any]] = {}
    try:
        quotes = fetcher(codes, timeout=timeout) or {}
    except Exception as exc:
        err_msg = f"观察池行情刷新失败: {exc}"
        logger.warning(f"[观察池] {err_msg}")
        errors.append(err_msg)
        return {"updated": 0, "failed": len(codes), "errors": errors, "items": items}

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    updated = 0
    failed = 0
    for c in codes:
        q = quotes.get(c) or quotes.get(_normalize_code(c)) or {}
        live_p = float(q.get("price") or q.get("open") or 0.0)
        if live_p <= 0:
            failed += 1
            continue
        it = items[c]
        live_p = round(live_p, 4)
        wp = float(it.get("watch_price") or 0.0)
        if wp <= 0:
            wp = live_p
            it["watch_price"] = wp
        it["current_price"] = live_p
        it["change_pct"] = _calc_change_pct(wp, live_p)
        it["quote_source"] = str(q.get("source") or "LIVE")
        it["price_updated_at"] = now_str
        it["updated_at"] = now_str
        updated += 1

    if updated > 0:
        save_watchlist(data, settings=settings, file_path=file_path)
    return {"updated": updated, "failed": failed, "errors": errors, "items": items}


def update_watchlist_risk_notes(
    risk_by_code: Dict[str, Dict[str, Any]],
    settings: Any = None,
    file_path: Optional[str] = None,
) -> int:
    """
    仅回填观察池的只读舆情标记，绝不修改实盘账本或 eod_exit_plan.json。
    """
    if not risk_by_code:
        return 0
    data = load_watchlist(settings=settings, file_path=file_path)
    items = data["items"]
    if not items:
        return 0

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    touched = 0
    for raw_code, r_info in risk_by_code.items():
        c = _normalize_code(raw_code)
        if c not in items or not isinstance(r_info, dict):
            continue
        ov = str(r_info.get("risk_override") or "PASS").upper()
        reason = str(r_info.get("risk_reason") or "").strip()
        if not reason:
            reason = "24h无负向公告" if ov == "PASS" else ov
        items[c]["latest_risk_override"] = ov
        items[c]["latest_risk_summary"] = reason[:160]
        items[c]["risk_updated_at"] = now_str
        items[c]["updated_at"] = now_str
        touched += 1

    if touched > 0:
        save_watchlist(data, settings=settings, file_path=file_path)
    return touched


def update_watchlist_ratings(
    rating_by_code: Dict[str, Dict[str, Any]],
    *,
    alerted_codes: Optional[set] = None,
    alert_date: Optional[str] = None,
    settings: Any = None,
    file_path: Optional[str] = None,
) -> int:
    """
    原子写回观察池 A~D 评级与狙击买点字段，绝不触碰实盘账本或 eod_exit_plan.json。
    """
    if not rating_by_code:
        return 0
    data = load_watchlist(settings=settings, file_path=file_path)
    items = data["items"]
    if not items:
        return 0

    alerted_norm = {_normalize_code(c) for c in (alerted_codes or set())}
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    touched = 0
    for raw_code, r in rating_by_code.items():
        c = _normalize_code(raw_code)
        if c not in items or not isinstance(r, dict):
            continue
        it = items[c]
        prev_grade = str(it.get("grade") or "")
        it["prev_grade"] = prev_grade
        it["grade"] = str(r.get("grade") or "")
        it["grade_badge"] = str(r.get("grade_badge") or "")
        it["model_rank"] = r.get("model_rank")
        it["model_total"] = r.get("model_total")
        it["model_rank_pct"] = r.get("model_rank_pct")
        it["admitted_rank"] = r.get("admitted_rank")
        it["admitted_total"] = r.get("admitted_total")
        it["admitted_rank_pct"] = r.get("admitted_rank_pct")
        it["model_score"] = r.get("model_score")
        it["midterm_score"] = r.get("midterm_score")
        it["score_breakdown"] = dict(r.get("score_breakdown") or {})
        it["ideal_buy"] = r.get("ideal_buy")
        it["secondary_buy"] = r.get("secondary_buy")
        it["stop_loss"] = r.get("stop_loss")
        it["take_profit"] = r.get("take_profit")
        it["rr_ratio"] = r.get("rr_ratio")
        it["bias_ma5_pct"] = r.get("bias_ma5_pct")
        it["ma20"] = r.get("ma20")
        it["cmf20"] = r.get("cmf20")
        it["concentration_90"] = r.get("concentration_90")
        it["chip_warning"] = str(r.get("chip_warning") or "")
        it["strategy_tags"] = str(r.get("strategy_tags") or "-")
        it["price_cap_hint"] = str(r.get("price_cap_hint") or "")
        it["gate_summary"] = str(r.get("gate_summary") or "")
        it["grade_reasons"] = list(r.get("grade_reasons") or [])
        it["advice"] = str(r.get("advice") or "")
        it["rated_at"] = str(r.get("rated_at") or now_str)
        if c in alerted_norm and alert_date:
            it["last_alerted_date"] = str(alert_date)
        it["updated_at"] = now_str
        touched += 1

    if touched > 0:
        save_watchlist(data, settings=settings, file_path=file_path)
    return touched


def update_watchlist_intraday_states(
    state_by_code: Dict[str, Dict[str, Any]],
    *,
    settings: Any = None,
    file_path: Optional[str] = None,
) -> int:
    """
    原子写回观察池盘中狙击状态机字段（仅观察池，绝不触碰实盘账本/冷却锁/强平计划）。
    """
    if not state_by_code:
        return 0
    data = load_watchlist(settings=settings, file_path=file_path)
    items = data["items"]
    if not items:
        return 0

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    allowed_fields = (
        "intraday_sniper_date",
        "intraday_sniper_state",
        "intraday_sniper_trigger_price",
        "intraday_sniper_triggered_at",
        "intraday_sniper_invalidated_at",
        "intraday_sniper_reason",
        "last_close",
        "day_change_pct",
    )
    touched = 0
    for raw_code, st_info in state_by_code.items():
        c = _normalize_code(raw_code)
        if c not in items or not isinstance(st_info, dict):
            continue
        it = items[c]
        for k in allowed_fields:
            if k in st_info:
                it[k] = st_info[k]
        it["updated_at"] = now_str
        touched += 1

    if touched > 0:
        save_watchlist(data, settings=settings, file_path=file_path)
    return touched
