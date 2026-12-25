"""
止损/高危离场单标的冷静期锁 (借鉴 Freqtrade PairLocks / CooldownPeriod)：
- 仅在周频选股买入端拦截近期止损或高危离场的标的，防止刚割肉下周一又买回反复磨损
- 严守红线：冷静期锁只拦截新开仓，绝不阻塞任何止损或卖出指令
- 原子持久化于 storage/portfolio/cooldown_locks.json，零重型依赖
"""

from __future__ import annotations

import datetime
import os
from typing import Any, Dict, Optional

from src.config import get_settings
from src.storage.json_storage import atomic_write_json, read_json_safe
from src.utils import market_time


def _clean_code(code: str) -> str:
    return str(code or "").split(".")[0].strip().zfill(6)


def _add_trading_days(start_date: datetime.date, trading_days: int) -> datetime.date:
    """向后顺延 N 个 A 股交易日（用于冷静期解锁日计算）。"""
    cur = start_date
    remaining = max(0, int(trading_days))
    guard = 0
    while remaining > 0 and guard < 120:
        cur += datetime.timedelta(days=1)
        guard += 1
        if market_time.is_trading_day(cur):
            remaining -= 1
    return cur


def _resolve_lock_file(lock_file: Optional[str] = None) -> str:
    if lock_file:
        return lock_file
    settings = get_settings()
    return getattr(settings, "COOLDOWN_LOCKS_FILE", os.path.join(settings.PORTFOLIO_DIR, "cooldown_locks.json"))


def record_symbol_cooldown(
    code: str,
    reason: str = "STOP_LOSS",
    *,
    cooldown_days: Optional[int] = None,
    trade_date: Optional[str] = None,
    lock_file: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    记录某标的进入冷静期禁买锁。
    cooldown_days <= 0 时不写入。
    """
    settings = get_settings()
    days = int(cooldown_days if cooldown_days is not None else getattr(settings, "STOP_LOSS_COOLDOWN_DAYS", 5))
    if days <= 0:
        return None

    clean = _clean_code(code)
    if not clean or clean == "000000":
        return None

    base_date = (
        datetime.date.fromisoformat(trade_date)
        if trade_date
        else datetime.date.today()
    )
    unlock_date = _add_trading_days(base_date, days)
    unlock_str = unlock_date.strftime("%Y-%m-%d")

    target_file = _resolve_lock_file(lock_file)
    data = read_json_safe(target_file, {}) or {}
    if not isinstance(data, dict):
        data = {}
    locks = data.get("locks", {})
    if not isinstance(locks, dict):
        locks = {}

    existing = locks.get(clean)
    if isinstance(existing, dict) and str(existing.get("unlock_date", "")) > unlock_str:
        unlock_str = str(existing["unlock_date"])

    entry = {
        "code": clean,
        "reason": str(reason or "STOP_LOSS"),
        "locked_on": base_date.strftime("%Y-%m-%d"),
        "unlock_date": unlock_str,
        "cooldown_days": days,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    locks[clean] = entry
    data["locks"] = locks
    data["updated_at"] = entry["updated_at"]
    atomic_write_json(target_file, data)
    return entry


def _subtract_trading_days(ref_date: datetime.date, trading_days: int) -> datetime.date:
    """向前倒推 N 个 A 股交易日（用于账户级连亏护栏回看窗计算）。"""
    cur = ref_date
    remaining = max(0, int(trading_days))
    guard = 0
    while remaining > 0 and guard < 180:
        cur -= datetime.timedelta(days=1)
        guard += 1
        if market_time.is_trading_day(cur):
            remaining -= 1
    return cur


def record_account_loss_exit(
    code: str,
    reason: str = "STOP_LOSS",
    *,
    pnl_pct: Optional[float] = None,
    trade_date: Optional[str] = None,
    lock_file: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    记录一次账户级亏损离场事件（用于 B2 StoplossGuard：近 15 交易日亏损离场 >= 2 次则暂停新开仓）。
    注意：保本止损（pnl_pct >= 0）不算亏损离场，不触发连亏刹车。
    """
    if pnl_pct is not None and float(pnl_pct) >= 0.0:
        return None
    clean = _clean_code(code)
    if not clean or clean == "000000":
        return None

    date_str = trade_date or datetime.date.today().strftime("%Y-%m-%d")
    target_file = _resolve_lock_file(lock_file)
    data = read_json_safe(target_file, {}) or {}
    if not isinstance(data, dict):
        data = {}
    events = data.get("loss_exits", [])
    if not isinstance(events, list):
        events = []

    # 同日同标的去重，避免 60s 轮询重复记账
    events = [
        e for e in events
        if isinstance(e, dict) and not (str(e.get("date")) == date_str and _clean_code(e.get("code", "")) == clean)
    ]
    evt = {
        "code": clean,
        "date": date_str,
        "reason": str(reason or "STOP_LOSS"),
        "pnl_pct": round(float(pnl_pct), 4) if pnl_pct is not None else None,
        "recorded_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    events.append(evt)
    # 仅保留最近 90 天记录防文件膨胀
    cutoff = (datetime.date.fromisoformat(date_str) - datetime.timedelta(days=90)).strftime("%Y-%m-%d")
    events = [e for e in events if str(e.get("date", "")) >= cutoff]

    data["loss_exits"] = events
    data["updated_at"] = evt["recorded_at"]
    atomic_write_json(target_file, data)
    return evt


def check_account_stoploss_guard(
    as_of_date: Optional[str] = None,
    *,
    window_days: Optional[int] = None,
    limit: Optional[int] = None,
    lock_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    账户级连亏冷却护栏 (借鉴 Freqtrade StoplossGuard):
    - 近 window_days (默认 15) 个交易日内亏损离场 >= limit (默认 2) 次 -> 触发暂停新开仓
    - 严守红线：仅拦截新开仓，绝不阻塞任何止损或卖出操作
    """
    settings = get_settings()
    win_d = int(window_days if window_days is not None else getattr(settings, "ACCOUNT_STOPLOSS_GUARD_WINDOW_DAYS", 15))
    lim = int(limit if limit is not None else getattr(settings, "ACCOUNT_STOPLOSS_GUARD_LIMIT", 2))
    if lim <= 0:
        return {"triggered": False, "loss_count": 0, "window_days": win_d, "limit": lim, "recent_exits": [], "reason": ""}

    ref_date = datetime.date.fromisoformat(as_of_date) if as_of_date else datetime.date.today()
    ref_str = ref_date.strftime("%Y-%m-%d")
    start_str = _subtract_trading_days(ref_date, win_d).strftime("%Y-%m-%d")

    target_file = _resolve_lock_file(lock_file)
    if not os.path.exists(target_file):
        return {"triggered": False, "loss_count": 0, "window_days": win_d, "limit": lim, "recent_exits": [], "reason": ""}

    data = read_json_safe(target_file, {}) or {}
    events = data.get("loss_exits", []) if isinstance(data, dict) else []
    recent = [
        e for e in events
        if isinstance(e, dict) and start_str <= str(e.get("date", "")) <= ref_str
    ]
    triggered = len(recent) >= lim
    reason = ""
    if triggered:
        codes_str = "、".join(f"{e.get('code')}({e.get('date')})" for e in recent[-lim:])
        reason = (
            f"账户级连亏冷却护栏生效：近 {win_d} 个交易日内发生 {len(recent)} 次亏损离场 "
            f"[>={lim}次: {codes_str}]，本周暂停新开仓防守（不影响在手持仓止损与卖出）。"
        )
    return {
        "triggered": triggered,
        "loss_count": len(recent),
        "window_days": win_d,
        "limit": lim,
        "recent_exits": recent,
        "reason": reason,
    }


def get_active_cooldown_codes(
    as_of_date: Optional[str] = None,
    *,
    lock_file: Optional[str] = None,
    prune_expired: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """返回截至 as_of_date 仍在生效中的冷静期锁定标的字典（unlock_date > as_of_date 视为锁定中）。"""
    ref_str = as_of_date or datetime.date.today().strftime("%Y-%m-%d")
    target_file = _resolve_lock_file(lock_file)
    if not os.path.exists(target_file):
        return {}

    data = read_json_safe(target_file, {}) or {}
    locks = data.get("locks", {}) if isinstance(data, dict) else {}
    if not isinstance(locks, dict):
        return {}

    active: Dict[str, Dict[str, Any]] = {}
    expired_found = False
    for raw_code, info in locks.items():
        if not isinstance(info, dict):
            expired_found = True
            continue
        unlock_str = str(info.get("unlock_date", "") or "")
        if unlock_str and unlock_str > ref_str:
            active[_clean_code(raw_code)] = info
        else:
            expired_found = True

    if prune_expired and expired_found:
        data["locks"] = active
        data["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(target_file, data)
    return active


def is_symbol_in_cooldown(
    code: str,
    as_of_date: Optional[str] = None,
    *,
    lock_file: Optional[str] = None,
) -> bool:
    return _clean_code(code) in get_active_cooldown_codes(as_of_date=as_of_date, lock_file=lock_file, prune_expired=False)
