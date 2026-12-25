"""
周中空槽位补建仓 (Mid-Week Fill-in) 与大盘灯态历史状态机：
- 保留原有周一全量轮动（老仓仅周一评估换仓），仅在周二~周五存在空槽位且行情转暖确认后补建仓；
- 内置 Option A 防“一日游假反弹”过滤：
  * 从 RED 翻出后，需连续 MIDWEEK_FILLIN_CONFIRM_DAYS (默认 2) 个交易日非红灯，
    或单日 GREEN 且综合分 >= MIDWEEK_FILLIN_STRONG_SCORE (默认 65.0) 才触发次日补位；
- 严守 5 万元小资金免 5 平衡线 (MIDWEEK_FILLIN_MIN_CASH，默认 20,000 元) 与账户连亏冷却护栏。
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, List, Optional

from src.config import get_settings
from src.storage.json_storage import atomic_write_json, read_json_safe
from src.utils.market_time import get_next_trading_day, is_first_trading_day_of_week


def update_market_light_history(
    date_str: str,
    light: str,
    score: float,
    history_file: str,
    max_entries: int = 30,
) -> List[Dict[str, Any]]:
    """按日期去重 upsert 大盘灯态历史记录，升序保留近 max_entries 条并原子落盘。"""
    existing = read_json_safe(history_file, [])
    records_by_date: Dict[str, Dict[str, Any]] = {}
    if isinstance(existing, list):
        for item in existing:
            if not isinstance(item, dict):
                continue
            d_key = str(item.get("date") or "").strip()
            if not d_key:
                continue
            records_by_date[d_key] = {
                "date": d_key,
                "light": str(item.get("light") or "UNKNOWN").upper(),
                "score": round(float(item.get("score", 0.0) or 0.0), 2),
            }

    target_date = str(date_str).strip()
    if target_date:
        records_by_date[target_date] = {
            "date": target_date,
            "light": str(light or "UNKNOWN").upper(),
            "score": round(float(score), 2),
        }

    ordered = [records_by_date[k] for k in sorted(records_by_date.keys())]
    if max_entries > 0 and len(ordered) > max_entries:
        ordered = ordered[-max_entries:]

    atomic_write_json(history_file, ordered)
    return ordered


def _infer_defaults_from_light(
    cur_light: str,
    default_target_positions: int,
) -> tuple[int, float, float]:
    if cur_light == "RED":
        return 0, 0.0, 20.0
    if cur_light == "YELLOW":
        return 1, 0.5, 50.0
    return default_target_positions, 1.0, 70.0


def evaluate_midweek_fillin_trigger(
    *,
    signal_date: str,
    cb_status: Dict[str, Any],
    positions: Dict[str, Any],
    cash: float,
    light_history: Optional[List[Dict[str, Any]]] = None,
    account_guard: Optional[Dict[str, Any]] = None,
    enabled: Optional[bool] = None,
    confirm_days: Optional[int] = None,
    strong_score: Optional[float] = None,
    min_cash: Optional[float] = None,
    default_target_positions: Optional[int] = None,
) -> Dict[str, Any]:
    """
    基于盘后 18:00 最新 MarketLight 状态与在手持仓评估次日是否发起“周中空槽位补建仓”。
    """
    settings = get_settings()
    is_enabled = bool(getattr(settings, "MIDWEEK_FILLIN_ENABLED", True) if enabled is None else enabled)
    req_confirm_days = max(1, int(getattr(settings, "MIDWEEK_FILLIN_CONFIRM_DAYS", 2) if confirm_days is None else confirm_days))
    req_strong_score = float(getattr(settings, "MIDWEEK_FILLIN_STRONG_SCORE", 65.0) if strong_score is None else strong_score)
    min_cash_val = float(getattr(settings, "MIDWEEK_FILLIN_MIN_CASH", 20000.0) if min_cash is None else min_cash)
    base_target_n = int(getattr(settings, "TARGET_POSITIONS", 2) if default_target_positions is None else default_target_positions)

    ml = cb_status.get("market_light") if isinstance(cb_status.get("market_light"), dict) else {}
    cur_light = str(ml.get("light") or ("RED" if cb_status.get("freeze_buying") else "GREEN")).upper()
    def_target_n, def_max_limit, def_score = _infer_defaults_from_light(cur_light, base_target_n)

    target_n = int(ml["target_positions"]) if ml.get("target_positions") is not None else def_target_n
    if ml.get("max_position_limit") is not None:
        max_pos_limit = float(ml["max_position_limit"])
    elif cb_status.get("max_position_limit") is not None and cur_light != "RED":
        max_pos_limit = float(cb_status["max_position_limit"])
    else:
        max_pos_limit = def_max_limit
    cur_score = float(ml["score"]) if ml.get("score") is not None else def_score
    freeze_buying = bool(cb_status.get("freeze_buying", False)) or bool(ml.get("freeze_buying", False)) or cur_light == "RED"

    sig_d = datetime.date.fromisoformat(str(signal_date).strip())
    next_td = get_next_trading_day(sig_d)
    target_trade_date = next_td.strftime("%Y-%m-%d")

    pos_dict = positions if isinstance(positions, dict) else {}
    held_mv = sum(
        float(p.get("current_price") or p.get("cost_price") or 0.0) * int(p.get("total_shares", p.get("shares", 0)))
        for p in pos_dict.values()
        if isinstance(p, dict)
    )
    avail_cash = max(0.0, float(cash))
    allowed_new_cash = round(
        min(avail_cash, max(0.0, (avail_cash + held_mv) * max_pos_limit - held_mv)),
        2,
    )
    open_slots = max(0, target_n - len(pos_dict))

    # 整理历史序列（不修改调用方列表），确保 signal_date 反映当前最新核算灯态
    hist_map: Dict[str, Dict[str, Any]] = {}
    for item in (light_history or []):
        if isinstance(item, dict) and item.get("date"):
            d_k = str(item["date"]).strip()
            hist_map[d_k] = {
                "date": d_k,
                "light": str(item.get("light") or "UNKNOWN").upper(),
                "score": float(item.get("score", 0.0) or 0.0),
            }
    hist_map[str(signal_date).strip()] = {
        "date": str(signal_date).strip(),
        "light": cur_light,
        "score": cur_score,
    }
    ordered_hist = [hist_map[k] for k in sorted(hist_map.keys())]

    consecutive_non_red = 0
    idx = len(ordered_hist) - 1
    while idx >= 0 and ordered_hist[idx]["light"] != "RED":
        consecutive_non_red += 1
        idx -= 1
    came_from_red = (idx >= 0 and ordered_hist[idx]["light"] == "RED")

    def _result(ready: bool, reason: str, budget: float = allowed_new_cash) -> Dict[str, Any]:
        return {
            "trigger_ready": bool(ready),
            "signal_date": str(signal_date),
            "target_trade_date": target_trade_date,
            "market_light": cur_light,
            "market_score": round(cur_score, 2),
            "target_positions": target_n,
            "open_slots": open_slots,
            "budget_cash": round(float(budget), 2),
            "consecutive_non_red": consecutive_non_red,
            "came_from_red": came_from_red,
            "reason": reason,
        }

    if not is_enabled:
        return _result(False, "周中补建仓开关 (MIDWEEK_FILLIN_ENABLED) 已关闭")

    if is_first_trading_day_of_week(next_td):
        return _result(False, f"下一交易日 {target_trade_date} 为本周首个交易日，交由常规周调仓执行")

    if freeze_buying or cur_light == "RED":
        return _result(False, "当前处于红灯防守/买入冻结状态，不生成周中补位计划", budget=0.0)

    if isinstance(account_guard, dict) and account_guard.get("triggered"):
        guard_msg = str(account_guard.get("reason") or "账户级连亏冷却护栏生效中")
        return _result(False, f"账户连亏冷却拦截：{guard_msg}", budget=0.0)

    if open_slots <= 0:
        return _result(False, f"当前持仓 {len(pos_dict)} 只已达 {cur_light} 灯目标上限 {target_n} 只")

    if allowed_new_cash < min_cash_val:
        return _result(
            False,
            f"允许补建仓资金 ¥{allowed_new_cash:,.2f} 低于免5底线 ¥{min_cash_val:,.2f}，跳过以防高佣金磨损",
        )

    is_strong_green = (cur_light == "GREEN" and cur_score >= req_strong_score)
    if came_from_red and consecutive_non_red < req_confirm_days and not is_strong_green:
        return _result(
            False,
            f"红灯转出防一日游确认中：已连续 {consecutive_non_red}/{req_confirm_days} 日非红灯，且当前 {cur_light} 分 {cur_score:.1f} < 强势阈值 {req_strong_score:.1f}",
        )

    if came_from_red and is_strong_green and consecutive_non_red < req_confirm_days:
        ok_reason = f"强势翻绿确认 ({cur_light} 分 {cur_score:.1f} >= {req_strong_score:.1f})，次日仅补 {open_slots} 个空槽位"
    elif came_from_red:
        ok_reason = f"红灯转出连续 {consecutive_non_red} 日非红灯站稳 ({cur_light} 分 {cur_score:.1f})，次日仅补 {open_slots} 个空槽位"
    else:
        ok_reason = f"非红灯存在 {open_slots} 个空槽位 ({cur_light} 分 {cur_score:.1f})，次日仅补建仓不动老仓"

    return _result(True, ok_reason)
