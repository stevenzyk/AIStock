from __future__ import annotations

from typing import Any, Dict
import numpy as np


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def compute_sniper_plan(
    row: Dict[str, Any],
    stop_loss_pct: float = -0.08,
    max_bias_ma5_pct: float = 5.0,
) -> Dict[str, Any]:
    """
    确定性 Sniper 四维交易点位与 5 日乖离率防追高门禁 (决策 2-A):
    - 吸收 DSA stock_analyzer.py (bias_ma5 > 5% 防追高) 与 sniper_points.py 数值计算，绝不引入 LLM 拍脑袋点位
    - 止损线严格取 (-8% 刚性底线, entry - 2*ATR14) 两者更严者
    """
    entry = _safe_float(row.get("price", row.get("close", 0.0)), 0.0)
    if entry <= 0:
        return {
            "bias_ma5_pct": 0.0,
            "is_overheated": False,
            "ideal_buy": 0.0,
            "secondary_buy": 0.0,
            "stop_loss": 0.0,
            "take_profit": 0.0,
            "rr_ratio": 0.0,
            "rr_ok": False,
        }

    ma5 = _safe_float(row.get("close_ma5", 0.0), 0.0)
    ma10 = _safe_float(row.get("close_ma10", 0.0), 0.0)
    bias_frac = _safe_float(row.get("bias_ma5", np.nan), np.nan)
    if np.isnan(bias_frac) and ma5 > 0:
        bias_frac = (entry - ma5) / ma5
    bias_ma5_pct = round(bias_frac * 100.0, 2) if np.isfinite(bias_frac) else 0.0
    is_overheated = bool(bias_ma5_pct > float(max_bias_ma5_pct))

    if -2.0 <= bias_ma5_pct <= 2.0 or ma5 <= 0:
        ideal_buy = round(entry, 2)
    else:
        ideal_buy = round(min(entry * 0.99, ma5 * 1.015), 2)

    secondary_buy = round(ma10 * 1.005, 2) if ma10 > 0 else round(entry * 0.97, 2)

    atr_pct = _safe_float(row.get("atr_14_pct", 0.03), 0.03)
    if atr_pct <= 0:
        atr_pct = 0.03
    atr_14 = entry * atr_pct

    rigid_stop = entry * (1.0 + float(stop_loss_pct))
    atr_stop = entry - 2.0 * atr_14
    stop_loss = round(max(rigid_stop, atr_stop), 2)
    if stop_loss >= entry:
        stop_loss = round(rigid_stop, 2)

    breakout_pct = _safe_float(row.get("breakout_20d_pct", 0.0), 0.0)
    prev_high_20 = entry / (1.0 + breakout_pct) if (1.0 + breakout_pct) > 0 else entry
    take_profit = round(max(entry + 4.0 * atr_14, prev_high_20), 2)

    risk_dist = entry - stop_loss
    reward_dist = take_profit - entry
    rr_ratio = round(reward_dist / risk_dist, 2) if risk_dist > 0 else 0.0

    return {
        "bias_ma5_pct": bias_ma5_pct,
        "is_overheated": is_overheated,
        "ideal_buy": ideal_buy,
        "secondary_buy": secondary_buy,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "rr_ratio": rr_ratio,
        "rr_ok": rr_ratio >= 1.5,
    }
