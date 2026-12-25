from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


def _score_single_index(idx_dict: Dict[str, Any]) -> Optional[float]:
    close = idx_dict.get("close")
    ma20 = idx_dict.get("ma20")
    if close is None or ma20 is None:
        return None
    try:
        c = float(close)
        m20 = float(ma20)
    except (TypeError, ValueError):
        return None
    if m20 <= 0:
        return None

    ma5 = idx_dict.get("ma5")
    if ma5 is not None:
        try:
            m5 = float(ma5)
            if c >= m20 and m5 >= m20:
                return 100.0
            if c >= m20:
                return 65.0
            if m5 >= m20:
                return 35.0
            return 0.0
        except (TypeError, ValueError):
            pass

    return 85.0 if c >= m20 else 15.0


def evaluate_market_light(
    index_status: Dict[str, Any],
    market_daily_df: Optional[pd.DataFrame] = None,
    limit_breadth: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    A 股双维红黄绿灯仓位状态机 (吸收 DSA MarketLight 与权重背离封顶诊断):
    - 维度 1 (50%): 三大指数 (上证/深成/创业板) 20MA 趋势结构
    - 维度 2 (50%): 全市场涨跌家数占比、涨跌停情绪与量能/权重背离检测
    - 严格遵守 5 万元免 5 平衡线:
      * GREEN: 目标 2 票 (~96% 仓位，单票 ~24,500 元)
      * YELLOW: 目标 1 票 (~50% 仓位，单票 ~24,500 元，严禁拆为两只 1.225 万触发免 5 罚金)
      * RED: 0 票全面禁买，留纯现金或券商自动理财 (决策 3-A)
    """
    status_str = str(index_status.get("status", "UNKNOWN"))
    is_full_melt = bool(index_status.get("is_full_melted", False)) or status_str == "FULL_MELT"
    is_partial_melt = status_str.startswith("PARTIAL_MELT")

    trend_scores: List[float] = []
    idx_changes: List[float] = []
    for key in ("sh_index", "sz_index", "cyb_index"):
        sub = index_status.get(key)
        if isinstance(sub, dict):
            sc = _score_single_index(sub)
            if sc is not None:
                trend_scores.append(sc)
            if sub.get("change_pct") is not None:
                try:
                    idx_changes.append(float(sub["change_pct"]))
                except (TypeError, ValueError):
                    pass

    if not trend_scores and index_status.get("close") is not None and index_status.get("ma20") is not None:
        sc = _score_single_index(index_status)
        if sc is not None:
            trend_scores.append(sc)

    trend_score = float(np.mean(trend_scores)) if trend_scores else 50.0

    breadth_available = False
    breadth_score = trend_score
    up_ratio: Optional[float] = None
    limit_up_cnt = 0
    limit_down_cnt = 0
    limit_break_cnt: Optional[int] = None
    seal_rate: Optional[float] = None
    break_rate: Optional[float] = None
    high_break_rate_warning = False
    limit_breadth_source = "daily_pct_estimate"
    divergence_triggered = False

    has_real_limit = (
        isinstance(limit_breadth, dict)
        and limit_breadth.get("limit_up_count") is not None
        and limit_breadth.get("limit_down_count") is not None
    )
    if has_real_limit:
        limit_up_cnt = max(0, int(limit_breadth["limit_up_count"]))
        limit_down_cnt = max(0, int(limit_breadth["limit_down_count"]))
        if limit_breadth.get("limit_break_count") is not None:
            limit_break_cnt = max(0, int(limit_breadth["limit_break_count"]))
        limit_breadth_source = str(limit_breadth.get("source") or "hithink_fuyao")
        if limit_break_cnt is not None and (limit_up_cnt + limit_break_cnt) > 0:
            seal_rate = round(limit_up_cnt / (limit_up_cnt + limit_break_cnt), 4)
            break_rate = round(limit_break_cnt / (limit_up_cnt + limit_break_cnt), 4)
        elif limit_breadth.get("seal_rate") is not None:
            seal_rate = float(limit_breadth["seal_rate"])
            break_rate = float(limit_breadth["break_rate"]) if limit_breadth.get("break_rate") is not None else round(1.0 - seal_rate, 4)

    def _compute_limit_score(up_c: int, down_c: int, s_rate: Optional[float]) -> float:
        ld_denom = up_c + down_c
        ratio_score = float(np.clip((up_c / ld_denom) * 100.0, 0.0, 100.0)) if ld_denom > 0 else 50.0
        if s_rate is not None:
            seal_score = float(np.clip(s_rate * 100.0, 0.0, 100.0))
            return 0.7 * ratio_score + 0.3 * seal_score
        return ratio_score

    if market_daily_df is not None and not market_daily_df.empty and "change_pct" in market_daily_df.columns:
        chg = pd.to_numeric(market_daily_df["change_pct"], errors="coerce").dropna()
        if not chg.empty:
            breadth_available = True
            up_cnt = int((chg > 0).sum())
            down_cnt = int((chg < 0).sum())
            denom = up_cnt + down_cnt
            up_ratio = (up_cnt / denom) if denom > 0 else 0.5
            up_score = float(np.clip(up_ratio * 100.0, 0.0, 100.0))

            if not has_real_limit:
                limit_up_cnt = int((chg >= 9.5).sum())
                limit_down_cnt = int((chg <= -9.5).sum())
            limit_score = _compute_limit_score(limit_up_cnt, limit_down_cnt, seal_rate)
            breadth_score = 0.65 * up_score + 0.35 * limit_score
    elif has_real_limit:
        breadth_available = True
        breadth_score = _compute_limit_score(limit_up_cnt, limit_down_cnt, seal_rate)

    if (
        has_real_limit
        and limit_break_cnt is not None
        and break_rate is not None
        and (limit_up_cnt + limit_break_cnt) >= 20
        and break_rate >= 0.45
    ):
        high_break_rate_warning = True
        breadth_score = min(breadth_score, 60.0)

    composite_score = round(0.5 * trend_score + 0.5 * breadth_score, 2) if breadth_available else round(trend_score, 2)

    # 权重护盘背离诊断 (吸收 DSA market_analyzer.py): 指数平均涨 >= +0.3% 但上涨家数占比 <= 45% -> 封顶 55 分亮黄灯
    if breadth_available and up_ratio is not None and idx_changes:
        avg_idx_chg = float(np.mean(idx_changes))
        if avg_idx_chg >= 0.3 and up_ratio <= 0.45:
            divergence_triggered = True
            composite_score = min(composite_score, 55.0)

    if is_full_melt or composite_score < 40.0:
        light = "RED"
        target_positions = 0
        max_pos_limit = 0.0
        freeze_buying = True
        desc = "🔴 红灯防守（全面禁买，留纯现金/自动理财；在手持仓启动防回撤分流）"
    elif is_partial_melt or divergence_triggered or composite_score < 60.0:
        light = "YELLOW"
        target_positions = 1
        max_pos_limit = 0.5
        freeze_buying = False
        reason_tag = "权重背离" if divergence_triggered else "结构分化/温和承压"
        desc = f"🟡 黄灯半仓（{reason_tag}，强制集中单票 ~24,500 元跨越 2 万免 5 门槛 + 50% 现金）"
    else:
        light = "GREEN"
        target_positions = 2
        max_pos_limit = 1.0
        freeze_buying = False
        desc = "🟢 绿灯正常（双维多头共振，标准双票跨行业满仓配置）"

    return {
        "light": light,
        "score": composite_score,
        "trend_score": round(trend_score, 2),
        "breadth_score": round(breadth_score, 2) if breadth_available else None,
        "breadth_available": breadth_available,
        "up_ratio": round(up_ratio, 4) if up_ratio is not None else None,
        "limit_up_count": limit_up_cnt,
        "limit_down_count": limit_down_cnt,
        "limit_break_count": limit_break_cnt,
        "seal_rate": seal_rate,
        "break_rate": break_rate,
        "high_break_rate_warning": high_break_rate_warning,
        "limit_breadth_source": limit_breadth_source,
        "divergence_triggered": divergence_triggered,
        "target_positions": target_positions,
        "max_position_limit": max_pos_limit,
        "freeze_buying": freeze_buying,
        "cash_mode": "CASH_OR_AUTO_SWEEP",
        "description": desc,
    }
