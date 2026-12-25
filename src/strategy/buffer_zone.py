from __future__ import annotations

from typing import List, Dict, Any, Optional, Set
from src.config import get_settings
from src.strategy.industry_filter import select_top_candidates_with_industry_exclusion


def evaluate_buffer_zone_rebalancing(
    current_holdings: List[str],
    market_rankings: Dict[str, Dict[str, Any]],
    scored_candidates: Optional[List[Dict[str, Any]]] = None,
    keep_top: Optional[int] = None,
    drop_top: Optional[int] = None,
    buy_margin: Optional[float] = None,
    max_positions: Optional[int] = None,
    risk_downgraded_codes: Optional[Set[str]] = None,
    enable_joint_rerank_guard: bool = True,
) -> Dict[str, Any]:
    """
    周频动态缓冲带 (Buffer Zone) 评估与换仓决策闭环 (FR-03):
    - 兼容旧 2 参调用 (current_holdings, market_rankings)
    - 完整模式：
      1) rank <= Top-8: 维持 HOLD（零手续费磨损）
      2) rank > Top-15 或未入围合格池: 强制 SELL（若启用 Qlib 联合重排防“卖高买低”，合格旧仓得分高于新替补时可回撤保留）
      3) rank in [9, 15]: 仅当不冲突行业的最佳外部候选超额收益 >= BUFFER_BUY_MARGIN (1.5%，Tier-2 警示为 3.0%) 时换仓
      4) 保留标的所属申万一级行业自动注入互斥池，确保新调入标的跨行业分散
    """
    settings = get_settings()
    k_top = int(keep_top if keep_top is not None else settings.BUFFER_KEEP_TOP)
    d_top = int(drop_top if drop_top is not None else settings.BUFFER_DROP_TOP)
    base_margin = float(buy_margin if buy_margin is not None else settings.BUFFER_BUY_MARGIN)
    target_n = int(max_positions if max_positions is not None else settings.TARGET_POSITIONS)
    downgraded = set(risk_downgraded_codes or ())

    holds: List[str] = []
    sells: List[str] = []
    rank_drop_sells: Set[str] = set()
    buffer_candidates: List[str] = []

    for code in current_holdings:
        info = market_rankings.get(code)
        if not info:
            sells.append(code)
            continue
        status_txt = str(info.get("status", "") or "")
        is_hard_blocked = status_txt.startswith("⛔") or info.get("risk_override") == "VETO_BUY"
        if is_hard_blocked:
            sells.append(code)
            continue
        rank = int(info.get("rank", 9999))
        if rank <= k_top:
            holds.append(code)
        elif rank > d_top:
            sells.append(code)
            rank_drop_sells.add(code)
        else:
            buffer_candidates.append(code)

    # 若未传入完整候选列表，保留旧行为：缓冲区间 [9, 15] 默认持有
    if scored_candidates is None:
        holds.extend(buffer_candidates)
        return {"holds": holds, "sells": sells, "buys": []}

    held_set = set(current_holdings)
    external_pool = [c for c in scored_candidates if str(c.get("code")) not in held_set]

    # 对处于缓冲带 [9, 15] 的持仓评估超额边际替换
    held_industries = {
        str((market_rankings.get(c) or {}).get("industry", "其他"))
        for c in holds
    }
    for buf_code in buffer_candidates:
        buf_info = market_rankings.get(buf_code, {})
        buf_score = float(buf_info.get("score", 0.0))
        req_margin = 0.030 if buf_code in downgraded else base_margin

        # 在与已确认保留标的行业互斥的外部候选中寻找最优替代者
        alt = select_top_candidates_with_industry_exclusion(
            external_pool, n=1, existing_industries=held_industries
        )
        if alt and (float(alt[0].get("score", 0.0)) - buf_score) >= req_margin:
            sells.append(buf_code)
        else:
            holds.append(buf_code)
            held_industries.add(str(buf_info.get("industry", "其他")))

    # 若当前保留数量超过当前市场灯态允许上限（如黄灯 1 票），保留得分高者
    if len(holds) > target_n:
        holds_sorted = sorted(
            holds,
            key=lambda c: float((market_rankings.get(c) or {}).get("score", -999.0)),
            reverse=True,
        )
        sells.extend(holds_sorted[target_n:])
        holds = holds_sorted[:target_n]

    open_slots = max(0, target_n - len(holds))
    buys: List[Dict[str, Any]] = []
    if open_slots > 0:
        final_held_inds = {
            str((market_rankings.get(c) or {}).get("industry", "其他"))
            for c in holds
        }
        buys = select_top_candidates_with_industry_exclusion(
            external_pool, n=open_slots, existing_industries=final_held_inds
        )

    # 借鉴 Qlib TopkDropoutStrategy 联合重排：防止旧持仓跌出 Top-15 却被行业互斥后得分更低的替补股换掉（卖高买低）
    if enable_joint_rerank_guard and rank_drop_sells and buys and len(holds) < target_n:
        held_ind_set = {
            str((market_rankings.get(c) or {}).get("industry", "其他"))
            for c in holds
        }
        reclaimed = False
        # 仅在有明确打分且无负向降级的纯排名淘汰旧仓中按得分降序尝试回撤保留
        eligible_reclaim = sorted(
            [
                c for c in sells
                if c in rank_drop_sells
                and c not in downgraded
                and (market_rankings.get(c) or {}).get("score") is not None
            ],
            key=lambda c: float((market_rankings.get(c) or {}).get("score", -999.0)),
            reverse=True,
        )
        min_buy_score = min(float(b.get("score", -999.0)) for b in buys)
        for sc in eligible_reclaim:
            if len(holds) >= target_n:
                break
            sc_info = market_rankings.get(sc) or {}
            sc_score = float(sc_info.get("score", -999.0))
            sc_ind = str(sc_info.get("industry", "其他"))
            if sc_score > min_buy_score and sc_ind not in held_ind_set:
                sells.remove(sc)
                holds.append(sc)
                held_ind_set.add(sc_ind)
                reclaimed = True
        if reclaimed:
            open_slots = max(0, target_n - len(holds))
            buys = (
                select_top_candidates_with_industry_exclusion(
                    external_pool, n=open_slots, existing_industries=held_ind_set
                )
                if open_slots > 0
                else []
            )

    return {"holds": holds, "sells": sells, "buys": buys}
