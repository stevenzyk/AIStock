"""
每日 18:00 持仓盘后健康体检引擎 (低内存流式，仅扫描当前在手 2~4 只持仓):
- 严格基于已收盘 K 线 (MA5/MA20 + 本地流式 CYQ/CMF-20) 与 24h 公告排雷
- 经 4 年 Walk-Forward 实证校准的防洗盘共振规则：
  1. 24h Tier-1 重大利空公告 -> HIGH_RISK (建议次日 09:15 集合竞价离场)
  2. 收盘跌破 MA20 且 CMF-20 < EOD_TREND_EXIT_CMF20_THRESHOLD (-0.05) -> HIGH_RISK (破位派发共振)
  3. 仅跌破 MA20 但资金未净流出 -> WATCH (洗盘观察，不盲目割肉)
  4. 逼近 -6.4% 黄牌带 / Tier-2 一般利空 / 筹码发散 -> WATCH
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import get_settings
from src.factors.chip_flow import CONC90_DISPERSED_THRESHOLD, compute_local_chip_and_flow_for_panel
from src.risk.sentiment import apply_risk_override
from src.storage.json_storage import read_json_safe

logger = logging.getLogger(__name__)


def build_entry_anchor(
    code: str,
    settings: Any,
    entry_price: float,
    entry_date: str,
) -> Dict[str, Any]:
    """
    构建持仓入场锚点快照（吸收 ai-berkshire thesis-drift 思想，仅读轻量 JSON，绝不扫全量 Parquet）。
    """
    clean_c = str(code).split(".")[0].zfill(6)
    portfolio_dir = getattr(settings, "PORTFOLIO_DIR", "")
    cand_row: Dict[str, Any] = {}
    order_row: Dict[str, Any] = {}

    if portfolio_dir:
        cand_file = os.path.join(portfolio_dir, "ai_candidates.json")
        cands = read_json_safe(cand_file, [])
        if isinstance(cands, list):
            for item in cands:
                if isinstance(item, dict) and str(item.get("code", "")).split(".")[0].zfill(6) == clean_c:
                    cand_row = item
                    break

        pend_file = getattr(settings, "PENDING_ORDERS_FILE", os.path.join(portfolio_dir, "pending_orders.json"))
        pend_data = read_json_safe(pend_file, {})
        orders = pend_data.get("orders", []) if isinstance(pend_data, dict) else (pend_data if isinstance(pend_data, list) else [])
        for o in orders:
            if (
                isinstance(o, dict)
                and str(o.get("code", "")).split(".")[0].zfill(6) == clean_c
                and str(o.get("action", "")).upper() == "BUY"
            ):
                order_row = o
                break

    return {
        "entry_date": str(entry_date),
        "entry_price": round(float(entry_price), 4),
        "rank": cand_row.get("rank"),
        "score": cand_row.get("score"),
        "roe_ttm": cand_row.get("roe_ttm"),
        "np_growth": cand_row.get("np_growth"),
        "debt_to_assets": cand_row.get("debt_to_assets"),
        "cashflow_to_assets": cand_row.get("cashflow_to_assets"),
        "strategy_tags": cand_row.get("strategy_tags") or order_row.get("strategy_tags") or "",
        "reason": order_row.get("reason") or cand_row.get("status") or "",
    }


def evaluate_thesis_drift(
    pos: Dict[str, Any],
    close_p: float,
    ma20: Optional[float],
    cmf20: Optional[float],
    risk_override: str,
    latest_cand: Optional[Dict[str, Any]] = None,
    cmf_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    区分“股价正常波动”与“底层持仓逻辑漂移/破坏”的四态判定 (吸收 ai-berkshire /thesis-drift):
    - THESIS_BROKEN: 24h 重大利空、破 MA20 + CMF20 派发共振、或当前触发硬准入门禁 ⛔
    - WATCH_DRIFT:   仅破 MA20（无显著流出）、一般利空警示、或入场 Top-15 当前跌出 Top-15
    - PRICE_NOISE:   浮亏为负但趋势/资金/公告仍完好（严防情绪化洗盘割肉）
    - INTACT:        趋势、资金、公告均健康
    """
    settings = get_settings()
    cmf_thr = float(
        cmf_threshold
        if cmf_threshold is not None
        else getattr(settings, "EOD_TREND_EXIT_CMF20_THRESHOLD", -0.05)
    )

    raw_anchor = pos.get("entry_anchor") if isinstance(pos.get("entry_anchor"), dict) else {}
    anchor = {
        "entry_date": str(raw_anchor.get("entry_date") or pos.get("entry_date") or ""),
        "entry_price": float(raw_anchor.get("entry_price") or pos.get("cost_price") or 0.0),
        "rank": raw_anchor.get("rank"),
        "score": raw_anchor.get("score"),
        "roe_ttm": raw_anchor.get("roe_ttm"),
        "np_growth": raw_anchor.get("np_growth"),
        "strategy_tags": raw_anchor.get("strategy_tags", ""),
    }

    cost_p = float(pos.get("cost_price") or anchor["entry_price"] or 0.0)
    pnl_pct = round(((close_p - cost_p) / cost_p) * 100.0, 2) if cost_p > 0 else 0.0
    ma20_broken = bool(ma20 is not None and float(ma20) > 0 and close_p < float(ma20))
    cmf_outflow = bool(cmf20 is not None and float(cmf20) < cmf_thr)
    cand_hard_blocked = bool(latest_cand and str(latest_cand.get("status", "")).startswith("⛔"))

    rank_entry = anchor.get("rank")
    rank_current = latest_cand.get("rank") if isinstance(latest_cand, dict) else None
    rank_delta: Optional[int] = None
    rank_dropped_out = False
    if rank_entry is not None and rank_current is not None:
        try:
            re_i = int(rank_entry)
            rc_i = int(rank_current)
            rank_delta = rc_i - re_i
            if re_i <= 15 and rc_i > 15:
                rank_dropped_out = True
        except (TypeError, ValueError):
            pass

    deltas = {
        "pnl_vs_entry_pct": pnl_pct,
        "rank_entry": rank_entry,
        "rank_current": rank_current,
        "rank_delta": rank_delta,
        "ma20_broken": ma20_broken,
        "cmf20_outflow": cmf_outflow,
        "cand_hard_blocked": cand_hard_blocked,
    }

    broken_notes: List[str] = []
    if risk_override == "VETO_BUY":
        broken_notes.append("命中24h重大负向公告")
    if ma20_broken and cmf_outflow:
        broken_notes.append("破MA20且CMF20资金净流出共振")
    if cand_hard_blocked:
        broken_notes.append("触发最新准入硬门禁拦截")

    if broken_notes:
        return {
            "status": "THESIS_BROKEN",
            "badge": "🔴 逻辑破坏",
            "summary": "；".join(broken_notes),
            "anchor": anchor,
            "deltas": deltas,
        }

    watch_notes: List[str] = []
    if ma20_broken:
        watch_notes.append("收盘破MA20但未见资金共振流出")
    if risk_override == "DOWNGRADE_WATCH":
        watch_notes.append("存在24h一般负向舆情")
    if rank_dropped_out:
        watch_notes.append(f"模型排名由 #{rank_entry} 滑落至 #{rank_current} (跌出Top-15)")

    if watch_notes:
        return {
            "status": "WATCH_DRIFT",
            "badge": "🟡 轻度漂移",
            "summary": "；".join(watch_notes),
            "anchor": anchor,
            "deltas": deltas,
        }

    if pnl_pct < 0.0:
        return {
            "status": "PRICE_NOISE",
            "badge": "🔵 仅价格波动",
            "summary": f"较成本浮亏 {pnl_pct:+.2f}%，但趋势站稳MA20且无利空/派发，勿情绪化割肉",
            "anchor": anchor,
            "deltas": deltas,
        }

    return {
        "status": "INTACT",
        "badge": "🟢 逻辑完好",
        "summary": "入场锚点、均线趋势、资金流与公告核验均完好",
        "anchor": anchor,
        "deltas": deltas,
    }


def _load_holding_history_frame(
    data_dir: str,
    codes: List[str],
    cutoff_date: Optional[str] = None,
    max_dates: int = 60,
) -> pd.DataFrame:
    """流式加载少量持仓股最近 max_dates 日 OHLCV+turn，峰值内存 < 5 MB。"""
    if not codes or not data_dir or not os.path.exists(data_dir):
        return pd.DataFrame()
    clean_codes = [str(c).split(".")[0].zfill(6) for c in codes if str(c).strip()]
    panel_file = os.path.join(data_dir, "kline_panel.parquet")
    if os.path.exists(panel_file):
        try:
            from src.strategy.prediction_service import _load_codes_tail_for_chip_flow
            df_sub = _load_codes_tail_for_chip_flow(panel_file, clean_codes, max_dates=max_dates)
            if not df_sub.empty and cutoff_date and "date" in df_sub.columns:
                df_sub = df_sub[df_sub["date"] <= cutoff_date].copy()
            return df_sub
        except Exception as exc:
            logger.warning(f"[盘后持仓体检] 流式读取 kline_panel.parquet 失败: {exc}")
    return pd.DataFrame()


def evaluate_holdings_eod_health(
    positions: Dict[str, Dict[str, Any]],
    *,
    data_dir: str,
    date_str: str,
    market_light: str = "GREEN",
    news_evidence: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
    cmf_threshold: Optional[float] = None,
    near_ratio: Optional[float] = None,
    stop_loss_threshold: Optional[float] = None,
    history_df: Optional[pd.DataFrame] = None,
    candidates_by_code: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    对当前在手持仓执行盘后健康体检，输出分级诊断清单与高危次日 09:15 集合竞价离场清单。
    """
    if not positions:
        return {
            "date": date_str,
            "market_light": market_light,
            "items": [],
            "high_risk_exits": [],
            "evidence_warning": "",
        }

    settings = get_settings()
    cmf_thr = float(
        cmf_threshold
        if cmf_threshold is not None
        else getattr(settings, "EOD_TREND_EXIT_CMF20_THRESHOLD", -0.05)
    )
    n_ratio = float(
        near_ratio
        if near_ratio is not None
        else getattr(settings, "STOP_LOSS_NEAR_RATIO", 0.8)
    )
    base_stop = float(
        stop_loss_threshold
        if stop_loss_threshold is not None
        else getattr(settings, "STOP_LOSS_THRESHOLD", -0.08)
    )

    codes = [str(c).split(".")[0].zfill(6) for c in positions.keys()]
    df_hist = (
        history_df.copy()
        if history_df is not None
        else _load_holding_history_frame(data_dir, codes, cutoff_date=date_str, max_dates=60)
    )

    chip_map = compute_local_chip_and_flow_for_panel(df_hist, codes) if not df_hist.empty else {}
    ma_map: Dict[str, Dict[str, float]] = {}
    if not df_hist.empty and "close" in df_hist.columns:
        work = df_hist.copy()
        work["_code"] = work["code"].astype(str).str.split(".").str[0].str.zfill(6)
        if "date" in work.columns:
            work = work.sort_values(["_code", "date"])
        for c_code, grp in work.groupby("_code", sort=False):
            closes = pd.to_numeric(grp["close"], errors="coerce").dropna()
            if closes.empty:
                continue
            ma_map[c_code] = {
                "close": round(float(closes.iloc[-1]), 4),
                "ma5": round(float(closes.tail(5).mean()), 4),
                "ma20": round(float(closes.tail(20).mean()), 4),
            }

    # 24h 负向舆情/公告排雷（复用单向负面覆盖闸口，绝不把拉取失败伪装成无利空）
    cand_stubs = [
        {"code": str(c).split(".")[0].zfill(6), "name": pos.get("stock_name", pos.get("name", c))}
        for c, pos in positions.items()
    ]
    override_res = apply_risk_override(
        candidates=cand_stubs,
        news_evidence=news_evidence,
        db_path=db_path,
    )
    risk_by_code = {
        str(row["code"]).split(".")[0].zfill(6): row
        for row in override_res.get("candidates", [])
    }
    evidence_warning = str(override_res.get("evidence_warning", "") or "")

    cand_map: Dict[str, Dict[str, Any]] = {}
    if candidates_by_code is not None:
        for k, v in candidates_by_code.items():
            if isinstance(v, dict):
                cand_map[str(k).split(".")[0].zfill(6)] = v
    else:
        cand_file = os.path.join(getattr(settings, "PORTFOLIO_DIR", ""), "ai_candidates.json")
        if cand_file and os.path.exists(cand_file):
            raw_cands = read_json_safe(cand_file, [])
            if isinstance(raw_cands, list):
                for item in raw_cands:
                    if isinstance(item, dict) and item.get("code"):
                        cand_map[str(item["code"]).split(".")[0].zfill(6)] = item

    items: List[Dict[str, Any]] = []
    high_risk_exits: List[Dict[str, Any]] = []

    for raw_code, pos in positions.items():
        clean_c = str(raw_code).split(".")[0].zfill(6)
        name = str(pos.get("stock_name", pos.get("name", clean_c)))
        shares = int(pos.get("total_shares", pos.get("shares", 0)))
        cost_p = float(pos.get("cost_price", 0.0))
        ma_info = ma_map.get(clean_c, {})
        close_p = float(ma_info.get("close") or pos.get("current_price") or cost_p or 0.0)
        ma5 = ma_info.get("ma5")
        ma20 = ma_info.get("ma20")
        if ma5 is None and pos.get("ma5") is not None:
            ma5 = float(pos["ma5"])
        if ma20 is None and pos.get("ma20") is not None:
            ma20 = float(pos["ma20"])

        chip_info = chip_map.get(clean_c, {})
        cmf20 = chip_info.get("cmf_20")
        conc90 = chip_info.get("concentration_90")

        custom_stop = pos.get("tightened_stop_loss_pct")
        eff_stop = float(custom_stop) if custom_stop is not None else base_stop
        stop_p = float(pos.get("stop_loss_price", round(cost_p * (1.0 + eff_stop), 2) if cost_p > 0 else 0.0))
        pnl_ratio = ((close_p - cost_p) / cost_p) if cost_p > 0 else 0.0
        pnl_pct = round(pnl_ratio * 100.0, 2)
        stop_buffer_pct = round((close_p - stop_p) / close_p * 100.0, 2) if (close_p > 0 and stop_p > 0) else 0.0

        news_row = risk_by_code.get(clean_c, {})
        risk_override = str(news_row.get("risk_override", "PASS"))
        risk_reason = str(news_row.get("risk_reason", "") or "")
        risk_evidence_items = list(news_row.get("risk_evidence") or [])
        recent_anns = [
            {
                "title": str(it.get("title", "") or "")[:120],
                "publish_time": str(it.get("publish_time", "") or ""),
                "source": str(it.get("source", "") or ""),
                "url": str(it.get("url", "") or ""),
            }
            for it in ((news_evidence or {}).get("items") or [])
            if str(it.get("code", "")).split(".")[0].zfill(6) == clean_c
        ][:3]

        high_reasons: List[str] = []
        watch_reasons: List[str] = []
        trigger_type = ""

        # 1. 最高优：24h 重大负向公告一票否决
        if risk_override == "VETO_BUY":
            high_reasons.append(f"24h重大负向公告({risk_reason})")
            trigger_type = "EOD_NEWS_VETO"
        elif risk_override == "DOWNGRADE_WATCH":
            watch_reasons.append(f"24h一般负向舆情({risk_reason})")

        # 2. 4 年实证防洗盘共振：收盘破 MA20 + CMF-20 < -0.05
        if ma20 is not None and ma20 > 0 and close_p < ma20:
            if cmf20 is not None and float(cmf20) < cmf_thr:
                high_reasons.append(
                    f"收盘破MA20(¥{close_p:.2f}<¥{ma20:.2f})且资金净流出(CMF20={float(cmf20):+.2f}<{cmf_thr:+.2f})"
                )
                trigger_type = trigger_type or "EOD_TREND_CMF_EXIT"
            else:
                cmf_desc = f"CMF20={float(cmf20):+.2f}" if cmf20 is not None else "CMF20缺失"
                watch_reasons.append(f"收盘破MA20但无显著资金流出({cmf_desc}，洗盘观察)")

        # 3. 浮亏逼近硬止损带
        if cost_p > 0 and eff_stop < 0 and pnl_ratio <= eff_stop * n_ratio:
            watch_reasons.append(f"浮亏 {pnl_pct:.2f}% 已逼近 {eff_stop*100:.1f}% 硬止损线")

        # 4. 筹码高度发散提醒
        if conc90 is not None and float(conc90) > CONC90_DISPERSED_THRESHOLD:
            watch_reasons.append(f"筹码发散({float(conc90)*100:.1f}%，高回撤波动)")

        if high_reasons:
            level = "HIGH_RISK"
            reasons = high_reasons + watch_reasons
            advice = "🔴 高危：建议次日 09:15-09:25 集合竞价离场（已同步登记明日 09:15 强平提醒，请结合盘面最终拍板）"
            high_risk_exits.append({
                "code": clean_c,
                "name": name,
                "shares": shares,
                "close": round(close_p, 2),
                "cost_price": round(cost_p, 2),
                "pnl_pct": pnl_pct,
                "trigger_type": trigger_type or "EOD_HIGH_RISK",
                "reason": "；".join(high_reasons),
                "risk_evidence": risk_evidence_items,
            })
        elif watch_reasons:
            level = "WATCH"
            reasons = watch_reasons
            if str(market_light).upper() == "RED" and stop_p > 0:
                advice = (
                    f"🟡 警惕观察：暂不盲目割肉（严防洗盘卖飞），大盘红灯下硬止损已收紧至 "
                    f"¥{stop_p:.2f} ({eff_stop*100:.1f}%)，明日紧盯盘面承接与硬止损线"
                )
            else:
                advice = "🟡 警惕观察：暂不盲目割肉（严防洗盘卖飞），明日紧盯盘面承接与硬止损线"
        else:
            level = "HEALTHY"
            reasons = ["均线与资金流状态健康，24h 无负向公告"]
            advice = f"🟢 健康持有：严守 ¥{stop_p:.2f} ({eff_stop*100:.1f}%) 硬止损线"

        thesis_drift = evaluate_thesis_drift(
            pos=pos,
            close_p=close_p,
            ma20=ma20,
            cmf20=cmf20,
            risk_override=risk_override,
            latest_cand=cand_map.get(clean_c),
            cmf_threshold=cmf_thr,
        )

        items.append({
            "code": clean_c,
            "name": name,
            "shares": shares,
            "close": round(close_p, 2),
            "cost_price": round(cost_p, 2),
            "pnl_pct": pnl_pct,
            "stop_loss_price": stop_p,
            "stop_buffer_pct": stop_buffer_pct,
            "ma5": round(ma5, 2) if ma5 is not None else None,
            "ma20": round(ma20, 2) if ma20 is not None else None,
            "cmf20": cmf20,
            "concentration_90": conc90,
            "risk_override": risk_override,
            "risk_evidence": risk_evidence_items,
            "recent_announcements": recent_anns,
            "thesis_drift": thesis_drift,
            "level": level,
            "reasons": reasons,
            "advice": advice,
        })

    return {
        "date": date_str,
        "market_light": market_light,
        "items": items,
        "high_risk_exits": high_risk_exits,
        "evidence_warning": evidence_warning,
    }
