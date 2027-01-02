"""
观察池独立 A~D 双轨评级与买点机会评估引擎 (低内存流式，峰值 < 5 MB):
- 与实盘 2 票短线主线物理隔离，绝不修改 live_portfolio.json / pending_orders.json / eod_exit_plan.json
- 路线 A 升级：采用透明可解释的【四维 100 分中线质量+趋势评分】替代单一 5 日短线小票排名一票降 C：
  1. 基本面质地 (0-30)：质量硬门禁 + ROE + 扣非净利增速 + 经营现金流/总资产
  2. 趋势与共振 (0-35)：站稳 MA20 + 均线多头排列 + MA20 5日斜率 + 9 套多策略共振
  3. 资金与筹码 (0-20)：CMF-20 资金流入强度 + 90% 筹码集中度
  4. 买点与模型参考 (0-15)：5 日乖离健康度 + 合规池 LightGBM 排名分位 (仅加分参考，不反向一票降 C)
- 股价 > MAX_PRICE_LIMIT (30 元) 仅作小资金分仓提示，绝不硬判 D 级
"""

from __future__ import annotations

import datetime
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import get_settings
from src.execution.watchlist import load_watchlist
from src.factors.chip_flow import CONC90_DISPERSED_THRESHOLD, compute_local_chip_and_flow_for_panel
from src.factors.dsa_strategies import compute_strategy_resonance_features, compute_strategy_resonance_tags
from src.storage.json_storage import read_json_safe
from src.strategy.sniper_points import compute_sniper_plan
from src.strategy.universe import check_hard_filters, get_stock_board

logger = logging.getLogger(__name__)

_GRADE_BADGES = {
    "A": "🟢 A级",
    "B": "🔵 B级",
    "C": "🟡 C级",
    "D": "🔴 D级",
}


def _norm_code(code: Any) -> str:
    s = str(code or "").strip().split(".")[0]
    return s.zfill(6) if s.isdigit() else s


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, str):
        cleaned = val.strip().replace("%", "").replace("+", "")
        if not cleaned or cleaned in ("缺失", "-", "None", "nan", "NaN"):
            return None
        val = cleaned
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _load_finance_latest_map(finance_dir: str, codes: List[str]) -> Dict[str, Dict[str, Any]]:
    clean_set = {_norm_code(c) for c in codes if str(c).strip()}
    out: Dict[str, Dict[str, Any]] = {}
    if not clean_set or not finance_dir or not os.path.exists(finance_dir):
        return out
    for fname in ("finance_panel.parquet", "finance_indicators.parquet"):
        fpath = os.path.join(finance_dir, fname)
        if not os.path.exists(fpath):
            continue
        try:
            df_fin = pd.read_parquet(fpath)
            if df_fin.empty or "code" not in df_fin.columns:
                continue
            df_fin["_code"] = df_fin["code"].astype(str).str.split(".").str[0].str.zfill(6)
            sub = df_fin[df_fin["_code"].isin(clean_set)].copy()
            if sub.empty:
                continue
            if "effective_date" in sub.columns:
                sub = sub.sort_values(["_code", "effective_date"])
            for cc, grp in sub.groupby("_code", sort=False):
                rec = grp.iloc[-1].to_dict()
                out[cc] = {
                    k: rec.get(k)
                    for k in (
                        "debt_to_assets",
                        "goodwill_to_net_assets",
                        "cashflow_to_assets",
                        "is_consecutive_loss",
                        "roe",
                        "net_profit_growth",
                    )
                    if rec.get(k) is not None and not pd.isna(rec.get(k))
                }
            if out:
                break
        except Exception as exc:
            logger.warning(f"[观察池评级] 读取财务宽表 {fname} 异常: {exc}")
    return out


def _compute_tail_tech_map(df_hist: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    tech: Dict[str, Dict[str, Any]] = {}
    if df_hist is None or df_hist.empty or "close" not in df_hist.columns:
        return tech

    work = df_hist.copy()
    work["_code"] = work["code"].astype(str).str.split(".").str[0].str.zfill(6)
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        work = work.dropna(subset=["date"]).sort_values(["_code", "date"])

    res_sig_by_code: Dict[str, Dict[str, Any]] = {}
    if {"open", "high", "low", "close", "volume"}.issubset(work.columns):
        try:
            sig_df = compute_strategy_resonance_features(work.assign(code=work["_code"]))
            work_idx = work.reset_index(drop=True)
            sig_idx = sig_df.reset_index(drop=True)
            for cc, grp in work_idx.groupby("_code", sort=False):
                last_i = int(grp.index[-1])
                res_sig_by_code[cc] = sig_idx.iloc[last_i].to_dict()
        except Exception as exc:
            logger.debug(f"[观察池评级] 多策略共振特征跳过: {exc}")

    for cc, grp in work.groupby("_code", sort=False):
        closes = pd.to_numeric(grp["close"], errors="coerce").dropna()
        if closes.empty:
            continue
        cur_close = float(closes.iloc[-1])
        ma5 = float(closes.tail(5).mean()) if len(closes) >= 1 else cur_close
        ma10 = float(closes.tail(10).mean()) if len(closes) >= 1 else cur_close
        ma20 = float(closes.tail(20).mean()) if len(closes) >= 20 else None
        ma20_slope_5d = None
        if len(closes) >= 25:
            ma20_prev5 = float(closes.iloc[:-5].tail(20).mean())
            if ma20 is not None and ma20_prev5 > 0:
                ma20_slope_5d = (ma20 - ma20_prev5) / ma20_prev5
        bias_ma5 = (cur_close - ma5) / ma5 if ma5 > 0 else 0.0

        atr_14_pct = 0.03
        if {"high", "low", "close"}.issubset(grp.columns) and len(grp) >= 5:
            hi = pd.to_numeric(grp["high"], errors="coerce")
            lo = pd.to_numeric(grp["low"], errors="coerce")
            cl = pd.to_numeric(grp["close"], errors="coerce")
            prev_cl = cl.shift(1)
            tr = pd.concat([(hi - lo).abs(), (hi - prev_cl).abs(), (lo - prev_cl).abs()], axis=1).max(axis=1)
            atr_val = float(tr.tail(14).mean())
            if np.isfinite(atr_val) and cur_close > 0:
                atr_14_pct = max(0.005, atr_val / cur_close)

        breakout_20d_pct = 0.0
        if "high" in grp.columns and len(grp) >= 2:
            prev_hi_ser = pd.to_numeric(grp["high"], errors="coerce").iloc[:-1].tail(20).dropna()
            if not prev_hi_ser.empty:
                prev_hi = float(prev_hi_ser.max())
                if prev_hi > 0:
                    breakout_20d_pct = (cur_close - prev_hi) / prev_hi

        rec: Dict[str, Any] = {
            "close": round(cur_close, 4),
            "price": round(cur_close, 4),
            "close_ma5": round(ma5, 4),
            "close_ma10": round(ma10, 4),
            "ma20": round(ma20, 4) if ma20 is not None else None,
            "ma20_slope_5d": round(ma20_slope_5d, 5) if ma20_slope_5d is not None else None,
            "bias_ma5": bias_ma5,
            "atr_14_pct": atr_14_pct,
            "breakout_20d_pct": breakout_20d_pct,
            "bar_count": int(len(closes)),
        }
        if "change_pct" in grp.columns:
            chg_tail = pd.to_numeric(grp["change_pct"], errors="coerce").tail(5).dropna()
        else:
            chg_tail = closes.pct_change().mul(100.0).tail(5).dropna()
        if not chg_tail.empty:
            rec["min_ret_5d"] = round(float(chg_tail.min()), 2)
        if "volume" in grp.columns:
            vol_v = _safe_float(grp["volume"].iloc[-1])
            if vol_v is not None:
                rec["volume"] = vol_v
        if "amount" in grp.columns:
            amt_v = _safe_float(grp["amount"].iloc[-1])
            if amt_v is not None:
                rec["amount"] = amt_v
        if cc in res_sig_by_code:
            rec.update(res_sig_by_code[cc])
        tech[cc] = rec
    return tech


def compute_midterm_quality_trend_score(
    *,
    hard_quality_passed: bool,
    roe: Optional[float],
    np_growth: Optional[float],
    cashflow_to_assets: Optional[float],
    cur_price: float,
    ma5: Optional[float],
    ma10: Optional[float],
    ma20: Optional[float],
    ma20_slope_5d: Optional[float],
    strategy_tags: str,
    cmf20: Optional[float],
    conc90: Optional[float],
    bias_ma5_pct: float,
    model_rank_pct_ref: Optional[float],
) -> tuple[float, Dict[str, float]]:
    """四维 100 分中线质量+趋势确定性评分。"""
    # 1. 基本面质地 (0-30)
    f_score = 12.0 if hard_quality_passed else 0.0
    if roe is None:
        f_score += 4.0
    elif roe >= 15.0:
        f_score += 8.0
    elif roe >= 8.0:
        f_score += 6.0
    elif roe > 0.0:
        f_score += 4.0

    if np_growth is None:
        f_score += 2.5
    elif np_growth >= 20.0:
        f_score += 5.0
    elif np_growth >= 0.0:
        f_score += 3.0

    if cashflow_to_assets is None:
        f_score += 2.0
    elif cashflow_to_assets >= 0.05:
        f_score += 5.0
    elif cashflow_to_assets >= 0.0:
        f_score += 3.0
    elif cashflow_to_assets >= -0.04:
        f_score += 2.0

    # 2. 趋势与共振 (0-35)
    t_score = 0.0
    if ma20 is None or ma20 <= 0 or cur_price <= 0:
        t_score += 6.0
    elif cur_price >= ma20:
        t_score += 12.0

    if ma5 is not None and ma10 is not None and ma20 is not None and (ma5 > ma10 > ma20):
        t_score += 8.0

    if ma20_slope_5d is not None:
        if ma20_slope_5d > 0.0:
            t_score += 8.0
        elif ma20_slope_5d >= -0.005:
            t_score += 4.0
    elif ma20 is not None and cur_price >= ma20:
        t_score += 4.0

    if "🟢" in (strategy_tags or ""):
        t_score += 7.0
    elif "🟡" in (strategy_tags or ""):
        t_score += 4.0

    # 3. 资金与筹码 (0-20)
    c_score = 0.0
    if cmf20 is None:
        c_score += 5.0
    elif cmf20 >= 0.15:
        c_score += 14.0
    elif cmf20 >= 0.05:
        c_score += 11.0
    elif cmf20 >= 0.0:
        c_score += 8.0
    elif cmf20 >= -0.05:
        c_score += 5.0

    if conc90 is None:
        c_score += 3.0
    elif conc90 <= 0.066:
        c_score += 6.0
    elif conc90 <= 0.16:
        c_score += 4.0
    else:
        c_score += 1.0

    # 4. 买点与合规池模型参考 (0-15) — 模型分仅作加分参考，不再一票否决白马
    e_score = 0.0
    if -2.0 <= bias_ma5_pct <= 3.0:
        e_score += 8.0
    elif (-5.0 <= bias_ma5_pct < -2.0) or (3.0 < bias_ma5_pct <= 5.0):
        e_score += 5.0
    elif bias_ma5_pct > 5.0:
        e_score += 1.0
    else:
        e_score += 3.0

    if model_rank_pct_ref is not None:
        if model_rank_pct_ref <= 0.10:
            e_score += 7.0
        elif model_rank_pct_ref <= 0.30:
            e_score += 5.0
        elif model_rank_pct_ref <= 0.60:
            e_score += 3.0
        else:
            e_score += 1.0
    else:
        e_score += 1.0

    breakdown = {
        "fundamental": round(f_score, 1),
        "trend": round(t_score, 1),
        "capital": round(c_score, 1),
        "entry_model": round(e_score, 1),
    }
    total = round(min(100.0, f_score + t_score + c_score + e_score), 1)
    return total, breakdown


def evaluate_watchlist_ratings(
    *,
    watchlist_items: Optional[Dict[str, Dict[str, Any]]] = None,
    data_dir: Optional[str] = None,
    finance_dir: Optional[str] = None,
    candidates: Optional[List[Dict[str, Any]]] = None,
    waterfall: Optional[Dict[str, Any]] = None,
    cb_status: Optional[Dict[str, Any]] = None,
    risk_by_code: Optional[Dict[str, Dict[str, Any]]] = None,
    history_df: Optional[pd.DataFrame] = None,
    settings: Any = None,
    today_str: Optional[str] = None,
) -> Dict[str, Any]:
    """
    为观察池每只标的生成【四维 100 分中线质量+趋势评分】与 A/B/C/D 评级，并识别新晋升 A 级标的 (严格防刷屏)。
    """
    s = settings or get_settings()
    t_str = today_str or datetime.date.today().strftime("%Y-%m-%d")
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    items = watchlist_items if watchlist_items is not None else (load_watchlist(s).get("items") or {})
    if not items:
        return {"date": t_str, "market_light": "GREEN", "ratings": {}, "promoted_to_a": []}

    eff_data_dir = data_dir if data_dir is not None else s.DATA_DIR
    eff_fin_dir = finance_dir if finance_dir is not None else s.FINANCE_DIR
    portfolio_dir = getattr(s, "PORTFOLIO_DIR", "")

    if candidates is None and portfolio_dir:
        raw_cands = read_json_safe(os.path.join(portfolio_dir, "ai_candidates.json"), [])
        candidates = raw_cands if isinstance(raw_cands, list) else []
    cand_map: Dict[str, Dict[str, Any]] = {}
    for c_row in candidates or []:
        if isinstance(c_row, dict) and c_row.get("code"):
            cand_map[_norm_code(c_row["code"])] = c_row

    if waterfall is None and portfolio_dir:
        raw_wf = read_json_safe(os.path.join(portfolio_dir, "filter_waterfall.json"), {})
        waterfall = raw_wf if isinstance(raw_wf, dict) else {}
    model_total_raw = (waterfall or {}).get("total")
    try:
        model_total = int(model_total_raw) if model_total_raw and int(model_total_raw) > 0 else None
    except (TypeError, ValueError):
        model_total = None
    if model_total is None and cand_map:
        max_r = max((int(r.get("rank") or 0) for r in cand_map.values()), default=0)
        if max_r >= 500:
            model_total = max_r

    if cb_status is None:
        raw_cb = read_json_safe(os.path.join(getattr(s, "STORAGE_DIR", ""), "index_status.json"), {})
        cb_status = raw_cb if isinstance(raw_cb, dict) else {}
    ml = (cb_status or {}).get("market_light") if isinstance((cb_status or {}).get("market_light"), dict) else {}
    light = str(ml.get("light") or "GREEN").upper()
    freeze_buying = bool((cb_status or {}).get("freeze_buying", False)) or bool(ml.get("freeze_buying", False)) or light == "RED"
    cb_name = str((cb_status or {}).get("status") or "")
    sh_melted = bool(((cb_status or {}).get("sh_index") or {}).get("is_melted", False)) or cb_name == "PARTIAL_MELT_SH"
    cyb_melted = bool(((cb_status or {}).get("cyb_index") or {}).get("is_melted", False)) or cb_name == "PARTIAL_MELT_CYB"

    codes = [_norm_code(c) for c in items.keys() if str(c).strip()]

    df_hist = history_df
    if df_hist is None and eff_data_dir and os.path.exists(eff_data_dir):
        panel_file = os.path.join(eff_data_dir, "kline_panel.parquet")
        if os.path.exists(panel_file):
            try:
                from src.strategy.prediction_service import _load_codes_tail_for_chip_flow
                df_hist = _load_codes_tail_for_chip_flow(panel_file, codes, max_dates=75)
            except Exception as exc:
                logger.warning(f"[观察池评级] 流式读取 K 线面板失败: {exc}")
                df_hist = pd.DataFrame()
    if df_hist is None:
        df_hist = pd.DataFrame()

    tech_map = _compute_tail_tech_map(df_hist)
    chip_map = compute_local_chip_and_flow_for_panel(df_hist, codes) if not df_hist.empty else {}
    fin_map = _load_finance_latest_map(eff_fin_dir, codes)

    max_bias = float(getattr(s, "MAX_BIAS_MA5_PCT", 5.0))
    stop_pct = float(getattr(s, "STOP_LOSS_THRESHOLD", -0.08))
    max_price = float(getattr(s, "MAX_PRICE_LIMIT", 30.0))

    ratings: Dict[str, Dict[str, Any]] = {}
    promoted_to_a: List[Dict[str, Any]] = []

    for raw_c, w_item in items.items():
        c = _norm_code(raw_c)
        name = str(w_item.get("name") or c)
        ind = str(w_item.get("industry") or "其他")
        board = get_stock_board(c)
        cand = cand_map.get(c) or {}
        tech = tech_map.get(c) or {}
        chip = chip_map.get(c) or {}
        fin = fin_map.get(c) or {}

        row: Dict[str, Any] = {"code": c, "name": name, "industry": ind}
        for src_d in (cand, fin, tech):
            for k, v in src_d.items():
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    row[k] = v

        cur_price = _safe_float(w_item.get("current_price")) or _safe_float(tech.get("close")) or _safe_float(cand.get("price")) or _safe_float(w_item.get("watch_price")) or 0.0
        if cur_price > 0:
            row["price"] = cur_price
            row["close"] = cur_price

        # 12 项门禁无短路体检：股价上限与主线禁买创业板仅作提示，绝不将自选白马判 D
        diag = check_hard_filters(row, settings=s)
        allow_chi = bool(getattr(s, "ALLOW_CHINEXT", False))
        price_over_cap = False
        hard_quality_fails: List[str] = []
        for chk in diag.get("checks") or []:
            g_name = str(chk.get("gate") or "")
            g_stat = str(chk.get("status") or "")
            if g_name == "股价上限":
                if g_stat == "fail" or cur_price > max_price:
                    price_over_cap = True
            elif g_name == "板块准入" and board == "创业板" and not allow_chi:
                continue
            elif g_stat == "fail" or (g_name == "低价困境排雷" and g_stat == "missing"):
                r_txt = str(chk.get("reason") or g_name)
                hard_quality_fails.append(f"{g_name}({r_txt})")

        if cur_price > max_price:
            price_over_cap = True
        price_cap_hint = f"⚠️ 股价>{max_price:.0f}元(超5万小资金精细分仓上限)" if price_over_cap else ""
        gate_summary = "质量门禁全过" if not hard_quality_fails else f"拦截: {'；'.join(hard_quality_fails[:3])}"

        r_info = (risk_by_code or {}).get(c) or {}
        risk_ov = str(r_info.get("risk_override") or w_item.get("latest_risk_override") or cand.get("risk_override") or "PASS").upper()
        risk_reason = str(r_info.get("risk_reason") or w_item.get("latest_risk_summary") or cand.get("risk_reason") or "").strip()

        m_rank_raw = cand.get("rank") if cand.get("rank") is not None else w_item.get("model_rank")
        m_score_raw = cand.get("score") if cand.get("score") is not None else w_item.get("model_score")
        try:
            model_rank = int(m_rank_raw) if m_rank_raw is not None else None
        except (TypeError, ValueError):
            model_rank = None
        model_score = _safe_float(m_score_raw)
        model_rank_pct = None
        if model_rank is not None and model_total and model_total > 0:
            model_rank_pct = round(model_rank / float(model_total), 4)

        adm_rank_raw = cand.get("admitted_rank") if cand.get("admitted_rank") is not None else w_item.get("admitted_rank")
        adm_total_raw = cand.get("admitted_total") if cand.get("admitted_total") is not None else w_item.get("admitted_total")
        adm_pct_raw = cand.get("admitted_rank_pct") if cand.get("admitted_rank_pct") is not None else w_item.get("admitted_rank_pct")
        try:
            admitted_rank = int(adm_rank_raw) if adm_rank_raw is not None else None
        except (TypeError, ValueError):
            admitted_rank = None
        try:
            admitted_total = int(adm_total_raw) if adm_total_raw is not None else None
        except (TypeError, ValueError):
            admitted_total = None
        admitted_rank_pct = _safe_float(adm_pct_raw)
        if admitted_rank_pct is None and admitted_rank is not None and admitted_total and admitted_total > 0:
            admitted_rank_pct = round(admitted_rank / float(admitted_total), 4)

        sniper = compute_sniper_plan(row, stop_loss_pct=stop_pct, max_bias_ma5_pct=max_bias)
        ma5 = _safe_float(tech.get("close_ma5"))
        ma10 = _safe_float(tech.get("close_ma10"))
        ma20 = _safe_float(tech.get("ma20"))
        ma20_slope_5d = _safe_float(tech.get("ma20_slope_5d"))
        cmf20 = _safe_float(chip.get("cmf_20"))
        conc90 = _safe_float(chip.get("concentration_90"))
        chip_warn = str(chip.get("warning") or cand.get("chip_warning") or "")
        res_tags_list = compute_strategy_resonance_tags(row) if tech else []
        strategy_tags = (" ".join(res_tags_list) if res_tags_list else str(cand.get("strategy_tags") or "-")) or "-"
        bias_ma5_pct = float(sniper["bias_ma5_pct"])
        is_overheated = bool(sniper["is_overheated"])

        roe_val = _safe_float(fin.get("roe"))
        if roe_val is None:
            roe_val = _safe_float(cand.get("roe_ttm"))
        npg_val = _safe_float(fin.get("net_profit_growth"))
        if npg_val is None:
            npg_val = _safe_float(cand.get("np_growth"))
        cfa_val = _safe_float(fin.get("cashflow_to_assets"))
        if cfa_val is None:
            cfa_val = _safe_float(cand.get("cashflow_to_assets"))

        rank_pct_ref = admitted_rank_pct if admitted_rank_pct is not None else model_rank_pct
        midterm_score, score_breakdown = compute_midterm_quality_trend_score(
            hard_quality_passed=(len(hard_quality_fails) == 0),
            roe=roe_val,
            np_growth=npg_val,
            cashflow_to_assets=cfa_val,
            cur_price=cur_price,
            ma5=ma5,
            ma10=ma10,
            ma20=ma20,
            ma20_slope_5d=ma20_slope_5d,
            strategy_tags=strategy_tags,
            cmf20=cmf20,
            conc90=conc90,
            bias_ma5_pct=bias_ma5_pct,
            model_rank_pct_ref=rank_pct_ref,
        )

        # 双轨四级评级：不再被单一 5 日短线模型低排名一票降 C
        reasons: List[str] = []
        d_reasons: List[str] = []
        c_reasons: List[str] = []

        if risk_ov == "VETO_BUY":
            d_reasons.append(f"命中24h重大负向公告({risk_reason or 'VETO_BUY'})")
        if hard_quality_fails:
            d_reasons.append(f"未过质量门禁: {'；'.join(hard_quality_fails[:3])}")

        if freeze_buying:
            c_reasons.append("大盘红灯熔断(禁买防守)")
        elif cyb_melted and board == "创业板":
            c_reasons.append("创业板综指跌破20MA(板块熔断)")
        elif sh_melted and board == "沪主板":
            c_reasons.append("上证指数跌破20MA(板块熔断)")

        if ma20 is not None and ma20 > 0 and cur_price > 0 and cur_price < ma20:
            c_reasons.append(f"收盘破MA20(¥{cur_price:.2f}<¥{ma20:.2f})")
        if risk_ov == "DOWNGRADE_WATCH":
            c_reasons.append(f"24h一般负向舆情({risk_reason or 'DOWNGRADE_WATCH'})")
        if midterm_score < 55.0:
            c_reasons.append(f"中线综合分偏低({midterm_score:.1f}/100 < 55)")

        score_brief = (
            f"基本面{score_breakdown['fundamental']:.0f}/30 · "
            f"趋势{score_breakdown['trend']:.0f}/35 · "
            f"资金{score_breakdown['capital']:.0f}/20 · "
            f"买点模型{score_breakdown['entry_model']:.0f}/15"
        )

        if d_reasons:
            grade = "D"
            reasons = d_reasons
            advice = "🔴 不建议买入：触发硬性风险/质量拦截，维持回避"
        elif c_reasons:
            grade = "C"
            reasons = c_reasons + [f"中线评分 {midterm_score:.1f}/100 ({score_brief})"]
            advice = "🟡 观望等待：暂不急于建仓，等待趋势修复或环境转暖"
        else:
            ma20_ok = (ma20 is None) or (cur_price >= ma20)
            cmf_a_ok = (cmf20 is not None) and (cmf20 >= 0.0)
            chip_dispersed = (conc90 is not None and conc90 > CONC90_DISPERSED_THRESHOLD)

            if midterm_score >= 75.0 and ma20_ok and cmf_a_ok and not is_overheated and risk_ov == "PASS":
                grade = "A"
                reasons.append(f"中线综合分 {midterm_score:.1f}/100 ({score_brief})")
                reasons.append(f"站稳MA20、CMF20={cmf20:+.2f}资金流入且5日乖离({bias_ma5_pct:+.2f}%)未过热")
                if model_rank_pct is not None and model_rank_pct > 0.50:
                    reasons.append(f"注: 5日短线模型排#{model_rank}（偏好小盘反弹），中线质量趋势独立占优")
                if chip_dispersed:
                    reasons.append("⚠️筹码发散，严守止损")
                advice = f"🟢 建议关注买入 ({midterm_score:.0f}分)：理想狙击 ¥{sniper['ideal_buy']:.2f}，止损 ¥{sniper['stop_loss']:.2f}"
            else:
                grade = "B"
                reasons.append(f"中线综合分 {midterm_score:.1f}/100 ({score_brief})")
                if is_overheated:
                    reasons.append(f"短线5日乖离过热({bias_ma5_pct:+.2f}% > {max_bias:.1f}%)，不宜追高")
                if not cmf_a_ok:
                    cmf_msg = f"CMF20={cmf20:+.2f}<0" if cmf20 is not None else "CMF20缺失"
                    reasons.append(f"{cmf_msg}，等待资金确认")
                if chip_dispersed:
                    reasons.append("筹码发散，等待回踩企稳")
                advice = f"🔵 回踩狙击跟踪 ({midterm_score:.0f}分)：等待回踩 ¥{sniper['ideal_buy']:.2f} 关注（止损 ¥{sniper['stop_loss']:.2f}）"

        if price_cap_hint:
            advice = f"{advice} | {price_cap_hint}"

        rec_out = {
            "code": c,
            "name": name,
            "industry": ind,
            "board": board,
            "source": str(w_item.get("source") or "MANUAL"),
            "current_price": round(cur_price, 2) if cur_price > 0 else 0.0,
            "grade": grade,
            "grade_badge": _GRADE_BADGES[grade],
            "midterm_score": midterm_score,
            "score_breakdown": score_breakdown,
            "model_rank": model_rank,
            "model_total": model_total,
            "model_rank_pct": model_rank_pct,
            "admitted_rank": admitted_rank,
            "admitted_total": admitted_total,
            "admitted_rank_pct": admitted_rank_pct,
            "model_score": round(model_score, 4) if model_score is not None else None,
            "ideal_buy": sniper["ideal_buy"],
            "secondary_buy": sniper["secondary_buy"],
            "stop_loss": sniper["stop_loss"],
            "take_profit": sniper["take_profit"],
            "rr_ratio": sniper["rr_ratio"],
            "bias_ma5_pct": bias_ma5_pct,
            "ma20": round(ma20, 2) if ma20 is not None else None,
            "cmf20": round(cmf20, 4) if cmf20 is not None else None,
            "concentration_90": round(conc90, 4) if conc90 is not None else None,
            "chip_warning": chip_warn,
            "strategy_tags": strategy_tags,
            "price_cap_hint": price_cap_hint,
            "gate_summary": gate_summary,
            "grade_reasons": reasons,
            "advice": advice,
            "rated_at": now_str,
        }
        ratings[c] = rec_out

        old_grade = str(w_item.get("grade") or "").upper()
        old_alert_date = str(w_item.get("last_alerted_date") or "")
        if grade == "A" and old_grade != "A" and old_alert_date != t_str:
            promoted_to_a.append(rec_out)

    return {
        "date": t_str,
        "market_light": light,
        "ratings": ratings,
        "promoted_to_a": promoted_to_a,
    }


def evaluate_watchlist_intraday_sniper(
    watchlist_items: Dict[str, Dict[str, Any]],
    quotes: Dict[str, Dict[str, Any]],
    *,
    cb_status: Optional[Dict[str, Any]] = None,
    now_dt: Optional[datetime.datetime] = None,
    price_stale: bool = False,
) -> Dict[str, Any]:
    """
    观察池盘中实时跟踪与 4 门禁狙击触发/失效撤回状态机（仅只读评估，绝不改动实盘账本）:
    - IDLE -> ACTIVE_SNIPER: 非红灯/非板块熔断 + A/B级无重大利空 + 14:30前 + 报价有效 + stop_loss < 现价 <= ideal_buy*1.005 且日跌 > -4%
    - ACTIVE_SNIPER -> INVALIDATED_CHASE: 现价 > ideal_buy*1.02 或日涨 >= +5%（拉飞防追高）
    - ACTIVE_SNIPER -> INVALIDATED_BREAK: 现价 <= stop_loss 或日跌 <= -4% 或大盘/板块转熔断（破位/急跌防接飞刀）
    - 当日已失效后进入终态，绝不再反复触发或撤回。
    """
    dt = now_dt or datetime.datetime.now()
    today_str = dt.strftime("%Y-%m-%d")
    now_str = dt.strftime("%Y-%m-%d %H:%M:%S")

    cb = cb_status if isinstance(cb_status, dict) else {}
    ml_dict = cb.get("market_light") if isinstance(cb.get("market_light"), dict) else {}
    ml_light = str(ml_dict.get("light") or "GREEN").upper()
    freeze_buying = bool(cb.get("freeze_buying", False)) or ml_light == "RED"
    sh_melted = bool((cb.get("sh_index") or {}).get("is_melted", False))
    cyb_melted = bool((cb.get("cyb_index") or {}).get("is_melted", False))
    is_late_cutoff = (dt.hour > 14) or (dt.hour == 14 and dt.minute >= 30)

    q_norm: Dict[str, Dict[str, Any]] = {}
    for qk, qv in (quotes or {}).items():
        if isinstance(qv, dict):
            q_norm[_norm_code(qk)] = qv

    watchlist_details: List[Dict[str, Any]] = []
    trigger_alerts: List[Dict[str, Any]] = []
    invalidation_alerts: List[Dict[str, Any]] = []
    state_updates: Dict[str, Dict[str, Any]] = {}

    for raw_code, item in (watchlist_items or {}).items():
        if not isinstance(item, dict):
            continue
        code = _norm_code(raw_code)
        if not code:
            continue

        name = str(item.get("name") or code)
        industry = str(item.get("industry") or "其他")
        grade = str(item.get("grade") or "").upper()
        grade_badge = str(item.get("grade_badge") or _GRADE_BADGES.get(grade, "⚪ 待评级"))
        midterm_score = _safe_float(item.get("midterm_score"))
        price_cap_hint = str(item.get("price_cap_hint") or "")
        watch_price = _safe_float(item.get("watch_price")) or 0.0

        q = q_norm.get(code) or {}
        live_px = _safe_float(q.get("price")) or _safe_float(q.get("open"))
        quote_ok = (not price_stale) and (live_px is not None) and (live_px > 0)
        curr_price = float(live_px) if (live_px is not None and live_px > 0) else (_safe_float(item.get("current_price")) or 0.0)
        last_close = _safe_float(q.get("last_close")) or _safe_float(item.get("last_close")) or 0.0

        day_change_pct = round((curr_price - last_close) / last_close * 100.0, 2) if (last_close > 0 and curr_price > 0) else None
        watch_change_pct = round((curr_price - watch_price) / watch_price * 100.0, 2) if (watch_price > 0 and curr_price > 0) else 0.0

        ideal_buy = _safe_float(item.get("ideal_buy"))
        stop_loss = _safe_float(item.get("stop_loss"))
        entry_upper = round(ideal_buy * 1.005, 2) if (ideal_buy is not None and ideal_buy > 0) else None
        chase_cap = round(ideal_buy * 1.02, 2) if (ideal_buy is not None and ideal_buy > 0) else None
        dist_to_buy_pct = round((curr_price - ideal_buy) / ideal_buy * 100.0, 2) if (ideal_buy is not None and ideal_buy > 0 and curr_price > 0) else None

        board = get_stock_board(code)
        sector_melted = (cyb_melted and board == "创业板") or (sh_melted and board == "沪主板")
        market_blocked = freeze_buying or sector_melted
        risk_ov = str(item.get("latest_risk_override") or "PASS").upper()
        grade_eligible = (grade in ("A", "B")) and (risk_ov != "VETO_BUY")

        is_broken_or_crash = (
            (stop_loss is not None and stop_loss > 0 and curr_price > 0 and curr_price <= stop_loss)
            or (day_change_pct is not None and day_change_pct <= -4.0)
        )
        is_chased = (
            (chase_cap is not None and curr_price > chase_cap)
            or (day_change_pct is not None and day_change_pct >= 5.0)
        )
        in_sniper_zone = (
            quote_ok
            and (entry_upper is not None)
            and (curr_price <= entry_upper)
            and (not is_broken_or_crash)
        )

        same_day = str(item.get("intraday_sniper_date") or "") == today_str
        prev_state = str(item.get("intraday_sniper_state") or "IDLE") if same_day else "IDLE"
        new_state = prev_state
        trigger_price = _safe_float(item.get("intraday_sniper_trigger_price")) if prev_state != "IDLE" else None

        if prev_state == "IDLE" and quote_ok and (not market_blocked) and grade_eligible and (not is_late_cutoff) and in_sniper_zone:
            new_state = "ACTIVE_SNIPER"
            trigger_price = round(curr_price, 2)
            trig_reason = (
                f"现价 ¥{curr_price:.2f} 落入理想狙击区（有效上限 ¥{entry_upper:.2f}），"
                f"大盘 {ml_light} 允许关注，评级 {grade_badge}"
            )
            trig_payload = {
                "code": code,
                "name": name,
                "industry": industry,
                "grade": grade,
                "grade_badge": grade_badge,
                "midterm_score": midterm_score,
                "current_price": round(curr_price, 2),
                "last_close": round(last_close, 2) if last_close > 0 else None,
                "day_change_pct": day_change_pct,
                "ideal_buy": round(ideal_buy, 2) if ideal_buy else None,
                "entry_upper": entry_upper,
                "chase_cap": chase_cap,
                "stop_loss": round(stop_loss, 2) if stop_loss else None,
                "trigger_price": trigger_price,
                "market_light": ml_light,
                "price_cap_hint": price_cap_hint,
                "reason": trig_reason,
                "timestamp": now_str,
            }
            trigger_alerts.append(trig_payload)
            state_updates[code] = {
                "intraday_sniper_date": today_str,
                "intraday_sniper_state": new_state,
                "intraday_sniper_trigger_price": trigger_price,
                "intraday_sniper_triggered_at": now_str,
                "intraday_sniper_invalidated_at": "",
                "intraday_sniper_reason": trig_reason,
                "last_close": round(last_close, 2) if last_close > 0 else None,
                "day_change_pct": day_change_pct,
            }
        elif prev_state == "ACTIVE_SNIPER" and quote_ok and is_chased:
            new_state = "INVALIDATED_CHASE"
            parts: List[str] = []
            if chase_cap is not None and curr_price > chase_cap:
                parts.append(f"现价 ¥{curr_price:.2f} 已涨超防追高上限 ¥{chase_cap:.2f}（较狙击价 +2%）")
            if day_change_pct is not None and day_change_pct >= 5.0:
                parts.append(f"日内涨幅已达 {day_change_pct:+.2f}%（>= +5%）")
            inv_reason = "，".join(parts) + "，盈亏比已恶化，早先提醒作废，切勿追高！"
            invalidation_alerts.append({
                "code": code,
                "name": name,
                "industry": industry,
                "grade": grade,
                "grade_badge": grade_badge,
                "midterm_score": midterm_score,
                "current_price": round(curr_price, 2),
                "day_change_pct": day_change_pct,
                "trigger_price": trigger_price,
                "ideal_buy": round(ideal_buy, 2) if ideal_buy else None,
                "chase_cap": chase_cap,
                "stop_loss": round(stop_loss, 2) if stop_loss else None,
                "invalidation_type": "已拉高勿追",
                "market_light": ml_light,
                "reason": inv_reason,
                "timestamp": now_str,
            })
            state_updates[code] = {
                "intraday_sniper_date": today_str,
                "intraday_sniper_state": new_state,
                "intraday_sniper_trigger_price": trigger_price,
                "intraday_sniper_invalidated_at": now_str,
                "intraday_sniper_reason": inv_reason,
                "last_close": round(last_close, 2) if last_close > 0 else None,
                "day_change_pct": day_change_pct,
            }
        elif prev_state == "ACTIVE_SNIPER" and quote_ok and (is_broken_or_crash or market_blocked):
            new_state = "INVALIDATED_BREAK"
            parts = []
            if stop_loss is not None and stop_loss > 0 and curr_price <= stop_loss:
                parts.append(f"现价 ¥{curr_price:.2f} 跌破参考止损 ¥{stop_loss:.2f}")
            if day_change_pct is not None and day_change_pct <= -4.0:
                parts.append(f"日内急跌 {day_change_pct:+.2f}%（<= -4%）")
            if market_blocked:
                parts.append("大盘/对应板块转入熔断禁买")
            inv_reason = "，".join(parts) + "，盘面承接失效，早先提醒作废，切勿抄底接飞刀！"
            invalidation_alerts.append({
                "code": code,
                "name": name,
                "industry": industry,
                "grade": grade,
                "grade_badge": grade_badge,
                "midterm_score": midterm_score,
                "current_price": round(curr_price, 2),
                "day_change_pct": day_change_pct,
                "trigger_price": trigger_price,
                "ideal_buy": round(ideal_buy, 2) if ideal_buy else None,
                "chase_cap": chase_cap,
                "stop_loss": round(stop_loss, 2) if stop_loss else None,
                "invalidation_type": "破位/急跌勿接",
                "market_light": ml_light,
                "reason": inv_reason,
                "timestamp": now_str,
            })
            state_updates[code] = {
                "intraday_sniper_date": today_str,
                "intraday_sniper_state": new_state,
                "intraday_sniper_trigger_price": trigger_price,
                "intraday_sniper_invalidated_at": now_str,
                "intraday_sniper_reason": inv_reason,
                "last_close": round(last_close, 2) if last_close > 0 else None,
                "day_change_pct": day_change_pct,
            }

        if not quote_ok:
            status_tag = "⚪ 报价未更新"
        elif freeze_buying:
            status_tag = "🚫 红灯禁买"
        elif sector_melted:
            status_tag = "🚫 板块熔断禁买"
        elif grade == "D" or risk_ov == "VETO_BUY":
            status_tag = "🔴 D级回避"
        elif grade == "C":
            status_tag = "🟡 C级观望"
        elif grade not in ("A", "B"):
            status_tag = "⚪ 待盘后评级"
        elif new_state == "INVALIDATED_BREAK" or is_broken_or_crash:
            status_tag = "⛔ 破位/急跌勿接"
        elif new_state == "INVALIDATED_CHASE" or is_chased:
            status_tag = "⚠️ 已拉高勿追"
        elif is_late_cutoff:
            status_tag = "⌛ 尾盘窗口已过"
        elif in_sniper_zone:
            status_tag = "🎯 仍在狙击区" if new_state == "ACTIVE_SNIPER" else "🎯 落入狙击区"
        else:
            status_tag = "👀 跟踪中"

        watchlist_details.append({
            "code": code,
            "name": name,
            "industry": industry,
            "grade": grade,
            "grade_badge": grade_badge,
            "midterm_score": midterm_score,
            "current_price": round(curr_price, 2) if curr_price > 0 else 0.0,
            "day_change_pct": day_change_pct,
            "watch_change_pct": watch_change_pct,
            "ideal_buy": round(ideal_buy, 2) if ideal_buy else None,
            "stop_loss": round(stop_loss, 2) if stop_loss else None,
            "dist_to_buy_pct": dist_to_buy_pct,
            "sniper_state": new_state,
            "status_tag": status_tag,
            "quote_ok": quote_ok,
        })

    return {
        "market_light": ml_light,
        "watchlist_details": watchlist_details,
        "trigger_alerts": trigger_alerts,
        "invalidation_alerts": invalidation_alerts,
        "state_updates": state_updates,
    }
