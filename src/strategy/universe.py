from __future__ import annotations

import re
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.config import get_settings

_ST_NAME_RE = re.compile(r"(?:ST|\*ST|退|PT)", re.IGNORECASE)
_MAINBOARD_PREFIXES = ("600", "601", "603", "605", "000", "001", "002", "003")
_CHINEXT_PREFIXES = ("300", "301")
_ALLOWED_PREFIXES = _MAINBOARD_PREFIXES + _CHINEXT_PREFIXES
_FINANCIAL_DEBT_EXEMPT_INDUSTRIES = frozenset({"银行", "非银金融"})


def _allowed_prefixes(settings=None) -> tuple[str, ...]:
    s = settings or get_settings()
    return (_MAINBOARD_PREFIXES + _CHINEXT_PREFIXES) if bool(getattr(s, "ALLOW_CHINEXT", False)) else _MAINBOARD_PREFIXES


def _is_financial_debt_exempt(industry: Any) -> bool:
    """银行/非银金融行业因吸收存款与金融负债结构固有高负债率，豁免通用 70% 上限。"""
    return str(industry or "").strip() in _FINANCIAL_DEBT_EXEMPT_INDUSTRIES


def _is_chinext_or_star(code: Any) -> bool:
    """创业板/科创板 20% 涨跌幅板块标识。"""
    clean = str(code or "").split(".")[0].strip()
    return clean.startswith(("300", "301", "688"))


def _parse_optional_float(val: Any) -> Optional[float]:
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


def get_stock_board(code: str) -> str:
    """
    根据股票代码前缀识别所属交易板块:
    - 600, 601, 603, 605: 沪市主板 (沪A)
    - 000, 001, 002, 003: 深市主板 (深A)
    - 300, 301: 创业板
    - 688: 科创板 (50万门槛)
    - 4, 8, 9: 北交所 (50万门槛)
    """
    clean_code = str(code).split(".")[0].strip()
    if clean_code.startswith(("600", "601", "603", "605")):
        return "沪主板"
    elif clean_code.startswith(("000", "001", "002", "003")):
        return "深主板"
    elif clean_code.startswith(("300", "301")):
        return "创业板"
    elif clean_code.startswith("688"):
        return "科创板"
    elif clean_code.startswith(("4", "8", "9")):
        return "北交所"
    return "其他"


def _is_st_name(name: Any) -> bool:
    return bool(_ST_NAME_RE.search(str(name or "").strip()))


def _gate_masks(df: pd.DataFrame, settings=None) -> Dict[str, pd.Series]:
    settings = settings or get_settings()
    strict_fin = bool(getattr(settings, "STRICT_MISSING_FINANCIALS", True))
    idx = df.index

    # 门禁 0: 交易板块准入（默认仅沪深主板，可通过 ALLOW_CHINEXT=true 开启创业板）
    codes = df["code"].astype(str).str.split(".").str[0].str.strip()
    g0 = codes.str.startswith(_allowed_prefixes(settings))

    # 门禁 1: 股价 <= 30.0 元（>0）
    price_col = pd.to_numeric(df.get("price", df.get("close")), errors="coerce")
    g1 = price_col.notna() & (price_col > 0.0) & (price_col <= settings.MAX_PRICE_LIMIT)

    # 门禁 1b: 分层低价困境排雷（S9: <2.0 元硬拦截；2.0~3.0 元须 ROE > 0）
    min_p = float(getattr(settings, "MIN_PRICE_LIMIT", 2.0))
    low_roe_lim = float(getattr(settings, "LOW_PRICE_ROE_CHECK_LIMIT", 3.0))
    ge_min = price_col.notna() & (price_col >= min_p)
    if "roe" in df.columns:
        roe_s = pd.to_numeric(df["roe"], errors="coerce")
        roe_pos = roe_s.notna() & (roe_s > 0.0)
    else:
        roe_pos = pd.Series(False, index=idx)
    g_low_price = ge_min & ((price_col >= low_roe_lim) | roe_pos)

    # 门禁 2: 流动性末位淘汰（剔除近 20 日日均成交额后 15%，缺失不放行）
    if "amount_20d_rank_pct" in df.columns:
        amt_rank = pd.to_numeric(df["amount_20d_rank_pct"], errors="coerce")
        g2 = amt_rank.notna() & (amt_rank <= 0.85)
    else:
        g2 = pd.Series(False, index=idx)

    # 门禁 3: 上市满 180 个交易日（缺失不放行）
    if "list_days" in df.columns:
        ld = pd.to_numeric(df["list_days"], errors="coerce")
        g3 = ld.notna() & (ld >= 180)
    else:
        g3 = pd.Series(False, index=idx)

    # 门禁 4: 风险状态一票否决（ST/*ST/退市/连续跌停/停牌）
    st_flag = df["is_st"].fillna(False).astype(bool) if "is_st" in df.columns else pd.Series(False, index=idx)
    name_st = df["name"].apply(_is_st_name) if "name" in df.columns else pd.Series(False, index=idx)
    down_lim = (
        df["is_consecutive_down_limit"].fillna(False).astype(bool)
        if "is_consecutive_down_limit" in df.columns
        else pd.Series(False, index=idx)
    )
    susp = pd.Series(False, index=idx)
    if "volume" in df.columns:
        susp = susp | (pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) <= 0.0)
    if "amount" in df.columns:
        susp = susp | (pd.to_numeric(df["amount"], errors="coerce").fillna(0.0) <= 0.0)
    if "is_suspended" in df.columns:
        susp = susp | df["is_suspended"].fillna(False).astype(bool)
    g4 = (~st_flag) & (~name_st) & (~down_lim) & (~susp)

    # 门禁 5: 剔除近 5 日振幅前 5% 标的（缺失不放行）
    if "amplitude_5d_rank_pct" in df.columns:
        amp_rank = pd.to_numeric(df["amplitude_5d_rank_pct"], errors="coerce")
        g5 = amp_rank.notna() & (amp_rank > 0.05)
    else:
        g5 = pd.Series(False, index=idx)

    # 门禁 5b: 近 5 日单日巨阴拦截（主板 <= -9.5% / 创业板 <= -11.5%，缺失中性放行）
    main_crash_thr = float(getattr(settings, "CRASH_BAR_5D_MAIN_PCT", -9.5))
    chi_crash_thr = float(getattr(settings, "CRASH_BAR_5D_CHINEXT_PCT", -11.5))
    if "min_ret_5d" in df.columns:
        mr5 = pd.to_numeric(df["min_ret_5d"], errors="coerce")
        thr_arr = np.where(codes.str.startswith(("300", "301", "688")), chi_crash_thr, main_crash_thr)
        g_crash5 = mr5.isna() | (mr5 > thr_arr)
    else:
        g_crash5 = pd.Series(True, index=idx)

    # 门禁 6: 资产负债率 <= 70%（银行/非银金融行业豁免）
    if "debt_to_assets" in df.columns:
        debt = pd.to_numeric(df["debt_to_assets"], errors="coerce")
        g6 = (debt <= settings.MAX_DEBT_RATIO) if not strict_fin else (debt.notna() & (debt <= settings.MAX_DEBT_RATIO))
        if not strict_fin:
            g6 = g6.fillna(True)
    else:
        g6 = pd.Series(not strict_fin, index=idx)
    if "industry" in df.columns:
        g6 = g6 | df["industry"].apply(_is_financial_debt_exempt)

    # 门禁 7: 商誉占净资产 <= 30%
    if "goodwill_to_net_assets" in df.columns:
        gw = pd.to_numeric(df["goodwill_to_net_assets"], errors="coerce")
        g7 = (gw <= settings.MAX_GOODWILL_RATIO) if not strict_fin else (gw.notna() & (gw <= settings.MAX_GOODWILL_RATIO))
        if not strict_fin:
            g7 = g7.fillna(True)
    else:
        g7 = pd.Series(not strict_fin, index=idx)

    # 门禁 8: 剔除连续亏损标的
    if "is_consecutive_loss" in df.columns:
        g8 = ~df["is_consecutive_loss"].fillna(False).astype(bool)
    else:
        g8 = pd.Series(True, index=idx)

    # 门禁 9: 经营现金流质量 (PIT 经营现金流/总资产 >= -4%，缺失中性放行)
    min_cfa = float(getattr(settings, "MIN_CASHFLOW_TO_ASSETS", -0.04))
    if "cashflow_to_assets" in df.columns:
        cfa = pd.to_numeric(df["cashflow_to_assets"], errors="coerce")
        g9 = cfa.isna() | (cfa >= min_cfa)
    else:
        g9 = pd.Series(True, index=idx)

    return {
        "board_gate": g0,
        "price_gate": g1,
        "low_price_distress_gate": g_low_price,
        "liquidity_gate": g2,
        "list_days_gate": g3,
        "risk_status_gate": g4,
        "amplitude_gate": g5,
        "crash_bar_5d_gate": g_crash5,
        "debt_ratio_gate": g6,
        "goodwill_gate": g7,
        "consecutive_loss_gate": g8,
        "cashflow_quality_gate": g9,
    }


def apply_universe_admission_gates(df: pd.DataFrame) -> pd.DataFrame:
    """
    FR-02: 9 重物理与财务质地事前准入硬过滤 (v6 沪深主板 + 创业板)
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=df.columns if df is not None else [])
    masks = _gate_masks(df)
    combined = pd.Series(True, index=df.index)
    for m in masks.values():
        combined = combined & m

    filtered_df = df[combined].copy()
    if not filtered_df.empty and "board" not in filtered_df.columns:
        filtered_df["board"] = filtered_df["code"].apply(get_stock_board)
    return filtered_df.reset_index(drop=True)


def hard_filter_waterfall(df: pd.DataFrame) -> Dict[str, Any]:
    """
    各门禁淘汰漏斗统计（用于 Web Tab 3 透明度诊断）。
    """
    if df is None or df.empty:
        return {"total": 0, "admitted": 0, "stages": []}
    masks = _gate_masks(df)
    cum = pd.Series(True, index=df.index)
    stages: List[Dict[str, Any]] = []
    for name, m in masks.items():
        prev_cnt = int(cum.sum())
        cum = cum & m
        after_cnt = int(cum.sum())
        stages.append({
            "gate": name,
            "remaining": after_cnt,
            "dropped": prev_cnt - after_cnt,
        })
    return {"total": int(len(df)), "admitted": int(cum.sum()), "stages": stages}


def check_hard_filters(row: Dict[str, Any], settings=None) -> Dict[str, Any]:
    """
    单股 9 项准入门禁“Check-Ticker”无短路体检器（吸收 DSA filter.py）：
    独立检验全部 9 项条件，明确区分 pass / fail / missing，绝不因为第一项失败而跳过后续诊断。
    """
    settings = settings or get_settings()
    strict_fin = bool(getattr(settings, "STRICT_MISSING_FINANCIALS", True))
    code = str(row.get("code", "")).split(".")[0].strip()
    name = str(row.get("name", ""))
    board = get_stock_board(code)

    checks: List[Dict[str, Any]] = []

    def _add(gate: str, field: str, threshold: str, cur_val: Any, status: str, reason: str = ""):
        checks.append({
            "gate": gate,
            "field": field,
            "threshold": threshold,
            "current_value": cur_val,
            "status": status,
            "passed": status == "pass",
            "reason": reason,
        })

    # 0. 板块
    allow_chi = bool(getattr(settings, "ALLOW_CHINEXT", False))
    b_ok = code.startswith(_allowed_prefixes(settings))
    board_thr = "沪主板/深主板/创业板" if allow_chi else "沪主板/深主板"
    if b_ok:
        b_reason = ""
    elif board == "创业板" and not allow_chi:
        b_reason = "当前主线策略仅准入沪深主板(ALLOW_CHINEXT=false)"
    else:
        b_reason = f"{board}需50万门槛或非A股主板"
    _add("板块准入", "board", board_thr, board, "pass" if b_ok else "fail", b_reason)

    # 1. 股价上限
    p_raw = row.get("price", row.get("close"))
    try:
        p_val = float(p_raw) if p_raw is not None else None
    except (TypeError, ValueError):
        p_val = None
    if p_val is None or pd.isna(p_val):
        _add("股价上限", "price", f"<= {settings.MAX_PRICE_LIMIT}", None, "missing", "缺少现价")
    else:
        p_ok = 0 < p_val <= settings.MAX_PRICE_LIMIT
        _add("股价上限", "price", f"<= {settings.MAX_PRICE_LIMIT}", round(p_val, 2), "pass" if p_ok else "fail", "" if p_ok else f"超上限 {settings.MAX_PRICE_LIMIT}")

    # 1b. 分层低价困境排雷 (S9)
    min_p = float(getattr(settings, "MIN_PRICE_LIMIT", 2.0))
    low_roe_lim = float(getattr(settings, "LOW_PRICE_ROE_CHECK_LIMIT", 3.0))
    lp_thr = f">= {min_p:.1f}元 ({min_p:.1f}~{low_roe_lim:.1f}元需ROE>0)"
    if p_val is None or pd.isna(p_val):
        _add("低价困境排雷", "low_price_distress", lp_thr, None, "missing", "缺少现价")
    elif p_val < min_p:
        _add("低价困境排雷", "low_price_distress", lp_thr, round(p_val, 2), "fail", f"低价面值风险({p_val:.2f}元 < {min_p:.1f}元)")
    elif p_val < low_roe_lim:
        roe_v = _parse_optional_float(row.get("roe"))
        if roe_v is None:
            roe_v = _parse_optional_float(row.get("roe_ttm"))
        if roe_v is None:
            _add("低价困境排雷", "low_price_distress", lp_thr, round(p_val, 2), "missing", f"低价区({p_val:.2f}元<{low_roe_lim:.1f}元)缺ROE")
        elif roe_v <= 0.0:
            _add("低价困境排雷", "low_price_distress", lp_thr, f"{p_val:.2f}元/ROE={roe_v:.2f}%", "fail", f"低价亏损股({p_val:.2f}元, ROE={roe_v:.2f}%<=0)")
        else:
            _add("低价困境排雷", "low_price_distress", lp_thr, f"{p_val:.2f}元/ROE={roe_v:.2f}%", "pass", f"低价盈利放行(ROE={roe_v:.2f}%>0)")
    else:
        _add("低价困境排雷", "low_price_distress", lp_thr, round(p_val, 2), "pass", "")

    # 2. 流动性末位淘汰
    liq_raw = row.get("amount_20d_rank_pct")
    if liq_raw is None or pd.isna(liq_raw):
        _add("20日流动性", "amount_20d_rank_pct", "<= 0.85", None, "missing", "缺少20日成交额分位")
    else:
        liq = float(liq_raw)
        _add("20日流动性", "amount_20d_rank_pct", "<= 0.85", round(liq, 3), "pass" if liq <= 0.85 else "fail", "" if liq <= 0.85 else "处于末15%流动性枯竭区")

    # 3. 上市天数
    ld_raw = row.get("list_days")
    if ld_raw is None or pd.isna(ld_raw):
        _add("上市年限", "list_days", ">= 180", None, "missing", "缺少上市天数")
    else:
        ld = int(float(ld_raw))
        _add("上市年限", "list_days", ">= 180", ld, "pass" if ld >= 180 else "fail", "" if ld >= 180 else "次新股(<180日)")

    def _is_truthy_flag(val: Any) -> bool:
        return val is not None and not pd.isna(val) and bool(val)

    # 4. 风险状态 (ST/停牌/跌停)
    st_bad = (
        _is_truthy_flag(row.get("is_st"))
        or _is_st_name(name)
        or _is_truthy_flag(row.get("is_consecutive_down_limit"))
        or _is_truthy_flag(row.get("is_suspended"))
    )
    for num_field in ("volume", "amount"):
        if num_field in row:
            raw_v = row.get(num_field)
            if raw_v is None or pd.isna(raw_v):
                st_bad = True
            else:
                try:
                    if float(raw_v) <= 0:
                        st_bad = True
                except (TypeError, ValueError):
                    st_bad = True
    _add("风险状态/停牌", "is_st / volume", "非ST/非退市/非连跌停/正常交易", "异常" if st_bad else "正常", "fail" if st_bad else "pass", "命中ST/退市/跌停/停牌" if st_bad else "")

    # 5. 5日振幅
    amp_raw = row.get("amplitude_5d_rank_pct")
    if amp_raw is None or pd.isna(amp_raw):
        _add("5日极端振幅", "amplitude_5d_rank_pct", "> 0.05", None, "missing", "缺少5日振幅分位")
    else:
        amp = float(amp_raw)
        _add("5日极端振幅", "amplitude_5d_rank_pct", "> 0.05", round(amp, 3), "pass" if amp > 0.05 else "fail", "" if amp > 0.05 else "近5日振幅前5%过热")

    # 5b. 近5日单日巨阴拦截（缺失中性放行）
    main_crash_thr = float(getattr(settings, "CRASH_BAR_5D_MAIN_PCT", -9.5))
    chi_crash_thr = float(getattr(settings, "CRASH_BAR_5D_CHINEXT_PCT", -11.5))
    crash_thr = chi_crash_thr if _is_chinext_or_star(code) else main_crash_thr
    mr5_v = _parse_optional_float(row.get("min_ret_5d"))
    if mr5_v is None:
        _add("5日单日巨阴", "min_ret_5d", f"> {crash_thr:.1f}%", None, "pass", "缺失(中性放行)")
    elif mr5_v <= crash_thr:
        _add("5日单日巨阴", "min_ret_5d", f"> {crash_thr:.1f}%", round(mr5_v, 2), "fail", f"近5日现单日巨阴({mr5_v:.2f}% <= {crash_thr:.1f}%)")
    else:
        _add("5日单日巨阴", "min_ret_5d", f"> {crash_thr:.1f}%", round(mr5_v, 2), "pass", "")

    # 6. 资产负债率（银行/非银金融行业豁免 70% 上限）
    debt_raw = row.get("debt_to_assets")
    if _is_financial_debt_exempt(row.get("industry")):
        try:
            dv_disp = round(float(debt_raw), 3) if debt_raw is not None and not pd.isna(debt_raw) else None
        except (TypeError, ValueError):
            dv_disp = None
        _add("资产负债率", "debt_to_assets", "金融业豁免", dv_disp, "pass", "银行/非银金融行业固有高负债，豁免70%上限")
    elif debt_raw is None or pd.isna(debt_raw):
        _add("资产负债率", "debt_to_assets", f"<= {settings.MAX_DEBT_RATIO}", None, "missing" if strict_fin else "pass", "缺少资产负债率" if strict_fin else "")
    else:
        dv = float(debt_raw)
        _add("资产负债率", "debt_to_assets", f"<= {settings.MAX_DEBT_RATIO}", round(dv, 3), "pass" if dv <= settings.MAX_DEBT_RATIO else "fail", "" if dv <= settings.MAX_DEBT_RATIO else "高负债暴雷风险")

    # 7. 商誉占比
    gw_raw = row.get("goodwill_to_net_assets")
    if gw_raw is None or pd.isna(gw_raw):
        _add("商誉占净资产", "goodwill_to_net_assets", f"<= {settings.MAX_GOODWILL_RATIO}", None, "missing" if strict_fin else "pass", "缺少商誉指标" if strict_fin else "")
    else:
        gv = float(gw_raw)
        _add("商誉占净资产", "goodwill_to_net_assets", f"<= {settings.MAX_GOODWILL_RATIO}", round(gv, 3), "pass" if gv <= settings.MAX_GOODWILL_RATIO else "fail", "" if gv <= settings.MAX_GOODWILL_RATIO else "高商誉减值风险")

    # 8. 连续亏损
    loss_bad = _is_truthy_flag(row.get("is_consecutive_loss"))
    _add("连续亏损排雷", "is_consecutive_loss", "False", loss_bad, "fail" if loss_bad else "pass", "连续亏损垃圾股" if loss_bad else "")

    # 9. 经营现金流质量 (PIT cashflow_to_assets >= -0.04，缺失中性放行)
    min_cfa = float(getattr(settings, "MIN_CASHFLOW_TO_ASSETS", -0.04))
    cfa_raw = row.get("cashflow_to_assets")
    if cfa_raw is None or pd.isna(cfa_raw):
        _add("经营现金流质量", "cashflow_to_assets", f">= {min_cfa:.2f}", None, "pass", "缺失(中性放行)")
    else:
        cfa_v = float(cfa_raw)
        cfa_ok = cfa_v >= min_cfa
        _add(
            "经营现金流质量",
            "cashflow_to_assets",
            f">= {min_cfa:.2f}",
            round(cfa_v, 4),
            "pass" if cfa_ok else "fail",
            "" if cfa_ok else f"经营现金流失血({cfa_v*100:.1f}% < {min_cfa*100:.0f}%)",
        )

    overall_passed = all(c["passed"] for c in checks)
    return {
        "code": code,
        "name": name,
        "board": board,
        "passed": overall_passed,
        "checks": checks,
    }
