"""
本地高内存 PC 完整 10 门禁 6 变体精细消融实验脚本 (零线上影响，绝不覆盖 lgb_model.txt):
在真实 10 道门禁 + 5 日乖离 <= 5% + Top-2 跨行业互斥 + Top-8/Top-15 缓冲带 + 双边成本 + -8% 止损口径下，
拆解对比 6 个变体 (2022-2026 OOS, 240 周):
- A0_V1_baseline:    原线上逻辑 (45特征、含二值Z-Score、未对齐行业、全池未过滤、alpha=0.9)
- A1_V1_bugfix_only: 仅修3项纯Bug (跳过二值Z-Score + 对齐申万行业 + 过滤可交易训练池)，保留原特征与 alpha=0.9
- A2_V2_clean_a09:   V2 去量纲特征 (41特征) + 3项Bug修复 + Huber alpha=0.9 (保留头部弹性)
- A3_V2_clean_a005:  同 A2，仅将 Huber alpha 改为 0.05
- A4_V2_neutral_a09: V2 去量纲 + 规模中性化标签 + Huber alpha=0.9
- A5_V2_neutral_a005: V2 去量纲 + 规模中性化标签 + Huber alpha=0.05

输出报告: storage/models/ab_ablation_10gate_report.json
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_model import build_forward_target
from src.config import get_settings
from src.factors.alpha158 import MODEL_EXCLUDED_RAW_SCALE_COLS, compute_alpha_features
from src.factors.fundamental import merge_fundamental_features
from src.models.lgb_model import cross_sectional_standardize


def _std_single_series(s: pd.Series, dates: pd.Series) -> pd.Series:
    sv = pd.to_numeric(s, errors="coerce").astype(np.float32)
    g_key = dates.reset_index(drop=True)
    cnt = sv.groupby(g_key, sort=False).transform("count")
    enough = cnt >= 3
    med = sv.groupby(g_key, sort=False).transform("median")
    mad = (sv - med).abs().groupby(g_key, sort=False).transform("median")
    clip_mask = enough & (mad > 1e-12)
    upper = med + np.float32(5.0 * 1.4826) * mad
    lower = med - np.float32(5.0 * 1.4826) * mad
    s_clip = sv.where(~clip_mask, sv.clip(lower=lower, upper=upper))
    mean_s = s_clip.groupby(g_key, sort=False).transform("mean")
    std_s = s_clip.groupby(g_key, sort=False).transform("std")
    z_mask = enough & (std_s > 1e-12)
    return ((s_clip - mean_s) / std_s).where(z_mask, s_clip).astype(np.float32)


def _eval_weekly_portfolio_10gate(
    pred_df: pd.DataFrame,
    raw_meta: pd.DataFrame,
    target_cost: float = 0.0025,
) -> Dict[str, Any]:
    """1:1 复刻实盘口径：完整 10 门禁 + 5日乖离<=5% + Top-2 跨行业 + Top-8/15 缓冲带 + -8% 止损 + 双边成本。"""
    merged = pred_df.merge(raw_meta, on=["code", "date"], how="left")
    all_dates = sorted(merged["date"].unique())
    if len(all_dates) < 10:
        return {}
    rebal_dates = all_dates[::5]

    held: List[str] = []
    equity = 1.0
    curve = [1.0]
    turnovers = []
    n_picks_total = 0

    for dt in rebal_dates:
        day = merged[merged["date"] == dt]
        if day.empty:
            continue
        day = day.sort_values("pred", ascending=False).reset_index(drop=True)
        day["rank"] = np.arange(1, len(day) + 1)

        adm = day[day["is_admitted_10gate"] & day["bias_ok"] & day["ret_5d_fwd"].notna()]
        if adm.empty:
            curve.append(equity)
            continue

        rank_map = dict(zip(adm["code"].tolist(), adm["rank"].tolist()))
        ind_map = dict(zip(adm["code"].tolist(), adm["industry"].tolist()))
        ret_map = dict(zip(adm["code"].tolist(), adm["ret_5d_fwd"].tolist()))

        # 缓冲带：保留仍在 Top-15 合规池的持仓，不足 2 只跨行业递补
        new_held = [c for c in held if c in rank_map and rank_map[c] <= 15]
        used_inds = {ind_map.get(c, "其他") for c in new_held}
        if len(new_held) < 2:
            for c, ind in zip(adm["code"].tolist(), adm["industry"].tolist()):
                if c in new_held or ind in used_inds:
                    continue
                new_held.append(c)
                used_inds.add(ind)
                if len(new_held) >= 2:
                    break

        if not new_held:
            curve.append(equity)
            continue

        n_picks_total += len(new_held)
        sold = set(held) - set(new_held)
        bought = set(new_held) - set(held)
        turnover = (len(sold) + len(bought)) / 4.0
        turnovers.append(turnover)

        gross_ret = float(np.mean([max(-0.08, float(ret_map[c])) for c in new_held]))
        net_ret = gross_ret - turnover * target_cost
        equity *= (1.0 + net_ret)
        curve.append(equity)
        held = new_held

    rets = np.diff(curve) / np.array(curve[:-1])
    n_weeks = len(rets)
    ann_ret = (equity ** (52.0 / max(1, n_weeks)) - 1.0) if n_weeks > 0 and equity > 0 else 0.0
    peaks = np.maximum.accumulate(curve)
    dd = (np.array(curve) - peaks) / peaks
    max_dd = float(np.min(dd)) if len(dd) else 0.0
    sharpe = float((np.mean(rets) / np.std(rets)) * np.sqrt(52.0)) if n_weeks > 1 and np.std(rets) > 1e-12 else 0.0
    return {
        "n_weeks": int(n_weeks),
        "cum_return_pct": round((equity - 1.0) * 100.0, 2),
        "ann_return_pct": round(ann_ret * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "avg_turnover": round(float(np.mean(turnovers)) if turnovers else 0.0, 3),
        "win_week_pct": round(float(np.mean(rets > 0) * 100.0) if n_weeks else 0.0, 1),
    }


def _run_variant(
    name: str,
    X_df: pd.DataFrame,
    y_train: pd.Series,
    y_eval_raw: pd.Series,
    dates: pd.Series,
    codes: pd.Series,
    tradable_mask: np.ndarray,
    raw_meta: pd.DataFrame,
    *,
    filter_train_tradable: bool,
    lgb_params: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"[RUN] {name} (features={X_df.shape[1]}, filter_tradable={filter_train_tradable}, alpha={lgb_params.get('alpha', 'default(0.9)')})...", flush=True)
    years = pd.to_datetime(dates).dt.year.values
    oos_years = [2022, 2023, 2024, 2025, 2026]
    all_preds = []
    yearly_ic: Dict[str, float] = {}
    last_booster = None

    for yr in oos_years:
        tr_idx = (years < yr) & y_train.notna().values
        if filter_train_tradable:
            tr_idx = tr_idx & tradable_mask
        va_idx = (years == yr) & y_eval_raw.notna().values
        if tr_idx.sum() < 1000 or va_idx.sum() < 500:
            continue

        unique_tr = sorted(pd.Series(dates.values[tr_idx]).unique())
        if len(unique_tr) > 10:
            tr_idx = tr_idx & (dates.values <= unique_tr[-6])

        ds_tr = lgb.Dataset(X_df.loc[tr_idx], label=y_train.loc[tr_idx])
        booster = lgb.train(lgb_params, ds_tr, num_boost_round=60)
        preds = booster.predict(X_df.loc[va_idx])
        if yr == max(oos_years):
            last_booster = booster

        df_va = pd.DataFrame({
            "date": dates.values[va_idx],
            "code": codes.values[va_idx],
            "pred": preds,
            "target_raw": y_eval_raw.values[va_idx],
        })
        ics = []
        for _, grp in df_va.groupby("date", sort=False):
            if len(grp) >= 20 and grp["pred"].std() > 1e-12 and grp["target_raw"].std() > 1e-12:
                ics.append(float(grp["pred"].corr(grp["target_raw"], method="spearman")))
        yearly_ic[str(yr)] = round(float(np.nanmean(ics)) if ics else 0.0, 4)
        all_preds.append(df_va[["date", "code", "pred"]])
        del ds_tr
        gc.collect()

    pred_all = pd.concat(all_preds, ignore_index=True)
    mean_ic = round(float(np.mean(list(yearly_ic.values()))) if yearly_ic else 0.0, 4)
    bt = _eval_weekly_portfolio_10gate(pred_all, raw_meta)

    latest_date = str(dates.max())
    lat_mask = dates.values == latest_date
    lat_preds = last_booster.predict(X_df.loc[lat_mask]) if last_booster is not None else np.zeros(int(lat_mask.sum()))
    lat_df = pd.DataFrame({
        "code": codes.values[lat_mask],
        "date": latest_date,
        "pred": lat_preds,
    }).merge(raw_meta[raw_meta["date"] == latest_date], on=["code", "date"], how="left")

    style_corr = {}
    for col in ("amount", "close", "roe"):
        if col in lat_df.columns:
            ser = pd.to_numeric(lat_df[col], errors="coerce")
            ok = ser.notna() & np.isfinite(lat_df["pred"])
            if ok.sum() > 50:
                style_corr[col] = round(float(lat_df.loc[ok, "pred"].corr(ser[ok], method="spearman")), 4)

    lat_adm = lat_df[lat_df["is_admitted_10gate"]].sort_values("pred", ascending=False).reset_index(drop=True)
    lat_adm["adm_rank"] = np.arange(1, len(lat_adm) + 1)
    lat_all = lat_df.sort_values("pred", ascending=False).reset_index(drop=True)
    lat_all["all_rank"] = np.arange(1, len(lat_all) + 1)
    sample_ranks = {}
    for sc in ("300450", "600690", "002241", "600685", "600519", "600036"):
        r_all = lat_all[lat_all["code"] == sc]
        r_adm = lat_adm[lat_adm["code"] == sc]
        sample_ranks[sc] = {
            "all_rank": f"{int(r_all['all_rank'].iloc[0])}/{len(lat_all)} ({int(r_all['all_rank'].iloc[0])/len(lat_all)*100:.1f}%)" if not r_all.empty else "-",
            "adm_rank": f"{int(r_adm['adm_rank'].iloc[0])}/{len(lat_adm)} ({int(r_adm['adm_rank'].iloc[0])/len(lat_adm)*100:.1f}%)" if not r_adm.empty else "超10门禁",
        }

    out = {
        "variant": name,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_features": int(X_df.shape[1]),
        "oos_rank_ic_mean": mean_ic,
        "oos_rank_ic_by_year": yearly_ic,
        "backtest_10gate_2022_2026": bt,
        "latest_date": latest_date,
        "latest_style_spearman": style_corr,
        "sample_whitehorse_ranks": sample_ranks,
    }
    print(
        f"[DONE] {name} ({out['elapsed_sec']}s) | IC={mean_ic} | Cum={bt['cum_return_pct']}% | "
        f"Ann={bt['ann_return_pct']}% | MaxDD={bt['max_drawdown_pct']}% | Sharpe={bt['sharpe']} | "
        f"Turn={bt['avg_turnover']} | ROE_corr={style_corr.get('roe')}",
        flush=True,
    )
    return out


def main():
    t_start = time.time()
    s = get_settings()
    panel_path = os.path.join(s.DATA_DIR, "kline_panel.parquet")
    sw_path = os.path.join(s.DATA_DIR, "industry_sw.parquet")
    fin_path = os.path.join(s.FINANCE_DIR, "finance_panel.parquet")
    out_path = os.path.join(s.MODELS_DIR, "ab_ablation_10gate_report.json")

    print(f"Loading 5y panel: {panel_path}", flush=True)
    df = pd.read_parquet(panel_path)
    df["code"] = df["code"].astype(str).str.split(".").str[0].str.zfill(6)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["code", "date", "close"]).sort_values(["code", "date"]).reset_index(drop=True)

    df_sw = pd.read_parquet(sw_path)
    sw_map = (
        df_sw.assign(_c=df_sw["code"].astype(str).str.split(".").str[0].str.zfill(6))
        .drop_duplicates("_c", keep="last")
        .set_index("_c")["industry"]
    )
    df["industry"] = df["code"].map(sw_map).fillna("其他")

    # 1. 仅算 1 次 alpha158 全量特征，并补 1 列市场中位数相对强弱供 A0 使用
    print("Computing alpha features (single pass)...", flush=True)
    feats = compute_alpha_features(df)
    ret5_raw = pd.to_numeric(df["close"], errors="coerce").groupby(df["code"], sort=False).pct_change(5, fill_method=None)
    mkt_med5 = ret5_raw.groupby(df["date"], sort=False).transform("median")
    s_ind_mkt = (ret5_raw - mkt_med5).groupby(df["code"], sort=False).shift(1).astype(np.float32)
    del ret5_raw, mkt_med5

    df_fin = pd.read_parquet(fin_path) if os.path.exists(fin_path) else None
    feats["code"] = df["code"].values
    feats["date"] = df["date"].values
    feats = merge_fundamental_features(feats, df_fin).drop(columns=["code", "date", "effective_date"], errors="ignore")
    del df_fin
    gc.collect()

    fc = feats.select_dtypes(include=[np.floating]).columns
    feats[fc] = feats[fc].astype(np.float32)

    # 2. 构造完整 10 门禁标记 (严格因果 .shift(1) 或当日已知属性)
    print("Building 10-gate admission masks & forward targets...", flush=True)
    close_s = pd.to_numeric(df["close"], errors="coerce")
    high_s = pd.to_numeric(df["high"], errors="coerce")
    low_s = pd.to_numeric(df["low"], errors="coerce")
    vol_s = pd.to_numeric(df["volume"], errors="coerce")
    amt_s = pd.to_numeric(df["amount"], errors="coerce")
    ld_s = pd.to_numeric(df["list_days"], errors="coerce")
    is_st = df["is_st"].fillna(False).astype(bool)
    if "name" in df.columns:
        is_st = is_st | df["name"].astype(str).str.contains(r"(?:ST|\*ST|退|PT)", case=False, regex=True, na=False)
    is_susp = df["is_suspended"].fillna(False).astype(bool) if "is_suspended" in df.columns else pd.Series(False, index=df.index)
    is_chi = df["code"].str.startswith(("300", "301", "688"))
    chg_s = pd.to_numeric(df["change_pct"], errors="coerce")
    dn_lim = np.where(is_st, -4.7, np.where(is_chi, -19.5, -9.5))
    is_dn = (chg_s <= dn_lim).fillna(False)
    is_consec_dn = is_dn & is_dn.groupby(df["code"], sort=False).shift(1, fill_value=False)

    amt20 = amt_s.groupby(df["code"], sort=False).rolling(20, min_periods=10).mean().droplevel(0)
    amt20_rank = amt20.groupby(df["date"], sort=False).rank(ascending=False, pct=True)
    daily_amp = (high_s - low_s) / close_s.replace(0.0, np.nan)
    amp5 = daily_amp.groupby(df["code"], sort=False).rolling(5, min_periods=3).mean().droplevel(0)
    amp5_rank = amp5.groupby(df["date"], sort=False).rank(ascending=False, pct=True)

    debt_s = pd.to_numeric(feats["debt_to_assets"], errors="coerce") if "debt_to_assets" in feats.columns else pd.Series(np.nan, index=df.index)
    gw_s = pd.to_numeric(feats["goodwill_to_net_assets"], errors="coerce") if "goodwill_to_net_assets" in feats.columns else pd.Series(np.nan, index=df.index)
    cfa_s = pd.to_numeric(feats["cashflow_to_assets"], errors="coerce") if "cashflow_to_assets" in feats.columns else pd.Series(np.nan, index=df.index)

    is_tradable = (
        (~df["code"].str.startswith(("688", "4", "8", "9")))
        & (~is_st)
        & (~is_susp)
        & (vol_s.fillna(0.0) > 0.0)
    ).values

    is_admitted_10gate = (
        is_tradable
        & (close_s > 0.0) & (close_s <= 30.0)
        & (amt20_rank.notna() & (amt20_rank <= 0.85))
        & (ld_s.notna() & (ld_s >= 180))
        & (~is_consec_dn)
        & (amp5_rank.notna() & (amp5_rank > 0.05))
        & (debt_s.notna() & (debt_s <= 0.70))
        & (gw_s.isna() | (gw_s <= 0.30))
        & (cfa_s.isna() | (cfa_s >= -0.04))
    ).values

    ma5_cur = close_s.groupby(df["code"], sort=False).rolling(5, min_periods=5).mean().droplevel(0)
    bias_ma5_cur = (close_s - ma5_cur) / ma5_cur.replace(0.0, np.nan)
    bias_ok = (bias_ma5_cur.isna() | (bias_ma5_cur <= 0.05)).values

    # 目标收益 (T+1 开盘 -> T+5 收盘)
    y_raw = build_forward_target(df, horizon=5, neutralize_size=False).astype(np.float32)
    y_neut = build_forward_target(df, horizon=5, neutralize_size=True).astype(np.float32)

    open_t1 = pd.to_numeric(df["open"], errors="coerce").groupby(df["code"], sort=False).shift(-1)
    vol_t1 = vol_s.groupby(df["code"], sort=False).shift(-1)
    close_t5 = close_s.groupby(df["code"], sort=False).shift(-5)
    lim_up = np.where(is_st, 1.045, np.where(is_chi, 1.195, 1.095))
    buyable = (open_t1 > 0) & (vol_t1.fillna(1.0) > 0) & (open_t1 < close_s * lim_up)
    ret_5d_fwd = ((close_t5 / open_t1) - 1.0).where(buyable, np.nan).astype(np.float32)

    dates = df["date"].reset_index(drop=True)
    codes = df["code"].reset_index(drop=True)
    raw_meta = pd.DataFrame({
        "code": codes.values,
        "date": dates.values,
        "industry": df["industry"].values,
        "close": close_s.astype(np.float32).values,
        "amount": amt_s.astype(np.float32).values,
        "roe": pd.to_numeric(feats["roe"], errors="coerce").astype(np.float32).values if "roe" in feats.columns else np.nan,
        "ret_5d_fwd": ret_5d_fwd.values,
        "is_admitted_10gate": is_admitted_10gate,
        "bias_ok": bias_ok,
    })
    print(f"Latest day 10-gate admitted count check...", flush=True)
    ld_str = str(dates.max())
    print(f"Latest date {ld_str}: total={int((dates==ld_str).sum())}, 10gate_admitted={int(((dates==ld_str).values & is_admitted_10gate).sum())}", flush=True)
    del df, close_s, high_s, low_s, vol_s, amt_s, ld_s, amt20, amt20_rank, amp5, amp5_rank, ma5_cur, bias_ma5_cur
    gc.collect()

    # 3. 一次性标准化全部特征（跳过二值列 ma_bullish_flag），并另算 A0 所需的两列 legacy Z-Score
    print("Standardizing unified feature pool once...", flush=True)
    X_all_std = cross_sectional_standardize(feats, dates=dates).reset_index(drop=True)
    ma_bull_z = _std_single_series(feats["ma_bullish_flag"], dates) if "ma_bullish_flag" in feats.columns else None
    s_ind_mkt_z = _std_single_series(s_ind_mkt, dates)
    del feats, s_ind_mkt
    gc.collect()

    v2_new_cols = ("macd_hist_pct", "consolidation_rel_20d", "turn_ma5", "turn_ratio_20d")
    v1_cols = [c for c in X_all_std.columns if c not in v2_new_cols]
    all_na_v2 = {c for c in X_all_std.columns if X_all_std[c].isna().all()}
    v2_cols = [c for c in X_all_std.columns if c not in MODEL_EXCLUDED_RAW_SCALE_COLS and c not in all_na_v2]

    print(f"Feature sets: V1={len(v1_cols)}, V2={len(v2_cols)}", flush=True)

    p_v1 = {
        "objective": "huber", "metric": "rmse", "learning_rate": 0.05, "num_leaves": 31,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "seed": 42, "deterministic": True, "n_jobs": 8, "verbose": -1,
    }
    p_v2_a09 = {**p_v1, "alpha": 0.9, "lambda_l2": 1.0, "min_child_samples": 50}
    p_v2_a005 = {**p_v1, "alpha": 0.05, "lambda_l2": 1.0, "min_child_samples": 50}

    results: List[Dict[str, Any]] = []

    def _save():
        rep = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_elapsed_sec": round(time.time() - t_start, 1),
            "variants": results,
        }
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        return rep

    # A0: 原线上 V1 (含二值 Z-Score & 市场中位数相对强弱)
    X_a0 = X_all_std[v1_cols].copy()
    if ma_bull_z is not None and "ma_bullish_flag" in X_a0.columns:
        X_a0["ma_bullish_flag"] = ma_bull_z.values
    if "stock_minus_ind_ret_5d" in X_a0.columns:
        X_a0["stock_minus_ind_ret_5d"] = s_ind_mkt_z.values
    results.append(_run_variant("A0_V1_baseline", X_a0, y_raw, y_raw, dates, codes, is_tradable, raw_meta, filter_train_tradable=False, lgb_params=p_v1))
    _save()
    del X_a0, ma_bull_z, s_ind_mkt_z
    gc.collect()

    # A1: 仅修 3 项纯 Bug
    X_a1 = X_all_std[v1_cols]
    results.append(_run_variant("A1_V1_bugfix_only", X_a1, y_raw, y_raw, dates, codes, is_tradable, raw_meta, filter_train_tradable=True, lgb_params=p_v1))
    _save()
    del X_a1
    gc.collect()

    # A2~A5: 共享 V2 去量纲特征池
    X_v2 = X_all_std[v2_cols]
    del X_all_std
    gc.collect()

    results.append(_run_variant("A2_V2_clean_a09", X_v2, y_raw, y_raw, dates, codes, is_tradable, raw_meta, filter_train_tradable=True, lgb_params=p_v2_a09))
    _save()
    results.append(_run_variant("A3_V2_clean_a005", X_v2, y_raw, y_raw, dates, codes, is_tradable, raw_meta, filter_train_tradable=True, lgb_params=p_v2_a005))
    _save()
    results.append(_run_variant("A4_V2_neutral_a09", X_v2, y_neut, y_raw, dates, codes, is_tradable, raw_meta, filter_train_tradable=True, lgb_params=p_v2_a09))
    _save()
    results.append(_run_variant("A5_V2_neutral_a005", X_v2, y_neut, y_raw, dates, codes, is_tradable, raw_meta, filter_train_tradable=True, lgb_params=p_v2_a005))
    rep = _save()

    print("===10GATE_ABLATION_COMPLETE===", flush=True)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
