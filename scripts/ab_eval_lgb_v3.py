"""
本地高内存 PC V3 10 门禁 5 变体消融实验脚本 (零线上影响，绝不覆盖 lgb_model.txt):
在真实 10 道门禁 + 5 日乖离 <= 5% + Top-2 跨行业互斥 + Top-8/Top-15 缓冲带 + 双边成本 0.25% + -8% 止损口径下，
以及 Purged(5d) + Embargo(2d) 扩展窗 OOS 验证 (2022-2026) 下，对比 5 个变体：
- V2_baseline:         现网 V2 清洗版特征 (排除新增 9 特征, alpha=0.9)
- V3a_overnight_cpv:   V2 + 6 项昼夜收益拆解与 CPV 量价相关性特征
- V3b_pit_pead:        V2 + 3 项 PIT 动态财务加速/新鲜度特征 (roe_qoq_change, net_profit_growth_accel, days_since_filing)
- V3c_all_new_feats:   V2 + 全部 9 项新特征 (原始市场中位数超额标签)
- V3d_all_ind_neutral: V3c + 申万一级行业中性化超额标签

输出报告: storage/models/ab_ablation_v3_report.json
"""

from __future__ import annotations

import argparse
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
from src.data.history_panel import validate_panel_health_for_training
from src.factors.alpha158 import MODEL_EXCLUDED_RAW_SCALE_COLS, compute_alpha_features
from src.factors.fundamental import FUNDAMENTAL_COLS, merge_fundamental_features
from src.models.lgb_model import cross_sectional_standardize
from src.storage.json_storage import atomic_write_json

NEW_PRICE_COLS = (
    "overnight_ret_5d",
    "intraday_ret_5d",
    "overnight_ret_20d",
    "intraday_ret_20d",
    "overnight_minus_intraday_20d",
    "cpv_corr_20d",
)
NEW_PIT_COLS = (
    "roe_qoq_change",
    "net_profit_growth_accel",
    "roe_yoy_change",
    "days_since_filing",
)
NEW_PIT_QOQ_COLS = (
    "roe_qoq_change",
    "net_profit_growth_accel",
)


def _eval_weekly_portfolio_10gate(
    pred_df: pd.DataFrame,
    raw_meta: pd.DataFrame,
    target_cost: float = 0.0025,
    offset: int = 0,
    merged_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """1:1 复刻实盘口径：完整 10 门禁 + 5日乖离<=5% + Top-2 跨行业 + Top-8/15 缓冲带 + -8% 止损 + 双边成本。"""
    merged = merged_df if merged_df is not None else pred_df.merge(raw_meta, on=["code", "date"], how="left")
    all_dates = sorted(merged["date"].unique())
    if len(all_dates) < 10:
        return {}
    rebal_dates = all_dates[offset::5]

    held: List[str] = []
    equity = 1.0
    curve = [1.0]
    turnovers: List[float] = []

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
    calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
    return {
        "n_weeks": int(n_weeks),
        "cum_return_pct": round((equity - 1.0) * 100.0, 2),
        "ann_return_pct": round(ann_ret * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 3),
        "avg_turnover": round(float(np.mean(turnovers)) if turnovers else 0.0, 3),
        "win_week_pct": round(float(np.mean(rets > 0) * 100.0) if n_weeks else 0.0, 1),
    }


def _eval_weekly_portfolio_5offset_10gate(
    pred_df: pd.DataFrame,
    raw_meta: pd.DataFrame,
    target_cost: float = 0.0025,
    merged_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """跨 5 个起始交易日（offset=0..4，等价周一~周五）运行 10 门禁 Top-2 回测，消除单路径彩票噪声。"""
    merged = merged_df if merged_df is not None else pred_df.merge(raw_meta, on=["code", "date"], how="left")
    by_offset: Dict[str, Dict[str, Any]] = {}
    cums, anns, dds, sharpes, calmars, wins, turns = [], [], [], [], [], [], []
    for off in range(5):
        r = _eval_weekly_portfolio_10gate(pred_df, raw_meta, target_cost=target_cost, offset=off, merged_df=merged)
        if not r:
            continue
        by_offset[str(off)] = {
            "ann_return_pct": r["ann_return_pct"],
            "max_drawdown_pct": r["max_drawdown_pct"],
            "sharpe": r["sharpe"],
        }
        cums.append(r["cum_return_pct"])
        anns.append(r["ann_return_pct"])
        dds.append(r["max_drawdown_pct"])
        sharpes.append(r["sharpe"])
        calmars.append(r["calmar"])
        wins.append(r["win_week_pct"])
        turns.append(r["avg_turnover"])
    if not anns:
        return {}
    return {
        "mean_cum_return_pct": round(float(np.mean(cums)), 2),
        "mean_ann_return_pct": round(float(np.mean(anns)), 2),
        "median_ann_return_pct": round(float(np.median(anns)), 2),
        "min_ann_return_pct": round(float(np.min(anns)), 2),
        "max_ann_return_pct": round(float(np.max(anns)), 2),
        "mean_max_drawdown_pct": round(float(np.mean(dds)), 2),
        "worst_max_drawdown_pct": round(float(np.min(dds)), 2),
        "mean_sharpe": round(float(np.mean(sharpes)), 3),
        "median_sharpe": round(float(np.median(sharpes)), 3),
        "min_sharpe": round(float(np.min(sharpes)), 3),
        "max_sharpe": round(float(np.max(sharpes)), 3),
        "mean_calmar": round(float(np.mean(calmars)), 3),
        "mean_win_week_pct": round(float(np.mean(wins)), 1),
        "mean_turnover": round(float(np.mean(turns)), 3),
        "by_offset": by_offset,
    }


def _eval_admitted_topk_excess(
    pred_df: pd.DataFrame,
    raw_meta: pd.DataFrame,
    ks: tuple[int, ...] = (5, 10, 20),
    merged_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """评估真实 10 门禁合格池内部日度 RankIC/ICIR 与 5 偏移等权 Top-K 相对合格池均值的超额收益。"""
    merged = merged_df if merged_df is not None else pred_df.merge(raw_meta, on=["code", "date"], how="left")
    adm = merged[merged["is_admitted_10gate"] & merged["bias_ok"] & merged["ret_5d_fwd"].notna()].copy()
    if adm.empty:
        return {}

    adm_ics: List[float] = []
    adm_by_date: Dict[str, np.ndarray] = {}
    pool_mean_by_date: Dict[str, float] = {}
    for dt, grp in adm.groupby("date", sort=False):
        if len(grp) >= 20 and grp["pred"].std() > 1e-12 and grp["ret_5d_fwd"].std() > 1e-12:
            ric = grp["pred"].corr(grp["ret_5d_fwd"], method="spearman")
            if pd.notna(ric):
                adm_ics.append(float(ric))
        sorted_rets = grp.sort_values("pred", ascending=False)["ret_5d_fwd"].to_numpy(dtype=np.float64)
        adm_by_date[str(dt)] = sorted_rets
        pool_mean_by_date[str(dt)] = float(np.mean(sorted_rets))

    adm_ic_mean = float(np.nanmean(adm_ics)) if adm_ics else 0.0
    adm_ic_std = float(np.std(adm_ics)) if len(adm_ics) >= 2 else 0.0
    adm_icir = float(adm_ic_mean / adm_ic_std) if adm_ic_std > 1e-12 else 0.0

    all_dates = sorted(adm_by_date.keys())
    topk_stats: Dict[str, Dict[str, Any]] = {}
    for k in ks:
        off_means, off_irs, off_wins = [], [], []
        for off in range(5):
            ex_list = []
            for dt in all_dates[off::5]:
                arr = adm_by_date[dt]
                if len(arr) < k:
                    continue
                ex_list.append(float(np.mean(arr[:k])) - pool_mean_by_date[dt])
            if len(ex_list) >= 2:
                ex_arr = np.asarray(ex_list, dtype=np.float64)
                m = float(np.mean(ex_arr))
                sd = float(np.std(ex_arr))
                off_means.append(m)
                off_irs.append((m / sd) * np.sqrt(52.0) if sd > 1e-12 else 0.0)
                off_wins.append(float(np.mean(ex_arr > 0.0) * 100.0))
        if off_means:
            mean_wk = float(np.mean(off_means))
            topk_stats[f"top_{k}"] = {
                "mean_weekly_excess_pct": round(mean_wk * 100.0, 3),
                "ann_excess_pct": round(mean_wk * 52.0 * 100.0, 2),
                "excess_ir": round(float(np.mean(off_irs)), 3),
                "win_rate_vs_pool_pct": round(float(np.mean(off_wins)), 1),
            }

    return {
        "admitted_rank_ic_daily_mean": round(adm_ic_mean, 4),
        "admitted_rank_icir_daily": round(adm_icir, 4),
        "topk": topk_stats,
    }


def _top_feature_importance(booster: lgb.Booster | None, top_k: int = 10) -> Dict[str, float]:
    if booster is None:
        return {}
    names = booster.feature_name()
    imps = booster.feature_importance(importance_type="gain")
    total = float(sum(imps)) if sum(imps) > 0 else 1.0
    ranked = sorted(
        ((k, round(float(v / total), 4)) for k, v in zip(names, imps)),
        key=lambda x: x[1],
        reverse=True,
    )
    return dict(ranked[:top_k])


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
    lgb_params: Dict[str, Any],
    purge_days: int = 5,
    embargo_days: int = 2,
) -> Dict[str, Any]:
    t0 = time.time()
    gap_days = purge_days + embargo_days
    print(f"[RUN] {name} (features={X_df.shape[1]}, gap={gap_days}d)...", flush=True)
    years = pd.to_datetime(dates).dt.year.values
    oos_years = [2022, 2023, 2024, 2025, 2026]
    all_preds: List[pd.DataFrame] = []
    yearly_ic: Dict[str, float] = {}
    all_daily_ics: List[float] = []
    last_booster = None

    for yr in oos_years:
        tr_idx = (years < yr) & y_train.notna().values & tradable_mask
        va_idx = (years == yr) & y_eval_raw.notna().values
        if tr_idx.sum() < 1000 or va_idx.sum() < 500:
            continue

        unique_tr = sorted(pd.Series(dates.values[tr_idx]).unique())
        if len(unique_tr) > (gap_days + 5):
            cutoff_dt = unique_tr[-(gap_days + 1)]
            tr_idx = tr_idx & (dates.values <= cutoff_dt)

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
        yr_ics: List[float] = []
        for _, grp in df_va.groupby("date", sort=False):
            if len(grp) >= 20 and grp["pred"].std() > 1e-12 and grp["target_raw"].std() > 1e-12:
                ric = grp["pred"].corr(grp["target_raw"], method="spearman")
                if pd.notna(ric):
                    yr_ics.append(float(ric))
        yearly_ic[str(yr)] = round(float(np.nanmean(yr_ics)) if yr_ics else 0.0, 4)
        all_daily_ics.extend(yr_ics)
        all_preds.append(df_va[["date", "code", "pred"]])
        del ds_tr
        gc.collect()

    pred_all = pd.concat(all_preds, ignore_index=True)
    mean_ic_yr = round(float(np.mean(list(yearly_ic.values()))) if yearly_ic else 0.0, 4)
    daily_ic_mean = float(np.nanmean(all_daily_ics)) if all_daily_ics else 0.0
    daily_ic_std = float(np.std(all_daily_ics)) if len(all_daily_ics) >= 2 else 0.0
    daily_icir = round(float(daily_ic_mean / daily_ic_std), 4) if daily_ic_std > 1e-12 else 0.0
    pos_year_ratio = round(
        float(sum(1 for v in yearly_ic.values() if v > 0) / len(yearly_ic)) if yearly_ic else 0.0, 4
    )
    merged_eval = pred_all.merge(raw_meta, on=["code", "date"], how="left")
    bt = _eval_weekly_portfolio_10gate(pred_all, raw_meta, offset=0, merged_df=merged_eval)
    bt_5off = _eval_weekly_portfolio_5offset_10gate(pred_all, raw_meta, merged_df=merged_eval)
    adm_topk = _eval_admitted_topk_excess(pred_all, raw_meta, ks=(5, 10, 20), merged_df=merged_eval)
    del merged_eval
    gc.collect()

    latest_date = str(dates.max())
    lat_mask = dates.values == latest_date
    lat_preds = last_booster.predict(X_df.loc[lat_mask]) if last_booster is not None else np.zeros(int(lat_mask.sum()))
    lat_df = pd.DataFrame({
        "code": codes.values[lat_mask],
        "date": latest_date,
        "pred": lat_preds,
    }).merge(raw_meta[raw_meta["date"] == latest_date], on=["code", "date"], how="left")

    style_corr: Dict[str, float] = {}
    for col in ("amount", "close", "roe"):
        if col in lat_df.columns:
            ser = pd.to_numeric(lat_df[col], errors="coerce")
            ok = ser.notna() & np.isfinite(lat_df["pred"])
            if ok.sum() > 50:
                style_corr[col] = round(float(lat_df.loc[ok, "pred"].corr(ser[ok], method="spearman")), 4)

    out = {
        "variant": name,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_features": int(X_df.shape[1]),
        "oos_rank_ic_mean": mean_ic_yr,
        "oos_rank_ic_daily_mean": round(daily_ic_mean, 4),
        "oos_rank_icir_daily": daily_icir,
        "oos_pos_year_ratio": pos_year_ratio,
        "oos_rank_ic_by_year": yearly_ic,
        "backtest_10gate_2022_2026": bt,
        "backtest_10gate_5offset": bt_5off,
        "admitted_topk_excess": adm_topk,
        "latest_date": latest_date,
        "latest_style_spearman": style_corr,
        "top10_feature_importance_gain": _top_feature_importance(last_booster, top_k=10),
    }
    tk = adm_topk.get("topk") or {}
    print(
        f"[DONE] {name} ({out['elapsed_sec']}s) | IC={mean_ic_yr} | ICIR={daily_icir} | "
        f"AdmIC={adm_topk.get('admitted_rank_ic_daily_mean')} | "
        f"5off_Ann={bt_5off.get('mean_ann_return_pct')}% | 5off_Sharpe={bt_5off.get('mean_sharpe')} | "
        f"Top10_AnnEx={(tk.get('top_10') or {}).get('ann_excess_pct')}% | "
        f"Top20_AnnEx={(tk.get('top_20') or {}).get('ann_excess_pct')}% | "
        f"off0_Cum={bt.get('cum_return_pct')}%",
        flush=True,
    )
    return out


def _evaluate_oos_predictions(
    name: str,
    n_features: int,
    pred_all: pd.DataFrame,
    y_eval_arr: np.ndarray,
    raw_meta: pd.DataFrame,
    latest_date: str,
    lat_codes: np.ndarray,
    lat_preds: np.ndarray,
    elapsed_sec: float,
    top10_gain: Dict[str, float],
) -> Dict[str, Any]:
    eval_df = pd.DataFrame({
        "date": pred_all["date"].values,
        "year": pd.to_datetime(pred_all["date"]).dt.year.values,
        "pred": pred_all["pred"].to_numpy(dtype=np.float64),
        "target_raw": np.asarray(y_eval_arr, dtype=np.float64),
    })
    yearly_ic: Dict[str, float] = {}
    all_daily_ics: List[float] = []
    for yr, yr_df in eval_df.groupby("year", sort=True):
        yr_ics: List[float] = []
        for _, grp in yr_df.groupby("date", sort=False):
            if len(grp) >= 20 and grp["pred"].std() > 1e-12 and grp["target_raw"].std() > 1e-12:
                ric = grp["pred"].corr(grp["target_raw"], method="spearman")
                if pd.notna(ric):
                    yr_ics.append(float(ric))
        yearly_ic[str(int(yr))] = round(float(np.nanmean(yr_ics)) if yr_ics else 0.0, 4)
        all_daily_ics.extend(yr_ics)
    del eval_df

    mean_ic_yr = round(float(np.mean(list(yearly_ic.values()))) if yearly_ic else 0.0, 4)
    daily_ic_mean = float(np.nanmean(all_daily_ics)) if all_daily_ics else 0.0
    daily_ic_std = float(np.std(all_daily_ics)) if len(all_daily_ics) >= 2 else 0.0
    daily_icir = round(float(daily_ic_mean / daily_ic_std), 4) if daily_ic_std > 1e-12 else 0.0
    pos_year_ratio = round(
        float(sum(1 for v in yearly_ic.values() if v > 0) / len(yearly_ic)) if yearly_ic else 0.0, 4
    )

    merged_eval = pred_all.merge(raw_meta, on=["code", "date"], how="left")
    bt = _eval_weekly_portfolio_10gate(pred_all, raw_meta, offset=0, merged_df=merged_eval)
    bt_5off = _eval_weekly_portfolio_5offset_10gate(pred_all, raw_meta, merged_df=merged_eval)
    adm_topk = _eval_admitted_topk_excess(pred_all, raw_meta, ks=(5, 10, 20), merged_df=merged_eval)
    del merged_eval
    gc.collect()

    lat_df = pd.DataFrame({
        "code": lat_codes,
        "date": latest_date,
        "pred": np.asarray(lat_preds, dtype=np.float64),
    }).merge(raw_meta[raw_meta["date"] == latest_date], on=["code", "date"], how="left")
    style_corr: Dict[str, float] = {}
    for col in ("amount", "close", "roe"):
        if col in lat_df.columns:
            ser = pd.to_numeric(lat_df[col], errors="coerce")
            ok = ser.notna() & np.isfinite(lat_df["pred"])
            if ok.sum() > 50:
                style_corr[col] = round(float(lat_df.loc[ok, "pred"].corr(ser[ok], method="spearman")), 4)

    out = {
        "variant": name,
        "elapsed_sec": round(float(elapsed_sec), 1),
        "n_features": int(n_features),
        "oos_rank_ic_mean": mean_ic_yr,
        "oos_rank_ic_daily_mean": round(daily_ic_mean, 4),
        "oos_rank_icir_daily": daily_icir,
        "oos_pos_year_ratio": pos_year_ratio,
        "oos_rank_ic_by_year": yearly_ic,
        "backtest_10gate_2022_2026": bt,
        "backtest_10gate_5offset": bt_5off,
        "admitted_topk_excess": adm_topk,
        "latest_date": latest_date,
        "latest_style_spearman": style_corr,
        "top10_feature_importance_gain": top10_gain,
    }
    tk = adm_topk.get("topk") or {}
    print(
        f"[DONE] {name} ({out['elapsed_sec']}s) | IC={mean_ic_yr} | ICIR={daily_icir} | "
        f"AdmIC={adm_topk.get('admitted_rank_ic_daily_mean')} | "
        f"5off_Ann={bt_5off.get('mean_ann_return_pct')}% (min={bt_5off.get('min_ann_return_pct')}%) | "
        f"5off_Sharpe={bt_5off.get('mean_sharpe')} (min={bt_5off.get('min_sharpe')}) | "
        f"Top10={(tk.get('top_10') or {}).get('ann_excess_pct')}% | "
        f"Top20={(tk.get('top_20') or {}).get('ann_excess_pct')}% | "
        f"off0_Cum={bt.get('cum_return_pct')}%",
        flush=True,
    )
    return out


def _train_multi_seed_oos(
    name: str,
    X_df: pd.DataFrame,
    y_train: pd.Series,
    y_eval_raw: pd.Series,
    dates: pd.Series,
    codes: pd.Series,
    tradable_mask: np.ndarray,
    *,
    lgb_params: Dict[str, Any],
    seeds: tuple[int, ...] = (42, 1024, 2026),
    purge_days: int = 5,
    embargo_days: int = 2,
) -> Dict[str, Any]:
    t0 = time.time()
    gap_days = purge_days + embargo_days
    print(
        f"[TRAIN] {name} (features={X_df.shape[1]}, seeds={seeds}, gap={gap_days}d)...",
        flush=True,
    )
    years = pd.to_datetime(dates).dt.year.values
    oos_years = [2022, 2023, 2024, 2025, 2026]
    latest_date = str(dates.max())
    lat_mask = dates.values == latest_date
    lat_codes = codes.values[lat_mask]
    X_lat = X_df.loc[lat_mask]

    pred_s0_chunks: List[pd.DataFrame] = []
    pred_mean_chunks: List[pd.DataFrame] = []
    y_eval_chunks: List[np.ndarray] = []
    last_booster_s0 = None
    lat_preds_s0 = np.zeros(int(lat_mask.sum()), dtype=np.float32)
    lat_preds_sum = np.zeros(int(lat_mask.sum()), dtype=np.float32)
    n_lat_seeds = 0

    for yr in oos_years:
        tr_idx = (years < yr) & y_train.notna().values & tradable_mask
        va_idx = (years == yr) & y_eval_raw.notna().values
        if tr_idx.sum() < 1000 or va_idx.sum() < 500:
            continue

        unique_tr = sorted(pd.Series(dates.values[tr_idx]).unique())
        if len(unique_tr) > (gap_days + 5):
            cutoff_dt = unique_tr[-(gap_days + 1)]
            tr_idx = tr_idx & (dates.values <= cutoff_dt)

        X_va = X_df.loc[va_idx]
        va_n = int(va_idx.sum())
        pred_s0_yr = np.zeros(va_n, dtype=np.float32)
        pred_sum_yr = np.zeros(va_n, dtype=np.float32)

        ds_tr = lgb.Dataset(X_df.loc[tr_idx], label=y_train.loc[tr_idx], free_raw_data=False)
        for s_idx, sd in enumerate(seeds):
            params_s = dict(lgb_params)
            params_s["seed"] = int(sd)
            booster = lgb.train(params_s, ds_tr, num_boost_round=60)
            p_va = booster.predict(X_va).astype(np.float32)
            pred_sum_yr += p_va
            if s_idx == 0:
                pred_s0_yr = p_va
                if yr == max(oos_years):
                    last_booster_s0 = booster
            if yr == max(oos_years):
                p_lat = booster.predict(X_lat).astype(np.float32)
                lat_preds_sum += p_lat
                n_lat_seeds += 1
                if s_idx == 0:
                    lat_preds_s0 = p_lat
            if not (yr == max(oos_years) and s_idx == 0):
                del booster

        pred_mean_yr = (pred_sum_yr / np.float32(len(seeds))).astype(np.float32)
        diff_chk = float(np.max(np.abs(pred_s0_yr - pred_mean_yr)))
        print(f"  [{name}] yr={yr} done (rows={va_n}, max|s0-mean|={diff_chk:.6f})", flush=True)

        d_va = dates.values[va_idx]
        c_va = codes.values[va_idx]
        pred_s0_chunks.append(pd.DataFrame({"date": d_va, "code": c_va, "pred": pred_s0_yr}))
        pred_mean_chunks.append(pd.DataFrame({"date": d_va, "code": c_va, "pred": pred_mean_yr}))
        y_eval_chunks.append(y_eval_raw.values[va_idx].astype(np.float32))
        del ds_tr, X_va
        gc.collect()

    lat_preds_mean = (lat_preds_sum / np.float32(max(1, n_lat_seeds))).astype(np.float32)
    return {
        "n_features": int(X_df.shape[1]),
        "elapsed_sec": round(time.time() - t0, 1),
        "pred_seed0": pd.concat(pred_s0_chunks, ignore_index=True),
        "pred_mean": pd.concat(pred_mean_chunks, ignore_index=True),
        "y_eval_arr": np.concatenate(y_eval_chunks),
        "latest_date": latest_date,
        "lat_codes": lat_codes,
        "lat_preds_seed0": lat_preds_s0,
        "lat_preds_mean": lat_preds_mean,
        "top10_gain": _top_feature_importance(last_booster_s0, top_k=10),
    }


def _blend_50_50_rank(
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    y_eval_arr_a: np.ndarray,
    lat_codes_a: np.ndarray,
    lat_a: np.ndarray,
    lat_codes_b: np.ndarray,
    lat_b: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    if (
        len(pred_a) == len(pred_b)
        and (pred_a["date"].values == pred_b["date"].values).all()
        and (pred_a["code"].values == pred_b["code"].values).all()
    ):
        base = pd.DataFrame({
            "date": pred_a["date"].values,
            "code": pred_a["code"].values,
            "pred_a": pred_a["pred"].to_numpy(dtype=np.float32),
            "pred_b": pred_b["pred"].to_numpy(dtype=np.float32),
        })
        y_out = y_eval_arr_a
    else:
        tmp_a = pred_a.copy()
        tmp_a["_y_eval"] = y_eval_arr_a
        tmp_a = tmp_a.rename(columns={"pred": "pred_a"})
        tmp_b = pred_b.rename(columns={"pred": "pred_b"})
        base = tmp_a.merge(tmp_b, on=["date", "code"], how="inner")
        y_out = base.pop("_y_eval").to_numpy(dtype=np.float32)

    r_a = base.groupby("date", sort=False)["pred_a"].rank(pct=True)
    r_b = base.groupby("date", sort=False)["pred_b"].rank(pct=True)
    blended_df = pd.DataFrame({
        "date": base["date"].values,
        "code": base["code"].values,
        "pred": (0.5 * r_a + 0.5 * r_b).astype(np.float32).to_numpy(),
    })

    if len(lat_codes_a) == len(lat_codes_b) and np.array_equal(lat_codes_a, lat_codes_b):
        lat_ra = pd.Series(lat_a).rank(pct=True).to_numpy(dtype=np.float64)
        lat_rb = pd.Series(lat_b).rank(pct=True).to_numpy(dtype=np.float64)
        lat_codes_out = lat_codes_a
        lat_blend = (0.5 * lat_ra + 0.5 * lat_rb).astype(np.float32)
    else:
        lat_m = pd.DataFrame({"code": lat_codes_a, "pa": lat_a}).merge(
            pd.DataFrame({"code": lat_codes_b, "pb": lat_b}),
            on="code",
            how="inner",
        )
        lat_ra = lat_m["pa"].rank(pct=True).to_numpy(dtype=np.float64)
        lat_rb = lat_m["pb"].rank(pct=True).to_numpy(dtype=np.float64)
        lat_codes_out = lat_m["code"].values
        lat_blend = (0.5 * lat_ra + 0.5 * lat_rb).astype(np.float32)

    return blended_df, y_out, lat_codes_out, lat_blend


def main() -> None:
    parser = argparse.ArgumentParser(description="AIStock V3 10-gate ablation benchmark")
    parser.add_argument(
        "--clean-no-dsf",
        action="store_true",
        help="Run clean 4-variant benchmark excluding days_since_filing",
    )
    parser.add_argument(
        "--verdict",
        action="store_true",
        help="Run clean 4-variant unbiased verdict benchmark (5-offset + admitted Top-K excess)",
    )
    parser.add_argument(
        "--combo-eval",
        action="store_true",
        help="Run offline 10-variant benchmark: roe_yoy_change fix + 3-seed bagging + 50/50 rank blend",
    )
    args = parser.parse_args()
    use_clean_4 = bool(args.clean_no_dsf or args.verdict)

    t_start = time.time()
    s = get_settings()
    panel_path = os.path.join(s.DATA_DIR, "kline_panel.parquet")
    sw_path = os.path.join(s.DATA_DIR, "industry_sw.parquet")
    fin_path = os.path.join(s.FINANCE_DIR, "finance_panel.parquet")
    if args.combo_eval:
        report_name = "ab_ablation_v3_combo_report.json"
    elif args.verdict:
        report_name = "ab_ablation_v3_verdict_report.json"
    elif args.clean_no_dsf:
        report_name = "ab_ablation_v3_clean_report.json"
    else:
        report_name = "ab_ablation_v3_report.json"
    out_path = os.path.join(s.MODELS_DIR, report_name)

    print(f"Loading 5y panel: {panel_path}", flush=True)
    df = pd.read_parquet(panel_path)
    df["code"] = df["code"].astype(str).str.split(".").str[0].str.zfill(6)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["code", "date", "close"]).sort_values(["code", "date"]).reset_index(drop=True)
    panel_health = validate_panel_health_for_training(df, context="ab_eval_lgb_v3")
    print(f"Panel health check passed: {panel_health}", flush=True)

    df_sw = pd.read_parquet(sw_path)
    sw_map = (
        df_sw.assign(_c=df_sw["code"].astype(str).str.split(".").str[0].str.zfill(6))
        .drop_duplicates("_c", keep="last")
        .set_index("_c")["industry"]
    )
    df["industry"] = df["code"].map(sw_map).fillna("其他")

    print("Computing alpha features (incl. V3 overnight/intraday/CPV)...", flush=True)
    feats = compute_alpha_features(df)
    fc = feats.select_dtypes(include=[np.floating]).columns
    if len(fc) > 0:
        feats[fc] = feats[fc].astype(np.float32)
    gc.collect()

    df_fin = pd.read_parquet(fin_path) if os.path.exists(fin_path) else None
    fin_aligned = merge_fundamental_features(df[["code", "date"]], df_fin)
    for col in FUNDAMENTAL_COLS:
        if col in fin_aligned.columns:
            feats[col] = pd.to_numeric(fin_aligned[col], errors="coerce").astype(np.float32).to_numpy()
    del fin_aligned, df_fin
    gc.collect()

    print("Building 10-gate admission masks & targets (raw + industry-neutral)...", flush=True)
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

    y_raw = build_forward_target(df, horizon=5, neutralize_size=False, neutralize_industry=False).astype(np.float32)
    y_ind_neut = build_forward_target(df, horizon=5, neutralize_size=False, neutralize_industry=True).astype(np.float32)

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
    ld_str = str(dates.max())
    print(f"Latest date {ld_str}: total={int((dates == ld_str).sum())}, 10gate_admitted={int(((dates == ld_str).values & is_admitted_10gate).sum())}", flush=True)
    del df, close_s, high_s, low_s, vol_s, amt_s, ld_s, amt20, amt20_rank, amp5, amp5_rank, ma5_cur, bias_ma5_cur
    gc.collect()

    print("Standardizing unified feature pool once...", flush=True)
    X_all_std = cross_sectional_standardize(feats, dates=dates).reset_index(drop=True)
    del feats
    gc.collect()

    all_na = {c for c in X_all_std.columns if X_all_std[c].isna().all()}
    excluded_all = set(MODEL_EXCLUDED_RAW_SCALE_COLS) | all_na
    new_price_set = set(NEW_PRICE_COLS)
    new_pit_set = set(NEW_PIT_COLS)

    v2_cols = [c for c in X_all_std.columns if c not in excluded_all and c not in new_price_set and c not in new_pit_set]
    v3a_cols = v2_cols + [c for c in NEW_PRICE_COLS if c in X_all_std.columns and c not in all_na]
    v3b_cols = v2_cols + [c for c in NEW_PIT_COLS if c in X_all_std.columns and c not in all_na]
    v3c_cols = v2_cols + [c for c in (NEW_PRICE_COLS + NEW_PIT_COLS) if c in X_all_std.columns and c not in all_na]
    v3b_qoq_cols = v2_cols + [c for c in NEW_PIT_QOQ_COLS if c in X_all_std.columns and c not in all_na]
    v3c_clean_cols = v3a_cols + [c for c in NEW_PIT_QOQ_COLS if c in X_all_std.columns and c not in all_na]

    if use_clean_4:
        print(
            f"Feature sets (clean-no-dsf): V2={len(v2_cols)}, V3a={len(v3a_cols)}, "
            f"V3b_qoq={len(v3b_qoq_cols)}, V3c_clean={len(v3c_clean_cols)} | all_na={sorted(all_na)}",
            flush=True,
        )
    else:
        print(
            f"Feature sets: V2={len(v2_cols)}, V3a={len(v3a_cols)}, V3b={len(v3b_cols)}, V3c={len(v3c_cols)} | all_na={sorted(all_na)}",
            flush=True,
        )

    lgb_params = {
        "objective": "huber",
        "alpha": 0.9,
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "lambda_l2": 1.0,
        "min_child_samples": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "seed": 42,
        "deterministic": True,
        "n_jobs": 8,
        "verbose": -1,
    }

    results: List[Dict[str, Any]] = []

    def _save() -> Dict[str, Any]:
        rep = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_elapsed_sec": round(time.time() - t_start, 1),
            "purge_days": 5,
            "embargo_days": 2,
            "huber_alpha": 0.9,
            "variants": results,
        }
        atomic_write_json(out_path, rep)
        return rep

    if args.combo_eval:
        seeds = (42, 1024, 2026)
        v3b_accel_cols = v2_cols + [c for c in ("net_profit_growth_accel",) if c in X_all_std.columns and c not in all_na]
        v3b_yoy_cols = v2_cols + [c for c in ("net_profit_growth_accel", "roe_yoy_change") if c in X_all_std.columns and c not in all_na]
        print(
            f"Feature sets (combo-eval, seeds={seeds}): V2={len(v2_cols)}, "
            f"V3b_accel={len(v3b_accel_cols)}, V3b_yoy={len(v3b_yoy_cols)} | all_na={sorted(all_na)}",
            flush=True,
        )

        p_v2 = _train_multi_seed_oos(
            "V2", X_all_std[v2_cols], y_raw, y_raw, dates, codes, is_tradable,
            lgb_params=lgb_params, seeds=seeds, purge_days=5, embargo_days=2,
        )
        results.append(_evaluate_oos_predictions(
            "V2_1seed", p_v2["n_features"], p_v2["pred_seed0"], p_v2["y_eval_arr"], raw_meta,
            p_v2["latest_date"], p_v2["lat_codes"], p_v2["lat_preds_seed0"],
            p_v2["elapsed_sec"], p_v2["top10_gain"],
        ))
        _save()
        results.append(_evaluate_oos_predictions(
            "V2_3seed", p_v2["n_features"], p_v2["pred_mean"], p_v2["y_eval_arr"], raw_meta,
            p_v2["latest_date"], p_v2["lat_codes"], p_v2["lat_preds_mean"],
            p_v2["elapsed_sec"], p_v2["top10_gain"],
        ))
        _save()

        p_acc = _train_multi_seed_oos(
            "V3b_accel", X_all_std[v3b_accel_cols], y_raw, y_raw, dates, codes, is_tradable,
            lgb_params=lgb_params, seeds=seeds, purge_days=5, embargo_days=2,
        )
        results.append(_evaluate_oos_predictions(
            "V3b_accel_1seed", p_acc["n_features"], p_acc["pred_seed0"], p_acc["y_eval_arr"], raw_meta,
            p_acc["latest_date"], p_acc["lat_codes"], p_acc["lat_preds_seed0"],
            p_acc["elapsed_sec"], p_acc["top10_gain"],
        ))
        _save()
        results.append(_evaluate_oos_predictions(
            "V3b_accel_3seed", p_acc["n_features"], p_acc["pred_mean"], p_acc["y_eval_arr"], raw_meta,
            p_acc["latest_date"], p_acc["lat_codes"], p_acc["lat_preds_mean"],
            p_acc["elapsed_sec"], p_acc["top10_gain"],
        ))
        _save()

        p_yoy = _train_multi_seed_oos(
            "V3b_yoy", X_all_std[v3b_yoy_cols], y_raw, y_raw, dates, codes, is_tradable,
            lgb_params=lgb_params, seeds=seeds, purge_days=5, embargo_days=2,
        )
        results.append(_evaluate_oos_predictions(
            "V3b_yoy_1seed", p_yoy["n_features"], p_yoy["pred_seed0"], p_yoy["y_eval_arr"], raw_meta,
            p_yoy["latest_date"], p_yoy["lat_codes"], p_yoy["lat_preds_seed0"],
            p_yoy["elapsed_sec"], p_yoy["top10_gain"],
        ))
        _save()
        results.append(_evaluate_oos_predictions(
            "V3b_yoy_3seed", p_yoy["n_features"], p_yoy["pred_mean"], p_yoy["y_eval_arr"], raw_meta,
            p_yoy["latest_date"], p_yoy["lat_codes"], p_yoy["lat_preds_mean"],
            p_yoy["elapsed_sec"], p_yoy["top10_gain"],
        ))
        _save()

        blend_specs = [
            ("Blend_50_50_V2_Accel_1seed", len(set(v2_cols) | set(v3b_accel_cols)), p_v2, p_acc, "pred_seed0", "lat_preds_seed0"),
            ("Blend_50_50_V2_Yoy_1seed", len(set(v2_cols) | set(v3b_yoy_cols)), p_v2, p_yoy, "pred_seed0", "lat_preds_seed0"),
            ("Blend_50_50_V2_Accel_3seed", len(set(v2_cols) | set(v3b_accel_cols)), p_v2, p_acc, "pred_mean", "lat_preds_mean"),
            ("Blend_50_50_V2_Yoy_3seed", len(set(v2_cols) | set(v3b_yoy_cols)), p_v2, p_yoy, "pred_mean", "lat_preds_mean"),
        ]
        for b_name, n_union, pa, pb, pk, lk in blend_specs:
            b_df, b_y, b_lat_c, b_lat_p = _blend_50_50_rank(
                pa[pk], pb[pk], pa["y_eval_arr"], pa["lat_codes"], pa[lk], pb["lat_codes"], pb[lk],
            )
            results.append(_evaluate_oos_predictions(
                b_name, n_union, b_df, b_y, raw_meta, pa["latest_date"], b_lat_c, b_lat_p, 0.0, {},
            ))
            _save()
            del b_df
            gc.collect()

        rep = _save()
        print("===COMBO_EVAL_COMPLETE===", flush=True)
        print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
        return

    if use_clean_4:
        configs = [
            ("V2_baseline", v2_cols, y_raw),
            ("V3a_overnight_cpv", v3a_cols, y_raw),
            ("V3b_pit_qoq_only", v3b_qoq_cols, y_raw),
            ("V3c_clean_combo", v3c_clean_cols, y_raw),
        ]
    else:
        configs = [
            ("V2_baseline", v2_cols, y_raw),
            ("V3a_overnight_cpv", v3a_cols, y_raw),
            ("V3b_pit_pead", v3b_cols, y_raw),
            ("V3c_all_new_feats", v3c_cols, y_raw),
            ("V3d_all_ind_neutral", v3c_cols, y_ind_neut),
        ]
    for name, cols, y_tr in configs:
        res = _run_variant(
            name,
            X_all_std[cols],
            y_tr,
            y_raw,
            dates,
            codes,
            is_tradable,
            raw_meta,
            lgb_params=lgb_params,
            purge_days=5,
            embargo_days=2,
        )
        results.append(res)
        _save()
        gc.collect()

    rep = _save()
    print("===V3_ABLATION_COMPLETE===", flush=True)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
