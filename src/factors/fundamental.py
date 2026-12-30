from typing import Optional
import numpy as np
import pandas as pd

FUNDAMENTAL_STATIC_COLS = [
    "roe",
    "net_profit_growth",
    "debt_to_assets",
    "revenue_growth",
    "cashflow_to_assets",
    "ocf_to_np",
    "rev_np_gap",
]

FUNDAMENTAL_DYNAMIC_COLS = [
    "roe_qoq_change",
    "net_profit_growth_accel",
    "roe_yoy_change",
    "days_since_filing",
]

FUNDAMENTAL_COLS = FUNDAMENTAL_STATIC_COLS + FUNDAMENTAL_DYNAMIC_COLS


def enrich_pit_fundamental_deltas(finance_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    基于 PIT 披露序列按 ["code", "effective_date"] / ["code", "report_date"] 组内派生财报边际加速特征：
    - roe_qoq_change: 相邻已披露财报 ROE 差值（存在 report_date 时 04-30 同日确定性保留最新报告期 Q1）
    - net_profit_growth_accel: 相邻已披露财报净利润增速差值 (SUE Proxy)
    - roe_yoy_change: 同报告期同比 ROE 差值（按 report_date 的 MM-DD 与上一年同报告期配对，且严格校验 prev_eff_dt <= curr_eff_dt）
    严格无未来函数；缺失值或单期截面保持 np.nan（严禁 fillna(0.0)）。
    """
    delta_target_cols = ("roe_qoq_change", "net_profit_growth_accel", "roe_yoy_change")
    if finance_df is None or finance_df.empty:
        out = finance_df.copy() if finance_df is not None else pd.DataFrame()
        for col in delta_target_cols:
            if col not in out.columns:
                out[col] = np.nan
        return out

    fin = finance_df.copy()
    fin["_code"] = fin["code"].astype(str).str.split(".").str[0].str.zfill(6)

    delta_pairs = [
        ("roe", "roe_qoq_change"),
        ("net_profit_growth", "net_profit_growth_accel"),
    ]
    need_pairs = [
        (src_col, dst_col)
        for src_col, dst_col in delta_pairs
        if src_col in fin.columns and (dst_col not in fin.columns or fin[dst_col].isna().all())
    ]
    need_yoy = "roe" in fin.columns and (
        "roe_yoy_change" not in fin.columns or fin["roe_yoy_change"].isna().all()
    )

    for col in delta_target_cols:
        if col not in fin.columns:
            fin[col] = np.nan

    if (not need_pairs and not need_yoy) or "effective_date" not in fin.columns:
        return fin.drop(columns=["_code"], errors="ignore")

    has_rep_dt = "report_date" in fin.columns
    fin["_eff_dt"] = pd.to_datetime(fin["effective_date"], errors="coerce")
    if has_rep_dt:
        fin["_rep_dt"] = pd.to_datetime(fin["report_date"], errors="coerce")
    fin["_orig_pos"] = np.arange(len(fin))

    merged = fin
    if need_pairs:
        sort_cols = ["_code", "_eff_dt", "_rep_dt"] if has_rep_dt else ["_code", "_eff_dt"]
        dedup = (
            fin.dropna(subset=["_code", "_eff_dt"])
            .sort_values(sort_cols)
            .drop_duplicates(subset=["_code", "_eff_dt"], keep="last")
            .copy()
        )
        if not dedup.empty:
            derived_cols = ["_code", "_eff_dt"]
            for src_col, dst_col in need_pairs:
                s_num = pd.to_numeric(dedup[src_col], errors="coerce")
                dedup[dst_col] = s_num.groupby(dedup["_code"], sort=False).diff(1)
                derived_cols.append(dst_col)

            drop_old = [dst_col for _, dst_col in need_pairs]
            fin_base = merged.drop(columns=drop_old, errors="ignore")
            merged = pd.merge(
                fin_base,
                dedup[derived_cols],
                on=["_code", "_eff_dt"],
                how="left",
            )

    if need_yoy and has_rep_dt:
        rep_dedup = (
            fin.dropna(subset=["_code", "_eff_dt", "_rep_dt"])
            .sort_values(["_code", "_rep_dt", "_eff_dt"])
            .drop_duplicates(subset=["_code", "_rep_dt"], keep="last")
            .copy()
        )
        if not rep_dedup.empty:
            rep_dedup["_rep_year"] = rep_dedup["_rep_dt"].dt.year
            rep_dedup["_rep_mmdd"] = rep_dedup["_rep_dt"].dt.strftime("%m-%d")
            rep_dedup["_roe_num"] = pd.to_numeric(rep_dedup["roe"], errors="coerce")

            prev_df = rep_dedup[["_code", "_rep_year", "_rep_mmdd", "_roe_num", "_eff_dt"]].copy()
            prev_df["_match_year"] = prev_df["_rep_year"] + 1
            prev_df = prev_df.drop(columns=["_rep_year"]).rename(
                columns={"_roe_num": "_prev_roe", "_eff_dt": "_prev_eff_dt"}
            )
            merged_yoy = pd.merge(
                rep_dedup[["_code", "_rep_dt", "_rep_year", "_rep_mmdd", "_roe_num", "_eff_dt"]],
                prev_df,
                left_on=["_code", "_rep_year", "_rep_mmdd"],
                right_on=["_code", "_match_year", "_rep_mmdd"],
                how="left",
            )
            causal_ok = merged_yoy["_prev_eff_dt"].notna() & (
                merged_yoy["_prev_eff_dt"] <= merged_yoy["_eff_dt"]
            )
            merged_yoy["roe_yoy_change"] = (
                merged_yoy["_roe_num"] - merged_yoy["_prev_roe"]
            ).where(causal_ok, np.nan)

            merged = merged.drop(columns=["roe_yoy_change"], errors="ignore")
            merged = pd.merge(
                merged,
                merged_yoy[["_code", "_rep_dt", "roe_yoy_change"]],
                on=["_code", "_rep_dt"],
                how="left",
            )

    merged = merged.sort_values("_orig_pos").drop(
        columns=["_orig_pos", "_code", "_eff_dt", "_rep_dt"], errors="ignore"
    )
    merged.index = finance_df.index
    for col in delta_target_cols:
        if col not in merged.columns:
            merged[col] = np.nan
    return merged


def merge_fundamental_features(
    price_df: pd.DataFrame,
    finance_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    通达信专业财务质量特征 Point-in-Time (PIT) 融合模块:
    - 当 finance_df 包含 effective_date 且 price_df 包含 date 时，严格采用 pd.merge_asof(..., direction='backward')，
      确保 t 日样本仅能看到 effective_date <= t 的已披露财报，彻底消灭财务未来函数。
    - 融合前自动派生 roe_qoq_change / net_profit_growth_accel，并在对齐后派生 days_since_filing (log1p 截断至 365 天)。
    - 缺失值保持 np.nan 供 LightGBM 原生缺失分支处理（严禁 fillna(0.0) 伪造零指标）。
    """
    feat = price_df.copy()
    if finance_df is None or finance_df.empty:
        for col in FUNDAMENTAL_COLS:
            if col not in feat.columns:
                feat[col] = np.nan
        return feat

    fin = enrich_pit_fundamental_deltas(finance_df)
    fin["code"] = fin["code"].astype(str).str.split(".").str[0].str.zfill(6)
    avail_fin_cols = [c for c in FUNDAMENTAL_COLS if c in fin.columns and c != "days_since_filing"]

    if "effective_date" in fin.columns and "date" in feat.columns:
        # 仅构造 3 列轻量键表执行 merge_asof/concat/sort_values，避免对 50+ 列 × 数百万行整表做多份副本导致 OOM
        key_df = pd.DataFrame({
            "_orig_order": np.arange(len(feat)),
            "_merge_code": feat["code"].astype(str).str.split(".").str[0].str.zfill(6).reset_index(drop=True),
            "_merge_dt": pd.to_datetime(feat["date"], errors="coerce").reset_index(drop=True),
        })

        sub_cols = ["code", "effective_date"] + (["report_date"] if "report_date" in fin.columns else []) + avail_fin_cols
        fin_sub = fin[sub_cols].copy()
        fin_sub = fin_sub.rename(columns={"code": "_merge_code"})
        fin_sub["_eff_dt"] = pd.to_datetime(fin_sub["effective_date"], errors="coerce")
        if "report_date" in fin_sub.columns:
            fin_sub["_rep_dt"] = pd.to_datetime(fin_sub["report_date"], errors="coerce")
            fin_sub = (
                fin_sub.dropna(subset=["_merge_code", "_eff_dt"])
                .sort_values(["_eff_dt", "_rep_dt", "_merge_code"])
                .drop_duplicates(subset=["_merge_code", "_eff_dt"], keep="last")
                .sort_values(["_eff_dt", "_merge_code"])
            )
        else:
            fin_sub = (
                fin_sub.dropna(subset=["_merge_code", "_eff_dt"])
                .sort_values(["_eff_dt", "_merge_code"])
                .drop_duplicates(subset=["_merge_code", "_eff_dt"], keep="last")
            )

        valid_dt_mask = key_df["_merge_dt"].notna()
        key_valid = key_df.loc[valid_dt_mask].sort_values(["_merge_dt", "_merge_code"])
        key_invalid = key_df.loc[~valid_dt_mask].copy()
        for col in avail_fin_cols + ["days_since_filing"]:
            key_invalid[col] = np.nan

        merged_valid = pd.merge_asof(
            key_valid,
            fin_sub[["_merge_code", "_eff_dt"] + avail_fin_cols],
            left_on="_merge_dt",
            right_on="_eff_dt",
            by="_merge_code",
            direction="backward",
        )
        delta_days = (merged_valid["_merge_dt"] - merged_valid["_eff_dt"]).dt.days
        merged_valid["days_since_filing"] = np.log1p(delta_days.clip(lower=0, upper=365)).where(
            delta_days.notna(), np.nan
        )

        combined_fin = pd.concat([merged_valid, key_invalid], ignore_index=True)
        combined_fin = combined_fin.sort_values("_orig_order")
        for col in avail_fin_cols + ["days_since_filing"]:
            feat[col] = combined_fin[col].to_numpy()
        feat.index = price_df.index
        for col in FUNDAMENTAL_COLS:
            if col not in feat.columns:
                feat[col] = np.nan
        return feat

    # 单期截面兼容模式（同样仅用轻量键表 merge，避免整表复制）
    fin_latest = fin.drop_duplicates(subset=["code"], keep="last").copy()
    key_df = pd.DataFrame({
        "_merge_code": feat["code"].astype(str).str.split(".").str[0].str.zfill(6).reset_index(drop=True),
    })
    has_eff_and_date = "effective_date" in fin_latest.columns and "date" in feat.columns
    if has_eff_and_date:
        key_df["_feat_dt_tmp"] = pd.to_datetime(feat["date"], errors="coerce").reset_index(drop=True)
    fin_latest = fin_latest.rename(columns={"code": "_merge_code"})
    merge_cols = ["_merge_code"] + avail_fin_cols
    if has_eff_and_date:
        fin_latest["_eff_dt_tmp"] = pd.to_datetime(fin_latest["effective_date"], errors="coerce")
        merge_cols.append("_eff_dt_tmp")
    merged_keys = pd.merge(key_df, fin_latest[merge_cols], on="_merge_code", how="left")
    for col in avail_fin_cols:
        feat[col] = merged_keys[col].to_numpy()
    if has_eff_and_date:
        delta_days = (merged_keys["_feat_dt_tmp"] - merged_keys["_eff_dt_tmp"]).dt.days
        feat["days_since_filing"] = np.log1p(delta_days.clip(lower=0, upper=365)).where(
            delta_days.notna() & (delta_days >= 0), np.nan
        ).to_numpy()
    else:
        feat["days_since_filing"] = np.nan
    feat.index = price_df.index
    for col in FUNDAMENTAL_COLS:
        if col not in feat.columns:
            feat[col] = np.nan
    return feat
