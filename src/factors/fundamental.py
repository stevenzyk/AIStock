from typing import Optional
import numpy as np
import pandas as pd

FUNDAMENTAL_COLS = [
    "roe",
    "net_profit_growth",
    "debt_to_assets",
    "revenue_growth",
    "cashflow_to_assets",
    "ocf_to_np",
    "rev_np_gap",
]


def merge_fundamental_features(
    price_df: pd.DataFrame,
    finance_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    通达信专业财务质量特征 Point-in-Time (PIT) 融合模块:
    - 当 finance_df 包含 effective_date 且 price_df 包含 date 时，严格采用 pd.merge_asof(..., direction='backward')，
      确保 t 日样本仅能看到 effective_date <= t 的已披露财报，彻底消灭财务未来函数。
    - 缺失值保持 np.nan 供 LightGBM 原生缺失分支处理（严禁 fillna(0.0) 伪造零指标）。
    """
    feat = price_df.copy()
    if finance_df is None or finance_df.empty:
        for col in FUNDAMENTAL_COLS:
            if col not in feat.columns:
                feat[col] = np.nan
        return feat

    fin = finance_df.copy()
    fin["code"] = fin["code"].astype(str).str.split(".").str[0].str.zfill(6)
    avail_fin_cols = [c for c in FUNDAMENTAL_COLS if c in fin.columns]

    if "effective_date" in fin.columns and "date" in feat.columns:
        feat["_orig_order"] = np.arange(len(feat))
        feat["_merge_code"] = feat["code"].astype(str).str.split(".").str[0].str.zfill(6)
        feat["_merge_dt"] = pd.to_datetime(feat["date"], errors="coerce")

        fin_sub = fin[["code", "effective_date"] + avail_fin_cols].copy()
        fin_sub = fin_sub.rename(columns={"code": "_merge_code"})
        fin_sub["_eff_dt"] = pd.to_datetime(fin_sub["effective_date"], errors="coerce")
        fin_sub = (
            fin_sub.dropna(subset=["_merge_code", "_eff_dt"])
            .sort_values(["_eff_dt", "_merge_code"])
            .drop_duplicates(subset=["_merge_code", "_eff_dt"], keep="last")
        )

        valid_dt_mask = feat["_merge_dt"].notna()
        feat_valid = feat[valid_dt_mask].sort_values(["_merge_dt", "_merge_code"])
        feat_invalid = feat[~valid_dt_mask].copy()
        for col in avail_fin_cols:
            feat_invalid[col] = np.nan

        merged_valid = pd.merge_asof(
            feat_valid,
            fin_sub[["_merge_code", "_eff_dt"] + avail_fin_cols],
            left_on="_merge_dt",
            right_on="_eff_dt",
            by="_merge_code",
            direction="backward",
        )
        combined = pd.concat([merged_valid, feat_invalid], ignore_index=True)
        combined = combined.sort_values("_orig_order").drop(
            columns=["_orig_order", "_merge_code", "_merge_dt", "_eff_dt"], errors="ignore"
        )
        combined.index = price_df.index
        for col in FUNDAMENTAL_COLS:
            if col not in combined.columns:
                combined[col] = np.nan
        return combined

    # 单期截面兼容模式
    fin_latest = fin.drop_duplicates(subset=["code"], keep="last")
    feat["_merge_code"] = feat["code"].astype(str).str.split(".").str[0].str.zfill(6)
    fin_latest = fin_latest.rename(columns={"code": "_merge_code"})
    merged = pd.merge(feat, fin_latest[["_merge_code"] + avail_fin_cols], on="_merge_code", how="left")
    merged = merged.drop(columns=["_merge_code"], errors="ignore")
    merged.index = price_df.index
    for col in FUNDAMENTAL_COLS:
        if col not in merged.columns:
            merged[col] = np.nan
    return merged
