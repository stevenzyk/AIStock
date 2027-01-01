from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
import lightgbm as lgb
import numpy as np
import pandas as pd

ENSEMBLE_FORMAT_TAG = "aistock_lgb_ensemble_v1"
DEFAULT_TAIL_VETO_PARAMS: Dict[str, float] = {"tau": 0.30, "lambda": 2.0}
DEFAULT_DUAL_TAIL_VETO_PARAMS: Dict[str, float] = {
    "tau1": 0.30,
    "lambda1": 1.5,
    "tau2": 0.30,
    "lambda2": 1.5,
}


def _cs_zscore_target(y: pd.Series, dates: pd.Series, clip_val: float = 5.0) -> pd.Series:
    """日内截面 Z-Score 标签标准化（激活 huber_alpha=0.9 作为尾部避雷盾，保持原索引对齐）。"""
    y_num = pd.to_numeric(y, errors="coerce").astype(np.float64)
    d_key = pd.Series(pd.Series(dates).to_numpy(), index=y.index)
    g = y_num.groupby(d_key, sort=False)
    mean_d = g.transform("mean")
    std_d = g.transform("std")
    z = (y_num - mean_d) / std_d.where(std_d > 1e-12)
    return z.clip(-float(clip_val), float(clip_val)).astype(np.float32)


def _norm_ppf_approx(p: np.ndarray) -> np.ndarray:
    """
    Peter J. Acklam 标准正态分位函数有理逼近（纯 NumPy，零 scipy 依赖，|误差| < 1.15e-9）。
    输入会被安全裁剪至 [1e-12, 1 - 1e-12] 防止溢出。
    """
    arr = np.asarray(p, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return out
    pf = np.clip(arr[finite], 1e-12, 1.0 - 1e-12)
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    p_low = 0.02425
    p_high = 1.0 - p_low
    res = np.empty_like(pf)

    m_low = pf < p_low
    if m_low.any():
        q = np.sqrt(-2.0 * np.log(pf[m_low]))
        res[m_low] = (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    m_mid = (~m_low) & (pf <= p_high)
    if m_mid.any():
        q = pf[m_mid] - 0.5
        r = q * q
        res[m_mid] = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    m_high = pf > p_high
    if m_high.any():
        q = np.sqrt(-2.0 * np.log(1.0 - pf[m_high]))
        res[m_high] = -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    out[finite] = res
    return out


def _rank_pct_and_gauss(
    raw_mean: np.ndarray,
    date_key: Optional[pd.Series],
    use_date_group: bool,
) -> tuple[np.ndarray, np.ndarray]:
    s = pd.Series(raw_mean, dtype=np.float64)
    if use_date_group and date_key is not None:
        g = s.groupby(date_key, sort=False)
        r_pct = g.rank(pct=True).to_numpy(dtype=np.float64)
        r_avg = g.rank(method="average").to_numpy(dtype=np.float64)
        cnt = g.transform("count").clip(lower=1).to_numpy(dtype=np.float64)
    else:
        n = max(1, int(s.notna().sum()))
        r_pct = s.rank(pct=True).to_numpy(dtype=np.float64)
        r_avg = s.rank(method="average").to_numpy(dtype=np.float64)
        cnt = np.full(len(s), float(n), dtype=np.float64)
    u = np.clip((r_avg - 0.5) / cnt, 1e-6, 1.0 - 1e-6)
    return r_pct, _norm_ppf_approx(u)


def _blend_group_predictions(
    group_raws: List[np.ndarray],
    group_weights: List[float],
    date_key: Optional[pd.Series],
    use_date_group: bool,
    blend_method: str,
    blend_params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    if not group_raws:
        return np.zeros(0, dtype=np.float64)
    n_len = len(group_raws[0])
    if blend_method == "dual_tail_veto" and len(group_raws) >= 3:
        bp = blend_params or {}
        tau1 = float(bp.get("tau1", DEFAULT_DUAL_TAIL_VETO_PARAMS["tau1"]))
        lam1 = float(bp.get("lambda1", DEFAULT_DUAL_TAIL_VETO_PARAMS["lambda1"]))
        tau2 = float(bp.get("tau2", DEFAULT_DUAL_TAIL_VETO_PARAMS["tau2"]))
        lam2 = float(bp.get("lambda2", DEFAULT_DUAL_TAIL_VETO_PARAMS["lambda2"]))
        _, z_0 = _rank_pct_and_gauss(group_raws[0], date_key, use_date_group)
        r_1, _ = _rank_pct_and_gauss(group_raws[1], date_key, use_date_group)
        r_2, _ = _rank_pct_and_gauss(group_raws[2], date_key, use_date_group)
        return z_0 - lam1 * np.maximum(0.0, tau1 - r_1) - lam2 * np.maximum(0.0, tau2 - r_2)
    if blend_method == "tail_veto_hinge30" and len(group_raws) >= 2:
        bp = blend_params or {}
        tau = float(bp.get("tau", DEFAULT_TAIL_VETO_PARAMS["tau"]))
        lam = float(bp.get("lambda", DEFAULT_TAIL_VETO_PARAMS["lambda"]))
        _, z_0 = _rank_pct_and_gauss(group_raws[0], date_key, use_date_group)
        r_1, _ = _rank_pct_and_gauss(group_raws[1], date_key, use_date_group)
        return z_0 - lam * np.maximum(0.0, tau - r_1)

    total_w = sum(float(w) for w in group_weights)
    denom_w = total_w if total_w > 0.0 else 1.0
    blended = np.zeros(n_len, dtype=np.float64)
    for raw_g, w_g in zip(group_raws, group_weights):
        r_g, _ = _rank_pct_and_gauss(raw_g, date_key, use_date_group)
        blended += (float(w_g) / denom_w) * r_g
    return blended


def _is_binary_01_series(s: pd.Series) -> bool:
    valid = pd.to_numeric(s, errors="coerce").dropna()
    if valid.empty:
        return False
    uniq = set(np.unique(valid.to_numpy(dtype=np.float64)).tolist())
    return uniq.issubset({0.0, 1.0})


def cross_sectional_standardize(df_feat: pd.DataFrame, dates: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    全市场合格池统一截面标准化（决策 6-A）：
    - 按截面日期独立执行 MAD 去极值 (5 * MAD) 与 Z-Score 标准化，保留缺失值 NaN
    - 自动跳过二值 0/1 标志列（如 ma_bullish_flag），杜绝将布尔特征转化为每日市场宽度/日期指纹
    """
    if df_feat is None or df_feat.empty:
        return df_feat
    out = df_feat.copy()
    num_cols = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c])]
    if not num_cols:
        return out
    binary_cols = {c for c in num_cols if _is_binary_01_series(out[c])}
    std_cols = [c for c in num_cols if c not in binary_cols]
    if not std_cols:
        return out

    def _standardize_block(block: pd.DataFrame) -> pd.DataFrame:
        b = block.copy()
        for c in std_cols:
            s = b[c]
            valid = s.dropna()
            if len(valid) < 3:
                continue
            med = float(valid.median())
            mad = float((valid - med).abs().median())
            if mad > 1e-12:
                upper = med + 5.0 * 1.4826 * mad
                lower = med - 5.0 * 1.4826 * mad
                s = s.clip(lower=lower, upper=upper)
            std = float(s.std())
            if std > 1e-12:
                b[c] = (s - float(s.mean())) / std
        return b

    if dates is not None and dates.nunique() > 1:
        g_key = dates.reset_index(drop=True) if isinstance(dates, pd.Series) else pd.Series(dates)
        out = out.reset_index(drop=True)
        for c in std_cols:
            s = pd.to_numeric(out[c], errors="coerce").astype(np.float32)
            cnt = s.groupby(g_key, sort=False).transform("count")
            enough = cnt >= 3
            med = s.groupby(g_key, sort=False).transform("median")
            mad = (s - med).abs().groupby(g_key, sort=False).transform("median")
            clip_mask = enough & (mad > 1e-12)
            upper = med + np.float32(5.0 * 1.4826) * mad
            lower = med - np.float32(5.0 * 1.4826) * mad
            s_clip = s.where(~clip_mask, s.clip(lower=lower, upper=upper))
            mean_s = s_clip.groupby(g_key, sort=False).transform("mean")
            std_s = s_clip.groupby(g_key, sort=False).transform("std")
            z_mask = enough & (std_s > 1e-12)
            out[c] = ((s_clip - mean_s) / std_s).where(z_mask, s_clip).astype(np.float32)
        out.index = df_feat.index
        return out
    return _standardize_block(out)


class QuantLGBModel:
    def __init__(
        self,
        objective: str = "huber",
        huber_alpha: float = 0.9,
        lambda_l2: float = 1.0,
        min_child_samples: int = 50,
    ):
        self.model = None
        self.objective = objective
        self.huber_alpha = float(huber_alpha)
        self.lambda_l2 = float(lambda_l2)
        self.min_child_samples = int(min_child_samples)
        self.summary: Dict[str, Any] = {}
        self.ensemble_groups: List[Dict[str, Any]] = []
        self.ensemble_meta: Dict[str, Any] = {}

    @property
    def is_ensemble(self) -> bool:
        return bool(self.ensemble_groups)

    def _build_params(self, eff_min_child: int, seed: int = 42) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "objective": self.objective,
            "metric": "rmse",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "lambda_l2": self.lambda_l2,
            "min_child_samples": eff_min_child,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "seed": int(seed),
            "deterministic": True,
            "n_jobs": 8,
            "verbose": -1,
        }
        if self.objective == "huber":
            params["alpha"] = self.huber_alpha
        return params

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        valid_X: Optional[pd.DataFrame] = None,
        valid_y: Optional[pd.Series] = None,
        num_boost_round: int = 100,
        early_stopping_rounds: int = 50,
        seed: int = 42,
    ):
        self.ensemble_groups = []
        self.ensemble_meta = {}
        train_data = lgb.Dataset(X, label=y)
        eff_min_child = (
            min(self.min_child_samples, max(5, len(X) // 10))
            if len(X) < 200
            else self.min_child_samples
        )
        params = self._build_params(eff_min_child, seed=seed)
        valid_sets = [train_data]
        valid_names = ["train"]
        callbacks = []
        if valid_X is not None and valid_y is not None and len(valid_X) > 0:
            valid_data = lgb.Dataset(valid_X, label=valid_y, reference=train_data)
            valid_sets.append(valid_data)
            valid_names.append("valid")
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False))

        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks if callbacks else None,
        )

    def train_walk_forward(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        dates: pd.Series,
        purge_days: int = 5,
        embargo_days: int = 2,
        n_splits: int = 4,
        train_ratio: float = 0.8,
        num_boost_round: int = 200,
        early_stopping_rounds: int = 50,
    ) -> Dict[str, Any]:
        """
        带 Purge + Embargo 隔离带的扩展窗多折时序 Walk-Forward 训练与样本外 IC/ICIR 验证。
        - len(unique_dates) < 10: 退化保底训练，返回零指标
        - 10 <= len(unique_dates) < 60 或 n_splits <= 1: 单折 80/20 切分（兼容小样本单测）
        - len(unique_dates) >= 60 且 n_splits > 1: 前 40% 作为最小训练窗，后 60% 均分为 n_splits 个连续验证折，
          每折训练集与验证集之间严格隔离 purge_days + embargo_days 个交易日，并以各折 best_iteration 中位数重训全样本。
        """
        purge_d = max(0, int(purge_days))
        embargo_d = max(0, int(embargo_days))
        gap_d = purge_d + embargo_d

        dates_arr = pd.Series(dates).to_numpy()
        valid_date_mask = ~pd.isna(dates_arr)
        unique_dates = sorted(pd.unique(dates_arr[valid_date_mask]).tolist())
        if len(unique_dates) < 10:
            self.train(X, y, num_boost_round=min(100, num_boost_round))
            return {
                "oos_samples": 0,
                "oos_ic": 0.0,
                "oos_rank_ic": 0.0,
                "oos_rank_icir": 0.0,
                "oos_rmse": 0.0,
                "oos_fold_positive_ratio": 0.0,
                "fold_metrics": [],
                "n_splits_used": 0,
                "purge_days": purge_d,
                "embargo_days": embargo_d,
            }

        splits: List[tuple[int, int, int]] = []
        n_dates = len(unique_dates)
        if n_dates < 60 or int(n_splits) <= 1:
            split_idx = max(4, int(n_dates * train_ratio))
            train_end_idx = split_idx - gap_d
            if train_end_idx < 2:
                train_end_idx = max(2, split_idx - purge_d)
            splits.append((train_end_idx, split_idx, n_dates))
        else:
            base_train_end = max(10, int(n_dates * 0.4))
            val_chunks = np.array_split(np.arange(base_train_end, n_dates), int(n_splits))
            for chunk in val_chunks:
                if len(chunk) == 0:
                    continue
                val_start_idx = int(chunk[0])
                val_end_idx = int(chunk[-1]) + 1
                train_end_idx = val_start_idx - gap_d
                if train_end_idx < 10:
                    continue
                splits.append((train_end_idx, val_start_idx, val_end_idx))

        all_ics: List[float] = []
        all_rank_ics: List[float] = []
        all_sq_errs: List[np.ndarray] = []
        all_best_iters: List[int] = []
        fold_metrics: List[Dict[str, Any]] = []
        total_oos_samples = 0

        for fold_idx, (train_end_idx, val_start_idx, val_end_idx) in enumerate(splits, start=1):
            tr_dates = unique_dates[:train_end_idx]
            va_dates = unique_dates[val_start_idx:val_end_idx]
            train_mask = np.isin(dates_arr, tr_dates)
            valid_mask = np.isin(dates_arr, va_dates)

            X_tr, y_tr = X.loc[train_mask], y.loc[train_mask]
            X_va, y_va = X.loc[valid_mask], y.loc[valid_mask]

            if len(X_va) < 5 or len(X_tr) < 10:
                continue

            self.train(
                X_tr,
                y_tr,
                valid_X=X_va,
                valid_y=y_va,
                num_boost_round=num_boost_round,
                early_stopping_rounds=early_stopping_rounds,
            )
            preds_va = self.predict(X_va)
            y_va_vals = y_va.to_numpy(dtype=np.float64)
            sq_err = (preds_va - y_va_vals) ** 2
            fold_rmse = float(np.sqrt(np.mean(sq_err)))
            best_iter_f = int(getattr(self.model, "best_iteration", 0) or self.get_num_trees() or 100)

            eval_df = pd.DataFrame({
                "date": dates_arr[valid_mask],
                "pred": preds_va,
                "target": y_va_vals,
            })
            f_ics: List[float] = []
            f_rank_ics: List[float] = []
            for _, grp in eval_df.groupby("date", sort=False):
                if len(grp) >= 3 and grp["pred"].std() > 1e-12 and grp["target"].std() > 1e-12:
                    ic_val = grp["pred"].corr(grp["target"], method="pearson")
                    ric_val = grp["pred"].corr(grp["target"], method="spearman")
                    if pd.notna(ic_val):
                        f_ics.append(float(ic_val))
                    if pd.notna(ric_val):
                        f_rank_ics.append(float(ric_val))

            fold_ic = float(np.nanmean(f_ics)) if f_ics else 0.0
            fold_ric = float(np.nanmean(f_rank_ics)) if f_rank_ics else 0.0
            fold_ric_std = float(np.std(f_rank_ics)) if len(f_rank_ics) >= 2 else 0.0
            fold_ricir = float(fold_ric / fold_ric_std) if fold_ric_std > 1e-12 else 0.0

            fold_metrics.append({
                "fold": int(fold_idx),
                "train_start": str(tr_dates[0]),
                "train_end": str(tr_dates[-1]),
                "val_start": str(va_dates[0]),
                "val_end": str(va_dates[-1]),
                "gap_days": int(val_start_idx - train_end_idx),
                "train_samples": int(len(X_tr)),
                "val_samples": int(len(X_va)),
                "oos_ic": round(fold_ic, 4),
                "oos_rank_ic": round(fold_ric, 4),
                "oos_rank_icir": round(fold_ricir, 4),
                "oos_rmse": round(fold_rmse, 4),
                "best_iteration": best_iter_f,
            })

            all_ics.extend(f_ics)
            all_rank_ics.extend(f_rank_ics)
            all_sq_errs.append(sq_err)
            all_best_iters.append(best_iter_f)
            total_oos_samples += int(len(X_va))

        if not fold_metrics:
            self.train(X, y, num_boost_round=100)
            return {
                "oos_samples": 0,
                "oos_ic": 0.0,
                "oos_rank_ic": 0.0,
                "oos_rank_icir": 0.0,
                "oos_rmse": 0.0,
                "oos_fold_positive_ratio": 0.0,
                "fold_metrics": [],
                "n_splits_used": 0,
                "purge_days": purge_d,
                "embargo_days": embargo_d,
            }

        oos_rmse = float(np.sqrt(np.mean(np.concatenate(all_sq_errs))))
        oos_ic = float(np.nanmean(all_ics)) if all_ics else 0.0
        oos_rank_ic = float(np.nanmean(all_rank_ics)) if all_rank_ics else 0.0
        oos_ric_std = float(np.std(all_rank_ics)) if len(all_rank_ics) >= 2 else 0.0
        oos_rank_icir = float(oos_rank_ic / oos_ric_std) if oos_ric_std > 1e-12 else 0.0
        pos_folds = sum(1 for fm in fold_metrics if fm["oos_rank_ic"] > 0.0)
        oos_fold_pos_ratio = float(pos_folds / len(fold_metrics))

        # 使用所有有效折 best_iteration 的中位数重训全样本，抑制单一周期早停过拟合
        median_iter = int(np.median(all_best_iters)) if all_best_iters else 100
        self.train(X, y, num_boost_round=max(20, min(median_iter, 100)))

        return {
            "oos_samples": int(total_oos_samples),
            "oos_ic": round(oos_ic, 4),
            "oos_rank_ic": round(oos_rank_ic, 4),
            "oos_rank_icir": round(oos_rank_icir, 4),
            "oos_rmse": round(oos_rmse, 4),
            "oos_fold_positive_ratio": round(oos_fold_pos_ratio, 4),
            "n_splits_used": int(len(fold_metrics)),
            "purge_days": purge_d,
            "embargo_days": embargo_d,
            "fold_metrics": fold_metrics,
        }

    def train_walk_forward_ensemble(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        dates: pd.Series,
        feature_groups: List[tuple[str, float, List[str]]],
        seeds: tuple[int, ...] = (42, 1024, 2026),
        purge_days: int = 5,
        embargo_days: int = 2,
        n_splits: int = 4,
        train_ratio: float = 0.8,
        num_boost_round: int = 200,
        early_stopping_rounds: int = 50,
        blend_method: str = "tail_veto_hinge30",
        blend_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        单文件原子双特征组多种子融合 Walk-Forward 训练：
        - 默认采用 P0-① 实证胜出的 `tail_veto_hinge30`（z_0 - lambda * max(0, tau - r_1)），
          保留主组 V2 量价头部厚度，仅对辅组基本面加速后 30% 恶化股施加单边软惩罚；
        - 同时保留 `cross_sectional_rank_equal` 以向后兼容旧版 50/50 均匀百分位融合。
        """
        if not feature_groups:
            raise ValueError("feature_groups 不能为空")
        valid_groups: List[tuple[str, float, List[str], str]] = []
        for g_item in feature_groups:
            if len(g_item) >= 4:
                g_name, g_weight, g_cols, g_tmode = g_item[0], g_item[1], g_item[2], str(g_item[3] or "raw")
            else:
                g_name, g_weight, g_cols = g_item[0], g_item[1], g_item[2]
                g_tmode = "raw"
            if len(g_cols) > 0:
                valid_groups.append((str(g_name), float(g_weight), list(g_cols), g_tmode))
        if not valid_groups:
            raise ValueError("feature_groups 中无有效特征列")
        total_w = sum(g_w for _, g_w, _, _ in valid_groups)
        if total_w <= 0.0:
            raise ValueError("feature_groups 权重和必须为正数")

        eff_blend_method = str(blend_method or "tail_veto_hinge30")
        if eff_blend_method == "dual_tail_veto":
            eff_blend_params: Dict[str, Any] = {
                "tau1": float((blend_params or {}).get("tau1", DEFAULT_DUAL_TAIL_VETO_PARAMS["tau1"])),
                "lambda1": float((blend_params or {}).get("lambda1", DEFAULT_DUAL_TAIL_VETO_PARAMS["lambda1"])),
                "tau2": float((blend_params or {}).get("tau2", DEFAULT_DUAL_TAIL_VETO_PARAMS["tau2"])),
                "lambda2": float((blend_params or {}).get("lambda2", DEFAULT_DUAL_TAIL_VETO_PARAMS["lambda2"])),
            }
        elif eff_blend_method == "tail_veto_hinge30":
            eff_blend_params = {
                "tau": float((blend_params or {}).get("tau", DEFAULT_TAIL_VETO_PARAMS["tau"])),
                "lambda": float((blend_params or {}).get("lambda", DEFAULT_TAIL_VETO_PARAMS["lambda"])),
            }
        else:
            eff_blend_params = dict(blend_params or {})

        y_zscore: Optional[pd.Series] = None
        if any(g_tmode == "cs_zscore" for _, _, _, g_tmode in valid_groups):
            y_zscore = _cs_zscore_target(y, pd.Series(pd.Series(dates).to_numpy(), index=y.index), clip_val=5.0)

        purge_d = max(0, int(purge_days))
        embargo_d = max(0, int(embargo_days))
        gap_d = purge_d + embargo_d
        seed_tuple = tuple(int(s) for s in seeds) if seeds else (42,)

        dates_arr = pd.Series(dates).to_numpy()
        valid_date_mask = ~pd.isna(dates_arr)
        unique_dates = sorted(pd.unique(dates_arr[valid_date_mask]).tolist())
        n_dates = len(unique_dates)

        splits: List[tuple[int, int, int]] = []
        if n_dates >= 10:
            if n_dates < 60 or int(n_splits) <= 1:
                split_idx = max(4, int(n_dates * train_ratio))
                train_end_idx = split_idx - gap_d
                if train_end_idx < 2:
                    train_end_idx = max(2, split_idx - purge_d)
                splits.append((train_end_idx, split_idx, n_dates))
            else:
                base_train_end = max(10, int(n_dates * 0.4))
                val_chunks = np.array_split(np.arange(base_train_end, n_dates), int(n_splits))
                for chunk in val_chunks:
                    if len(chunk) == 0:
                        continue
                    val_start_idx = int(chunk[0])
                    val_end_idx = int(chunk[-1]) + 1
                    train_end_idx = val_start_idx - gap_d
                    if train_end_idx < 10:
                        continue
                    splits.append((train_end_idx, val_start_idx, val_end_idx))

        group_best_iters: Dict[str, List[int]] = {g_name: [] for g_name, _, _, _ in valid_groups}
        all_ics: List[float] = []
        all_rank_ics: List[float] = []
        all_sq_errs: List[np.ndarray] = []
        fold_metrics: List[Dict[str, Any]] = []
        total_oos_samples = 0

        for fold_idx, (train_end_idx, val_start_idx, val_end_idx) in enumerate(splits, start=1):
            tr_dates = unique_dates[:train_end_idx]
            va_dates = unique_dates[val_start_idx:val_end_idx]
            train_mask = np.isin(dates_arr, tr_dates)
            valid_mask = np.isin(dates_arr, va_dates)

            y_tr = y.loc[train_mask]
            y_va = y.loc[valid_mask]
            if len(y_va) < 5 or len(y_tr) < 10:
                continue

            va_dates_arr = dates_arr[valid_mask]
            va_dates_ser = pd.Series(va_dates_arr)
            y_va_vals = y_va.to_numpy(dtype=np.float64)
            eff_min_child = (
                min(self.min_child_samples, max(5, len(y_tr) // 10))
                if len(y_tr) < 200
                else self.min_child_samples
            )

            blended_raw_va = np.zeros(len(y_va), dtype=np.float64)
            raw_w_total = 0.0
            group_raws_va: List[np.ndarray] = []
            group_weights_va: List[float] = []
            fold_best_iters: List[int] = []

            for g_name, g_weight, g_cols, g_tmode in valid_groups:
                y_g = y_zscore if (g_tmode == "cs_zscore" and y_zscore is not None) else y
                y_tr_g = y_g.loc[train_mask]
                y_va_g = y_g.loc[valid_mask]
                X_tr_g = X.loc[train_mask, g_cols]
                X_va_g = X.loc[valid_mask, g_cols]
                ds_tr = lgb.Dataset(X_tr_g, label=y_tr_g, free_raw_data=False)
                ds_va = lgb.Dataset(X_va_g, label=y_va_g, reference=ds_tr, free_raw_data=False)
                p_va_sum = np.zeros(len(y_va), dtype=np.float64)
                for sd in seed_tuple:
                    params_s = self._build_params(eff_min_child, seed=sd)
                    booster = lgb.train(
                        params_s,
                        ds_tr,
                        num_boost_round=num_boost_round,
                        valid_sets=[ds_tr, ds_va],
                        valid_names=["train", "valid"],
                        callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                    )
                    p_va_sum += booster.predict(X_va_g)
                    b_iter = int(getattr(booster, "best_iteration", 0) or booster.num_trees() or 100)
                    group_best_iters[g_name].append(b_iter)
                    fold_best_iters.append(b_iter)
                    del booster
                del ds_tr, ds_va
                p_va_g = p_va_sum / float(len(seed_tuple))
                if g_tmode == "raw":
                    blended_raw_va += g_weight * p_va_g
                    raw_w_total += g_weight
                group_raws_va.append(p_va_g)
                group_weights_va.append(g_weight)

            if raw_w_total > 0.0:
                blended_raw_va = blended_raw_va / raw_w_total
            elif group_raws_va:
                blended_raw_va = np.mean(group_raws_va, axis=0)

            blended_rank_va = _blend_group_predictions(
                group_raws_va,
                group_weights_va,
                va_dates_ser,
                bool(va_dates_ser.nunique() > 1),
                eff_blend_method,
                eff_blend_params,
            )

            sq_err = (blended_raw_va - y_va_vals) ** 2
            fold_rmse = float(np.sqrt(np.mean(sq_err)))

            eval_df = pd.DataFrame({
                "date": va_dates_arr,
                "pred": blended_rank_va,
                "target": y_va_vals,
            })
            f_ics: List[float] = []
            f_rank_ics: List[float] = []
            for _, grp in eval_df.groupby("date", sort=False):
                if len(grp) >= 3 and grp["pred"].std() > 1e-12 and grp["target"].std() > 1e-12:
                    ic_val = grp["pred"].corr(grp["target"], method="pearson")
                    ric_val = grp["pred"].corr(grp["target"], method="spearman")
                    if pd.notna(ic_val):
                        f_ics.append(float(ic_val))
                    if pd.notna(ric_val):
                        f_rank_ics.append(float(ric_val))

            fold_ic = float(np.nanmean(f_ics)) if f_ics else 0.0
            fold_ric = float(np.nanmean(f_rank_ics)) if f_rank_ics else 0.0
            fold_ric_std = float(np.std(f_rank_ics)) if len(f_rank_ics) >= 2 else 0.0
            fold_ricir = float(fold_ric / fold_ric_std) if fold_ric_std > 1e-12 else 0.0

            fold_metrics.append({
                "fold": int(fold_idx),
                "train_start": str(tr_dates[0]),
                "train_end": str(tr_dates[-1]),
                "val_start": str(va_dates[0]),
                "val_end": str(va_dates[-1]),
                "gap_days": int(val_start_idx - train_end_idx),
                "train_samples": int(len(y_tr)),
                "val_samples": int(len(y_va)),
                "oos_ic": round(fold_ic, 4),
                "oos_rank_ic": round(fold_ric, 4),
                "oos_rank_icir": round(fold_ricir, 4),
                "oos_rmse": round(fold_rmse, 4),
                "best_iteration": int(np.median(fold_best_iters)) if fold_best_iters else 100,
            })

            all_ics.extend(f_ics)
            all_rank_ics.extend(f_rank_ics)
            all_sq_errs.append(sq_err)
            total_oos_samples += int(len(y_va))

        # 使用各组有效折 best_iteration 中位数在全样本上重训各组全部种子
        eff_min_child_full = (
            min(self.min_child_samples, max(5, len(X) // 10))
            if len(X) < 200
            else self.min_child_samples
        )
        trained_groups: List[Dict[str, Any]] = []
        for g_name, g_weight, g_cols, g_tmode in valid_groups:
            y_full_g = y_zscore if (g_tmode == "cs_zscore" and y_zscore is not None) else y
            iters_g = group_best_iters[g_name]
            final_rounds_g = max(20, min(int(np.median(iters_g)) if iters_g else min(100, num_boost_round), 100))
            ds_full = lgb.Dataset(X[g_cols], label=y_full_g, free_raw_data=False)
            boosters_g: List[lgb.Booster] = []
            for sd in seed_tuple:
                params_s = self._build_params(eff_min_child_full, seed=sd)
                b_full = lgb.train(
                    params_s,
                    ds_full,
                    num_boost_round=final_rounds_g,
                    valid_sets=[ds_full],
                    valid_names=["train"],
                )
                boosters_g.append(b_full)
            del ds_full
            trained_groups.append({
                "name": g_name,
                "weight": float(g_weight),
                "target_mode": g_tmode,
                "features": list(g_cols),
                "boosters": boosters_g,
            })

        self.ensemble_groups = trained_groups
        self.model = self.ensemble_groups[0]["boosters"][0]
        self.ensemble_meta = {
            "format": ENSEMBLE_FORMAT_TAG,
            "blend_method": eff_blend_method,
            "blend_params": eff_blend_params,
            "seeds": list(seed_tuple),
            "groups": [
                {
                    "name": g["name"],
                    "weight": g["weight"],
                    "target_mode": g.get("target_mode", "raw"),
                    "n_features": len(g["features"]),
                    "n_seeds": len(g["boosters"]),
                    "num_trees": [b.num_trees() for b in g["boosters"]],
                }
                for g in self.ensemble_groups
            ],
        }

        if not fold_metrics:
            return {
                "oos_samples": 0,
                "oos_ic": 0.0,
                "oos_rank_ic": 0.0,
                "oos_rank_icir": 0.0,
                "oos_rmse": 0.0,
                "oos_fold_positive_ratio": 0.0,
                "fold_metrics": [],
                "n_splits_used": 0,
                "purge_days": purge_d,
                "embargo_days": embargo_d,
                "ensemble_meta": self.ensemble_meta,
            }

        oos_rmse = float(np.sqrt(np.mean(np.concatenate(all_sq_errs))))
        oos_ic = float(np.nanmean(all_ics)) if all_ics else 0.0
        oos_rank_ic = float(np.nanmean(all_rank_ics)) if all_rank_ics else 0.0
        oos_ric_std = float(np.std(all_rank_ics)) if len(all_rank_ics) >= 2 else 0.0
        oos_rank_icir = float(oos_rank_ic / oos_ric_std) if oos_ric_std > 1e-12 else 0.0
        pos_folds = sum(1 for fm in fold_metrics if fm["oos_rank_ic"] > 0.0)
        oos_fold_pos_ratio = float(pos_folds / len(fold_metrics))

        return {
            "oos_samples": int(total_oos_samples),
            "oos_ic": round(oos_ic, 4),
            "oos_rank_ic": round(oos_rank_ic, 4),
            "oos_rank_icir": round(oos_rank_icir, 4),
            "oos_rmse": round(oos_rmse, 4),
            "oos_fold_positive_ratio": round(oos_fold_pos_ratio, 4),
            "n_splits_used": int(len(fold_metrics)),
            "purge_days": purge_d,
            "embargo_days": embargo_d,
            "fold_metrics": fold_metrics,
            "ensemble_meta": self.ensemble_meta,
        }

    def get_expected_features(self) -> List[str]:
        if self.ensemble_groups:
            seen: set[str] = set()
            ordered: List[str] = []
            for g in self.ensemble_groups:
                for col in g["features"]:
                    if col not in seen:
                        seen.add(col)
                        ordered.append(col)
            return ordered
        if self.model is not None:
            return list(self.model.feature_name())
        return []

    def predict(self, X: pd.DataFrame, dates: Optional[pd.Series] = None) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        if self.ensemble_groups:
            date_key = pd.Series(dates).reset_index(drop=True) if dates is not None else None
            use_date_group = bool(date_key is not None and date_key.nunique() > 1)
            group_raws: List[np.ndarray] = []
            group_weights: List[float] = []
            for g in self.ensemble_groups:
                g_cols = g["features"]
                X_g = pd.DataFrame(index=X.index)
                for c in g_cols:
                    X_g[c] = X[c] if c in X.columns else np.float32(np.nan)
                boosters = g["boosters"]
                raw_sum = np.zeros(len(X), dtype=np.float64)
                for b in boosters:
                    raw_sum += b.predict(X_g)
                group_raws.append(raw_sum / float(max(1, len(boosters))))
                group_weights.append(float(g["weight"]))
            blend_method = str(self.ensemble_meta.get("blend_method", "cross_sectional_rank_equal"))
            blend_params = self.ensemble_meta.get("blend_params") or {}
            return _blend_group_predictions(
                group_raws,
                group_weights,
                date_key,
                use_date_group,
                blend_method,
                blend_params,
            )
        if self.model is None:
            return np.zeros(len(X))
        return self.model.predict(X)

    def save(self, path: str):
        if self.ensemble_groups:
            payload = {
                "format": ENSEMBLE_FORMAT_TAG,
                "blend_method": str(self.ensemble_meta.get("blend_method", "cross_sectional_rank_equal")),
                "blend_params": dict(self.ensemble_meta.get("blend_params") or {}),
                "seeds": list(self.ensemble_meta.get("seeds", [])),
                "groups": [
                    {
                        "name": g["name"],
                        "weight": float(g["weight"]),
                        "target_mode": str(g.get("target_mode", "raw")),
                        "features": list(g["features"]),
                        "models": [b.model_to_string() for b in g["boosters"]],
                    }
                    for g in self.ensemble_groups
                ],
            }
            tmp_path = f"{path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp_path, path)
            return
        if self.model:
            self.model.save_model(path)

    def load(self, path: str):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.read(64)
        if head.lstrip().startswith("{"):
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, dict) and payload.get("format") == ENSEMBLE_FORMAT_TAG:
                loaded_groups: List[Dict[str, Any]] = []
                for g in payload.get("groups", []):
                    boosters = [lgb.Booster(model_str=m_str) for m_str in g.get("models", [])]
                    if not boosters:
                        raise ValueError(f"融合模型组 {g.get('name')} 缺少子模型权重")
                    loaded_groups.append({
                        "name": str(g.get("name", "group")),
                        "weight": float(g.get("weight", 1.0)),
                        "target_mode": str(g.get("target_mode", "raw")),
                        "features": list(g.get("features", [])),
                        "boosters": boosters,
                    })
                if not loaded_groups:
                    raise ValueError("融合模型文件未包含任何有效特征组")
                self.ensemble_groups = loaded_groups
                self.model = loaded_groups[0]["boosters"][0]
                self.ensemble_meta = {
                    "format": ENSEMBLE_FORMAT_TAG,
                    "blend_method": str(payload.get("blend_method", "cross_sectional_rank_equal")),
                    "blend_params": dict(payload.get("blend_params") or {}),
                    "seeds": [int(s) for s in payload.get("seeds", [])],
                    "groups": [
                        {
                            "name": g["name"],
                            "weight": g["weight"],
                            "target_mode": g.get("target_mode", "raw"),
                            "n_features": len(g["features"]),
                            "n_seeds": len(g["boosters"]),
                            "num_trees": [b.num_trees() for b in g["boosters"]],
                        }
                        for g in self.ensemble_groups
                    ],
                }
                return
        self.ensemble_groups = []
        self.ensemble_meta = {}
        self.model = lgb.Booster(model_file=path)

    def get_feature_importance(self) -> dict:
        if self.ensemble_groups:
            total_w = sum(float(g["weight"]) for g in self.ensemble_groups)
            denom_w = total_w if total_w > 0.0 else 1.0
            agg: Dict[str, float] = {}
            for g in self.ensemble_groups:
                boosters = g["boosters"]
                if not boosters:
                    continue
                b_share = (float(g["weight"]) / denom_w) / float(len(boosters))
                for b in boosters:
                    names = b.feature_name()
                    importances = b.feature_importance(importance_type="gain")
                    tot = float(sum(importances)) if sum(importances) > 0 else 1.0
                    for k, v in zip(names, importances):
                        agg[k] = agg.get(k, 0.0) + b_share * float(v / tot)
            res = {k: round(float(v), 4) for k, v in agg.items()}
            return dict(sorted(res.items(), key=lambda x: x[1], reverse=True))
        if self.model is None:
            return {}
        names = self.model.feature_name()
        importances = self.model.feature_importance(importance_type="gain")
        total = float(sum(importances)) if sum(importances) > 0 else 1.0
        res = {k: round(float(v / total), 4) for k, v in zip(names, importances)}
        return dict(sorted(res.items(), key=lambda x: x[1], reverse=True))

    def get_num_trees(self) -> int:
        if self.ensemble_groups:
            tree_counts = [b.num_trees() for g in self.ensemble_groups for b in g["boosters"]]
            return int(round(float(np.mean(tree_counts)))) if tree_counts else 0
        if self.model is None:
            return 0
        return self.model.num_trees()
