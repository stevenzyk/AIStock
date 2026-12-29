from __future__ import annotations

from typing import Any, Dict, List, Optional
import lightgbm as lgb
import numpy as np
import pandas as pd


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

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        valid_X: Optional[pd.DataFrame] = None,
        valid_y: Optional[pd.Series] = None,
        num_boost_round: int = 100,
        early_stopping_rounds: int = 50,
    ):
        train_data = lgb.Dataset(X, label=y)
        eff_min_child = (
            min(self.min_child_samples, max(5, len(X) // 10))
            if len(X) < 200
            else self.min_child_samples
        )
        params = {
            "objective": self.objective,
            "metric": "rmse",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "lambda_l2": self.lambda_l2,
            "min_child_samples": eff_min_child,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "seed": 42,
            "deterministic": True,
            "n_jobs": 8,
            "verbose": -1,
        }
        if self.objective == "huber":
            params["alpha"] = self.huber_alpha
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

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return np.zeros(len(X))
        return self.model.predict(X)

    def save(self, path: str):
        if self.model:
            self.model.save_model(path)

    def load(self, path: str):
        self.model = lgb.Booster(model_file=path)

    def get_feature_importance(self) -> dict:
        if self.model is None:
            return {}
        names = self.model.feature_name()
        importances = self.model.feature_importance(importance_type="gain")
        total = float(sum(importances)) if sum(importances) > 0 else 1.0
        res = {k: round(float(v / total), 4) for k, v in zip(names, importances)}
        return dict(sorted(res.items(), key=lambda x: x[1], reverse=True))

    def get_num_trees(self) -> int:
        if self.model is None:
            return 0
        return self.model.num_trees()
