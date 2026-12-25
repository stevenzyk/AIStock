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
        train_ratio: float = 0.8,
        num_boost_round: int = 200,
        early_stopping_rounds: int = 50,
    ) -> Dict[str, Any]:
        """
        带 Purge 隔离带 (5 个交易日，防止 5 日标签边界重叠) 的时序 Walk-Forward 训练与样本外 IC 验证。
        """
        unique_dates = sorted(pd.Series(dates).dropna().unique())
        if len(unique_dates) < 10:
            self.train(X, y, num_boost_round=min(100, num_boost_round))
            return {"oos_samples": 0, "oos_ic": 0.0, "oos_rank_ic": 0.0, "oos_rmse": 0.0}

        split_idx = max(4, int(len(unique_dates) * train_ratio))
        train_end_idx = max(2, split_idx - purge_days)
        train_dates = set(unique_dates[:train_end_idx])
        valid_dates = set(unique_dates[split_idx:])

        train_mask = pd.Series(dates).isin(train_dates).values
        valid_mask = pd.Series(dates).isin(valid_dates).values

        X_tr, y_tr = X.loc[train_mask], y.loc[train_mask]
        X_va, y_va = X.loc[valid_mask], y.loc[valid_mask]

        if len(X_va) < 5 or len(X_tr) < 10:
            self.train(X, y, num_boost_round=100)
            return {"oos_samples": 0, "oos_ic": 0.0, "oos_rank_ic": 0.0, "oos_rmse": 0.0}

        self.train(
            X_tr,
            y_tr,
            valid_X=X_va,
            valid_y=y_va,
            num_boost_round=num_boost_round,
            early_stopping_rounds=early_stopping_rounds,
        )
        preds_va = self.predict(X_va)
        oos_rmse = float(np.sqrt(np.mean((preds_va - y_va.values) ** 2)))

        eval_df = pd.DataFrame({
            "date": pd.Series(dates).loc[valid_mask].values,
            "pred": preds_va,
            "target": y_va.values,
        })
        ics: List[float] = []
        rank_ics: List[float] = []
        for _, grp in eval_df.groupby("date"):
            if len(grp) >= 3 and grp["pred"].std() > 1e-12 and grp["target"].std() > 1e-12:
                ics.append(float(grp["pred"].corr(grp["target"], method="pearson")))
                rank_ics.append(float(grp["pred"].corr(grp["target"], method="spearman")))

        # 用全量非近期 purge 样本或全量数据做最终模型权重落盘前保底（若验证集早停树数较少则用最佳轮数重训全样本）
        best_iter = getattr(self.model, "best_iteration", 0) or 100
        self.train(X, y, num_boost_round=max(20, min(int(best_iter), 100)))

        return {
            "oos_samples": int(len(X_va)),
            "oos_ic": round(float(np.nanmean(ics)) if ics else 0.0, 4),
            "oos_rank_ic": round(float(np.nanmean(rank_ics)) if rank_ics else 0.0, 4),
            "oos_rmse": round(oos_rmse, 4),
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
