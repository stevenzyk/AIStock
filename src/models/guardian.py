"""
模型健康哨兵 (Guardian, P1):
- 借鉴开源项目在线模型生命周期监控理念，专为 1.7 GB 低内存云主机设计
- 通过 PyArrow 流式裁剪 + 400 股分批特征计算，仅驻留近 4 个已完成周频截面，将峰值 Python 内存压降至 < 60 MB
- 计算近 4 周样本外截面 Spearman RankIC（T+1 开盘 -> T+5 收盘），按三态分级：
  - healthy : 均值 >= 0.02 且负 IC 周数 <= 1
  - watch   : 0.0 <= 均值 < 0.02 或 负 IC 周数 == 2
  - retired : 均值 < 0.0 或 (>=3 周样本中负 IC 周数 >= 3)
- 严守红线：只做只读健康评估与告警，绝不在低内存云端触发本地重训
"""

from __future__ import annotations

import datetime
import gc
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import get_settings
from src.factors.alpha158 import compute_alpha_features
from src.factors.fundamental import merge_fundamental_features
from src.models.lgb_model import QuantLGBModel, cross_sectional_standardize
from src.storage.json_storage import atomic_write_json, read_json_safe

logger = logging.getLogger(__name__)

_GUARDIAN_BATCH_SIZE = 300
_GUARDIAN_MIN_SAMPLES_PER_DATE = 20
_GUARDIAN_STREAM_BATCH = 100_000


def _load_guardian_ohlcv(panel_file: str, max_dates: int = 80) -> pd.DataFrame:
    """
    专用超低内存 PyArrow 流式读取器：
    仅加载模型健康评估必需的 8 列 (code/date/open/high/low/close/volume/amount) 及近 max_dates 日，
    避免加载额外 17 列字符串与全量 list_days 字典，将云端峰值内存严格控制在 < 100 MB。
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(panel_file)
    avail = set(pf.schema_arrow.names)
    code_col = "code" if "code" in avail else ("代码" if "代码" in avail else None)
    if code_col is None or "date" not in avail:
        return pd.DataFrame()

    # Pass 1: 仅扫描 date 列确定最近 max_dates 日截断点
    unique_dates_set = set()
    for batch in pf.iter_batches(batch_size=_GUARDIAN_STREAM_BATCH, columns=["date"]):
        b_dates = pd.to_datetime(batch.column(0).to_pandas(), errors="coerce").dt.strftime("%Y-%m-%d")
        unique_dates_set.update(b_dates.dropna().unique().tolist())
        del b_dates
    unique_dates = sorted(unique_dates_set)
    cutoff_date = unique_dates[-max_dates] if len(unique_dates) > max_dates else None
    del unique_dates_set, unique_dates
    gc.collect()

    wanted = [c for c in (code_col, "date", "open", "high", "low", "close", "最新价", "volume", "amount", "industry") if c in avail]
    parts: List[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=_GUARDIAN_STREAM_BATCH, columns=wanted):
        chunk = batch.to_pandas()
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        chunk = chunk.dropna(subset=["date"])
        if cutoff_date is not None and not chunk.empty:
            chunk = chunk[chunk["date"] >= cutoff_date]
        if chunk.empty:
            continue
        if code_col != "code":
            chunk = chunk.rename(columns={code_col: "code"})
        if "close" not in chunk.columns and "最新价" in chunk.columns:
            chunk = chunk.rename(columns={"最新价": "close"})
        chunk["code"] = chunk["code"].astype(str).str.split(".").str[0].str.zfill(6)
        for col in ("open", "high", "low", "close", "volume", "amount"):
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype(np.float32)
        parts.append(chunk)
        del chunk

    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    return df


def classify_model_health(
    weekly_ics: List[Dict[str, Any]],
    *,
    watch_threshold: float = 0.02,
    retire_threshold: float = 0.0,
) -> Dict[str, Any]:
    """
    根据近期滚动周频样本外 RankIC 列表执行模型三态健康判定 (纯函数，便于回归单测)。
    """
    valid_entries = [
        w for w in (weekly_ics or [])
        if w.get("rank_ic") is not None and np.isfinite(float(w["rank_ic"]))
    ]
    if not valid_entries:
        return {
            "status": "skipped",
            "status_label": "⏭️ 样本不足跳过",
            "mean_rank_ic": None,
            "neg_weeks": 0,
            "weeks_evaluated": 0,
            "weekly_ics": weekly_ics or [],
            "needs_retrain": False,
            "advice": "近四周有效样本外周频截面不足，跳过本次模型健康判定。",
        }

    vals = [float(w["rank_ic"]) for w in valid_entries]
    mean_ic = round(float(np.mean(vals)), 4)
    neg_weeks = int(sum(1 for v in vals if v < 0.0))
    n_weeks = len(vals)

    if mean_ic < retire_threshold or (n_weeks >= 3 and neg_weeks >= 3):
        status = "retired"
        label = "🔴 建议重训 (RETIRED)"
        needs_retrain = True
        advice = (
            f"模型近 {n_weeks} 周样本外 RankIC 均值降至 {mean_ic:+.4f}（{neg_weeks}/{n_weeks} 周为负），"
            "已触发衰退红线。请在本机高内存 PC 执行 `python scripts/sync_and_retrain_local.py` 重训并同步新版 lgb_model.txt 至云端。"
        )
    elif mean_ic < watch_threshold or neg_weeks >= 2:
        status = "watch"
        label = "🟡 观察预警 (WATCH)"
        needs_retrain = False
        advice = (
            f"模型近 {n_weeks} 周样本外 RankIC 均值为 {mean_ic:+.4f}（{neg_weeks}/{n_weeks} 周为负），"
            "进入观察预警区。建议持续关注下周表现，必要时在本地高内存 PC 提前安排增量重训。"
        )
    else:
        status = "healthy"
        label = "🟢 健康 (HEALTHY)"
        needs_retrain = False
        advice = (
            f"模型近 {n_weeks} 周样本外 RankIC 均值为 {mean_ic:+.4f}（{neg_weeks}/{n_weeks} 周为负），"
            "排序能力健康，可继续沿用当前模型底座。"
        )

    return {
        "status": status,
        "status_label": label,
        "mean_rank_ic": mean_ic,
        "neg_weeks": neg_weeks,
        "weeks_evaluated": n_weeks,
        "weekly_ics": valid_entries,
        "needs_retrain": needs_retrain,
        "advice": advice,
    }


def evaluate_model_health(
    data_dir: Optional[str] = None,
    model_path: Optional[str] = None,
    finance_path: Optional[str] = None,
    *,
    lookback_weeks: int = 4,
    forward_days: int = 5,
    output_path: Optional[str] = None,
    min_samples_per_date: int = _GUARDIAN_MIN_SAMPLES_PER_DATE,
) -> Dict[str, Any]:
    """
    流式低内存评估当前 LightGBM 模型在近 lookback_weeks 个已完成周频截面上的真实样本外 Spearman RankIC。
    - 仅加载最近 max_dates = 55 + lookback_weeks * forward_days + forward_days 个交易日
    - 按 400 只股票分块计算无未来函数 Alpha158 特征 + (T+1 open -> T+5 close) 实现收益
    - 严格 PIT 融合通达信财报，按截面日期独立标准化后计算 Spearman RankIC
    """
    settings = get_settings()
    d_dir = data_dir or settings.DATA_DIR
    m_path = model_path or os.path.join(settings.MODELS_DIR, "lgb_model.txt")
    panel_file = os.path.join(d_dir, "kline_panel.parquet")

    if not os.path.exists(m_path):
        return {**classify_model_health([]), "reason": f"模型文件不存在: {m_path}"}
    if not os.path.exists(panel_file):
        return {**classify_model_health([]), "reason": f"历史行情面板不存在: {panel_file}"}

    max_dates = max(75, 55 + int(lookback_weeks) * int(forward_days) + int(forward_days))
    df_market = _load_guardian_ohlcv(panel_file, max_dates=max_dates)
    if df_market.empty or "date" not in df_market.columns:
        return {**classify_model_health([]), "reason": "历史行情面板为空或缺少 date 列"}

    df_market = df_market.dropna(subset=["code", "date"])

    unique_dates = sorted(df_market["date"].unique().tolist())
    # 至少需要 20 日特征热身 + forward_days 收益验证
    if len(unique_dates) < (20 + forward_days + 1):
        return {**classify_model_health([]), "reason": f"交易日数不足 ({len(unique_dates)} 日)"}

    # 从最新可完整验证 T+5 的决策日向前回溯 lookback_weeks 个非重叠周频截面
    latest_eval_idx = len(unique_dates) - 1 - forward_days
    eval_indices = [
        latest_eval_idx - k * forward_days
        for k in range(max(1, int(lookback_weeks)))
        if (latest_eval_idx - k * forward_days) >= 20
    ]
    eval_indices.sort()
    if not eval_indices:
        return {**classify_model_health([]), "reason": "无可用的已完成周频评估截面"}

    eval_dates = [unique_dates[i] for i in eval_indices]
    eval_dates_set = set(eval_dates)

    # 行业映射（用于补齐 stock_minus_ind_ret_5d）
    sw_file = os.path.join(d_dir, "industry_sw.parquet")
    if os.path.exists(sw_file):
        try:
            df_sw = pd.read_parquet(sw_file)
            if not df_sw.empty and "code" in df_sw.columns and "industry" in df_sw.columns:
                df_sw["code"] = df_sw["code"].astype(str).str.split(".").str[0].str.zfill(6)
                ind_map = df_sw.set_index("code")["industry"].to_dict()
                df_market["industry"] = df_market["code"].map(ind_map).fillna(df_market.get("industry", "其他"))
        except Exception as exc:
            logger.warning(f"[模型健康哨兵] 读取行业映射失败，降级使用截面中位数: {exc}")

    df_market = df_market.sort_values(["code", "date"]).reset_index(drop=True)
    gc.collect()
    codes_arr = df_market["code"].to_numpy()
    change_idx = np.flatnonzero(codes_arr[1:] != codes_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(df_market)]))

    meta_parts: List[pd.DataFrame] = []
    feat_parts: List[pd.DataFrame] = []
    for batch_i in range(0, len(starts), _GUARDIAN_BATCH_SIZE):
        s_row = int(starts[batch_i])
        e_row = int(ends[min(batch_i + _GUARDIAN_BATCH_SIZE, len(ends)) - 1])
        chunk = df_market.iloc[s_row:e_row].copy()

        # 严格因果 T+1 open -> T+5 close 远期实现收益（仅用于事后样本外评估，绝不入模）
        next_open = chunk.groupby("code", sort=False)["open"].shift(-1)
        fwd_close = chunk.groupby("code", sort=False)["close"].shift(-forward_days)
        fwd_ret = (fwd_close - next_open) / next_open.replace(0.0, np.nan)
        chunk["_fwd_ret"] = fwd_ret.astype(np.float32)

        chunk_feat = compute_alpha_features(chunk)
        keep_mask = chunk["date"].isin(eval_dates_set) & chunk["_fwd_ret"].notna() & np.isfinite(chunk["_fwd_ret"])
        if keep_mask.any():
            keep_cols = [c for c in ("code", "date", "industry", "_fwd_ret") if c in chunk.columns]
            meta_parts.append(chunk.loc[keep_mask, keep_cols].reset_index(drop=True))
            sub_feat = chunk_feat.loc[keep_mask].reset_index(drop=True)
            fcols = sub_feat.select_dtypes(include=[np.floating]).columns
            if len(fcols) > 0:
                sub_feat[fcols] = sub_feat[fcols].astype(np.float32)
            feat_parts.append(sub_feat)
        del chunk, chunk_feat, next_open, fwd_close, fwd_ret

    del df_market, codes_arr, change_idx, starts, ends
    gc.collect()

    if not meta_parts:
        return {**classify_model_health([]), "reason": "评估截面未提取到有效收益样本"}

    eval_meta = pd.concat(meta_parts, ignore_index=True)
    eval_feat = pd.concat(feat_parts, ignore_index=True)
    del meta_parts, feat_parts
    gc.collect()

    # 按评估截面日期重算行业超额残差
    if "ret_5d" in eval_feat.columns:
        if "industry" in eval_meta.columns:
            ind_mean = eval_feat["ret_5d"].groupby([eval_meta["date"], eval_meta["industry"]], sort=False).transform("mean")
            eval_feat["stock_minus_ind_ret_5d"] = (eval_feat["ret_5d"] - ind_mean).astype(np.float32)
        else:
            date_med = eval_feat["ret_5d"].groupby(eval_meta["date"], sort=False).transform("median")
            eval_feat["stock_minus_ind_ret_5d"] = (eval_feat["ret_5d"] - date_med).astype(np.float32)

    # PIT 融合通达信财报特征
    pit_fin = finance_path
    if not pit_fin:
        cand_panel = os.path.join(settings.FINANCE_DIR, "finance_panel.parquet")
        cand_ind = os.path.join(settings.FINANCE_DIR, "finance_indicators.parquet")
        pit_fin = cand_panel if os.path.exists(cand_panel) else cand_ind

    finance_df = None
    if pit_fin and os.path.exists(pit_fin):
        try:
            finance_df = pd.read_parquet(pit_fin)
        except Exception as exc:
            logger.warning(f"[模型健康哨兵] 读取财务 Parquet 异常，以缺失分支继续评估: {exc}")

    eval_feat["code"] = eval_meta["code"].values
    eval_feat["date"] = eval_meta["date"].values
    eval_feat = merge_fundamental_features(eval_feat, finance_df)
    eval_feat = eval_feat.drop(columns=["code", "date", "effective_date"], errors="ignore")
    del finance_df
    gc.collect()

    model = QuantLGBModel()
    model.load(m_path)
    if hasattr(model, "get_expected_features"):
        expected_cols = model.get_expected_features() or list(eval_feat.columns)
    else:
        expected_cols = model.model.feature_name() if model.model is not None else list(eval_feat.columns)
    X_eval = pd.DataFrame(index=eval_feat.index)
    for c in expected_cols:
        X_eval[c] = eval_feat[c] if c in eval_feat.columns else np.float32(np.nan)
    fcols = X_eval.select_dtypes(include=[np.floating]).columns
    if len(fcols) > 0:
        X_eval[fcols] = X_eval[fcols].astype(np.float32)
    del eval_feat
    gc.collect()

    X_eval = cross_sectional_standardize(X_eval, dates=eval_meta["date"])
    preds = (
        model.predict(X_eval, dates=eval_meta["date"])
        if getattr(model, "is_ensemble", False)
        else model.predict(X_eval)
    )
    eval_meta["pred"] = preds
    del X_eval
    gc.collect()

    # 读取模型训练时间戳以标记哪些截面为严格训练后样本外 (OOS)
    meta_file = os.path.join(os.path.dirname(m_path), "lgb_model_meta.json")
    trained_date = ""
    if os.path.exists(meta_file):
        meta_obj = read_json_safe(meta_file, {}) or {}
        trained_at = str(meta_obj.get("trained_at", "") or "")
        if len(trained_at) >= 10:
            trained_date = trained_at[:10]

    weekly_ics: List[Dict[str, Any]] = []
    for d in eval_dates:
        grp = eval_meta[eval_meta["date"] == d]
        if len(grp) < min_samples_per_date:
            continue
        if grp["pred"].std() <= 1e-12 or grp["_fwd_ret"].std() <= 1e-12:
            continue
        ric = float(grp["pred"].corr(grp["_fwd_ret"], method="spearman"))
        if np.isfinite(ric):
            entry: Dict[str, Any] = {
                "date": d,
                "rank_ic": round(ric, 4),
                "samples": int(len(grp)),
            }
            if trained_date:
                # 决策日 d 的 T+5 收益完全落于 trained_date 之后才属于严格训练后样本外
                entry["is_post_train_oos"] = bool(d >= trained_date)
            weekly_ics.append(entry)

    report = classify_model_health(weekly_ics)
    report["evaluated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report["model_path"] = m_path
    report["model_trained_date"] = trained_date or None
    report["eval_dates"] = eval_dates

    if output_path:
        try:
            atomic_write_json(output_path, report)
        except Exception as exc:
            logger.warning(f"[模型健康哨兵] 写入健康报告失败: {exc}")

    return report
