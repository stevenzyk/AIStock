from __future__ import annotations

import os
import gc
import datetime
import logging
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

from src.config import get_settings
from src.storage.json_storage import atomic_write_json
from src.strategy.universe import apply_universe_admission_gates, get_stock_board, hard_filter_waterfall
from src.strategy.industry_filter import _industry_key
from src.strategy.sniper_points import compute_sniper_plan
from src.factors.alpha158 import compute_alpha_features
from src.factors.dsa_strategies import compute_strategy_resonance_features, compute_strategy_resonance_tags
from src.factors.fundamental import enrich_pit_fundamental_deltas, merge_fundamental_features
from src.models.lgb_model import QuantLGBModel, cross_sectional_standardize

logger = logging.getLogger(__name__)

_INFERENCE_MAX_DATES = 75
_INFERENCE_BATCH_SIZE = 400
_PARQUET_STREAM_BATCH = 100_000
_MARKET_FLOAT32_COLS = ("open", "high", "low", "close", "price", "volume", "amount", "turn", "change_pct")


def _load_codes_tail_for_chip_flow(
    target_data_file: str,
    target_codes: List[str],
    max_dates: int = _INFERENCE_MAX_DATES,
) -> pd.DataFrame:
    """流式读取指定少量标的 (<=20只) 的最近 max_dates 日 OHLCV+turn，峰值内存 < 5MB，用于本地 CYQ/CMF 计算。"""
    clean_set = {str(c).split(".")[0].zfill(6) for c in target_codes if str(c).strip()}
    if not clean_set or not os.path.exists(target_data_file):
        return pd.DataFrame()
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(target_data_file)
    avail = set(pf.schema_arrow.names)
    code_col = "code" if "code" in avail else ("代码" if "代码" in avail else None)
    if code_col is None:
        return pd.DataFrame()
    wanted = [c for c in (code_col, "date", "high", "low", "close", "volume", "turn", "change_pct") if c in avail]
    parts: List[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=_PARQUET_STREAM_BATCH, columns=wanted):
        chunk = batch.to_pandas()
        c_ser = chunk[code_col].astype(str).str.split(".").str[0].str.zfill(6)
        mask = c_ser.isin(clean_set)
        if mask.any():
            sub = chunk.loc[mask].copy()
            sub["code"] = c_ser.loc[mask].values
            parts.append(sub)
    if not parts:
        return pd.DataFrame()
    df_sub = pd.concat(parts, ignore_index=True)
    if "date" in df_sub.columns:
        df_sub["date"] = pd.to_datetime(df_sub["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        df_sub = df_sub.dropna(subset=["date"]).sort_values(["code", "date"])
        df_sub = df_sub.groupby("code", sort=False).tail(max_dates).reset_index(drop=True)
    return df_sub


def _load_market_panel_pruned(target_data_file: str, max_dates: int = _INFERENCE_MAX_DATES) -> tuple[pd.DataFrame, Optional[Dict[str, int]]]:
    """
    流式读取 Parquet 推理所需列并按 10 万行分块过滤至最近 max_dates 个交易日（若缺 list_days 则流式统计全量交易日数），
    避免全量加载数百万行 DataFrame，将云端 893 MiB 机器的峰值 Python 内存压降至 <120 MB。
    """
    from collections import Counter

    pre_list_days_map: Optional[Dict[str, int]] = None
    if not str(target_data_file).lower().endswith(".parquet"):
        return pd.read_parquet(target_data_file), None

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(target_data_file)
    avail_cols = set(pf.schema_arrow.names)
    wanted_cols = [
        "code", "代码", "name", "名称", "date",
        "open", "high", "low", "close", "最新价", "price",
        "volume", "amount", "industry",
        "is_st", "isST", "is_suspended", "tradestatus",
        "is_consecutive_down_limit", "is_consecutive_loss",
        "change_pct", "list_days",
        "amount_20d_rank_pct", "amplitude_5d_rank_pct",
        "debt_to_assets", "goodwill_to_net_assets", "cashflow_to_assets", "roe", "net_profit_growth",
    ]
    read_cols = [c for c in wanted_cols if c in avail_cols] or None

    cutoff_date: Optional[str] = None
    if "date" in avail_cols:
        code_col = "code" if "code" in avail_cols else ("代码" if "代码" in avail_cols else None)
        need_pre_list_days = ("list_days" not in avail_cols) and (code_col is not None)
        meta_cols = [code_col, "date"] if need_pre_list_days else ["date"]
        unique_dates_set = set()
        code_counts: Counter = Counter()
        for batch in pf.iter_batches(batch_size=_PARQUET_STREAM_BATCH, columns=meta_cols):
            b_df = batch.to_pandas()
            b_dates = pd.to_datetime(b_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            valid_mask = b_dates.notna()
            if valid_mask.any():
                unique_dates_set.update(b_dates[valid_mask].unique().tolist())
                if need_pre_list_days and code_col is not None:
                    b_codes = b_df.loc[valid_mask, code_col].astype(str).str.split(".").str[0].str.zfill(6)
                    code_counts.update(b_codes.value_counts().to_dict())
            del b_df, b_dates
        unique_dates = sorted(unique_dates_set)
        if len(unique_dates) > max_dates:
            cutoff_date = unique_dates[-max_dates]
            if need_pre_list_days:
                pre_list_days_map = dict(code_counts)
        del unique_dates_set, code_counts
        gc.collect()

    parts: List[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=_PARQUET_STREAM_BATCH, columns=read_cols):
        chunk = batch.to_pandas()
        if "date" in chunk.columns:
            chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            chunk = chunk.dropna(subset=["date"])
            if cutoff_date is not None and not chunk.empty:
                chunk = chunk[chunk["date"] >= cutoff_date]
        if chunk.empty:
            continue
        for col in _MARKET_FLOAT32_COLS:
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype(np.float32)
        if "最新价" in chunk.columns:
            chunk["最新价"] = pd.to_numeric(chunk["最新价"], errors="coerce").astype(np.float32)
        parts.append(chunk)
        del chunk

    if not parts:
        return pd.DataFrame(columns=read_cols or []), pre_list_days_map
    df_market = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    return df_market, pre_list_days_map


def _enrich_panel_gate_metrics(df_market: pd.DataFrame) -> pd.DataFrame:
    """
    当存在多日面板数据时，从真实历史日线现算流动性分位、5日振幅分位、上市天数及连跌停状态；
    彻底杜绝过去用假默认值默许放行高风险标的！
    """
    df = df_market.copy()
    if "date" not in df.columns or df["date"].nunique() < 5:
        return df

    df["_code"] = df["code"].astype(str).str.split(".").str[0].str.zfill(6)
    df = df.sort_values(["_code", "date"]).reset_index(drop=True)

    if "amount_20d_rank_pct" not in df.columns and "amount" in df.columns:
        amt_20 = df.groupby("_code", sort=False)["amount"].rolling(20, min_periods=5).mean().droplevel(0)
        df["_amt_20"] = amt_20
        # 越大越靠前，rank(ascending=False, pct=True) <= 0.85 即淘汰后 15%
        df["amount_20d_rank_pct"] = df.groupby("date")["_amt_20"].rank(ascending=False, pct=True)

    if "amplitude_5d_rank_pct" not in df.columns and {"high", "low", "close"}.issubset(df.columns):
        amp_1d = (pd.to_numeric(df["high"], errors="coerce") - pd.to_numeric(df["low"], errors="coerce")) / pd.to_numeric(df["close"], errors="coerce").replace(0.0, np.nan)
        df["_amp_5"] = amp_1d.groupby(df["_code"], sort=False).rolling(5, min_periods=3).mean().droplevel(0)
        # 越大越前，rank(ascending=False, pct=True) > 0.05 即淘汰前 5% 极端振幅
        df["amplitude_5d_rank_pct"] = df.groupby("date")["_amp_5"].rank(ascending=False, pct=True)

    if "list_days" not in df.columns:
        df["list_days"] = df.groupby("_code", sort=False).cumcount() + 1

    if "is_consecutive_down_limit" not in df.columns:
        if "change_pct" in df.columns:
            down = pd.to_numeric(df["change_pct"], errors="coerce").fillna(0.0) <= -9.5
        else:
            pct = df.groupby("_code", sort=False)["close"].pct_change().fillna(0.0)
            down = pct <= -0.095
        df["is_consecutive_down_limit"] = (
            down.groupby(df["_code"], sort=False).rolling(3, min_periods=3).sum().droplevel(0).fillna(0.0) >= 3.0
        )

    if "min_ret_5d" not in df.columns:
        if "change_pct" in df.columns:
            chg_s = pd.to_numeric(df["change_pct"], errors="coerce")
        else:
            chg_s = df.groupby("_code", sort=False)["close"].pct_change() * 100.0
        df["min_ret_5d"] = (
            chg_s.groupby(df["_code"], sort=False)
            .rolling(5, min_periods=1)
            .min()
            .droplevel(0)
            .astype(np.float32)
        )

    return df.drop(columns=["_code", "_amt_20", "_amp_5"], errors="ignore")


def run_cross_sectional_prediction(
    data_path: Optional[str] = None,
    finance_path: Optional[str] = None,
    model_path: Optional[str] = None,
    include_chip_flow: bool = False,
    extra_codes: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    全市场周频多因子截面打分与申万行业互斥预测服务 (FR-03 v6 + 决策 2-A/6-A/7-A):
    - 彻底清除“假合法默认值”，缺失必需字段不默许放行
    - 融合 34 维无未来函数价量因子 + PIT 通达信财务因子 + 策略共振标签 + Sniper 买点与 5 日乖离防追高门禁
    - 支持可选 Top-20 筹码/资金流警示 (include_chip_flow=True)
    """
    settings = get_settings()
    data_dir = settings.DATA_DIR
    model_path = model_path or os.path.join(settings.MODELS_DIR, "lgb_model.txt")
    pit_fin = os.path.join(settings.FINANCE_DIR, "finance_panel.parquet")
    default_fin = pit_fin if os.path.exists(pit_fin) else os.path.join(settings.FINANCE_DIR, "finance_indicators.parquet")
    finance_path = finance_path or default_fin

    # 1. 查找行情文件（优先传入路径，其次历史面板，其次最新日线）
    if data_path and os.path.exists(data_path):
        target_data_file = data_path
    else:
        panel_file = os.path.join(data_dir, "kline_panel.parquet")
        if os.path.exists(panel_file):
            target_data_file = panel_file
        else:
            parquet_files = sorted([
                os.path.join(data_dir, f) for f in os.listdir(data_dir)
                if f.startswith("daily_") and f.endswith(".parquet")
            ]) if os.path.exists(data_dir) else []

            if parquet_files:
                target_data_file = parquet_files[-1]
            else:
                logger.warning("未检索到本地历史行情 Parquet 文件，尝试从 AkShare 实时接口拉取当日快照...")
                from src.data.akshare_provider import fetch_akshare_daily
                today_str = datetime.date.today().strftime("%Y-%m-%d")
                df_live = fetch_akshare_daily(today_str)
                target_data_file = os.path.join(data_dir, f"daily_{today_str}.parquet")
                df_live.to_parquet(target_data_file, compression="snappy")

    logger.info(f"加载日线行情数据: {target_data_file}")
    df_market, pre_list_days_map = _load_market_panel_pruned(target_data_file, max_dates=_INFERENCE_MAX_DATES)
    if df_market.empty:
        raise ValueError("行情数据表为空，无法执行预测打分。")

    if "code" not in df_market.columns and "代码" in df_market.columns:
        df_market = df_market.rename(columns={"代码": "code", "名称": "name", "最新价": "close"})
    df_market["code"] = df_market["code"].astype(str).str.split(".").str[0].str.zfill(6)
    if "price" not in df_market.columns and "close" in df_market.columns:
        df_market["price"] = df_market["close"]

    for col in _MARKET_FLOAT32_COLS:
        if col in df_market.columns:
            df_market[col] = pd.to_numeric(df_market[col], errors="coerce").astype(np.float32)

    sw_file = os.path.join(settings.DATA_DIR, "industry_sw.parquet")
    if os.path.exists(sw_file):
        try:
            df_sw = pd.read_parquet(sw_file)
            df_sw["code"] = df_sw["code"].astype(str).str.split(".").str[0].str.zfill(6)
            ind_map = df_sw.set_index("code")["industry"].to_dict()
            name_map = df_sw.set_index("code")["name"].to_dict()
            df_market["industry"] = df_market["code"].map(ind_map).fillna(df_market.get("industry", "其他"))
            if "name" in df_market.columns:
                df_market["name"] = df_market["code"].map(name_map).fillna(df_market["name"])
            else:
                df_market["name"] = df_market["code"].map(name_map).fillna("标的")
            del df_sw
        except Exception as e:
            logger.warning(f"加载申万一级行业映射异常: {e}")

    if "industry" not in df_market.columns:
        df_market["industry"] = "其他"
    if "name" not in df_market.columns:
        df_market["name"] = df_market["code"]

    has_date = "date" in df_market.columns
    latest_date: Optional[str] = None
    if has_date:
        df_market["date"] = pd.to_datetime(df_market["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        df_market = df_market.dropna(subset=["date"]).reset_index(drop=True)
        if pre_list_days_map is not None and "list_days" not in df_market.columns:
            df_market["list_days"] = df_market["code"].map(pre_list_days_map)
        if "list_days" in df_market.columns and df_market["list_days"].isna().any():
            df_market = df_market.sort_values(["code", "date"]).reset_index(drop=True)
            df_market["list_days"] = df_market.groupby("code", sort=False)["list_days"].ffill()
        unique_dates = sorted(df_market["date"].unique())
        if len(unique_dates) > _INFERENCE_MAX_DATES:
            if "list_days" not in df_market.columns:
                df_market = df_market.sort_values(["code", "date"]).reset_index(drop=True)
                df_market["list_days"] = df_market.groupby("code", sort=False).cumcount() + 1
            cutoff_date = unique_dates[-_INFERENCE_MAX_DATES]
            df_market = df_market[df_market["date"] >= cutoff_date].copy().reset_index(drop=True)
            gc.collect()
        latest_date = df_market["date"].max()

    # 2. 按股票代码分批计算严格时序特征与个体门禁指标，每批仅保留 latest_date 截面以严控内存 (<120 MB)
    panel_has_5_dates = has_date and (df_market["date"].nunique() >= 5)
    df_market = df_market.sort_values(["code", "date"] if has_date else ["code"]).reset_index(drop=True)
    codes_arr = df_market["code"].to_numpy()
    change_idx = np.flatnonzero(codes_arr[1:] != codes_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(codes_arr)]))

    batch_size = max(1, int(_INFERENCE_BATCH_SIZE))
    latest_df_parts: List[pd.DataFrame] = []
    latest_feat_parts: List[pd.DataFrame] = []

    for b_idx in range(0, len(starts), batch_size):
        s_pos = int(starts[b_idx])
        e_pos = int(ends[min(b_idx + batch_size, len(starts)) - 1])
        batch_df = df_market.iloc[s_pos:e_pos].copy().reset_index(drop=True)

        if panel_has_5_dates:
            if "amount_20d_rank_pct" not in batch_df.columns and "amount" in batch_df.columns:
                batch_df["_amt_20"] = (
                    batch_df.groupby("code", sort=False)["amount"]
                    .rolling(20, min_periods=5)
                    .mean()
                    .droplevel(0)
                    .astype(np.float32)
                )
            if "amplitude_5d_rank_pct" not in batch_df.columns and {"high", "low", "close"}.issubset(batch_df.columns):
                c_safe = pd.to_numeric(batch_df["close"], errors="coerce").replace(0.0, np.nan)
                amp_1d = (pd.to_numeric(batch_df["high"], errors="coerce") - pd.to_numeric(batch_df["low"], errors="coerce")) / c_safe
                batch_df["_amp_5"] = (
                    amp_1d.groupby(batch_df["code"], sort=False)
                    .rolling(5, min_periods=3)
                    .mean()
                    .droplevel(0)
                    .astype(np.float32)
                )
            if "list_days" not in batch_df.columns:
                batch_df["list_days"] = batch_df.groupby("code", sort=False).cumcount() + 1
            if "is_consecutive_down_limit" not in batch_df.columns:
                if "change_pct" in batch_df.columns:
                    down = pd.to_numeric(batch_df["change_pct"], errors="coerce").fillna(0.0) <= -9.5
                else:
                    pct = batch_df.groupby("code", sort=False)["close"].pct_change().fillna(0.0)
                    down = pct <= -0.095
                batch_df["is_consecutive_down_limit"] = (
                    down.groupby(batch_df["code"], sort=False).rolling(3, min_periods=3).sum().droplevel(0).fillna(0.0) >= 3.0
                )
            if "min_ret_5d" not in batch_df.columns:
                if "change_pct" in batch_df.columns:
                    chg_b = pd.to_numeric(batch_df["change_pct"], errors="coerce")
                else:
                    chg_b = batch_df.groupby("code", sort=False)["close"].pct_change() * 100.0
                batch_df["min_ret_5d"] = (
                    chg_b.groupby(batch_df["code"], sort=False)
                    .rolling(5, min_periods=1)
                    .min()
                    .droplevel(0)
                    .astype(np.float32)
                )

        if has_date and "close" in batch_df.columns:
            c_ser = pd.to_numeric(batch_df["close"], errors="coerce")
            batch_df["_cur_ma5"] = c_ser.groupby(batch_df["code"], sort=False).rolling(5, min_periods=1).mean().droplevel(0).astype(np.float32)
            batch_df["_cur_ma10"] = c_ser.groupby(batch_df["code"], sort=False).rolling(10, min_periods=1).mean().droplevel(0).astype(np.float32)

        batch_feat = compute_alpha_features(batch_df)
        feat_float_cols = batch_feat.select_dtypes(include=[np.floating]).columns
        if len(feat_float_cols) > 0:
            batch_feat[feat_float_cols] = batch_feat[feat_float_cols].astype(np.float32)

        if has_date:
            latest_mask = (batch_df["date"] == latest_date).to_numpy()
            if latest_mask.any():
                latest_df_parts.append(batch_df.loc[latest_mask].reset_index(drop=True))
                latest_feat_parts.append(batch_feat.loc[latest_mask].reset_index(drop=True))
        else:
            latest_df_parts.append(batch_df.reset_index(drop=True))
            latest_feat_parts.append(batch_feat.reset_index(drop=True))

        del batch_df, batch_feat
        gc.collect()

    del df_market, codes_arr, change_idx, starts, ends
    gc.collect()

    df_latest = pd.concat(latest_df_parts, ignore_index=True) if latest_df_parts else pd.DataFrame()
    features_latest = pd.concat(latest_feat_parts, ignore_index=True) if latest_feat_parts else pd.DataFrame()
    del latest_df_parts, latest_feat_parts
    gc.collect()

    if df_latest.empty:
        raise ValueError("最新交易日截面为空，无法执行预测打分。")

    # 全截面重算行业相对强弱残差 & 流动性/振幅分位 & 多策略共振信号 (仅 ~4,700 行)
    if has_date and "ret_5d" in features_latest.columns:
        if "industry" in df_latest.columns:
            ind_mean = features_latest["ret_5d"].groupby(df_latest["industry"], sort=False).transform("mean")
            features_latest["stock_minus_ind_ret_5d"] = (features_latest["ret_5d"] - ind_mean).astype(np.float32)
        else:
            features_latest["stock_minus_ind_ret_5d"] = (features_latest["ret_5d"] - features_latest["ret_5d"].median()).astype(np.float32)

    if "amount_20d_rank_pct" not in df_latest.columns and "_amt_20" in df_latest.columns:
        df_latest["amount_20d_rank_pct"] = df_latest["_amt_20"].rank(ascending=False, pct=True)
    if "amplitude_5d_rank_pct" not in df_latest.columns and "_amp_5" in df_latest.columns:
        df_latest["amplitude_5d_rank_pct"] = df_latest["_amp_5"].rank(ascending=False, pct=True)
    df_latest = df_latest.drop(columns=["_amt_20", "_amp_5"], errors="ignore")

    sig_latest = compute_strategy_resonance_features(features_latest)

    # 3. 读取通达信基本面质量因子 (PIT effective_date <= latest_date，仅保留每只标的最新一期)
    finance_df = None
    if os.path.exists(finance_path):
        try:
            fin_raw = pd.read_parquet(finance_path)
            if "code" in fin_raw.columns:
                fin_raw["code"] = fin_raw["code"].astype(str).str.split(".").str[0].str.zfill(6)
            if "effective_date" in fin_raw.columns:
                sort_fin_cols = ["effective_date", "report_date"] if "report_date" in fin_raw.columns else ["effective_date"]
                fin_raw = fin_raw.sort_values(sort_fin_cols)
                if latest_date is not None:
                    eff_str = pd.to_datetime(fin_raw["effective_date"], errors="coerce").dt.strftime("%Y-%m-%d")
                    fin_raw = fin_raw[eff_str <= latest_date]
            # 必须在 drop_duplicates 之前派生 PIT 边际加速特征，确保云端推理与训练同口径且低内存
            fin_raw = enrich_pit_fundamental_deltas(fin_raw)
            finance_df = fin_raw.drop_duplicates(subset=["code"], keep="last").reset_index(drop=True)
            del fin_raw
            for fin_col in ["debt_to_assets", "goodwill_to_net_assets", "cashflow_to_assets", "roe", "net_profit_growth"]:
                if fin_col in finance_df.columns:
                    fin_map = finance_df.set_index("code")[fin_col].to_dict()
                    if fin_col in df_latest.columns:
                        df_latest[fin_col] = df_latest[fin_col].fillna(df_latest["code"].map(fin_map))
                    else:
                        df_latest[fin_col] = df_latest["code"].map(fin_map)
        except Exception as e:
            logger.warning(f"读取财务 Parquet 异常: {e}")

    features_latest["code"] = df_latest["code"].values
    if latest_date is not None:
        features_latest["date"] = latest_date
    features_latest = merge_fundamental_features(features_latest, finance_df)
    features_latest = features_latest.drop(columns=["code", "date", "effective_date"], errors="ignore")
    float_cols = features_latest.select_dtypes(include=[np.floating]).columns
    if len(float_cols) > 0:
        features_latest[float_cols] = features_latest[float_cols].astype(np.float32)

    del finance_df
    gc.collect()

    # 4. 加载或构建 Huber LightGBM 模型并执行截面标准化打分
    if os.path.exists(model_path):
        model = QuantLGBModel()
        model.load(model_path)
    else:
        logger.warning(f"本地模型 {model_path} 不存在，启动快速初始化训练以构建排序器...")
        from scripts.train_model import train_pipeline
        model = train_pipeline(data_path=target_data_file, output_path=model_path, allow_short_window=True)

    # 对齐模型特征列（兼容旧单模型与 Option A 原子融合包）
    if hasattr(model, "get_expected_features"):
        expected_cols = model.get_expected_features() or list(features_latest.columns)
    else:
        expected_cols = model.model.feature_name() if model.model is not None else list(features_latest.columns)
    X_pred = pd.DataFrame(index=features_latest.index)
    for c in expected_cols:
        X_pred[c] = features_latest[c] if c in features_latest.columns else np.float32(np.nan)
    pred_float_cols = X_pred.select_dtypes(include=[np.floating]).columns
    if len(pred_float_cols) > 0:
        X_pred[pred_float_cols] = X_pred[pred_float_cols].astype(np.float32)
    gc.collect()
    X_pred = cross_sectional_standardize(X_pred)
    scores = model.predict(X_pred)

    df_latest["score"] = scores
    for col in ("bias_ma5", "close_ma5", "close_ma10", "atr_14_pct", "breakout_20d_pct"):
        if col in features_latest.columns:
            df_latest[col] = features_latest[col].values
    # 决策日已收盘bar直算实时5日/10日均线与5日乖离（用于Sniper即时防追高，模型特征仍保持严格shift(1)）
    if "_cur_ma5" in df_latest.columns and "close" in df_latest.columns:
        cur_close = pd.to_numeric(df_latest["close"], errors="coerce")
        df_latest["close_ma5"] = df_latest["_cur_ma5"].fillna(df_latest.get("close_ma5", cur_close))
        df_latest["close_ma10"] = df_latest["_cur_ma10"].fillna(df_latest.get("close_ma10", cur_close))
        df_latest["bias_ma5"] = np.where(df_latest["close_ma5"] > 0, (cur_close - df_latest["close_ma5"]) / df_latest["close_ma5"], df_latest.get("bias_ma5", 0.0))
    df_latest = df_latest.drop(columns=["_cur_ma5", "_cur_ma10"], errors="ignore")
    for col in sig_latest.columns:
        df_latest[col] = sig_latest[col].values

    # 5. 事前 9 重准入硬过滤与漏斗统计
    admitted_df = apply_universe_admission_gates(df_latest)
    admitted_codes = set(admitted_df["code"].unique()) if not admitted_df.empty else set()
    waterfall = hard_filter_waterfall(df_latest)

    # 6. 按得分倒序，执行 5 日乖离防追高 + 申万一级行业互斥排他选股
    df_sorted = df_latest.sort_values(by="score", ascending=False).reset_index(drop=True)
    max_bias = float(getattr(settings, "MAX_BIAS_MA5_PCT", 5.0))
    target_n = int(getattr(settings, "TARGET_POSITIONS", 2))

    # 向量化预计算合规池内精确排名 (不合规标的为 NaN/None，不改变原有全市场 rank)
    admitted_total = int(len(admitted_codes))
    adm_mask_ser = df_sorted["code"].astype(str).isin(admitted_codes)
    adm_rank_map = {}
    if admitted_total > 0 and adm_mask_ser.any():
        adm_ranks = adm_mask_ser.cumsum()
        for c_val, r_val in zip(df_sorted.loc[adm_mask_ser, "code"].astype(str).tolist(), adm_ranks.loc[adm_mask_ser].astype(int).tolist()):
            adm_rank_map[c_val] = int(r_val)

    results: List[Dict[str, Any]] = []
    selected_industry_keys = set()
    top_picks: List[str] = []
    extra_set = {str(c).split(".")[0].zfill(6) for c in (extra_codes or []) if str(c).strip()}
    seen_codes = set()

    def _opt_float(val: Any, ndigits: int = 4) -> Optional[float]:
        if val is None or pd.isna(val):
            return None
        f = float(val)
        return round(f, ndigits) if np.isfinite(f) else None

    for idx, row in df_sorted.iterrows():
        rank = idx + 1
        code = str(row.get("code"))
        name = str(row.get("name", "标的"))
        ind = str(row.get("industry", "其他"))
        ind_key = _industry_key(ind)
        board = get_stock_board(code)
        price = float(row.get("price", row.get("close", 0.0)))
        score = float(row.get("score", 0.0))
        roe_val = row.get("roe", np.nan)
        growth_val = row.get("net_profit_growth", np.nan)
        debt_val = row.get("debt_to_assets", np.nan)
        cfa_val = row.get("cashflow_to_assets", np.nan)
        min_cfa = float(getattr(settings, "MIN_CASHFLOW_TO_ASSETS", -0.04))
        is_admitted = code in admitted_codes

        row_dict = row.to_dict()
        sniper = compute_sniper_plan(row_dict, stop_loss_pct=settings.STOP_LOSS_THRESHOLD, max_bias_ma5_pct=max_bias)
        res_tags = compute_strategy_resonance_tags(row_dict)

        min_p = float(getattr(settings, "MIN_PRICE_LIMIT", 2.0))
        low_roe_lim = float(getattr(settings, "LOW_PRICE_ROE_CHECK_LIMIT", 3.0))
        main_crash_thr = float(getattr(settings, "CRASH_BAR_5D_MAIN_PCT", -9.5))
        chi_crash_thr = float(getattr(settings, "CRASH_BAR_5D_CHINEXT_PCT", -11.5))
        crash_thr = chi_crash_thr if str(code).startswith(("300", "301", "688")) else main_crash_thr
        mr5_val = row.get("min_ret_5d", np.nan)

        status = ""
        if not is_admitted:
            if board in ("科创板", "北交所"):
                status = f"⛔ {board}标的拦截 (需50万门槛)"
            elif board == "创业板" and not bool(getattr(settings, "ALLOW_CHINEXT", False)):
                status = "⛔ 创业板暂未开启准入 (仅沪深主板)"
            elif price > settings.MAX_PRICE_LIMIT:
                status = f"⛔ 单价超过 {settings.MAX_PRICE_LIMIT}元门禁拦截"
            elif pd.notna(price) and float(price) < min_p:
                status = f"⛔ 低价面值风险拦截 ({float(price):.2f}元 < {min_p:.1f}元)"
            elif pd.notna(price) and float(price) < low_roe_lim and (pd.isna(roe_val) or float(roe_val) <= 0.0):
                roe_txt = "缺失" if pd.isna(roe_val) else f"{float(roe_val):.2f}%"
                status = f"⛔ 低价亏损拦截 ({float(price):.2f}元, ROE={roe_txt})"
            elif pd.notna(mr5_val) and float(mr5_val) <= crash_thr:
                status = f"⛔ 5日单日巨阴拦截 ({float(mr5_val):.2f}% <= {crash_thr:.1f}%)"
            elif pd.notna(debt_val) and float(debt_val) > settings.MAX_DEBT_RATIO:
                status = f"⛔ 通达信财务初筛剔除 (负债率>{int(settings.MAX_DEBT_RATIO*100)}%)"
            elif pd.notna(cfa_val) and float(cfa_val) < min_cfa:
                status = f"⛔ 通达信财务初筛剔除 (现金流/总资产<{min_cfa*100:.0f}%)"
            else:
                status = "⛔ 事前硬准入门禁剔除"
        elif sniper["is_overheated"]:
            status = f"⛔ 5日乖离过热拦截 ({sniper['bias_ma5_pct']:+.2f}% > {max_bias:.1f}%)"
        else:
            if len(top_picks) == 0:
                status = "✅ 选入组合 (Top-1)"
                top_picks.append(code)
                selected_industry_keys.add(ind_key)
            elif len(top_picks) < target_n:
                if ind_key in selected_industry_keys:
                    status = f"⏸️ 申万行业排他递补 (与已选标的同属{ind})"
                else:
                    status = f"✅ 跨行业选入 (Top-{len(top_picks) + 1})"
                    top_picks.append(code)
                    selected_industry_keys.add(ind_key)
            elif rank <= settings.BUFFER_KEEP_TOP:
                status = f"备选池 (Rank {rank} / 缓冲带上限)"
            else:
                status = f"备选池 (Rank {rank})"

        if len(results) < 30 or "✅" in status or code in extra_set:
            seen_codes.add(code)
            ld_raw = row.get("list_days")
            loss_raw = row.get("is_consecutive_loss")
            cur_adm_rank = adm_rank_map.get(code)
            cur_adm_pct = (round(cur_adm_rank / float(admitted_total), 4) if (cur_adm_rank is not None and admitted_total > 0) else None)
            results.append({
                "rank": int(rank),
                "admitted_rank": cur_adm_rank,
                "admitted_total": admitted_total,
                "admitted_rank_pct": cur_adm_pct,
                "code": code,
                "name": name,
                "board": board,
                "industry": ind,
                "score": round(score, 4),
                "price": round(price, 2),
                "roe": _opt_float(roe_val, 2),
                "roe_ttm": f"{float(roe_val):.1f}%" if pd.notna(roe_val) else "缺失",
                "np_growth": f"{float(growth_val):+.1f}%" if pd.notna(growth_val) else "缺失",
                "amount_20d_rank_pct": _opt_float(row.get("amount_20d_rank_pct"), 4),
                "list_days": int(float(ld_raw)) if ld_raw is not None and pd.notna(ld_raw) else None,
                "amplitude_5d_rank_pct": _opt_float(row.get("amplitude_5d_rank_pct"), 4),
                "min_ret_5d": _opt_float(mr5_val, 2),
                "debt_to_assets": _opt_float(debt_val, 4),
                "goodwill_to_net_assets": _opt_float(row.get("goodwill_to_net_assets"), 4),
                "cashflow_to_assets": _opt_float(cfa_val, 4),
                "is_consecutive_loss": bool(loss_raw) if loss_raw is not None and pd.notna(loss_raw) else False,
                "bias_ma5_pct": sniper["bias_ma5_pct"],
                "ideal_buy": sniper["ideal_buy"],
                "secondary_buy": sniper["secondary_buy"],
                "stop_loss": sniper["stop_loss"],
                "take_profit": sniper["take_profit"],
                "rr_ratio": sniper["rr_ratio"],
                "rr_ok": bool(sniper["rr_ok"]),
                "strategy_tags": " ".join(res_tags) if res_tags else "-",
                "chip_warning": "",
                "status": status,
            })

        # 只有既收够 Top-30 展示、又已选满 target_n、且所有在手持仓均已提取真实排名时才停止遍历
        if len(results) >= 30 and len(top_picks) >= target_n and extra_set.issubset(seen_codes):
            break

    # 7. 可选 Top-20 纯本地筹码分布 (CYQ) 与标准 20 日资金流 (CMF-20) 风险标签 (0网络依赖，经5年实证校准)
    if include_chip_flow and results:
        try:
            from src.factors.chip_flow import compute_local_chip_and_flow_for_panel
            top_codes = [r["code"] for r in results[:20] if not str(r["status"]).startswith("⛔")]
            if top_codes:
                df_cf = _load_codes_tail_for_chip_flow(target_data_file, top_codes, max_dates=_INFERENCE_MAX_DATES)
                if not df_cf.empty:
                    cf_map = compute_local_chip_and_flow_for_panel(df_cf, top_codes)
                    for r in results:
                        cf = cf_map.get(r["code"])
                        if cf and cf.get("warning"):
                            r["chip_warning"] = cf["warning"]
                del df_cf
                gc.collect()
        except Exception as exc:
            logger.warning(f"Top-20 本地筹码与资金流计算降级跳过: {exc}")

    # 8. 原子写入本地持久化（含门禁漏斗统计）
    cand_file = os.path.join(settings.PORTFOLIO_DIR, "ai_candidates.json")
    atomic_write_json(cand_file, results)
    waterfall_file = os.path.join(settings.PORTFOLIO_DIR, "filter_waterfall.json")
    atomic_write_json(waterfall_file, waterfall)
    logger.info(f"成功输出全市场 AI 选股榜单 (Top {len(results)}) 至 {cand_file}")

    return results
