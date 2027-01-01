import os
import gc
import sys
import time
import glob
import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import pandas as pd
import numpy as np

from src.config import get_settings
from src.utils.logger import setup_quant_logger
from src.data.history_panel import validate_panel_health_for_training
from src.factors.alpha158 import (
    MODEL_ENSEMBLE_ACCEL_EXTRA_COLS,
    MODEL_EXCLUDED_RAW_SCALE_COLS,
    compute_alpha_features,
)
from src.factors.fundamental import FUNDAMENTAL_COLS, merge_fundamental_features
from src.models.lgb_model import QuantLGBModel, cross_sectional_standardize
from src.utils.system_guard import LowMemoryGuardError, check_retrain_ram_guard

logger = setup_quant_logger("quant")


def _neutralize_series_by_size_ols(target: pd.Series, size_proxy: pd.Series, dates: pd.Series) -> pd.Series:
    """按截面日期对目标收益关于 log1p(20日均成交额) 做单因子 OLS 残差中性化（向量化无循环）。"""
    valid = target.notna() & size_proxy.notna()
    out = target.copy().astype(np.float64)
    if not valid.any():
        return out
    t_v = out.where(valid, np.nan)
    s_v = size_proxy.astype(np.float64).where(valid, np.nan)
    g_t = t_v.groupby(dates, sort=False)
    g_s = s_v.groupby(dates, sort=False)
    t_mean = g_t.transform("mean")
    s_mean = g_s.transform("mean")
    dt = t_v - t_mean
    ds = s_v - s_mean
    cov = (dt * ds).groupby(dates, sort=False).transform("mean")
    var = (ds * ds).groupby(dates, sort=False).transform("mean")
    beta = cov / var.replace(0.0, np.nan)
    alpha = t_mean - beta * s_mean
    resid = t_v - (alpha + beta * s_v)
    return resid.where(valid & var.notna() & (var > 1e-12), out)


def build_forward_target(
    df: pd.DataFrame,
    horizon: int = 5,
    neutralize_size: bool = False,
    neutralize_industry: bool = False,
) -> pd.Series:
    """
    构建严格可执行的未来收益率目标（T+1 日开盘买入 -> T+5 日收盘卖出）：
    - 在 groupby("code") 内执行 shift(-1) / shift(-horizon)，严禁跨股票泄漏
    - 剔除 T+1 一字涨停（含 ST 5%、主板 10%、创/科 20%）或停牌无法买入的样本
    - 按日期做截面中位数超额收益居中并执行 5*MAD 去极值；可选规模中性化 / 申万行业中性化 (行业有效样本 < 3 时回退全市场中位数)
    """
    work = df.copy()
    work["_code"] = work["code"].astype(str).str.split(".").str[0].str.zfill(6)
    work["_orig_pos"] = np.arange(len(work))
    work = work.sort_values(["_code", "date"]).reset_index(drop=True)

    open_col = pd.to_numeric(work["open"], errors="coerce") if "open" in work.columns else pd.to_numeric(work["close"], errors="coerce")
    close_col = pd.to_numeric(work["close"], errors="coerce")
    vol_col = pd.to_numeric(work["volume"], errors="coerce") if "volume" in work.columns else pd.Series(1.0, index=work.index)
    amt_col = pd.to_numeric(work["amount"], errors="coerce") if "amount" in work.columns else (close_col * vol_col)

    open_t1 = open_col.groupby(work["_code"], sort=False).shift(-1)
    vol_t1 = vol_col.groupby(work["_code"], sort=False).shift(-1)
    close_th = close_col.groupby(work["_code"], sort=False).shift(-horizon)

    is_chinext = work["_code"].str.startswith(("300", "301", "688"))
    is_st_flag = work["is_st"].fillna(False).astype(bool) if "is_st" in work.columns else pd.Series(False, index=work.index)
    if "name" in work.columns:
        is_st_flag = is_st_flag | work["name"].astype(str).str.contains(r"(?:ST|\*ST|退|PT)", case=False, regex=True, na=False)
    lim_up = np.where(is_st_flag, 1.045, np.where(is_chinext, 1.195, 1.095))
    buyable = (open_t1 > 0) & (vol_t1.fillna(1.0) > 0) & (open_t1 < close_col * lim_up)

    raw_ret = (close_th / open_t1) - 1.0
    raw_ret = raw_ret.where(buyable, np.nan)

    # 截面减去当日中位数（可选按申万行业中性化，小行业 < 3 只样本平滑回退全市场中位数）并去极值
    work["_ret"] = raw_ret
    med_by_day = work.groupby("date", sort=False)["_ret"].transform("median")
    if neutralize_industry and "industry" in work.columns:
        ind_g = work.groupby(["date", "industry"], sort=False)["_ret"]
        ind_med = ind_g.transform("median")
        ind_cnt = ind_g.transform("count")
        base_med = ind_med.where(ind_cnt >= 3, med_by_day)
        excess = work["_ret"] - base_med
    else:
        excess = work["_ret"] - med_by_day

    if neutralize_size:
        amt20 = amt_col.groupby(work["_code"], sort=False).rolling(20, min_periods=5).mean().droplevel(0)
        size_proxy = np.log1p(amt20.clip(lower=0.0))
        excess = _neutralize_series_by_size_ols(excess, size_proxy, work["date"])

    # 向量化截面 5*MAD 去极值
    med_e = excess.groupby(work["date"], sort=False).transform("median")
    mad_e = (excess - med_e).abs().groupby(work["date"], sort=False).transform("median")
    cnt_e = excess.groupby(work["date"], sort=False).transform("count")
    win_mask = (cnt_e >= 3) & (mad_e > 1e-12)
    upper_e = med_e + 5.0 * 1.4826 * mad_e
    lower_e = med_e - 5.0 * 1.4826 * mad_e
    excess = excess.where(~win_mask, excess.clip(lower=lower_e, upper=upper_e))

    work["_target"] = excess
    work = work.sort_values("_orig_pos")
    res = work["_target"]
    res.index = df.index
    return res


def _load_training_market_panel(data_path: str | None, settings) -> tuple[pd.DataFrame, str]:
    if data_path and os.path.exists(data_path):
        df = pd.read_parquet(data_path) if data_path.endswith(".parquet") else pd.read_csv(data_path)
        return df, os.path.basename(data_path)

    panel_file = os.path.join(settings.DATA_DIR, "kline_panel.parquet")
    if os.path.exists(panel_file):
        return pd.read_parquet(panel_file), "kline_panel.parquet"

    daily_files = sorted(glob.glob(os.path.join(settings.DATA_DIR, "daily_*.parquet")))
    if daily_files:
        frames = []
        for f in daily_files:
            part = pd.read_parquet(f)
            if "date" not in part.columns:
                d_str = os.path.basename(f).replace("daily_", "").replace(".parquet", "")
                part["date"] = d_str
            frames.append(part)
        combined = pd.concat(frames, ignore_index=True)
        return combined, f"{len(daily_files)} daily archives"

    raise FileNotFoundError(
        "未找到多日历史行情面板 (data/kline_panel.parquet)。请先运行 `python scripts/sync_data.py --history` 拉取 5 年历史日线。"
    )


def train_pipeline(
    data_path: str = None,
    finance_path: str = None,
    output_path: str = None,
    allow_short_window: bool = False,
    force_low_ram: bool = False,
    clean_features: bool = True,
    filter_tradable_universe: bool = True,
    neutralize_size: bool = False,
    neutralize_industry: bool = False,
    huber_alpha: float = 0.9,
    ensemble_blend: bool = True,
    ensemble_seeds: tuple[int, ...] = (42, 1024, 2026),
) -> QuantLGBModel:
    """
    全市场 LightGBM Huber 多因子排序模型自动化训练流水线 (决策 1-B + 6-A):
    - 彻底废弃人工合成单日线性目标，强制要求真实多日时间序列并构造 T+1开盘->T+5收盘 超额收益标签
    - 融合 34 维无未来函数价量特征 + PIT Point-in-Time 通达信财务因子
    - 采用带 5 日 Purge 隔离带的 Walk-Forward 验证与全市场截面标准化
    """
    ram_ok, total_ram_mb, ram_msg = check_retrain_ram_guard(force=force_low_ram)
    if not ram_ok:
        logger.warning(f"⛔ {ram_msg}")
        raise LowMemoryGuardError(ram_msg)

    settings = get_settings()
    if output_path is None:
        output_path = os.path.join(settings.MODELS_DIR, "lgb_model.txt")

    logger.info("==================================================")
    logger.info("🚀 启动 LightGBM Huber Walk-Forward 重训流水线 (8 线程 CPU)")
    logger.info("==================================================")

    df, data_source_label = _load_training_market_panel(data_path, settings)

    if "code" not in df.columns and "代码" in df.columns:
        df = df.rename(columns={"代码": "code", "名称": "name", "最新价": "close"})
    if "price" not in df.columns and "close" in df.columns:
        df["price"] = df["close"]
    if "date" not in df.columns:
        raise ValueError("训练数据集缺少 date 列，拒绝执行无时序训练。")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["code", "date", "close"]).reset_index(drop=True)

    min_required_days = 10 if allow_short_window else 60
    n_dates = int(df["date"].nunique())
    if n_dates < min_required_days:
        raise ValueError(
            f"❌ 历史交易日数量不足 ({n_dates} < {min_required_days})，拒绝退化训练！请先运行 `python scripts/sync_data.py --history`。"
        )

    logger.info(f"📊 载入市场面板 ({data_source_label}): {len(df):,} 行, {df['code'].nunique()} 只标的, {n_dates} 个交易日")

    # 0.0 训前历史面板健康硬闸门（阻断存量指数撞码 / 坏 OHLC / 退化平盘 K 线进入训练）
    panel_health = validate_panel_health_for_training(df, context="train_pipeline")
    if panel_health.get("checked"):
        logger.info(f"🛡️ [面板健康预检] 通过: {panel_health}")

    # 0. 若面板缺失申万一级行业列，则左连接 industry_sw.parquet 对齐推理特征 (修复 stock_minus_ind_ret_5d 偏斜)
    sw_path = os.path.join(settings.DATA_DIR, "industry_sw.parquet")
    if "industry" not in df.columns and os.path.exists(sw_path):
        try:
            df_sw = pd.read_parquet(sw_path)
            if not df_sw.empty and {"code", "industry"}.issubset(df_sw.columns):
                sw_map = (
                    df_sw.assign(_c=df_sw["code"].astype(str).str.split(".").str[0].str.zfill(6))
                    .drop_duplicates("_c", keep="last")
                    .set_index("_c")["industry"]
                )
                df_codes_norm = df["code"].astype(str).str.split(".").str[0].str.zfill(6)
                df["industry"] = df_codes_norm.map(sw_map).fillna("其他")
                logger.info("🏭 已合并申万一级行业映射 (industry_sw.parquet) 以对齐训练/推理行业相对强弱特征。")
        except Exception as sw_exc:
            logger.warning(f"合并 industry_sw.parquet 失败，回退全市场中位数: {sw_exc}")

    # 1. 计算无未来函数价量特征 (含 V2 无量纲补充 + V3a 昼夜/CPV 特征)，即刻压缩 float32 防峰值 OOM
    features = compute_alpha_features(df)
    feat_fcols = features.select_dtypes(include=[np.floating]).columns
    if len(feat_fcols) > 0:
        features[feat_fcols] = features[feat_fcols].astype(np.float32)
    gc.collect()

    # 2. 融合 PIT 通达信财务宽表（仅传轻量 2 列键表做 merge_asof 后逐列赋回，避免整表复制 OOM）
    pit_panel_path = os.path.join(settings.FINANCE_DIR, "finance_panel.parquet")
    ind_path = os.path.join(settings.FINANCE_DIR, "finance_indicators.parquet")
    chosen_fin = finance_path or (pit_panel_path if os.path.exists(pit_panel_path) else ind_path)
    finance_df = pd.read_parquet(chosen_fin) if chosen_fin and os.path.exists(chosen_fin) else None
    has_finance_df = finance_df is not None

    fin_aligned = merge_fundamental_features(df[["code", "date"]], finance_df)
    for col in FUNDAMENTAL_COLS:
        if col in fin_aligned.columns:
            features[col] = pd.to_numeric(fin_aligned[col], errors="coerce").astype(np.float32).to_numpy()
    del fin_aligned, finance_df
    gc.collect()

    use_ensemble = False
    v2_cols: list[str] = []
    keep_cols: list[str] = []
    if clean_features:
        drop_cols = [c for c in MODEL_EXCLUDED_RAW_SCALE_COLS if c in features.columns]
        # 剔除完全全 NaN 的死列（例如未采集到的 ocf_to_np 或缺失 turn 的小表）
        all_na_cols = {c for c in features.columns if features[c].isna().all()}
        excluded_set = set(drop_cols) | all_na_cols
        v2_cols = [c for c in features.columns if c not in excluded_set]
        accel_extra = [
            c for c in MODEL_ENSEMBLE_ACCEL_EXTRA_COLS
            if c in features.columns and c not in all_na_cols
        ]
        use_ensemble = bool(ensemble_blend and len(accel_extra) > 0 and n_dates >= 60 and len(v2_cols) > 0)
        if use_ensemble:
            keep_cols = v2_cols + [c for c in accel_extra if c not in v2_cols]
            final_drop = sorted(c for c in features.columns if c not in set(keep_cols))
            if final_drop:
                features = features.drop(columns=final_drop, errors="ignore")
            logger.info(
                f"🧩 [Option A 双组融合] 保留 {len(keep_cols)} 列 (V2={len(v2_cols)} + accel={len(accel_extra)}), "
                f"剔除原始量纲/噪声/死列 ({len(final_drop)}): {final_drop}"
            )
        else:
            final_drop = sorted(excluded_set)
            if final_drop:
                features = features.drop(columns=final_drop, errors="ignore")
                logger.info(f"🧹 [V2特征清洗] 已剔除原始量纲/死列 ({len(final_drop)}): {final_drop}")

    # 3. 构造严格可执行的 T+1 开盘 -> T+5 收盘 超额收益标签（转 float32 并及时释放中间面板防高内存峰值）

    target = build_forward_target(
        df,
        horizon=5,
        neutralize_size=neutralize_size,
        neutralize_industry=neutralize_industry,
    )
    valid_mask = target.notna().values

    # 大样本训练池过滤掉实盘禁买的 ST/科创板/北交所/停牌股（小样本单测自动跳过）
    if filter_tradable_universe and len(df) >= 5000:
        c_norm = df["code"].astype(str).str.split(".").str[0].str.zfill(6)
        tradable_ok = ~c_norm.str.startswith(("688", "4", "8", "9"))
        if "is_st" in df.columns:
            tradable_ok = tradable_ok & (~df["is_st"].fillna(False).astype(bool))
        if "name" in df.columns:
            tradable_ok = tradable_ok & (~df["name"].astype(str).str.contains(r"(?:ST|\*ST|退|PT)", case=False, regex=True, na=False))
        if "volume" in df.columns:
            tradable_ok = tradable_ok & (pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) > 0.0)
        valid_mask = valid_mask & tradable_ok.values
        logger.info(f"🎯 [可交易训练池过滤] 过滤后保留 {int(valid_mask.sum()):,} / {len(df):,} 行")

    valid_dates = df.loc[valid_mask, "date"].reset_index(drop=True)
    del df
    gc.collect()

    feat_float_cols = features.select_dtypes(include=[np.floating]).columns
    if len(feat_float_cols) > 0:
        features[feat_float_cols] = features[feat_float_cols].astype(np.float32)
    X_raw = features.loc[valid_mask].reset_index(drop=True)
    del features
    gc.collect()

    y = target.loc[valid_mask].astype(np.float32).reset_index(drop=True)
    del target
    gc.collect()

    X = cross_sectional_standardize(X_raw, dates=valid_dates)
    del X_raw
    gc.collect()

    if len(X) == 0:
        raise ValueError("❌ 训练特征矩阵有效样本行为 0，无法训练模型！")

    # 4. Walk-Forward + Huber 回归训练（P1_1c 双盾: V2_L2 主排 + Accel_L2 业绩盾 + V2_TrueHuber 技术盾）
    t_start = time.time()
    model = QuantLGBModel(objective="huber", huber_alpha=huber_alpha)
    if use_ensemble:
        feature_groups = [
            ("V2_41", 0.50, v2_cols, "raw"),
            ("V3b_accel_42", 0.25, keep_cols, "raw"),
            ("V2_TrueHuber_41", 0.25, v2_cols, "cs_zscore"),
        ]
        wf_metrics = model.train_walk_forward_ensemble(
            X,
            y,
            dates=valid_dates,
            feature_groups=feature_groups,
            seeds=ensemble_seeds,
            purge_days=5,
            embargo_days=2,
            n_splits=4,
            blend_method="dual_tail_veto",
            blend_params={"tau1": 0.30, "lambda1": 1.5, "tau2": 0.30, "lambda2": 1.5},
        )
    else:
        wf_metrics = model.train_walk_forward(X, y, dates=valid_dates, purge_days=5)
    t_elapsed = round(time.time() - t_start, 2)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model.save(output_path)
    file_size_kb = round(os.path.getsize(output_path) / 1024, 2)
    feature_imp = model.get_feature_importance()
    num_trees = model.get_num_trees()

    logger.info(
        f"🎉 LightGBM Huber 模型训练完成 ({t_elapsed}s) | 树数: {num_trees} | "
        f"样本外 RankIC: {wf_metrics['oos_rank_ic']} | RankICIR: {wf_metrics.get('oos_rank_icir', 0.0)} | "
        f"正折率: {wf_metrics.get('oos_fold_positive_ratio', 0.0):.0%} ({wf_metrics.get('n_splits_used', 0)}折) | "
        f"OOS RMSE: {wf_metrics['oos_rmse']}"
    )

    model.summary = {
        "status": "success",
        "model_architecture": "DualShield_Accel_TH_V2_3seed" if use_ensemble else "single_lgb",
        "ensemble_submodels": sum(len(g["boosters"]) for g in model.ensemble_groups) if model.is_ensemble else 1,
        "ensemble_meta": model.ensemble_meta,
        "objective": "huber",
        "huber_alpha": float(huber_alpha),
        "clean_features": bool(clean_features),
        "filter_tradable_universe": bool(filter_tradable_universe),
        "neutralize_size": bool(neutralize_size),
        "neutralize_industry": bool(neutralize_industry),
        "sample_count": int(len(X)),
        "feature_count": int(X.shape[1]),
        "feature_names": list(X.columns),
        "feature_importance": feature_imp,
        "num_trees": num_trees,
        "train_time_sec": t_elapsed,
        "oos_samples": wf_metrics["oos_samples"],
        "oos_ic": wf_metrics["oos_ic"],
        "oos_rank_ic": wf_metrics["oos_rank_ic"],
        "oos_rank_icir": wf_metrics.get("oos_rank_icir", 0.0),
        "oos_rmse": wf_metrics["oos_rmse"],
        "oos_fold_positive_ratio": wf_metrics.get("oos_fold_positive_ratio", 0.0),
        "n_splits_used": wf_metrics.get("n_splits_used", 0),
        "purge_days": wf_metrics.get("purge_days", 5),
        "embargo_days": wf_metrics.get("embargo_days", 2),
        "fold_metrics": wf_metrics.get("fold_metrics", []),
        "model_path": output_path,
        "model_size_kb": file_size_kb,
        "trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "market_data_file": data_source_label,
        "finance_file": os.path.basename(chosen_fin) if has_finance_df else "无本地财务宽表(NaN分支)",
    }
    try:
        from src.storage.json_storage import atomic_write_json
        meta_path = os.path.join(os.path.dirname(output_path), "lgb_model_meta.json")
        atomic_write_json(meta_path, model.summary)
    except Exception as mexc:
        logger.warning(f"写入模型元数据 lgb_model_meta.json 失败: {mexc}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIStock LightGBM Huber Training Pipeline")
    parser.add_argument("--data_path", type=str, default=None, help="Path to historical dataset (parquet/csv)")
    parser.add_argument("--finance_path", type=str, default=None, help="Path to TDX fundamental dataset (parquet)")
    parser.add_argument("--output_path", type=str, default=None, help="Path to save trained LightGBM model")
    parser.add_argument("--allow-short-window", action="store_true", help="Allow >=10 days for test/bootstrap")
    parser.add_argument("--force-low-ram", action="store_true", help="Bypass <2500MB low-RAM safety guard (not recommended on <4GB hosts)")
    args = parser.parse_args()
    train_pipeline(
        data_path=args.data_path,
        finance_path=args.finance_path,
        output_path=args.output_path,
        allow_short_window=args.allow_short_window,
        force_low_ram=args.force_low_ram,
    )
