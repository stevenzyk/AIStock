from __future__ import annotations

import numpy as np
import pandas as pd

# V2 清洗版模型训练时排除的原始量纲/低波悬崖/全缺失代理列（保留在特征表中以兼容 Sniper 买点与旧模型）
MODEL_EXCLUDED_RAW_SCALE_COLS = (
    "close_ma5",
    "close_ma10",
    "close_ma20",
    "close_ma60",
    "vol_ma5",
    "macd_hist",
    "consolidation_days_20d",
    "ocf_to_np",
    # V3 实证：该列占据 ~28% 分裂增益但拉低全市场 OOS RankIC -0.010（代理财报季日历指纹），默认排除出训练
    "days_since_filing",
    # V3 5 偏移 + 合格池 Top-K 判决实证：虽抬高粗排 IC，但显著恶化头部 Top-5/Top-10 超额与 5 偏移 Sharpe，默认排除出训练
    "roe_qoq_change",
    "net_profit_growth_accel",
    # 离线盲测待确认列：同报告期同比 ROE 变化，完成 --combo-eval 复核后暂不入默认训练
    "roe_yoy_change",
    # 干净 5 年回测已证伪的 V3a 6 项昼夜/CPV 特征（off0_Cum 从脏数据 397.27% 塌缩至 15.62%），永久排除出默认训练
    "overnight_ret_5d",
    "intraday_ret_5d",
    "overnight_ret_20d",
    "intraday_ret_20d",
    "overnight_minus_intraday_20d",
    "cpv_corr_20d",
    # P2 5年真实 T+1 实证：换手率特征在全市场池显著恶化实盘年化与回撤且存在历史/云端分布漂移，默认排除出训练（特征表仍保留供诊断）
    "turn_ma5",
    "turn_ratio_20d",
)

# Option A (Blend_50_50_V2_Accel_3seed) 第二子模型组在 41 维 V2 基准之上额外引入的干净 PIT 边际加速特征
MODEL_ENSEMBLE_ACCEL_EXTRA_COLS = ("net_profit_growth_accel",)


def _group_rolling(series: pd.Series, codes: pd.Series, window: int, min_periods: int, agg: str) -> pd.Series:
    r = series.groupby(codes, sort=False).rolling(window, min_periods=min_periods)
    res = getattr(r, agg)()
    return res.droplevel(0)


def _group_ewm_mean(series: pd.Series, codes: pd.Series, *, span: int | None = None, alpha: float | None = None, min_periods: int = 0) -> pd.Series:
    if span is not None:
        res = series.groupby(codes, sort=False).ewm(span=span, adjust=False, min_periods=min_periods).mean()
    else:
        res = series.groupby(codes, sort=False).ewm(alpha=alpha, adjust=False, min_periods=min_periods).mean()
    return res.droplevel(0)


def _wilder_rsi_vec(close: pd.Series, codes: pd.Series, period: int) -> pd.Series:
    delta = close.groupby(codes, sort=False).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = _group_ewm_mean(gain, codes, alpha=1.0 / period, min_periods=period)
    avg_loss = _group_ewm_mean(loss, codes, alpha=1.0 / period, min_periods=period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))


def compute_alpha_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    全市场 38 维无未来函数价量衍生特征工程（全向量化 Cython 加速 + 严格因果隔离）：
    1. 组内按 ["code", "date"] 升序计算 t 日原始指标；
    2. 对全部输出特征统一在 groupby("code", sort=False) 内执行 .shift(1)，
       保证 t 日行仅依赖 <= t-1 日已收盘数据，彻底杜绝跨股票错行与当日未来函数；
    3. 预热期保留 np.nan（不再 fillna(0.0) 掩盖缺失）。
    """
    if df is None or df.empty:
        return pd.DataFrame(index=df.index if df is not None else None)

    work = df.copy()
    work["_orig_pos"] = np.arange(len(work))
    codes = work["code"].astype(str).str.split(".").str[0].str.zfill(6)
    work["_code"] = codes

    sort_cols = ["_code", "date"] if "date" in work.columns else ["_code", "_orig_pos"]
    work = work.sort_values(sort_cols).reset_index(drop=True)
    codes = work["_code"]

    close = pd.to_numeric(work["close"], errors="coerce")
    open_p = pd.to_numeric(work["open"], errors="coerce") if "open" in work.columns else close
    high = pd.to_numeric(work["high"], errors="coerce") if "high" in work.columns else close
    low = pd.to_numeric(work["low"], errors="coerce") if "low" in work.columns else close
    volume = pd.to_numeric(work["volume"], errors="coerce") if "volume" in work.columns else pd.Series(np.nan, index=work.index)
    amount = pd.to_numeric(work["amount"], errors="coerce") if "amount" in work.columns else (close * volume)

    raw = pd.DataFrame(index=work.index)

    # 1. 多周期动量与反转 (6)
    g_close = close.groupby(codes, sort=False)
    for n in (1, 3, 5, 10, 20, 60):
        raw[f"ret_{n}d"] = g_close.pct_change(n, fill_method=None)

    # 2. 均线体系、乖离率与多头排列 (10)
    ma5 = _group_rolling(close, codes, 5, 5, "mean")
    ma10 = _group_rolling(close, codes, 10, 10, "mean")
    ma20 = _group_rolling(close, codes, 20, 20, "mean")
    ma60 = _group_rolling(close, codes, 60, 60, "mean")

    raw["close_ma5"] = ma5
    raw["close_ma10"] = ma10
    raw["close_ma20"] = ma20
    raw["close_ma60"] = ma60
    raw["bias_ma5"] = (close - ma5) / ma5.replace(0.0, np.nan)
    raw["bias_ma10"] = (close - ma10) / ma10.replace(0.0, np.nan)
    raw["bias_ma20"] = (close - ma20) / ma20.replace(0.0, np.nan)
    raw["bias_ma60"] = (close - ma60) / ma60.replace(0.0, np.nan)
    raw["ma_bullish_flag"] = ((ma5 > ma10) & (ma10 > ma20)).astype(float).where(ma20.notna(), np.nan)
    ma20_shift5 = ma20.groupby(codes, sort=False).shift(5)
    raw["ma20_slope_5d"] = (ma20 - ma20_shift5) / ma20_shift5.replace(0.0, np.nan)

    # 3. 形态突破与波动收缩 (7)
    high_shift1 = high.groupby(codes, sort=False).shift(1)
    prev_high_20 = _group_rolling(high_shift1, codes, 20, 20, "max")
    high_60 = _group_rolling(high, codes, 60, 20, "max")
    low_60 = _group_rolling(low, codes, 60, 20, "min")
    std_20 = _group_rolling(close, codes, 20, 20, "std")

    raw["breakout_20d_pct"] = (close - prev_high_20) / prev_high_20.replace(0.0, np.nan)
    daily_amp = (high - low) / close.replace(0.0, np.nan)
    amp_small = (daily_amp < 0.04).astype(float).where(daily_amp.notna(), np.nan)
    raw["consolidation_days_20d"] = _group_rolling(amp_small, codes, 20, 10, "sum")
    raw["body_pct"] = (close - open_p) / open_p.replace(0.0, np.nan)
    raw["upper_shadow_pct"] = (high - np.maximum(open_p, close)) / close.replace(0.0, np.nan)
    raw["box_pos_60d"] = (close - low_60) / (high_60 - low_60).replace(0.0, np.nan)

    amp_10 = _group_rolling(daily_amp, codes, 10, 5, "mean")
    amp_shift10 = daily_amp.groupby(codes, sort=False).shift(10)
    amp_20_prev = _group_rolling(amp_shift10, codes, 20, 10, "mean")
    raw["vcp_contraction_ratio"] = amp_10 / amp_20_prev.replace(0.0, np.nan)
    raw["boll_bandwidth_pct"] = (4.0 * std_20) / ma20.replace(0.0, np.nan)

    # 4. 量价协同与资金流代理 (6)
    vol_ma5 = _group_rolling(volume, codes, 5, 5, "mean")
    vol_ma20 = _group_rolling(volume, codes, 20, 10, "mean")
    raw["vol_ma5"] = vol_ma5
    raw["volume_ratio_5d"] = volume / vol_ma5.replace(0.0, np.nan)
    raw["volume_ratio_20d"] = volume / vol_ma20.replace(0.0, np.nan)

    prev_close = g_close.shift(1)
    obv_step = pd.Series(
        np.where(close > prev_close, volume, np.where(close < prev_close, -volume, 0.0)),
        index=work.index,
    )
    obv_s = obv_step.groupby(codes, sort=False).cumsum()
    obv_10 = obv_s - obv_s.groupby(codes, sort=False).shift(10)
    raw["obv_slope_10d"] = obv_10 / (vol_ma20 * 10.0).replace(0.0, np.nan)

    amt_20 = _group_rolling(amount, codes, 20, 10, "sum")
    vol_20 = _group_rolling(volume, codes, 20, 10, "sum")
    vwap_20 = amt_20 / vol_20.replace(0.0, np.nan)
    raw["vwap_bias_20d"] = (close - vwap_20) / vwap_20.replace(0.0, np.nan)

    tp = (high + low + close) / 3.0
    prev_tp = tp.groupby(codes, sort=False).shift(1)
    mf = tp * volume
    pos_mf = _group_rolling(mf.where(tp > prev_tp, 0.0), codes, 14, 10, "sum")
    neg_mf = _group_rolling(mf.where(tp < prev_tp, 0.0), codes, 14, 10, "sum")
    raw["mfi_14"] = 100.0 - 100.0 / (1.0 + pos_mf / neg_mf.replace(0.0, np.nan))

    # 5. 波动与下行风控 (4)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = _group_rolling(tr, codes, 14, 10, "mean")
    raw["atr_14_pct"] = atr_14 / close.replace(0.0, np.nan)
    raw["volatility_20d_pct"] = _group_rolling(raw["ret_1d"], codes, 20, 10, "std")

    roll_max_20 = _group_rolling(close, codes, 20, 10, "max")
    raw["max_drawdown_20d_pct"] = (close - roll_max_20) / roll_max_20.replace(0.0, np.nan)
    raw["dist_from_high_60_pct"] = (close - high_60) / high_60.replace(0.0, np.nan)

    # 6. 趋势震荡与行业相对 Alpha (5)
    raw["rsi_6"] = _wilder_rsi_vec(close, codes, 6)
    raw["rsi_14"] = _wilder_rsi_vec(close, codes, 14)
    ema12 = _group_ewm_mean(close, codes, span=12)
    ema26 = _group_ewm_mean(close, codes, span=26)
    dif = ema12 - ema26
    dea = _group_ewm_mean(dif, codes, span=9)
    raw["macd_hist"] = (dif - dea) * 2.0

    up_move = high - high_shift1
    down_move = low.groupby(codes, sort=False).shift(1) - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=work.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=work.index)
    tr14 = _group_ewm_mean(tr, codes, alpha=1.0 / 14.0, min_periods=14)
    pdi = 100.0 * _group_ewm_mean(plus_dm, codes, alpha=1.0 / 14.0, min_periods=14) / tr14.replace(0.0, np.nan)
    mdi = 100.0 * _group_ewm_mean(minus_dm, codes, alpha=1.0 / 14.0, min_periods=14) / tr14.replace(0.0, np.nan)
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
    raw["adx_14"] = _group_ewm_mean(dx, codes, alpha=1.0 / 14.0, min_periods=14)

    # V2 无量纲补充特征 (消除绝对股价/绝对股数/硬编码4%振幅蓝筹悬崖)
    raw["macd_hist_pct"] = raw["macd_hist"] / close.replace(0.0, np.nan)
    rel_amp_small = (daily_amp < (raw["atr_14_pct"] * 0.90)).astype(float).where(
        daily_amp.notna() & raw["atr_14_pct"].notna(), np.nan
    )
    raw["consolidation_rel_20d"] = _group_rolling(rel_amp_small, codes, 20, 10, "mean")
    if "turn" in work.columns:
        turn_s = pd.to_numeric(work["turn"], errors="coerce")
        turn_ma5 = _group_rolling(turn_s, codes, 5, 5, "mean")
        turn_ma20 = _group_rolling(turn_s, codes, 20, 10, "mean")
        raw["turn_ma5"] = turn_ma5
        raw["turn_ratio_20d"] = turn_s / turn_ma20.replace(0.0, np.nan)
    else:
        raw["turn_ma5"] = np.nan
        raw["turn_ratio_20d"] = np.nan

    # 行业相对强弱残差 (决策 6-A)
    if "industry" in work.columns and "date" in work.columns:
        ind_mean = raw["ret_5d"].groupby([work["date"], work["industry"]]).transform("mean")
        raw["stock_minus_ind_ret_5d"] = raw["ret_5d"] - ind_mean
    elif "date" in work.columns:
        mkt_med = raw["ret_5d"].groupby(work["date"]).transform("median")
        raw["stock_minus_ind_ret_5d"] = raw["ret_5d"] - mkt_med
    else:
        raw["stock_minus_ind_ret_5d"] = raw["ret_5d"] - raw["ret_5d"].median()

    # V3 本土正交特征：昼夜收益拆解 (开源金工 T+1 行为拆分) + 量价相关性 (东吴 CPV 简化版)
    overnight_1d = (open_p - prev_close) / prev_close.replace(0.0, np.nan)
    intraday_1d = (close - open_p) / open_p.replace(0.0, np.nan)
    raw["overnight_ret_5d"] = _group_rolling(overnight_1d, codes, 5, 3, "sum")
    raw["intraday_ret_5d"] = _group_rolling(intraday_1d, codes, 5, 3, "sum")
    raw["overnight_ret_20d"] = _group_rolling(overnight_1d, codes, 20, 10, "sum")
    raw["intraday_ret_20d"] = _group_rolling(intraday_1d, codes, 20, 10, "sum")
    raw["overnight_minus_intraday_20d"] = raw["overnight_ret_20d"] - raw["intraday_ret_20d"]

    x_ret = raw["ret_1d"].astype(np.float64)
    y_lvol = np.log1p(volume.clip(lower=0.0)).astype(np.float64)
    xy_ok = x_ret.notna() & y_lvol.notna()
    x_f = x_ret.where(xy_ok, 0.0)
    y_f = y_lvol.where(xy_ok, 0.0)
    cnt_xy = _group_rolling(xy_ok.astype(np.float64), codes, 20, 10, "sum")
    sum_x = _group_rolling(x_f, codes, 20, 10, "sum")
    sum_y = _group_rolling(y_f, codes, 20, 10, "sum")
    sum_xx = _group_rolling(x_f * x_f, codes, 20, 10, "sum")
    sum_yy = _group_rolling(y_f * y_f, codes, 20, 10, "sum")
    sum_xy = _group_rolling(x_f * y_f, codes, 20, 10, "sum")
    cov_num = cnt_xy * sum_xy - sum_x * sum_y
    var_x = (cnt_xy * sum_xx - sum_x * sum_x).clip(lower=0.0)
    var_y = (cnt_xy * sum_yy - sum_y * sum_y).clip(lower=0.0)
    denom = np.sqrt(var_x * var_y)
    raw["cpv_corr_20d"] = pd.Series(
        np.where((cnt_xy >= 10.0) & (denom > 1e-12), cov_num / denom, np.nan),
        index=work.index,
    ).clip(-1.0, 1.0)

    # 统一在 groupby("_code") 内执行 .shift(1) 确保 100% 因果性且绝不跨股票泄漏
    # work 已按 ["_code", sort_key] 排序，逐列位移并原地弹出 raw，避免 7M 行整表复制 OOM
    feat_cols = list(raw.columns)
    n_rows = len(work)
    out_dtype = np.float32 if n_rows >= 500_000 else np.float64
    code_arr = codes.to_numpy()
    orig_pos = work["_orig_pos"].to_numpy()
    inv_order = np.argsort(orig_pos) if n_rows > 0 else np.empty(0, dtype=np.int64)
    is_group_start = np.empty(n_rows, dtype=bool)
    if n_rows > 0:
        is_group_start[0] = True
        if n_rows > 1:
            is_group_start[1:] = code_arr[1:] != code_arr[:-1]
    del work
    shifted_data: dict[str, np.ndarray] = {}
    for col in feat_cols:
        src = raw.pop(col).to_numpy(dtype=out_dtype, na_value=np.nan, copy=False)
        dst = np.empty(n_rows, dtype=out_dtype)
        if n_rows > 0:
            dst[0] = np.nan
            if n_rows > 1:
                dst[1:] = src[:-1]
            dst[is_group_start] = np.nan
        shifted_data[col] = dst[inv_order] if n_rows > 0 else dst
        del src, dst
    del raw
    return pd.DataFrame(shifted_data, index=df.index)
