from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd


def compute_strategy_resonance_features(feat_df: pd.DataFrame) -> pd.DataFrame:
    """
    将 DSA 20 套 A 股策略 YAML 精炼为确定性、无未来函数（基于已 shift(1) 的 t-1 特征）的量化共振布尔/数值信号。
    输入 feat_df 必须已由 alpha158.compute_alpha_features 完成 t-1 因果滞后。
    """
    out = pd.DataFrame(index=feat_df.index)

    ma_bull = feat_df.get("ma_bullish_flag", pd.Series(0.0, index=feat_df.index)).fillna(0.0) > 0.5
    bias5 = feat_df.get("bias_ma5", pd.Series(np.nan, index=feat_df.index))
    bias20 = feat_df.get("bias_ma20", pd.Series(np.nan, index=feat_df.index))
    vol_r5 = feat_df.get("volume_ratio_5d", pd.Series(np.nan, index=feat_df.index))
    vol_r20 = feat_df.get("volume_ratio_20d", pd.Series(np.nan, index=feat_df.index))
    ret_1d = feat_df.get("ret_1d", pd.Series(np.nan, index=feat_df.index))
    ret_5d = feat_df.get("ret_5d", pd.Series(np.nan, index=feat_df.index))
    ret_20d = feat_df.get("ret_20d", pd.Series(np.nan, index=feat_df.index))
    breakout_20 = feat_df.get("breakout_20d_pct", pd.Series(np.nan, index=feat_df.index))
    vcp_ratio = feat_df.get("vcp_contraction_ratio", pd.Series(np.nan, index=feat_df.index))
    boll_bw = feat_df.get("boll_bandwidth_pct", pd.Series(np.nan, index=feat_df.index))
    rsi6 = feat_df.get("rsi_6", pd.Series(np.nan, index=feat_df.index))
    rsi14 = feat_df.get("rsi_14", pd.Series(np.nan, index=feat_df.index))
    adx14 = feat_df.get("adx_14", pd.Series(np.nan, index=feat_df.index))
    macd_hist = feat_df.get("macd_hist", pd.Series(np.nan, index=feat_df.index))
    box_pos = feat_df.get("box_pos_60d", pd.Series(np.nan, index=feat_df.index))
    ind_alpha = feat_df.get("stock_minus_ind_ret_5d", pd.Series(np.nan, index=feat_df.index))

    # 1. 多头趋势 (bull_trend)
    out["sig_bull_trend"] = (ma_bull & (bias20 >= 0.0) & (bias20 <= 0.12)).astype(float)

    # 2. 缩量回踩 (shrink_pullback): 趋势向上 + 回调贴近 5/20 日线 + 量能萎缩
    out["sig_shrink_pullback"] = (
        ma_bull & (bias20 >= -0.02) & (bias20 <= 0.04) & (vol_r5 < 0.85) & (ret_1d <= 0.01)
    ).astype(float)

    # 3. 放量突破 (volume_breakout): 突破前20日高点 + 量比放大
    out["sig_volume_breakout"] = (
        (breakout_20 > 0.0) & (vol_r20 >= 1.5) & (bias5 <= 0.05)
    ).astype(float)

    # 4. VCP 波动收缩 (vcp_squeeze) & 布林带收口 (bollinger_squeeze)
    out["sig_vcp_squeeze"] = ((vcp_ratio > 0.0) & (vcp_ratio <= 0.65) & (box_pos >= 0.55)).astype(float)
    out["sig_bollinger_squeeze"] = ((boll_bw > 0.0) & (boll_bw <= 0.08)).astype(float)

    # 5. 底部放量启动 (bottom_volume)
    out["sig_bottom_volume"] = (
        (box_pos <= 0.35) & (vol_r20 >= 1.6) & (ret_5d > 0.0) & (ret_20d < 0.08)
    ).astype(float)

    # 6. 均线金叉 / MACD 动能转正 (ma_golden_cross)
    out["sig_ma_golden_cross"] = ((bias5 > 0.0) & (macd_hist > 0.0) & ma_bull).astype(float)

    # 7. 超跌均值回归 (rsi_mean_reversion): 震荡市 ADX < 25 且 RSI6 超卖
    out["sig_oversold_reversion"] = ((adx14 < 25.0) & (rsi6 < 30.0) & (rsi14 < 40.0)).astype(float)

    # 8. 行业龙头领涨 (dragon_head): 跑赢所属申万一级行业且非过热
    out["sig_dragon_head"] = ((ind_alpha > 0.02) & ma_bull & (bias5 <= 0.05)).astype(float)

    # 9. 共振得分计数 (0~9)
    sig_cols = [c for c in out.columns if c.startswith("sig_")]
    out["strategy_resonance_count"] = out[sig_cols].sum(axis=1)
    return out


_TAG_LABELS = {
    "sig_shrink_pullback": "🟢 缩量回踩",
    "sig_volume_breakout": "🟢 放量突破",
    "sig_bull_trend": "🟢 多头趋势",
    "sig_vcp_squeeze": "🟢 VCP收缩",
    "sig_bollinger_squeeze": "🟡 布林挤压",
    "sig_bottom_volume": "🟡 底部放量",
    "sig_ma_golden_cross": "🟢 均线动能共振",
    "sig_oversold_reversion": "🟡 超跌均值回归",
    "sig_dragon_head": "🟢 行业领涨Alpha",
}


def compute_strategy_resonance_tags(row_features: Dict[str, Any]) -> List[str]:
    """
    将单只标的的策略信号字典转换为中文可视化共振标签列表。
    """
    tags: List[str] = []
    for key, label in _TAG_LABELS.items():
        val = row_features.get(key, 0.0)
        try:
            if val is not None and not np.isnan(float(val)) and float(val) >= 0.5:
                tags.append(label)
        except (TypeError, ValueError):
            continue

    # 过热/情绪高危提醒标签
    try:
        bias5 = float(row_features.get("bias_ma5", 0.0))
        if not np.isnan(bias5) and bias5 > 0.05:
            tags.append("⚠️ 5日乖离>5%防追高")
    except (TypeError, ValueError):
        pass
    return tags
