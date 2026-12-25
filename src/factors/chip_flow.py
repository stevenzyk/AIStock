from __future__ import annotations

from typing import Dict, Any, Iterable, Optional
import numpy as np
import pandas as pd


def compute_local_cyq(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    turn: Optional[np.ndarray] = None,
    bins: int = 100,
) -> Dict[str, Optional[float]]:
    """
    基于本地已收盘历史日线 (OHLCV + 真实换手率 turn) 的三角分布筹码估算 (Local CYQ):
    - 严格因果：仅使用传入的历史 bar，严禁偷看未来数据
    - 递推公式：C_t = C_{t-1} * (1 - r_t) + r_t * D_t
      其中 r_t = clip(turn_t / 100, 0.001, 1.0)，D_t 在 [low_t, high_t] 按三角分布铺开，顶点在典型价 (H+L+2C)/4
    - 输出纯客观指标：profit_ratio (0~100%), avg_cost, concentration_90 (0~1)
    """
    n = len(close)
    if n < 5:
        return {"profit_ratio": None, "avg_cost": None, "concentration_90": None}

    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    v = np.asarray(volume, dtype=np.float64)

    valid = np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & (c > 0) & (h >= l) & (l > 0)
    if not np.any(valid):
        return {"profit_ratio": None, "avg_cost": None, "concentration_90": None}

    h = h[valid]
    l = l[valid]
    c = c[valid]
    v = np.where(np.isfinite(v[valid]) & (v[valid] > 0), v[valid], 0.0)
    if turn is not None:
        t_raw = np.asarray(turn, dtype=np.float64)[valid]
    else:
        t_raw = np.full(len(c), np.nan, dtype=np.float64)

    if len(c) < 5:
        return {"profit_ratio": None, "avg_cost": None, "concentration_90": None}

    p_min = float(np.min(l))
    p_max = float(np.max(h))
    if not (np.isfinite(p_min) and np.isfinite(p_max)) or p_min <= 0:
        return {"profit_ratio": None, "avg_cost": None, "concentration_90": None}

    if p_max <= p_min * (1.0 + 1e-6):
        return {
            "profit_ratio": 100.0,
            "avg_cost": round(float(c[-1]), 2),
            "concentration_90": 0.0,
        }

    grid = np.linspace(p_min, p_max, bins)
    step = grid[1] - grid[0]
    total_vol = float(np.sum(v))
    chips = np.zeros(bins, dtype=np.float64)

    for i in range(len(c)):
        hi, lo, ci = h[i], l[i], c[i]
        # 优先使用真实换手率 (百分比 -> 小数)，缺失时用成交量占窗口总量比例保守估算
        if np.isfinite(t_raw[i]) and t_raw[i] > 0:
            r = float(np.clip(t_raw[i] / 100.0, 0.001, 1.0))
        elif total_vol > 0 and v[i] > 0:
            r = float(np.clip(v[i] / total_vol, 0.005, 0.5))
        else:
            r = 0.01

        typ = (hi + lo + 2.0 * ci) / 4.0
        if hi <= lo + step * 0.5:
            idx = int(np.clip(round((typ - p_min) / step), 0, bins - 1))
            dist = np.zeros(bins, dtype=np.float64)
            dist[idx] = 1.0
        else:
            # 三角分布：在 [lo, typ] 线性上升，[typ, hi] 线性下降
            left_span = max(typ - lo, 1e-9)
            right_span = max(hi - typ, 1e-9)
            w_left = np.where((grid >= lo) & (grid <= typ), (grid - lo) / left_span, 0.0)
            w_right = np.where((grid > typ) & (grid <= hi), (hi - grid) / right_span, 0.0)
            dist = w_left + w_right
            s = float(np.sum(dist))
            if s <= 0:
                idx = int(np.clip(round((typ - p_min) / step), 0, bins - 1))
                dist = np.zeros(bins, dtype=np.float64)
                dist[idx] = 1.0
            else:
                dist /= s

        if i == 0:
            chips = dist.copy()
        else:
            chips = chips * (1.0 - r) + r * dist

    total_w = float(np.sum(chips))
    if total_w <= 0:
        return {"profit_ratio": None, "avg_cost": None, "concentration_90": None}
    chips /= total_w

    last_close = float(c[-1])
    profit_ratio = float(np.sum(chips[grid <= last_close]) * 100.0)
    avg_cost = float(np.sum(grid * chips))

    cdf = np.cumsum(chips)
    p05 = float(np.interp(0.05, cdf, grid))
    p95 = float(np.interp(0.95, cdf, grid))
    conc_90 = (p95 - p05) / (p95 + p05) if (p95 + p05) > 0 else 0.0

    return {
        "profit_ratio": round(profit_ratio, 2),
        "avg_cost": round(avg_cost, 2),
        "concentration_90": round(conc_90, 4),
    }


def compute_cmf(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    window: int = 20,
) -> Optional[float]:
    """
    标准佳庆资金流指标 Chaikin Money Flow (Marc Chaikin 原版默认 20 日窗口):
    CLV = ((close - low) - (high - close)) / (high - low) in [-1, 1]
    CMF = sum(CLV * volume, window) / sum(volume, window)
    """
    if len(close) < window:
        return None
    h = np.asarray(high[-window:], dtype=np.float64)
    l = np.asarray(low[-window:], dtype=np.float64)
    c = np.asarray(close[-window:], dtype=np.float64)
    v = np.asarray(volume[-window:], dtype=np.float64)

    valid = np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & np.isfinite(v) & (v >= 0)
    if np.sum(valid) < max(5, window // 2):
        return None
    h, l, c, v = h[valid], l[valid], c[valid], v[valid]
    vol_sum = float(np.sum(v))
    if vol_sum <= 0:
        return None

    span = h - l
    clv = np.zeros_like(span, dtype=np.float64)
    np.divide((c - l) - (h - c), span, out=clv, where=span > 1e-9)
    clv = np.clip(clv, -1.0, 1.0)
    cmf = float(np.sum(clv * v) / vol_sum)
    return round(cmf, 4)


# 5 年全市场 (2021-2026, N=41,358, price<=30) 实证校准的 concentration_90 分位阈值:
# - <= 0.066 (Q1, 最集中前 20%): 一周内触发 -8% 硬止损概率仅 6.25%
# - >  0.160 (Q5, 最发散前 20%): 一周内触发 -8% 硬止损概率达 22.49% (3.6 倍)
CONC90_DENSE_THRESHOLD = 0.066
CONC90_DISPERSED_THRESHOLD = 0.160


def format_chip_flow_summary(metrics: Dict[str, Optional[float]]) -> str:
    """
    将纯本地 CYQ + CMF-20 指标格式化为客观数值 + 经 5 年实证校准的集中度风险标签。
    不对 profit_ratio / cmf_20 贴主观方向警告（周频实证呈短期反转，仅展示客观数值）。
    """
    pr = metrics.get("profit_ratio")
    c90 = metrics.get("concentration_90")
    cmf = metrics.get("cmf_20")
    if pr is None and c90 is None and cmf is None:
        return ""

    if c90 is not None and c90 > CONC90_DISPERSED_THRESHOLD:
        prefix = "⚠️ 筹码发散(高回撤风险)"
    elif c90 is not None and c90 <= CONC90_DENSE_THRESHOLD:
        prefix = "🟢 筹码密集(低回撤)"
    else:
        prefix = "⚪ 正常"

    parts = []
    if pr is not None:
        parts.append(f"获利{pr:.0f}%")
    if c90 is not None:
        parts.append(f"集中{c90 * 100:.1f}%")
    if cmf is not None:
        parts.append(f"CMF20 {cmf:+.2f}")
    return f"{prefix} ({' | '.join(parts)})" if parts else prefix


def compute_local_chip_and_flow_for_panel(
    df_panel: pd.DataFrame,
    target_codes: Iterable[str],
    cmf_window: int = 20,
) -> Dict[str, Dict[str, Optional[float]]]:
    """
    批量对目标股票列表计算纯本地筹码分布 (CYQ) 与标准 20 日佳庆资金流 (CMF-20)。
    输入 df_panel 应包含至少 [code, date, high, low, close, volume]（可选 turn）。
    """
    clean_targets = {str(c).split(".")[0].zfill(6) for c in target_codes if str(c).strip()}
    if not clean_targets or df_panel is None or df_panel.empty:
        return {}

    work = df_panel.copy()
    work["_code"] = work["code"].astype(str).str.split(".").str[0].str.zfill(6)
    work = work[work["_code"].isin(clean_targets)]
    if work.empty:
        return {}

    if "date" in work.columns:
        work = work.sort_values(["_code", "date"])

    has_turn = "turn" in work.columns
    results: Dict[str, Dict[str, Optional[float]]] = {}
    for code, grp in work.groupby("_code", sort=False):
        h = pd.to_numeric(grp["high"], errors="coerce").to_numpy()
        l = pd.to_numeric(grp["low"], errors="coerce").to_numpy()
        c = pd.to_numeric(grp["close"], errors="coerce").to_numpy()
        v = pd.to_numeric(grp["volume"], errors="coerce").to_numpy()
        t = pd.to_numeric(grp["turn"], errors="coerce").to_numpy() if has_turn else None

        cyq = compute_local_cyq(h, l, c, v, turn=t)
        cmf_20 = compute_cmf(h, l, c, v, window=cmf_window)
        item: Dict[str, Any] = {
            "profit_ratio": cyq["profit_ratio"],
            "avg_cost": cyq["avg_cost"],
            "concentration_90": cyq["concentration_90"],
            "cmf_20": cmf_20,
        }
        item["warning"] = format_chip_flow_summary(item)
        results[code] = item
    return results
