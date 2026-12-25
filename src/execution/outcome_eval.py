from __future__ import annotations

import datetime
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.storage.db import init_db, run_write_tx

MIN_CALIBRATION_SAMPLE_SIZE = 30
PRIOR_ALPHA = 15.0
PRIOR_BETA = 15.0


def evaluate_signal_outcomes(
    signals_df: pd.DataFrame,
    kline_panel: pd.DataFrame,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    T+1 / T+3 / T+5 / T+10 荐股信号事后归因与 MAE（最大不利偏移）评估闭环：
    - 吸收 DSA DecisionSignalOutcomeService 与 SkillOpinionWeightService 逻辑
    - 入场价严格采用 T+1 开盘价，防偷看信号日收盘价
    - 当样本量 >= 30 时基于 Beta(15, 15) 平滑后验审计胜率（裁剪 [0.83, 1.20]，仅作审计告警）
    """
    if signals_df is None or signals_df.empty or kline_panel is None or kline_panel.empty:
        return {"evaluated_count": 0, "win_rate_t5": 0.0, "avg_ret_t5": 0.0, "avg_mae_t5": 0.0, "records": []}

    panel = kline_panel.copy()
    panel["code"] = panel["code"].astype(str).str.split(".").str[0].str.zfill(6)
    panel["date"] = pd.to_datetime(panel["date"]).dt.strftime("%Y-%m-%d")
    panel = panel.sort_values(["code", "date"]).reset_index(drop=True)

    by_code = {c: grp.reset_index(drop=True) for c, grp in panel.groupby("code")}
    records: List[Dict[str, Any]] = []
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for _, sig in signals_df.iterrows():
        code = str(sig.get("code", "")).split(".")[0].zfill(6)
        sig_date = pd.to_datetime(sig.get("signal_date", sig.get("date"))).strftime("%Y-%m-%d")
        grp = by_code.get(code)
        if grp is None or grp.empty:
            continue

        idx_matches = grp.index[grp["date"] == sig_date].tolist()
        if not idx_matches:
            continue
        i0 = idx_matches[0]
        if i0 + 1 >= len(grp):
            continue

        entry_open = float(grp.loc[i0 + 1, "open"] if "open" in grp.columns else grp.loc[i0 + 1, "close"])
        if entry_open <= 0:
            continue

        def _ret_at(offset: int) -> Optional[float]:
            if i0 + offset < len(grp):
                c_val = float(grp.loc[i0 + offset, "close"])
                return round((c_val - entry_open) / entry_open, 4)
            return None

        ret_t1 = _ret_at(1)
        ret_t3 = _ret_at(3)
        ret_t5 = _ret_at(5)
        ret_t10 = _ret_at(10)

        end_mae = min(i0 + 5, len(grp) - 1)
        lows = grp.loc[i0 + 1 : end_mae, "low"] if "low" in grp.columns else grp.loc[i0 + 1 : end_mae, "close"]
        min_low = float(lows.min()) if not lows.empty else entry_open
        mae_t5 = round((min_low - entry_open) / entry_open, 4)

        records.append({
            "signal_date": sig_date,
            "code": code,
            "name": str(sig.get("name", "")),
            "score": float(sig.get("score", 0.0)),
            "rank": int(sig.get("rank", 0)),
            "action": str(sig.get("action", "BUY")),
            "entry_price": round(entry_open, 2),
            "ret_t1": ret_t1,
            "ret_t3": ret_t3,
            "ret_t5": ret_t5,
            "ret_t10": ret_t10,
            "mae_t5": mae_t5,
            "evaluated_at": now_str,
        })

    if db_path and records:
        init_db(db_path)

        def _persist(conn):
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO signal_outcomes (
                        signal_date, code, name, score, rank, action, entry_price,
                        ret_t1, ret_t3, ret_t5, ret_t10, mae_t5, evaluated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(signal_date, code, action) DO UPDATE SET
                        ret_t1=excluded.ret_t1, ret_t3=excluded.ret_t3,
                        ret_t5=excluded.ret_t5, ret_t10=excluded.ret_t10,
                        mae_t5=excluded.mae_t5, evaluated_at=excluded.evaluated_at;
                    """,
                    (
                        rec["signal_date"], rec["code"], rec["name"], rec["score"], rec["rank"],
                        rec["action"], rec["entry_price"], rec["ret_t1"], rec["ret_t3"],
                        rec["ret_t5"], rec["ret_t10"], rec["mae_t5"], rec["evaluated_at"],
                    ),
                )

        run_write_tx(db_path, _persist)

    t5_vals = [r["ret_t5"] for r in records if r["ret_t5"] is not None]
    n_t5 = len(t5_vals)
    wins_t5 = sum(1 for v in t5_vals if v > 0)
    win_rate_t5 = round(wins_t5 / n_t5 * 100.0, 2) if n_t5 > 0 else 0.0
    avg_ret_t5 = round(float(np.mean(t5_vals)) * 100.0, 2) if n_t5 > 0 else 0.0
    mae_vals = [r["mae_t5"] for r in records if r["mae_t5"] is not None]
    avg_mae_t5 = round(float(np.mean(mae_vals)) * 100.0, 2) if mae_vals else 0.0

    # Beta-Binomial 因子衰减审计权重 (只读诊断，不直接改写硬规则)
    if n_t5 >= MIN_CALIBRATION_SAMPLE_SIZE:
        posterior_win = (PRIOR_ALPHA + wins_t5) / (PRIOR_ALPHA + PRIOR_BETA + n_t5)
        audit_weight = round(float(np.clip(posterior_win / 0.5, 0.83, 1.20)), 3)
        weight_status = "calibrated"
    else:
        audit_weight = 1.0
        weight_status = "insufficient_samples"

    return {
        "evaluated_count": len(records),
        "t5_sample_count": n_t5,
        "win_rate_t5": win_rate_t5,
        "avg_ret_t5": avg_ret_t5,
        "avg_mae_t5": avg_mae_t5,
        "audit_weight": audit_weight,
        "weight_status": weight_status,
        "records": records,
    }
