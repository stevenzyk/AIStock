from __future__ import annotations

import datetime
import os
import re
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.storage.db import get_db_connection, init_db, run_write_tx

MIN_CALIBRATION_SAMPLE_SIZE = 30
PRIOR_ALPHA = 15.0
PRIOR_BETA = 15.0
_PARQUET_STREAM_BATCH = 100_000


def _clean_code(val: Any) -> str:
    s = str(val or "").strip().split(".")[0]
    return s.zfill(6) if s.isdigit() else s


def record_pending_signals(
    signals: List[Dict[str, Any]],
    db_path: Optional[str],
) -> int:
    """
    幂等登记待归因信号至 SQLite signal_outcomes（ret_t10 留空，供每日 18:02 流式自动回填）。
    使用 INSERT OR IGNORE 保证重复调用不覆盖已回填的历史收益。
    """
    if not signals or not db_path:
        return 0

    rows: List[tuple] = []
    for sig in signals:
        if not isinstance(sig, dict):
            continue
        code = _clean_code(sig.get("code", ""))
        raw_date = sig.get("signal_date", sig.get("date"))
        if not code or not raw_date:
            continue
        sig_date = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(sig_date):
            continue
        sig_date_str = sig_date.strftime("%Y-%m-%d")
        name = str(sig.get("name", "") or "")
        try:
            score = float(sig.get("score", 0.0) or 0.0)
            if not np.isfinite(score):
                score = 0.0
        except (TypeError, ValueError):
            score = 0.0
        try:
            rank = int(sig.get("rank", 0) or 0)
        except (TypeError, ValueError):
            rank = 0
        action = str(sig.get("action", "BUY") or "BUY").upper()
        try:
            ep = float(sig.get("entry_price", 0.0) or 0.0)
            entry_price = round(ep, 2) if (np.isfinite(ep) and ep > 0) else None
        except (TypeError, ValueError):
            entry_price = None
        rows.append((sig_date_str, code, name, score, rank, action, entry_price))

    if not rows:
        return 0

    init_db(db_path)

    def _insert(conn):
        conn.executemany(
            """
            INSERT OR IGNORE INTO signal_outcomes (
                signal_date, code, name, score, rank, action, entry_price, evaluated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, NULL);
            """,
            rows,
        )

    run_write_tx(db_path, _insert)
    return len(rows)


def _load_kline_tail_for_codes(
    data_dir: str,
    target_codes: List[str],
    min_date: str,
) -> pd.DataFrame:
    """流式裁剪读取指定股票自 min_date 起的 OHLC（峰值内存 < 5MB，适配云端 1.7 GB 低内存主机）。"""
    clean_set = {_clean_code(c) for c in target_codes if _clean_code(c)}
    if not clean_set or not data_dir or not os.path.exists(data_dir):
        return pd.DataFrame()

    import pyarrow.parquet as pq

    def _read_parquet_filtered(pq_path: str) -> Optional[pd.DataFrame]:
        pf = pq.ParquetFile(pq_path)
        avail = set(pf.schema_arrow.names)
        code_col = "code" if "code" in avail else ("代码" if "代码" in avail else None)
        if code_col is None:
            return None
        wanted = [c for c in (code_col, "date", "open", "high", "low", "close") if c in avail]
        chunks: List[pd.DataFrame] = []
        for batch in pf.iter_batches(batch_size=_PARQUET_STREAM_BATCH, columns=wanted):
            b_df = batch.to_pandas()
            c_ser = b_df[code_col].astype(str).str.split(".").str[0].str.zfill(6)
            mask = c_ser.isin(clean_set)
            if not mask.any():
                continue
            sub = b_df.loc[mask].copy()
            sub["code"] = c_ser.loc[mask].values
            if code_col != "code":
                sub = sub.drop(columns=[code_col], errors="ignore")
            if "date" in sub.columns:
                sub["date"] = pd.to_datetime(sub["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                sub = sub.dropna(subset=["date"])
                if min_date:
                    sub = sub[sub["date"] >= min_date]
            if not sub.empty:
                chunks.append(sub)
        if not chunks:
            return None
        return pd.concat(chunks, ignore_index=True)

    panel_path = os.path.join(data_dir, "kline_panel.parquet")
    parts: List[pd.DataFrame] = []
    if os.path.exists(panel_path):
        part = _read_parquet_filtered(panel_path)
        if part is not None and not part.empty:
            parts.append(part)
    else:
        for fname in sorted(os.listdir(data_dir)):
            if not (fname.startswith("daily_") and fname.endswith(".parquet")):
                continue
            m = re.search(r"(\d{4}-\d{2}-\d{2})", fname)
            if m and min_date and m.group(1) < min_date:
                continue
            fpath = os.path.join(data_dir, fname)
            part = _read_parquet_filtered(fpath)
            if part is not None and not part.empty:
                if "date" not in part.columns and m:
                    part["date"] = m.group(1)
                parts.append(part)

    if not parts:
        return pd.DataFrame()
    df_out = pd.concat(parts, ignore_index=True)
    if "date" in df_out.columns:
        df_out = df_out.sort_values(["code", "date"]).drop_duplicates(subset=["code", "date"], keep="last").reset_index(drop=True)
    return df_out


def evaluate_signal_outcomes(
    signals_df: pd.DataFrame,
    kline_panel: pd.DataFrame,
    db_path: Optional[str] = None,
    *,
    entry_anchor: str = "next_open",
) -> Dict[str, Any]:
    """
    T+1 / T+3 / T+5 / T+10 荐股信号事后归因与 MAE（最大不利偏移）评估闭环：
    - 吸收 DSA DecisionSignalOutcomeService 与 SkillOpinionWeightService 逻辑
    - entry_anchor="next_open"（默认，适用于盘后信号）：严格采用 T+1 开盘价防偷看收盘价
    - entry_anchor="same_open"（适用于盘前 09:12/09:26 信号）：采用当日开盘价，T+1/3/5/10 按持仓第 1/3/5/10 根日线计
    - 当样本量 >= 30 时基于 Beta(15, 15) 平滑后验审计胜率（裁剪 [0.83, 1.20]，仅作审计告警）
    """
    if entry_anchor not in ("next_open", "same_open"):
        raise ValueError(f"Unsupported entry_anchor: {entry_anchor}")
    if signals_df is None or signals_df.empty or kline_panel is None or kline_panel.empty:
        return {"evaluated_count": 0, "t5_sample_count": 0, "win_rate_t5": 0.0, "avg_ret_t5": 0.0, "avg_mae_t5": 0.0, "records": []}

    panel = kline_panel.copy()
    panel["code"] = panel["code"].astype(str).str.split(".").str[0].str.zfill(6)
    panel["date"] = pd.to_datetime(panel["date"]).dt.strftime("%Y-%m-%d")
    panel = panel.sort_values(["code", "date"]).reset_index(drop=True)

    by_code = {c: grp.reset_index(drop=True) for c, grp in panel.groupby("code")}
    records: List[Dict[str, Any]] = []
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for _, sig in signals_df.iterrows():
        code = _clean_code(sig.get("code", ""))
        sig_date = pd.to_datetime(sig.get("signal_date", sig.get("date"))).strftime("%Y-%m-%d")
        grp = by_code.get(code)
        if grp is None or grp.empty:
            continue

        idx_matches = grp.index[grp["date"] == sig_date].tolist()
        if idx_matches:
            i0 = idx_matches[0]
            i_entry = i0 if entry_anchor == "same_open" else i0 + 1
        else:
            # 非交易日（周末/节假日）信号：锚定至信号日后首个交易日开盘
            future_matches = grp.index[grp["date"] > sig_date].tolist()
            if not future_matches:
                continue
            i_entry = future_matches[0]
        if i_entry >= len(grp):
            continue

        entry_open = float(grp.loc[i_entry, "open"] if "open" in grp.columns else grp.loc[i_entry, "close"])
        if entry_open <= 0:
            continue

        def _ret_at(holding_days: int) -> Optional[float]:
            target_idx = i_entry + holding_days - 1
            if target_idx < len(grp):
                c_val = float(grp.loc[target_idx, "close"])
                return round((c_val - entry_open) / entry_open, 4)
            return None

        ret_t1 = _ret_at(1)
        ret_t3 = _ret_at(3)
        ret_t5 = _ret_at(5)
        ret_t10 = _ret_at(10)

        end_mae = min(i_entry + 4, len(grp) - 1)
        lows = grp.loc[i_entry : end_mae, "low"] if "low" in grp.columns else grp.loc[i_entry : end_mae, "close"]
        min_low = float(lows.min()) if not lows.empty else entry_open
        mae_t5 = round((min_low - entry_open) / entry_open, 4)

        records.append({
            "signal_date": sig_date,
            "code": code,
            "name": str(sig.get("name", "")),
            "score": float(sig.get("score", 0.0) or 0.0),
            "rank": int(sig.get("rank", 0) or 0),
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
                        entry_price=excluded.entry_price,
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


def evaluate_pending_signals_from_parquet(
    data_dir: str,
    db_path: Optional[str],
    *,
    entry_anchor: str = "same_open",
    limit: int = 200,
) -> Dict[str, Any]:
    """从 SQLite 读取未满 T+10 的待归因信号，流式裁剪读取对应股票日线并自动回填收益与 MAE。"""
    empty_res = {
        "pending_count": 0,
        "evaluated_count": 0,
        "t5_sample_count": 0,
        "win_rate_t5": 0.0,
        "avg_ret_t5": 0.0,
        "avg_mae_t5": 0.0,
        "audit_weight": 1.0,
        "weight_status": "insufficient_samples",
        "records": [],
    }
    if not db_path or not os.path.exists(db_path):
        return empty_res

    init_db(db_path)
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT signal_date, code, name, score, rank, action
            FROM signal_outcomes
            WHERE ret_t10 IS NULL
            ORDER BY signal_date DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()

    if not rows:
        return empty_res

    pending_rows = [dict(r) for r in rows]
    target_codes = list({str(r["code"]) for r in pending_rows if r.get("code")})
    min_date = min(str(r["signal_date"]) for r in pending_rows if r.get("signal_date"))
    kline_sub = _load_kline_tail_for_codes(data_dir, target_codes, min_date)
    if kline_sub.empty:
        return {**empty_res, "pending_count": len(pending_rows)}

    out = evaluate_signal_outcomes(
        pd.DataFrame(pending_rows),
        kline_sub,
        db_path=db_path,
        entry_anchor=entry_anchor,
    )
    out["pending_count"] = len(pending_rows)
    return out
