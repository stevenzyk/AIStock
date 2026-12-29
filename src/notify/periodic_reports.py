from __future__ import annotations

import datetime
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import get_settings
from src.storage.db import get_db_connection, init_db, run_write_tx
from src.storage.json_storage import read_json_safe


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _compute_positions_value(positions: Dict[str, Any]) -> float:
    total = 0.0
    if not isinstance(positions, dict):
        return 0.0
    for pos in positions.values():
        if not isinstance(pos, dict):
            continue
        shares = int(_safe_float(pos.get("total_shares", pos.get("shares", 0)), 0.0))
        px = _safe_float(pos.get("current_price") or pos.get("cost_price") or 0.0, 0.0)
        if shares > 0 and px > 0:
            total += shares * px
    return round(total, 2)


def _resolve_portfolio_path(settings: Any, attr: str, filename: str) -> str:
    default_dir = os.path.join(settings.PROJECT_ROOT, "storage", "portfolio")
    default_path = os.path.join(default_dir, filename)
    cfg_path = getattr(settings, attr, default_path)
    if cfg_path == default_path and settings.PORTFOLIO_DIR != default_dir:
        return os.path.join(settings.PORTFOLIO_DIR, filename)
    return cfg_path


def record_live_daily_nav(
    db_path: str,
    trade_date: str,
    live_portfolio: Dict[str, Any],
    *,
    benchmark_return: Optional[float] = None,
    account_type: str = "LIVE",
) -> Dict[str, Any]:
    """
    将实盘账户每日收盘快照幂等落库至 SQLite daily_nav，真实计算当日盈亏、收益率与累计最大回撤。
    绝不伪造历史净值；首日无前值时 day_pnl=0.0、return_pct=0.0。
    """
    p_dict = live_portfolio if isinstance(live_portfolio, dict) else {}
    cash = round(max(0.0, _safe_float(p_dict.get("cash", 0.0), 0.0)), 2)
    positions = p_dict.get("positions") if isinstance(p_dict.get("positions"), dict) else {}
    positions_value = _compute_positions_value(positions)
    if positions:
        total_asset = round(cash + positions_value, 2)
    else:
        raw_total = p_dict.get("total_asset", p_dict.get("total_equity", cash))
        total_asset = round(max(0.0, _safe_float(raw_total, cash)), 2)
    pos_ratio_pct = round((positions_value / total_asset) * 100.0, 2) if total_asset > 0 else 0.0

    bench_val: Optional[float] = None
    if benchmark_return is not None:
        bf = _safe_float(benchmark_return, float("nan"))
        if np.isfinite(bf):
            bench_val = round(bf, 4)

    init_db(db_path)
    with get_db_connection(db_path) as conn:
        hist_rows = conn.execute(
            """
            SELECT trade_date, total_asset
            FROM daily_nav
            WHERE account_type = ? AND trade_date < ?
            ORDER BY trade_date ASC
            """,
            (account_type, trade_date),
        ).fetchall()

    prev_asset = _safe_float(hist_rows[-1]["total_asset"], 0.0) if hist_rows else 0.0
    hist_peak = max((_safe_float(r["total_asset"], 0.0) for r in hist_rows), default=0.0)
    peak_asset = max(hist_peak, total_asset)

    if prev_asset > 0:
        day_pnl = round(total_asset - prev_asset, 2)
        return_pct = round((total_asset - prev_asset) / prev_asset, 6)
    else:
        day_pnl = 0.0
        return_pct = 0.0

    max_drawdown = round((total_asset - peak_asset) / peak_asset, 6) if peak_asset > 0 else 0.0
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _upsert(conn):
        conn.execute(
            """
            INSERT INTO daily_nav (
                trade_date, account_type, total_asset, cash, positions_value,
                return_pct, max_drawdown, benchmark_return, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date, account_type) DO UPDATE SET
                total_asset=excluded.total_asset,
                cash=excluded.cash,
                positions_value=excluded.positions_value,
                return_pct=excluded.return_pct,
                max_drawdown=excluded.max_drawdown,
                benchmark_return=excluded.benchmark_return,
                created_at=excluded.created_at;
            """,
            (
                trade_date,
                account_type,
                total_asset,
                cash,
                positions_value,
                return_pct,
                max_drawdown,
                bench_val,
                now_str,
            ),
        )

    run_write_tx(db_path, _upsert)

    return {
        "trade_date": trade_date,
        "total_asset": total_asset,
        "cash": cash,
        "positions_value": positions_value,
        "position_ratio_pct": pos_ratio_pct,
        "prev_asset": round(prev_asset, 2) if prev_asset > 0 else None,
        "day_pnl": day_pnl,
        "day_return_pct": round(return_pct * 100.0, 2),
        "max_drawdown_pct": round(max_drawdown * 100.0, 2),
        "benchmark_return": bench_val,
    }


def _resolve_period_bounds(period: str, as_of_date: str) -> Tuple[str, str, str]:
    p_upper = str(period or "").strip().upper()
    d = datetime.datetime.strptime(as_of_date, "%Y-%m-%d").date()
    if p_upper == "WEEKLY":
        start_d = d - datetime.timedelta(days=d.weekday())
        iso = d.isocalendar()
        return start_d.strftime("%Y-%m-%d"), d.strftime("%Y-%m-%d"), f"{iso[0]}-W{iso[1]:02d}"
    if p_upper == "MONTHLY":
        start_d = d.replace(day=1)
        return start_d.strftime("%Y-%m-%d"), d.strftime("%Y-%m-%d"), d.strftime("%Y-%m")
    if p_upper == "ANNUAL":
        start_d = d.replace(month=1, day=1)
        return start_d.strftime("%Y-%m-%d"), d.strftime("%Y-%m-%d"), f"{d.year:04d}"
    raise ValueError(f"Unsupported report period: {period}")


def _summarize_signal_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    cnt = len(rows)
    t5_vals = [float(r["ret_t5"]) for r in rows if r.get("ret_t5") is not None]
    mae_vals = [float(r["mae_t5"]) for r in rows if r.get("mae_t5") is not None]
    t10_vals = [float(r["ret_t10"]) for r in rows if r.get("ret_t10") is not None]
    n_t5 = len(t5_vals)
    wins_t5 = sum(1 for v in t5_vals if v > 0)
    return {
        "count": cnt,
        "t5_count": n_t5,
        "win_rate_t5": round((wins_t5 / n_t5) * 100.0, 2) if n_t5 > 0 else None,
        "avg_ret_t5": round(float(np.mean(t5_vals)) * 100.0, 2) if n_t5 > 0 else None,
        "avg_mae_t5": round(float(np.mean(mae_vals)) * 100.0, 2) if mae_vals else None,
        "t10_count": len(t10_vals),
        "avg_ret_t10": round(float(np.mean(t10_vals)) * 100.0, 2) if t10_vals else None,
    }


def build_period_report_data(
    period: str,
    *,
    as_of_date: str,
    settings: Any = None,
) -> Dict[str, Any]:
    """
    只读聚合 SQLite（daily_nav / trade_records / signal_outcomes）与 JSON 快照，
    生成 WEEKLY / MONTHLY / ANNUAL 定期简报数据（峰值内存 < 5 MB，无历史净值时绝不伪造）。
    """
    s = settings or get_settings()
    p_upper = str(period or "").strip().upper()
    start_date, end_date, period_label = _resolve_period_bounds(p_upper, as_of_date)

    live_portfolio = read_json_safe(s.LIVE_PORTFOLIO_FILE, {}) or {}
    positions = live_portfolio.get("positions") if isinstance(live_portfolio.get("positions"), dict) else {}
    live_cash = round(max(0.0, _safe_float(live_portfolio.get("cash", 0.0), 0.0)), 2)
    live_pos_val = _compute_positions_value(positions)
    if positions:
        live_total = round(live_cash + live_pos_val, 2)
    else:
        live_total = round(max(0.0, _safe_float(live_portfolio.get("total_asset", live_portfolio.get("total_equity", live_cash)), live_cash)), 2)
    live_pos_ratio_pct = round((live_pos_val / live_total) * 100.0, 2) if live_total > 0 else 0.0

    nav_rows: List[Dict[str, Any]] = []
    baseline_row: Optional[Dict[str, Any]] = None
    trade_rows: List[Dict[str, Any]] = []
    signal_rows: List[Dict[str, Any]] = []

    db_path = getattr(s, "DB_FILE", "")
    if db_path and os.path.exists(db_path):
        init_db(db_path)
        with get_db_connection(db_path) as conn:
            nav_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT trade_date, total_asset, cash, positions_value, return_pct, max_drawdown, benchmark_return
                    FROM daily_nav
                    WHERE account_type = 'LIVE' AND trade_date BETWEEN ? AND ?
                    ORDER BY trade_date ASC
                    """,
                    (start_date, end_date),
                ).fetchall()
            ]
            b_row = conn.execute(
                """
                SELECT trade_date, total_asset
                FROM daily_nav
                WHERE account_type = 'LIVE' AND trade_date < ?
                ORDER BY trade_date DESC
                LIMIT 1
                """,
                (start_date,),
            ).fetchone()
            if b_row is not None:
                baseline_row = dict(b_row)

            trade_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT trade_date, stock_code, stock_name, direction, price, shares, amount, fee
                    FROM trade_records
                    WHERE account_type = 'LIVE' AND trade_date BETWEEN ? AND ?
                    ORDER BY trade_date ASC, id ASC
                    """,
                    (start_date, end_date),
                ).fetchall()
            ]
            signal_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT signal_date, code, name, action, ret_t5, ret_t10, mae_t5
                    FROM signal_outcomes
                    WHERE signal_date BETWEEN ? AND ?
                    ORDER BY signal_date ASC
                    """,
                    (start_date, end_date),
                ).fetchall()
            ]

    # 1. 净值与区间回撤
    nav_days = len(nav_rows)
    if nav_days > 0:
        end_row = nav_rows[-1]
        end_asset = round(_safe_float(end_row.get("total_asset"), live_total), 2)
        end_cash = round(_safe_float(end_row.get("cash"), live_cash), 2)
        end_pos_val = round(_safe_float(end_row.get("positions_value"), live_pos_val), 2)
        end_pos_ratio_pct = round((end_pos_val / end_asset) * 100.0, 2) if end_asset > 0 else 0.0
        nav_start_date = str(nav_rows[0]["trade_date"])
        nav_end_date = str(end_row["trade_date"])

        start_asset = _safe_float(baseline_row["total_asset"], 0.0) if baseline_row else _safe_float(nav_rows[0]["total_asset"], 0.0)
        start_asset = round(start_asset, 2)
        period_pnl = round(end_asset - start_asset, 2) if start_asset > 0 else 0.0
        period_return_pct = round(((end_asset - start_asset) / start_asset) * 100.0, 2) if start_asset > 0 else None

        peak = start_asset if start_asset > 0 else 0.0
        max_dd = 0.0
        for r in nav_rows:
            a = _safe_float(r.get("total_asset"), 0.0)
            if a > peak:
                peak = a
            if peak > 0:
                dd = (a - peak) / peak
                if dd < max_dd:
                    max_dd = dd
        period_max_drawdown_pct = round(max_dd * 100.0, 2)

        bench_vals = [float(r["benchmark_return"]) for r in nav_rows if r.get("benchmark_return") is not None]
        if bench_vals:
            factor = 1.0
            for bv in bench_vals:
                factor *= 1.0 + (bv / 100.0)
            benchmark_cum_return_pct: Optional[float] = round((factor - 1.0) * 100.0, 2)
        else:
            benchmark_cum_return_pct = None
    else:
        end_asset = live_total
        end_cash = live_cash
        end_pos_val = live_pos_val
        end_pos_ratio_pct = live_pos_ratio_pct
        nav_start_date = ""
        nav_end_date = ""
        start_asset = None
        period_pnl = None
        period_return_pct = None
        period_max_drawdown_pct = None
        benchmark_cum_return_pct = None

    # 2. 年度月度拆解（仅 ANNUAL 且有净值记录时计算）
    monthly_breakdown: List[Dict[str, Any]] = []
    if p_upper == "ANNUAL" and nav_rows:
        by_month: Dict[str, List[Dict[str, Any]]] = {}
        for r in nav_rows:
            mk = str(r["trade_date"])[:7]
            by_month.setdefault(mk, []).append(r)
        prev_m_end = _safe_float(baseline_row["total_asset"], 0.0) if baseline_row else 0.0
        for mk in sorted(by_month.keys()):
            m_rows = by_month[mk]
            m_base = prev_m_end if prev_m_end > 0 else _safe_float(m_rows[0]["total_asset"], 0.0)
            m_end = _safe_float(m_rows[-1]["total_asset"], 0.0)
            m_ret = round(((m_end - m_base) / m_base) * 100.0, 2) if m_base > 0 else None
            monthly_breakdown.append({
                "month": mk,
                "return_pct": m_ret,
                "nav_days": len(m_rows),
                "end_asset": round(m_end, 2),
            })
            prev_m_end = m_end

    # 3. 成交与税费统计
    trade_count = len(trade_rows)
    buy_count = sum(1 for r in trade_rows if str(r.get("direction", "")).upper() == "BUY")
    sell_count = sum(1 for r in trade_rows if str(r.get("direction", "")).upper() == "SELL")
    total_turnover = round(sum(_safe_float(r.get("amount"), 0.0) for r in trade_rows), 2)
    total_fee = round(sum(_safe_float(r.get("fee"), 0.0) for r in trade_rows), 2)
    fee_ratio_bps = round((total_fee / total_turnover) * 10000.0, 2) if total_turnover > 0 else 0.0
    small_order_count = sum(1 for r in trade_rows if 0.0 < _safe_float(r.get("amount"), 0.0) < 20000.0)

    # 4. 大盘红/黄/绿灯分布
    ml_path = _resolve_portfolio_path(s, "MARKET_LIGHT_HISTORY_FILE", "market_light_history.json")
    ml_raw = read_json_safe(ml_path, [])
    ml_entries = ml_raw if isinstance(ml_raw, list) else (ml_raw.get("history") if isinstance(ml_raw, dict) else [])
    green_days = yellow_days = red_days = 0
    seen_ml_dates = set()
    for ent in (ml_entries or []):
        if not isinstance(ent, dict):
            continue
        dt_s = str(ent.get("date", "") or "")
        if not (start_date <= dt_s <= end_date) or dt_s in seen_ml_dates:
            continue
        seen_ml_dates.add(dt_s)
        lt = str(ent.get("light", "") or "").upper()
        if lt == "GREEN":
            green_days += 1
        elif lt == "YELLOW":
            yellow_days += 1
        elif lt == "RED":
            red_days += 1

    # 5. 推荐信号归因（严格区分实盘 BUY / FILLIN_BUY vs 熔断影子 FREEZE_SHADOW）
    live_sig_rows = [r for r in signal_rows if str(r.get("action", "")).upper() in ("BUY", "FILLIN_BUY")]
    shadow_sig_rows = [r for r in signal_rows if str(r.get("action", "")).upper() == "FREEZE_SHADOW"]

    # 6. 模型健康哨兵与观察池快照
    mh_path = os.path.join(s.PORTFOLIO_DIR, "model_health.json")
    mh_raw = read_json_safe(mh_path, {}) or {}
    model_health = {
        "status": str(mh_raw.get("status", "") or ""),
        "status_label": str(mh_raw.get("status_label", "") or "暂无评估"),
        "mean_rank_ic": mh_raw.get("mean_rank_ic"),
        "model_trained_date": str(mh_raw.get("model_trained_date", "") or ""),
        "advice": str(mh_raw.get("advice", "") or ""),
    }

    wl_path = _resolve_portfolio_path(s, "WATCHLIST_FILE", "watchlist.json")
    wl_raw = read_json_safe(wl_path, {}) or {}
    wl_items_dict = wl_raw.get("items") if isinstance(wl_raw.get("items"), dict) else {}
    wl_summary_list = []
    for c, it in wl_items_dict.items():
        if not isinstance(it, dict):
            continue
        wl_summary_list.append({
            "code": str(it.get("code") or c),
            "name": str(it.get("name") or c),
            "grade": str(it.get("grade") or "-"),
            "midterm_score": _safe_float(it.get("midterm_score"), 0.0),
            "ideal_buy": _safe_float(it.get("ideal_buy"), 0.0),
        })
    wl_summary_list.sort(key=lambda x: x["midterm_score"], reverse=True)

    return {
        "period": p_upper,
        "period_label": period_label,
        "start_date": start_date,
        "end_date": end_date,
        "nav": {
            "nav_days": nav_days,
            "nav_start_date": nav_start_date,
            "nav_end_date": nav_end_date,
            "start_asset": start_asset,
            "end_asset": end_asset,
            "cash": end_cash,
            "positions_value": end_pos_val,
            "position_ratio_pct": end_pos_ratio_pct,
            "positions_count": len(positions),
            "period_pnl": period_pnl,
            "period_return_pct": period_return_pct,
            "period_max_drawdown_pct": period_max_drawdown_pct,
            "benchmark_cum_return_pct": benchmark_cum_return_pct,
        },
        "trades": {
            "trade_count": trade_count,
            "buy_count": buy_count,
            "sell_count": sell_count,
            "total_turnover": total_turnover,
            "total_fee": total_fee,
            "fee_ratio_bps": fee_ratio_bps,
            "small_order_count": small_order_count,
        },
        "market_light_stats": {
            "green_days": green_days,
            "yellow_days": yellow_days,
            "red_days": red_days,
            "total_light_days": green_days + yellow_days + red_days,
        },
        "signals": {
            "live": _summarize_signal_group(live_sig_rows),
            "shadow": _summarize_signal_group(shadow_sig_rows),
        },
        "model_health": model_health,
        "watchlist": {
            "count": len(wl_summary_list),
            "items": wl_summary_list[:10],
        },
        "monthly_breakdown": monthly_breakdown,
    }
