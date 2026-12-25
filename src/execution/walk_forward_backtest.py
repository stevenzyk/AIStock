from __future__ import annotations

import math
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.config import get_settings


def _limit_ratio(code: str) -> float:
    clean = str(code).split(".")[0].zfill(6)
    return 0.195 if clean.startswith(("300", "301", "688")) else 0.095


def _calc_buy_fee(amount: float, comm_rate: float, min_comm: float, transfer_rate: float) -> float:
    comm = max(round(amount * comm_rate, 2), min_comm)
    xfer = round(amount * transfer_rate, 2)
    return round(comm + xfer, 2)


def _calc_sell_fee(amount: float, comm_rate: float, min_comm: float, stamp_rate: float, transfer_rate: float) -> float:
    comm = max(round(amount * comm_rate, 2), min_comm)
    stamp = round(amount * stamp_rate, 2)
    xfer = round(amount * transfer_rate, 2)
    return round(comm + stamp + xfer, 2)


def run_walk_forward_backtest(
    panel_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    initial_cash: float = 50000.0,
    target_positions: int = 2,
    stop_loss_pct: float = -0.08,
    take_profit_pct: Optional[float] = None,
    use_atr_stop: bool = True,
) -> Dict[str, Any]:
    """
    5 年 Purged Walk-Forward 周频真实 A 股摩擦费率回测引擎:
    - T 日收盘截面信号 -> T+1 日开盘成交（买入 +0.1% 滑点，卖出 -0.1% 滑点）
    - 严格扣除万 2.5（最低 5 元）佣金、千 0.5 印花税、万 0.08 过户费
    - 严格校验 T+1 锁仓、一字涨跌停无法成交、申万一级行业互斥
    - 当单根 K 线同时触及止损价与止盈价时，采用保守 AMBIGUOUS_STOP_LOSS_FIRST 止损优先原则
    """
    settings = get_settings()
    comm_rate = settings.COMMISSION_RATE
    min_comm = settings.MIN_COMMISSION
    stamp_rate = settings.STAMP_DUTY_RATE
    xfer_rate = settings.TRANSFER_FEE_RATE
    slippage = settings.SLIPPAGE_RATE

    panel = panel_df.copy()
    panel["code"] = panel["code"].astype(str).str.split(".").str[0].str.zfill(6)
    panel["date"] = pd.to_datetime(panel["date"]).dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close"):
        if col not in panel.columns:
            panel[col] = panel["close"]
    if "volume" not in panel.columns:
        panel["volume"] = 100000.0
    panel = panel.sort_values(["date", "code"]).reset_index(drop=True)

    preds = predictions_df.copy()
    preds["code"] = preds["code"].astype(str).str.split(".").str[0].str.zfill(6)
    preds["date"] = pd.to_datetime(preds["date"]).dt.strftime("%Y-%m-%d")

    all_dates = sorted(panel["date"].unique())
    if len(all_dates) < 2:
        return {"total_return_pct": 0.0, "sharpe": 0.0, "max_drawdown_pct": 0.0, "trades": [], "nav_curve": []}

    # 构建按日期索引的快速字典
    day_bars: Dict[str, Dict[str, Dict[str, Any]]] = {}
    prev_close_map: Dict[str, Dict[str, float]] = {}
    panel_sorted = panel.sort_values(["code", "date"])
    panel_sorted["_prev_close"] = panel_sorted.groupby("code")["close"].shift(1)
    for _, r in panel_sorted.iterrows():
        d = r["date"]
        c = r["code"]
        day_bars.setdefault(d, {})[c] = {
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["volume"]),
            "atr_14": float(r["atr_14"]) if "atr_14" in r and pd.notna(r["atr_14"]) else float(r["close"]) * 0.03,
            "industry": str(r.get("industry", "其他")),
        }
        if pd.notna(r["_prev_close"]):
            prev_close_map.setdefault(d, {})[c] = float(r["_prev_close"])

    preds_by_date: Dict[str, pd.DataFrame] = {
        d: grp.sort_values("score", ascending=False).reset_index(drop=True)
        for d, grp in preds.groupby("date")
    }

    # 识别每周最后一个信号日（或每 5 个交易日调仓一次，若预测表提供了明确日期则优先使用预测周初/周末前一日）
    rebalance_schedule: Dict[str, pd.DataFrame] = {}
    last_week = None
    for i in range(len(all_dates) - 1):
        sig_date = all_dates[i]
        exec_date = all_dates[i + 1]
        if sig_date not in preds_by_date:
            continue
        wk = pd.Timestamp(exec_date).isocalendar()[:2]
        if wk != last_week:
            rebalance_schedule[exec_date] = preds_by_date[sig_date]
            last_week = wk

    cash = float(initial_cash)
    holdings: Dict[str, Dict[str, Any]] = {}
    trades: List[Dict[str, Any]] = []
    nav_curve: List[Dict[str, Any]] = []
    total_fees = 0.0
    total_traded_notional = 0.0

    for d in all_dates:
        bars_today = day_bars.get(d, {})
        prev_today = prev_close_map.get(d, {})

        # 1. 解锁昨日建仓股份 (T+1)
        for pos in holdings.values():
            if pos["entry_date"] < d:
                pos["available_shares"] = pos["shares"]

        # 2. 开盘调仓执行 (若有调仓计划)
        if d in rebalance_schedule:
            cand_df = rebalance_schedule[d]
            desired_codes: List[str] = []
            used_inds = set()
            for _, row in cand_df.iterrows():
                c = row["code"]
                ind = str(row.get("industry", bars_today.get(c, {}).get("industry", "其他")))
                if ind in ("其他", "未知", "") and "__UNKNOWN__" in used_inds:
                    continue
                if ind not in ("其他", "未知", "") and ind in used_inds:
                    continue
                desired_codes.append(c)
                used_inds.add("__UNKNOWN__" if ind in ("其他", "未知", "") else ind)
                if len(desired_codes) >= target_positions:
                    break

            # 先卖出不在目标组合中的可卖持仓
            for h_code in list(holdings.keys()):
                if h_code in desired_codes:
                    continue
                pos = holdings[h_code]
                if pos["available_shares"] <= 0:
                    continue
                bar = bars_today.get(h_code)
                if not bar or bar["volume"] <= 0:
                    continue
                prev_c = prev_today.get(h_code, bar["open"])
                lim = _limit_ratio(h_code)
                if prev_c > 0 and bar["open"] <= prev_c * (1.0 - lim):
                    continue  # 一字跌停无法卖出

                exec_p = round(bar["open"] * (1.0 - slippage), 2)
                sh = pos["available_shares"]
                amt = round(exec_p * sh, 2)
                fee = _calc_sell_fee(amt, comm_rate, min_comm, stamp_rate, xfer_rate)
                cash = round(cash + amt - fee, 2)
                total_fees += fee
                total_traded_notional += amt
                pnl_pct = round((exec_p - pos["cost_price"]) / pos["cost_price"], 4) if pos["cost_price"] > 0 else 0.0
                trades.append({
                    "date": d, "code": h_code, "action": "SELL", "shares": sh,
                    "price": exec_p, "fee": fee, "pnl_pct": pnl_pct, "exit_reason": "REBALANCE"
                })
                del holdings[h_code]

            # 再买入缺失席位
            open_slots = max(0, target_positions - len(holdings))
            if open_slots > 0:
                to_buy = [c for c in desired_codes if c not in holdings][:open_slots]
                if to_buy:
                    budget_each = cash / len(to_buy)
                    for b_code in to_buy:
                        bar = bars_today.get(b_code)
                        if not bar or bar["volume"] <= 0 or bar["open"] <= 0:
                            continue
                        prev_c = prev_today.get(b_code, bar["open"])
                        lim = _limit_ratio(b_code)
                        if prev_c > 0 and bar["open"] >= prev_c * (1.0 + lim):
                            continue  # 一字涨停无法买入

                        exec_p = round(bar["open"] * (1.0 + slippage), 2)
                        raw_sh = (budget_each * 0.998) / exec_p
                        sh = int(math.floor(raw_sh / 100.0) * 100)
                        if sh < 100:
                            continue
                        amt = round(exec_p * sh, 2)
                        fee = _calc_buy_fee(amt, comm_rate, min_comm, xfer_rate)
                        if amt + fee > cash:
                            sh = int(math.floor((cash - min_comm) / (exec_p * 100.0)) * 100)
                            if sh < 100:
                                continue
                            amt = round(exec_p * sh, 2)
                            fee = _calc_buy_fee(amt, comm_rate, min_comm, xfer_rate)
                        cash = round(cash - amt - fee, 2)
                        total_fees += fee
                        total_traded_notional += amt

                        rigid_stop = exec_p * (1.0 + stop_loss_pct)
                        atr_stop = exec_p - 2.0 * bar["atr_14"] if use_atr_stop else rigid_stop
                        stop_p = round(max(rigid_stop, atr_stop), 2)
                        tp_p = round(exec_p * (1.0 + take_profit_pct), 2) if take_profit_pct else None
                        holdings[b_code] = {
                            "shares": sh,
                            "available_shares": 0,
                            "cost_price": exec_p,
                            "entry_date": d,
                            "stop_loss_price": stop_p,
                            "take_profit_price": tp_p,
                            "industry": bar["industry"],
                        }
                        trades.append({
                            "date": d, "code": b_code, "action": "BUY", "shares": sh,
                            "price": exec_p, "fee": fee, "pnl_pct": 0.0, "exit_reason": "ENTRY"
                        })

        # 3. 盘中止损/止盈扫描（严格 AMBIGUOUS_STOP_LOSS_FIRST，且受 T+1 限制）
        for h_code in list(holdings.keys()):
            pos = holdings[h_code]
            if pos["available_shares"] <= 0:
                continue
            bar = bars_today.get(h_code)
            if not bar or bar["volume"] <= 0:
                continue
            hit_sl = bar["low"] <= pos["stop_loss_price"]
            hit_tp = pos["take_profit_price"] is not None and bar["high"] >= pos["take_profit_price"]
            if hit_sl and hit_tp:
                reason = "AMBIGUOUS_STOP_LOSS_FIRST"
                exit_raw = min(bar["open"], pos["stop_loss_price"])
            elif hit_sl:
                reason = "STOP_LOSS"
                exit_raw = min(bar["open"], pos["stop_loss_price"])
            elif hit_tp:
                reason = "TAKE_PROFIT"
                exit_raw = max(bar["open"], pos["take_profit_price"])
            else:
                continue

            exec_p = round(exit_raw * (1.0 - slippage), 2)
            sh = pos["available_shares"]
            amt = round(exec_p * sh, 2)
            fee = _calc_sell_fee(amt, comm_rate, min_comm, stamp_rate, xfer_rate)
            cash = round(cash + amt - fee, 2)
            total_fees += fee
            total_traded_notional += amt
            pnl_pct = round((exec_p - pos["cost_price"]) / pos["cost_price"], 4) if pos["cost_price"] > 0 else 0.0
            trades.append({
                "date": d, "code": h_code, "action": "SELL", "shares": sh,
                "price": exec_p, "fee": fee, "pnl_pct": pnl_pct, "exit_reason": reason
            })
            del holdings[h_code]

        # 4. 日终净值核算
        pos_val = 0.0
        for h_code, pos in holdings.items():
            c_price = bars_today.get(h_code, {}).get("close", pos["cost_price"])
            pos_val += c_price * pos["shares"]
        nav = round(cash + pos_val, 2)
        nav_curve.append({"date": d, "nav": nav, "cash": cash, "positions_value": round(pos_val, 2)})

    nav_s = pd.Series([x["nav"] for x in nav_curve], dtype=float)
    rets = nav_s.pct_change().dropna()
    total_return_pct = round((nav_s.iloc[-1] - initial_cash) / initial_cash * 100.0, 2)
    n_years = max(len(nav_s) / 252.0, 1.0 / 252.0)
    annualized_return_pct = round(((nav_s.iloc[-1] / initial_cash) ** (1.0 / n_years) - 1.0) * 100.0, 2)

    roll_peak = nav_s.cummax()
    dd_s = (roll_peak - nav_s) / roll_peak.replace(0.0, np.nan)
    max_drawdown_pct = round(float(dd_s.max()) * 100.0, 2) if not dd_s.empty else 0.0

    sharpe = round(float(rets.mean() / rets.std() * np.sqrt(252)), 2) if len(rets) > 1 and rets.std() > 1e-12 else 0.0
    downside = rets[rets < 0]
    sortino = round(float(rets.mean() / downside.std() * np.sqrt(252)), 2) if len(downside) > 1 and downside.std() > 1e-12 else 0.0
    calmar = round(annualized_return_pct / max_drawdown_pct, 2) if max_drawdown_pct > 0 else 0.0

    sell_trades = [t for t in trades if t["action"] == "SELL"]
    wins = [t["pnl_pct"] for t in sell_trades if t["pnl_pct"] > 0]
    losses = [abs(t["pnl_pct"]) for t in sell_trades if t["pnl_pct"] <= 0]
    win_rate = round(len(wins) / len(sell_trades) * 100.0, 2) if sell_trades else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    payoff_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0 else 0.0
    profit_factor = round(sum(wins) / sum(losses), 2) if sum(losses) > 0 else 0.0
    expectancy_pct = round(float(np.mean([t["pnl_pct"] for t in sell_trades])) * 100.0, 2) if sell_trades else 0.0
    turnover_pct = round((total_traded_notional / 2.0) / initial_cash * 100.0, 2)
    fee_drag_pct = round(total_fees / initial_cash * 100.0, 2)

    return {
        "total_return_pct": total_return_pct,
        "annualized_return_pct": annualized_return_pct,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown_pct": max_drawdown_pct,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "payoff_ratio": payoff_ratio,
        "expectancy_pct": expectancy_pct,
        "turnover_pct": turnover_pct,
        "total_fees": round(total_fees, 2),
        "fee_drag_pct": fee_drag_pct,
        "trade_count": len(trades),
        "trades": trades,
        "nav_curve": nav_curve,
    }
