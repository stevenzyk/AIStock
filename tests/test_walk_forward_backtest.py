import sqlite3
import pandas as pd
import numpy as np

from src.execution.walk_forward_backtest import run_walk_forward_backtest
from src.execution.outcome_eval import evaluate_signal_outcomes


def test_walk_forward_backtest_fees_t1_and_ambiguous_stop_first():
    dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
    # 300001 在 T+1 (01-06) 买入后，01-07 同根K线既破止损又破止盈 -> 必须 AMBIGUOUS_STOP_LOSS_FIRST 卖出
    rows = [
        # 01-05 信号日
        {"date": dates[0], "code": "300001", "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 100000, "industry": "电子"},
        {"date": dates[0], "code": "600001", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100000, "industry": "银行"},
        # 01-06 买入撮合日 (T+1)，当日大跌也不允许当日卖出
        {"date": dates[1], "code": "300001", "open": 10.0, "high": 10.1, "low": 8.8, "close": 10.0, "volume": 100000, "industry": "电子"},
        {"date": dates[1], "code": "600001", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100000, "industry": "银行"},
        # 01-07 同时打穿止损与止盈
        {"date": dates[2], "code": "300001", "open": 10.0, "high": 12.0, "low": 8.5, "close": 11.5, "volume": 100000, "industry": "电子"},
        {"date": dates[2], "code": "600001", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "volume": 100000, "industry": "银行"},
        # 01-08 & 01-09
        {"date": dates[3], "code": "300001", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "volume": 100000, "industry": "电子"},
        {"date": dates[3], "code": "600001", "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "volume": 100000, "industry": "银行"},
        {"date": dates[4], "code": "300001", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "volume": 100000, "industry": "电子"},
        {"date": dates[4], "code": "600001", "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3, "volume": 100000, "industry": "银行"},
    ]
    preds = [
        {"date": dates[0], "code": "300001", "score": 0.08, "industry": "电子"},
        {"date": dates[0], "code": "600001", "score": 0.05, "industry": "银行"},
    ]

    res = run_walk_forward_backtest(
        panel_df=pd.DataFrame(rows),
        predictions_df=pd.DataFrame(preds),
        initial_cash=50000.0,
        target_positions=2,
        stop_loss_pct=-0.08,
        take_profit_pct=0.10,
        use_atr_stop=False,
    )
    assert res["total_fees"] >= 10.0
    trades = res["trades"]
    buy_300001 = [t for t in trades if t["code"] == "300001" and t["action"] == "BUY"]
    sell_300001 = [t for t in trades if t["code"] == "300001" and t["action"] == "SELL"]
    assert len(buy_300001) == 1 and buy_300001[0]["date"] == "2026-01-06"
    # T+1 锁仓确保 01-06 即使 low=8.8 也没有卖出，而是 01-07 止损优先卖出
    assert len(sell_300001) == 1 and sell_300001[0]["date"] == "2026-01-07"
    assert sell_300001[0]["exit_reason"] == "AMBIGUOUS_STOP_LOSS_FIRST"


def test_walk_forward_backtest_blocks_limit_up_buy():
    dates = ["2026-01-05", "2026-01-06", "2026-01-07"]
    rows = [
        {"date": dates[0], "code": "300001", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 100000, "industry": "电子"},
        # 01-06 一字涨停开盘 (+20%)，无法买入
        {"date": dates[1], "code": "300001", "open": 12.0, "high": 12.0, "low": 12.0, "close": 12.0, "volume": 100000, "industry": "电子"},
        {"date": dates[2], "code": "300001", "open": 12.0, "high": 12.2, "low": 11.8, "close": 12.1, "volume": 100000, "industry": "电子"},
    ]
    preds = [{"date": dates[0], "code": "300001", "score": 0.1, "industry": "电子"}]
    res = run_walk_forward_backtest(pd.DataFrame(rows), pd.DataFrame(preds))
    assert res["trade_count"] == 0


def test_outcome_evaluator_and_sqlite_persistence(tmp_path):
    dates = pd.bdate_range("2026-01-05", periods=40)
    kline_rows = []
    signals = []
    for d_idx, d in enumerate(dates):
        d_str = d.strftime("%Y-%m-%d")
        c = round(10.0 + d_idx * 0.1, 2)
        kline_rows.append({"date": d_str, "code": "300001", "open": c, "high": c + 0.1, "low": c - 0.1, "close": c})

    # 注入 30 个历史信号日触发 Beta(15, 15) 校准权重
    for i in range(30):
        signals.append({"signal_date": dates[i].strftime("%Y-%m-%d"), "code": "300001", "name": "特锐德", "score": 0.05, "rank": 1, "action": "BUY"})

    db_path = str(tmp_path / "outcomes.db")
    out = evaluate_signal_outcomes(pd.DataFrame(signals), pd.DataFrame(kline_rows), db_path=db_path)
    assert out["evaluated_count"] == 30
    assert out["t5_sample_count"] == 30
    assert out["win_rate_t5"] == 100.0
    assert out["weight_status"] == "calibrated"
    assert 0.83 <= out["audit_weight"] <= 1.20

    conn = sqlite3.connect(db_path)
    cnt = conn.execute("SELECT COUNT(*) FROM signal_outcomes").fetchone()[0]
    conn.close()
    assert cnt == 30


def test_record_pending_signals_and_streaming_parquet_backfill(tmp_path):
    from src.execution.outcome_eval import (
        evaluate_pending_signals_from_parquet,
        record_pending_signals,
    )

    dates = pd.bdate_range("2026-11-02", periods=12).strftime("%Y-%m-%d").tolist()
    kline_rows = []
    # 目标标的 000612：第 0 天 open=10.0, low=9.5 (MAE=-5%), close 逐日递增便于精确验算
    for i, d_str in enumerate(dates):
        o_px = 10.0 if i == 0 else round(10.0 + i * 0.2, 2)
        c_px = round(10.1 + i * 0.2, 2)
        l_px = 9.5 if i == 2 else round(o_px - 0.1, 2)
        kline_rows.append({"date": d_str, "code": "000612", "open": o_px, "high": round(c_px + 0.1, 2), "low": l_px, "close": c_px})
        # 无关噪音标的（验证流式裁剪不干扰）
        kline_rows.append({"date": d_str, "code": "600000", "open": 8.0, "high": 8.2, "low": 7.9, "close": 8.1})

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame(kline_rows).to_parquet(data_dir / "kline_panel.parquet", index=False)

    db_path = str(tmp_path / "pending.db")
    inserted = record_pending_signals(
        [
            {"signal_date": dates[0], "code": "612", "name": "焦作万方", "score": 0.08, "rank": 1, "action": "BUY", "entry_price": 9.99},
            {"signal_date": dates[0], "code": "000612", "name": "焦作万方", "score": 0.08, "rank": 1, "action": "BUY", "entry_price": 8.88},
        ],
        db_path=db_path,
    )
    assert inserted == 2

    # INSERT OR IGNORE 保证已登记行不被覆盖（entry_price 仍保持首次 9.99）
    conn = sqlite3.connect(db_path)
    row_before = conn.execute(
        "SELECT code, entry_price, ret_t10 FROM signal_outcomes WHERE signal_date=? AND action='BUY'",
        (dates[0],),
    ).fetchone()
    conn.close()
    assert row_before == ("000612", 9.99, None)

    res = evaluate_pending_signals_from_parquet(str(data_dir), db_path=db_path, entry_anchor="same_open")
    assert res["pending_count"] == 1
    assert res["evaluated_count"] == 1
    assert res["t5_sample_count"] == 1
    assert res["win_rate_t5"] == 100.0

    # 精确校验 same_open 锚定：entry=10.0, T+1=idx0(10.1), T+3=idx2(10.5), T+5=idx4(10.9), T+10=idx9(11.9), MAE=idx0..4 min(9.5)=-0.05
    conn = sqlite3.connect(db_path)
    ep, r1, r3, r5, r10, mae5 = conn.execute(
        "SELECT entry_price, ret_t1, ret_t3, ret_t5, ret_t10, mae_t5 FROM signal_outcomes WHERE code='000612' AND action='BUY'"
    ).fetchone()
    conn.close()
    assert ep == 10.0
    assert r1 == round((10.1 - 10.0) / 10.0, 4)
    assert r3 == round((10.5 - 10.0) / 10.0, 4)
    assert r5 == round((10.9 - 10.0) / 10.0, 4)
    assert r10 == round((11.9 - 10.0) / 10.0, 4)
    assert mae5 == -0.05

    # 已回填满 T+10 后，再次调用应立即返回 pending_count=0（INSERT OR IGNORE 亦不覆盖已回填结果）
    record_pending_signals(
        [{"signal_date": dates[0], "code": "000612", "name": "焦作万方", "score": 0.99, "rank": 9, "action": "BUY", "entry_price": 7.77}],
        db_path=db_path,
    )
    res2 = evaluate_pending_signals_from_parquet(str(data_dir), db_path=db_path, entry_anchor="same_open")
    assert res2["pending_count"] == 0
    assert res2["evaluated_count"] == 0

    conn = sqlite3.connect(db_path)
    ep_after, r10_after = conn.execute("SELECT entry_price, ret_t10 FROM signal_outcomes WHERE code='000612'").fetchone()
    conn.close()
    assert ep_after == 10.0
    assert r10_after == round((11.9 - 10.0) / 10.0, 4)
