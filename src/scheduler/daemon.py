import logging
import os
import time
import datetime
import traceback
from typing import Optional, Dict, Any, Tuple, List
from apscheduler.schedulers.background import BackgroundScheduler

from src.config import get_settings
from src.utils.logger import setup_quant_logger
import src.utils.market_time as market_time
from src.scheduler.task_tracker import task_tracker
from src.notify.feishu import notify_task_finished

logger = setup_quant_logger("quant")

_WEEKLY_WORKLOADS = {"weekend_retrain", "weekly_report", "weekly_decision", "weekly_rebalance"}


def _get_claim_occurrence(task_id: str, today: Optional[datetime.date] = None) -> str:
    d = today or datetime.date.today()
    if task_id in _WEEKLY_WORKLOADS:
        iso = d.isocalendar()
        return f"{iso[0]}-W{iso[1]:02d}"
    return d.strftime("%Y-%m-%d")


def _dispatch_feishu_card(send_fn, card: Dict[str, Any], **kwargs) -> Any:
    """透传 event_key/priority/db_path 等去重参数，同时兼容仅接收单/双参数的测试桩。"""
    try:
        return send_fn(card, **kwargs)
    except TypeError:
        return send_fn(card)


from src.utils.system_guard import MIN_RETRAIN_RAM_MB, get_system_total_ram_mb


def _load_holding_ma_stats(
    data_dir: str,
    held_codes: List[str],
    cutoff_date: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    从 kline_panel.parquet（或最近 daily_*.parquet）加载持仓标的最新已收盘 MA5 / MA20，
    避免大盘熔断分流防守时退化为 close == ma5 == ma20。
    """
    clean_targets = {str(c).split(".")[0].zfill(6) for c in held_codes if str(c).strip()}
    if not clean_targets or not data_dir or not os.path.exists(data_dir):
        return {}

    import pandas as pd

    stats: Dict[str, Dict[str, float]] = {}

    def _extract_from_df(df: "pd.DataFrame", targets: set) -> None:
        if df is None or df.empty or "code" not in df.columns or "close" not in df.columns:
            return
        work = df.copy()
        work["_clean_code"] = work["code"].astype(str).str.split(".").str[0].str.zfill(6)
        work = work[work["_clean_code"].isin(targets)]
        if work.empty:
            return
        if "date" in work.columns:
            work["_date_str"] = pd.to_datetime(work["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            if cutoff_date:
                filtered = work[work["_date_str"].isna() | (work["_date_str"] <= cutoff_date)]
                if not filtered.empty:
                    work = filtered
            work = work.sort_values(["_clean_code", "_date_str"])
        else:
            work = work.sort_values(["_clean_code"])

        for code_val, grp in work.groupby("_clean_code", sort=False):
            closes = pd.to_numeric(grp["close"], errors="coerce").dropna()
            if closes.empty:
                continue
            last_row = grp.iloc[-1]
            ma5_val = pd.to_numeric(last_row.get("ma5"), errors="coerce") if "ma5" in grp.columns else float("nan")
            ma20_val = pd.to_numeric(last_row.get("ma20"), errors="coerce") if "ma20" in grp.columns else float("nan")
            if pd.isna(ma5_val):
                ma5_val = float(closes.tail(5).mean())
            if pd.isna(ma20_val):
                ma20_val = float(closes.tail(20).mean())
            stats[code_val] = {
                "close": round(float(closes.iloc[-1]), 4),
                "ma5": round(float(ma5_val), 4),
                "ma20": round(float(ma20_val), 4),
            }

    panel_file = os.path.join(data_dir, "kline_panel.parquet")
    if os.path.exists(panel_file):
        try:
            import gc
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(panel_file)
            avail = set(pf.schema_arrow.names)
            wanted = [c for c in ("code", "date", "close", "ma5", "ma20") if c in avail]
            if "code" in avail and "close" in avail:
                parts = []
                for batch in pf.iter_batches(batch_size=100_000, columns=wanted):
                    chunk = batch.to_pandas()
                    c_ser = chunk["code"].astype(str).str.split(".").str[0].str.zfill(6)
                    mask = c_ser.isin(clean_targets)
                    if mask.any():
                        parts.append(chunk.loc[mask].copy())
                    del chunk, c_ser, mask
                if parts:
                    _extract_from_df(pd.concat(parts, ignore_index=True), clean_targets)
                del parts
                gc.collect()
        except Exception as exc:
            logger.warning(f"[熔断防守均线加载] 流式读取 kline_panel.parquet 失败: {exc}")

    missing = clean_targets - set(stats.keys())
    if missing:
        try:
            import pyarrow.parquet as pq

            daily_files = sorted(
                f for f in os.listdir(data_dir)
                if f.startswith("daily_") and f.endswith(".parquet")
            )
            if cutoff_date:
                eligible = [
                    f for f in daily_files
                    if f.replace("daily_", "").replace(".parquet", "") <= cutoff_date
                ]
                if eligible:
                    daily_files = eligible
            if daily_files:
                frames = []
                for fname in daily_files[-20:]:
                    fpath = os.path.join(data_dir, fname)
                    pf_d = pq.ParquetFile(fpath)
                    avail_d = set(pf_d.schema_arrow.names)
                    wanted_d = [c for c in ("code", "date", "close", "ma5", "ma20") if c in avail_d]
                    if "code" not in avail_d or "close" not in avail_d:
                        continue
                    df_d = pd.read_parquet(fpath, columns=wanted_d)
                    if df_d is not None and not df_d.empty:
                        c_ser = df_d["code"].astype(str).str.split(".").str[0].str.zfill(6)
                        mask = c_ser.isin(missing)
                        if mask.any():
                            sub_d = df_d.loc[mask].copy()
                            if "date" not in sub_d.columns:
                                sub_d["date"] = fname.replace("daily_", "").replace(".parquet", "")
                            frames.append(sub_d)
                if frames:
                    _extract_from_df(pd.concat(frames, ignore_index=True), missing)
        except Exception as exc:
            logger.warning(f"[熔断防守均线加载] 读取 daily_*.parquet 失败: {exc}")

    return stats


def _fetch_auction_open_quotes(codes: List[str], timeout: float = 5.0) -> Dict[str, Dict[str, float]]:
    """
    09:25 集合竞价结束后，通过腾讯行情接口批量获取标的官方今开价与昨收价。
    返回 {clean_code: {"open": float, "last_close": float, "price": float}}。
    """
    clean_codes = []
    seen = set()
    for c in codes:
        cc = str(c).split(".")[0].zfill(6)
        if cc and cc not in seen:
            seen.add(cc)
            clean_codes.append(cc)
    if not clean_codes:
        return {}

    prefixed = [
        f"sh{c}" if c.startswith(("6", "9")) else f"sz{c}"
        for c in clean_codes
    ]
    quotes: Dict[str, Dict[str, float]] = {}
    try:
        import requests
        url = f"https://qt.gtimg.cn/q={','.join(prefixed)}"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
        if resp.status_code != 200:
            logger.warning(f"[09:26开盘价校准] 腾讯行情接口返回 HTTP {resp.status_code}")
            return {}
        resp.encoding = "gbk"
        for line in resp.text.strip().splitlines():
            parts = line.split("~")
            if len(parts) <= 6:
                continue
            code = str(parts[2]).strip().zfill(6)
            try:
                curr_p = float(parts[3]) if parts[3] else 0.0
                last_close = float(parts[4]) if parts[4] else 0.0
                open_p = float(parts[5]) if parts[5] else 0.0
            except (TypeError, ValueError):
                continue
            if open_p > 0:
                quotes[code] = {
                    "open": round(open_p, 2),
                    "last_close": round(last_close, 2) if last_close > 0 else 0.0,
                    "price": round(curr_p, 2) if curr_p > 0 else round(open_p, 2),
                }
    except Exception as exc:
        logger.warning(f"[09:26开盘价校准] 获取集合竞价开盘价失败: {exc}")

    missing_codes = [c for c in clean_codes if c not in quotes]
    if missing_codes:
        try:
            from src.data.hithink_provider import fetch_hithink_auction_open_quotes, is_hithink_configured

            if is_hithink_configured():
                fallback_quotes = fetch_hithink_auction_open_quotes(missing_codes, stage="final", timeout=timeout)
                if fallback_quotes:
                    quotes.update(fallback_quotes)
                    logger.info(f"[09:26开盘价校准] 已通过同花顺 API 容灾补齐 {len(fallback_quotes)}/{len(missing_codes)} 只标的开盘快照。")
        except Exception as h_exc:
            logger.warning(f"[09:26开盘价校准] 同花顺开盘快照容灾备源失败: {h_exc}")
    return quotes


def _calibrate_pending_orders_with_auction_open(
    pending_data: Dict[str, Any],
    open_quotes: Dict[str, Dict[str, float]],
    settings: Any,
) -> Dict[str, Any]:
    """
    09:26 集合竞价后开盘价校准与跳空熔断递补：
    - 相对昨收低开 <= OPEN_GAP_DOWN_SKIP_PCT (-3%) 或高开 >= OPEN_GAP_UP_SKIP_PCT (+5%) 的标的自动跳过；
    - 按申万一级行业互斥从 candidate_pool 顺延递补下一只合格候选；
    - 使用真实开盘价重算买入股数、参考价、狙击价与 -8% 止损保护线。
    """
    if not isinstance(pending_data, dict):
        return pending_data
    orders = list(pending_data.get("orders") or [])
    orig_buys = [o for o in orders if o.get("action") == "BUY"]
    candidate_pool = list(pending_data.get("candidate_pool") or [])
    if not orig_buys or not open_quotes:
        return pending_data

    from src.strategy.capital import allocate_positions
    from src.strategy.industry_filter import _industry_key

    gap_down_lim = float(getattr(settings, "OPEN_GAP_DOWN_SKIP_PCT", -0.03))
    gap_up_lim = float(getattr(settings, "OPEN_GAP_UP_SKIP_PCT", 0.05))
    stop_loss_pct = float(getattr(settings, "STOP_LOSS_THRESHOLD", -0.08))

    non_buys = [o for o in orders if o.get("action") != "BUY"]
    holds = [o for o in non_buys if o.get("action") == "HOLD"]
    used_industry_keys = {_industry_key(h.get("industry", "其他")) for h in holds}
    target_buy_slots = len(orig_buys)

    # 优先遍历原定买入标的，再按 candidate_pool 顺序尝试递补
    ordered_pool: List[Dict[str, Any]] = []
    seen_pool_codes = set()
    cand_by_code = {str(c.get("code", "")).split(".")[0].zfill(6): c for c in candidate_pool}
    for ob in orig_buys:
        cc = str(ob.get("code", "")).split(".")[0].zfill(6)
        if cc and cc not in seen_pool_codes:
            seen_pool_codes.add(cc)
            merged = dict(cand_by_code.get(cc, {}))
            merged.setdefault("code", cc)
            merged.setdefault("name", ob.get("name", cc))
            merged.setdefault("industry", ob.get("industry", "其他"))
            merged.setdefault("price", float(ob.get("order_price", 0.0)))
            merged.setdefault("score", 0.0)
            merged.setdefault("take_profit", ob.get("take_profit"))
            merged.setdefault("rr_ratio", ob.get("rr_ratio"))
            merged.setdefault("bias_ma5_pct", ob.get("bias_ma5_pct"))
            merged.setdefault("strategy_tags", ob.get("strategy_tags", ""))
            merged.setdefault("chip_warning", ob.get("chip_warning", ""))
            ordered_pool.append(merged)
    for c in candidate_pool:
        cc = str(c.get("code", "")).split(".")[0].zfill(6)
        if cc and cc not in seen_pool_codes:
            seen_pool_codes.add(cc)
            ordered_pool.append(dict(c))

    accepted: List[Dict[str, Any]] = []
    notes: List[str] = []
    skipped_any = False

    for cand in ordered_pool:
        if len(accepted) >= target_buy_slots:
            break
        cc = str(cand.get("code", "")).split(".")[0].zfill(6)
        cname = str(cand.get("name", cc))
        ind_key = _industry_key(cand.get("industry", "其他"))
        if ind_key in used_industry_keys:
            continue

        q = open_quotes.get(cc)
        prev_close = float((q or {}).get("last_close") or cand.get("price") or 0.0)
        open_p = float((q or {}).get("open") or 0.0)

        if open_p > 0 and prev_close > 0:
            gap_pct = (open_p - prev_close) / prev_close
            if gap_pct <= gap_down_lim:
                notes.append(
                    f"跳过 `{cc}` {cname}：集合竞价大幅低开 {gap_pct*100:+.2f}% (今开 ¥{open_p:.2f} vs 昨收 ¥{prev_close:.2f}，触发 ≤{gap_down_lim*100:.0f}% 熔断)"
                )
                skipped_any = True
                continue
            if gap_pct >= gap_up_lim:
                notes.append(
                    f"跳过 `{cc}` {cname}：集合竞价大幅高开 {gap_pct*100:+.2f}% (今开 ¥{open_p:.2f} vs 昨收 ¥{prev_close:.2f}，触发 ≥+{gap_up_lim*100:.0f}% 防追高)"
                )
                skipped_any = True
                continue
            cal_cand = dict(cand)
            cal_cand["price"] = round(open_p, 2)
            cal_cand["prev_close"] = round(prev_close, 2)
            cal_cand["open_gap_pct"] = round(gap_pct * 100.0, 2)
            cal_cand["open_calibrated"] = True
            cal_cand["stop_loss"] = round(open_p * (1.0 + stop_loss_pct), 2)
            cal_cand["ideal_buy"] = round(open_p, 2)
            if cand.get("take_profit") and prev_close > 0:
                tp_ratio = float(cand["take_profit"]) / prev_close
                cal_cand["take_profit"] = round(open_p * tp_ratio, 2)
            accepted.append(cal_cand)
            used_industry_keys.add(ind_key)
        else:
            cal_cand = dict(cand)
            cal_cand["open_calibrated"] = False
            cal_cand["open_gap_pct"] = None
            accepted.append(cal_cand)
            used_industry_keys.add(ind_key)

    if skipped_any and accepted:
        orig_codes = {str(o.get("code", "")).split(".")[0].zfill(6) for o in orig_buys}
        new_picks = [f"`{c['code']}` {c['name']}({c.get('industry', '')}，今开 ¥{c['price']:.2f})" for c in accepted if c["code"] not in orig_codes]
        if new_picks:
            notes.append("按申万跨行业互斥顺延递补: " + "、".join(new_picks))
    elif skipped_any and not accepted:
        notes.append("候选池均未通过集合竞价跳空校验，本周暂停新开仓，保留现金防守。")

    budget_cash = float(pending_data.get("budget_cash") or 0.0)
    if budget_cash <= 0:
        budget_cash = sum(float(o.get("order_price", 0.0)) * int(o.get("target_shares", 0)) for o in orig_buys)
        if budget_cash <= 0:
            budget_cash = float(getattr(settings, "TOTAL_CAPITAL", 50000.0))

    alloc = allocate_positions(
        total_cash=budget_cash,
        target_count=max(1, len(accepted)),
        candidates=accepted,
    ) if accepted else {
        "orders": [],
        "remaining_cash": budget_cash,
        "is_fee_warning": False,
        "min_commission_penalty_warning": False,
    }

    today_str = str(pending_data.get("date") or datetime.date.today().strftime("%Y-%m-%d"))
    ev_status = pending_data.get("evidence_status", "AVAILABLE")
    acc_lookup = {str(c.get("code")): c for c in accepted}
    new_buy_orders = []
    for ao in alloc.get("orders", []):
        p_code = str(ao["code"])
        src_p = acc_lookup.get(p_code, {})
        p_price = float(ao["price"])
        new_buy_orders.append({
            "order_id": f"ORD_{today_str}_{p_code}_BUY",
            "date": today_str,
            "code": p_code,
            "name": ao["name"],
            "industry": ao["industry"],
            "action": "BUY",
            "target_shares": int(ao["shares"]),
            "order_price": p_price,
            "prev_close": src_p.get("prev_close"),
            "open_calibrated": bool(src_p.get("open_calibrated", False)),
            "open_gap_pct": src_p.get("open_gap_pct"),
            "stop_loss_price": float(src_p.get("stop_loss") or ao["stop_loss_price"]),
            "ideal_buy": src_p.get("ideal_buy", p_price),
            "take_profit": src_p.get("take_profit"),
            "rr_ratio": src_p.get("rr_ratio"),
            "bias_ma5_pct": src_p.get("bias_ma5_pct"),
            "strategy_tags": src_p.get("strategy_tags", ""),
            "chip_warning": src_p.get("chip_warning", ""),
            "evidence_status": ev_status,
            "reason": f"周频多因子截面选股 (Score: {src_p.get('score', 0.0)})",
            "status": "PENDING",
            "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    updated = dict(pending_data)
    updated["orders"] = non_buys + new_buy_orders
    updated["is_fee_warning"] = bool(alloc.get("is_fee_warning", False))
    updated["min_commission_penalty_warning"] = bool(alloc.get("min_commission_penalty_warning", False))
    updated["calibration_notes"] = notes
    updated["open_calibrated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return updated


def _resolve_portfolio_file(settings: Any, attr_name: str, filename: str) -> str:
    """解析账本目录下状态文件路径：兼容测试仅覆写 PORTFOLIO_DIR 或显式覆写具体文件属性两种场景。"""
    default_dir = os.path.join(settings.PROJECT_ROOT, "storage", "portfolio")
    default_path = os.path.join(default_dir, filename)
    cfg_path = getattr(settings, attr_name, default_path)
    if cfg_path == default_path and settings.PORTFOLIO_DIR != default_dir:
        return os.path.join(settings.PORTFOLIO_DIR, filename)
    return cfg_path


class QuantDaemon:
    """
    AIStock 自动化后台守护调度系统 (v5 标准时序)
    - 15:05: 盘后通达信数据直连落盘 (L1 收盘日线与成交量)
    - 17:30: 双源交叉校验对账 (AkShare 与通达信比对，容差 <= 0.2%)
    - 18:00: 大盘系统性熔断确立 (创业板综指 399102.SZ 20MA)
    - 周末 20:00: 模型增量重训 (8 线程 LightGBM + 财务特征)
    - 周一 09:12: 截面预测与双票决策 (排他去重与缓冲带，写入 pending_orders.json)
    - 周一 09:15: 飞书推送周调仓卡片 (场景 1)
    - 盘中 09:30-11:30, 13:00-14:57 (60秒): 盘中风控轮询 (场景 2 / 场景 3)
    - 次日 09:15: T+1 违约强平与熔断执行卡片 (场景 3 / 场景 4)
    """
    def __init__(self):
        self.scheduler = BackgroundScheduler()
        self.settings = get_settings()
        self.tracker = task_tracker
        self._last_alert_logged = {}  # 记录最近告警时点，防 60 秒重复刷屏
        self._last_heartbeat_ts = 0.0  # 记录最近盘中巡检心跳飞书推送时点

    def start(self):
        logger.info("启动 AIStock 后台守护调度进程 (v5 标准时序)...")
        recovered = self.tracker.recover_stale_running_tasks()
        if recovered > 0:
            logger.warning(f"[守护进程启动自愈] 已自动重置 {recovered} 条重启前滞留的 RUNNING 僵死任务状态。")
        # 1. 交易日 15:05 盘后通达信数据直连落盘
        self.scheduler.add_job(self.job_tdx_sync_quotes, 'cron', hour=15, minute=5, day_of_week='mon-fri', id='tdx_sync_quotes', kwargs={'only_trading_day': True, 'claim_slot': True})
        # 2. 交易日 17:30 双源交叉校验对账
        self.scheduler.add_job(self.job_sync_data, 'cron', hour=17, minute=30, day_of_week='mon-fri', id='sync_data', kwargs={'only_trading_day': True, 'claim_slot': True})
        # 3. 交易日 18:02 大盘熔断信号确立 (错开整点 18:00 飞书公共网关洪峰)
        self.scheduler.add_job(self.job_circuit_breaker_check, 'cron', hour=18, minute=2, day_of_week='mon-fri', id='circuit_breaker_check', kwargs={'only_trading_day': True, 'claim_slot': True})
        # 4. 周末 20:00 模型增量重训
        self.scheduler.add_job(self.job_weekend_retrain, 'cron', day_of_week='sun', hour=20, minute=0, id='weekend_retrain', kwargs={'claim_slot': True})
        # 5. 周一/本周首交易日 09:12 截面预测与双票决策 (周二~周五若存在周中补位计划则仅补空槽位)
        self.scheduler.add_job(self.job_weekly_decision, 'cron', day_of_week='mon-fri', hour=9, minute=12, id='weekly_decision', kwargs={'only_trading_day': True, 'claim_slot': True})
        # 6. 周一/本周首交易日 09:26 集合竞价开盘价校准 + 跳空熔断递补 + 飞书推送 (周二~周五按需补位推送)
        self.scheduler.add_job(self.job_weekly_rebalance, 'cron', day_of_week='mon-fri', hour=9, minute=26, id='weekly_rebalance', kwargs={'only_trading_day': True, 'claim_slot': True})
        # 7. 交易日盘中 60 秒轮询风控 (09:30-11:30, 13:00-14:57)
        self.scheduler.add_job(self.job_intraday_monitor, 'interval', seconds=60, id='intraday_monitor')
        # 8. 次日 09:15 T+1 违约强平与熔断指令
        self.scheduler.add_job(self.job_next_day_auction, 'cron', day_of_week='mon-fri', hour=9, minute=15, id='next_day_auction', kwargs={'only_trading_day': True, 'claim_slot': True})
        # 9. 每周日 20:05 投资复盘周报 (紧随 20:00 模型哨兵评估)
        self.scheduler.add_job(self.job_weekly_report, 'cron', day_of_week='sun', hour=20, minute=5, id='weekly_report', kwargs={'claim_slot': True})
        # 10. 月末/年末最后交易日 18:08 收盘总结简报 (月报 / 年报)
        self.scheduler.add_job(self.job_periodic_close_reports, 'cron', day_of_week='mon-fri', hour=18, minute=8, id='periodic_close_reports', kwargs={'only_trading_day': True, 'claim_slot': True})
        
        self.scheduler.start()

    def execute_task(
        self,
        task_id: str,
        task_name: str,
        schedule_desc: str,
        func,
        *args,
        send_feishu_on_success: bool = True,
        claim_slot: bool = False,
        **kwargs
    ) -> Any:
        """统一任务执行包装器：自动热重载配置、可选幂等认领、计时、持久化状态、日志留痕与飞书完成/异常通知"""
        self.settings.reload_from_env()
        if claim_slot:
            from src.storage.db import try_claim_job
            occurrence = _get_claim_occurrence(task_id)
            if not try_claim_job(self.settings.DB_FILE, occurrence=occurrence, workload=task_id):
                logger.info(f"[{task_name}] 本周期 ({task_id} @ {occurrence}) 已被其他实例认领，幂等跳过。")
                return f"周期任务已认领跳过 ({occurrence})", None
        start_time = time.time()
        self.tracker.record_task_start(task_id, task_name, schedule_desc)
        try:
            res = func(*args, **kwargs)
            duration = round(time.time() - start_time, 2)

            metrics = None
            if isinstance(res, tuple) and len(res) == 2:
                summary, metrics = res
            elif isinstance(res, str):
                summary = res
            elif isinstance(res, dict):
                summary = res.get("summary", str(res))
                metrics = res.get("metrics")
            else:
                summary = f"{task_name} 执行成功"

            self.tracker.record_task_success(task_id, duration, str(summary))
            logger.info(f"[{task_name}] 执行成功 ({duration:.2f}s): {summary}")

            if send_feishu_on_success:
                notify_task_finished(
                    task_id=task_id,
                    task_name=task_name,
                    success=True,
                    duration_sec=duration,
                    summary=str(summary),
                    metrics=metrics
                )
            return res
        except Exception as e:
            duration = round(time.time() - start_time, 2)
            err_str = str(e)
            trace_str = traceback.format_exc()
            self.tracker.record_task_failure(task_id, duration, err_str, detail_log=trace_str)
            logger.error(f"[{task_name}] 执行异常中断 ({duration:.2f}s): {err_str}\n{trace_str}")

            # 任何任务出现未捕获异常均立即下发飞书红色警报
            notify_task_finished(
                task_id=task_id,
                task_name=task_name,
                success=False,
                duration_sec=duration,
                summary=f"执行失败: {err_str}",
                error_msg=err_str,
                detail_trace=trace_str
            )
            raise

    def job_tdx_sync_quotes(self, only_trading_day: bool = False, claim_slot: bool = False):
        if only_trading_day and not market_time.is_trading_day():
            logger.info("[通达信直连拉取] 今日为非交易日（周末或法定节假日），自动跳过。")
            return "非交易日跳过", None

        def _action():
            from src.data.sync import sync_daily_market_data
            from src.notify.feishu import build_weekly_predecision_card, send_feishu_card

            today_str = datetime.date.today().strftime("%Y-%m-%d")
            db_path = self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None
            ok = sync_daily_market_data(today_str, sync_tdx=True, strict_reconcile=False)
            if ok is False:
                raise RuntimeError(f"{today_str} 15:05 盘后收盘日线同步失败")
            return f"完成 {today_str} 盘后 L1 收盘日线与财务数据入库 (17:30 执行正式双源对账)", {"交易日期": today_str, "入库格式": "Parquet"}

        return self.execute_task("tdx_sync_quotes", "通达信直连拉取 L1 收盘日线", "交易日 15:05", _action, claim_slot=claim_slot)

    def job_sync_data(self, only_trading_day: bool = False, claim_slot: bool = False):
        if only_trading_day and not market_time.is_trading_day():
            logger.info("[双源交叉对账] 今日为非交易日（周末或法定节假日），自动跳过。")
            return "非交易日跳过", None

        def _action():
            from src.data.sync import sync_daily_market_data
            from src.notify.feishu import build_weekly_predecision_card, send_feishu_card

            today_str = datetime.date.today().strftime("%Y-%m-%d")
            db_path = self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None
            ok = sync_daily_market_data(today_str, sync_tdx=True, strict_reconcile=True)
            if ok is False:
                raise RuntimeError(f"{today_str} 双源交叉对账失败或偏差超标，已物理阻断行情入库")
            return f"完成 {today_str} 双源数据交叉对账 (AkShare vs TDX/BaoStock)，偏差在 0.2% 容差内", {"交易日期": today_str, "容差标准": "<= 0.2%"}

        return self.execute_task("sync_data", "双源交叉对账与行情入库", "交易日 17:30", _action, claim_slot=claim_slot)

    @staticmethod
    def _summarize_three_indices_one_line(cb: Dict[str, Any]) -> str:
        """将三大指数 20MA 核算状态压缩为一行摘要，用于 18:00 任务完成卡片指标区。"""
        parts: List[str] = []
        for key, label in (("sh_index", "上证"), ("sz_index", "深成"), ("cyb_index", "创业板")):
            idx = cb.get(key)
            if not isinstance(idx, dict):
                continue
            c_v = idx.get("close")
            m_v = idx.get("ma20")
            if c_v is None or m_v is None:
                continue
            try:
                c_f = float(c_v)
                m_f = float(m_v)
            except (TypeError, ValueError):
                continue
            broken = bool(idx.get("is_melted")) if idx.get("is_melted") is not None else (c_f < m_f)
            op = "<" if broken else ">="
            tag = "破" if broken else "上"
            parts.append(f"{label} {c_f:.2f}{op}{m_f:.2f}({tag})")
        return " | ".join(parts)

    def job_circuit_breaker_check(self, only_trading_day: bool = False, claim_slot: bool = False):
        if only_trading_day and not market_time.is_trading_day():
            logger.info("[三大指数 20MA 熔断核算] 今日为非交易日（周末或法定节假日），自动跳过。")
            return "非交易日跳过", None

        def _action():
            from src.risk.circuit_breaker import update_circuit_breaker_status
            from src.risk.monitor import evaluate_holding_defensive_branch
            from src.storage.json_storage import read_json_safe, atomic_write_json

            cb = update_circuit_breaker_status()
            desc = cb.get("description", "三大指数 20MA 联动熔断核算完成")
            light = (cb.get("market_light") or {}).get("light", "GREEN")
            db_path = self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None
            phase_ctx = market_time.get_market_phase_context()
            cutoff_date = str(
                cb.get("date")
                or (phase_ctx.effective_daily_bar_date.strftime("%Y-%m-%d") if phase_ctx.is_partial_bar else datetime.date.today().strftime("%Y-%m-%d"))
            )

            p_data = read_json_safe(self.settings.LIVE_PORTFOLIO_FILE, {}) or {}
            positions = p_data.get("positions", {}) if isinstance(p_data, dict) else {}

            # 一次流式读取持仓近 60 日行情并计算 CMF-20，供 18:00 防守分流与盘后体检共用（避免重复读盘）
            holding_hist_df = None
            holding_chip_map: Dict[str, Dict[str, Any]] = {}
            if positions:
                try:
                    import pandas as pd
                    from src.factors.chip_flow import compute_local_chip_and_flow_for_panel
                    from src.risk.holding_health import _load_holding_history_frame

                    pos_codes = [str(c).split(".")[0].zfill(6) for c in positions.keys()]
                    loaded_df = _load_holding_history_frame(
                        self.settings.DATA_DIR,
                        pos_codes,
                        cutoff_date=cutoff_date,
                        max_dates=60,
                    )
                    if isinstance(loaded_df, pd.DataFrame) and not loaded_df.empty:
                        holding_hist_df = loaded_df
                        if all(col in loaded_df.columns for col in ("high", "low", "close", "volume")):
                            holding_chip_map = compute_local_chip_and_flow_for_panel(loaded_df, pos_codes) or {}
                except Exception as ch_exc:
                    logger.warning(f"[每日 18:00 持仓 CMF-20 预加载失败]: {ch_exc}")

            cb_indices_payload = {
                "sh_index": cb.get("sh_index"),
                "sz_index": cb.get("sz_index"),
                "cyb_index": cb.get("cyb_index"),
            }
            cb_ml_detail = cb.get("market_light") if isinstance(cb.get("market_light"), dict) else None

            defensive_actions = []
            if cb.get("freeze_buying") or light == "RED":
                ma_stats = _load_holding_ma_stats(
                    self.settings.DATA_DIR,
                    list(positions.keys()),
                    cutoff_date=cutoff_date,
                )
                changed = False
                for code, pos in positions.items():
                    clean_c = str(code).split(".")[0].zfill(6)
                    ma_info = ma_stats.get(clean_c, {})
                    curr_p = float(pos.get("current_price") or pos.get("cost_price") or ma_info.get("close", 0.0))
                    cost_p = float(pos.get("cost_price", curr_p))
                    shares = int(pos.get("total_shares", pos.get("shares", 0)))
                    ma5 = float(pos["ma5"]) if pos.get("ma5") is not None else float(ma_info.get("ma5", curr_p))
                    ma20 = float(pos["ma20"]) if pos.get("ma20") is not None else float(ma_info.get("ma20", curr_p))
                    mv = curr_p * shares
                    cmf20_val = (holding_chip_map.get(clean_c) or {}).get("cmf_20")
                    branch = evaluate_holding_defensive_branch(
                        stock_code=code,
                        close=curr_p,
                        ma5=ma5,
                        ma20=ma20,
                        holding_market_value=mv,
                        cmf20=cmf20_val,
                    )
                    branch["name"] = pos.get("stock_name", pos.get("name", code))
                    defensive_actions.append(branch)
                    if branch.get("action") == "HOLD_TIGHTEN_STOP_LOSS" and cost_p > 0:
                        tightened_p = round(cost_p * 0.96, 2)
                        prev_stop_p = float(pos.get("stop_loss_price", 0.0) or 0.0)
                        # 单调止损铁律：若已触发 A2 保本止损 (0%)，红灯 -4% 收紧绝不反向拉低止损价
                        if not pos.get("breakeven_locked"):
                            pos["tightened_stop_loss_pct"] = -0.04
                        pos["stop_loss_price"] = max(prev_stop_p, tightened_p)
                        changed = True
                if changed and positions:
                    atomic_write_json(self.settings.LIVE_PORTFOLIO_FILE, p_data)

                plan_file = os.path.join(self.settings.PORTFOLIO_DIR, "defensive_plan.json")
                atomic_write_json(plan_file, {
                    "date": cb.get("date", datetime.date.today().strftime("%Y-%m-%d")),
                    "index_close": float((cb.get("cyb_index") or {}).get("close") or cb.get("close") or 0.0),
                    "index_ma20": float((cb.get("cyb_index") or {}).get("ma20") or cb.get("ma20") or 0.0),
                    "indices": cb_indices_payload,
                    "market_light": cb_ml_detail,
                    "actions": defensive_actions,
                })

            # 每日 18:02 实盘净值快照落库至 daily_nav（供日报/周报/月报/年报真实计算区间收益与回撤）
            account_summary: Optional[Dict[str, Any]] = None
            try:
                if db_path and os.path.exists(os.path.dirname(db_path)):
                    from src.notify.periodic_reports import record_live_daily_nav
                    sh_idx_info = cb.get("sh_index") if isinstance(cb.get("sh_index"), dict) else {}
                    bench_chg = sh_idx_info.get("change_pct")
                    account_summary = record_live_daily_nav(
                        db_path=db_path,
                        trade_date=cutoff_date,
                        live_portfolio=p_data,
                        benchmark_return=bench_chg,
                        account_type="LIVE",
                    )
            except Exception as nav_exc:
                logger.warning(f"[每日 18:02 实盘净值落库异常]: {nav_exc}")

            # 每日 18:00 持仓盘后健康体检（无论红黄绿灯，只要有持仓即体检：24h公告排雷 + 破MA20&CMF20<-0.05共振）
            # 同时只读刷新独立观察池现价与舆情备注，并完整落盘 intelligence_audit.json（观察池绝不进入 eod_exit_plan.json）
            eod_high_risk_exits = []
            eod_health_items: List[Dict[str, Any]] = []
            eod_evidence_warning = ""
            wl_latest_for_card: Dict[str, Any] = {}
            pending_wl_alert: Optional[Tuple[Dict[str, Any], List[str], Dict[str, Any]]] = None
            try:
                from src.execution.watchlist import load_watchlist, refresh_watchlist_prices, update_watchlist_risk_notes
                from src.risk.intelligence_audit import record_intelligence_audit_run
                from src.risk.intelligence_client import fetch_stock_intelligence_bundle
                from src.risk.sentiment import apply_risk_override

                wl_data = load_watchlist(self.settings)
                wl_items = wl_data.get("items") or {}
                wl_latest_for_card = wl_items
            except Exception as wexc:
                logger.warning(f"[每日 18:00 观察池加载失败]: {wexc}")
                wl_items = {}

            if positions or wl_items:
                try:
                    from src.risk.holding_health import evaluate_holdings_eod_health

                    targets = []
                    stock_roles: Dict[str, str] = {}
                    seen_target_codes = set()
                    for c, pos in positions.items():
                        cc = str(c).split(".")[0].zfill(6)
                        if cc and cc not in seen_target_codes:
                            seen_target_codes.add(cc)
                            targets.append({"code": cc, "name": pos.get("stock_name", pos.get("name", cc))})
                            stock_roles[cc] = "实盘"
                    for c, w_it in wl_items.items():
                        cc = str(c).split(".")[0].zfill(6)
                        if cc and cc not in seen_target_codes and len(targets) < 17:
                            seen_target_codes.add(cc)
                            targets.append({"code": cc, "name": w_it.get("name", cc)})
                            stock_roles[cc] = "观察"

                    try:
                        news_ev = fetch_stock_intelligence_bundle(targets, timeout=4.0)
                    except Exception as nexc:
                        news_ev = {"status": "FETCH_FAILED", "items": [], "errors": [str(nexc)]}

                    # 1. 实盘盘后体检与强平计划（严格隔离，绝不混入观察池）
                    if positions:
                        health_res = evaluate_holdings_eod_health(
                            positions,
                            data_dir=self.settings.DATA_DIR,
                            date_str=cutoff_date,
                            market_light=light,
                            news_evidence=news_ev,
                            db_path=db_path,
                            history_df=holding_hist_df,
                        )
                        eod_high_risk_exits = health_res.get("high_risk_exits") or []
                        eod_health_items = health_res.get("items") or []
                        eod_evidence_warning = str(health_res.get("evidence_warning", "") or "")
                        eod_health_file = os.path.join(self.settings.PORTFOLIO_DIR, "eod_holding_health.json")
                        atomic_write_json(eod_health_file, {
                            **health_res,
                            "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        })
                        eod_plan_file = _resolve_portfolio_file(self.settings, "EOD_EXIT_PLAN_FILE", "eod_exit_plan.json")
                        atomic_write_json(eod_plan_file, {
                            "date": cutoff_date,
                            "market_light": light,
                            "exits": eod_high_risk_exits,
                            "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        })

                    # 2. 全量舆情透明审计落盘（覆盖实盘 + 观察池；db_path=None 避免与上方实盘体检重复触发 SQLite SimHash 去重抑制）
                    audit_override = apply_risk_override(
                        candidates=targets,
                        news_evidence=news_ev,
                        db_path=None,
                    )
                    try:
                        record_intelligence_audit_run(
                            run_type="EOD_HEALTH",
                            target_stocks=targets,
                            news_evidence=news_ev,
                            override_res=audit_override,
                            stock_roles=stock_roles,
                            settings=self.settings,
                        )
                    except Exception as aexc:
                        logger.warning(f"[每日 18:00 舆情审计落盘失败]: {aexc}")

                    # 3. 观察池只读刷新（现价 + 舆情标签 + A~D 评级持久化，A 级飞书提醒延后至日报主卡之后推送）
                    if wl_items:
                        try:
                            risk_by_code = {
                                str(r.get("code", "")).split(".")[0].zfill(6): r
                                for r in (audit_override.get("candidates") or [])
                                if isinstance(r, dict) and r.get("code")
                            }
                            update_watchlist_risk_notes(risk_by_code, settings=self.settings)
                            refresh_watchlist_prices(settings=self.settings, timeout=4.0)

                            from src.execution.watchlist import update_watchlist_ratings
                            from src.risk.watchlist_advisor import evaluate_watchlist_ratings
                            from src.notify.feishu import build_watchlist_opportunity_card

                            wl_latest = load_watchlist(self.settings).get("items") or {}
                            wl_eval = evaluate_watchlist_ratings(
                                watchlist_items=wl_latest,
                                cb_status=cb,
                                risk_by_code=risk_by_code,
                                settings=self.settings,
                                today_str=cutoff_date,
                            )
                            wl_ratings = wl_eval.get("ratings") or {}
                            update_watchlist_ratings(
                                wl_ratings,
                                alerted_codes=set(),
                                alert_date=None,
                                settings=self.settings,
                            )
                            wl_latest_for_card = load_watchlist(self.settings).get("items") or wl_latest
                            promoted = wl_eval.get("promoted_to_a") or []
                            if promoted and bool(getattr(self.settings, "WATCHLIST_ALERT_ENABLED", True)):
                                a_codes = sorted(str(p.get("code", "")) for p in promoted if p.get("code"))
                                opp_card = build_watchlist_opportunity_card(
                                    date_str=cutoff_date,
                                    market_light=light,
                                    promoted_items=promoted,
                                )
                                pending_wl_alert = (opp_card, a_codes, wl_ratings)
                        except Exception as w_upd_exc:
                            logger.warning(f"[每日 18:00 观察池只读更新/评级异常]: {w_upd_exc}")
                except Exception as hexc:
                    logger.error(f"[每日 18:00 持仓盘后体检异常]: {hexc}")

            # 每日 18:00 维护大盘灯态历史并评估次日周中空槽位补建仓计划 (Option A 防一日游)
            fillin_summary = "未启用"
            try:
                from src.risk.cooldown_lock import check_account_stoploss_guard
                from src.risk.midweek_fillin import evaluate_midweek_fillin_trigger, update_market_light_history

                ml_dict = cb.get("market_light") if isinstance(cb.get("market_light"), dict) else {}
                ml_score = float(ml_dict["score"]) if ml_dict.get("score") is not None else (
                    20.0 if light == "RED" else (50.0 if light == "YELLOW" else 70.0)
                )
                hist_file = _resolve_portfolio_file(self.settings, "MARKET_LIGHT_HISTORY_FILE", "market_light_history.json")
                light_history = update_market_light_history(
                    date_str=cutoff_date,
                    light=light,
                    score=ml_score,
                    history_file=hist_file,
                )
                cooldown_lock_file = _resolve_portfolio_file(self.settings, "COOLDOWN_LOCKS_FILE", "cooldown_locks.json")
                acc_guard = check_account_stoploss_guard(as_of_date=cutoff_date, lock_file=cooldown_lock_file)
                fillin_plan = evaluate_midweek_fillin_trigger(
                    signal_date=cutoff_date,
                    cb_status=cb,
                    positions=positions,
                    cash=float(p_data.get("cash", self.settings.TOTAL_CAPITAL)),
                    light_history=light_history,
                    account_guard=acc_guard,
                )
                fillin_plan_file = _resolve_portfolio_file(self.settings, "MIDWEEK_FILLIN_PLAN_FILE", "midweek_fillin_plan.json")
                atomic_write_json(fillin_plan_file, {
                    **fillin_plan,
                    "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                fillin_summary = (
                    f"已就绪 (目标 {fillin_plan['target_trade_date']}, 补 {fillin_plan['open_slots']} 槽)"
                    if fillin_plan.get("trigger_ready")
                    else str(fillin_plan.get("reason", "不触发"))
                )
            except Exception as fexc:
                logger.warning(f"[每日 18:00 周中补位计划评估异常]: {fexc}")
                fillin_summary = f"评估异常: {fexc}"

            # 每日 18:02 自动流式回填 signal_outcomes 中未满 T+10 的主策略推荐信号收益与 MAE（低内存 < 5MB）
            outcome_summary = "无待回填信号"
            try:
                if os.path.exists(self.settings.DB_FILE):
                    from src.execution.outcome_eval import evaluate_pending_signals_from_parquet
                    eval_res = evaluate_pending_signals_from_parquet(
                        data_dir=self.settings.DATA_DIR,
                        db_path=self.settings.DB_FILE,
                        entry_anchor="same_open",
                    )
                    eval_cnt = int(eval_res.get("evaluated_count", 0) or 0)
                    t5_cnt = int(eval_res.get("t5_sample_count", 0) or 0)
                    if t5_cnt > 0:
                        outcome_summary = f"更新 {eval_cnt} 条 (T+5胜率 {float(eval_res.get('win_rate_t5', 0.0)):.1f}%)"
                    elif eval_cnt > 0:
                        outcome_summary = f"更新 {eval_cnt} 条 (待满5日)"
            except Exception as oexc:
                logger.warning(f"[每日 18:02 信号归因自动回填异常]: {oexc}")
                outcome_summary = f"回填异常: {oexc}"

            # 统一推送增强版每日收市日报（即使空仓也汇报总资产/大盘灯态/观察池/周中补位/归因）
            try:
                from src.notify.feishu import build_eod_holding_health_card, send_feishu_card

                health_card = build_eod_holding_health_card(
                    date_str=cutoff_date,
                    market_light=light,
                    items=eod_health_items,
                    evidence_warning=eod_evidence_warning,
                    indices=cb_indices_payload,
                    market_light_detail=cb_ml_detail,
                    account_summary=account_summary,
                    watchlist_items=wl_latest_for_card,
                    outcome_summary=outcome_summary,
                    fillin_summary=fillin_summary,
                )
                _dispatch_feishu_card(
                    send_feishu_card,
                    health_card,
                    event_key=f"eod_holding_health_{cutoff_date}",
                    priority="critical" if eod_high_risk_exits else "normal",
                    db_path=db_path,
                )
            except Exception as hsend_exc:
                logger.error(f"[每日 18:00 持仓盘后体检飞书推送失败]: {hsend_exc}")

            # 若有观察池晋升 A 级标的，在日报主卡之后单独推送机会提醒，并在成功送达后回写 last_alerted_date
            if pending_wl_alert is not None:
                opp_card, a_codes, wl_ratings = pending_wl_alert
                try:
                    from src.execution.watchlist import update_watchlist_ratings
                    from src.notify.feishu import send_feishu_card

                    sent_ok = _dispatch_feishu_card(
                        send_feishu_card,
                        opp_card,
                        event_key=f"watchlist_grade_a_{cutoff_date}_{'_'.join(a_codes)}",
                        priority="normal",
                        db_path=db_path,
                    )
                    if sent_ok:
                        update_watchlist_ratings(
                            wl_ratings,
                            alerted_codes=set(a_codes),
                            alert_date=cutoff_date,
                            settings=self.settings,
                        )
                except Exception as wsend_exc:
                    logger.error(f"[每日 18:00 观察池机会飞书推送失败]: {wsend_exc}")

            three_idx_line = self._summarize_three_indices_one_line(cb)
            metrics = {
                "核算基准日": cb.get("date", "最新"),
                "熔断状态": cb.get("status", "NORMAL"),
                "市场灯态": light,
                "总仓位上限": (
                    f"新买 0% / 存量防守 {cb.get('max_position_limit', 0.5)*100:.0f}%"
                    if cb.get("freeze_buying")
                    else f"{cb.get('max_position_limit', 1.0)*100:.0f}%"
                ),
                "买入冻结": "是 (全面禁买)" if cb.get("freeze_buying") else "否 (正常配置)",
                "持仓防守动作数": len(defensive_actions),
                "盘后体检高危数": len(eod_high_risk_exits),
                "周中补位计划": fillin_summary,
                "信号归因回填": outcome_summary,
            }
            if three_idx_line:
                metrics["三大指数 20MA"] = three_idx_line
            return desc, metrics

        return self.execute_task("circuit_breaker_check", "三大指数 20MA 联动熔断核算", "交易日 18:02", _action, claim_slot=claim_slot)

    def job_weekend_retrain(self, claim_slot: bool = False, force_retrain: bool = False):
        def _action():
            from src.storage.json_storage import read_json_safe, atomic_write_json

            total_ram_mb = get_system_total_ram_mb()
            retrain_enabled = bool(getattr(self.settings, "WEEKEND_RETRAIN_ENABLED", True))
            skip_retrain = (not force_retrain) and (
                (not retrain_enabled) or (total_ram_mb > 0.0 and total_ram_mb < MIN_RETRAIN_RAM_MB)
            )

            m_sum: Dict[str, Any] = {}
            if skip_retrain:
                logger.warning(
                    f"[周末模型增量重训] 跳过本地重训 (总物理内存 {total_ram_mb:.0f} MB < {MIN_RETRAIN_RAM_MB:.0f} MB 或开关关闭)，保留已有 5 年模型底座以防 OOM。"
                )
            else:
                from scripts.train_model import train_pipeline
                model = train_pipeline(force_low_ram=True) if force_retrain else train_pipeline()
                m_sum = getattr(model, "summary", {}) if model is not None else {}

            llm_audits = {}
            if getattr(self.settings, "LLM_RISK_AUDIT_ENABLED", False) and getattr(self.settings, "LLM_API_KEY", "").strip():
                p_data = read_json_safe(self.settings.LIVE_PORTFOLIO_FILE, {}) or {}
                positions = p_data.get("positions", {}) if isinstance(p_data, dict) else {}
                if positions:
                    try:
                        from src.risk.intelligence_client import fetch_stock_intelligence_bundle
                        from src.services.llm_gateway import audit_risk_announcements
                        targets = [{"code": c, "name": pos.get("name", pos.get("stock_name", c))} for c, pos in positions.items()]
                        ev = fetch_stock_intelligence_bundle(targets, timeout=5.0)
                        items_by_code = {}
                        for it in ev.get("items", []):
                            c = str(it.get("code", "")).split(".")[0].zfill(6)
                            if c:
                                items_by_code.setdefault(c, []).append(it)
                        for t in targets:
                            c = str(t["code"]).split(".")[0].zfill(6)
                            if items_by_code.get(c):
                                llm_audits[c] = audit_risk_announcements(c, t["name"], items_by_code[c])
                        if llm_audits:
                            atomic_write_json(os.path.join(self.settings.PORTFOLIO_DIR, "llm_risk_audit.json"), llm_audits)
                            try:
                                from src.risk.intelligence_audit import record_intelligence_audit_run
                                wk_roles = {str(t["code"]).split(".")[0].zfill(6): "实盘" for t in targets}
                                record_intelligence_audit_run(
                                    run_type="WEEKEND_LLM",
                                    target_stocks=targets,
                                    news_evidence=ev,
                                    llm_audits=llm_audits,
                                    stock_roles=wk_roles,
                                    settings=self.settings,
                                )
                            except Exception as aexc:
                                logger.warning(f"[周末LLM舆情审计落盘失败]: {aexc}")
                    except Exception as exc:
                        logger.warning(f"[周末只读LLM公告审计] 降级跳过: {exc}")

            # 模型健康哨兵 (Guardian, P1)：即使低内存跳过云端重训，每周日仍以流式低内存评估近4周样本外 RankIC
            guardian_report: Dict[str, Any] = {
                "status": "skipped",
                "status_label": "⏭️ 样本不足跳过",
                "mean_rank_ic": None,
                "weekly_ics": [],
            }
            try:
                from src.models.guardian import evaluate_model_health
                from src.notify.feishu import build_model_guardian_card, send_feishu_card

                model_file = os.path.join(self.settings.MODELS_DIR, "lgb_model.txt")
                health_out = os.path.join(self.settings.PORTFOLIO_DIR, "model_health.json")
                guardian_report = evaluate_model_health(
                    data_dir=self.settings.DATA_DIR,
                    model_path=model_file,
                    output_path=health_out,
                )
                g_status = str(guardian_report.get("status", "skipped")).lower()
                if g_status in ("watch", "retired"):
                    today_str = datetime.date.today().strftime("%Y-%m-%d")
                    db_path = self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None
                    g_card = build_model_guardian_card(
                        date_str=today_str,
                        status=g_status,
                        mean_rank_ic=guardian_report.get("mean_rank_ic"),
                        weekly_ics=guardian_report.get("weekly_ics") or [],
                        advice=str(guardian_report.get("advice", "")),
                    )
                    _dispatch_feishu_card(
                        send_feishu_card,
                        g_card,
                        event_key=f"model_guardian_{today_str}_{g_status}",
                        priority="critical" if g_status == "retired" else "normal",
                        db_path=db_path,
                    )
            except Exception as gexc:
                logger.warning(f"[模型健康哨兵] 评估异常，已降级跳过: {gexc}")

            g_label = guardian_report.get("status_label", "⏭️ 样本不足跳过")
            g_ic = guardian_report.get("mean_rank_ic")
            g_ic_str = f"{float(g_ic):+.4f}" if g_ic is not None else "N/A"

            if skip_retrain:
                is_low_ram = retrain_enabled and (total_ram_mb > 0.0 and total_ram_mb < 2500.0)
                status_val = "已跳过 (低内存保护)" if is_low_ram else "已跳过 (开关关闭)"
                summary = f"周末模型增量重训已跳过 ({status_val})，模型健康哨兵: {g_label} (近4周RankIC={g_ic_str})"
                metrics = {
                    "重训状态": status_val,
                    "系统物理内存_MB": round(total_ram_mb, 1),
                    "模型产物": "storage/models/lgb_model.txt (保留现有)",
                    "模型健康状态": g_label,
                    "近4周RankIC": g_ic_str,
                    "LLM持仓排雷数": len(llm_audits),
                }
                return summary, metrics

            summary = f"LightGBM Huber Walk-Forward 增量重训完成，模型健康哨兵: {g_label} (近4周RankIC={g_ic_str})"
            metrics = {
                "重训状态": "已完成",
                "模型产物": "storage/models/lgb_model.txt",
                "目标函数": m_sum.get("objective", "huber"),
                "样本外 RankIC": m_sum.get("oos_rank_ic", 0.0),
                "模型健康状态": g_label,
                "近4周RankIC": g_ic_str,
                "特征工程": "Alpha158 + PIT通达信财务宽表",
                "LLM持仓排雷数": len(llm_audits),
            }
            return summary, metrics

        return self.execute_task("weekend_retrain", "周末模型增量重训", "每周日 20:00", _action, claim_slot=claim_slot)

    def job_weekly_report(self, claim_slot: bool = False):
        def _action():
            from src.notify.feishu import build_periodic_digest_card, send_feishu_card
            from src.notify.periodic_reports import build_period_report_data

            today_str = datetime.date.today().strftime("%Y-%m-%d")
            db_path = self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None
            report = build_period_report_data("WEEKLY", as_of_date=today_str, settings=self.settings)
            card = build_periodic_digest_card(report)
            _dispatch_feishu_card(
                send_feishu_card,
                card,
                event_key=f"weekly_digest_{report['period_label']}",
                cooldown_sec=86400 * 3,
                priority="normal",
                db_path=db_path,
            )
            nav = report.get("nav") or {}
            ret = nav.get("period_return_pct")
            ret_txt = f"{float(ret):+.2f}%" if ret is not None else "待积累净值"
            summary = f"每周复盘周报 ({report['period_label']}) 已推送飞书 | 资产 ¥{float(nav.get('end_asset', 0.0)):,.2f} | 周收益 {ret_txt}"
            return summary, {"周期": report["period_label"], "净值天数": nav.get("nav_days", 0)}

        return self.execute_task(
            "weekly_report",
            "每周投资复盘周报",
            "每周日 20:05",
            _action,
            send_feishu_on_success=False,
            claim_slot=claim_slot,
        )

    def job_periodic_close_reports(
        self,
        only_trading_day: bool = False,
        claim_slot: bool = False,
        *,
        force_monthly: bool = False,
        force_annual: bool = False,
    ):
        today_dt = datetime.date.today()
        if only_trading_day and not market_time.is_trading_day(today_dt):
            logger.info("[月末/年末收盘总结] 今日为非交易日，自动跳过。")
            return "非交易日跳过", None

        is_month_end = bool(force_monthly or market_time.is_last_trading_day_of_month(today_dt))
        is_year_end = bool(force_annual or market_time.is_last_trading_day_of_year(today_dt))
        if not is_month_end and not is_year_end:
            return "非月末/年末最后交易日，跳过", None

        def _action():
            from src.notify.feishu import build_periodic_digest_card, send_feishu_card
            from src.notify.periodic_reports import build_period_report_data

            today_str = today_dt.strftime("%Y-%m-%d")
            db_path = self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None
            sent_labels: List[str] = []

            if is_month_end:
                m_report = build_period_report_data("MONTHLY", as_of_date=today_str, settings=self.settings)
                m_card = build_periodic_digest_card(m_report)
                _dispatch_feishu_card(
                    send_feishu_card,
                    m_card,
                    event_key=f"monthly_digest_{m_report['period_label']}",
                    cooldown_sec=86400 * 7,
                    priority="normal",
                    db_path=db_path,
                )
                sent_labels.append(f"月报({m_report['period_label']})")

            if is_year_end:
                a_report = build_period_report_data("ANNUAL", as_of_date=today_str, settings=self.settings)
                a_card = build_periodic_digest_card(a_report)
                _dispatch_feishu_card(
                    send_feishu_card,
                    a_card,
                    event_key=f"annual_digest_{a_report['period_label']}",
                    cooldown_sec=86400 * 14,
                    priority="normal",
                    db_path=db_path,
                )
                sent_labels.append(f"年报({a_report['period_label']})")

            summary = f"已推送收盘总结简报: {'、'.join(sent_labels)}"
            return summary, {"推送份数": len(sent_labels), "日期": today_str}

        return self.execute_task(
            "periodic_close_reports",
            "月末/年末收盘总结简报",
            "月末/年末最后交易日 18:08",
            _action,
            send_feishu_on_success=False,
            claim_slot=claim_slot,
        )

    def job_weekly_decision(self, only_trading_day: bool = False, claim_slot: bool = False, fill_only: bool = False):
        today_dt = datetime.date.today()
        today_str_gate = today_dt.strftime("%Y-%m-%d")
        is_fill_mode = bool(fill_only)
        task_id = "midweek_fillin_decision" if is_fill_mode else "weekly_decision"
        task_name = "周中空槽位补建仓预决策" if is_fill_mode else "周频截面预测与双票决策"
        sched_desc = "周二~周五 09:12 (按需)" if is_fill_mode else "每周一 09:12"

        if only_trading_day:
            if not market_time.is_trading_day(today_dt):
                logger.info("[周频截面预测] 今日为非交易日（法定节假日休市），自动跳过推单生成。")
                return "非交易日跳过", None
            if not is_fill_mode:
                if market_time.is_first_trading_day_of_week(today_dt):
                    sched_desc = "周一/本周首交易日 09:12"
                else:
                    from src.storage.json_storage import read_json_safe
                    self.settings.reload_from_env()
                    fillin_enabled = bool(getattr(self.settings, "MIDWEEK_FILLIN_ENABLED", True))
                    fillin_plan_file = _resolve_portfolio_file(self.settings, "MIDWEEK_FILLIN_PLAN_FILE", "midweek_fillin_plan.json")
                    fillin_plan = read_json_safe(fillin_plan_file, {}) or {}
                    if (
                        fillin_enabled
                        and isinstance(fillin_plan, dict)
                        and fillin_plan.get("trigger_ready") is True
                        and str(fillin_plan.get("target_trade_date", "")) == today_str_gate
                    ):
                        is_fill_mode = True
                        task_id = "midweek_fillin_decision"
                        task_name = "周中空槽位补建仓预决策"
                        sched_desc = "周二~周五 09:12 (按需)"
                    else:
                        return "非本周首个交易日且无周中补位计划，自动跳过", None

        mode_label = "MIDWEEK_FILLIN" if is_fill_mode else "WEEKLY"
        event_prefix = "midweek_fillin_decision" if is_fill_mode else "weekly_decision"

        def _action():
            from src.storage.json_storage import read_json_safe, atomic_write_json
            from src.strategy.prediction_service import run_cross_sectional_prediction
            from src.strategy.industry_filter import select_top_candidates_with_industry_exclusion
            from src.strategy.buffer_zone import evaluate_buffer_zone_rebalancing
            from src.strategy.capital import allocate_positions
            from src.risk.market_light import evaluate_market_light
            from src.risk.sentiment import apply_risk_override
            from src.risk.intelligence_client import fetch_stock_intelligence_bundle

            from src.notify.feishu import build_weekly_predecision_card, send_feishu_card

            today_str = datetime.date.today().strftime("%Y-%m-%d")
            db_path = self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None

            # 1. 强前置检验：MarketLight 双维灯态与系统性熔断
            idx_file = os.path.join(self.settings.STORAGE_DIR, "index_status.json")
            idx_data = read_json_safe(idx_file, {}) or {}
            if "market_light" in idx_data and isinstance(idx_data["market_light"], dict):
                market_light = idx_data["market_light"]
            elif any(k in idx_data for k in ("sh_index", "sz_index", "cyb_index", "close")):
                market_light = evaluate_market_light(idx_data)
            else:
                legacy_freeze = bool(idx_data.get("freeze_buying", False))
                legacy_limit = float(idx_data.get("max_position_limit", 1.0))
                if legacy_freeze:
                    market_light = {"light": "RED", "target_positions": 0, "max_position_limit": 0.0, "freeze_buying": True}
                elif legacy_limit < 0.9:
                    market_light = {"light": "YELLOW", "target_positions": 1, "max_position_limit": 0.5, "freeze_buying": False}
                else:
                    market_light = {"light": "GREEN", "target_positions": int(self.settings.TARGET_POSITIONS), "max_position_limit": 1.0, "freeze_buying": False}

            is_freeze_buying = bool(idx_data.get("freeze_buying", False)) or bool(market_light.get("freeze_buying", False)) or market_light.get("light") == "RED"

            live_portfolio = read_json_safe(self.settings.LIVE_PORTFOLIO_FILE, {}) or {}
            live_positions = live_portfolio.get("positions", {}) if isinstance(live_portfolio, dict) else {}
            held_codes = list(live_positions.keys())

            wl_items_dec: Dict[str, Any] = {}
            try:
                from src.execution.watchlist import load_watchlist
                wl_items_dec = load_watchlist(self.settings).get("items") or {}
            except Exception as wexc:
                logger.warning(f"[周频截面预测] 观察池加载失败: {wexc}")
            extra_codes_all = list(dict.fromkeys([str(c) for c in held_codes] + [str(c) for c in wl_items_dec.keys()]))

            # 执行多因子全市场截面预测打分（透传筹码资金流开关、在手持仓与观察池代码以保留真实排名，并兼容旧测试桩）
            include_chip_flow = bool(getattr(self.settings, "ENABLE_TOP20_CHIP_FLOW", False))
            try:
                candidates = run_cross_sectional_prediction(
                    include_chip_flow=include_chip_flow,
                    extra_codes=extra_codes_all,
                )
            except TypeError:
                try:
                    candidates = run_cross_sectional_prediction(include_chip_flow=include_chip_flow)
                except TypeError:
                    candidates = run_cross_sectional_prediction()

            # 筛选通过事前硬准入的标的
            admitted_candidates = [c for c in candidates if not str(c.get("status", "")).startswith("⛔")]

            if is_freeze_buying:
                pending_data = {
                    "date": today_str,
                    "mode": mode_label,
                    "fill_only": is_fill_mode,
                    "melt_status": idx_data.get("status", "FULL_MELT"),
                    "market_light": market_light.get("light", "RED"),
                    "evidence_warning": "",
                    "is_fee_warning": False,
                    "orders": []
                }
                atomic_write_json(self.settings.PENDING_ORDERS_FILE, pending_data)

                # 红灯禁买期同步登记 Top-2 影子候选供离线样本外归因（与实盘 BUY 严格隔离）
                try:
                    from src.execution.outcome_eval import record_pending_signals
                    explicit_shadows = [
                        c for c in admitted_candidates
                        if ("选入组合" in str(c.get("status", "")) or "跨行业选入" in str(c.get("status", "")))
                    ]
                    shadow_picks = (explicit_shadows or admitted_candidates)[:2]
                    if shadow_picks:
                        record_pending_signals(
                            [
                                {
                                    "signal_date": today_str,
                                    "code": c.get("code", ""),
                                    "name": c.get("name", ""),
                                    "score": c.get("score", 0.0),
                                    "rank": c.get("rank", 0),
                                    "action": "FREEZE_SHADOW",
                                    "entry_price": c.get("price", 0.0),
                                }
                                for c in shadow_picks
                            ],
                            db_path=self.settings.DB_FILE,
                        )
                except Exception as s_exc:
                    logger.warning(f"[周频截面预测] 登记熔断影子信号失败: {s_exc}")

                pre_card = build_weekly_predecision_card(
                    date_str=today_str,
                    sells=[],
                    buys=[],
                    holds=[],
                    backup_pool=[],
                    market_light=market_light.get("light", "RED"),
                    target_positions=0,
                    melt_status=str(idx_data.get("status", "FULL_MELT")),
                    is_freeze_buying=True,
                    mode=mode_label,
                )
                _dispatch_feishu_card(
                    send_feishu_card,
                    pre_card,
                    event_key=f"{event_prefix}_{today_str}",
                    db_path=db_path,
                )

                summary = "🚨【大盘系统性共振熔断生效中】三大指数全线跌破 20MA，买入端已全面物理冻结！全市场预测打分仅供离线观察，本周不发起任何新股买入建议！"
                metrics = {
                    "大盘熔断状态": f"🚨 {idx_data.get('status', 'FULL_MELT')} (买入全面冻结)",
                    "市场灯态": market_light.get("light", "RED"),
                    "总仓位上限": f"{int(idx_data.get('max_position_limit', 0.5)*100)}%",
                    "通过准入股票数": len(admitted_candidates),
                    "买入建议标的数": "0 只 (全面禁买)",
                    "is_fee_warning": False,
                    "evidence_warning": "",
                    "策略执行建议": "严禁逆势抄底！仅供观察，在手标的执行分流防守"
                }
                return summary, metrics

            # 2. 一手中文舆情公告拉取 + 可选 LLM 只读审计 + 单向负向覆盖闸口
            target_stocks = [{"code": c.get("code", ""), "name": c.get("name", "")} for c in admitted_candidates[:15]]
            for hc, hpos in live_positions.items():
                target_stocks.append({"code": hc, "name": hpos.get("name", hpos.get("stock_name", hc))})

            news_evidence: Dict[str, Any] = {"status": "EMPTY", "items": [], "errors": []}
            if target_stocks:
                try:
                    news_evidence = fetch_stock_intelligence_bundle(target_stocks, timeout=4.0)
                except Exception as exc:
                    news_evidence = {"status": "FETCH_FAILED", "items": [], "errors": [str(exc)]}

            llm_audits: Dict[str, Dict[str, Any]] = {}
            if getattr(self.settings, "LLM_RISK_AUDIT_ENABLED", False) and getattr(self.settings, "LLM_API_KEY", "").strip():
                try:
                    from src.services.llm_gateway import audit_risk_announcements
                    items_by_code: Dict[str, Any] = {}
                    for it in news_evidence.get("items", []):
                        ic = str(it.get("code", "")).split(".")[0].zfill(6)
                        if ic:
                            items_by_code.setdefault(ic, []).append(it)
                    for cand in admitted_candidates[:5]:
                        cc = str(cand.get("code", "")).split(".")[0].zfill(6)
                        if items_by_code.get(cc):
                            llm_audits[cc] = audit_risk_announcements(cc, str(cand.get("name", cc)), items_by_code[cc])
                except Exception as exc:
                    logger.warning(f"[周频只读LLM审计] 退回确定性核: {exc}")

            override_res = apply_risk_override(
                candidates=candidates,
                news_evidence=news_evidence,
                llm_audits=llm_audits,
                db_path=self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None,
            )
            candidates_safe = override_res["candidates"]
            downgraded_set = set(override_res["downgraded"])
            evidence_warning = str(override_res.get("evidence_warning", "") or "")

            # 将含舆情排雷标记的候选列表回写 ai_candidates.json，并落盘全链路审计快照
            try:
                atomic_write_json(os.path.join(self.settings.PORTFOLIO_DIR, "ai_candidates.json"), candidates_safe)
            except Exception as cexc:
                logger.warning(f"[周频截面预测] 回写带舆情标记 ai_candidates.json 失败: {cexc}")
            try:
                from src.risk.intelligence_audit import record_intelligence_audit_run
                dec_roles: Dict[str, str] = {}
                for c in admitted_candidates[:15]:
                    cc = str(c.get("code", "")).split(".")[0].zfill(6)
                    if cc:
                        dec_roles[cc] = "AI候选"
                for hc in live_positions.keys():
                    cc = str(hc).split(".")[0].zfill(6)
                    if cc:
                        dec_roles[cc] = "实盘"
                record_intelligence_audit_run(
                    run_type="MIDWEEK_FILLIN" if is_fill_mode else "WEEKLY_DECISION",
                    target_stocks=target_stocks,
                    news_evidence=news_evidence,
                    override_res=override_res,
                    llm_audits=llm_audits,
                    stock_roles=dec_roles,
                    settings=self.settings,
                )
            except Exception as aexc:
                logger.warning(f"[周频截面预测] 舆情审计落盘失败: {aexc}")

            # 观察池独立 A~D 评级更新与晋升 A 级飞书提醒（不影响实盘 2 票主线）
            if wl_items_dec:
                try:
                    from src.execution.watchlist import update_watchlist_ratings
                    from src.risk.watchlist_advisor import evaluate_watchlist_ratings
                    from src.notify.feishu import build_watchlist_opportunity_card

                    wl_risk_map = {
                        str(r.get("code", "")).split(".")[0].zfill(6): r
                        for r in candidates_safe
                        if isinstance(r, dict) and r.get("code")
                    }
                    wl_eval = evaluate_watchlist_ratings(
                        watchlist_items=wl_items_dec,
                        candidates=candidates_safe,
                        cb_status=idx_data,
                        risk_by_code=wl_risk_map,
                        settings=self.settings,
                        today_str=today_str,
                    )
                    promoted = wl_eval.get("promoted_to_a") or []
                    alerted_codes = set()
                    if promoted and bool(getattr(self.settings, "WATCHLIST_ALERT_ENABLED", True)):
                        a_codes = sorted(str(p.get("code", "")) for p in promoted if p.get("code"))
                        opp_card = build_watchlist_opportunity_card(
                            date_str=today_str,
                            market_light=str(market_light.get("light", "GREEN")),
                            promoted_items=promoted,
                        )
                        sent_ok = _dispatch_feishu_card(
                            send_feishu_card,
                            opp_card,
                            event_key=f"watchlist_grade_a_{today_str}_{'_'.join(a_codes)}",
                            priority="normal",
                            db_path=db_path,
                        )
                        if sent_ok:
                            alerted_codes = set(a_codes)
                    update_watchlist_ratings(
                        wl_eval.get("ratings") or {},
                        alerted_codes=alerted_codes,
                        alert_date=today_str if alerted_codes else None,
                        settings=self.settings,
                    )
                except Exception as w_eval_exc:
                    logger.warning(f"[周频截面预测] 观察池评级更新异常: {w_eval_exc}")

            from src.risk.cooldown_lock import check_account_stoploss_guard, get_active_cooldown_codes
            cooldown_lock_file = _resolve_portfolio_file(self.settings, "COOLDOWN_LOCKS_FILE", "cooldown_locks.json")
            active_cooldowns = get_active_cooldown_codes(as_of_date=today_str, lock_file=cooldown_lock_file)
            acc_guard = check_account_stoploss_guard(as_of_date=today_str, lock_file=cooldown_lock_file)
            account_guard_warning = str(acc_guard.get("reason", "") or "") if acc_guard.get("triggered") else ""
            cooldown_blocked_codes = []

            eligible_pool = []
            for c in candidates_safe:
                if str(c.get("status", "")).startswith("⛔") or c.get("risk_override") == "VETO_BUY":
                    continue
                clean_cc = str(c.get("code", "")).split(".")[0].zfill(6)
                if clean_cc in active_cooldowns:
                    cooldown_blocked_codes.append(clean_cc)
                    continue
                eligible_pool.append(c)

            target_n = max(1, int(market_light.get("target_positions", self.settings.TARGET_POSITIONS)))
            max_pos_limit = float(market_light.get("max_position_limit", 1.0))

            # 3. 周频动态缓冲带 & 申万行业互斥排他（周中补位模式仅补空槽位、不动老仓）
            rankings_all = {str(c.get("code")): c for c in candidates_safe}
            sell_codes = []
            hold_codes = []
            if is_fill_mode:
                hold_codes = list(live_positions.keys())
                sell_codes = []
                held_mv = sum(
                    float(pos.get("current_price") or pos.get("cost_price") or 0.0) * int(pos.get("total_shares", pos.get("shares", 0)))
                    for pos in live_positions.values()
                )
                avail_cash = max(0.0, float(live_portfolio.get("cash", self.settings.TOTAL_CAPITAL)))
                budget_cash = min(avail_cash, max(0.0, (avail_cash + held_mv) * max_pos_limit - held_mv))
                min_cash = float(getattr(self.settings, "MIDWEEK_FILLIN_MIN_CASH", 20000.0))
                open_slots = max(0, target_n - len(live_positions))
                if open_slots > 0 and budget_cash >= min_cash and not account_guard_warning:
                    slots_by_cash = min(open_slots, max(1, int(budget_cash // min_cash)))
                    held_set_codes = {str(hc) for hc in hold_codes}
                    used_inds = set()
                    for hc in hold_codes:
                        h_ind = str(live_positions[hc].get("industry") or "").strip()
                        if not h_ind or h_ind == "其他":
                            h_ind = str((rankings_all.get(str(hc)) or {}).get("industry") or "其他").strip()
                        used_inds.add(h_ind or "其他")
                    rem_pool = [c for c in eligible_pool if str(c.get("code")) not in held_set_codes]
                    selected_picks = select_top_candidates_with_industry_exclusion(
                        rem_pool, n=slots_by_cash, existing_industries=used_inds
                    )
                else:
                    selected_picks = []
            elif live_positions:
                buf_res = evaluate_buffer_zone_rebalancing(
                    current_holdings=list(live_positions.keys()),
                    market_rankings=rankings_all,
                    scored_candidates=eligible_pool,
                    max_positions=target_n,
                    risk_downgraded_codes=downgraded_set,
                )
                hold_codes = buf_res["holds"]
                sell_codes = buf_res["sells"]
                selected_picks = buf_res["buys"]
                sell_proceeds = 0.0
                for sc in sell_codes:
                    if sc in live_positions:
                        s_pos = live_positions[sc]
                        s_price = float(s_pos.get("current_price", s_pos.get("cost_price", 0.0)))
                        s_shares = int(s_pos.get("available_shares") or s_pos.get("total_shares", 0))
                        if s_price > 0 and s_shares > 0:
                            gross_amt = s_price * s_shares
                            s_comm = max(round(gross_amt * self.settings.COMMISSION_RATE, 2), self.settings.MIN_COMMISSION)
                            s_stamp = round(gross_amt * self.settings.STAMP_DUTY_RATE, 2)
                            s_transfer = round(gross_amt * self.settings.TRANSFER_FEE_RATE, 2)
                            sell_proceeds += max(0.0, gross_amt - s_comm - s_stamp - s_transfer)
                est_total_cash = float(live_portfolio.get("cash", self.settings.TOTAL_CAPITAL)) + sell_proceeds
                budget_cash = min(est_total_cash, self.settings.TOTAL_CAPITAL * max_pos_limit)
            else:
                explicit_picks = [
                    c for c in candidates_safe
                    if ("选入组合" in str(c.get("status", "")) or "跨行业选入" in str(c.get("status", "")))
                    and c.get("risk_override") != "VETO_BUY"
                    and str(c.get("code", "")).split(".")[0].zfill(6) not in active_cooldowns
                ]
                selected_picks = explicit_picks[:target_n]
                if len(selected_picks) < target_n and eligible_pool:
                    chosen_codes = {str(x.get("code")) for x in selected_picks}
                    used_inds = {str(x.get("industry", "其他")) for x in selected_picks}
                    rem = [x for x in eligible_pool if str(x.get("code")) not in chosen_codes]
                    extra = select_top_candidates_with_industry_exclusion(
                        rem, n=(target_n - len(selected_picks)), existing_industries=used_inds
                    )
                    selected_picks.extend(extra)
                budget_cash = min(self.settings.TOTAL_CAPITAL, self.settings.TOTAL_CAPITAL * max_pos_limit)

            # 账户级连亏冷却护栏 (B2 StoplossGuard)：仅暂停新开仓，绝不阻塞既有持仓的正常卖出与维持
            if account_guard_warning:
                logger.warning(f"[周频截面预测] {account_guard_warning}")
                selected_picks = []

            # 4. 5万元小资金免5分配与 Sniper 点位挂载
            orders = []
            drop_top = int(getattr(self.settings, "BUFFER_DROP_TOP", 15))
            light_label = str(market_light.get("light", "GREEN")).upper()
            for sc in sell_codes:
                pos = live_positions.get(sc, {})
                sh = int(pos.get("available_shares") or pos.get("total_shares", 0))
                if sh > 0:
                    r_info = rankings_all.get(str(sc))
                    real_ind = (r_info or {}).get("industry") or pos.get("industry", "其他")
                    if r_info:
                        r_rank = int(r_info.get("rank", 9999))
                        r_score = float(r_info.get("score", 0.0))
                        r_status = str(r_info.get("status", ""))
                        if r_status.startswith("⛔"):
                            sell_reason = f"排名第{r_rank}位(得分{r_score:.4f})，触发门禁拦截({r_status.replace('⛔ ', '')})"
                        elif r_rank > drop_top:
                            sell_reason = f"排名第{r_rank}位(得分{r_score:.4f})，跌出Top-{drop_top}缓冲带"
                        else:
                            sell_reason = f"排名第{r_rank}位(得分{r_score:.4f})，缓冲带替换或{light_label}灯限持{target_n}只"
                    else:
                        sell_reason = f"未入围Top-{drop_top}缓冲带({light_label}灯限持{target_n}只)"
                    orders.append({
                        "order_id": f"ORD_{today_str}_{sc}_SELL",
                        "date": today_str,
                        "code": sc,
                        "name": pos.get("name", pos.get("stock_name", sc)),
                        "industry": real_ind,
                        "action": "SELL",
                        "target_shares": sh,
                        "order_price": float(pos.get("current_price", 0.0)),
                        "stop_loss_price": float(pos.get("stop_loss_price", 0.0)),
                        "reason": sell_reason,
                        "status": "PENDING",
                        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })

            for hc in hold_codes:
                pos = live_positions.get(hc, {})
                orders.append({
                    "order_id": f"ORD_{today_str}_{hc}_HOLD",
                    "date": today_str,
                    "code": hc,
                    "name": pos.get("name", pos.get("stock_name", hc)),
                    "industry": pos.get("industry", "其他"),
                    "action": "HOLD",
                    "target_shares": int(pos.get("total_shares", 0)),
                    "order_price": float(pos.get("current_price", 0.0)),
                    "stop_loss_price": float(pos.get("stop_loss_price", 0.0)),
                    "reason": "缓冲带(Top-8)内维持持仓零磨损",
                    "status": "CONFIRMED",
                    "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })

            alloc = allocate_positions(
                total_cash=budget_cash,
                target_count=max(1, len(selected_picks)),
                candidates=selected_picks,
            ) if selected_picks else {
                "orders": [],
                "remaining_cash": budget_cash,
                "is_fee_warning": False,
                "min_commission_penalty_warning": False,
            }
            is_fee_warning = bool(alloc.get("is_fee_warning", False))
            min_comm_penalty = bool(alloc.get("min_commission_penalty_warning", False))

            pick_lookup = {str(p.get("code")): p for p in selected_picks}
            for ao in alloc.get("orders", []):
                p_code = ao["code"]
                src_p = pick_lookup.get(p_code, {})
                p_price = float(ao["price"])
                orders.append({
                    "order_id": f"ORD_{today_str}_{p_code}_BUY",
                    "date": today_str,
                    "code": p_code,
                    "name": ao["name"],
                    "industry": ao["industry"],
                    "action": "BUY",
                    "target_shares": int(ao["shares"]),
                    "order_price": p_price,
                    "stop_loss_price": float(src_p.get("stop_loss") or ao["stop_loss_price"]),
                    "ideal_buy": src_p.get("ideal_buy", p_price),
                    "take_profit": src_p.get("take_profit"),
                    "rr_ratio": src_p.get("rr_ratio"),
                    "bias_ma5_pct": src_p.get("bias_ma5_pct"),
                    "strategy_tags": src_p.get("strategy_tags", ""),
                    "chip_warning": src_p.get("chip_warning", ""),
                    "evidence_status": override_res["evidence_status"],
                    "reason": f"周频多因子截面选股 (Score: {src_p.get('score', 0.0)})",
                    "status": "PENDING",
                    "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })

            # 保存前 10 只通过准入且未一票否决的备选池，供 09:26 集合竞价跳空熔断顺延递补使用
            held_set_for_pool = set(hold_codes)
            backup_pool = [
                {
                    "code": str(c.get("code")),
                    "name": c.get("name", c.get("code")),
                    "industry": c.get("industry", "其他"),
                    "price": float(c.get("price", 0.0)),
                    "score": float(c.get("score", 0.0)),
                    "stop_loss": c.get("stop_loss"),
                    "ideal_buy": c.get("ideal_buy"),
                    "take_profit": c.get("take_profit"),
                    "rr_ratio": c.get("rr_ratio"),
                    "bias_ma5_pct": c.get("bias_ma5_pct"),
                    "strategy_tags": c.get("strategy_tags", ""),
                    "chip_warning": c.get("chip_warning", ""),
                }
                for c in eligible_pool
                if str(c.get("code")) not in held_set_for_pool
            ][:10]

            atomic_write_json(self.settings.PENDING_ORDERS_FILE, {
                "date": today_str,
                "mode": mode_label,
                "fill_only": is_fill_mode,
                "market_light": market_light.get("light", "GREEN"),
                "target_positions": target_n,
                "budget_cash": round(float(budget_cash), 2),
                "evidence_status": override_res["evidence_status"],
                "evidence_warning": evidence_warning,
                "account_guard_warning": account_guard_warning,
                "is_fee_warning": is_fee_warning,
                "min_commission_penalty_warning": min_comm_penalty,
                "candidate_pool": backup_pool,
                "orders": orders
            })

            pre_sells = [o for o in orders if o.get("action") == "SELL"]
            pre_buys = [o for o in orders if o.get("action") == "BUY"]
            pre_holds = [o for o in orders if o.get("action") == "HOLD"]
            pre_card = build_weekly_predecision_card(
                date_str=today_str,
                sells=pre_sells,
                buys=pre_buys,
                holds=pre_holds,
                backup_pool=backup_pool,
                market_light=market_light.get("light", "GREEN"),
                target_positions=target_n,
                is_freeze_buying=False,
                evidence_warning=evidence_warning,
                fee_warning=is_fee_warning,
                account_guard_warning=account_guard_warning,
                mode=mode_label,
            )
            _dispatch_feishu_card(
                send_feishu_card,
                pre_card,
                event_key=f"{event_prefix}_{today_str}",
                db_path=db_path,
            )

            top_desc = ", ".join([f"{c.get('code')} {c.get('name')}({c.get('industry', '申万')})" for c in selected_picks]) if selected_picks else ("账户连亏冷却暂停新开仓" if account_guard_warning else "暂无符合准入标的")
            prefix_txt = "周中空槽位补建仓" if is_fill_mode else "周频多因子打分与申万一级行业排他"
            summary = f"{prefix_txt}完成 [{market_light.get('light', 'GREEN')}灯]，最优选定标的: {top_desc}"
            metrics = {
                "市场灯态": f"{market_light.get('light', 'GREEN')} (目标 {target_n} 票)",
                "账户连亏护栏": "🛡️ 暂停新开仓" if account_guard_warning else "正常",
                "舆情证据状态": override_res["evidence_status"],
                "舆情警示": evidence_warning or "无",
                "免5费率告警": "⚠️ 存在单笔<1.5万高磨损" if is_fee_warning else ("⚠️ 存在单笔<2万免5惩罚" if min_comm_penalty else "正常"),
                "is_fee_warning": is_fee_warning,
                "evidence_warning": evidence_warning,
                "负向一票否决数": len(override_res["vetoed"]),
                "冷静期拦截数": len(cooldown_blocked_codes),
                "通过准入股票数": len(admitted_candidates),
                "首选标的 1": f"{selected_picks[0].get('code')} {selected_picks[0].get('name')} ({selected_picks[0].get('industry')})" if len(selected_picks) > 0 else "无",
                "跨行业标的 2": f"{selected_picks[1].get('code')} {selected_picks[1].get('name')} ({selected_picks[1].get('industry')})" if len(selected_picks) > 1 else "无"
            }
            return summary, metrics

        return self.execute_task(
            task_id,
            task_name,
            sched_desc,
            _action,
            send_feishu_on_success=False,
            claim_slot=claim_slot,
        )

    def job_weekly_rebalance(self, only_trading_day: bool = False, claim_slot: bool = False):
        today_dt = datetime.date.today()
        today_str_gate = today_dt.strftime("%Y-%m-%d")
        mode_label = "WEEKLY"
        task_id = "weekly_rebalance"
        task_name = "周调仓开盘校准与飞书推送"
        sched_desc = "每周一 09:26"

        if only_trading_day:
            if not market_time.is_trading_day(today_dt):
                logger.info("[周调仓飞书推送] 今日为非交易日（法定节假日休市），自动跳过。")
                return "非交易日跳过", None
            if market_time.is_first_trading_day_of_week(today_dt):
                sched_desc = "周一/本周首交易日 09:26"
            else:
                from src.storage.json_storage import read_json_safe
                p_check = read_json_safe(self.settings.PENDING_ORDERS_FILE, {}) or {}
                fillin_plan_file = _resolve_portfolio_file(self.settings, "MIDWEEK_FILLIN_PLAN_FILE", "midweek_fillin_plan.json")
                plan_check = read_json_safe(fillin_plan_file, {}) or {}
                has_today_fillin_pending = (
                    isinstance(p_check, dict)
                    and str(p_check.get("date", "")) == today_str_gate
                    and str(p_check.get("mode", "")).upper() == "MIDWEEK_FILLIN"
                )
                has_today_fillin_plan = (
                    isinstance(plan_check, dict)
                    and plan_check.get("trigger_ready") is True
                    and str(plan_check.get("target_trade_date", "")) == today_str_gate
                )
                if has_today_fillin_pending or has_today_fillin_plan:
                    mode_label = "MIDWEEK_FILLIN"
                    task_id = "midweek_fillin_rebalance"
                    task_name = "周中补建仓开盘校准与飞书推送"
                    sched_desc = "周二~周五 09:26 (按需)"
                else:
                    return "非本周首个交易日且无周中补位计划，自动跳过", None
        else:
            from src.storage.json_storage import read_json_safe
            p_check = read_json_safe(self.settings.PENDING_ORDERS_FILE, {}) or {}
            if isinstance(p_check, dict) and str(p_check.get("mode", "")).upper() == "MIDWEEK_FILLIN":
                mode_label = "MIDWEEK_FILLIN"
                task_id = "midweek_fillin_rebalance"
                task_name = "周中补建仓开盘校准与飞书推送"
                sched_desc = "周二~周五 09:26 (按需)"

        event_prefix = "midweek_fillin_rebalance" if mode_label == "MIDWEEK_FILLIN" else "weekly_rebalance"

        def _consume_fillin_plan(target_date: str) -> None:
            if mode_label != "MIDWEEK_FILLIN":
                return
            from src.storage.json_storage import atomic_write_json, read_json_safe
            plan_file = _resolve_portfolio_file(self.settings, "MIDWEEK_FILLIN_PLAN_FILE", "midweek_fillin_plan.json")
            plan_obj = read_json_safe(plan_file, None)
            if isinstance(plan_obj, dict) and str(plan_obj.get("target_trade_date", "")) == target_date:
                plan_obj["trigger_ready"] = False
                plan_obj["dispatched_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                atomic_write_json(plan_file, plan_obj)

        def _action():
            from src.storage.json_storage import read_json_safe
            from src.notify.feishu import build_weekly_rebalance_card, build_circuit_breaker_card, send_feishu_card
            settings = self.settings
            db_path = settings.DB_FILE if os.path.exists(os.path.dirname(settings.DB_FILE)) else None

            # 检查大盘熔断状态（freeze_buying=True 或 MarketLight RED 时触发全面禁买）
            idx_file = os.path.join(settings.STORAGE_DIR, "index_status.json")
            idx_data = read_json_safe(idx_file, {}) or {}
            ml_light = (idx_data.get("market_light") or {}).get("light")
            is_freeze_buying = bool(idx_data.get("freeze_buying", False)) or ml_light == "RED"
            from src.notify.feishu import build_weekly_predecision_card, send_feishu_card

            today_str = datetime.date.today().strftime("%Y-%m-%d")
            db_path = self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None

            if is_freeze_buying:
                cyb = idx_data.get("cyb_index", {})
                card = build_circuit_breaker_card(
                    date_str=str(idx_data.get("date") or today_str),
                    index_close=float(cyb.get("close", idx_data.get("close", 0.0))),
                    index_ma20=float(cyb.get("ma20", idx_data.get("ma20", 0.0))),
                    actions=[],
                    indices={
                        "sh_index": idx_data.get("sh_index"),
                        "sz_index": idx_data.get("sz_index"),
                        "cyb_index": idx_data.get("cyb_index"),
                    },
                    market_light=idx_data.get("market_light"),
                    exec_date_str=today_str,
                )
                _dispatch_feishu_card(
                    send_feishu_card,
                    card,
                    event_key=f"weekly_cb_{today_str}",
                    priority="critical",
                    db_path=db_path,
                )
                _consume_fillin_plan(today_str)
                return "【大盘系统性熔断防守卡片】已下发飞书群，买入端全面冻结！", {
                    "熔断状态": idx_data.get("status", "FULL_MELT"),
                    "买入动作": "全面冻结 (0 只)"
                }

            p_data = read_json_safe(settings.PENDING_ORDERS_FILE, {}) or {}
            if isinstance(p_data, dict):
                raw_orders = p_data.get("orders", [])
                buy_codes = [str(o.get("code", "")) for o in raw_orders if o.get("action") == "BUY"]
                pool_codes = [str(c.get("code", "")) for c in (p_data.get("candidate_pool") or [])]
                if buy_codes and pool_codes:
                    open_quotes = _fetch_auction_open_quotes(buy_codes + pool_codes)
                    if open_quotes:
                        from src.storage.json_storage import atomic_write_json
                        p_data = _calibrate_pending_orders_with_auction_open(p_data, open_quotes, settings)
                        atomic_write_json(settings.PENDING_ORDERS_FILE, p_data)

            orders = p_data.get("orders", []) if isinstance(p_data, dict) else (p_data if isinstance(p_data, list) else [])
            evidence_warning = str(p_data.get("evidence_warning", "") or "") if isinstance(p_data, dict) else ""
            account_guard_warning = str(p_data.get("account_guard_warning", "") or "") if isinstance(p_data, dict) else ""
            fee_warning = bool(p_data.get("is_fee_warning", False)) if isinstance(p_data, dict) else False
            card_light = p_data.get("market_light") if isinstance(p_data, dict) else None
            card_target_n = p_data.get("target_positions") if isinstance(p_data, dict) else None
            cal_notes = p_data.get("calibration_notes") if isinstance(p_data, dict) else None
            buys = [o for o in orders if o.get("action") == "BUY"]
            sells = [o for o in orders if o.get("action") == "SELL"]
            holds = [o for o in orders if o.get("action") == "HOLD"]

            # 09:26 集合竞价校准终稿买入信号落库至 signal_outcomes，供每日 18:02 自动回填归因
            if buys:
                try:
                    from src.execution.outcome_eval import record_pending_signals
                    pool_lookup = {
                        str(c.get("code", "")).split(".")[0].zfill(6): c
                        for c in (p_data.get("candidate_pool") or [] if isinstance(p_data, dict) else [])
                        if isinstance(c, dict) and c.get("code")
                    }
                    sig_action = "FILLIN_BUY" if mode_label == "MIDWEEK_FILLIN" else "BUY"
                    buy_sigs = []
                    for o in buys:
                        oc = str(o.get("code", "")).split(".")[0].zfill(6)
                        meta = pool_lookup.get(oc, {})
                        buy_sigs.append({
                            "signal_date": today_str,
                            "code": oc,
                            "name": o.get("name", meta.get("name", "")),
                            "score": o.get("score", meta.get("score", 0.0)),
                            "rank": o.get("rank", meta.get("rank", 0)),
                            "action": sig_action,
                            "entry_price": o.get("order_price", meta.get("price", 0.0)),
                        })
                    record_pending_signals(buy_sigs, db_path=settings.DB_FILE)
                except Exception as b_exc:
                    logger.warning(f"[周调仓开盘校准] 登记买入信号至 signal_outcomes 失败: {b_exc}")
            card = build_weekly_rebalance_card(
                today_str,
                sells=sells,
                buys=buys,
                holds=holds,
                evidence_warning=evidence_warning,
                fee_warning=fee_warning,
                market_light=card_light,
                target_positions=card_target_n,
                calibration_notes=cal_notes,
                account_guard_warning=account_guard_warning,
                mode=mode_label,
            )
            _dispatch_feishu_card(
                send_feishu_card,
                card,
                event_key=f"{event_prefix}_{today_str}",
                db_path=db_path,
            )
            _consume_fillin_plan(today_str)
            msg_prefix = "周中补建仓决策建议卡片" if mode_label == "MIDWEEK_FILLIN" else "周调仓决策建议卡片"
            return f"{msg_prefix}已下发飞书群 (买入 {len(buys)} 只，卖出 {len(sells)} 只，维持 {len(holds)} 只)", {
                "买入标的数": len(buys),
                "卖出标的数": len(sells),
                "维持持仓数": len(holds)
            }

        # 本身已下发标准周调仓/周中补建仓卡片，不重复下发泛型卡片
        return self.execute_task(
            task_id,
            task_name,
            sched_desc,
            _action,
            send_feishu_on_success=False,
            claim_slot=claim_slot,
        )

    def job_intraday_monitor(self, force: bool = False):
        def _action():
            # 热重载 .env 配置，确保 Web 控制台 Tab 2 保存的阈值/开关/Webhook 即时生效
            self.settings.reload_from_env()
            now = datetime.datetime.now()
            if not force and not market_time.is_trading_time(now):
                return "非交易时段，自动休眠跳过", None

            from src.risk.monitor import check_portfolio_risk_and_update
            res = check_portfolio_risk_and_update()
            positions = {}
            heartbeat_details = []
            p_data = {}
            db_path = self.settings.DB_FILE if os.path.exists(os.path.dirname(self.settings.DB_FILE)) else None

            if res.get("updated"):
                p_data = res.get("portfolio", {})
                positions = p_data.get("positions", {})
                if positions:
                    alerted_codes = {str(a.get("stock_code")).split(".")[0].zfill(6) for a in res.get("alerts", [])}
                    details = []
                    for code, pos in positions.items():
                        clean_c = str(code).split(".")[0].zfill(6)
                        c_p = float(pos.get("current_price", 0.0))
                        cost_p = float(pos.get("cost_price", 0.0))
                        tot_sh = int(pos.get("total_shares", pos.get("shares", 0)))
                        s_p = float(pos.get("stop_loss_price", round(cost_p * (1.0 + self.settings.STOP_LOSS_THRESHOLD), 2)))
                        buf = round((c_p - s_p) / c_p * 100, 2) if c_p > 0 else 0.0
                        pnl_pct = round((c_p - cost_p) / cost_p * 100, 2) if cost_p > 0 else 0.0
                        pnl_amt = round((c_p - cost_p) * tot_sh, 2)
                        name = pos.get('stock_name', pos.get('name', '标的'))
                        is_alert = clean_c in alerted_codes
                        tag = "🚨预警" if is_alert else "🟢安全"
                        details.append(f"{code} {name}(现价:¥{c_p:.2f}, 缓冲:{buf:+.2f}%, {tag})")
                        heartbeat_details.append({
                            "code": code,
                            "name": name,
                            "current_price": c_p,
                            "cost_price": cost_p,
                            "total_shares": tot_sh,
                            "stop_loss_price": s_p,
                            "buffer_pct": buf,
                            "pnl_pct": pnl_pct,
                            "pnl_amount": pnl_amt,
                            "lock_status": pos.get("lock_status", "UNLOCKED"),
                            "is_alert": is_alert,
                        })

                    if res.get("alerts"):
                        alert_names = [f"{a.get('stock_code')} {a.get('name', '')}" for a in res["alerts"]]
                        st_label = f"🚨预警激活 (触发标的: {', '.join(alert_names)})"
                    else:
                        st_label = "🟢全仓风控正常"
                    logger.info(f"[盘中60秒风控轮询] 扫描完成: 监控 {len(positions)} 只持仓 [{', '.join(details)}], 状态: {st_label}")
                else:
                    logger.info("[盘中60秒风控轮询] 扫描完成: 当前处于 100% 现金防守，持仓为 0。")

            now_ts = now.timestamp()
            if res.get("status") == "DEGRADED_STALE_QUOTE":
                if not p_data:
                    p_data = res.get("portfolio", {})
                    positions = p_data.get("positions", {})
                stale_warnings = res.get("warnings", [])
                logger.warning(f"🚨 [盘中60秒风控轮询] 行情失真降级 (DEGRADED_STALE_QUOTE)，维持 {len(positions)} 只原持仓并暂停触发自动止损: {stale_warnings}")
                stale_key = "intraday_DEGRADED_STALE_QUOTE"
                if now_ts - self._last_alert_logged.get(stale_key, 0) >= 300:
                    try:
                        from src.notify.feishu import send_feishu_card
                        keyword = getattr(self.settings, "FEISHU_KEYWORD", "AIStock")
                        warn_lines = "\n".join(f"• {w}" for w in stale_warnings) if stale_warnings else "• 实时行情报价缺失或滞后超过180秒"
                        stale_card = {
                            "msg_type": "interactive",
                            "card": {
                                "config": {"wide_screen_mode": True},
                                "header": {
                                    "title": {"tag": "plain_text", "content": f"【{keyword} | 🚨盘中行情失真降级告警】"},
                                    "template": "orange",
                                },
                                "elements": [{
                                    "tag": "div",
                                    "text": {
                                        "tag": "lark_md",
                                        "content": (
                                            f"**降级状态**: `DEGRADED_STALE_QUOTE` (行情缺失或滞后 >180s)\n"
                                            f"**持仓监控数**: {len(positions)} 只\n"
                                            f"**风控保护**: 已暂停对失真标的触发自动止损/止盈，防止误强平！\n"
                                            f"**详情**:\n{warn_lines}"
                                        ),
                                    },
                                }],
                            },
                        }
                        _dispatch_feishu_card(
                            send_feishu_card,
                            stale_card,
                            event_key=stale_key,
                            priority="critical",
                            cooldown_sec=300,
                            db_path=db_path,
                        )
                        self._last_alert_logged[stale_key] = now_ts
                    except Exception as ne:
                        logger.error(f"[下发行情失真降级告警卡片失败]: {ne}")

            if res.get("alerts"):
                from src.notify.feishu import (
                    build_stop_loss_card,
                    build_stop_loss_near_card,
                    build_trailing_profit_card,
                    send_feishu_card,
                )
                from src.risk.cooldown_lock import record_account_loss_exit, record_symbol_cooldown
                cooldown_lock_file = _resolve_portfolio_file(self.settings, "COOLDOWN_LOCKS_FILE", "cooldown_locks.json")
                for alert in res["alerts"]:
                    alert_type = alert.get("type")
                    alert_key = f"{alert.get('stock_code')}_{alert_type}_{alert.get('mode')}"
                    cooldown_window = 3600 if alert_type == "STOP_LOSS_NEAR" else 300
                    last_ts = self._last_alert_logged.get(alert_key, 0)
                    # 同类预警冷却控制（硬止损 5 分钟，黄牌逼近 1 小时 + 边沿触发防刷屏）
                    if now_ts - last_ts >= cooldown_window:
                        s_code = alert.get('stock_code', '')
                        s_name = alert.get('name', '')
                        logger.warning(f"[盘中风控警报] [{s_code} {s_name}] {alert.get('description')}")
                        try:
                            dispatch_priority = "critical"
                            if alert_type == "STOP_LOSS_NEAR":
                                dispatch_priority = "normal"
                                card = build_stop_loss_near_card(
                                    stock_code=s_code,
                                    stock_name=s_name,
                                    loss_pct=float(alert.get("loss_pct", -0.064)),
                                    current_price=float(alert.get("current_price", 0.0)),
                                    stop_loss_price=float(alert.get("stop_loss_price", 0.0)),
                                    stop_threshold_pct=float(alert.get("stop_threshold_pct", self.settings.STOP_LOSS_THRESHOLD)),
                                )
                            elif alert_type == "TRAILING_TAKE_PROFIT":
                                pos_ref = positions.get(s_code, {})
                                avail_sh = int(pos_ref.get("available_shares", pos_ref.get("total_shares", pos_ref.get("shares", 0))))
                                if avail_sh <= 0:
                                    tot_sh = int(pos_ref.get("total_shares", pos_ref.get("shares", 100)))
                                    card = build_stop_loss_card(
                                        stock_code=s_code,
                                        stock_name=f"{s_name}(T+1追踪止盈)",
                                        loss_pct=float(alert.get("max_gain_pct", 0.15)),
                                        mode="NEXT_DAY_CALL_AUCTION",
                                        shares=tot_sh,
                                    )
                                else:
                                    card = build_trailing_profit_card(
                                        stock_code=s_code,
                                        stock_name=s_name,
                                        max_gain_pct=float(alert.get("max_gain_pct", 0.15)),
                                        drawdown_pct=float(alert.get("drawdown_pct", 0.05)),
                                        shares=avail_sh
                                    )
                            else:
                                loss_pct = float(alert.get("loss_pct", -0.08))
                                shares = int(alert.get("shares_to_sell", 100))
                                is_be = bool(alert.get("is_breakeven", False))
                                card = build_stop_loss_card(
                                    stock_code=s_code,
                                    stock_name=s_name,
                                    loss_pct=loss_pct,
                                    mode=alert.get("mode", "INTRADAY_MARKET_ORDER"),
                                    shares=shares,
                                    is_breakeven=is_be,
                                )
                                if not is_be:
                                    record_symbol_cooldown(
                                        s_code,
                                        reason="INTRADAY_STOP_LOSS",
                                        trade_date=now.strftime("%Y-%m-%d"),
                                        lock_file=cooldown_lock_file,
                                    )
                                    record_account_loss_exit(
                                        s_code,
                                        reason="INTRADAY_STOP_LOSS",
                                        pnl_pct=loss_pct,
                                        trade_date=now.strftime("%Y-%m-%d"),
                                        lock_file=cooldown_lock_file,
                                    )
                            _dispatch_feishu_card(
                                send_feishu_card,
                                card,
                                event_key=alert_key,
                                priority=dispatch_priority,
                                cooldown_sec=cooldown_window,
                                db_path=db_path,
                            )
                            self._last_alert_logged[alert_key] = now_ts
                        except Exception as ne:
                            logger.error(f"[下发风控预警卡片失败]: {ne}")

            # 盘中持仓与自选观察池定时巡检心跳播报 (默认每 5 分钟，有持仓或有观察股均播报)
            wl_items: Dict[str, Any] = {}
            if not force and self.settings.INTRADAY_HEARTBEAT_ENABLED:
                try:
                    from src.execution.watchlist import load_watchlist
                    wl_items = (load_watchlist(self.settings).get("items") or {})
                except Exception as wexc:
                    logger.warning(f"[盘中定时巡检] 观察池加载失败: {wexc}")
                    wl_items = {}

            if (
                not force
                and self.settings.INTRADAY_HEARTBEAT_ENABLED
                and (heartbeat_details or wl_items)
            ):
                interval_min = max(1, int(self.settings.INTRADAY_HEARTBEAT_INTERVAL_MINUTES))
                interval_sec = interval_min * 60
                # 预留 5 秒容差防止 60 秒定时抖动跳过整点周期
                if self._last_heartbeat_ts == 0.0 or (now_ts - self._last_heartbeat_ts) >= max(55, interval_sec - 5):
                    try:
                        from src.notify.feishu import (
                            build_intraday_heartbeat_card,
                            build_watchlist_sniper_alert_card,
                            send_feishu_card,
                        )
                        from src.storage.json_storage import read_json_safe

                        if not p_data:
                            p_data = read_json_safe(self.settings.LIVE_PORTFOLIO_FILE, {}) or {}
                        idx_data = read_json_safe(os.path.join(self.settings.STORAGE_DIR, "index_status.json"), {}) or {}
                        ml_light_str = str((idx_data.get("market_light") or {}).get("light") or "") or None
                        wl_details: List[Dict[str, Any]] = []

                        if wl_items:
                            try:
                                from src.execution.watchlist import (
                                    load_watchlist,
                                    refresh_watchlist_prices,
                                    update_watchlist_intraday_states,
                                )
                                from src.risk.watchlist_advisor import evaluate_watchlist_intraday_sniper

                                wl_quotes = _fetch_auction_open_quotes(list(wl_items.keys()), timeout=4.0) or {}
                                if wl_quotes:
                                    refresh_watchlist_prices(
                                        settings=self.settings,
                                        quote_fetcher=lambda codes, timeout=4.0: wl_quotes,
                                    )
                                    wl_items = (load_watchlist(self.settings).get("items") or wl_items)

                                wl_eval = evaluate_watchlist_intraday_sniper(
                                    wl_items,
                                    wl_quotes,
                                    cb_status=idx_data,
                                    now_dt=now,
                                    price_stale=bool(res.get("status") == "DEGRADED_STALE_QUOTE"),
                                )
                                wl_details = wl_eval.get("watchlist_details") or []
                                if wl_eval.get("state_updates"):
                                    update_watchlist_intraday_states(
                                        wl_eval["state_updates"],
                                        settings=self.settings,
                                    )

                                if bool(getattr(self.settings, "WATCHLIST_ALERT_ENABLED", True)):
                                    today_tag = now.strftime("%Y-%m-%d")
                                    for trig in (wl_eval.get("trigger_alerts") or []):
                                        t_card = build_watchlist_sniper_alert_card(trig, mode="TRIGGER")
                                        _dispatch_feishu_card(
                                            send_feishu_card,
                                            t_card,
                                            event_key=f"wl_sniper_trigger_{trig['code']}_{today_tag}",
                                            priority="normal",
                                            db_path=db_path,
                                        )
                                    for inv in (wl_eval.get("invalidation_alerts") or []):
                                        i_card = build_watchlist_sniper_alert_card(inv, mode="INVALIDATE")
                                        _dispatch_feishu_card(
                                            send_feishu_card,
                                            i_card,
                                            event_key=f"wl_sniper_invalid_{inv['code']}_{today_tag}",
                                            priority="normal",
                                            db_path=db_path,
                                        )
                            except Exception as wl_err:
                                logger.warning(f"[盘中定时巡检] 观察池行情/狙击状态评估失败: {wl_err}")

                        hb_card = build_intraday_heartbeat_card(
                            timestamp_str=now.strftime("%Y-%m-%d %H:%M:%S"),
                            total_asset=float(p_data.get("total_equity", p_data.get("total_asset", p_data.get("cash", 0.0)))),
                            cash=float(p_data.get("cash", 0.0)),
                            positions_details=heartbeat_details,
                            alerts_count=len(res.get("alerts", [])),
                            interval_minutes=interval_min,
                            watchlist_details=wl_details,
                            market_light=ml_light_str,
                        )
                        _dispatch_feishu_card(send_feishu_card, hb_card)
                        self._last_heartbeat_ts = now_ts
                        logger.info(
                            f"[盘中定时巡检] 已向飞书推送巡检播报 (持仓 {len(heartbeat_details)} 只, 观察 {len(wl_details)} 只, 间隔 {interval_min} 分钟)"
                        )
                    except Exception as he:
                        logger.error(f"[盘中定时巡检飞书推送失败]: {he}")

            summary = f"监控 {len(positions)} 只持仓，触发警报: {len(res.get('alerts', []))} 条"
            return summary, {"监控标的数": len(positions)}

        return self.execute_task(
            "intraday_monitor",
            "盘中 60 秒风控轮询",
            "盘中 60 秒轮询",
            _action,
            send_feishu_on_success=force
        )

    def job_next_day_auction(self, only_trading_day: bool = False, claim_slot: bool = False):
        if only_trading_day and not market_time.is_trading_day():
            logger.info("[次日集合竞价指令] 今日为非交易日（法定节假日休市），自动跳过。")
            return "非交易日跳过", None

        def _action():
            from src.storage.json_storage import read_json_safe, atomic_write_json
            from src.notify.feishu import (
                build_stop_loss_card,
                build_circuit_breaker_card,
                build_eod_auction_exit_card,
                send_feishu_card,
            )
            from src.risk.cooldown_lock import record_account_loss_exit, record_symbol_cooldown
            settings = self.settings
            db_path = settings.DB_FILE if os.path.exists(os.path.dirname(settings.DB_FILE)) else None
            today_str = datetime.date.today().strftime("%Y-%m-%d")
            cooldown_lock_file = _resolve_portfolio_file(settings, "COOLDOWN_LOCKS_FILE", "cooldown_locks.json")
            p_data = read_json_safe(settings.LIVE_PORTFOLIO_FILE, {}) or {}
            positions = p_data.get("positions", {})
            action_count = 0
            for code, pos in positions.items():
                if int(pos.get("available_shares", 0)) == 0 and float(pos.get("current_price", 0)) <= float(pos.get("stop_loss_price", 0)):
                    cost = float(pos.get("cost_price", 1.0))
                    curr = float(pos.get("current_price", 0.0))
                    loss_pct = (curr - cost) / cost if cost > 0 else -0.08
                    card = build_stop_loss_card(
                        stock_code=code,
                        stock_name=pos.get("stock_name", pos.get("name", "标的")),
                        loss_pct=loss_pct,
                        mode="NEXT_DAY_CALL_AUCTION",
                        shares=int(pos.get("total_shares", 0))
                    )
                    _dispatch_feishu_card(
                        send_feishu_card,
                        card,
                        event_key=f"next_day_auction_{code}_{today_str}",
                        priority="critical",
                        db_path=db_path,
                    )
                    record_symbol_cooldown(
                        code,
                        reason="T1_AUCTION_STOP_LOSS",
                        trade_date=today_str,
                        lock_file=cooldown_lock_file,
                    )
                    record_account_loss_exit(
                        code,
                        reason="T1_AUCTION_STOP_LOSS",
                        pnl_pct=loss_pct,
                        trade_date=today_str,
                        lock_file=cooldown_lock_file,
                    )
                    action_count += 1

            # 场景 4：若前一日触发大盘系统性共振熔断并生成了分流防守方案，09:15 下发集合竞价防守卡片并清空防重发
            plan_file = os.path.join(settings.PORTFOLIO_DIR, "defensive_plan.json")
            plan_data = read_json_safe(plan_file, {}) or {}
            defensive_actions = plan_data.get("actions") or []
            cleared_codes_in_cb = set()
            if defensive_actions:
                plan_date = str(plan_data.get("date", today_str))
                plan_indices = plan_data.get("indices")
                plan_ml = plan_data.get("market_light")
                if not isinstance(plan_indices, dict):
                    idx_snap = read_json_safe(os.path.join(settings.STORAGE_DIR, "index_status.json"), {}) or {}
                    if str(idx_snap.get("date", "")) == plan_date:
                        plan_indices = {
                            "sh_index": idx_snap.get("sh_index"),
                            "sz_index": idx_snap.get("sz_index"),
                            "cyb_index": idx_snap.get("cyb_index"),
                        }
                        if plan_ml is None:
                            plan_ml = idx_snap.get("market_light")
                cb_card = build_circuit_breaker_card(
                    date_str=plan_date,
                    index_close=float(plan_data.get("index_close", 0.0)),
                    index_ma20=float(plan_data.get("index_ma20", 0.0)),
                    actions=defensive_actions,
                    indices=plan_indices,
                    market_light=plan_ml,
                    exec_date_str=today_str,
                )
                _dispatch_feishu_card(
                    send_feishu_card,
                    cb_card,
                    event_key=f"next_day_cb_{plan_date}",
                    priority="critical",
                    db_path=db_path,
                )
                cleared_codes_in_cb = {
                    str(a.get("code", a.get("stock_code", ""))).split(".")[0].zfill(6)
                    for a in defensive_actions
                    if a.get("action") == "AUCTION_CLEAR" and (a.get("code") or a.get("stock_code"))
                }
                action_count += len(defensive_actions)
                atomic_write_json(plan_file, {
                    "date": plan_date,
                    "index_close": float(plan_data.get("index_close", 0.0)),
                    "index_ma20": float(plan_data.get("index_ma20", 0.0)),
                    "actions": [],
                    "dispatched_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dispatched_count": len(defensive_actions),
                })

            # 场景 5：若前一日 18:00 个股盘后健康体检命中高危（24h 重大利空或破 MA20 + CMF-20 < -0.05），09:15 推送集合竞价离场提醒并清空防重发
            eod_plan_file = _resolve_portfolio_file(settings, "EOD_EXIT_PLAN_FILE", "eod_exit_plan.json")
            eod_plan_data = read_json_safe(eod_plan_file, {}) or {}
            eod_exits = eod_plan_data.get("exits") or []
            if eod_exits:
                eod_date = str(eod_plan_data.get("date", today_str))
                exits_to_send = [
                    ex for ex in eod_exits
                    if str(ex.get("code", "")).split(".")[0].zfill(6) not in cleared_codes_in_cb
                ]
                if exits_to_send:
                    eod_card = build_eod_auction_exit_card(date_str=eod_date, exits=exits_to_send)
                    _dispatch_feishu_card(
                        send_feishu_card,
                        eod_card,
                        event_key=f"next_day_eod_exit_{eod_date}",
                        priority="critical",
                        db_path=db_path,
                    )
                for ex in eod_exits:
                    if ex.get("code"):
                        ex_reason = str(ex.get("trigger_type", "EOD_HIGH_RISK_EXIT"))
                        record_symbol_cooldown(
                            str(ex["code"]),
                            reason=ex_reason,
                            trade_date=today_str,
                            lock_file=cooldown_lock_file,
                        )
                        try:
                            ex_pnl_pct_ratio = float(ex.get("pnl_pct", 0.0)) / 100.0
                        except (TypeError, ValueError):
                            ex_pnl_pct_ratio = 0.0
                        if ex_pnl_pct_ratio < 0.0:
                            record_account_loss_exit(
                                str(ex["code"]),
                                reason=ex_reason,
                                pnl_pct=ex_pnl_pct_ratio,
                                trade_date=today_str,
                                lock_file=cooldown_lock_file,
                            )
                action_count += len(exits_to_send)
                atomic_write_json(eod_plan_file, {
                    "date": eod_date,
                    "market_light": eod_plan_data.get("market_light", "GREEN"),
                    "exits": [],
                    "dispatched_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dispatched_count": len(eod_exits),
                })

            return f"次日集合竞价强平与熔断指令核验完成，已推送 {action_count} 条执行指令", {"强平/防守指令数": action_count}

        return self.execute_task("next_day_auction", "次日 09:15 集合竞价强平与熔断指令", "次日 09:15", _action, claim_slot=claim_slot)

    def loop(self):
        try:
            while True:
                time.sleep(1)
        except (KeyboardInterrupt, SystemExit):
            self.scheduler.shutdown()
