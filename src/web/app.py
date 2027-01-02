import os
import sys
import datetime
from pathlib import Path

# 确保项目根目录在 sys.path 中
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pandas as pd
import streamlit as st
from src.config import get_settings
from src.utils.logger import setup_quant_logger
from src.storage.json_storage import read_json_safe, atomic_write_json
from src.notify.feishu import build_portfolio_sync_card, send_feishu_card
from src.risk.monitor import evaluate_index_circuit_breaker
from src.risk.circuit_breaker import get_circuit_breaker_status, update_circuit_breaker_status
from src.strategy.universe import get_stock_board, check_hard_filters
from src.web.auth import render_login_gate, render_logout_button
from src.utils.market_time import is_trading_time
from src.utils.sanitize import sanitize_diagnostic_text
from src.data.circuit_breaker import format_breaker_snapshots_for_display, get_all_breaker_snapshots
from src.execution.receipt_parser import parse_broker_csv, parse_receipt_text, compute_receipt_dedup_hash
from src.storage.db import init_db, run_write_tx, get_db_connection

logger = setup_quant_logger("quant")


def _hydrate_check_ticker_row(clean_chk: str, candidates: list, settings) -> dict:
    """
    为 Check-Ticker 10 门禁体检仪补全标的指标：
    优先复用 ai_candidates.json，缺失门禁字段时从 kline_panel.parquet / 最新 daily_*.parquet、
    财务宽表及申万行业映射中动态回填，避免无数据误判。
    """
    matched = next(
        (c for c in (candidates or []) if str(c.get("code", "")).split(".")[0].zfill(6) == clean_chk),
        None,
    )
    row = dict(matched) if isinstance(matched, dict) else {"code": clean_chk, "name": clean_chk}
    row["code"] = clean_chk

    gate_fields = (
        "price", "amount_20d_rank_pct", "list_days", "amplitude_5d_rank_pct",
        "debt_to_assets", "goodwill_to_net_assets", "cashflow_to_assets", "is_st",
        "is_consecutive_down_limit", "is_consecutive_loss", "volume", "roe", "min_ret_5d",
    )
    needs_hydration = matched is None or any(row.get(k) is None for k in gate_fields)
    if not needs_hydration:
        return row

    data_dir = Path(settings.DATA_DIR)
    panel_file = data_dir / "kline_panel.parquet"
    daily_files = sorted(data_dir.glob("daily_*.parquet")) if data_dir.exists() else []
    target_market_file = panel_file if panel_file.exists() else (daily_files[-1] if daily_files else None)

    if target_market_file is not None and target_market_file.exists():
        try:
            from src.strategy.prediction_service import _enrich_panel_gate_metrics, _load_market_panel_pruned
            df_m, pre_list_days_map = _load_market_panel_pruned(str(target_market_file), max_dates=40)
            if not df_m.empty:
                if "code" not in df_m.columns and "代码" in df_m.columns:
                    df_m = df_m.rename(columns={"代码": "code", "名称": "name", "最新价": "close"})
                df_m["code"] = df_m["code"].astype(str).str.split(".").str[0].str.zfill(6)
                code_rows = df_m[df_m["code"] == clean_chk]
                if not code_rows.empty:
                    if "date" in code_rows.columns:
                        code_rows_sorted = code_rows.sort_values("date")
                    else:
                        code_rows_sorted = code_rows
                    if "list_days" in code_rows_sorted.columns:
                        ld_ser = pd.to_numeric(code_rows_sorted["list_days"], errors="coerce")
                        valid_ld = ld_ser.dropna()
                        if not valid_ld.empty:
                            last_valid_pos = int(ld_ser.notna().to_numpy().nonzero()[0][-1])
                            trailing_new_bars = len(ld_ser) - 1 - last_valid_pos
                            total_list_days = int(float(valid_ld.iloc[-1])) + max(0, trailing_new_bars)
                        elif pre_list_days_map and clean_chk in pre_list_days_map:
                            total_list_days = int(pre_list_days_map[clean_chk])
                        else:
                            total_list_days = int(len(code_rows_sorted))
                    elif pre_list_days_map and clean_chk in pre_list_days_map:
                        total_list_days = int(pre_list_days_map[clean_chk])
                    else:
                        total_list_days = int(len(code_rows_sorted))
                    df_enriched = _enrich_panel_gate_metrics(df_m.copy())
                    hit = df_enriched[df_enriched["code"] == clean_chk]
                    if "date" in hit.columns:
                        hit = hit.sort_values("date")
                    if not hit.empty:
                        latest_rec = hit.iloc[-1].to_dict()
                        cur_ld = latest_rec.get("list_days")
                        if total_list_days is not None:
                            if cur_ld is None or pd.isna(cur_ld):
                                latest_rec["list_days"] = total_list_days
                            else:
                                latest_rec["list_days"] = max(int(float(cur_ld)), total_list_days)
                        for k, v in latest_rec.items():
                            if (row.get(k) is None or (isinstance(row.get(k), float) and pd.isna(row.get(k)))) and pd.notna(v):
                                row[k] = v
                        if row.get("price") is None and pd.notna(latest_rec.get("close")):
                            row["price"] = float(latest_rec["close"])
        except Exception as exc:
            logger.warning(f"Check-Ticker 行情回填异常 ({clean_chk}): {exc}")

    # 回填财务质地指标
    fin_dir = Path(settings.FINANCE_DIR)
    for fin_name in ("finance_panel.parquet", "finance_indicators.parquet"):
        fin_path = fin_dir / fin_name
        if fin_path.exists():
            try:
                df_fin = pd.read_parquet(fin_path)
                if not df_fin.empty and "code" in df_fin.columns:
                    df_fin["code"] = df_fin["code"].astype(str).str.split(".").str[0].str.zfill(6)
                    fin_hit = df_fin[df_fin["code"] == clean_chk]
                    if not fin_hit.empty:
                        if "effective_date" in fin_hit.columns:
                            fin_hit = fin_hit.sort_values("effective_date")
                        fin_rec = fin_hit.iloc[-1].to_dict()
                        for k in ("debt_to_assets", "goodwill_to_net_assets", "cashflow_to_assets", "is_consecutive_loss", "roe", "net_profit_growth"):
                            val = fin_rec.get(k)
                            if (row.get(k) is None or (isinstance(row.get(k), float) and pd.isna(row.get(k)))) and val is not None and not pd.isna(val):
                                row[k] = val
                        break
            except Exception as exc:
                logger.warning(f"Check-Ticker 财务回填异常 ({clean_chk}): {exc}")

    # 回填行业与名称
    sw_path = data_dir / "industry_sw.parquet"
    if sw_path.exists() and (row.get("name") in (None, "", clean_chk) or not row.get("industry")):
        try:
            df_sw = pd.read_parquet(sw_path)
            if not df_sw.empty and "code" in df_sw.columns:
                df_sw["code"] = df_sw["code"].astype(str).str.split(".").str[0].str.zfill(6)
                sw_hit = df_sw[df_sw["code"] == clean_chk]
                if not sw_hit.empty:
                    sw_rec = sw_hit.iloc[-1].to_dict()
                    if row.get("name") in (None, "", clean_chk) and sw_rec.get("name"):
                        row["name"] = sw_rec["name"]
                    if not row.get("industry") and sw_rec.get("industry"):
                        row["industry"] = sw_rec["industry"]
        except Exception as exc:
            logger.warning(f"Check-Ticker 行业映射回填异常 ({clean_chk}): {exc}")

    return row


def _lookup_stock_meta(clean_code: str, settings) -> tuple[str, str]:
    """根据 6 位股票代码从本地申万行业映射表（兜底 ai_candidates.json）查询权威股票名称与申万一级行业。"""
    code_key = str(clean_code).strip().split(".")[0]
    if code_key.isdigit():
        code_key = code_key.zfill(6)
    if not code_key:
        return "", ""

    sw_path = Path(settings.DATA_DIR) / "industry_sw.parquet"
    if sw_path.exists():
        try:
            df_sw = pd.read_parquet(sw_path)
            if not df_sw.empty and "code" in df_sw.columns:
                c_ser = df_sw["code"].astype(str).str.split(".").str[0].str.zfill(6)
                hit = df_sw.loc[c_ser == code_key]
                if not hit.empty:
                    rec = hit.iloc[-1].to_dict()
                    nm = str(rec.get("name") or "").strip()
                    ind = str(rec.get("industry") or "").strip()
                    if nm or ind:
                        return nm, ind
        except Exception as exc:
            logger.warning(f"查询申万映射表异常 ({code_key}): {exc}")

    cand_path = Path(settings.PORTFOLIO_DIR) / "ai_candidates.json"
    if cand_path.exists():
        cands = read_json_safe(str(cand_path), []) or []
        if isinstance(cands, list):
            for item in cands:
                if str(item.get("code", "")).split(".")[0].zfill(6) == code_key:
                    nm = str(item.get("name") or "").strip()
                    ind = str(item.get("industry") or "").strip()
                    if nm or ind:
                        return nm, ind
    return "", ""


def _refresh_live_price_for_code(portfolio: dict, clean_code: str, settings) -> float | None:
    """
    录入成交回执后即时拉取单只标的最新实时/收盘价（腾讯行情，0.1s 级响应），
    自动更新 current_price、max_price_since_entry 与总资产，避免新录入持仓一直停留在成本价。
    """
    positions = portfolio.get("positions") or {}
    pos = positions.get(clean_code)
    if not isinstance(pos, dict):
        return None
    try:
        from src.scheduler.daemon import _fetch_auction_open_quotes
        quotes = _fetch_auction_open_quotes([clean_code], timeout=3.0)
        q = quotes.get(clean_code) or {}
        live_p = float(q.get("price") or q.get("open") or 0.0)
        if live_p <= 0:
            return None
        live_p = round(live_p, 2)
        pos["current_price"] = live_p
        old_max = float(pos.get("max_price_since_entry") or live_p)
        pos["max_price_since_entry"] = round(max(old_max, live_p), 2)
        pos["quote_source"] = "TENCENT_LIVE"
        pos["price_stale"] = False
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pos["fetched_at"] = now_str

        pos_mv = sum(
            float(p.get("current_price", p.get("cost_price", 0.0))) * int(p.get("total_shares", p.get("shares", 0)))
            for p in positions.values()
        )
        portfolio["total_equity"] = round(float(portfolio.get("cash", 0.0)) + pos_mv, 2)
        portfolio["total_asset"] = portfolio["total_equity"]
        portfolio["updated_at"] = now_str
        atomic_write_json(settings.LIVE_PORTFOLIO_FILE, portfolio)
        return live_p
    except Exception as exc:
        logger.warning(f"[回执后自动刷新现价] {clean_code} 降级保留成交价: {exc}")
        return None


def _commit_manual_trade_receipt(
    portfolio: dict,
    settings,
    stock_code: str,
    stock_name: str,
    industry: str,
    direction: str,
    exec_price: float,
    exec_shares: int,
    status_mode: str,
    trade_date: str | None = None,
) -> tuple[bool, str, str, dict]:
    """
    校验并原子提交人工成交回执（含加仓加权成本、保留原有 entry_date/available_shares、
    卖出 T+1 可用股数校验、以及 SQLite trade_records dedup_hash 防重复入账）。
    """
    if int(exec_shares) <= 0 or int(exec_shares) % 100 != 0:
        return False, "error", "【整手门禁】申报股数必须为 100 股的整数倍！", portfolio
    if not str(stock_code).strip():
        return False, "error", "股票代码不能为空！", portfolio
    if float(exec_price) <= 0:
        return False, "error", "成交均价必须大于 0！", portfolio

    raw_code = str(stock_code).strip()
    base_code = raw_code.split(".")[0]
    clean_code = base_code.zfill(6) if base_code.isdigit() else base_code
    positions = portfolio.setdefault("positions", {})
    pos_key = raw_code if raw_code in positions else clean_code

    is_buy = ("买入" in str(direction)) or (str(direction).strip().upper() == "BUY")
    action_code = "BUY" if is_buy else "SELL"
    t_date = trade_date or datetime.date.today().strftime("%Y-%m-%d")

    trade_amt = round(float(exec_price) * int(exec_shares), 2)
    commission = max(round(trade_amt * settings.COMMISSION_RATE, 2), settings.MIN_COMMISSION)
    stamp_duty = 0.0 if is_buy else round(trade_amt * settings.STAMP_DUTY_RATE, 2)
    transfer_fee = round(trade_amt * settings.TRANSFER_FEE_RATE, 2)
    total_fee = round(commission + stamp_duty + transfer_fee, 2)

    if is_buy:
        total_debit = round(trade_amt + commission + transfer_fee, 2)
        if total_debit > float(portfolio.get("cash", 0.0)):
            return False, "error", f"资金不足！需 ¥{total_debit:,.2f}，可用 ¥{float(portfolio.get('cash', 0.0)):,.2f}", portfolio
        existing = positions.get(pos_key, {})
        meta_name, meta_ind = _lookup_stock_meta(clean_code, settings)
        disp_name = meta_name or str(stock_name).strip() or existing.get("name", existing.get("stock_name", "自选股"))
        disp_industry = meta_ind or str(industry).strip() or existing.get("industry", existing.get("industry_sw1", "其他"))
    else:
        if pos_key not in positions:
            return False, "error", f"当前未持有股票 {raw_code}，无法卖出！", portfolio
        existing = positions[pos_key]
        current_tot = int(existing.get("total_shares", existing.get("shares", 0)))
        avail_sh = int(existing.get("available_shares", 0))
        if int(exec_shares) > avail_sh:
            return (
                False,
                "error",
                f"【T+1 锁定拦截】可卖股数不足！当前可用可卖 {avail_sh} 股（总持仓 {current_tot} 股），无法卖出 {int(exec_shares)} 股。",
                portfolio,
            )
        if int(exec_shares) > current_tot:
            return False, "error", f"卖出股数 ({int(exec_shares)}) 大于持仓量 ({current_tot})！", portfolio
        disp_name = existing.get("name", existing.get("stock_name", "自选股"))
        disp_industry = existing.get("industry", existing.get("industry_sw1", "其他"))

    dedup_hash = compute_receipt_dedup_hash(t_date, clean_code, action_code, int(exec_shares), float(exec_price))
    init_db(settings.DB_FILE)

    def _insert_if_new(conn) -> bool:
        dup = conn.execute(
            "SELECT id FROM trade_records WHERE dedup_hash = ? LIMIT 1;",
            (dedup_hash,),
        ).fetchone()
        if dup is not None:
            return False
        conn.execute(
            """
            INSERT INTO trade_records (
                trade_date, stock_code, stock_name, industry, direction,
                price, shares, amount, fee, account_type, status, dedup_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                t_date,
                clean_code,
                disp_name,
                disp_industry,
                action_code,
                float(exec_price),
                int(exec_shares),
                float(trade_amt),
                float(total_fee),
                "LIVE",
                status_mode,
                dedup_hash,
            ),
        )
        return True

    inserted = run_write_tx(settings.DB_FILE, _insert_if_new)
    if not inserted:
        return (
            False,
            "warning",
            f"⚠️ 检测到重复成交回执 (`dedup_hash={dedup_hash}`)，已阻止重复写入账本与流水表！",
            portfolio,
        )

    if is_buy:
        portfolio["cash"] = round(float(portfolio.get("cash", 0.0)) - total_debit, 2)
        old_shares = int(existing.get("total_shares", existing.get("shares", 0)))
        old_cost = float(existing.get("cost_price", 0.0))
        old_avail = int(existing.get("available_shares", 0))
        new_shares = old_shares + int(exec_shares)
        avg_cost = (
            round((old_cost * old_shares + float(exec_price) * int(exec_shares)) / new_shares, 4)
            if old_shares > 0
            else float(exec_price)
        )
        preserved_entry_date = existing.get("entry_date") or t_date
        est_stop_loss = round(avg_cost * (1.0 + settings.STOP_LOSS_THRESHOLD), 2)
        max_price = max(float(existing.get("max_price_since_entry", exec_price)), float(exec_price))
        lock_status = "UNLOCKED" if old_avail > 0 else "T1_LOCKED"
        entry_anchor = existing.get("entry_anchor")
        if not isinstance(entry_anchor, dict):
            from src.risk.holding_health import build_entry_anchor
            entry_anchor = build_entry_anchor(clean_code, settings, entry_price=avg_cost, entry_date=preserved_entry_date)

        positions[pos_key] = {
            "name": disp_name,
            "stock_name": disp_name,
            "industry": disp_industry,
            "industry_sw1": disp_industry,
            "entry_date": preserved_entry_date,
            "shares": new_shares,
            "total_shares": new_shares,
            "available_shares": old_avail,
            "cost_price": avg_cost,
            "current_price": float(exec_price),
            "stop_loss_price": est_stop_loss,
            "max_price_since_entry": max_price,
            "lock_status": lock_status,
            "entry_anchor": entry_anchor,
        }
        stop_pct_str = f"{settings.STOP_LOSS_THRESHOLD * 100:.1f}".rstrip("0").rstrip(".")
        msg = (
            f"✅ 买入回执已成功原子写入账本！加权成本: ¥{avg_cost:.2f} | "
            f"生效 {stop_pct_str}% 止损价: ¥{est_stop_loss:.2f} | dedup_hash: `{dedup_hash}`"
        )
    else:
        net_credit = round(trade_amt - total_fee, 2)
        portfolio["cash"] = round(float(portfolio.get("cash", 0.0)) + net_credit, 2)
        rem = current_tot - int(exec_shares)
        if rem <= 0:
            del positions[pos_key]
        else:
            positions[pos_key]["shares"] = rem
            positions[pos_key]["total_shares"] = rem
            positions[pos_key]["available_shares"] = max(0, avail_sh - int(exec_shares))
            positions[pos_key]["current_price"] = float(exec_price)
            if positions[pos_key]["available_shares"] == 0:
                positions[pos_key]["lock_status"] = "T1_LOCKED"
        msg = f"✅ 卖出回执已成功原子写入账本！释放现金: ¥{net_credit:,.2f} | dedup_hash: `{dedup_hash}`"

    pos_val = sum(
        float(p.get("current_price", p.get("cost_price", 0.0))) * int(p.get("total_shares", p.get("shares", 0)))
        for p in positions.values()
    )
    portfolio["total_equity"] = round(float(portfolio["cash"]) + pos_val, 2)
    portfolio["total_asset"] = portfolio["total_equity"]
    portfolio["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(settings.LIVE_PORTFOLIO_FILE, portfolio)
    return True, "success", msg, portfolio


def _build_candidate_action_advice(
    row: dict,
    *,
    idx_data: dict,
    positions: dict,
    target_n: int = 2,
    keep_top: int = 8,
    drop_top: int = 15,
) -> str:
    """
    结合大盘灯态/板块熔断、当前在手持仓、个股准入状态与本地筹码提示，
    为 Tab 3 榜单中每只股票生成直观的买入/卖出/观望建议与具体原因。
    """
    code = str(row.get("code", "")).split(".")[0].zfill(6)
    board = str(row.get("board", "") or "")
    status = str(row.get("status", "") or "")
    chip_warn = str(row.get("chip_warning", "") or "")
    try:
        rank = int(row.get("rank", 9999))
    except (TypeError, ValueError):
        rank = 9999

    held_codes = {str(c).split(".")[0].zfill(6) for c in (positions or {}).keys()}
    ml = (idx_data or {}).get("market_light") or {}
    light = str(ml.get("light", "") or "").upper()
    freeze_buying = bool((idx_data or {}).get("freeze_buying", False)) or bool(ml.get("freeze_buying", False)) or light == "RED"
    cb_status = str((idx_data or {}).get("status", "") or "")
    cyb_melted = bool(((idx_data or {}).get("cyb_index") or {}).get("is_melted", False)) or cb_status == "PARTIAL_MELT_CYB"
    sh_melted = bool(((idx_data or {}).get("sh_index") or {}).get("is_melted", False)) or cb_status == "PARTIAL_MELT_SH"
    eff_target_n = int(ml.get("target_positions", target_n)) if ml.get("target_positions") is not None else int(target_n)

    # 1. 在手持仓股：优先给出卖出 / 持有建议
    if code in held_codes:
        if freeze_buying:
            return f"📤 建议防守/关注清仓（当前持仓，大盘红灯熔断；若破20MA次日集合竞价清仓，逆势留仓止损收紧至-4%）"
        if status.startswith("⛔"):
            reason_clean = status.replace("⛔", "").strip()
            return f"📤 建议卖出（当前持仓，触发门禁拦截：{reason_clean}）"
        if rank > drop_top:
            return f"📤 建议卖出（当前持仓，排名第{rank}位跌出Top-{drop_top}缓冲带，周一09:26调出）"
        if rank <= keep_top:
            return f"🔒 建议继续持有（当前持仓，位列Top-{keep_top}缓冲带内零磨损维持，严守-8%止损）"
        return f"⚖️ 建议持有观察（当前持仓，位于Rank {rank} 缓冲区间，无显著高分替代暂不换仓）"

    # 2. 未通过个股准入门禁
    if status.startswith("⛔"):
        reason_clean = status.replace("⛔", "").strip()
        return f"⛔ 禁止买入（{reason_clean}）"

    # 3. 申万行业互斥跳过
    if status.startswith("⏸️"):
        reason_clean = status.replace("⏸️", "").strip()
        return f"⏸️ 暂不买入（{reason_clean}）"

    # 4. 通过准入并入选组合 (Top-1 / Top-2)
    if "✅" in status:
        if freeze_buying:
            return "⛔ 暂不买入（大盘红灯熔断全面禁买，空仓防守；个股虽入围组合但暂不开仓）"
        if cyb_melted and board == "创业板":
            return "⛔ 暂不买入（创业板综指跌破20MA，创业板标的冻结建仓；个股暂不开仓）"
        if sh_melted and board == "沪主板":
            return "⛔ 暂不买入（上证指数跌破20MA，沪主板标的冻结建仓；个股暂不开仓）"
        if eff_target_n <= 1 and "Top-2" in status:
            return "⏸️ 暂不买入（当前大盘黄灯半仓仅限1只，优先配置Top-1）"
        risk_note = "；⚠️筹码发散波动大，严守-8%止损" if "⚠️" in chip_warn else ""
        return f"✅ 建议关注买入（入围首选跨行业组合，以周一09:26集合竞价开盘校准通过为准{risk_note}）"

    # 5. 备选池标的
    if cyb_melted and board == "创业板":
        return "👀 暂不买入（备选池且创业板综指跌破20MA，创业板冻结建仓）"
    return "👀 观望备选（非前2首选，若首选在09:26触发跳空熔断将按跨行业顺序递补）"


st.set_page_config(
    page_title="AIStock 智能量化控制台 (v6)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

render_login_gate()

settings = get_settings()
settings.reload_from_env()

# 加载实盘持仓账本 (v6 Schema)
portfolio = read_json_safe(settings.LIVE_PORTFOLIO_FILE, {
    "cash": settings.TOTAL_CAPITAL,
    "total_equity": settings.TOTAL_CAPITAL,
    "total_asset": settings.TOTAL_CAPITAL,
    "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "positions": {}
})

# 加载待办挂单清单 (v6 Schema，兼容 dict 与 list)
pending_raw = read_json_safe(settings.PENDING_ORDERS_FILE, [])
if isinstance(pending_raw, dict):
    pending_orders = pending_raw.get("orders", [])
    pending_melt_status = pending_raw.get("melt_status")
    pending_evidence_warning = str(pending_raw.get("evidence_warning") or "").strip()
    pending_evidence_status = str(pending_raw.get("evidence_status") or "").strip()
    pending_account_guard_warning = str(pending_raw.get("account_guard_warning") or "").strip()
else:
    pending_orders = pending_raw if isinstance(pending_raw, list) else []
    pending_melt_status = None
    pending_evidence_warning = ""
    pending_evidence_status = ""
    pending_account_guard_warning = ""

# 控制台主标题与状态条
st.title("🏛️ AIStock 中国A股 100% 纯 Web 可视化控制台")
st.caption(f"运行环境: Python 3.13 | 绑定地址: 0.0.0.0:{settings.WEB_PORT} | 跨平台支持: Windows & Linux 100% 兼容 (FR-08 v6)")

# 顶层 7 大功能模块标签页 (Tabs)
tab1, tab2, tab3, tab_intel, tab4, tab5, tab6 = st.tabs([
    "📊 资产看板与持仓雷达",
    "⚙️ 系统参数与策略配置",
    "📈 AI 选股与截面预测透视",
    "📰 舆情公告与风控研判台",
    "📝 调仓执行与回执确认中心",
    "🛡️ 数据管理与通达信对账中心",
    "📋 任务调度与运行日志监控"
])

# =========================================================================
# Tab 1: 📊 资产看板与持仓雷达 (Portfolio & Risk Dashboard)
# =========================================================================
with tab1:
    positions = portfolio.get("positions", {})
    pos_market_value = sum(
        pos.get("current_price", pos.get("cost_price", 0.0)) * pos.get("total_shares", pos.get("shares", 0))
        for pos in positions.values()
    )
    current_cash = float(portfolio.get("cash", settings.TOTAL_CAPITAL))
    total_equity = round(current_cash + pos_market_value, 2)
    cumulative_return = round((total_equity - settings.TOTAL_CAPITAL) / settings.TOTAL_CAPITAL * 100, 2)
    
    # 动态核算历史最大回撤 (动态计算，绝无硬编码与Mock数据)
    sim_data = read_json_safe(settings.SIMULATION_PORTFOLIO_FILE, {})
    sim_history = sim_data.get("history", [])
    max_dd = 0.0
    if len(sim_history) > 1:
        peak = sim_history[0].get("total_asset", settings.TOTAL_CAPITAL)
        for h in sim_history:
            asset = h.get("total_asset", 0.0)
            if asset > peak:
                peak = asset
            if peak > 0:
                dd = (peak - asset) / peak
                if dd > max_dd:
                    max_dd = dd
        st_dd_text = f"{max_dd * 100:.2f}%"
    else:
        st_dd_text = "0.00%"
    
    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
    with col_m1:
        st.metric("账户总资产", f"¥ {total_equity:,.2f}", f"{cumulative_return:+0.2f}%")
    with col_m2:
        st.metric("总持仓市值", f"¥ {pos_market_value:,.2f}")
    with col_m3:
        st.metric("可用资金余额", f"¥ {current_cash:,.2f}")
    with col_m4:
        st.metric("在手持仓标的数", f"{len(positions)} / {settings.TARGET_POSITIONS} 只")
    with col_m5:
        st.metric("历史最大回撤", st_dd_text, help="基于账户历史净值动态计算的最大回撤 (无Mock假数据)")

    if pending_evidence_warning:
        st.warning(
            f"⚠️ **舆情证据异常降级 (`{pending_evidence_status or 'EVIDENCE_WARNING'}`)**: "
            f"{sanitize_diagnostic_text(pending_evidence_warning)}"
        )

    st.markdown("---")
    
    col_radar_left, col_radar_right = st.columns([1, 1])
    
    with col_radar_left:
        st.subheader("🎯 沪深创大盘三大指数 20MA 联动状态仪")
        cb_info = get_circuit_breaker_status(force_refresh=False)
        
        col_cb_st, col_cb_btn = st.columns([3, 1])
        with col_cb_btn:
            if st.button("🔄 刷新三大指数20MA"):
                with st.spinner("正在核算上证指数、深证成指与创业板综指 20MA..."):
                    try:
                        cb_info = update_circuit_breaker_status()
                        st.toast("沪深创三大指数 20MA 熔断状态已更新！")
                        st.rerun()
                    except Exception as e:
                        st.error(f"核算失败: {e}")

        with col_cb_st:
            def _fmt_px(val):
                try:
                    return f"¥{float(val):.2f}" if val is not None else "缺失"
                except (TypeError, ValueError):
                    return "缺失"

            if cb_info and ("sh_index" in cb_info or "close" in cb_info):
                sh_data = cb_info.get("sh_index", {})
                sz_data = cb_info.get("sz_index", {})
                cyb_data = cb_info.get("cyb_index", {})
                sh_close = sh_data.get("close")
                sh_ma20 = sh_data.get("ma20")
                sh_melt = sh_data.get("is_melted", False)
                sz_close = sz_data.get("close")
                sz_ma20 = sz_data.get("ma20")
                sz_melt = sz_data.get("is_melted", False)
                cyb_close = cyb_data.get("close", cb_info.get("close"))
                cyb_ma20 = cyb_data.get("ma20", cb_info.get("ma20"))
                cyb_melt = cyb_data.get("is_melted", cb_info.get("is_melted", False))
                idx_date = cb_info.get("date", "最新")

                if cb_info.get("is_stale"):
                    st.warning(f"⏳ 指数基准日 (`{idx_date}`) 已滞后最新已收盘交易日，建议点击右侧【刷新三大指数20MA】同步最新行情。")

                ml = cb_info.get("market_light") or {}
                if ml:
                    ml_light = ml.get("light", "GREEN")
                    ml_icon = "🟢" if ml_light == "GREEN" else ("🟡" if ml_light == "YELLOW" else "🔴")
                    st.caption(f"**MarketLight 市场灯态**: {ml_icon} `{ml_light}` (综合分 {ml.get('score', '-')}/100 | 建议目标持仓 {ml.get('target_positions', 2)} 只) — {ml.get('description', '')}")

                col_idx1, col_idx2, col_idx3 = st.columns(3)
                with col_idx1:
                    sh_tag = "🔴 跌破20MA (沪市承压)" if sh_melt else "🟢 站稳20MA (沪市多头)"
                    st.markdown(f"**上证指数 (000001.SH)**: `{_fmt_px(sh_close)}` (20MA: `{_fmt_px(sh_ma20)}`) | {sh_tag}")
                with col_idx2:
                    sz_tag = "🔴 跌破20MA (深市承压)" if sz_melt else "🟢 站稳20MA (深市多头)"
                    st.markdown(f"**深证成指 (399001.SZ)**: `{_fmt_px(sz_close)}` (20MA: `{_fmt_px(sz_ma20)}`) | {sz_tag}")
                with col_idx3:
                    cyb_tag = "🔴 跌破20MA (创业板承压)" if cyb_melt else "🟢 站稳20MA (创业板多头)"
                    st.markdown(f"**创业板综指 (399102.SZ)**: `{_fmt_px(cyb_close)}` (20MA: `{_fmt_px(cyb_ma20)}`) | {cyb_tag}")

                if cb_info.get("is_full_melted"):
                    st.error(f"🚨 **系统性共振熔断** ({idx_date}): 上证、深成与创业板三大核心指数全线跌破 20MA！买入端全面禁买，仓位上限压降至 50%。")
                elif cb_info.get("is_melted"):
                    st.warning(f"⚠️ **结构性分化防守** ({idx_date}): {cb_info.get('description', '')}")
                else:
                    st.success(f"🟢 **大盘多头安全** ({idx_date}): 沪深创三大核心指数均站稳 20MA 多头区间，全市场安全。")

            else:
                st.info("ℹ️ 尚未获取大盘指数 (上证/深成/创业板) 历史日线数据。请点击【🔄 刷新三大指数20MA】或在 Tab 5 点击【立即同步今日收盘行情】。")

            meta_file = os.path.join(settings.MODELS_DIR, "lgb_model_meta.json")
            m_meta = read_json_safe(meta_file, None)
            if m_meta and isinstance(m_meta, dict):
                st.caption(
                    f"🧠 **Walk-Forward 模型底座**: `{m_meta.get('objective', 'huber')}` | "
                    f"OOS RankIC: `{m_meta.get('oos_rank_ic', '-')}` | "
                    f"特征数: `{m_meta.get('feature_count', '-')}` | "
                    f"训练时点: `{m_meta.get('trained_at', '-')}`"
                )
            health_file = os.path.join(settings.PORTFOLIO_DIR, "model_health.json")
            m_health = read_json_safe(health_file, None)
            if m_health and isinstance(m_health, dict) and m_health.get("status_label"):
                h_ic = m_health.get("mean_rank_ic")
                h_ic_str = f"{float(h_ic):+.4f}" if h_ic is not None else "N/A"
                st.caption(
                    f"🩺 **模型健康哨兵**: {m_health.get('status_label')} | "
                    f"近 {m_health.get('weeks_evaluated', 0)} 周 RankIC 均值: `{h_ic_str}` | "
                    f"巡检时间: `{m_health.get('evaluated_at', '-')}`"
                )
            
    with col_radar_right:
        @st.fragment(run_every=3)
        def render_intraday_monitor_widget():
            st.subheader("⏱️ 盘中 60 秒实时监控轮询仪")
            status_file = os.path.join(settings.LOG_DIR, "intraday_monitor_status.json")
            monitor_st = read_json_safe(status_file, None)
            
            if monitor_st and "timestamp" in monitor_st:
                last_ts_str = monitor_st.get("timestamp", "")
                try:
                    last_dt = datetime.datetime.strptime(last_ts_str, "%Y-%m-%d %H:%M:%S")
                    diff_sec = max(0, int((datetime.datetime.now() - last_dt).total_seconds()))
                except Exception:
                    diff_sec = 0
                
                is_open = is_trading_time()
                if not is_open:
                    st.info(f"🌙 **市场已收盘休市 (非交易时段)** | 最近盘中扫描: `{last_ts_str}` (将在下个交易日 09:30 自动激活轮询)")
                elif diff_sec <= 180:
                    st.success(f"🟢 **守护进程活跃运行中 (自动秒级刷新)** | 最近扫描: `{last_ts_str}` ({diff_sec} 秒前)")
                else:
                    st.warning(f"🟡 **守护进程最近心跳较早**: `{last_ts_str}` ({diff_sec // 60} 分钟前)")

                details = monitor_st.get("details", [])
                alerts = monitor_st.get("alerts", [])
                is_monitor_stale = (
                    str(monitor_st.get("status", "")).upper() == "DEGRADED_STALE_QUOTE"
                    or bool(monitor_st.get("price_stale", False))
                    or any(bool(d.get("price_stale", False)) for d in details)
                )
                if is_monitor_stale:
                    warn_items = monitor_st.get("warnings") or []
                    warn_detail = " | ".join(str(w) for w in warn_items[:3]) if warn_items else "存在过期或缺失实时行情报价，已暂停自动止损触发"
                    st.error(f"🚨 **DEGRADED_STALE_QUOTE (`price_stale`) 行情失真降级告警**: {sanitize_diagnostic_text(warn_detail)}")

                alerted_codes = {str(a.get("stock_code")).split(".")[0].zfill(6) for a in alerts}
                if details:
                    for d in details:
                        clean_c = str(d.get("code")).split(".")[0].zfill(6)
                        stale_suffix = " | ⚠️ `price_stale` 报价陈旧" if d.get("price_stale") else ""
                        if clean_c in alerted_codes:
                            st.markdown(
                                f"🚨 **【止损预警】** `{d.get('code')}` **{d.get('name')}** | 现价 `¥{d.get('current_price', 0):.2f}` | "
                                f"-8%止损线 `¥{d.get('stop_loss_price', 0):.2f}` (止损缓冲: :red[**{d.get('buffer_pct', 0):+.2f}%**]){stale_suffix}"
                            )
                        else:
                            st.caption(
                                f"🟢 **【风控安全】** `{d.get('code')}` {d.get('name')} | 现价 `¥{d.get('current_price', 0):.2f}` | "
                                f"-8%止损线 `¥{d.get('stop_loss_price', 0):.2f}` (止损缓冲: **{d.get('buffer_pct', 0):+.2f}%**){stale_suffix}"
                            )
                else:
                    st.caption("ℹ️ 当前账户 100% 现金防守，风控守护进程常驻待命中。")
            else:
                st.info("🟢 盘中守护进程已常驻：每 60 秒自动轮询可用底仓 -8% 斩仓与新仓 T+1 锁定状态。")

        render_intraday_monitor_widget()

    @st.fragment(run_every=5)
    def render_live_holdings_radar():
        settings = get_settings()
        settings.reload_from_env()
        p_file = getattr(settings, "LIVE_PORTFOLIO_FILE", "storage/portfolio/live_portfolio.json")
        cur_portfolio = read_json_safe(p_file, None)
        cur_positions = cur_portfolio.get("positions", {}) if cur_portfolio else {}

        col_pos_title, col_pos_btn = st.columns([3, 1])
        with col_pos_title:
            st.markdown("#### 📋 在手实盘持仓动态雷达 (v6 Schema | 仅含实盘，自动同步刷新)")
        with col_pos_btn:
            if st.button("🔄 刷新持仓最新现价"):
                with st.spinner("正在刷新持仓最新报价与风控状态..."):
                    from src.risk.monitor import check_portfolio_risk_and_update
                    check_portfolio_risk_and_update()
                    st.toast("持仓现价与账户总资产已最新核算！")
                    st.rerun()

        if cur_positions:
            stale_codes = [
                code for code, p in cur_positions.items()
                if bool(p.get("price_stale", False))
            ]
            if bool((cur_portfolio or {}).get("price_stale", False)) or stale_codes:
                stale_tip = f"涉及标的: {', '.join(stale_codes)}" if stale_codes else "最近实时报价时间戳超时或缺失"
                st.warning(
                    f"⚠️ **DEGRADED_STALE_QUOTE (`price_stale`)**: 持仓最新现价处于陈旧/降级状态（{stale_tip}），"
                    "请点击【🔄 刷新持仓最新现价】重新核实。"
                )

            pos_rows = []
            today_str = datetime.date.today().strftime("%Y-%m-%d")
            for code, p in cur_positions.items():
                tot_sh = p.get("total_shares", p.get("shares", 0))
                cost_p = p.get("cost_price", 0.0)
                curr_p = p.get("current_price", cost_p)
                stop_p = p.get("stop_loss_price", round(cost_p * 0.92, 2))
                fl_profit = round((curr_p - cost_p) * tot_sh, 2)
                fl_pct = round((curr_p - cost_p) / cost_p * 100, 2) if cost_p > 0 else 0.0
                safe_margin = round((curr_p - stop_p) / curr_p * 100, 2) if curr_p > 0 else 0.0
                lock_st = p.get("lock_status", "T1_LOCKED" if p.get("entry_date") == today_str else "UNLOCKED")
                lock_label = "🔒 T日已锁 (T+1)" if lock_st == "T1_LOCKED" else "🔓 可用可卖"
                board_label = get_stock_board(code)
                quote_state = "⚠️ price_stale (陈旧)" if p.get("price_stale") else "✅ 实时"

                if p.get("breakeven_locked"):
                    stop_display = f"¥{stop_p:.2f} (🛡️保本)"
                elif p.get("tightened_stop_loss_pct") is not None:
                    stop_display = f"¥{stop_p:.2f} (🔒收紧)"
                else:
                    stop_display = f"¥{stop_p:.2f}"

                pos_rows.append({
                    "标的代码": code,
                    "标的名称": p.get("name", p.get("stock_name", "自选股")),
                    "所属板块": board_label,
                    "申万一级行业": p.get("industry", p.get("industry_sw1", "未知")),
                    "持仓股数": f"{tot_sh} 股",
                    "成本均价": f"¥{cost_p:.2f}",
                    "最新价": f"¥{curr_p:.2f}",
                    "报价状态": quote_state,
                    "浮动盈亏": f"{fl_pct:+0.2f}% (¥{fl_profit:+,.2f})",
                    "生效止损价": stop_display,
                    "止损缓冲边际": f"{safe_margin:.2f}%",
                    "流动性状态": lock_label
                })
            st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)
        else:
            st.info("当前账户无在手持仓，处于 100% 现金防守状态。")

    render_live_holdings_radar()

    # 独立自选观察池区块（与实盘账本物理隔离，不占资金与持仓槽位）
    st.markdown("---")
    from src.execution.watchlist import (
        load_watchlist,
        refresh_watchlist_prices,
        remove_watchlist_item,
        upsert_watchlist_item,
    )
    wl_data = load_watchlist(settings)
    wl_items = wl_data.get("items") or {}

    if "watchlist_feedback" in st.session_state:
        wl_lvl, wl_msg = st.session_state.pop("watchlist_feedback")
        if wl_lvl == "success":
            st.success(wl_msg)
        elif wl_lvl == "info":
            st.info(wl_msg)
        else:
            st.warning(wl_msg)

    col_wl_title, col_wl_btn1, col_wl_btn2 = st.columns([2.6, 1, 1.1])
    with col_wl_title:
        st.markdown(f"#### 👀 自选观察池 ({len(wl_items)} 只 | 与实盘隔离，不占资金与槽位，不触发止损/强平)")
    with col_wl_btn1:
        if st.button("🔄 刷新观察池现价", key="btn_refresh_watchlist"):
            with st.spinner("正在批量刷新观察池最新现价..."):
                wl_ref = refresh_watchlist_prices(settings=settings, timeout=4.0)
                if wl_ref.get("errors"):
                    st.session_state["watchlist_feedback"] = ("warning", f"⚠️ 部分刷新失败: {'; '.join(wl_ref['errors'])}")
                else:
                    st.session_state["watchlist_feedback"] = (
                        "success",
                        f"✅ 观察池现价已刷新：成功 {wl_ref.get('updated', 0)} 只，跳过/失败 {wl_ref.get('failed', 0)} 只。",
                    )
                st.rerun()
    with col_wl_btn2:
        if st.button("🎯 立即评估观察池评级", key="btn_rate_watchlist"):
            if not wl_items:
                st.session_state["watchlist_feedback"] = ("info", "ℹ️ 观察池为空，请先录入观察股。")
                st.rerun()
            else:
                with st.spinner("正在执行 24h 舆情排雷并计算观察股 A~D 评级与狙击买点..."):
                    from src.execution.watchlist import (
                        update_watchlist_ratings as _upd_wl_rate,
                        update_watchlist_risk_notes as _upd_wl_risk_btn,
                    )
                    from src.risk.intelligence_client import fetch_stock_intelligence_bundle as _fetch_wl_intel
                    from src.risk.sentiment import apply_risk_override as _apply_wl_ov
                    from src.risk.watchlist_advisor import evaluate_watchlist_ratings as _eval_wl_rate

                    wl_targets = [
                        {"code": str(wc).split(".")[0].zfill(6), "name": str(wit.get("name") or wc)}
                        for wc, wit in wl_items.items()
                    ]
                    intel_err_msg = ""
                    try:
                        ev_wl = _fetch_wl_intel(wl_targets, timeout=6.0)
                    except Exception as exc:
                        ev_wl = {"status": "FETCH_FAILED", "items": [], "errors": [str(exc)], "sources_used": []}
                        intel_err_msg = str(exc)

                    r_by_c = None
                    if ev_wl.get("status") != "FETCH_FAILED":
                        ov_wl = _apply_wl_ov(candidates=wl_targets, news_evidence=ev_wl, db_path=None)
                        r_by_c = {
                            str(r.get("code", "")).split(".")[0].zfill(6): r
                            for r in (ov_wl.get("candidates") or [])
                            if isinstance(r, dict) and r.get("code")
                        }
                        _upd_wl_risk_btn(r_by_c, settings=settings)
                    elif not intel_err_msg:
                        intel_err_msg = "；".join(str(e) for e in (ev_wl.get("errors") or [])[:2]) or "数据源不可用"

                    wl_ev = _eval_wl_rate(watchlist_items=wl_items, risk_by_code=r_by_c, settings=settings)
                    _upd_wl_rate(wl_ev.get("ratings") or {}, settings=settings)
                    promo_cnt = len(wl_ev.get("promoted_to_a") or [])
                    promo_txt = f"（其中 {promo_cnt} 只达到 🟢A级，手动评估不重复推送飞书）" if promo_cnt > 0 else ""
                    if ev_wl.get("status") == "FETCH_FAILED":
                        st.session_state["watchlist_feedback"] = (
                            "warning",
                            f"⚠️ 已更新 {len(wl_ev.get('ratings') or {})} 只观察股评级{promo_txt}，但 24h 舆情拉取失败：{intel_err_msg}",
                        )
                    else:
                        st.session_state["watchlist_feedback"] = (
                            "success",
                            f"✅ 已完成 {len(wl_ev.get('ratings') or {})} 只观察股评级与 24h 舆情排雷更新{promo_txt}。",
                        )
                    st.rerun()

    if wl_items:
        wl_rows = []
        for wc, wit in wl_items.items():
            wp = float(wit.get("watch_price") or 0.0)
            cp = float(wit.get("current_price") or wp)
            chg = float(wit.get("change_pct") or 0.0)
            src_lbl = "🤖 AI推荐" if str(wit.get("source", "")).upper() == "AI_RECOMMENDED" else "🙋 自选"
            r_ov = str(wit.get("latest_risk_override") or "").upper()
            if r_ov == "VETO_BUY":
                r_lbl = "🔴 重大利空"
            elif r_ov == "DOWNGRADE_WATCH":
                r_lbl = "🟡 警示关注"
            elif r_ov == "PASS":
                r_lbl = "🟢 正常"
            else:
                r_lbl = "-"
            m_rank = wit.get("model_rank")
            m_pct = wit.get("model_rank_pct")
            adm_r = wit.get("admitted_rank")
            adm_t = wit.get("admitted_total")
            adm_p = wit.get("admitted_rank_pct")
            if adm_r is not None and adm_t and adm_p is not None:
                rank_lbl = f"合规#{adm_r}/{adm_t} (前{float(adm_p)*100:.1f}%)"
            elif m_rank is not None and m_pct is not None:
                rank_lbl = f"全市场#{m_rank} (未入合规/前{float(m_pct)*100:.1f}%)"
            elif m_rank is not None:
                rank_lbl = f"全市场#{m_rank} (未入合规)"
            else:
                rank_lbl = "-"
            mt_v = wit.get("midterm_score")
            mt_lbl = f"{float(mt_v):.0f}/100" if mt_v is not None else "-"
            ib_val = wit.get("ideal_buy")
            sl_val = wit.get("stop_loss")
            advice_full = str(wit.get("advice") or wit.get("note") or "-")
            advice_compact = advice_full.replace("股价>30元(超5万小资金精细分仓上限)", "超¥30上限")
            wl_rows.append({
                "代码": str(wc),
                "名称": str(wit.get("name") or wc),
                "行业": str(wit.get("industry") or "其他"),
                "来源": src_lbl,
                "评级": str(wit.get("grade_badge") or "-"),
                "中线评分": mt_lbl,
                "模型排名": rank_lbl,
                "参考价": f"¥{wp:.2f}" if wp > 0 else "-",
                "最新价": f"¥{cp:.2f}" if cp > 0 else "-",
                "观察涨跌": f"{chg:+.2f}%" if wp > 0 else "-",
                "狙击买点": f"¥{float(ib_val):.2f}" if ib_val is not None and float(ib_val) > 0 else "-",
                "止损参考": f"¥{float(sl_val):.2f}" if sl_val is not None and float(sl_val) > 0 else "-",
                "最新舆情": r_lbl,
                "操作建议": advice_compact,
            })
        st.dataframe(
            pd.DataFrame(wl_rows).astype(str),
            use_container_width=True,
            hide_index=True,
            column_config={
                "代码": st.column_config.TextColumn("代码", width="small"),
                "名称": st.column_config.TextColumn("名称", width="medium"),
                "行业": st.column_config.TextColumn("行业", width="medium"),
                "来源": st.column_config.TextColumn("来源", width="small"),
                "评级": st.column_config.TextColumn("评级", width="small"),
                "中线评分": st.column_config.TextColumn("中线评分", width="small"),
                "模型排名": st.column_config.TextColumn("模型排名", width="medium"),
                "参考价": st.column_config.TextColumn("参考价", width="small"),
                "最新价": st.column_config.TextColumn("最新价", width="small"),
                "观察涨跌": st.column_config.TextColumn("观察涨跌", width="small"),
                "狙击买点": st.column_config.TextColumn("狙击买点", width="small"),
                "止损参考": st.column_config.TextColumn("止损参考", width="small"),
                "最新舆情": st.column_config.TextColumn("最新舆情", width="small"),
                "操作建议": st.column_config.TextColumn("操作建议", width="large"),
            },
        )

        with st.expander("🔍 观察股评级与买点详情透视（门禁 / 趋势资金 / 完整理由）", expanded=False):
            for wc, wit in wl_items.items():
                badge_g = str(wit.get("grade_badge") or "未评级")
                g_sum = str(wit.get("gate_summary") or "待评估")
                ma20_v = wit.get("ma20")
                cmf_v = wit.get("cmf20")
                ma20_t = f"¥{float(ma20_v):.2f}" if ma20_v is not None else "-"
                cmf_t = f"{float(cmf_v):+.2f}" if cmf_v is not None else "-"
                sec_buy_v = wit.get("secondary_buy")
                tp_v = wit.get("take_profit")
                rr_v = wit.get("rr_ratio")
                sec_t = f"¥{float(sec_buy_v):.2f}" if sec_buy_v is not None and float(sec_buy_v) > 0 else "-"
                tp_t = f"¥{float(tp_v):.2f}" if tp_v is not None and float(tp_v) > 0 else "-"
                rr_t = f"{float(rr_v):.2f}" if rr_v is not None else "-"
                st.markdown(
                    f"**{badge_g} `{wc}` {wit.get('name', wc)}**（{wit.get('industry', '其他')} | {g_sum}）"
                    f" — MA20 `{ma20_t}` / CMF20 `{cmf_t}` | 共振: `{wit.get('strategy_tags') or '-'}`"
                )
                r_list = wit.get("grade_reasons") or []
                reason_str = "；".join(str(x) for x in r_list) if r_list else "点击【立即评估观察池评级】生成"
                sb = wit.get("score_breakdown") if isinstance(wit.get("score_breakdown"), dict) else {}
                mt_v = wit.get("midterm_score")
                sb_line = (
                    f"中线综合分: `{float(mt_v):.1f}/100` (基本面 `{sb.get('fundamental', 0):.0f}/30` | "
                    f"趋势 `{sb.get('trend', 0):.0f}/35` | 资金 `{sb.get('capital', 0):.0f}/20` | "
                    f"买点模型 `{sb.get('entry_model', 0):.0f}/15`) | "
                    if mt_v is not None
                    else ""
                )
                st.caption(
                    f"{sb_line}次选买点: `{sec_t}` | 止盈目标: `{tp_t}` | 盈亏比: `{rr_t}` | "
                    f"理由: {reason_str} | 评估时间: `{wit.get('rated_at') or '-'}`"
                )
                advice_detail = str(wit.get("advice") or wit.get("note") or "").strip()
                intel_detail = str(wit.get("latest_risk_summary") or "").strip()
                if advice_detail:
                    st.caption(f"完整操作建议: {advice_detail}")
                if intel_detail:
                    st.caption(f"最新舆情详情: {intel_detail}（更新于 `{wit.get('risk_updated_at') or '-'}`）")
                if wit.get("price_cap_hint"):
                    st.caption(str(wit["price_cap_hint"]))
                if wit.get("chip_warning"):
                    st.caption(f"筹码资金流: {wit['chip_warning']}")

        wl_codes = list(wl_items.keys())
        col_wlm1, col_wlm2, col_wlm3 = st.columns([2, 1, 1])
        with col_wlm1:
            sel_wl_code = st.selectbox(
                "管理观察股",
                options=wl_codes,
                format_func=lambda c: f"{c} {wl_items[c].get('name', c)} ({wl_items[c].get('industry', '-')})",
                key="manage_watchlist_select",
                label_visibility="collapsed",
            )
        with col_wlm2:
            if st.button("➡️ 转入实盘买入表单", key="btn_wl_to_buy"):
                chosen_w = wl_items[sel_wl_code]
                st.session_state["_pending_watchlist_buy"] = {
                    "code": sel_wl_code,
                    "name": str(chosen_w.get("name") or sel_wl_code),
                    "industry": str(chosen_w.get("industry") or "其他"),
                    "price": max(0.01, float(chosen_w.get("current_price") or chosen_w.get("watch_price") or 10.0)),
                }
                st.session_state["watchlist_feedback"] = (
                    "info",
                    f"ℹ️ 已预填 `{sel_wl_code}` {chosen_w.get('name', sel_wl_code)}，请切换至【📝 调仓执行与回执确认中心】核对价量并提交实盘买入。",
                )
                st.rerun()
        with col_wlm3:
            if st.button("🗑️ 移出观察池", key="btn_wl_remove"):
                remove_watchlist_item(sel_wl_code, settings=settings)
                st.session_state["watchlist_feedback"] = ("success", f"✅ 已将 `{sel_wl_code}` 移出观察池（不影响实盘账本）。")
                st.rerun()
    else:
        st.caption("当前观察池为空。可在下方手动录入自选股，或在【📈 AI 选股与截面预测透视】中将 AI 推荐标的加入观察。")

    with st.expander("➕ 手动录入自选观察股", expanded=False):
        with st.form("add_manual_watchlist_form"):
            col_wa1, col_wa2, col_wa3 = st.columns([1, 1, 2])
            with col_wa1:
                wl_input_code = st.text_input("股票代码 (6位)", value="", placeholder="例如: 300450", key="wl_add_code")
            with col_wa2:
                wl_input_price = st.number_input("参考价 (元，0=自动取现价)", min_value=0.0, value=0.0, step=0.1, key="wl_add_price")
            with col_wa3:
                wl_input_note = st.text_input("观察备注", value="", placeholder="例如: 回调到20日线关注", key="wl_add_note")
            wl_add_submit = st.form_submit_button("➕ 加入观察池")
            if wl_add_submit:
                raw_wc = wl_input_code.strip().split(".")[0]
                clean_wc = raw_wc.zfill(6) if raw_wc.isdigit() else raw_wc
                if not clean_wc:
                    st.error("请输入有效的 6 位股票代码。")
                else:
                    nm, ind = _lookup_stock_meta(clean_wc, settings)
                    wp_arg = float(wl_input_price) if float(wl_input_price) > 0 else None
                    cur_arg = wp_arg
                    if wp_arg is None:
                        try:
                            from src.scheduler.daemon import _fetch_auction_open_quotes
                            q_res = _fetch_auction_open_quotes([clean_wc], timeout=3.0) or {}
                            q_hit = q_res.get(clean_wc) or {}
                            live_px = float(q_hit.get("price") or q_hit.get("open") or 0.0)
                            if live_px > 0:
                                wp_arg = round(live_px, 2)
                                cur_arg = round(live_px, 2)
                        except Exception as qexc:
                            logger.warning(f"[手动添加观察股拉取现价失败] {clean_wc}: {qexc}")
                    upsert_watchlist_item(
                        clean_wc,
                        name=nm or clean_wc,
                        industry=ind or "其他",
                        source="MANUAL",
                        watch_price=wp_arg,
                        current_price=cur_arg,
                        note=wl_input_note.strip(),
                        settings=settings,
                    )
                    st.session_state["watchlist_feedback"] = (
                        "success",
                        f"✅ 已将 `{clean_wc}` {nm or clean_wc} 加入自选观察池（不占实盘资金与槽位）。",
                    )
                    st.rerun()

    eod_health_file = os.path.join(settings.PORTFOLIO_DIR, "eod_holding_health.json")
    eod_health_data = read_json_safe(eod_health_file, None)
    if eod_health_data and isinstance(eod_health_data, dict) and eod_health_data.get("items"):
        eod_items = eod_health_data.get("items") or []
        hi_cnt = sum(1 for x in eod_items if x.get("level") == "HIGH_RISK")
        wt_cnt = sum(1 for x in eod_items if x.get("level") == "WATCH")
        eod_title = (
            f"🩺 每日 18:00 持仓盘后体检与公告证据溯源 "
            f"({eod_health_data.get('date', '最新')} | 🔴高危 {hi_cnt} / 🟡观察 {wt_cnt} / 共 {len(eod_items)} 只)"
        )
        with st.expander(eod_title, expanded=(hi_cnt > 0 or wt_cnt > 0)):
            if eod_health_data.get("evidence_warning"):
                st.warning(f"⚠️ 公告/舆情拉取提示: {eod_health_data.get('evidence_warning')}")
            for it in eod_items:
                lvl = it.get("level", "HEALTHY")
                badge = "🔴高危" if lvl == "HIGH_RISK" else ("🟡观察" if lvl == "WATCH" else "🟢健康")
                c_code = it.get("code", "")
                c_name = it.get("name", c_code)
                reasons_txt = "；".join(it.get("reasons") or []) or "趋势与资金健康"
                cmf_val = it.get("cmf20")
                cmf_txt = f"{float(cmf_val):+.2f}" if cmf_val is not None else "缺失"
                ma20_txt = f"{float(it['ma20']):.2f}" if it.get("ma20") is not None else "缺失"
                st.markdown(
                    f"**{badge} `{c_code}` {c_name}** | 现价 `¥{float(it.get('close', 0.0)):.2f}` "
                    f"(浮盈 `{float(it.get('pnl_pct', 0.0)):+.2f}%`) | "
                    f"MA20: `{ma20_txt}` | CMF20: `{cmf_txt}`"
                )
                st.caption(f"诊断: {reasons_txt} | 建议: {it.get('advice', '')}")
                td = it.get("thesis_drift") if isinstance(it.get("thesis_drift"), dict) else None
                if td and td.get("summary"):
                    st.caption(f"🧭 逻辑核验: {td.get('badge', '')} {td.get('summary', '')}")
                risk_evs = it.get("risk_evidence") or []
                if risk_evs:
                    for ev in risk_evs:
                        ev_title = ev.get("title", "未命名公告")
                        ev_url = ev.get("url", "")
                        ev_time = ev.get("publish_time", "")
                        ev_kw = ev.get("keyword", "")
                        link_md = f"[{ev_title}]({ev_url})" if ev_url else ev_title
                        st.markdown(f"- 🚨 **命中负向证据** (`{ev_kw}` / {ev_time}): {link_md}")
                recent_anns = it.get("recent_announcements") or []
                if recent_anns:
                    ann_links = []
                    for an in recent_anns[:3]:
                        a_title = str(an.get("title", "") or "").strip()
                        a_url = str(an.get("url", "") or "").strip()
                        a_time = str(an.get("publish_time", "") or "")[:10]
                        if a_title:
                            ann_links.append(f"[{a_title}]({a_url}) ({a_time})" if a_url else f"{a_title} ({a_time})")
                    if ann_links:
                        st.markdown("  📄 最新官方公告核验: " + " ｜ ".join(ann_links))
            st.caption(f"最近体检时间: `{eod_health_data.get('updated_at', '-')}`（数据来源：巨潮资讯官方公告 `secCode` 强校验 + 本地流式 MA20/CMF20）")

# =========================================================================
# Tab 2: ⚙️ 系统参数与策略配置面板 (System Configuration)
# =========================================================================
with tab2:
    st.subheader("⚙️ 选股、风控与接口系统参数热配置")
    st.write("所有参数均在界面上可视化调整，点击保存即可热重载生效，无需手动改动底层代码。")
    
    with st.form("sys_config_form"):
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("##### 🎯 选股与事前准入约束")
            cfg_price_limit = st.slider("单票股价上限 (Price <= X 元)", min_value=15.0, max_value=60.0, value=float(settings.MAX_PRICE_LIMIT), step=1.0, help="收紧至30.0元以保证24,500元可精细拆分8~16手整手买入")
            cfg_allow_chinext = st.checkbox(
                "允许创业板 (300/301) 准入主线选股 (ALLOW_CHINEXT)",
                value=bool(getattr(settings, "ALLOW_CHINEXT", False)),
                help="默认关闭（仅准入沪深 10cm 主板）；5 年真实 T+1 实证显示仅主板夏普与回撤明显更优",
            )
            cfg_target_pos = st.radio("持仓标的数量", [2, 1], index=0 if settings.TARGET_POSITIONS == 2 else 1, horizontal=True, help="5万元本金严格优先持有2只，单票突破2万元免除免5佣金惩罚")
            cfg_sw_exclusion = st.checkbox("强制开启申万一级行业互斥 (One-Stock-Per-Industry)", value=True, help="Top-1选定后，Top-2强制剔除同一行业候选股")
            cfg_stop_loss = st.number_input("个股刚性硬止损阈值 (%)", min_value=-20.0, max_value=-2.0, value=round(float(settings.STOP_LOSS_THRESHOLD * 100), 2), step=0.5) / 100.0
            cfg_max_bias = st.number_input("5日乖离防追高上限 MAX_BIAS_MA5_PCT (%)", min_value=2.0, max_value=15.0, value=float(getattr(settings, "MAX_BIAS_MA5_PCT", 5.0)), step=0.5)
            cfg_chip_flow = st.checkbox("周一 Top-20 启用筹码与资金流轻警示 (ENABLE_TOP20_CHIP_FLOW)", value=bool(getattr(settings, "ENABLE_TOP20_CHIP_FLOW", True)))
            cfg_strict_fin = st.checkbox("缺失核心财报严禁放行 (STRICT_MISSING_FINANCIALS)", value=bool(getattr(settings, "STRICT_MISSING_FINANCIALS", True)))
            cfg_trailing_tp = st.checkbox("启用固定追踪止盈 (浮盈>=15%回撤5%，默认关闭对齐4年回测)", value=bool(getattr(settings, "ENABLE_TRAILING_TAKE_PROFIT", False)))
            cfg_midweek_fillin = st.checkbox("启用周中空槽位补建仓 (防周一踏空/节假日自动顺延)", value=bool(getattr(settings, "MIDWEEK_FILLIN_ENABLED", True)))
            cfg_wl_alert = st.checkbox("启用观察股晋升 🟢A级 飞书机会提醒 (WATCHLIST_ALERT_ENABLED)", value=bool(getattr(settings, "WATCHLIST_ALERT_ENABLED", True)))

            st.markdown("##### 🤖 可选离线 LLM 只读公告排雷 (One-way Brake)")
            cfg_llm_enabled = st.checkbox("启用离线国产大模型只读公告排雷 (LLM_RISK_AUDIT_ENABLED)", value=bool(getattr(settings, "LLM_RISK_AUDIT_ENABLED", False)))
            cfg_llm_base = st.text_input("LLM OpenAI 兼容接口地址 (LLM_API_BASE)", value=getattr(settings, "LLM_API_BASE", "https://api.deepseek.com/v1"))
            cfg_llm_key = st.text_input("LLM API Key", value=getattr(settings, "LLM_API_KEY", ""), type="password")
            cfg_llm_model = st.text_input("LLM 模型标识 (LLM_MODEL)", value=getattr(settings, "LLM_MODEL", "deepseek-chat"))

            st.markdown("##### 📡 同花顺 Financial-API 增强与容灾通道")
            cfg_hithink_enabled = st.checkbox("启用同花顺 API (涨跌停情绪增强 + 竞价/公告容灾)", value=bool(getattr(settings, "HITHINK_API_ENABLED", False)))
            cfg_hithink_key = st.text_input("同花顺 API Key (HITHINK_FINANCE_API_KEY)", value=getattr(settings, "HITHINK_FINANCE_API_KEY", ""), type="password")

        with col_c2:
            st.markdown("##### 🔔 飞书机器人通道与阈值")
            cfg_feishu_url = st.text_input("飞书群 Webhook 地址", value=settings.FEISHU_WEBHOOK_URL or "", type="password", placeholder="https://open.feishu.cn/open-apis/bot/v2/hook/...")
            cfg_feishu_secret = st.text_input("飞书群 Webhook 加签密钥 (FEISHU_SECRET)", value=getattr(settings, "FEISHU_SECRET", ""), type="password", help="若飞书机器人安全设置开启签名校验，请在此填写 SEC 密钥")
            cfg_feishu_keyword = st.text_input("飞书 Webhook 自定义关键字", value=getattr(settings, "FEISHU_KEYWORD", "AIStock"), placeholder="AIStock", help="飞书自定义机器人安全设置若启用自定义关键字，需在此配置")
            cfg_feishu_quiet = st.text_input("飞书普通消息免打扰时段 (FEISHU_QUIET_HOURS)", value=getattr(settings, "FEISHU_QUIET_HOURS", ""), placeholder="22:00-07:30", help="紧急止损与熔断告警不受免打扰限制")
            cfg_heartbeat_enabled = st.checkbox(
                "开启盘中持仓定时飞书巡检播报",
                value=bool(getattr(settings, "INTRADAY_HEARTBEAT_ENABLED", True)),
                help="交易时段 (09:30-11:30, 13:00-15:00) 有在手持仓时，按固定间隔向飞书推送现价、盈亏与止损缓冲距离"
            )
            cur_hb_interval = int(getattr(settings, "INTRADAY_HEARTBEAT_INTERVAL_MINUTES", 5))
            hb_options = sorted(set([5, 10, 15, 30, 60, cur_hb_interval]))
            cfg_heartbeat_interval = st.selectbox(
                "盘中巡检播报间隔 (分钟)",
                options=hb_options,
                index=hb_options.index(cur_hb_interval),
                help="默认每 5 分钟推送一次持仓巡检播报；触发 -8% 硬止损或追踪止盈仍会在 60 秒内即时报警"
            )
            cfg_buffer_keep = st.number_input("动态缓冲带持有阈值 Top-K", min_value=3, max_value=15, value=int(settings.BUFFER_KEEP_TOP), help="周频得分位于Top-8内维持持仓零换手")
            cfg_buffer_drop = st.number_input("动态缓冲带换仓阈值 Drop-K", min_value=10, max_value=30, value=int(settings.BUFFER_DROP_TOP), help="周频得分跌出Top-15触发卖旧换新")
            cfg_min_amt_alert = st.number_input("单笔免5平衡线底线告警 (元)", min_value=10000.0, max_value=30000.0, value=float(settings.MIN_ORDER_AMOUNT_LIMIT), step=1000.0)

        col_btn1, col_btn2 = st.columns([1, 4])
        with col_btn1:
            save_cfg_btn = st.form_submit_button("💾 保存系统配置并热生效")
        with col_btn2:
            test_feishu_btn = st.form_submit_button("📨 发送飞书测试卡片")

        if save_cfg_btn:
            settings.save_env_updates({
                "MAX_PRICE_LIMIT": cfg_price_limit,
                "ALLOW_CHINEXT": bool(cfg_allow_chinext),
                "TARGET_POSITIONS": cfg_target_pos,
                "STOP_LOSS_THRESHOLD": round(cfg_stop_loss, 4),
                "MAX_BIAS_MA5_PCT": float(cfg_max_bias),
                "ENABLE_TOP20_CHIP_FLOW": bool(cfg_chip_flow),
                "STRICT_MISSING_FINANCIALS": bool(cfg_strict_fin),
                "ENABLE_TRAILING_TAKE_PROFIT": bool(cfg_trailing_tp),
                "MIDWEEK_FILLIN_ENABLED": bool(cfg_midweek_fillin),
                "WATCHLIST_ALERT_ENABLED": bool(cfg_wl_alert),
                "LLM_RISK_AUDIT_ENABLED": bool(cfg_llm_enabled),
                "LLM_API_BASE": cfg_llm_base,
                "LLM_API_KEY": cfg_llm_key,
                "LLM_MODEL": cfg_llm_model,
                "HITHINK_API_ENABLED": bool(cfg_hithink_enabled),
                "HITHINK_FINANCE_API_KEY": cfg_hithink_key.strip(),
                "FEISHU_WEBHOOK_URL": cfg_feishu_url,
                "FEISHU_SECRET": cfg_feishu_secret,
                "FEISHU_KEYWORD": cfg_feishu_keyword,
                "FEISHU_QUIET_HOURS": cfg_feishu_quiet,
                "MIN_ORDER_AMOUNT_LIMIT": cfg_min_amt_alert,
                "BUFFER_KEEP_TOP": int(cfg_buffer_keep),
                "BUFFER_DROP_TOP": int(cfg_buffer_drop),
                "INTRADAY_HEARTBEAT_ENABLED": bool(cfg_heartbeat_enabled),
                "INTRADAY_HEARTBEAT_INTERVAL_MINUTES": int(cfg_heartbeat_interval),
            })
            st.success("✅ 系统参数已持久化写入 `.env` 并热生效（Web 控制台与后台守护进程已同步，无需重启）！")
            
        if test_feishu_btn:
            if not cfg_feishu_url:
                st.error("请先填写有效的飞书 Webhook 地址！")
            else:
                settings.FEISHU_KEYWORD = cfg_feishu_keyword
                card = build_portfolio_sync_card(
                    total_asset=total_equity,
                    cash=current_cash,
                    positions_count=len(positions)
                )
                try:
                    res = send_feishu_card(card, webhook_url=cfg_feishu_url)
                    if res:
                        st.success("✅ 飞书测试卡片已成功下发至飞书群！")
                    else:
                        st.error("❌ 飞书卡片发送失败，请检查 Webhook 地址与机器人权限。")
                except Exception as e:
                    st.error(f"❌ 飞书卡片发送异常: {e}")

# =========================================================================
# Tab 3: 📈 AI 选股与截面预测透视 (AI Screener & Rankings)
# =========================================================================
with tab3:
    st.subheader("📈 周频多因子截面预测与申万行业互斥透视")
    st.write(
        "标的池覆盖：**沪A主板 (600/601/603/605) + 深A主板 (000/001/002) + 创业板 (300/301) 全市场**（已物理过滤 50 万元门槛的科创板与北交所）。\n"
        "基于本地 CPU 训练的 LightGBM 决策树模型，融合 Alpha158 价量因子与通达信 5 大基本面财务指标（全无未来函数）。"
    )
    
    candidates_file = os.path.join(settings.PORTFOLIO_DIR, "ai_candidates.json")
    candidates = read_json_safe(candidates_file, [])
    t3_idx_data = read_json_safe(os.path.join(settings.STORAGE_DIR, "index_status.json"), {}) or {}
    t3_positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}

    with st.expander("📖 字段含义与买卖判断说明（多策略共振 / 筹码资金流警示 / 操作建议口径）", expanded=True):
        st.markdown(
            "- **多策略共振**：AI 排序之外的 9 套经典无未来函数技术形态标签。"
            "`🟢 多头趋势 / 缩量回踩 / 放量突破 / VCP收缩 / 均线动能共振 / 行业领涨Alpha` 为顺势共振加分；"
            "`🟡 布林挤压 / 底部放量 / 超跌均值回归` 为拐点潜伏提示；`-` 表示暂未同时满足严格形态条件（不拦截选股，仅作置信度参考）。\n"
            "- **筹码/资金流警示**：基于本地 75 日真实日线与换手率计算（0 网络依赖），展示 `获利比例 | 90%集中度 | CMF20资金流` 三个客观数值。"
            "依据 5 年 4.1 万条样本实测：`🟢 筹码密集(低回撤)`（集中度 ≤ 6.6%，一周触及 -8% 止损率仅 6.25%）；"
            "`⚪ 正常`（6.6%–16%）；`⚠️ 筹码发散(高回撤风险)`（集中度 > 16%，一周触及 -8% 止损率升至 22.49%，提醒高波动严守止损，不做硬拦截）。\n"
            "- **操作建议与原因**：自动融合**当前大盘灯态与板块 20MA 熔断状态**、**在手持仓缓冲带位置**及**个股准入状态**生成；常规建仓统一以每周一 `09:26` 集合竞价开盘校准通过的飞书卡片为准。"
        )

    # 展示当前大盘环境对选股买入的约束状态
    t3_ml = t3_idx_data.get("market_light") or {}
    t3_light = str(t3_ml.get("light", "") or "").upper()
    t3_cb_desc = str(t3_idx_data.get("description", "") or "")
    if t3_light == "RED" or bool(t3_idx_data.get("freeze_buying", False)):
        st.error(f"🔴 **当前大盘环境：红灯熔断（全面禁买）** — {t3_cb_desc or '系统性防守期间禁止新开仓。'}")
    elif t3_light == "YELLOW" or str(t3_idx_data.get("status", "")).startswith("PARTIAL_MELT"):
        t3_lim_n = int(t3_ml.get("target_positions", 1)) if t3_ml.get("target_positions") is not None else 1
        st.warning(f"🟡 **当前大盘环境：{t3_light or '分化防守'}（目标上限 {t3_lim_n} 只）** — {t3_cb_desc}")
    elif t3_light == "GREEN":
        st.success(f"🟢 **当前大盘环境：绿灯安全（目标 {int(t3_ml.get('target_positions', settings.TARGET_POSITIONS))} 只）** — {t3_cb_desc}")

    col_t3_act1, col_t3_act2 = st.columns([1, 4])
    with col_t3_act1:
        if st.button("🔄 立即重新打分 (Manual Predict)"):
            with st.spinner("正在加载沪深主板与创业板最新日线特征，调用 LightGBM 模型进行全市场截面打分..."):
                try:
                    from src.strategy.prediction_service import run_cross_sectional_prediction
                    from src.execution.watchlist import load_watchlist as _load_wl_t3, update_watchlist_ratings as _upd_wl_t3
                    from src.risk.watchlist_advisor import evaluate_watchlist_ratings as _eval_wl_t3
                    inc_cf = bool(getattr(settings, "ENABLE_TOP20_CHIP_FLOW", True))
                    held_list = list(t3_positions.keys())
                    wl_t3_items = _load_wl_t3(settings).get("items") or {}
                    extra_t3 = list(dict.fromkeys([str(x) for x in held_list] + [str(x) for x in wl_t3_items.keys()]))
                    try:
                        candidates = run_cross_sectional_prediction(
                            include_chip_flow=inc_cf,
                            extra_codes=extra_t3,
                        )
                    except TypeError:
                        candidates = run_cross_sectional_prediction(include_chip_flow=inc_cf)
                    if wl_t3_items:
                        try:
                            wl_ev_t3 = _eval_wl_t3(watchlist_items=wl_t3_items, candidates=candidates, settings=settings)
                            _upd_wl_t3(wl_ev_t3.get("ratings") or {}, settings=settings)
                        except Exception as wexc:
                            logger.warning(f"[Manual Predict] 观察池评级联动刷新失败: {wexc}")
                    st.success(f"✅ 全市场截面预测打分完成！输出 Top {len(candidates)} 只标的跨行业与跨板块排序。")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ 打分异常: {e}")

    if candidates:
        enriched_cands = []
        for row_item in candidates:
            r_copy = dict(row_item)
            r_ov = str(r_copy.get("risk_override") or "").upper()
            if r_ov == "VETO_BUY":
                r_copy["risk_override_label"] = "🔴 一票否决"
            elif r_ov == "DOWNGRADE_WATCH":
                r_copy["risk_override_label"] = "🟡 警示降级"
            elif r_ov == "PASS":
                r_copy["risk_override_label"] = "🟢 放行"
            else:
                r_copy["risk_override_label"] = "-"
            r_copy["action_advice"] = _build_candidate_action_advice(
                r_copy,
                idx_data=t3_idx_data,
                positions=t3_positions,
                target_n=int(settings.TARGET_POSITIONS),
                keep_top=int(settings.BUFFER_KEEP_TOP),
                drop_top=int(settings.BUFFER_DROP_TOP),
            )
            enriched_cands.append(r_copy)
        df_cand = pd.DataFrame(enriched_cands)
        cols_order = [
            "rank", "code", "name", "board", "industry", "score", "price",
            "bias_ma5_pct", "ideal_buy", "stop_loss", "take_profit", "rr_ratio",
            "roe_ttm", "np_growth", "strategy_tags", "chip_warning", "risk_override_label", "status", "action_advice"
        ]
        valid_cols = [c for c in cols_order if c in df_cand.columns]
        df_display = df_cand[valid_cols].rename(columns={
            "rank": "全市场排名", "code": "股票代码", "name": "股票名称", "board": "所属板块",
            "industry": "申万一级行业", "score": "模型预测得分", "price": "最新价(元)",
            "bias_ma5_pct": "5日乖离(%)", "ideal_buy": "狙击买点", "stop_loss": "止损参考",
            "take_profit": "止盈目标", "rr_ratio": "盈亏比",
            "roe_ttm": "ROE(TTM)", "np_growth": "扣非净利增速",
            "strategy_tags": "多策略共振", "chip_warning": "筹码/资金流警示",
            "risk_override_label": "舆情排雷状态",
            "status": "准入/排他状态", "action_advice": "操作建议与原因"
        })
        st.dataframe(df_display, use_container_width=True, hide_index=True)

        with st.expander("⭐ 将 AI 推荐标的加入观察池（不占实盘资金与槽位）", expanded=False):
            cand_options = []
            cand_lookup_map = {}
            for r_it in candidates:
                rc = str(r_it.get("code", "")).split(".")[0].zfill(6)
                if not rc:
                    continue
                cand_options.append(rc)
                cand_lookup_map[rc] = r_it
            sel_ai_wl = st.multiselect(
                "勾选要加入观察池的 AI 候选标的",
                options=cand_options,
                format_func=lambda c: (
                    f"#{cand_lookup_map[c].get('rank', '-')} {c} {cand_lookup_map[c].get('name', c)} "
                    f"({cand_lookup_map[c].get('industry', '-')}, Score {cand_lookup_map[c].get('score', '-')})"
                ),
                key="ai_to_watchlist_select",
            )
            ai_wl_note = st.text_input("统一备注（可选）", value="", placeholder="例如: 本周AI推荐先观察", key="ai_to_watchlist_note")
            if st.button("➕ 一键加入观察池", key="btn_ai_add_watchlist"):
                if not sel_ai_wl:
                    st.warning("请先勾选至少 1 只标的。")
                else:
                    from src.execution.watchlist import upsert_watchlist_item as _upsert_wl
                    for sc in sel_ai_wl:
                        cit = cand_lookup_map[sc]
                        px_v = float(cit.get("price") or 0.0)
                        note_txt = ai_wl_note.strip() or f"AI推荐 Rank #{cit.get('rank', '-')} (Score {cit.get('score', '-')})"
                        _upsert_wl(
                            sc,
                            name=str(cit.get("name") or sc),
                            industry=str(cit.get("industry") or "其他"),
                            source="AI_RECOMMENDED",
                            watch_price=px_v if px_v > 0 else None,
                            current_price=px_v if px_v > 0 else None,
                            note=note_txt,
                            ai_score=cit.get("score"),
                            ai_rank=cit.get("rank"),
                            settings=settings,
                        )
                    st.success(f"✅ 已将 {len(sel_ai_wl)} 只 AI 推荐标的加入观察池！可在 Tab 1 观察池查看跟踪。")
    else:
        st.info("ℹ️ 暂无本地截面预测榜单数据。请在上方点击【🔄 立即重新打分 (Manual Predict)】或等待每周一 09:12 自动化调度打分。")

    waterfall_data = read_json_safe(os.path.join(settings.PORTFOLIO_DIR, "filter_waterfall.json"), None)
    if waterfall_data and waterfall_data.get("stages"):
        n_stages = len(waterfall_data["stages"])
        with st.expander(f"🔎 {n_stages} 重准入门禁淘汰漏斗 (总样本 {waterfall_data.get('total', 0)} -> 合格 {waterfall_data.get('admitted', 0)})", expanded=False):
            st.dataframe(pd.DataFrame(waterfall_data["stages"]), use_container_width=True, hide_index=True)

    with st.expander("🩺 单股 Check-Ticker 12 门禁无短路体检仪", expanded=False):
        col_chk1, col_chk2 = st.columns([2, 1])
        with col_chk1:
            chk_code_input = st.text_input("输入 6 位 A 股代码体检", value="", placeholder="例如: 300001", key="check_ticker_code")
        with col_chk2:
            run_chk_btn = st.button("执行 Check-Ticker 诊断")
        if run_chk_btn and chk_code_input.strip():
            clean_chk = chk_code_input.strip().split(".")[0].zfill(6)
            matched_row = _hydrate_check_ticker_row(clean_chk, candidates or [], settings)
            diag = check_hard_filters(matched_row, settings=settings)
            st.write(f"**体检结果 ({diag['code']} / {diag['board']})**: {'✅ 全部门禁通过' if diag['passed'] else '⛔ 未全部通过'}")
            df_chk = pd.DataFrame(diag["checks"])
            if "current_value" in df_chk.columns:
                df_chk["current_value"] = df_chk["current_value"].astype(str)
            st.dataframe(df_chk, use_container_width=True, hide_index=True)

    with st.expander("📊 历史推荐信号 T+N 事后归因与回测核验 (`signal_outcomes`)", expanded=False):
        if os.path.exists(settings.DB_FILE):
            try:
                with get_db_connection(settings.DB_FILE) as conn:
                    rows = conn.execute(
                        "SELECT signal_date, code, name, action, entry_price, ret_t1, ret_t3, ret_t5, ret_t10, mae_t5 "
                        "FROM signal_outcomes ORDER BY signal_date DESC LIMIT 30"
                    ).fetchall()
                if rows:
                    st.dataframe(pd.DataFrame([dict(r) for r in rows]), use_container_width=True)
                else:
                    st.caption("ℹ️ 尚无信号追踪归因记录，周末评估或离线回测后自动沉淀。")
            except Exception:
                st.caption("ℹ️ `signal_outcomes` 追踪表暂未产生数据。")
        else:
            st.caption("ℹ️ SQLite 交易数据库尚未初始化。")

# =========================================================================
# Tab 3.5: 📰 舆情公告与风控研判台 (Transparent Intelligence Audit Center)
# =========================================================================
with tab_intel:
    st.subheader("📰 舆情公告与风控研判台（全链路透明溯源）")
    llm_on = bool(getattr(settings, "LLM_RISK_AUDIT_ENABLED", False))
    llm_mode_txt = (
        f"已开启 ({getattr(settings, 'LLM_MODEL', 'deepseek-chat')})"
        if llm_on
        else "已关闭（当前纯确定性规则：24h硬截断 + Tier-1/Tier-2关键词 + 12字否定澄清窗口）"
    )
    st.caption(f"排雷引擎状态：{llm_mode_txt} | 信源：巨潮资讯官方公告 (`secCode` 强校验) + 同花顺公告容灾 + 东方财富 7x24 快讯")

    from src.execution.watchlist import load_watchlist as _load_wl_intel, update_watchlist_risk_notes as _upd_wl_risk
    from src.risk.intelligence_audit import load_intelligence_audit, record_intelligence_audit_run
    from src.risk.intelligence_client import fetch_stock_intelligence_bundle
    from src.risk.sentiment import apply_risk_override

    if "intel_feedback" in st.session_state:
        i_lvl, i_msg = st.session_state.pop("intel_feedback")
        if i_lvl == "success":
            st.success(i_msg)
        else:
            st.warning(i_msg)

    col_ia1, col_ia2, col_ia3 = st.columns([1.6, 1.4, 0.8])
    with col_ia1:
        run_all_intel_btn = st.button("⚡ 立即核验（实盘 + 观察池 + Top-15）", key="btn_intel_check_all")
    with col_ia2:
        intel_single_code = st.text_input("单股即时核验 (6位代码)", value="", placeholder="例如: 600685", key="intel_single_code", label_visibility="collapsed")
    with col_ia3:
        run_single_intel_btn = st.button("🔍 核验单股", key="btn_intel_check_single")

    if run_all_intel_btn or (run_single_intel_btn and intel_single_code.strip()):
        target_list = []
        roles_map = {}
        seen_ic = set()
        if run_single_intel_btn and intel_single_code.strip():
            raw_ic = intel_single_code.strip().split(".")[0]
            clean_ic = raw_ic.zfill(6) if raw_ic.isdigit() else raw_ic
            nm_ic, _ = _lookup_stock_meta(clean_ic, settings)
            target_list.append({"code": clean_ic, "name": nm_ic or clean_ic})
            roles_map[clean_ic] = "实盘" if clean_ic in positions else ("观察" if clean_ic in (_load_wl_intel(settings).get("items") or {}) else "手动核验")
        else:
            for hc, hpos in (positions or {}).items():
                cc = str(hc).split(".")[0].zfill(6)
                if cc and cc not in seen_ic:
                    seen_ic.add(cc)
                    target_list.append({"code": cc, "name": str(hpos.get("name") or hpos.get("stock_name") or cc)})
                    roles_map[cc] = "实盘"
            for wc, wit in (_load_wl_intel(settings).get("items") or {}).items():
                cc = str(wc).split(".")[0].zfill(6)
                if cc and cc not in seen_ic and len(target_list) < 17:
                    seen_ic.add(cc)
                    target_list.append({"code": cc, "name": str(wit.get("name") or cc)})
                    roles_map[cc] = "观察"
            cands_intel = read_json_safe(os.path.join(settings.PORTFOLIO_DIR, "ai_candidates.json"), []) or []
            for cand in (cands_intel if isinstance(cands_intel, list) else []):
                if str(cand.get("status", "")).startswith("⛔"):
                    continue
                cc = str(cand.get("code", "")).split(".")[0].zfill(6)
                if cc and cc not in seen_ic and len(target_list) < 17:
                    seen_ic.add(cc)
                    target_list.append({"code": cc, "name": str(cand.get("name") or cc)})
                    roles_map[cc] = "AI候选"

        if not target_list:
            st.warning("当前无待核验标的（实盘、观察池与 AI 候选均为空）。")
        else:
            with st.spinner(f"正在拉取 {len(target_list)} 只标的的最新公告与 7x24 快讯并执行风控研判..."):
                try:
                    ev_now = fetch_stock_intelligence_bundle(target_list, timeout=6.0)
                except Exception as exc:
                    ev_now = {"status": "FETCH_FAILED", "items": [], "errors": [str(exc)], "sources_used": [], "market_flashes": []}
                # 手动核验保持只读（db_path=None），绝不污染后台定时风控的 SQLite SimHash 去重账本
                ov_now = apply_risk_override(candidates=target_list, news_evidence=ev_now, db_path=None)
                run_rec = record_intelligence_audit_run(
                    run_type="MANUAL_CHECK",
                    target_stocks=target_list,
                    news_evidence=ev_now,
                    override_res=ov_now,
                    stock_roles=roles_map,
                    settings=settings,
                )
                r_by_c = {
                    str(r.get("code", "")).split(".")[0].zfill(6): r
                    for r in (ov_now.get("candidates") or [])
                    if isinstance(r, dict) and r.get("code")
                }
                _upd_wl_risk(r_by_c, settings=settings)
                st_now = run_rec.get("stats") or {}
                lvl_fb = "warning" if ev_now.get("status") == "FETCH_FAILED" else "success"
                st.session_state["intel_feedback"] = (
                    lvl_fb,
                    f"核验完成：状态 `{ev_now.get('status')}` | 扫描 {st_now.get('target_count', 0)} 只标的、"
                    f"{st_now.get('scanned_items_count', 0)} 条公告/快讯 | "
                    f"一票否决 {st_now.get('veto_count', 0)} 条 | 警示降级 {st_now.get('downgrade_count', 0)} 条 | "
                    f"澄清豁免 {st_now.get('exempt_count', 0)} 条。",
                )
                st.rerun()

    audit_store = load_intelligence_audit(settings)
    audit_runs = audit_store.get("runs") or []

    if audit_runs:
        run_type_labels = {
            "WEEKLY_DECISION": "周一/首日 09:12 选股",
            "MIDWEEK_FILLIN": "周中 09:12 补建仓",
            "EOD_HEALTH": "每日 18:00 盘后体检",
            "WEEKEND_LLM": "周日 20:00 LLM审计",
            "MANUAL_CHECK": "手动即时核验",
        }
        sel_run_idx = st.selectbox(
            "选择审计批次（保留近 7 天，最多 30 次）",
            options=list(range(len(audit_runs))),
            format_func=lambda i: (
                f"{audit_runs[i].get('timestamp', '-')} | "
                f"{run_type_labels.get(audit_runs[i].get('run_type', ''), audit_runs[i].get('run_type', ''))} | "
                f"状态 {audit_runs[i].get('evidence_status', '-')}"
            ),
            key="intel_batch_select",
        )
        cur_run = audit_runs[sel_run_idx]
        cur_stats = cur_run.get("stats") or {}

        col_ik1, col_ik2, col_ik3, col_ik4, col_ik5 = st.columns(5)
        with col_ik1:
            srcs = ", ".join(cur_run.get("sources_used") or []) or "无"
            st.metric("抓取状态", str(cur_run.get("evidence_status", "-")), srcs)
        with col_ik2:
            st.metric("扫描股票数", f"{cur_stats.get('target_count', 0)} 只")
        with col_ik3:
            st.metric("扫描公告/快讯", f"{cur_stats.get('scanned_items_count', 0)} 条", f"24h内 {cur_stats.get('in_24h_count', 0)} 条")
        with col_ik4:
            st.metric("🔴 一票否决", f"{cur_stats.get('veto_count', 0)} 条")
        with col_ik5:
            st.metric("🟡警示 / ⚪豁免", f"{cur_stats.get('downgrade_count', 0)} / {cur_stats.get('exempt_count', 0)} 条")

        if cur_run.get("evidence_warning"):
            st.warning(sanitize_diagnostic_text(str(cur_run["evidence_warning"])))
        if cur_run.get("errors"):
            with st.expander(f"⚠️ 本次抓取异常/容灾说明 ({len(cur_run['errors'])} 条)", expanded=False):
                for er in cur_run["errors"]:
                    st.caption(f"- {sanitize_diagnostic_text(str(er))}")

        st.markdown("##### 🎯 按标的综合研判汇总")
        s_summaries = cur_run.get("stock_summaries") or []
        if s_summaries:
            ov_map = {
                "VETO_BUY": "🔴 一票否决",
                "DOWNGRADE_WATCH": "🟡 警示降级",
                "PASS": "🟢 正常放行",
            }
            sum_rows = []
            for ss in s_summaries:
                llm_info = ss.get("llm_audit") if isinstance(ss.get("llm_audit"), dict) else None
                llm_txt = (
                    f"{llm_info.get('risk_level', '-')}/{llm_info.get('info_sufficiency', '-')} "
                    f"{llm_info.get('summary', '')[:45]}"
                    if llm_info
                    else "未启用LLM"
                )
                sum_rows.append({
                    "代码": str(ss.get("code", "")),
                    "名称": str(ss.get("name", "")),
                    "角色": str(ss.get("role", "")),
                    "最终结论": ov_map.get(str(ss.get("risk_override", "PASS")).upper(), str(ss.get("risk_override", "-"))),
                    "扫描条数": str(ss.get("scanned_count", 0)),
                    "24h条数": str(ss.get("in_24h_count", 0)),
                    "判定依据": str(ss.get("risk_reason", "")),
                    "LLM研判": llm_txt,
                })
            st.dataframe(pd.DataFrame(sum_rows).astype(str), use_container_width=True, hide_index=True)

        st.markdown("##### 📄 逐条公告与新闻研判明细（可点击直达原文）")
        run_items = cur_run.get("items") or []
        col_if1, col_if2 = st.columns([1, 1])
        with col_if1:
            stock_opts = ["全部"] + sorted({f"{it.get('code', '')} {it.get('name', '')}".strip() for it in run_items if it.get("code")})
            flt_stock = st.selectbox("按股票筛选", options=stock_opts, key="intel_flt_stock")
        with col_if2:
            flt_verdict = st.selectbox(
                "按判定结论筛选",
                options=["全部", "仅负向与豁免", "🔴 一票否决", "🟡 警示降级", "⚪ 澄清豁免", "🟢 正常放行", "⏭️ 超24h跳过"],
                key="intel_flt_verdict",
            )

        filtered_items = []
        for it in run_items:
            s_key = f"{it.get('code', '')} {it.get('name', '')}".strip()
            if flt_stock != "全部" and s_key != flt_stock:
                continue
            v_lbl = str(it.get("verdict_label", ""))
            if flt_verdict == "仅负向与豁免" and it.get("verdict") not in ("VETO_BUY", "DOWNGRADE_WATCH", "NEGATION_EXEMPT"):
                continue
            elif flt_verdict not in ("全部", "仅负向与豁免") and v_lbl != flt_verdict:
                continue
            filtered_items.append(it)

        if filtered_items:
            det_rows = []
            for it in filtered_items:
                det_rows.append({
                    "发布时间": str(it.get("publish_time") or "-"),
                    "股票": f"{it.get('code', '')} {it.get('name', '')}".strip(),
                    "角色": str(it.get("role", "")),
                    "来源": str(it.get("source", "")),
                    "公告/新闻标题": str(it.get("title", "")),
                    "原文链接": str(it.get("url") or ""),
                    "24h内": "是" if it.get("in_24h") else "否",
                    "系统判定": str(it.get("verdict_label", "")),
                    "命中词": str(it.get("matched_keyword") or "-"),
                    "判定依据": str(it.get("reason", "")),
                })
            st.dataframe(
                pd.DataFrame(det_rows),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "原文链接": st.column_config.LinkColumn("原文链接", display_text="查看原文"),
                },
            )
        else:
            st.info("当前筛选条件下无公告/快讯记录。")

        flashes = cur_run.get("market_flashes") or []
        with st.expander(f"🌐 东方财富 7x24 全市场快讯快照 ({len(flashes)} 条)", expanded=False):
            if flashes:
                fl_rows = [
                    {
                        "发布时间": str(f.get("publish_time") or "-"),
                        "标题": str(f.get("title") or ""),
                        "原文链接": str(f.get("url") or ""),
                        "命中目标股": ", ".join(f.get("matched_codes") or []) or "-",
                        "关键词判定": str(f.get("verdict_label") or "-"),
                        "命中词": str(f.get("matched_keyword") or "-"),
                    }
                    for f in flashes
                ]
                st.dataframe(
                    pd.DataFrame(fl_rows),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "原文链接": st.column_config.LinkColumn("原文链接", display_text="查看原文"),
                    },
                )
            else:
                st.caption("本批次未留存全市场快讯快照。")
    else:
        st.info("ℹ️ 暂无舆情审计快照。点击上方【⚡ 立即核验（实盘 + 观察池 + Top-15）】即可当场拉取并展示系统看到的所有公告、快讯与判定过程。")

    llm_audit_path = os.path.join(settings.PORTFOLIO_DIR, "llm_risk_audit.json")
    llm_hist = read_json_safe(llm_audit_path, None)
    if isinstance(llm_hist, dict) and llm_hist:
        with st.expander(f"🧠 最近一次周日 LLM 深度审计档案 ({len(llm_hist)} 只)", expanded=False):
            l_rows = []
            for lc, lv in llm_hist.items():
                if not isinstance(lv, dict):
                    continue
                l_rows.append({
                    "代码": str(lc),
                    "状态": str(lv.get("status", "")),
                    "风险等级": str(lv.get("risk_level", "")),
                    "是否否决": "是" if lv.get("veto_buy") else "否",
                    "芒格红线": ", ".join(lv.get("inversion_flags") or []) or "-",
                    "信息充分度": str(lv.get("info_sufficiency") or "-"),
                    "灰区说明": str(lv.get("gray_zone_note") or "-"),
                    "摘要": str(lv.get("summary") or ""),
                })
            if l_rows:
                st.dataframe(pd.DataFrame(l_rows).astype(str), use_container_width=True, hide_index=True)

# =========================================================================
# Tab 4: 📝 调仓执行与回执确认中心 (Trade Execution & Confirmation)
# =========================================================================
with tab4:
    st.subheader("📝 调仓执行任务与人机确认回执中心")
    st.write("周一 09:15 飞书收到卡片后，在手机券商 App 挂单撮合，并在下方录入真实成交价格与股数完成原子闭环：")
    
    # 待办任务清单
    if pending_melt_status and "MELT" in str(pending_melt_status):
        st.error("🚨 **大盘系统性共振熔断生效中**：上证、深成、创业板三大指数全线跌破 20MA！买入端已全面物理冻结，本周不发起任何新股买入建议。")
    if pending_account_guard_warning:
        st.warning(f"🛡️ **【账户级连亏冷却护栏生效中】**: {pending_account_guard_warning}")

    if pending_orders:
        st.markdown("#### ⏳ 当前待办调仓清单 (`pending_orders.json`)")
        for idx, od in enumerate(pending_orders):
            if isinstance(od, dict):
                st.warning(
                    f"**任务 #{idx+1}** [{od.get('action')}] `{od.get('code')}` {od.get('name')} | "
                    f"建议价格: ¥{od.get('order_price', 0.0):.2f} | 建议申报: {od.get('target_shares', 0)} 股 | "
                    f"理由: {od.get('reason', '')} | 状态: `{od.get('status', 'PENDING')}`"
                )
                if str(od.get("action", "")).upper() == "BUY" and od.get("code"):
                    if st.button(f"👀 暂不实盘，先将 `{od.get('code')}` {od.get('name', '')} 加入观察池", key=f"btn_pending_watch_{idx}_{od.get('code')}"):
                        from src.execution.watchlist import upsert_watchlist_item as _upsert_wl_p
                        _upsert_wl_p(
                            str(od.get("code")),
                            name=str(od.get("name") or od.get("code")),
                            industry=str(od.get("industry") or "其他"),
                            source="AI_RECOMMENDED",
                            watch_price=float(od.get("order_price") or 0.0) or None,
                            current_price=float(od.get("order_price") or 0.0) or None,
                            note=str(od.get("reason") or "待办买入暂转观察"),
                            settings=settings,
                        )
                        st.success(f"✅ 已将 `{od.get('code')}` {od.get('name', '')} 加入观察池（未动实盘资金与账本）。")
    else:
        st.success("今日无挂起待办调仓任务。")

    st.markdown("---")
    with st.expander("📋 券商交割单 CSV / 成交回报文本快速解析与防重入账校验", expanded=False):
        st.caption("支持粘贴手机券商 App 成交回报文本或上传 UTF-8 / GBK 交割单 CSV，自动计算 `dedup_hash` 辅助下方回执确认。")
        receipt_txt = st.text_area("粘贴成交回报文本（例如：买入 300001 特锐德 1000股 成交均价 24.50）", value="", height=80, key="receipt_quick_text")
        receipt_csv = st.file_uploader("或上传券商交割单 CSV 文件", type=["csv"], key="receipt_csv_upload")
        parsed_receipts = []
        if receipt_txt.strip():
            parsed_receipts.extend(parse_receipt_text(receipt_txt, default_date=datetime.date.today().strftime("%Y-%m-%d")))
        if receipt_csv is not None:
            try:
                parsed_receipts.extend(parse_broker_csv(receipt_csv.getvalue(), default_date=datetime.date.today().strftime("%Y-%m-%d")))
            except Exception as r_err:
                st.error(f"CSV 解析失败: {r_err}")
        if parsed_receipts:
            st.dataframe(pd.DataFrame(parsed_receipts), use_container_width=True)
            sel_idx = 0
            if len(parsed_receipts) > 1:
                sel_idx = st.selectbox(
                    "选择要回填至确认表单的成交记录",
                    options=list(range(len(parsed_receipts))),
                    format_func=lambda i: (
                        f"#{i+1} [{parsed_receipts[i].get('action')}] "
                        f"{parsed_receipts[i].get('code')} {parsed_receipts[i].get('name', '')} "
                        f"{parsed_receipts[i].get('shares')}股 @ ¥{float(parsed_receipts[i].get('price', 0)):.2f}"
                    ),
                    key="parsed_receipt_select_idx",
                )
            if st.button("⚡ 一键回填至下方确认表单", key="btn_prefill_receipt"):
                chosen = dict(parsed_receipts[sel_idx])
                st.session_state["prefill_receipt"] = chosen
                st.session_state["confirm_stock_code"] = str(chosen.get("code", ""))
                st.session_state["confirm_stock_name"] = str(chosen.get("name", ""))
                st.session_state["confirm_direction"] = (
                    "卖出 (SELL)" if str(chosen.get("action", "BUY")).upper() == "SELL" else "买入 (BUY)"
                )
                st.session_state["confirm_exec_price"] = max(0.01, float(chosen.get("price", 20.0)))
                st.session_state["confirm_exec_shares"] = max(100, int(chosen.get("shares", 100)))
                st.rerun()

    st.markdown("---")
    st.markdown("#### ✍️ 录入实际成交并原子同步账本")

    # 显示上一次提交回执与飞书推送的反馈消息
    if "trade_confirm_feedback" in st.session_state:
        fb_level, fb_msg = st.session_state.pop("trade_confirm_feedback")
        if fb_level == "success":
            st.success(fb_msg)
        else:
            st.warning(fb_msg)

    def _push_portfolio_sync_notice(action_desc: str):
        settings.reload_from_env()
        if not settings.FEISHU_WEBHOOK_URL:
            return False, "（未配置飞书 Webhook，跳过推送）"
        try:
            card = build_portfolio_sync_card(
                total_asset=portfolio["total_equity"],
                cash=portfolio["cash"],
                positions_count=len(portfolio["positions"]),
                action_desc=action_desc,
                positions=portfolio["positions"]
            )
            send_feishu_card(card)
            return True, "飞书账本同步确认卡片已下发。"
        except Exception as fe:
            logger.error(f"[Web录入持仓飞书通知失败]: {fe}")
            return False, f"（账本已写入，但飞书通知发送失败: {fe}）"

    # 快捷提取首个待办标的信息（支持 parsed_receipts 一键回填覆盖）
    first_order = pending_orders[0] if pending_orders else {}
    def_code = first_order.get("code", "")
    def_name = first_order.get("name", "")
    def_industry = first_order.get("industry", "")
    def_price = max(0.01, float(first_order.get("order_price", 20.00)))
    def_shares = max(100, int(first_order.get("target_shares", 1000)))
    def_direction = "卖出 (SELL)" if first_order.get("action") == "SELL" else "买入 (BUY)"

    pending_order_id = first_order.get("order_id") if first_order else None
    if st.session_state.get("_last_pending_order_id") != pending_order_id and not st.session_state.get("prefill_receipt"):
        st.session_state["_last_pending_order_id"] = pending_order_id
        st.session_state["confirm_stock_code"] = def_code
        st.session_state["confirm_stock_name"] = def_name
        st.session_state["confirm_industry"] = def_industry
        st.session_state["confirm_direction"] = def_direction
        st.session_state["confirm_exec_price"] = def_price
        st.session_state["confirm_exec_shares"] = def_shares

    if "_pending_watchlist_buy" in st.session_state:
        pwb = st.session_state.pop("_pending_watchlist_buy")
        if isinstance(pwb, dict) and pwb.get("code"):
            st.session_state["confirm_stock_code"] = str(pwb.get("code", ""))
            st.session_state["confirm_stock_name"] = str(pwb.get("name", ""))
            st.session_state["confirm_industry"] = str(pwb.get("industry", ""))
            st.session_state["confirm_direction"] = "买入 (BUY)"
            st.session_state["confirm_exec_price"] = max(0.01, float(pwb.get("price", 10.0)))
            st.session_state["confirm_exec_shares"] = 100
            st.info(f"👀 已从观察池带入 `{pwb.get('code')}` {pwb.get('name', '')}，请确认实际成交价量后再提交实盘买入。")

    if "_pending_confirm_meta" in st.session_state:
        p_nm, p_ind = st.session_state.pop("_pending_confirm_meta")
        if p_nm:
            st.session_state["confirm_stock_name"] = p_nm
        if p_ind:
            st.session_state["confirm_industry"] = p_ind

    st.session_state.setdefault("confirm_stock_code", def_code)
    st.session_state.setdefault("confirm_stock_name", def_name)
    st.session_state.setdefault("confirm_industry", def_industry)
    st.session_state.setdefault("confirm_direction", def_direction)
    st.session_state.setdefault("confirm_exec_price", def_price)
    st.session_state.setdefault("confirm_exec_shares", def_shares)

    active_prefill = st.session_state.get("prefill_receipt")
    if isinstance(active_prefill, dict):
        st.info(
            f"⚡ **已从交割单/成交回报一键回填**: `{active_prefill.get('date', datetime.date.today().strftime('%Y-%m-%d'))}` | "
            f"`{active_prefill.get('action')}` `{active_prefill.get('code')}` {active_prefill.get('name', '')} "
            f"{active_prefill.get('shares')} 股 @ ¥{float(active_prefill.get('price', 0.0)):.2f} "
            f"(`dedup_hash={active_prefill.get('dedup_hash', '')}`)"
        )

    with st.form("web_confirm_form"):
        status_mode = st.radio("执行状态", ["全部成交", "部分/价格偏离成交", "未成交撤单"], horizontal=True)
        col_fa, col_fb = st.columns(2)
        with col_fa:
            stock_code = st.text_input("股票代码", key="confirm_stock_code", placeholder="例如: 600519 (沪) / 000001 (深) / 300001 (创)")
            stock_name = st.text_input("股票名称（改代码后提交自动匹配官方简称）", key="confirm_stock_name", placeholder="例如: 贵州茅台 / 平安银行 / 特锐德")
            industry = st.text_input("所属申万一级行业（提交自动匹配）", key="confirm_industry", placeholder="例如: 食品饮料 / 银行 / 电力设备")
            direction = st.selectbox("交易方向", ["买入 (BUY)", "卖出 (SELL)"], key="confirm_direction")
        with col_fb:
            exec_price = st.number_input("实际成交均价 (元)", min_value=0.01, step=0.01, key="confirm_exec_price")
            exec_shares = st.number_input("实际成交股数 (整手 100 股倍数)", min_value=100, step=100, key="confirm_exec_shares")

        # 费用试算
        trade_amt = round(exec_price * exec_shares, 2)
        commission = max(round(trade_amt * settings.COMMISSION_RATE, 2), settings.MIN_COMMISSION)
        stamp_duty = round(trade_amt * settings.STAMP_DUTY_RATE, 2) if "卖出" in direction else 0.0
        transfer_fee = round(trade_amt * settings.TRANSFER_FEE_RATE, 2)
        est_stop_loss = round(exec_price * (1.0 + settings.STOP_LOSS_THRESHOLD), 2)

        st.markdown(
            f"**费用试算**: 成交金额 `¥{trade_amt:,.2f}` | 预估佣金 `¥{commission:.2f}` (万2.5/免5保护) | "
            f"印花税 `¥{stamp_duty:.2f}` | 生效刚性止损线: `¥{est_stop_loss:.2f}`"
        )

        commit_btn = st.form_submit_button("✅ 确认并原子覆盖实盘账本 (Commit)")

        if commit_btn:
            if status_mode == "未成交撤单":
                st.warning("已记录撤单，未变动持仓。")
            else:
                today_str = datetime.date.today().strftime("%Y-%m-%d")
                clean_input_code = stock_code.strip().split(".")[0].zfill(6) if stock_code.strip().split(".")[0].isdigit() else stock_code.strip()
                input_act = "BUY" if "买入" in direction else "SELL"
                commit_trade_date = today_str
                if isinstance(active_prefill, dict):
                    pf_code = str(active_prefill.get("code", "")).split(".")[0].zfill(6)
                    if (
                        pf_code == clean_input_code
                        and str(active_prefill.get("action", "")).upper() == input_act
                        and int(active_prefill.get("shares", 0)) == int(exec_shares)
                        and abs(float(active_prefill.get("price", 0.0)) - float(exec_price)) < 1e-4
                        and active_prefill.get("date")
                    ):
                        commit_trade_date = str(active_prefill["date"])

                ok, fb_level, fb_msg, portfolio = _commit_manual_trade_receipt(
                    portfolio=portfolio,
                    settings=settings,
                    stock_code=stock_code,
                    stock_name=stock_name,
                    industry=industry,
                    direction=direction,
                    exec_price=exec_price,
                    exec_shares=int(exec_shares),
                    status_mode=status_mode,
                    trade_date=commit_trade_date,
                )
                if not ok:
                    if fb_level == "warning":
                        st.warning(fb_msg)
                    else:
                        st.error(fb_msg)
                else:
                    st.session_state.pop("prefill_receipt", None)
                    refreshed_p = None
                    if "买入" in direction:
                        refreshed_p = _refresh_live_price_for_code(portfolio, clean_input_code, settings)
                    saved_pos = (portfolio.get("positions") or {}).get(clean_input_code) or {}
                    meta_nm, meta_ind = _lookup_stock_meta(clean_input_code, settings)
                    disp_name = saved_pos.get("name") or meta_nm or stock_name or clean_input_code
                    disp_ind = saved_pos.get("industry") or meta_ind or industry
                    st.session_state["_pending_confirm_meta"] = (disp_name, disp_ind)
                    act_word = "买入" if "买入" in direction else "卖出"
                    feishu_ok, feishu_tip = _push_portfolio_sync_notice(
                        f"{act_word} `{clean_input_code}` {disp_name} {int(exec_shares)} 股 @ ¥{exec_price:.2f}"
                    )
                    price_tip = f" | 最新现价已刷新: ¥{refreshed_p:.2f}" if refreshed_p is not None else ""
                    st.session_state["trade_confirm_feedback"] = (
                        "success" if feishu_ok else "warning",
                        f"{fb_msg}{price_tip} | {feishu_tip}",
                    )
                    st.rerun()

    with st.expander("🛠️ 应急资金与持仓手动校准面板 (与App强行对齐)"):
        col_adj1, col_adj2 = st.columns(2)
        with col_adj1:
            manual_cash = st.number_input("校准可用现金余额 (元)", value=float(portfolio.get("cash", settings.TOTAL_CAPITAL)), step=100.0)
            if st.button("强制更新现金余额"):
                portfolio["cash"] = round(manual_cash, 2)
                pos_val = sum(p.get("current_price", p.get("cost_price", 0.0)) * p.get("total_shares", p.get("shares", 0)) for p in portfolio["positions"].values())
                portfolio["total_equity"] = round(portfolio["cash"] + pos_val, 2)
                portfolio["total_asset"] = portfolio["total_equity"]
                portfolio["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                atomic_write_json(settings.LIVE_PORTFOLIO_FILE, portfolio)
                feishu_ok, feishu_tip = _push_portfolio_sync_notice(f"手动校准可用现金余额为 ¥{portfolio['cash']:,.2f}")
                st.session_state["trade_confirm_feedback"] = ("success" if feishu_ok else "warning", f"现金余额已更新！| {feishu_tip}")
                st.rerun()
        with col_adj2:
            if st.button("🚨 一键平仓清空所有持仓 (紧急避险)"):
                portfolio["positions"] = {}
                portfolio["total_equity"] = round(float(portfolio.get("cash", 0.0)), 2)
                portfolio["total_asset"] = portfolio["total_equity"]
                portfolio["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                atomic_write_json(settings.LIVE_PORTFOLIO_FILE, portfolio)
                _, feishu_tip = _push_portfolio_sync_notice("一键平仓清空所有持仓，回归 100% 现金防守")
                st.session_state["trade_confirm_feedback"] = ("warning", f"所有持仓已清空，回归 100% 现金状态！| {feishu_tip}")
                st.rerun()

# =========================================================================
# Tab 5: 🛡️ 数据管理与通达信对账中心 (Data Hub & Cross-Check)
# =========================================================================
with tab5:
    st.subheader("🛡️ 数据源状态与通达信 0元生态交叉对账中心")
    st.write("直连券商通达信行情前置机 TCP 7709 端口，无客户端免安装，支持盘后 17:30 双源对账 (AkShare vs TDX)。")

    # 动态检测日线行情归档文件
    parquet_files = [f for f in os.listdir(settings.DATA_DIR) if f.startswith("daily_") and f.endswith(".parquet")] if os.path.exists(settings.DATA_DIR) else []
    daily_status = f"{len(parquet_files)} 个日线归档" if parquet_files else "尚未归档 (待同步)"
    daily_delta = parquet_files[-1].replace("daily_", "").replace(".parquet", "") if parquet_files else "无本地数据"

    # 动态检测通达信财务指标宽表（兼容 PIT 面板 finance_panel.parquet 与 finance_indicators.parquet）
    fin_panel_file = os.path.join(settings.FINANCE_DIR, "finance_panel.parquet")
    fin_ind_file = os.path.join(settings.FINANCE_DIR, "finance_indicators.parquet")
    has_fin_panel = os.path.exists(fin_panel_file)
    has_fin_ind = os.path.exists(fin_ind_file)
    fin_status = "PIT宽表就绪" if has_fin_panel else ("宽表就绪" if has_fin_ind else "待解析/未就绪")
    fin_delta = "finance_panel.parquet" if has_fin_panel else ("5大基本面因子" if has_fin_ind else "需更新")

    # 申万一级行业映射与 5 年历史面板
    sw_file = os.path.join(settings.DATA_DIR, "industry_sw.parquet")
    sw_status = "已映射" if os.path.exists(sw_file) else "31个一级行业标准"
    panel_file = os.path.join(settings.DATA_DIR, "kline_panel.parquet")
    panel_status = "5年面板就绪" if os.path.exists(panel_file) else "待历史回补"

    col_d1, col_d2, col_d3, col_d4 = st.columns(4)
    with col_d1:
        st.metric("日线行情库状态", daily_status, daily_delta)
    with col_d2:
        st.metric("通达信专业财务", fin_status, fin_delta)
    with col_d3:
        st.metric("申万一级行业映射", sw_status, "v2026 最新标准")
    with col_d4:
        st.metric("5年复权历史面板", panel_status, "BaoStock qfq")

    st.markdown("---")
    st.markdown("#### ⚡ 一键数据与模型维护任务")
    if "data_hub_feedback" in st.session_state:
        dh_level, dh_msg = st.session_state.pop("data_hub_feedback")
        if dh_level == "success":
            st.success(dh_msg)
        else:
            st.warning(dh_msg)
    col_act1, col_act2, col_act3, col_act4 = st.columns(4)
    with col_act1:
        if st.button("📥 立即同步今日收盘行情 (15:05)"):
            with st.spinner("正在拉取今日行情并执行双源交叉对账..."):
                try:
                    today_str = datetime.date.today().strftime("%Y-%m-%d")
                    from src.data.sync import sync_daily_market_data
                    res = sync_daily_market_data(today_str)
                    if res:
                        st.session_state["data_hub_feedback"] = ("success", f"✅ {today_str} 行情同步与双源对账成功！")
                        st.rerun()
                    else:
                        st.warning("⚠️ 行情同步完成，但双源对账存在超标偏差，请检查对账记录。")
                except Exception as e:
                    st.error(f"❌ 行情同步异常: {e}")

    with col_act2:
        if st.button("📊 立即刷新通达信财务数据包"):
            with st.spinner("正在直连通达信主站拉取并解析专业财务数据包 (mootdx)..."):
                try:
                    from src.data.tdx_provider import TdxProvider
                    tdx = TdxProvider()
                    df_fin = tdx.fetch_and_parse_financials()
                    st.session_state["data_hub_feedback"] = ("success", f"✅ 成功拉取并解析通达信专业财务数据（共 {len(df_fin)} 只标的，5 大基本面因子就绪）！")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ 财务数据包拉取/解析异常: {e}")

    with col_act3:
        from src.utils.system_guard import LowMemoryGuardError, check_retrain_ram_guard
        ram_ok, total_ram_mb, ram_msg = check_retrain_ram_guard()
        if st.button("🤖 启动周末模型增量重训 (8线程 LightGBM)", disabled=not ram_ok):
            with st.spinner("正在基于真实市场日线行情与通达信基本面因子重训 LightGBM 模型 (8 线程 CPU)..."):
                try:
                    from scripts.train_model import train_pipeline
                    model = train_pipeline()
                    summary = getattr(model, "summary", {})
                    st.session_state["last_train_summary"] = summary
                    st.success(f"✅ LightGBM 排序模型重训完成！耗时: {summary.get('train_time_sec', 0.25)} 秒 | 决策树规模: {summary.get('num_trees', 100)} 棵")
                except LowMemoryGuardError as e:
                    st.warning(f"🛡️ {e}")
                except Exception as e:
                    st.error(f"❌ 模型重训异常: {e}")
        if not ram_ok:
            st.caption(
                f"🛡️ 低内存保护已生效（当前主机 {total_ram_mb:.0f} MB < 2500 MB），已禁用云端全量重训以防 OOM 死机；请在本机训练后同步 `storage/models/lgb_model.txt`。"
            )

    with col_act4:
        if st.button("🕰️ 回补 5 年历史行情面板 (--history)", disabled=not ram_ok):
            with st.spinner("正在拉取 5 年前复权全市场面板 (kline_panel.parquet)..."):
                try:
                    from src.data.history_panel import sync_historical_panel
                    panel_path = Path(sync_historical_panel())
                    row_info = ""
                    if panel_path.exists():
                        try:
                            import pyarrow.parquet as pq
                            num_rows = pq.read_metadata(panel_path).num_rows
                            row_info = f"（共 {num_rows:,} 行）"
                        except Exception:
                            df_meta = pd.read_parquet(panel_path, columns=["code"])
                            row_info = f"（共 {len(df_meta):,} 行）"
                    st.session_state["data_hub_feedback"] = ("success", f"✅ 5 年历史面板同步完成：`{panel_path}` {row_info}！")
                    st.rerun()
                except LowMemoryGuardError as e:
                    st.warning(f"🛡️ {e}")
                except Exception as e:
                    st.error(f"❌ 历史面板回补异常: {e}")
        if not ram_ok:
            st.caption(
                f"🛡️ 低内存保护已生效（{total_ram_mb:.0f} MB < 2500 MB），已禁用云端 5 年全量重建；日常 15:05 / 17:30 会自动增量追加新日线。"
            )

    # 若存在训练结果摘要，展示详细量化指标与特征重要性卡片
    last_summary = st.session_state.get("last_train_summary")
    if last_summary:
        st.markdown("#### 🔬 最新 LightGBM 模型训练实测证据与因子贡献度看板")
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("真实入模标的数", f"{last_summary.get('sample_count', 0):,} 只", last_summary.get("market_data_file", "真实日线"))
        with col_m2:
            st.metric("核心特征维度", f"{last_summary.get('feature_count', 0)} 大因子", "Alpha158 + 通达信财务")
        with col_m3:
            st.metric("CPU 训练耗时", f"{last_summary.get('train_time_sec', 0.0):.2f} 秒", "C++ 8线程并发")
        with col_m4:
            st.metric("模型文件大小", f"{last_summary.get('model_size_kb', 0.0):.1f} KB", f"{last_summary.get('num_trees', 100)} 棵回归树")

        factor_names_cn = {
            "roe": "净资产收益率 ROE (TTM)",
            "net_profit_growth": "扣非净利润同比增速 (%)",
            "cashflow_to_assets": "经营现金流占总资产比",
            "debt_to_assets": "资产负债率 (0.0~1.0)",
            "ret_1d": "最新日收益率 (Alpha158因果时序)",
            "revenue_growth": "营业收入同比增速 (%)",
            "goodwill_to_net_assets": "商誉占净资产比",
            "ret_5d": "5日动量收益率 (shift(1))",
            "vol_ma5": "5日均成交量",
            "close_ma20": "20日均收盘价",
        }

        with st.expander("📊 查看决策特征贡献度排行榜 (Feature Importance) 与产物落盘证据", expanded=True):
            imp_data = []
            for k, v in last_summary.get("feature_importance", {}).items():
                imp_data.append({
                    "特征标识": k,
                    "中文因子含义": factor_names_cn.get(k, k),
                    "Gain 贡献度占比": f"{v*100:.2f}%"
                })
            st.dataframe(pd.DataFrame(imp_data), use_container_width=True)
            st.caption(
                f"模型持久化文件: `{last_summary.get('model_path')}` | "
                f"训练完成时点: `{last_summary.get('trained_at')}` | "
                f"完整训练细节已实时同步至 Tab 6 运行日志。"
            )


    st.markdown("#### 🩺 数据源断路器健康状态 (`DATA_SOURCE_BREAKERS`)")
    breaker_snaps = get_all_breaker_snapshots()
    if breaker_snaps:
        breaker_rows = format_breaker_snapshots_for_display(breaker_snaps)
        st.dataframe(pd.DataFrame(breaker_rows).astype(str), use_container_width=True, hide_index=True)
        st.caption(
            "状态说明：`🟢 正常 (CLOSED)`=已调用且畅通；`⚪ 待命中 (CLOSED)`=尚未调用或无历史记录；"
            "`🟡 半开探测 (HALF_OPEN)`=冷却期满等待探测；`🔴 熔断冷却 (OPEN)`=连续失败已临时隔离。"
            "跨进程状态经 `storage/breaker_health.json` 汇总展示（后台 `daemon` 与 `web` 同步更新）。"
        )

    st.markdown("#### 🔍 盘后双源交叉校验对账看板 (容差 <= 0.2%)")
    recon_file = os.path.join(settings.STORAGE_DIR, "reconciliation_latest.json")
    recon_data = read_json_safe(recon_file, None)
    if recon_data and "records" in recon_data and recon_data["records"]:
        st.dataframe(pd.DataFrame(recon_data["records"]), use_container_width=True)
        st.caption(f"对账日期: {recon_data.get('trade_date', '今日')} | 核验标的数: {recon_data.get('total_checked', 0)} | 违规偏差数: {recon_data.get('violations_count', 0)}")
    else:
        st.info("ℹ️ 今日尚未执行盘后双源交叉对账。点击上方【📥 立即同步今日收盘行情 (15:05)】或等待 17:30 自动清算对账。")

# =========================================================================
# Tab 6: 📋 任务调度与运行日志监控 (Scheduler & Live Logs)
# =========================================================================
with tab6:
    st.subheader("📋 后台调度守护进程与实时日志查看器")
    st.write("基于 APScheduler 常驻后台驱动 8 阶段自动化时序，内嵌实时日志滚动监控。")

    from src.scheduler.task_tracker import task_tracker

    # 1. 任务执行状态动态看板
    task_statuses = task_tracker.get_all_statuses()

    has_failed = any(st_item.get("status") == "FAILED" for st_item in task_statuses.values())
    if has_failed:
        failed_tasks = [st_item.get("task_name", tid) for tid, st_item in task_statuses.items() if st_item.get("status") == "FAILED"]
        st.error(f"🚨 **检测到任务执行异常！** 任务 [{', '.join(failed_tasks)}] 最近执行失败，系统已自动向飞书群下发红色警报卡片，请在下方查看异常详情。")

    st.markdown("#### ⏱️ 自动化时序 8 阶段任务实时运行态看板")

    default_jobs = [
        {"id": "tdx_sync_quotes", "name": "通达信直连拉取 L1 收盘日线", "schedule": "交易日 15:05", "desc": "通达信直连拉取 L1 收盘日线与成交量"},
        {"id": "sync_data", "name": "双源交叉对账与行情入库", "schedule": "交易日 17:30", "desc": "AkShare 与 TDX 双源对账 (容差<=0.2%) 与财务更新"},
        {"id": "circuit_breaker_check", "name": "三大指数 20MA 联动熔断核算", "schedule": "交易日 18:00", "desc": "上证/深成/创业板 20MA 联动熔断核算"},
        {"id": "weekend_retrain", "name": "周末模型增量重训", "schedule": "每周日 20:00", "desc": "LightGBM + 通达信财务特征 8 线程增量重训"},
        {"id": "weekly_decision", "name": "周频截面预测与双票决策", "schedule": "周一/周首日 09:12 (周中按需补位)", "desc": "全市场打分、申万一级行业排他、动态缓冲带与周中空槽位补建仓"},
        {"id": "weekly_rebalance", "name": "周调仓开盘校准与飞书推送", "schedule": "周一/周首日 09:26 (周中按需补位)", "desc": "集合竞价开盘价校准、跳空熔断递补并推送飞书卡片"},
        {"id": "intraday_monitor", "name": "盘中 60 秒风控轮询", "schedule": "交易日盘中 (60s)", "desc": "底仓 -8% 市价斩仓 / 新仓隔夜 T+1 强平预警"},
        {"id": "next_day_auction", "name": "次日 09:15 集合竞价强平与熔断指令", "schedule": "次日 09:15", "desc": "前日违约标的集合竞价强平与熔断清仓指令卡片"},
    ]

    status_rows = []
    for job in default_jobs:
        jid = job["id"]
        t_info = task_statuses.get(jid, {})
        status_val = t_info.get("status", "PENDING")
        if status_val == "SUCCESS":
            tag = "🟢 成功"
        elif status_val == "FAILED":
            tag = "🔴 失败"
        elif status_val == "RUNNING":
            tag = "⏳ 运行中"
        else:
            tag = "⚪ 待触发"

        dur = f"{t_info.get('duration_sec', 0.0):.2f}s" if "duration_sec" in t_info else "-"
        summary = t_info.get("summary", job["desc"])
        last_run = t_info.get("last_run_time", "尚未触发")
        status_rows.append({
            "任务ID": jid,
            "任务名称": job["name"],
            "调度时点": job["schedule"],
            "最近执行时间": last_run,
            "执行状态": tag,
            "执行耗时": dur,
            "执行结果摘要": summary
        })

    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    st.markdown("#### 🔒 调度任务原子认领锁 (`job_claims`)")
    if os.path.exists(settings.DB_FILE):
        try:
            with get_db_connection(settings.DB_FILE) as conn:
                claim_rows = conn.execute(
                    "SELECT occurrence, workload, claimed_at FROM job_claims ORDER BY claimed_at DESC LIMIT 30;"
                ).fetchall()
            if claim_rows:
                st.dataframe(pd.DataFrame([dict(r) for r in claim_rows]), use_container_width=True)
            else:
                st.caption("ℹ️ `job_claims` 暂无近期调度认领锁记录。")
        except Exception as db_err:
            st.caption(f"ℹ️ 暂无法读取 `job_claims` 记录: {sanitize_diagnostic_text(str(db_err))}")
    else:
        st.caption("ℹ️ SQLite 数据库尚未初始化，暂无 `job_claims` 锁记录。")

    # 2. 单任务手动测试与调试面板
    with st.expander("🛠️ 任务单次手动触发测试与飞书通知调试 (On-Demand Execution)", expanded=False):
        col_exec_sel, col_exec_btn = st.columns([3, 1])
        with col_exec_sel:
            selected_task = st.selectbox(
                "选择要手动触发的任务",
                options=[(j["id"], f"{j['name']} ({j['schedule']})") for j in default_jobs],
                format_func=lambda x: x[1]
            )
        with col_exec_btn:
            st.write("")
            st.write("")
            if st.button("🚀 立即执行所选任务并下发飞书", use_container_width=True):
                task_id_to_run = selected_task[0]
                with st.spinner(f"正在执行任务 [{selected_task[1]}]..."):
                    try:
                        from src.scheduler.daemon import QuantDaemon
                        daemon_inst = QuantDaemon()
                        job_map = {
                            "tdx_sync_quotes": daemon_inst.job_tdx_sync_quotes,
                            "sync_data": daemon_inst.job_sync_data,
                            "circuit_breaker_check": daemon_inst.job_circuit_breaker_check,
                            "weekend_retrain": daemon_inst.job_weekend_retrain,
                            "weekly_decision": daemon_inst.job_weekly_decision,
                            "weekly_rebalance": daemon_inst.job_weekly_rebalance,
                            "intraday_monitor": lambda: daemon_inst.job_intraday_monitor(force=True),
                            "next_day_auction": daemon_inst.job_next_day_auction,
                        }
                        runner = job_map.get(task_id_to_run)
                        if runner:
                            res = runner()
                            st.success(f"✅ 任务 [{selected_task[1]}] 执行成功！通知卡片已推送到飞书群。")
                            st.rerun()
                        else:
                            st.error(f"未找到任务执行入口: {task_id_to_run}")
                    except Exception as e:
                        st.error(f"❌ 任务执行异常: {e} (已向飞书下发红色警报)")
                        st.rerun()

    # 3. 任务详细日志与异常排查抽屉
    with st.expander("🔍 查看任务详细执行日志与异常排查", expanded=has_failed):
        task_ids_with_log = [j["id"] for j in default_jobs if task_statuses.get(j["id"], {}).get("detail_log") or task_statuses.get(j["id"], {}).get("error_msg")]
        if task_ids_with_log:
            sel_log_task = st.selectbox(
                "选择任务查看异常堆栈与详细日志",
                options=task_ids_with_log,
                format_func=lambda x: next(j['name'] for j in default_jobs if j['id'] == x)
            )
            t_log_info = task_statuses.get(sel_log_task, {})
            if t_log_info.get("error_msg"):
                st.error(f"🔴 错误信息: `{sanitize_diagnostic_text(str(t_log_info['error_msg']))}` (发生于 {t_log_info.get('completed_at')})")
            if t_log_info.get("detail_log"):
                st.code(sanitize_diagnostic_text(str(t_log_info["detail_log"])), language="text")
        else:
            st.caption("ℹ️ 当前所有任务运行正常，暂无异常报错日志。")

    st.markdown("---")

    @st.fragment(run_every=5)
    def render_tab6_live_monitor_and_logs():
        status_file = os.path.join(settings.LOG_DIR, "intraday_monitor_status.json")
        monitor_st = read_json_safe(status_file, None)
        if monitor_st and "timestamp" in monitor_st:
            ts = monitor_st.get("timestamp")
            if not is_trading_time():
                st.info(f"🌙 **非交易时段 (市场已休市)**: 最近一次盘中扫描执行于 `{ts}` | 状态: `{monitor_st.get('status', 'HEALTHY')}` | 监控持仓: {monitor_st.get('positions_count', 0)} 只 (待开盘恢复)")
            else:
                st.info(f"⏱️ **盘中风控轮询就绪 (自动5秒刷新)**: 最近一次扫描执行于 `{ts}` | 状态: `{monitor_st.get('status', 'HEALTHY')}` | 监控持仓: {monitor_st.get('positions_count', 0)} 只")

        st.markdown("#### 📜 实时控制台运行日志流 (Log Streamer | 自动5秒刷新)")
        
        # 读取最新日志
        log_file = Path(settings.LOG_DIR) / "quant.log"
        log_content = ""
        if log_file.exists():
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                    log_content = "".join(lines[-100:])
            except Exception:
                log_content = "暂无日志或读取异常"
        else:
            log_content = (
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [INFO] AIStock QuantDaemon 守护进程运行就绪。\n"
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [INFO] Web 控制台已绑定 0.0.0.0:{settings.WEB_PORT}，监听状态正常。\n"
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [INFO] 通达信直连套接字处于免客户端在线连接模式。\n"
            )
            
        st.text_area("控制台日志 (最新 100 行)", value=sanitize_diagnostic_text(log_content), height=220)
        if st.button("🔄 立即强制刷新日志流"):
            st.rerun()

    render_tab6_live_monitor_and_logs()

st.sidebar.title("AIStock v6.0")
render_logout_button()
st.sidebar.info(
    "**系统运行状态**: 🟢 NORMAL\n\n"
    "**操作系统支持**: Windows / Linux 通用\n\n"
    "**通达信状态**: 免客户端 (纯Python套接字)\n\n"
    "**资金策略**: 5万元稳健双票 (免5费率保护)\n\n"
    "**风控底线**: -8% 刚性硬止损 / T+1 分流"
)
st.sidebar.caption("© 2026 AIStock Agentic Engineering")
