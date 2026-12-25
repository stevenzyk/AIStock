import os
import logging
import pandas as pd
from src.config import get_settings
from src.utils.logger import setup_quant_logger
from src.data.validator import cross_validate_closing_prices
from src.data.akshare_provider import fetch_akshare_daily
from src.data.baostock_provider import fetch_baostock_daily
from src.data.tdx_provider import TDXProvider

logger = setup_quant_logger("quant")

def sync_daily_market_data(trade_date: str, sync_tdx: bool = True, strict_reconcile: bool = True) -> bool:
    settings = get_settings()
    logger.info(f"开始同步 {trade_date} A 股市场数据...")
    df_ak = fetch_akshare_daily(trade_date)
    if "date" not in df_ak.columns:
        df_ak["date"] = trade_date

    # 备用源: 双源交叉对账 (AkShare/Tencent vs Sina/BaoStock)
    from src.storage.json_storage import atomic_write_json
    import datetime

    try:
        df_bao = fetch_baostock_daily(trade_date)
        is_valid, report = cross_validate_closing_prices(df_ak, df_bao)

        merged = pd.merge(df_ak[["code", "name", "close"]], df_bao[["code", "close"]], on="code", suffixes=("_ak", "_bao"))
        merged["diff_ratio"] = (merged["close_ak"] - merged["close_bao"]).abs() / merged["close_ak"]
        sample_rows = []
        for _, r in merged.iterrows():
            diff_pct = r["diff_ratio"] * 100
            conc = "✅ 一致通过" if diff_pct == 0 else ("✅ 容差内 (<=0.2%)" if r["diff_ratio"] <= 0.002 else "❌ 超标告警")
            sample_rows.append({
                "股票代码": r["code"],
                "股票名称": r.get("name", "标的"),
                "主数据源收盘(AkShare)": round(float(r["close_ak"]), 2),
                "备用源收盘": round(float(r["close_bao"]), 2),
                "相对偏差": f"{diff_pct:.2f}%",
                "结论": conc
            })

        recon_path = os.path.join(settings.STORAGE_DIR, "reconciliation_latest.json")
        atomic_write_json(recon_path, {
            "trade_date": trade_date,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "is_valid": is_valid if not merged.empty else False,
            "total_checked": report.get("total_checked", len(merged)),
            "violations_count": report.get("violations_count", 0),
            "records": sample_rows
        })
        logger.info(f"双源交叉对账完成: 核验 {len(merged)} 只标的，偏差违规数: {report.get('violations_count', 0)}")

        if report.get("violations_count", 0) > 0 or (strict_reconcile and not is_valid and not df_bao.empty):
            logger.error(f"双源对账偏差超标，物理熔断阻断入库: {report.get('discrepancies', [])}")
            try:
                from src.notify.feishu import build_task_error_card, send_feishu_card
                if getattr(settings, "FEISHU_WEBHOOK_URL", ""):
                    err_card = build_task_error_card(
                        task_id="sync_data",
                        task_name="双源交叉对账熔断",
                        error_msg=f"收盘价偏差超过 0.2% 容差，违规数: {report.get('violations_count', 0)}，已阻断行情写入",
                    )
                    send_feishu_card(err_card)
            except Exception as ne:
                logger.warning(f"双源熔断飞书告警发送异常: {ne}")
            return False
    except Exception as e:
        logger.error(f"备用数据源对账异常: {e}")
        if strict_reconcile:
            return False

    # 通达信 (TDX) 0元生态日线与财务数据处理通道
    if sync_tdx:
        try:
            tdx = TDXProvider()
            if os.path.exists(settings.TDX_DIR):
                cw_files = [f for f in os.listdir(settings.TDX_DIR) if f.startswith("gpcw") and f.endswith(".zip")]
                for cw in cw_files:
                    tdx.parse_cw_data(os.path.join(settings.TDX_DIR, cw))
        except Exception as e:
            logger.warning(f"通达信财务数据同步跳过: {e}")

    out_file = os.path.join(settings.DATA_DIR, f"daily_{trade_date}.parquet")
    df_ak.to_parquet(out_file, compression="snappy")
    logger.info(f"市场数据已成功写入 {out_file}")

    # 同步并入历史面板（若非盘中未收盘 bar）
    try:
        from src.data.history_panel import append_daily_to_panel
        append_daily_to_panel(df_ak, trade_date)
    except Exception as e:
        logger.warning(f"追加历史面板跳过: {e}")

    # 盘后数据同步联动更新持仓账本
    try:
        update_portfolio_from_market_data(trade_date, df_ak)
    except Exception as e:
        logger.warning(f"盘后联动更新持仓账本异常: {e}")

    return True

def update_portfolio_from_market_data(trade_date: str, df_market: pd.DataFrame, portfolio_path: str = None) -> bool:
    """
    盘后数据同步联动更新持仓账本 (改造二):
    - 遍历实盘账本 positions 中的在手标的
    - 从当日行情数据中匹配最新收盘价并更新 current_price
    - 更新历史最高追踪价 max_price_since_entry = max(current_price, old_max)
    - 跨日自动解除 T+1 锁定: 若 entry_date < trade_date, available_shares = total_shares, lock_status = 'UNLOCKED'
    - 重新计算持仓市值与账户总资产 total_equity = cash + sum(current_price * shares)
    - 使用 atomic_write_json 安全原子落盘
    """
    import datetime
    from src.storage.json_storage import read_json_safe, atomic_write_json
    settings = get_settings()
    p_path = portfolio_path or settings.LIVE_PORTFOLIO_FILE
    
    if not os.path.exists(p_path):
        return False
        
    portfolio = read_json_safe(p_path)
    positions = portfolio.get("positions", {})
    if not positions:
        return True

    price_map = {}
    if df_market is not None and not df_market.empty and "code" in df_market.columns and "close" in df_market.columns:
        for _, row in df_market.iterrows():
            c_code = str(row["code"]).split(".")[0].zfill(6)
            try:
                c_close = float(row["close"])
                if c_close > 0:
                    price_map[c_code] = c_close
            except (ValueError, TypeError):
                continue

    for code, pos in positions.items():
        clean_code = str(code).split(".")[0].zfill(6)
        if clean_code in price_map:
            latest_price = round(price_map[clean_code], 2)
            pos["current_price"] = latest_price
            old_max = float(pos.get("max_price_since_entry", latest_price))
            pos["max_price_since_entry"] = round(max(old_max, latest_price), 2)

        # T+1 解锁判定: 若建仓日期早于本次交易日，解除 T+1 锁定
        entry_d = pos.get("entry_date", "")
        if entry_d and entry_d < trade_date:
            tot_sh = pos.get("total_shares", pos.get("shares", 0))
            if tot_sh > 0:
                pos["available_shares"] = tot_sh
                pos["lock_status"] = "UNLOCKED"

    pos_market_value = sum(
        pos.get("current_price", pos.get("cost_price", 0.0)) * pos.get("total_shares", pos.get("shares", 0))
        for pos in positions.values()
    )
    current_cash = float(portfolio.get("cash", settings.TOTAL_CAPITAL))
    portfolio["total_equity"] = round(current_cash + pos_market_value, 2)
    portfolio["total_asset"] = portfolio["total_equity"]
    portfolio["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    atomic_write_json(p_path, portfolio)
    logger.info(f"持仓账本已成功联动更新: 总资产 ¥{portfolio['total_equity']:,.2f}，在手标的数 {len(positions)}")
    return True


