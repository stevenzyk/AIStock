from typing import Dict, Any, List, Optional
from src.config import get_settings


def evaluate_stop_loss_action(
    stock_code: str,
    cost_price: float,
    current_price: float,
    available_shares: int,
    total_shares: int
) -> Dict[str, Any]:
    """
    创业板个股 -8% 刚性硬止损时效分流 (FR-04 / Section 11):
    - 历史底仓 (available_shares > 0): 盘中即刻以【即时市价申报】或【最新买一价】清仓可用股份
    - T日新仓 (available_shares == 0): 次日早盘 09:15-09:25 集合竞价全额申报市价清仓
    """
    settings = get_settings()
    if cost_price <= 0:
        return {"trigger": False, "mode": "NONE", "loss_pct": 0.0}
    
    loss_pct = (current_price - cost_price) / cost_price
    if loss_pct <= settings.STOP_LOSS_THRESHOLD:
        if available_shares > 0:
            mode = "INTRADAY_MARKET_ORDER"
            desc = "历史底仓盘中击穿 -8%：立即市价/买一价清仓在手全部可用股份！"
            shares_to_sell = available_shares
        else:
            mode = "NEXT_DAY_CALL_AUCTION"
            desc = "T日新仓日内穿线（T+1锁定）：次日早盘 09:15-09:25 集合竞价市价全额清仓！"
            shares_to_sell = total_shares

        return {
            "trigger": True,
            "stock_code": stock_code,
            "loss_pct": round(loss_pct, 4),
            "mode": mode,
            "description": desc,
            "shares_to_sell": shares_to_sell
        }
        
    return {"trigger": False, "mode": "NONE", "loss_pct": round(loss_pct, 4)}

def evaluate_index_circuit_breaker(index_close: float, index_ma20: float) -> Dict[str, Any]:
    """
    大盘单指数熔断核算 (兼容旧接口)
    """
    is_melted = index_close < index_ma20
    return {
        "is_melted": is_melted,
        "max_position_limit": 0.5 if is_melted else 1.0,
        "freeze_buying": is_melted,
        "description": "指数跌破 20MA，系统性熔断已激活，全面冻结买入新股！" if is_melted else "指数运行于 20MA 上方，市场环境安全。"
    }

def evaluate_dual_index_circuit_breaker(
    sh_close: Optional[float],
    sh_ma20: Optional[float],
    cyb_close: Optional[float],
    cyb_ma20: Optional[float],
    sz_close: Optional[float] = None,
    sz_ma20: Optional[float] = None
) -> Dict[str, Any]:
    """
    大盘多指数综合联动熔断雷达 (v6):
    - 上证指数 (000001.SH): 沪市主板基准
    - 深证成指 (399001.SZ): 深市主板基准 (可选接入)
    - 创业板综指 (399102.SZ): 创业板成长高弹性基准
    - 缺失指数保留 None，绝不跨指数覆写点位
    """
    sh_melted = (sh_close < sh_ma20) if (sh_close is not None and sh_ma20 is not None) else None
    cyb_melted = (cyb_close < cyb_ma20) if (cyb_close is not None and cyb_ma20 is not None) else None
    sz_melted = (sz_close < sz_ma20) if (sz_close is not None and sz_ma20 is not None) else None

    available_flags = [f for f in (sh_melted, cyb_melted, sz_melted) if f is not None]
    if not available_flags:
        return {
            "status": "UNKNOWN",
            "is_melted": False,
            "is_full_melted": False,
            "freeze_buying": False,
            "max_position_limit": 0.5,
            "sh_melted": False,
            "cyb_melted": False,
            "sz_melted": False,
            "description": "⚠️ 核心指数行情全部缺失，无法完成 20MA 熔断评估。"
        }

    all_indices_melted = all(available_flags)
    any_index_melted = any(available_flags)

    if all_indices_melted:
        status = "FULL_MELT"
        freeze_buying = True
        max_position_limit = 0.5
        desc = "🚨 可用核心指数全线跌破 20MA！激活全市场系统性共振熔断，买入端全面禁买，仓位上限压降至 50%！"
    elif sh_melted is True and cyb_melted is not True and sz_melted is not True:
        status = "PARTIAL_MELT_SH"
        freeze_buying = False
        max_position_limit = 0.7
        desc = "⚠️ 上证指数跌破 20MA（主板走弱），创业板在 20MA 上方。主板标的冻结建仓，总仓位上限压降至 70%。"
    elif sh_melted is not True and cyb_melted is True and sz_melted is not True:
        status = "PARTIAL_MELT_CYB"
        freeze_buying = False
        max_position_limit = 0.7
        desc = "⚠️ 创业板综指跌破 20MA（成长高弹性走弱），上证指数在 20MA 上方。创业板标的冻结建仓，总仓位上限压降至 70%。"
    elif any_index_melted:
        status = "PARTIAL_MELT"
        freeze_buying = False
        max_position_limit = 0.7
        weak_names = []
        if sh_melted:
            weak_names.append("上证")
        if sz_melted:
            weak_names.append("深成")
        if cyb_melted:
            weak_names.append("创业板")
        desc = f"⚠️ {'/'.join(weak_names)} 指数跌破 20MA（大盘分化走弱）。对应板块冻结建仓，总仓位上限压降至 70%。"
    else:
        status = "BULL_SAFE"
        freeze_buying = False
        max_position_limit = 1.0
        desc = "🟢 大盘核心指数均运行于 20MA 多头区间，全市场安全。"

    return {
        "status": status,
        "is_melted": any_index_melted,
        "is_full_melted": all_indices_melted,
        "freeze_buying": freeze_buying,
        "max_position_limit": max_position_limit,
        "sh_melted": bool(sh_melted) if sh_melted is not None else False,
        "cyb_melted": bool(cyb_melted) if cyb_melted is not None else False,
        "sz_melted": bool(sz_melted) if sz_melted is not None else False,
        "description": desc
    }



def evaluate_trailing_stop_profit(
    stock_code: str,
    cost_price: float,
    current_price: float,
    highest_price: float
) -> Dict[str, Any]:
    """
    浮动盈利跟踪止盈：
    - 单票浮动盈利突破 15% 后激活追踪止盈
    - 若自最高点回撤幅度达 5%，强制发出平仓止盈指令
    """
    if cost_price <= 0:
        return {"trigger": False, "mode": "NONE"}
    
    max_gain_pct = (highest_price - cost_price) / cost_price
    if max_gain_pct >= 0.15:
        drawdown_pct = (highest_price - current_price) / highest_price
        if drawdown_pct >= 0.05:
            return {
                "trigger": True,
                "stock_code": stock_code,
                "mode": "TRAILING_TAKE_PROFIT",
                "max_gain_pct": round(max_gain_pct, 4),
                "drawdown_pct": round(drawdown_pct, 4),
                "description": f"单票浮动盈利达 {round(max_gain_pct*100, 2)}%，自高点回撤达 {round(drawdown_pct*100, 2)}%，激活追踪止盈清仓！"
            }
            
    return {"trigger": False, "mode": "NONE"}

def evaluate_holding_defensive_branch(
    stock_code: str,
    close: float,
    ma5: float,
    ma20: float,
    holding_market_value: float,
    cmf20: Optional[float] = None,
    cmf_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    大盘系统性熔断下，在手持仓标的分流防守逻辑（选项 A：与盘后防洗盘体检统一 CMF-20 校验）:
    - 共振破位 (自身跌破 20MA 或 5MA < 20MA 空头排列):
        - 若资金未净流出 (cmf20 >= EOD_TREND_EXIT_CMF20_THRESHOLD): 防洗盘暂不清仓，硬止损收紧至 -4%
        - 若资金净流出 (cmf20 < threshold) 或 cmf20 缺失 (保守兜底): 次日集合竞价全额清仓避险
    - 逆势走强 (维持在 5MA 与 20MA 上方):
        - 市值 >= 30,000 元: 集合竞价半仓减持 (释放现金突破免5门槛)
        - 市值 < 30,000 元: 允许继续持有，刚性止损线提级收紧至 -4%
    """
    cmf_thr = float(
        cmf_threshold
        if cmf_threshold is not None
        else getattr(get_settings(), "EOD_TREND_EXIT_CMF20_THRESHOLD", -0.05)
    )
    is_breakdown = (close < ma20) or (ma5 < ma20)
    if is_breakdown:
        if cmf20 is not None and float(cmf20) >= cmf_thr:
            return {
                "stock_code": stock_code,
                "action": "HOLD_TIGHTEN_STOP_LOSS",
                "new_stop_loss_pct": -0.04,
                "washout_guard": True,
                "cmf20": round(float(cmf20), 4),
                "description": (
                    f"大盘红灯且个股破位，但资金未净流出 (CMF20={float(cmf20):+.2f} >= {cmf_thr:+.2f})："
                    "防洗盘暂不清仓，硬止损收紧提级至 -4%！"
                ),
            }
        if cmf20 is not None:
            desc = (
                f"个股与大盘共振破位且资金净流出 (CMF20={float(cmf20):+.2f} < {cmf_thr:+.2f})："
                "次日 09:15-09:25 集合竞价全额清仓！"
            )
        else:
            desc = "个股与大盘共振破位：次日 09:15-09:25 集合竞价全额清仓！"
        return {
            "stock_code": stock_code,
            "action": "AUCTION_CLEAR",
            "washout_guard": False,
            "cmf20": round(float(cmf20), 4) if cmf20 is not None else None,
            "description": desc,
        }
    else:
        if holding_market_value >= 30000.0:
            return {
                "stock_code": stock_code,
                "action": "AUCTION_HALF_REDUCE",
                "description": "个股逆势走强且持仓市值>=3万：集合竞价半仓减持避险。"
            }
        else:
            return {
                "stock_code": stock_code,
                "action": "HOLD_TIGHTEN_STOP_LOSS",
                "new_stop_loss_pct": -0.04,
                "description": "个股逆势走强且市值<3万：允许继续持有，刚性止损线收紧提级至 -4%！"
            }

def _fetch_fallback_realtime_quotes(symbols: List[str], timeout: float = 3.0) -> Dict[str, Dict[str, Any]]:
    """
    通达信 TCP 前置机瞬时超时或失败时的盘中二级/三级实时行情容灾:
    复用 daemon._fetch_auction_open_quotes (腾讯 qt.gtimg.cn -> 同花顺 Financial-API)。
    """
    if not symbols:
        return {}
    from src.scheduler.daemon import _fetch_auction_open_quotes

    raw_quotes = _fetch_auction_open_quotes(symbols, timeout=timeout) or {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, q in raw_quotes.items():
        if not isinstance(q, dict):
            continue
        clean_k = str(k).split(".")[0].zfill(6)
        try:
            px = float(q.get("price") or q.get("open") or 0.0)
        except (TypeError, ValueError):
            px = 0.0
        if px > 0:
            src_raw = str(q.get("source") or "TENCENT").upper()
            src_lbl = "HITHINK_LIVE" if "HITHINK" in src_raw or "FUYAO" in src_raw else "TENCENT_LIVE"
            out[clean_k] = {"price": px, "source": src_lbl}
    return out


def check_portfolio_risk_and_update(
    portfolio_path: Optional[str] = None,
    price_map: Optional[Dict[str, float]] = None,
    quote_timestamps: Optional[Dict[str, Any]] = None,
    max_quote_age_sec: int = 180,
) -> Dict[str, Any]:
    """
    盘中 60 秒风控轮询与现价动态核算 (Fail-Closed 护栏):
    1. 读取实盘账本 live_portfolio.json
    2. 获取持仓最新实时报价 (price_map 或通达信实时分时接口)
    3. 校核报价新鲜度 (<= 180 秒)；缺失或滞后超 180 秒时标记 price_stale=True 与 DEGRADED_STALE_QUOTE，
       绝不静默回退历史收盘价伪报 HEALTHY，且禁止在陈旧价上误触发止损/止盈
    4. 评估个股 -8% 刚性硬止损时效分流 (历史底仓盘中即刻出清 vs T日新仓次日早盘集合竞价)
    5. 评估浮动盈利追踪止盈 (>=15% 浮盈且回撤 >=5%)
    """
    import os
    import datetime
    import logging
    from src.storage.json_storage import read_json_safe, atomic_write_json

    logger = logging.getLogger(__name__)
    settings = get_settings()
    p_path = portfolio_path or settings.LIVE_PORTFOLIO_FILE
    if not os.path.exists(p_path):
        return {"updated": False, "alerts": [], "price_stale": False, "warnings": []}

    portfolio = read_json_safe(p_path)
    positions = portfolio.get("positions", {})
    if not positions:
        return {"updated": False, "alerts": [], "price_stale": False, "warnings": []}

    now_dt = datetime.datetime.now()
    current_prices: Dict[str, float] = {}
    quote_sources: Dict[str, str] = {}
    quote_fetched_at: Dict[str, str] = {}
    warnings = []

    if price_map:
        for k, v in price_map.items():
            clean_k = str(k).split(".")[0].zfill(6)
            try:
                val = float(v)
                if val > 0:
                    current_prices[clean_k] = val
                    quote_sources[clean_k] = "PRICE_MAP"
            except (ValueError, TypeError):
                continue

    missing_symbols = [code for code in positions if str(code).split(".")[0].zfill(6) not in current_prices]
    if missing_symbols:
        try:
            from src.data.tdx_provider import TdxProvider
            tdx = TdxProvider()
            realtime_quotes = tdx.fetch_realtime_prices(missing_symbols)
            for k, v in (realtime_quotes or {}).items():
                clean_k = str(k).split(".")[0].zfill(6)
                if v is not None and float(v) > 0:
                    current_prices[clean_k] = float(v)
                    quote_sources[clean_k] = "TDX_LIVE"
                    quote_fetched_at[clean_k] = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        except Exception as exc:
            msg = f"通达信实时行情拉取失败: {exc}"
            logger.warning(msg)
            warnings.append(msg)

        still_missing = [code for code in missing_symbols if str(code).split(".")[0].zfill(6) not in current_prices]
        if still_missing:
            logger.warning(f"[盘中实时行情容灾] TDX 未取到 {still_missing}，切换腾讯/同花顺备源重试...")
            try:
                fb_quotes = _fetch_fallback_realtime_quotes(still_missing, timeout=3.0)
                for clean_k, q_info in (fb_quotes or {}).items():
                    px = float(q_info.get("price") or 0.0)
                    if px > 0:
                        current_prices[clean_k] = px
                        quote_sources[clean_k] = str(q_info.get("source") or "TENCENT_LIVE")
                        quote_fetched_at[clean_k] = now_dt.strftime("%Y-%m-%d %H:%M:%S")
                        logger.info(f"[盘中实时行情容灾] {clean_k} 已由 {quote_sources[clean_k]} 接管报价: ¥{px:.2f}")
            except Exception as fb_exc:
                fb_msg = f"备源实时行情拉取失败: {fb_exc}"
                logger.warning(fb_msg)
                warnings.append(fb_msg)

    alerts = []
    any_stale = False
    for code, pos in positions.items():
        clean_code = str(code).split(".")[0].zfill(6)
        cost_p = float(pos.get("cost_price", 0.0))

        is_pos_stale = False
        q_source = quote_sources.get(clean_code, "STALE_OR_MISSING")
        q_ts_str = quote_fetched_at.get(clean_code, "")

        if clean_code not in current_prices:
            is_pos_stale = True
            any_stale = True
            warnings.append(f"{code} 实时报价缺失，保持原账面价并暂停触发自动止损/止盈")
        elif quote_timestamps and (clean_code in quote_timestamps or code in quote_timestamps):
            raw_ts = quote_timestamps.get(clean_code, quote_timestamps.get(code))
            q_dt = None
            if isinstance(raw_ts, datetime.datetime):
                q_dt = raw_ts
            elif isinstance(raw_ts, str):
                for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
                    try:
                        q_dt = datetime.datetime.strptime(raw_ts, fmt)
                        break
                    except ValueError:
                        continue
            if q_dt is not None:
                q_ts_str = q_dt.strftime("%Y-%m-%d %H:%M:%S")
                age_sec = (now_dt - q_dt).total_seconds()
                if age_sec > max_quote_age_sec:
                    is_pos_stale = True
                    any_stale = True
                    q_source = "STALE_OR_MISSING"
                    warnings.append(f"{code} 实时报价滞后 {int(age_sec)}s (> {max_quote_age_sec}s)，判定行情失真")

        pos["quote_source"] = q_source
        pos["price_stale"] = is_pos_stale
        if q_ts_str:
            pos["fetched_at"] = q_ts_str
        elif not is_pos_stale:
            pos["fetched_at"] = now_dt.strftime("%Y-%m-%d %H:%M:%S")

        if is_pos_stale:
            continue

        curr_p = round(current_prices[clean_code], 2)
        pos["current_price"] = curr_p

        old_max = float(pos.get("max_price_since_entry", curr_p))
        highest_p = round(max(old_max, curr_p), 2)
        pos["max_price_since_entry"] = highest_p

        tot_sh = int(pos.get("total_shares", pos.get("shares", 0)))
        avail_sh = int(pos.get("available_shares", 0))

        # 评估 -8% 硬止损、+10% 阶梯保本止损 (只升不降) 与 -6.4% 三态逼近预警 (SAFE -> NEAR -> BREACH)
        custom_stop_pct = pos.get("tightened_stop_loss_pct")
        eff_stop_pct = float(custom_stop_pct) if custom_stop_pct is not None else float(settings.STOP_LOSS_THRESHOLD)

        # 阶梯保本止损 (A2，借鉴 Freqtrade adjust_stop_loss 单调只升不降)：
        # 仅在非入场日 (或可用股份>0) 且持仓以来最高浮盈 >= +10% 时，把止损线单调上移至成本保本位
        be_trigger_gain = float(getattr(settings, "BREAKEVEN_TRIGGER_GAIN_PCT", 0.10))
        be_lock_pct = float(getattr(settings, "BREAKEVEN_LOCK_STOP_PCT", 0.00))
        entry_date_str = str(pos.get("entry_date", "") or "")
        is_past_entry_day = (avail_sh > 0) or (bool(entry_date_str) and entry_date_str < now_dt.strftime("%Y-%m-%d"))
        if cost_p > 0 and be_trigger_gain > 0 and is_past_entry_day:
            hist_max_gain = (highest_p - cost_p) / cost_p
            if pos.get("breakeven_locked") or hist_max_gain >= be_trigger_gain:
                pos["breakeven_locked"] = True
                prev_be = pos.get("breakeven_stop_pct")
                active_be = max(float(prev_be), be_lock_pct) if prev_be is not None else be_lock_pct
                pos["breakeven_stop_pct"] = active_be
                if active_be > eff_stop_pct:
                    eff_stop_pct = active_be
                be_stop_price = round(cost_p * (1.0 + active_be), 2)
                if float(pos.get("stop_loss_price", 0.0)) < be_stop_price:
                    pos["stop_loss_price"] = be_stop_price

        near_ratio = float(getattr(settings, "STOP_LOSS_NEAR_RATIO", 0.8))
        near_stop_pct = eff_stop_pct * near_ratio if eff_stop_pct < 0 else (eff_stop_pct + 0.015)
        prev_stop_state = str(pos.get("stop_alert_state", "SAFE")).upper()
        loss_pct_val = ((curr_p - cost_p) / cost_p) if cost_p > 0 else 0.0

        use_custom_threshold = (custom_stop_pct is not None) or bool(pos.get("breakeven_locked"))
        if use_custom_threshold and cost_p > 0:
            if loss_pct_val <= eff_stop_pct:
                mode = "INTRADAY_MARKET_ORDER" if avail_sh > 0 else "NEXT_DAY_CALL_AUCTION"
                reason_tag = "保本止损" if pos.get("breakeven_locked") and eff_stop_pct >= 0 else "收紧止损"
                stop_action = {
                    "trigger": True,
                    "stock_code": code,
                    "loss_pct": round(loss_pct_val, 4),
                    "mode": mode,
                    "shares_to_sell": avail_sh if avail_sh > 0 else tot_sh,
                    "is_breakeven": bool(pos.get("breakeven_locked") and eff_stop_pct >= 0),
                    "description": f"触发{reason_tag} ({eff_stop_pct*100:+.1f}%)：{mode}",
                }
            else:
                stop_action = {"trigger": False}
        else:
            stop_action = evaluate_stop_loss_action(
                stock_code=code,
                cost_price=cost_p,
                current_price=curr_p,
                available_shares=avail_sh,
                total_shares=tot_sh
            )
        if stop_action.get("trigger"):
            pos["stop_alert_state"] = "BREACH"
            alerts.append({
                "type": "STOP_LOSS",
                "stock_code": code,
                "name": pos.get("stock_name", pos.get("name", "标的")),
                "mode": stop_action.get("mode"),
                "loss_pct": stop_action.get("loss_pct"),
                "shares_to_sell": stop_action.get("shares_to_sell"),
                "is_breakeven": bool(stop_action.get("is_breakeven", False)),
                "description": stop_action.get("description")
            })
        elif cost_p > 0 and eff_stop_pct < 0 and loss_pct_val <= near_stop_pct:
            pos["stop_alert_state"] = "NEAR"
            # 严格 SAFE -> NEAR 边沿触发，避免盘中 60 秒轮询在预警区反复刷屏
            if prev_stop_state == "SAFE":
                stop_p_ref = float(pos.get("stop_loss_price", round(cost_p * (1.0 + eff_stop_pct), 2)))
                alerts.append({
                    "type": "STOP_LOSS_NEAR",
                    "stock_code": code,
                    "name": pos.get("stock_name", pos.get("name", "标的")),
                    "mode": "NEAR_WARNING",
                    "loss_pct": round(loss_pct_val, 4),
                    "current_price": curr_p,
                    "stop_loss_price": stop_p_ref,
                    "stop_threshold_pct": eff_stop_pct,
                    "description": (
                        f"逼近硬止损黄牌预警：当前浮亏 {loss_pct_val*100:.2f}% "
                        f"(已达 {eff_stop_pct*100:.1f}% 止损线的 {near_ratio*100:.0f}%，现价 ¥{curr_p:.2f} / 止损 ¥{stop_p_ref:.2f})"
                    ),
                })
        else:
            # 0.5% 迟滞回差，防止价格在 -6.4% 边界上下抖动时重复触发 SAFE -> NEAR
            if loss_pct_val > (near_stop_pct + 0.005):
                pos["stop_alert_state"] = "SAFE"
            else:
                pos["stop_alert_state"] = prev_stop_state

        # 评估追踪止盈（默认关闭，对齐 4 年 Walk-Forward 实测结论；可通过 ENABLE_TRAILING_TAKE_PROFIT 开启）
        if bool(getattr(settings, "ENABLE_TRAILING_TAKE_PROFIT", False)):
            profit_action = evaluate_trailing_stop_profit(
                stock_code=code,
                cost_price=cost_p,
                current_price=curr_p,
                highest_price=highest_p
            )
            if profit_action.get("trigger"):
                alerts.append({
                    "type": "TRAILING_TAKE_PROFIT",
                    "stock_code": code,
                    "name": pos.get("stock_name", pos.get("name", "标的")),
                    "mode": profit_action.get("mode"),
                    "max_gain_pct": profit_action.get("max_gain_pct"),
                    "drawdown_pct": profit_action.get("drawdown_pct"),
                    "description": profit_action.get("description")
                })

    # 3. 重新核算持仓市值与总资产
    pos_market_value = sum(
        pos.get("current_price", pos.get("cost_price", 0.0)) * pos.get("total_shares", pos.get("shares", 0))
        for pos in positions.values()
    )
    current_cash = float(portfolio.get("cash", settings.TOTAL_CAPITAL))
    portfolio["total_equity"] = round(current_cash + pos_market_value, 2)
    portfolio["total_asset"] = portfolio["total_equity"]
    portfolio["updated_at"] = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    portfolio["price_stale"] = any_stale

    atomic_write_json(p_path, portfolio)

    # 4. 写入盘中监控心跳状态文件 storage/logs/intraday_monitor_status.json
    status_label = "DEGRADED_STALE_QUOTE" if any_stale else ("HEALTHY" if not alerts else "ALERT")
    try:
        os.makedirs(settings.LOG_DIR, exist_ok=True)
        status_file = os.path.join(settings.LOG_DIR, "intraday_monitor_status.json")
        details = []
        for code, pos in positions.items():
            curr_p = float(pos.get("current_price", 0.0))
            cost_p = float(pos.get("cost_price", 0.0))
            stop_p = float(pos.get("stop_loss_price", round(cost_p * 0.92, 2)))
            buffer_pct = round((curr_p - stop_p) / curr_p * 100, 2) if curr_p > 0 else 0.0
            max_p = float(pos.get("max_price_since_entry", curr_p))
            dd_pct = round((max_p - curr_p) / max_p * 100, 2) if max_p > 0 else 0.0
            details.append({
                "code": code,
                "name": pos.get("stock_name", pos.get("name", "标的")),
                "current_price": curr_p,
                "cost_price": cost_p,
                "stop_loss_price": stop_p,
                "buffer_pct": buffer_pct,
                "max_price": max_p,
                "drawdown_pct": dd_pct,
                "lock_status": pos.get("lock_status", "UNLOCKED"),
                "quote_source": pos.get("quote_source", "UNKNOWN"),
                "price_stale": bool(pos.get("price_stale", False)),
                "fetched_at": pos.get("fetched_at", ""),
            })
        atomic_write_json(status_file, {
            "timestamp": portfolio["updated_at"],
            "status": status_label,
            "price_stale": any_stale,
            "warnings": warnings,
            "positions_count": len(positions),
            "details": details,
            "alerts_count": len(alerts),
            "alerts": alerts
        })
    except Exception as exc:
        logger.warning(f"写入盘中监控状态文件异常: {exc}")

    return {
        "updated": not any_stale or bool(current_prices),
        "alerts": alerts,
        "portfolio": portfolio,
        "price_stale": any_stale,
        "status": status_label,
        "warnings": warnings,
    }


