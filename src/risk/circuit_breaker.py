import os
import datetime
import logging
from typing import Optional, Dict, Any
import pandas as pd

from src.config import get_settings
from src.utils.logger import setup_quant_logger
from src.storage.json_storage import read_json_safe, atomic_write_json
from src.risk.monitor import evaluate_dual_index_circuit_breaker
from src.risk.market_light import evaluate_market_light
from src.utils.market_time import get_effective_daily_bar_date, get_market_phase_context

logger = setup_quant_logger("quant")

INDEX_STATUS_FILE = "index_status.json"


def _load_cached_index_extra(data_dir: str, symbol_ak: str) -> Dict[str, Optional[float]]:
    cache_file = os.path.join(data_dir, f"index_{symbol_ak}.parquet")
    if not os.path.exists(cache_file):
        return {}
    try:
        df = pd.read_parquet(cache_file)
        if df is None or df.empty or "close" not in df.columns:
            return {}
        closes = pd.to_numeric(df["close"], errors="coerce").dropna()
        if closes.empty:
            return {}
        extra: Dict[str, Optional[float]] = {}
        if len(closes) >= 5:
            extra["ma5"] = round(float(closes.tail(5).mean()), 2)
        if len(closes) >= 2 and float(closes.iloc[-2]) > 0:
            extra["change_pct"] = round((float(closes.iloc[-1]) - float(closes.iloc[-2])) / float(closes.iloc[-2]) * 100.0, 2)
        return extra
    except Exception:
        return {}


def _load_latest_market_breadth_df(data_dir: str) -> Optional[pd.DataFrame]:
    if not data_dir or not os.path.exists(data_dir):
        return None
    try:
        dailies = sorted(f for f in os.listdir(data_dir) if f.startswith("daily_") and f.endswith(".parquet"))
        if dailies:
            df = pd.read_parquet(os.path.join(data_dir, dailies[-1]))
            if "change_pct" in df.columns:
                return df
        panel = os.path.join(data_dir, "kline_panel.parquet")
        if os.path.exists(panel):
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(panel)
            avail = set(pf.schema_arrow.names)
            if {"code", "date", "close"}.issubset(avail):
                unique_dates = set()
                for batch in pf.iter_batches(batch_size=100_000, columns=["date"]):
                    d_ser = pd.to_datetime(batch.to_pandas()["date"], errors="coerce").dt.strftime("%Y-%m-%d").dropna()
                    unique_dates.update(d_ser.unique().tolist())
                dates = sorted(unique_dates)
                if len(dates) >= 2:
                    last_two = set(dates[-2:])
                    parts = []
                    for batch in pf.iter_batches(batch_size=100_000, columns=["code", "date", "close"]):
                        chunk = batch.to_pandas()
                        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                        sub_c = chunk[chunk["date"].isin(last_two)]
                        if not sub_c.empty:
                            parts.append(sub_c)
                    if parts:
                        sub = pd.concat(parts, ignore_index=True).sort_values(["code", "date"]).copy()
                        sub["change_pct"] = sub.groupby("code")["close"].pct_change() * 100.0
                        return sub[sub["date"] == dates[-1]]
    except Exception:
        return None
    return None


def get_circuit_breaker_status(force_refresh: bool = False) -> Optional[Dict[str, Any]]:
    """
    获取三大指数 (上证 000001.SH + 深成 399001.SZ + 创业板综指 399102.SZ) 大盘 20MA 联动熔断状态
    - 绝无硬编码 Mock 数据
    - 优先读取 storage/index_status.json 真实记录，并标注 is_stale 新鲜度状态
    """
    settings = get_settings()
    status_file = os.path.join(settings.STORAGE_DIR, INDEX_STATUS_FILE)
    
    if not force_refresh and os.path.exists(status_file):
        data = read_json_safe(status_file, None)
        if data and ("close" in data or "sh_index" in data):
            eff_str = get_effective_daily_bar_date().strftime("%Y-%m-%d")
            rec_date = str(data.get("date", ""))
            if "is_stale" not in data:
                data["is_stale"] = bool(rec_date and rec_date < eff_str)
            if "market_light" not in data:
                data["market_light"] = evaluate_market_light(data, _load_latest_market_breadth_df(settings.DATA_DIR))
            return data

    if force_refresh:
        return update_circuit_breaker_status()
        
    return None

def _filter_closed_bars(df_bars: pd.DataFrame, effective_bar_date: str) -> pd.DataFrame:
    """过滤盘中尚未收盘的残缺 K 线，避免盘中刷新污染 20MA 基准。"""
    if df_bars is None or df_bars.empty:
        return df_bars
    df = df_bars.copy()
    date_col = None
    for candidate in ("date", "datetime", "trade_date", "day"):
        if candidate in df.columns:
            date_col = candidate
            break
    if date_col is not None:
        dt_str = pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
        mask = dt_str.isna() | (dt_str <= effective_bar_date)
        filtered = df[mask]
        if len(filtered) >= 20:
            return filtered.reset_index(drop=True)
    return df

def _fetch_index_bars(symbol_tdx: str, symbol_ak: str, date_str: str):
    """
    辅助拉取单个指数的收盘价与 20MA (多通道高可靠容灾)
    通道 1: 新浪高可靠日线接口 (stock_zh_index_daily, 极速且从不断连)
    通道 2: 通达信直连 (client.index)
    通道 3: 东方财富接口 (stock_zh_index_daily_em)
    通道 4: 本地离线 Parquet 缓存容灾
    """
    settings = get_settings()
    local_cache_file = os.path.join(settings.DATA_DIR, f"index_{symbol_ak}.parquet")
    close_val = None
    ma20_val = None
    df_bars = None

    # 通道 1: 新浪指数日线接口 (主通道，极速且从不断连)
    try:
        import akshare as ak
        logger.info(f"尝试通道 1 (新浪高可靠日线) 拉取指数 {symbol_ak}...")
        df_ak = ak.stock_zh_index_daily(symbol=symbol_ak)
        if df_ak is not None and len(df_ak) >= 20:
            df_bars = df_ak
            logger.info(f"通道 1 (新浪高可靠日线) 成功获取 {symbol_ak} (共 {len(df_ak)} 交易日)")
    except Exception as e:
        logger.warning(f"通道 1 (新浪高可靠日线) 获取 {symbol_ak} 失败: {e}")

    # 通道 2: 通达信直连
    if df_bars is None:
        try:
            from src.data.tdx_provider import TdxProvider
            tdx = TdxProvider()
            client = tdx.get_client()
            if client:
                tdx_code = "000001" if symbol_ak == "sh000001" else ("399102" if symbol_ak == "sz399102" else symbol_tdx)
                logger.info(f"尝试通道 2 (通达信直连) 拉取指数 {tdx_code}...")
                df_k = client.index(symbol=tdx_code, frequency=9, offset=100)
                if df_k is not None and len(df_k) >= 20:
                    df_bars = df_k
                    logger.info(f"通道 2 (通达信直连) 成功获取指数 {tdx_code} (共 {len(df_k)} 交易日)")
        except Exception as e:
            logger.warning(f"通道 2 (通达信直连) 获取指数 {symbol_tdx} 失败: {e}")

    # 通道 3: 东方财富备用源
    if df_bars is None:
        try:
            import akshare as ak
            logger.info(f"尝试通道 3 (东财指数日线) 拉取 {symbol_ak}...")
            df_em = ak.stock_zh_index_daily_em(symbol=symbol_ak)
            if df_em is not None and len(df_em) >= 20:
                df_bars = df_em
                logger.info(f"通道 3 (东财指数日线) 成功获取 {symbol_ak} (共 {len(df_em)} 交易日)")
        except Exception as e:
            logger.warning(f"通道 3 (东财指数日线) 获取 {symbol_ak} 失败: {e}")

    # 若任一网络通道成功，过滤盘中残缺 bar 后落盘持久化至本地 Parquet 并核算
    if df_bars is not None and len(df_bars) >= 20:
        phase_ctx = get_market_phase_context()
        eff_date_str = phase_ctx.effective_daily_bar_date.strftime("%Y-%m-%d")
        if phase_ctx.is_partial_bar:
            df_bars = _filter_closed_bars(df_bars, eff_date_str)
        try:
            os.makedirs(settings.DATA_DIR, exist_ok=True)
            df_bars.to_parquet(local_cache_file, index=False)
            close_val = float(df_bars["close"].iloc[-1])
            ma20_val = float(df_bars["close"].tail(20).mean())
            logger.info(f"✅ 指数 {symbol_ak} 20MA 核算完成: 最新收盘={close_val:.2f}, 20日均线={ma20_val:.2f}")
            return close_val, ma20_val
        except Exception as e:
            logger.warning(f"保存本地指数缓存异常: {e}")
            close_val = float(df_bars["close"].iloc[-1])
            ma20_val = float(df_bars["close"].tail(20).mean())
            return close_val, ma20_val

    # 通道 4: 本地离线 Parquet 缓存容灾
    if os.path.exists(local_cache_file):
        try:
            logger.info(f"网络通道均不可用，尝试通道 4 (本地离线 Parquet 缓存) 读取 {local_cache_file}...")
            df_local = pd.read_parquet(local_cache_file)
            if df_local is not None and len(df_local) >= 20:
                close_val = float(df_local["close"].iloc[-1])
                ma20_val = float(df_local["close"].tail(20).mean())
                logger.info(f"✅ 通道 4 (本地离线缓存) 加载成功: 最新收盘={close_val:.2f}, 20日均线={ma20_val:.2f}")
                return close_val, ma20_val
        except Exception as e:
            logger.warning(f"读取本地指数缓存异常: {e}")

    return close_val, ma20_val


def _fetch_hithink_limit_breadth_optional(date_str: str) -> tuple[Optional[Dict[str, Any]], str]:
    """若已配置同花顺 API Key 则拉取真实涨跌停/炸板情绪；异常透明记录 warning 并返回错误文本，绝不静默吞错。"""
    try:
        from src.data.hithink_provider import fetch_hithink_limit_breadth, is_hithink_configured

        if not is_hithink_configured():
            return None, ""
        breadth = fetch_hithink_limit_breadth(date_str=date_str, timeout=6.0)
        logger.info(
            f"[MarketLight 涨跌停情绪] 同花顺实盘数据: 涨停={breadth.get('limit_up_count')} "
            f"跌停={breadth.get('limit_down_count')} 炸板={breadth.get('limit_break_count')} "
            f"封板率={breadth.get('seal_rate')}"
        )
        return breadth, ""
    except Exception as exc:
        err_msg = str(exc)
        logger.warning(f"[MarketLight 涨跌停情绪] 同花顺接口拉取失败，回退日线涨跌幅粗估: {err_msg}")
        return None, err_msg


def update_circuit_breaker_status() -> Dict[str, Any]:
    """
    在线或从历史日线拉取上证指数、深证成指与创业板综指行情并核算三大指数 20MA 联动状态
    """
    settings = get_settings()
    status_file = os.path.join(settings.STORAGE_DIR, INDEX_STATUS_FILE)
    eff_date_str = get_effective_daily_bar_date().strftime("%Y-%m-%d")

    # 1. 上证指数 (沪市主板基准)
    sh_close, sh_ma20 = _fetch_index_bars(symbol_tdx="000001", symbol_ak="sh000001", date_str=eff_date_str)
    # 2. 深证成指 (深市主板基准)
    sz_close, sz_ma20 = _fetch_index_bars(symbol_tdx="399001", symbol_ak="sz399001", date_str=eff_date_str)
    # 3. 创业板综指 (高弹性成长基准)
    cyb_close, cyb_ma20 = _fetch_index_bars(symbol_tdx="399102", symbol_ak="sz399102", date_str=eff_date_str)

    if sh_close is None and cyb_close is None and sz_close is None:
        raise RuntimeError("无法连接行情源拉取大盘核心指数行情，请检查网络连接。")

    missing_indices = []
    if sh_close is None:
        missing_indices.append("000001.SH")
    if sz_close is None:
        missing_indices.append("399001.SZ")
    if cyb_close is None:
        missing_indices.append("399102.SZ")

    data_quality = "partial" if missing_indices else "complete"

    dual_res = evaluate_dual_index_circuit_breaker(
        sh_close=sh_close, sh_ma20=sh_ma20,
        cyb_close=cyb_close, cyb_ma20=cyb_ma20,
        sz_close=sz_close, sz_ma20=sz_ma20
    )

    primary_close = cyb_close if cyb_close is not None else (sh_close if sh_close is not None else sz_close)
    primary_ma20 = cyb_ma20 if cyb_ma20 is not None else (sh_ma20 if sh_ma20 is not None else sz_ma20)

    record = {
        "date": eff_date_str,
        "data_quality": data_quality,
        "missing_indices": missing_indices,
        "is_stale": False,
        # 兼容旧单字段读取
        "close": round(primary_close, 2) if primary_close is not None else None,
        "ma20": round(primary_ma20, 2) if primary_ma20 is not None else None,
        "is_melted": dual_res["is_melted"],
        "is_full_melted": dual_res["is_full_melted"],
        "max_position_limit": dual_res["max_position_limit"],
        "freeze_buying": dual_res["freeze_buying"],
        "status": dual_res["status"],
        "description": dual_res["description"],
        # 结构化三大指数细分（缺失保留 None，严禁跨指数覆写）
        "sh_index": {
            "code": "000001.SH",
            "name": "上证指数 (沪市主板)",
            "close": round(sh_close, 2) if sh_close is not None else None,
            "ma20": round(sh_ma20, 2) if sh_ma20 is not None else None,
            "is_melted": dual_res["sh_melted"] if sh_close is not None else None,
            **_load_cached_index_extra(settings.DATA_DIR, "sh000001"),
        },
        "sz_index": {
            "code": "399001.SZ",
            "name": "深证成指 (深市主板)",
            "close": round(sz_close, 2) if sz_close is not None else None,
            "ma20": round(sz_ma20, 2) if sz_ma20 is not None else None,
            "is_melted": dual_res.get("sz_melted", False) if sz_close is not None else None,
            **_load_cached_index_extra(settings.DATA_DIR, "sz399001"),
        },
        "cyb_index": {
            "code": "399102.SZ",
            "name": "创业板综指 (成长基准)",
            "close": round(cyb_close, 2) if cyb_close is not None else None,
            "ma20": round(cyb_ma20, 2) if cyb_ma20 is not None else None,
            "is_melted": dual_res["cyb_melted"] if cyb_close is not None else None,
            **_load_cached_index_extra(settings.DATA_DIR, "sz399102"),
        },
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    limit_breadth, limit_breadth_warning = _fetch_hithink_limit_breadth_optional(eff_date_str)
    ml_res = evaluate_market_light(
        record,
        _load_latest_market_breadth_df(settings.DATA_DIR),
        limit_breadth=limit_breadth,
    )
    if limit_breadth_warning:
        ml_res["limit_breadth_warning"] = limit_breadth_warning
    record["market_light"] = ml_res
    atomic_write_json(status_file, record)
    logger.info(f"大盘三大指数 20MA 熔断状态已更新至 {status_file}: 上证={sh_close}/{sh_ma20}, 深成={sz_close}/{sz_ma20}, 创业板={cyb_close}/{cyb_ma20}")
    return record

