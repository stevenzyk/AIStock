import logging
import re
import time
import pandas as pd
import requests
from typing import Dict, List, Optional
from src.data.circuit_breaker import DATA_SOURCE_BREAKERS
from src.data.history_panel import is_valid_a_share_symbol, validate_ohlc_dataframe

logger = logging.getLogger(__name__)


def _fetch_tencent_qt_ohlc_batch(
    prefixed_symbols: List[str],
    trade_date: str,
    timeout: float = 8.0,
    batch_size: int = 80,
) -> pd.DataFrame:
    """
    通过腾讯全字段行情接口 (https://qt.gtimg.cn/q=...) 分批拉取真实 OHLCV、涨跌幅与换手率。
    注意：ak.stock_zh_a_spot_tx() 的 zd 列是涨跌额而非最低价且缺 open/high，绝不能直接作日 K 使用。
    """
    clean_syms = [
        str(s).strip().lower()
        for s in prefixed_symbols
        if is_valid_a_share_symbol(s, include_bj=True) and re.match(r"^(?:sh|sz|bj)\d{6}$", str(s).strip(), re.IGNORECASE)
    ]
    if not clean_syms:
        return pd.DataFrame()

    rows: List[Dict] = []
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"}
    try:
        for i in range(0, len(clean_syms), max(1, int(batch_size))):
            chunk = clean_syms[i:i + batch_size]
            url = f"https://qt.gtimg.cn/q={','.join(chunk)}"
            resp = session.get(url, headers=headers, timeout=timeout, allow_redirects=False)
            if resp.status_code == 429:
                raise RuntimeError("腾讯 qt.gtimg.cn 行情接口触发 HTTP 429 限流")
            if resp.status_code != 200:
                raise RuntimeError(f"腾讯 qt.gtimg.cn 行情接口返回异常 HTTP {resp.status_code}")
            resp.encoding = "gbk"
            for line in resp.text.strip().splitlines():
                m = re.match(r'^\s*v_((?:sh|sz|bj)\d{6})="(.*)";?\s*$', line, flags=re.IGNORECASE)
                if not m:
                    continue
                pref_sym, body = m.group(1).lower(), m.group(2)
                if not is_valid_a_share_symbol(pref_sym, include_bj=True):
                    continue
                p = body.split("~")
                if len(p) < 39:
                    continue
                close_v = pd.to_numeric(p[3], errors="coerce")
                if pd.isna(close_v) or float(close_v) <= 0.0:
                    continue
                vol_lots = pd.to_numeric(p[6], errors="coerce")
                volume_v = float(vol_lots) * 100.0 if pd.notna(vol_lots) else 0.0
                open_v = pd.to_numeric(p[5], errors="coerce")
                high_v = pd.to_numeric(p[33], errors="coerce")
                low_v = pd.to_numeric(p[34], errors="coerce")
                if volume_v <= 0.0:
                    open_v = close_v if (pd.isna(open_v) or float(open_v) <= 0.0) else open_v
                    high_v = close_v if (pd.isna(high_v) or float(high_v) <= 0.0) else high_v
                    low_v = close_v if (pd.isna(low_v) or float(low_v) <= 0.0) else low_v
                amt_wan = pd.to_numeric(p[37], errors="coerce")
                amount_v = float(amt_wan) * 10000.0 if pd.notna(amt_wan) else 0.0
                chg_v = pd.to_numeric(p[32], errors="coerce")
                turn_v = pd.to_numeric(p[38], errors="coerce")
                rows.append({
                    "code": pref_sym[2:].zfill(6),
                    "name": str(p[1]).strip(),
                    "date": trade_date,
                    "open": float(open_v) if pd.notna(open_v) else float("nan"),
                    "high": float(high_v) if pd.notna(high_v) else float("nan"),
                    "low": float(low_v) if pd.notna(low_v) else float("nan"),
                    "close": float(close_v),
                    "amount": amount_v,
                    "volume": volume_v,
                    "change_pct": float(chg_v) if pd.notna(chg_v) else float("nan"),
                    "turn": float(turn_v) if pd.notna(turn_v) else float("nan"),
                })
    finally:
        session.close()
    return pd.DataFrame(rows)


def fetch_akshare_daily(trade_date: str) -> pd.DataFrame:
    """
    拉取全市场 A 股日线/实时快照数据（强制真实 OHLC + 交易所代码段强配对校验）
    - 主通道: AkShare 腾讯代码表 + 腾讯 qt.gtimg.cn 全字段真实 OHLC 批量接口
    - 备用通道: 东财源 (stock_zh_a_spot_em)
    接入数据源级三态熔断器，显式记录耗时与失败原因。
    """
    # 通道 1: 腾讯代码表 + qt.gtimg.cn 真实 OHLC
    tx_breaker = DATA_SOURCE_BREAKERS["akshare_tx"]
    if tx_breaker.can_execute():
        t0 = time.monotonic()
        try:
            import akshare as ak
            logger.info("尝试通过腾讯通道 (代码表 + qt.gtimg.cn 真实 OHLC) 拉取全市场行情...")
            df_list = ak.stock_zh_a_spot_tx()
            if df_list is not None and not df_list.empty:
                raw_codes = df_list["code"].astype(str).str.strip().str.lower().tolist()
                valid_syms = [c for c in raw_codes if is_valid_a_share_symbol(c, include_bj=True)]
                out = _fetch_tencent_qt_ohlc_batch(valid_syms, trade_date=trade_date)
                if not out.empty:
                    out = validate_ohlc_dataframe(out, strict=True, context="akshare_tx_qt")
                if not out.empty:
                    tx_breaker.record_success(duration_ms=(time.monotonic() - t0) * 1000.0)
                    logger.info(f"腾讯真实 OHLC 行情通道拉取成功，有效标的数: {len(out)}")
                    return out
            tx_breaker.record_failure("Empty dataframe", duration_ms=(time.monotonic() - t0) * 1000.0)
        except Exception as e:
            tx_breaker.record_failure(e, duration_ms=(time.monotonic() - t0) * 1000.0)
            logger.warning(f"腾讯行情通道异常: {e}，尝试东财备用通道...")

    # 通道 2: 东方财富备用源
    em_breaker = DATA_SOURCE_BREAKERS["akshare_em"]
    if em_breaker.can_execute():
        t0 = time.monotonic()
        try:
            import akshare as ak
            logger.info("尝试通过东财通道 (stock_zh_a_spot_em) 拉取全市场行情...")
            df_em = ak.stock_zh_a_spot_em()
            if df_em is not None and not df_em.empty:
                df_em = df_em.rename(columns={
                    "代码": "code",
                    "名称": "name",
                    "最新价": "close",
                    "今开": "open",
                    "最高": "high",
                    "最低": "low",
                    "成交额": "amount",
                    "成交量": "volume",
                    "涨跌幅": "change_pct",
                    "换手率": "turn",
                })
                df_em["date"] = trade_date
                valid_mask = df_em["code"].apply(lambda x: is_valid_a_share_symbol(x, include_bj=True))
                df_em = df_em.loc[valid_mask].copy()
                df_em["code"] = df_em["code"].astype(str).str.split(".").str[0].str.zfill(6)
                for col in ("open", "high", "low", "close", "amount", "volume", "change_pct"):
                    if col in df_em.columns:
                        df_em[col] = pd.to_numeric(df_em[col], errors="coerce")
                if "turn" not in df_em.columns:
                    df_em["turn"] = pd.NA
                else:
                    df_em["turn"] = pd.to_numeric(df_em["turn"], errors="coerce")
                out = df_em[["code", "name", "date", "open", "high", "low", "close", "amount", "volume", "change_pct", "turn"]].dropna(subset=["code", "close"])
                if not out.empty:
                    out = validate_ohlc_dataframe(out, strict=True, context="akshare_em")
                if not out.empty:
                    em_breaker.record_success(duration_ms=(time.monotonic() - t0) * 1000.0)
                    logger.info(f"东财行情通道拉取成功，有效标的数: {len(out)}")
                    return out
            em_breaker.record_failure("Empty dataframe", duration_ms=(time.monotonic() - t0) * 1000.0)
        except Exception as e:
            em_breaker.record_failure(e, duration_ms=(time.monotonic() - t0) * 1000.0)
            logger.warning(f"东财行情通道异常: {e}")

    raise RuntimeError("行情拉取失败: 外部行情接口 (腾讯与东财) 均不可用或处于熔断冷却，请检查本地网络连接。")


def fetch_shenwan_industries() -> pd.DataFrame:
    """拉取申万一级行业划分列表"""
    try:
        import akshare as ak
        df = ak.sw_index_first_info()
        if df is not None and not df.empty:
            df_renamed = df.rename(columns={"行业代码": "code", "行业名称": "industry"})
            return df_renamed[["code", "industry"]]
    except Exception as e:
        logger.warning(f"sw_index_first_info 失败: {e}")

    try:
        import akshare as ak
        df = ak.stock_sector_spot(indicator="申万一级")
        if df is not None and not df.empty:
            return df
    except Exception:
        pass

    return pd.DataFrame(columns=["code", "industry"])
