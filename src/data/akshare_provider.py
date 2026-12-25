import logging
import time
import pandas as pd
from typing import Optional
from src.data.circuit_breaker import DATA_SOURCE_BREAKERS

logger = logging.getLogger(__name__)


def fetch_akshare_daily(trade_date: str) -> pd.DataFrame:
    """
    拉取全市场 A 股日线/实时快照数据
    - 主通道: 腾讯高可靠源 (stock_zh_a_spot_tx)
    - 备用通道: 东财源 (stock_zh_a_spot_em)
    接入数据源级三态熔断器，显式记录耗时与失败原因。
    """
    # 通道 1: 腾讯高可靠源
    tx_breaker = DATA_SOURCE_BREAKERS["akshare_tx"]
    if tx_breaker.can_execute():
        t0 = time.monotonic()
        try:
            import akshare as ak
            logger.info("尝试通过腾讯高可靠通道 (stock_zh_a_spot_tx) 拉取全市场行情...")
            df = ak.stock_zh_a_spot_tx()
            if df is not None and not df.empty:
                clean_code = df["code"].astype(str).str.replace("sh", "").str.replace("sz", "").str.replace("bj", "")
                df["code"] = clean_code
                df["name"] = df["name"].astype(str)
                df["date"] = trade_date
                df["close"] = pd.to_numeric(df["zxj"], errors="coerce")
                df["open"] = pd.to_numeric(df.get("jk", df["close"]), errors="coerce").fillna(df["close"])
                df["high"] = pd.to_numeric(df.get("zg", df["close"]), errors="coerce").fillna(df["close"])
                df["low"] = pd.to_numeric(df.get("zd", df["close"]), errors="coerce").fillna(df["close"])
                df["amount"] = pd.to_numeric(df["turnover"], errors="coerce") * 10000.0
                df["volume"] = pd.to_numeric(df["volume"], errors="coerce") * 100.0
                df["change_pct"] = pd.to_numeric(df["zdf"], errors="coerce")
                if "hsl" in df.columns:
                    df["turn"] = pd.to_numeric(df["hsl"], errors="coerce")
                elif "换手率" in df.columns:
                    df["turn"] = pd.to_numeric(df["换手率"], errors="coerce")
                else:
                    df["turn"] = pd.NA
                out = df[["code", "name", "date", "open", "high", "low", "close", "amount", "volume", "change_pct", "turn"]].dropna(subset=["code", "close"])
                if not out.empty:
                    tx_breaker.record_success(duration_ms=(time.monotonic() - t0) * 1000.0)
                    logger.info(f"腾讯行情通道拉取成功，有效标的数: {len(out)}")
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
                for col in ("open", "high", "low"):
                    if col not in df_em.columns:
                        df_em[col] = df_em["close"]
                if "turn" not in df_em.columns:
                    df_em["turn"] = pd.NA
                else:
                    df_em["turn"] = pd.to_numeric(df_em["turn"], errors="coerce")
                out = df_em[["code", "name", "date", "open", "high", "low", "close", "amount", "volume", "change_pct", "turn"]].dropna(subset=["code", "close"])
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
