import logging
import time
import requests
import pandas as pd
from typing import List, Optional
from src.data.circuit_breaker import DATA_SOURCE_BREAKERS

logger = logging.getLogger(__name__)

# 预设覆盖沪深主板、创业板、科创板的核心龙头与各行业代表标的篮子用于双源交叉对账
BENCHMARK_BASKET = [
    ("600519", "sh600519", "贵州茅台"),
    ("000001", "sz000001", "平安银行"),
    ("300750", "sz300750", "宁德时代"),
    ("601318", "sh601318", "中国平安"),
    ("002594", "sz002594", "比亚迪"),
    ("300059", "sz300059", "东方财富"),
    ("600036", "sh600036", "招商银行"),
    ("688981", "sh688981", "中芯国际"),
    ("000858", "sz000858", "五粮液"),
    ("300015", "sz300015", "爱尔眼科"),
    ("601899", "sh601899", "紫金矿业"),
    ("000333", "sz000333", "美的集团"),
    ("300033", "sz300033", "同花顺"),
    ("688111", "sh688111", "金山办公"),
    ("600900", "sh600900", "长江电力")
]

def fetch_baostock_daily(trade_date: str, sample_codes: Optional[List[str]] = None) -> pd.DataFrame:
    """
    拉取备用数据源收盘行情用于盘后 17:30 双源交叉对账 (FR-01):
    - 通道 1: 新浪财经独立前置行情接口 (极速稳定，0.2秒完成核验，完全独立于主数据源 AkShare/Tencent)
    - 通道 2: BaoStock 备用接口 (兼容网络环境)
    返回字段包含: ['code', 'name', 'close']
    """
    records = []

    # 通道 1: 新浪财经独立前置接口
    try:
        basket = BENCHMARK_BASKET
        if sample_codes:
            basket = []
            for c in sample_codes:
                prefix = "sh" if c.startswith("6") else "sz"
                basket.append((c, f"{prefix}{c}", f"标的{c}"))

        symbols_str = ",".join([item[1] for item in basket])
        url = f"https://hq.sinajs.cn/list={symbols_str}"
        headers = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=5)
        
        if resp.status_code == 200:
            lines = resp.text.strip().split(";")
            for item in basket:
                code, sym, default_name = item
                for line in lines:
                    if f"str_{sym}=" in line:
                        content = line.split('="')[-1].replace('"', '')
                        parts = content.split(",")
                        if len(parts) > 3:
                            name = parts[0] or default_name
                            close_price = float(parts[3])
                            if close_price > 0:
                                records.append({"code": code, "name": name, "close": close_price})
                                break

        if records:
            logger.info(f"备用数据源 (新浪财经独立通道) 成功拉取 {len(records)} 只标的收盘价")
            return pd.DataFrame(records)
    except Exception as e:
        logger.warning(f"备用数据源新浪通道异常: {e}")

    # 通道 2: BaoStock 备用
    bs_breaker = DATA_SOURCE_BREAKERS["baostock"]
    if bs_breaker.can_execute():
        t0 = time.monotonic()
        try:
            import baostock as bs
            lg = bs.login()
            if lg.error_code == '0':
                for code, sym, name in BENCHMARK_BASKET[:5]:
                    bs_code = f"sh.{code}" if code.startswith("6") else f"sz.{code}"
                    rs = bs.query_history_k_data_plus(bs_code, "date,code,close", start_date=trade_date, end_date=trade_date)
                    while (rs.error_code == '0') & rs.next():
                        row = rs.get_row_data()
                        records.append({"code": code, "name": name, "close": float(row[2])})
                bs.logout()
                if records:
                    bs_breaker.record_success(duration_ms=(time.monotonic() - t0) * 1000.0)
                    return pd.DataFrame(records)
            bs_breaker.record_failure(f"BaoStock error: {lg.error_msg}", duration_ms=(time.monotonic() - t0) * 1000.0)
        except Exception as e:
            bs_breaker.record_failure(e, duration_ms=(time.monotonic() - t0) * 1000.0)
            logger.warning(f"BaoStock 备用通道异常: {e}")

    if not records:
        raise RuntimeError("备用数据源 (新浪/BaoStock) 均无法获取对账行情，请检查网络连接。")

    return pd.DataFrame(records)
