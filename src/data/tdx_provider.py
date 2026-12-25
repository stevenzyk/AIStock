import os
import re
import time
import logging
from typing import Optional, List, Dict, Any
import numpy as np
import pandas as pd
from src.config import get_settings
from src.data.circuit_breaker import DATA_SOURCE_BREAKERS

logger = logging.getLogger(__name__)


def compute_pit_effective_date(report_date_str: str, ann_date_str: Optional[str] = None) -> str:
    """
    计算 Point-in-Time (PIT) 财报数据可见生效日，防止财报发布前的未来函数：
    - 若存在真实公告日 ann_date 且晚于报告期，直接采用 ann_date；
    - 否则采用 A 股法定最晚披露日保守截断：
      * Q1 (03-31) -> 当年 04-30
      * H1 (06-30) -> 当年 08-31
      * Q3 (09-30) -> 当年 10-31
      * 年报 (12-31) -> 次年 04-30
    """
    s_rep = str(report_date_str).strip()
    if ann_date_str:
        s_ann = str(ann_date_str).strip()
        if re.match(r"^\d{4}-\d{2}-\d{2}$", s_ann):
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", s_rep) or s_ann >= s_rep:
                return s_ann

    if not re.match(r"^\d{4}-\d{2}-\d{2}$", s_rep):
        return s_rep
    year = int(s_rep[:4])
    mmdd = s_rep[5:]
    if mmdd == "03-31":
        return f"{year}-04-30"
    if mmdd == "06-30":
        return f"{year}-08-31"
    if mmdd == "09-30":
        return f"{year}-10-31"
    if mmdd == "12-31":
        return f"{year + 1}-04-30"
    return s_rep


def _extract_report_date_from_filename(filename: str) -> str:
    m = re.search(r"(\d{4})(\d{2})(\d{2})", filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return ""


class TdxProvider:
    """
    通达信 (TDX) 数据源接入与专业财务数据解析器 (v6 FR-01 / FR-02)
    - 纯 Python 0元生态免客户端: 基于 mootdx / pytdx 直连券商通达信行情前置机
    - 支持多期 Point-in-Time (PIT) 财务数据包 (gpcw*.zip) 历史宽表构建，杜绝财务未来函数
    """
    def __init__(self, finance_parquet_path: Optional[str] = None):
        self.settings = get_settings()
        self.finance_parquet_path = finance_parquet_path or os.path.join(
            self.settings.FINANCE_DIR, "finance_indicators.parquet"
        )
        self.finance_panel_path = os.path.join(
            self.settings.FINANCE_DIR, "finance_panel.parquet"
        )
        self._client = None
        self._last_connect_fail_ts = 0.0

    def get_client(self):
        if self._client is not None:
            return self._client
        if time.monotonic() - self._last_connect_fail_ts < 15.0:
            return None
        breaker = DATA_SOURCE_BREAKERS["tdx_quotes"]
        if not breaker.can_execute():
            return None
        t0 = time.monotonic()
        try:
            from mootdx.quotes import Quotes
            self._client = Quotes.factory(market='std', timeout=10)
            breaker.record_success(duration_ms=(time.monotonic() - t0) * 1000.0)
        except Exception as e:
            self._last_connect_fail_ts = time.monotonic()
            breaker.record_failure(e, duration_ms=(time.monotonic() - t0) * 1000.0)
            logger.warning(f"通达信 mootdx 客户端初始化提示: {e}，进入 15 秒连接冷却")
        return self._client

    def fetch_daily_quotes(self, symbols: List[str], date_str: str) -> pd.DataFrame:
        """
        拉取全市场 L1 收盘日线与成交量 (15:05 调度任务)
        """
        client = self.get_client()
        records = []
        if client:
            try:
                for symbol in symbols:
                    clean_code = symbol.split(".")[0]
                    df = client.k(symbol=clean_code, begin=date_str, end=date_str)
                    if df is not None and not df.empty:
                        row = df.iloc[-1]
                        records.append({
                            "code": symbol,
                            "date": date_str,
                            "open": float(row.get("open", 0.0)),
                            "high": float(row.get("high", 0.0)),
                            "low": float(row.get("low", 0.0)),
                            "close": float(row.get("close", 0.0)),
                            "volume": float(row.get("volume", 0.0)),
                            "amount": float(row.get("amount", 0.0)),
                        })
            except Exception as e:
                logger.error(f"拉取通达信日线行情网络异常: {e}")
                raise
        return pd.DataFrame(records)

    def fetch_realtime_price(self, symbol: str) -> Optional[float]:
        """
        通过通达信分时接口获取标的盘中最新实时成交价 (100% 遵守通达信直连与纯 Python 0元生态)
        """
        clean_code = str(symbol).split(".")[0].zfill(6)
        breaker = DATA_SOURCE_BREAKERS["tdx_quotes"]
        if not breaker.can_execute():
            return None
        client = self.get_client()
        if client:
            t0 = time.monotonic()
            try:
                df = client.minute(symbol=clean_code)
                dur_ms = (time.monotonic() - t0) * 1000.0
                if df is not None and not df.empty and "price" in df.columns:
                    latest_price = float(df.iloc[-1]["price"])
                    if latest_price > 0:
                        breaker.record_success(duration_ms=dur_ms)
                        return round(latest_price, 2)
                breaker.record_inconclusive()
            except Exception as e:
                dur_ms = (time.monotonic() - t0) * 1000.0
                breaker.record_failure(e, duration_ms=dur_ms)
                logger.warning(f"通达信分时拉取实时价异常 [{clean_code}]: {e}")
        return None

    def fetch_realtime_prices(self, symbols: List[str]) -> Dict[str, float]:
        """
        批量获取标的盘中实时最新成交价
        """
        prices = {}
        for s in symbols:
            p = self.fetch_realtime_price(s)
            if p is not None:
                clean_code = str(s).split(".")[0].zfill(6)
                prices[clean_code] = p
        return prices

    def parse_cw_data(self, zip_path: str) -> pd.DataFrame:
        """
        解析本地通达信 vipdoc/cw/gpcw*.zip 专业财务数据包并落盘
        """
        try:
            if not os.path.exists(zip_path):
                logger.warning(f"财务数据包不存在: {zip_path}")
                return pd.DataFrame()

            from mootdx.affair import Affair
            downdir = os.path.dirname(os.path.abspath(zip_path))
            filename = os.path.basename(zip_path)
            df_raw = Affair.parse(downdir=downdir, filename=filename)
            if df_raw is None or df_raw.empty:
                return pd.DataFrame()

            return self._extract_and_save_indicators(df_raw)
        except Exception as e:
            logger.warning(f"解析通达信财务数据包异常: {e}")
            return pd.DataFrame()

    def fetch_and_parse_financials(self, downdir: Optional[str] = None) -> pd.DataFrame:
        """
        基于开源库 mootdx.affair 直连通达信服务器拉取并解析最新专业财务宽表 (v6 核心要求)
        1. 检查本地是否有有效 gpcw*.zip 数据包；
        2. 若无或需要更新，直连通达信主站拉取最新有效财报包；
        3. 自动解码并提取全市场 ROE、扣非净利增速、资产负债率、营收增速与商誉占比；
        4. 保存至 data/finance_parquet/finance_indicators.parquet。
        """
        breaker = DATA_SOURCE_BREAKERS["tdx_finance"]
        if not breaker.can_execute():
            raise RuntimeError("通达信财务数据源 (tdx_finance) 处于熔断冷却期，请稍后再试。")

        target_dir = downdir or self.settings.TDX_DIR
        os.makedirs(target_dir, exist_ok=True)

        t0 = time.monotonic()
        try:
            from mootdx.affair import Affair
            # 1. 优先检测本地已有有效 zip
            local_zips = [f for f in os.listdir(target_dir) if f.startswith("gpcw") and f.endswith(".zip") and os.path.getsize(os.path.join(target_dir, f)) > 100000]
            latest_filename = None
            if local_zips:
                latest_filename = sorted(local_zips)[-1]
                logger.info(f"发现本地通达信专业财务数据包: {latest_filename}")
            else:
                # 2. 从通达信服务器检索最新可用有效财报包
                logger.info("本地无有效财务数据包，通过 mootdx 直连通达信主站检索财报列表...")
                file_list = Affair.files()
                if not file_list:
                    raise RuntimeError("无法连接通达信服务器获取财务数据文件列表。")
                valid_remote = [f for f in file_list if f.get("filesize", 0) > 100000 and f.get("filename", "").endswith(".zip")]
                if not valid_remote:
                    raise RuntimeError("通达信服务器上未检索到有效财务数据包。")
                latest_filename = valid_remote[0]["filename"]
                logger.info(f"选定最新通达信专业财务数据包: {latest_filename}")

            # 3. 自动下载(若未下载)与结构化解析
            df_raw = Affair.parse(downdir=target_dir, filename=latest_filename)
            if df_raw is None or df_raw.empty:
                raise ValueError(f"通达信财务数据包 {latest_filename} 解析为空。")

            # 4. 提取与保存
            rep_date = _extract_report_date_from_filename(latest_filename)
            df_indicators = self._extract_and_save_indicators(df_raw, report_date=rep_date)
            breaker.record_success(duration_ms=(time.monotonic() - t0) * 1000.0)
            return df_indicators
        except Exception as exc:
            breaker.record_failure(exc, duration_ms=(time.monotonic() - t0) * 1000.0)
            raise

    def _extract_indicators_frame(self, df_raw: pd.DataFrame, report_date: str = "") -> pd.DataFrame:
        """
        从通达信原始解码 DataFrame 中抽取 PIT 基本面核心指标，严格执行分母 > 0 守卫（绝不填假 0）。
        """
        df_clean = df_raw.reset_index()
        df_clean["code"] = df_clean["code"].astype(str).str.zfill(6)
        df_clean = df_clean.drop_duplicates(subset=["code"], keep="last").reset_index(drop=True)

        res = pd.DataFrame()
        res["code"] = df_clean["code"]
        if report_date:
            res["report_date"] = report_date
            res["effective_date"] = compute_pit_effective_date(report_date)

        # col index 7 (净资产收益率 ROE)
        res["roe"] = pd.to_numeric(df_clean.iloc[:, 7], errors="coerce")

        # col index 192 (扣非净利润同比增速 %)
        res["net_profit_growth"] = pd.to_numeric(df_clean.iloc[:, 192], errors="coerce")

        # col index 211 (资产负债率 % -> 0.0~1.0)
        res["debt_to_assets"] = pd.to_numeric(df_clean.iloc[:, 211], errors="coerce") / 100.0

        # col index 184 (营业收入增长率 %)
        res["revenue_growth"] = pd.to_numeric(df_clean.iloc[:, 184], errors="coerce")

        # col index 36 (商誉) / col index 74 (所有者权益合计) — 资不抵债时返回 NaN 防止负分母穿透
        goodwill = pd.to_numeric(df_clean.iloc[:, 36], errors="coerce")
        equity = pd.to_numeric(df_clean.iloc[:, 74], errors="coerce")
        res["goodwill_to_net_assets"] = np.where(equity > 0, goodwill / equity, np.nan)

        # col index 8 (每股经营现金流) * col index 65 (实收资本) / col index 41 (资产总计)
        ocf_total = pd.to_numeric(df_clean.iloc[:, 8], errors="coerce") * pd.to_numeric(df_clean.iloc[:, 65], errors="coerce")
        total_assets = pd.to_numeric(df_clean.iloc[:, 41], errors="coerce")
        res["cashflow_to_assets"] = np.where(total_assets > 0, ocf_total / total_assets, np.nan)

        # 纸面富贵排雷因子: 经营现金流/净利润 & 利润-营收剪刀差
        net_profit_abs = pd.to_numeric(df_clean.iloc[:, 95], errors="coerce") if df_clean.shape[1] > 95 else pd.Series(np.nan, index=df_clean.index)
        res["ocf_to_np"] = np.where(net_profit_abs.abs() > 1e-3, ocf_total / net_profit_abs, np.nan)
        res["rev_np_gap"] = res["net_profit_growth"] - res["revenue_growth"]
        return res

    def _extract_and_save_indicators(self, df_raw: pd.DataFrame, report_date: str = "") -> pd.DataFrame:
        res = self._extract_indicators_frame(df_raw, report_date=report_date)
        self.save_finance_parquet(res)
        logger.info(f"通达信专业财务基本面宽表成功保存至 {self.finance_parquet_path}，涵盖 {len(res)} 只股票。")
        return res

    def fetch_and_parse_historical_financials(
        self,
        downdir: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        批量解析本地所有历史季度 gpcw*.zip 财报包，构建带 effective_date 的 Point-in-Time 财务面板。
        """
        breaker = DATA_SOURCE_BREAKERS["tdx_finance"]
        if not breaker.can_execute():
            raise RuntimeError("通达信财务数据源 (tdx_finance) 处于熔断冷却期，请稍后再试。")

        target_dir = downdir or self.settings.TDX_DIR
        out_panel = output_path or self.finance_panel_path
        if not os.path.exists(target_dir):
            return pd.DataFrame()

        t0 = time.monotonic()
        try:
            from mootdx.affair import Affair
            zip_files = sorted([
                f for f in os.listdir(target_dir)
                if f.startswith("gpcw") and f.endswith(".zip") and os.path.getsize(os.path.join(target_dir, f)) > 100000
            ])
            if not zip_files:
                return pd.DataFrame()

            frames: List[pd.DataFrame] = []
            for fname in zip_files:
                try:
                    rep_date = _extract_report_date_from_filename(fname)
                    df_raw = Affair.parse(downdir=target_dir, filename=fname)
                    if df_raw is not None and not df_raw.empty:
                        frames.append(self._extract_indicators_frame(df_raw, report_date=rep_date))
                except Exception as e:
                    logger.warning(f"解析历史财务包 {fname} 异常: {e}")

            if not frames:
                breaker.record_failure("历史财务包全部解析失败或为空", duration_ms=(time.monotonic() - t0) * 1000.0)
                return pd.DataFrame()

            panel = (
                pd.concat(frames, ignore_index=True)
                .dropna(subset=["code", "effective_date"])
                .drop_duplicates(subset=["code", "report_date"], keep="last")
                .sort_values(["code", "effective_date", "report_date"])
                .reset_index(drop=True)
            )
            os.makedirs(os.path.dirname(out_panel), exist_ok=True)
            panel.to_parquet(out_panel, index=False)

            latest = panel.drop_duplicates(subset=["code"], keep="last").reset_index(drop=True)
            self.save_finance_parquet(latest)
            breaker.record_success(duration_ms=(time.monotonic() - t0) * 1000.0)
            logger.info(f"✅ PIT 财务面板构建完成: {out_panel} ({len(panel):,} 条期报记录)")
            return panel
        except Exception as exc:
            breaker.record_failure(exc, duration_ms=(time.monotonic() - t0) * 1000.0)
            raise

    def clean_financial_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        清洗并规范化通达信专业财务数据核心字段（保留缺失 NaN 不填假 0）:
        """
        required_cols = [
            "code", "roe", "net_profit_growth", "debt_to_assets",
            "revenue_growth", "cashflow_to_assets", "goodwill_to_net_assets"
        ]
        result = df.copy()
        for col in required_cols:
            if col not in result.columns:
                result[col] = np.nan
        return result[required_cols]

    def save_finance_parquet(self, df: pd.DataFrame, file_path: Optional[str] = None):
        target = file_path or self.finance_parquet_path
        os.makedirs(os.path.dirname(target), exist_ok=True)
        df.to_parquet(target, index=False)
        logger.info(f"通达信专业财务矩阵成功落盘至 Parquet: {target}")

    def load_finance_parquet(self, file_path: Optional[str] = None) -> pd.DataFrame:
        target = file_path or self.finance_parquet_path
        if os.path.exists(target):
            return pd.read_parquet(target)
        logger.warning(f"财务数据 Parquet 文件不存在: {target}，返回空宽表")
        return pd.DataFrame(columns=[
            "code", "roe", "net_profit_growth", "debt_to_assets",
            "revenue_growth", "cashflow_to_assets", "goodwill_to_net_assets"
        ])

# 别名以兼容全大写导入
TDXProvider = TdxProvider
