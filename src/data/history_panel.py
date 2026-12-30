from __future__ import annotations

import datetime
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import get_settings
from src.data.circuit_breaker import DATA_SOURCE_BREAKERS, run_with_timeout_guard
from src.utils.market_time import get_effective_daily_bar_date, get_market_phase_context
from src.utils.system_guard import LowMemoryGuardError, check_low_ram_guard

logger = logging.getLogger(__name__)


_SH_STOCK_PREFIXES = ("600", "601", "603", "605", "688", "689")
_SZ_STOCK_PREFIXES = ("000", "001", "002", "003", "300", "301")
_BJ_STOCK_PREFIXES = ("4", "8", "92")


def is_valid_a_share_symbol(raw_code: Any, *, include_bj: bool = True) -> bool:
    """
    在剥离交易所前缀/后缀之前强校验“交易所 + 代码段”物理配对，彻底防止指股撞码：
    - SH 仅放行 600/601/603/605/688/689（拦截 000xxx.SH / sh.000xxx 上证指数）
    - SZ 仅放行 000/001/002/003/300/301（拦截 399xxx.SZ / sz.399xxx 深证指数）
    - BJ 仅放行 4/8/92（受 include_bj 控制）
    """
    s = str(raw_code or "").strip()
    if not s:
        return False

    exch = ""
    num = s
    if "." in s:
        left, right = s.split(".", 1)
        lu, ru = left.strip().upper(), right.strip().upper()
        if lu in ("SH", "SZ", "BJ"):
            exch, num = lu, right.strip()
        elif ru in ("SH", "SZ", "BJ"):
            exch, num = ru, left.strip()
        else:
            return False
    elif re.match(r"^(?:sh|sz|bj)\d+$", s, flags=re.IGNORECASE):
        exch = s[:2].upper()
        num = s[2:].strip()

    if not num.isdigit() or len(num) > 6:
        return False
    num = num.zfill(6)

    if exch == "SH":
        return num.startswith(_SH_STOCK_PREFIXES)
    if exch == "SZ":
        return num.startswith(_SZ_STOCK_PREFIXES)
    if exch == "BJ":
        return bool(include_bj and num.startswith(_BJ_STOCK_PREFIXES))
    allowed = _SH_STOCK_PREFIXES + _SZ_STOCK_PREFIXES + (_BJ_STOCK_PREFIXES if include_bj else ())
    return num.startswith(allowed)


def validate_ohlc_dataframe(
    df: pd.DataFrame,
    *,
    strict: bool = True,
    max_flat_ratio: float = 0.50,
    min_rows_for_flat_check: int = 50,
    context: str = "",
) -> pd.DataFrame:
    """
    OHLC 物理不变量硬门禁：
    - 拦截 close/open/high/low <= 0、high < max(open, close)、low > min(open, close)、high < low
    - 停牌零成交股 (volume <= 0 且 close > 0) 允许将 <=0/NaN 的 open/high/low 归一为 close
    - 若活跃成交股 (volume > 0) 中 open==high==close 占比 > max_flat_ratio，直接抛错拒收
    """
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()

    tag = f"[{context}] " if context else ""
    out = df.copy()
    close_s = pd.to_numeric(out["close"], errors="coerce") if "close" in out.columns else pd.Series(np.nan, index=out.index)
    open_s = pd.to_numeric(out["open"], errors="coerce") if "open" in out.columns else close_s.copy()
    high_s = pd.to_numeric(out["high"], errors="coerce") if "high" in out.columns else close_s.copy()
    low_s = pd.to_numeric(out["low"], errors="coerce") if "low" in out.columns else close_s.copy()
    vol_s = pd.to_numeric(out["volume"], errors="coerce") if "volume" in out.columns else pd.Series(1.0, index=out.index)

    susp_mask = (vol_s.fillna(0.0) <= 0.0) & (close_s > 0.0)
    if susp_mask.any():
        open_s = open_s.where(~(susp_mask & (open_s.isna() | (open_s <= 0.0))), close_s)
        high_s = high_s.where(~(susp_mask & (high_s.isna() | (high_s <= 0.0))), close_s)
        low_s = low_s.where(~(susp_mask & (low_s.isna() | (low_s <= 0.0))), close_s)
        out["open"] = open_s
        out["high"] = high_s
        out["low"] = low_s

    max_oc = np.maximum(open_s, close_s)
    min_oc = np.minimum(open_s, close_s)
    bad_mask = close_s.isna() | (close_s <= 0.0) | (
        ~susp_mask & (
            open_s.isna() | high_s.isna() | low_s.isna()
            | (open_s <= 0.0) | (high_s <= 0.0) | (low_s <= 0.0)
            | (high_s + 1e-4 < max_oc)
            | (low_s - 1e-4 > min_oc)
            | (high_s + 1e-4 < low_s)
        )
    )
    bad_cnt = int(bad_mask.sum())
    if bad_cnt > 0:
        bad_ratio = bad_cnt / float(len(out))
        if strict and (bad_cnt > 20 or bad_ratio > 0.05):
            sample = out.loc[bad_mask, [c for c in ("code", "date", "open", "high", "low", "close") if c in out.columns]].head(3).to_dict(orient="records")
            raise ValueError(f"{tag}OHLC 物理校验拦截: 脏行 {bad_cnt}/{len(out)} ({bad_ratio:.1%}), 样例={sample}")
        logger.warning(f"{tag}剔除零星 OHLC 异常行 {bad_cnt}/{len(out)} ({bad_ratio:.2%})")
        out = out.loc[~bad_mask].copy()
        open_s = pd.to_numeric(out["open"], errors="coerce") if "open" in out.columns else pd.to_numeric(out["close"], errors="coerce")
        high_s = pd.to_numeric(out["high"], errors="coerce") if "high" in out.columns else pd.to_numeric(out["close"], errors="coerce")
        close_s = pd.to_numeric(out["close"], errors="coerce")
        vol_s = pd.to_numeric(out["volume"], errors="coerce") if "volume" in out.columns else pd.Series(1.0, index=out.index)

    active_mask = vol_s.fillna(0.0) > 0.0
    n_active = int(active_mask.sum())
    if n_active >= int(min_rows_for_flat_check):
        flat_ratio = float(((open_s == close_s) & (high_s == close_s))[active_mask].mean())
        if flat_ratio > float(max_flat_ratio):
            raise ValueError(
                f"{tag}OHLC 退化拦截: 活跃成交股中 open==high==close 占比 {flat_ratio:.1%} > {max_flat_ratio:.0%} (n_active={n_active})"
            )
    return out


def validate_panel_health_for_training(
    df: pd.DataFrame,
    *,
    context: str = "train_pipeline",
) -> Dict[str, Any]:
    """
    重训与消融前的历史面板健康硬闸门（防止带着存量撞码/坏 OHLC 跑完重训上线）。
    小样本 (< 5,000 行) 单测自动跳过。
    """
    if df is None or len(df) < 5000:
        return {"checked": False, "rows": 0 if df is None else int(len(df))}

    tag = f"[{context}] " if context else ""
    codes = df["code"].astype(str).str.split(".").str[0].str.zfill(6)
    close_s = pd.to_numeric(df["close"], errors="coerce")
    open_s = pd.to_numeric(df["open"], errors="coerce") if "open" in df.columns else close_s
    high_s = pd.to_numeric(df["high"], errors="coerce") if "high" in df.columns else close_s
    low_s = pd.to_numeric(df["low"], errors="coerce") if "low" in df.columns else close_s
    vol_s = pd.to_numeric(df["volume"], errors="coerce") if "volume" in df.columns else pd.Series(1.0, index=df.index)

    bad_ohlc = (
        (open_s <= 0.0) | (low_s <= 0.0) | (high_s <= 0.0) | (close_s <= 0.0)
        | (low_s > close_s + 1e-4) | (high_s + 1e-4 < close_s) | (high_s + 1e-4 < low_s)
    ).fillna(False)
    bad_cnt = int(bad_ohlc.sum())
    bad_ratio = bad_cnt / float(len(df))
    if bad_cnt > 50 or bad_ratio > 0.0005:
        raise ValueError(f"{tag}面板健康预检失败: 发现坏 OHLC {bad_cnt:,}/{len(df):,} ({bad_ratio:.3%})")

    amt_s = pd.to_numeric(df["amount"], errors="coerce") if "amount" in df.columns else pd.Series(0.0, index=df.index)
    # 校准阈值防误报：深市 000661(长春高新) 2021 年真实股价达 482 元(成交额<9B)，000725(京东方A) 成交额达 49B(股价<10元)；
    # 沪市指数撞码特征为 close > 800 或 (close > 100 且日成交额 > 300 亿元)
    coll_mask = codes.str.startswith("000") & ((close_s > 800.0) | ((close_s > 100.0) & (amt_s > 3e10)))
    coll_codes = []
    if coll_mask.any():
        vc = codes.loc[coll_mask].value_counts()
        coll_codes = sorted(vc[vc > 5].index.tolist())
    if coll_codes:
        raise ValueError(
            f"{tag}面板健康预检失败: 检测到疑似沪市指数撞码深市 000xxx 标的 ({len(coll_codes)} 只): {coll_codes[:10]}"
        )

    worst_flat_date = ""
    worst_flat_ratio = 0.0
    if "date" in df.columns:
        d_str = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        recent_dates = sorted(d_str.dropna().unique())[-30:]
        if recent_dates:
            rec_mask = d_str.isin(recent_dates) & (vol_s.fillna(0.0) > 0.0)
            if rec_mask.any():
                is_flat = ((open_s == close_s) & (high_s == close_s)).loc[rec_mask]
                for dt_k, grp in is_flat.groupby(d_str.loc[rec_mask]):
                    if len(grp) >= 100:
                        r = float(grp.mean())
                        if r > worst_flat_ratio:
                            worst_flat_ratio = r
                            worst_flat_date = str(dt_k)
                if worst_flat_ratio >= 0.50:
                    raise ValueError(
                        f"{tag}面板健康预检失败: 近 30 日存在退化日线 {worst_flat_date} (open==high==close 占比 {worst_flat_ratio:.1%})"
                    )

    return {
        "checked": True,
        "rows": int(len(df)),
        "bad_ohlc": bad_cnt,
        "collided_000_codes": len(coll_codes),
        "worst_recent_flat_date": worst_flat_date,
        "worst_recent_flat_ratio": round(worst_flat_ratio, 4),
    }


def _to_bs_code(code: str) -> str:
    clean = str(code).split(".")[0].strip().zfill(6)
    prefix = "sh" if clean.startswith(("6", "9")) else ("bj" if clean.startswith(("4", "8")) else "sz")
    return f"{prefix}.{clean}"


def _clean_code(code: str) -> str:
    s = str(code).strip()
    if "." in s:
        parts = s.split(".")
        if parts[0].lower() in ("sh", "sz", "bj"):
            return parts[1].zfill(6)
        return parts[0].zfill(6)
    return re.sub(r"^(sh|sz|bj)", "", s, flags=re.IGNORECASE).zfill(6)


def _fetch_baostock_universe_codes(bs_module: Any, trade_date: str) -> List[str]:
    """获取指定基准日全市场股票列表（含保留历史可回溯标的）。"""
    rs = bs_module.query_all_stock(day=trade_date)
    codes: List[str] = []
    if rs.error_code == "0":
        while rs.next():
            row = rs.get_row_data()
            if not row:
                continue
            bs_code = str(row[0]).strip()
            if not is_valid_a_share_symbol(bs_code, include_bj=False):
                continue
            clean = _clean_code(bs_code)
            if clean.startswith(("600", "601", "603", "605", "000", "001", "002", "003", "300", "301")):
                codes.append(bs_code)
    return sorted(set(codes))


def sync_historical_panel(
    start_date: str = "2021-01-01",
    end_date: Optional[str] = None,
    codes: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    force_low_ram: bool = False,
) -> Path:
    """
    构建或回补 5 年全市场前复权 (qfq) 历史日线面板 (data/kline_panel.parquet):
    - 决策 5-A: 以 BaoStock adjustflag='2' (前复权) 作为历史全市场批量底座
    - 保留已退市标的与历史 ST/停牌字段 (isST, tradestatus)，防御幸存者偏差
    """
    ram_ok, _, ram_msg = check_low_ram_guard(
        operation_name="5 年全市场历史行情回补 (--history)",
        force=force_low_ram,
    )
    if not ram_ok:
        logger.warning(f"⛔ {ram_msg}")
        raise LowMemoryGuardError(ram_msg)

    settings = get_settings()
    out_file = Path(output_path or os.path.join(settings.DATA_DIR, "kline_panel.parquet"))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    end_dt = end_date or get_effective_daily_bar_date().strftime("%Y-%m-%d")

    breaker = DATA_SOURCE_BREAKERS["baostock"]
    if not breaker.can_execute():
        raise RuntimeError("BaoStock 数据源处于熔断冷却期，请稍后再试。")

    import baostock as bs

    lg = bs.login()
    if lg.error_code != "0":
        breaker.record_failure(f"BaoStock login failed: {lg.error_msg}")
        raise RuntimeError(f"BaoStock 登录失败: {lg.error_msg}")

    frames: List[pd.DataFrame] = []
    try:
        target_codes = [_to_bs_code(c) for c in codes] if codes else _fetch_baostock_universe_codes(bs, end_dt)
        if not target_codes:
            target_codes = _fetch_baostock_universe_codes(bs, "2024-12-31")

        fields = "date,code,open,high,low,close,volume,amount,turn,tradestatus,isST"
        for bs_code in target_codes:
            rs = bs.query_history_k_data_plus(
                bs_code,
                fields,
                start_date=start_date,
                end_date=end_dt,
                frequency="d",
                adjustflag="2",
            )
            if rs.error_code != "0":
                continue
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if rows:
                df_one = pd.DataFrame(rows, columns=rs.fields)
                frames.append(df_one)
        breaker.record_success()
    except Exception as exc:
        breaker.record_failure(exc)
        raise
    finally:
        try:
            bs.logout()
        except Exception:
            pass

    if not frames:
        raise RuntimeError("BaoStock 历史面板拉取结果为空，请检查日期范围或网络连接。")

    panel = pd.concat(frames, ignore_index=True)
    panel["code"] = panel["code"].apply(_clean_code)
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for num_col in ("open", "high", "low", "close", "volume", "amount", "turn"):
        if num_col in panel.columns:
            panel[num_col] = pd.to_numeric(panel[num_col], errors="coerce")
    panel["is_st"] = panel.get("isST", "0").astype(str).eq("1")
    panel["is_suspended"] = panel.get("tradestatus", "1").astype(str).eq("0") | (panel["volume"].fillna(0.0) <= 0.0)
    panel["price"] = panel["close"]

    panel = (
        panel.dropna(subset=["code", "date", "close"])
        .drop_duplicates(subset=["code", "date"], keep="last")
        .sort_values(["code", "date"])
        .reset_index(drop=True)
    )

    tmp_path = str(out_file) + f".{os.getpid()}.tmp"
    panel.to_parquet(tmp_path, index=False, compression="snappy")
    os.replace(tmp_path, out_file)
    logger.info(f"✅ 5年历史日线面板构建完成: {out_file} ({len(panel):,} 行, {panel['code'].nunique()} 只标的)")
    return out_file


def append_daily_to_panel(
    daily_df: pd.DataFrame,
    trade_date: str,
    panel_path: Optional[str] = None,
    allow_partial: bool = False,
) -> Optional[Path]:
    """
    将已通过双源对账的收盘日线安全并入 kline_panel.parquet，防止盘中残缺日线污染历史面板。
    """
    if daily_df is None or daily_df.empty:
        return None
    phase_ctx = get_market_phase_context()
    if not allow_partial and phase_ctx.is_partial_bar and trade_date > phase_ctx.effective_daily_bar_date.strftime("%Y-%m-%d"):
        logger.warning(f"跳过并入盘中未收盘日线 {trade_date} (有效基准日 {phase_ctx.effective_daily_bar_date})")
        return None

    settings = get_settings()
    target = Path(panel_path or os.path.join(settings.DATA_DIR, "kline_panel.parquet"))
    target.parent.mkdir(parents=True, exist_ok=True)

    df_new = daily_df.copy()
    if "date" not in df_new.columns:
        df_new["date"] = trade_date
    if "code" in df_new.columns:
        valid_sym_mask = df_new["code"].apply(lambda x: is_valid_a_share_symbol(x, include_bj=True))
        dropped_sym = int((~valid_sym_mask).sum())
        if dropped_sym > 0:
            logger.warning(f"[append_daily_to_panel] 过滤非法/指数撞码行 {dropped_sym} 条")
        df_new = df_new.loc[valid_sym_mask].copy()
        if df_new.empty:
            raise ValueError("append_daily_to_panel 过滤非 A 股/撞码代码后无有效记录")
    df_new["code"] = df_new["code"].apply(_clean_code)
    df_new["date"] = pd.to_datetime(df_new["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close"):
        if col not in df_new.columns and "close" in df_new.columns:
            df_new[col] = df_new["close"]
    df_new = validate_ohlc_dataframe(df_new, strict=True, context="append_daily_to_panel")
    if "price" not in df_new.columns and "close" in df_new.columns:
        df_new["price"] = df_new["close"]
    if "turn" not in df_new.columns:
        if "hsl" in df_new.columns:
            df_new["turn"] = pd.to_numeric(df_new["hsl"], errors="coerce")
        elif "换手率" in df_new.columns:
            df_new["turn"] = pd.to_numeric(df_new["换手率"], errors="coerce")

    if target.exists():
        df_old = pd.read_parquet(target)
        combined = pd.concat([df_old, df_new], ignore_index=True)
    else:
        combined = df_new

    combined = (
        combined.dropna(subset=["code", "date", "close"])
        .drop_duplicates(subset=["code", "date"], keep="last")
        .sort_values(["code", "date"])
        .reset_index(drop=True)
    )
    # 增量追加后按股票代码自动连续递增补齐缺失的 list_days，防止新增行出现 NaN
    if "list_days" in combined.columns and combined["list_days"].isna().any():
        ld_num = pd.to_numeric(combined["list_days"], errors="coerce")
        pos_in_grp = combined.groupby("code", sort=False).cumcount()
        anchor = (ld_num - pos_in_grp).groupby(combined["code"], sort=False).ffill()
        filled_ld = anchor + pos_in_grp
        combined["list_days"] = ld_num.fillna(filled_ld).fillna(pos_in_grp + 1)

    tmp_path = str(target) + f".{os.getpid()}.tmp"
    combined.to_parquet(tmp_path, index=False, compression="snappy")
    os.replace(tmp_path, target)
    return target


def fetch_top20_chip_and_flow(codes: List[str], timeout_sec: float = 8.0) -> Dict[str, Dict[str, Any]]:
    """
    决策 7-A: 仅对周一通过门禁的 Top-20 候选轻量化拉取筹码分布与主力资金流。
    带独立 600s 熔断器，任何限流或异常绝不阻塞周调仓主流程。
    """
    settings = get_settings()
    if not getattr(settings, "ENABLE_TOP20_CHIP_FLOW", True):
        return {c: {"status": "disabled"} for c in codes}

    breaker = DATA_SOURCE_BREAKERS["em_chip_flow"]
    if not breaker.can_execute():
        return {c: {"status": "circuit_open", "warning": "筹码/资金流源处于冷却期，降级使用本地量价指标"} for c in codes}

    results: Dict[str, Dict[str, Any]] = {}
    try:
        import akshare as ak
    except ImportError:
        return {c: {"status": "unavailable", "warning": "akshare 未安装"} for c in codes}

    for raw_code in codes[:20]:
        code = _clean_code(raw_code)
        item: Dict[str, Any] = {"status": "unavailable", "profit_ratio": None, "concentration_90": None, "main_net_inflow": None, "warning": ""}
        try:
            def _fetch_one(c: str = code) -> Dict[str, Any]:
                out: Dict[str, Any] = {}
                errs: List[str] = []
                try:
                    cyq_df = ak.stock_cyq_em(symbol=c, adjust="qfq")
                    if cyq_df is not None and not cyq_df.empty:
                        last = cyq_df.iloc[-1]
                        pr = pd.to_numeric(last.get("获利比例"), errors="coerce")
                        c90 = pd.to_numeric(last.get("90集中度"), errors="coerce")
                        avg_c = pd.to_numeric(last.get("平均成本"), errors="coerce")
                        # 全零防呆校验（吸收 DSA _is_meaningful_chip_distribution）
                        if pd.notna(avg_c) and float(avg_c) > 0 and pd.notna(c90) and float(c90) >= 0:
                            out["profit_ratio"] = round(float(pr) * 100 if float(pr) <= 1.0 else float(pr), 2) if pd.notna(pr) else None
                            out["concentration_90"] = round(float(c90), 4)
                            out["avg_cost"] = round(float(avg_c), 2)
                except Exception as exc:
                    errs.append(f"cyq:{exc}")

                try:
                    mkt = "sh" if c.startswith("6") else "sz"
                    flow_df = ak.stock_individual_fund_flow(stock=c, market=mkt)
                    if flow_df is not None and not flow_df.empty:
                        date_col = "日期" if "日期" in flow_df.columns else ("date" if "date" in flow_df.columns else None)
                        if date_col is not None:
                            flow_df = (
                                flow_df.assign(_sort_dt=pd.to_datetime(flow_df[date_col], errors="coerce"))
                                .sort_values("_sort_dt", kind="mergesort", na_position="first")
                                .drop(columns=["_sort_dt"])
                            )
                        last_f = flow_df.iloc[-1]
                        net_in = pd.to_numeric(last_f.get("主力净流入-净额"), errors="coerce")
                        if pd.notna(net_in) and np.isfinite(float(net_in)):
                            out["main_net_inflow"] = round(float(net_in), 2)
                except Exception as exc:
                    errs.append(f"flow:{exc}")
                if not out and errs:
                    raise RuntimeError("; ".join(errs))
                return out

            fetched = run_with_timeout_guard(_fetch_one, timeout_sec=timeout_sec, breaker=breaker)
            if fetched:
                item["status"] = "ok"
                item.update(fetched)
                if item["profit_ratio"] is not None and item["profit_ratio"] < 20.0:
                    item["warning"] = "⚠️ 上方套牢盘较重(获利比例<20%)"
                elif item["main_net_inflow"] is not None and item["main_net_inflow"] < -5e7:
                    item["warning"] = "⚠️ 主力近期大幅净流出"
        except Exception as exc:
            item["warning"] = f"筹码/资金流获取降级: {exc}"
            if breaker.get_snapshot()["state"] == "OPEN":
                results[code] = item
                for rest in codes[codes.index(raw_code) + 1 : 20]:
                    results[_clean_code(rest)] = {"status": "circuit_open", "warning": "熔断跳过"}
                break
        results[code] = item

    return results
