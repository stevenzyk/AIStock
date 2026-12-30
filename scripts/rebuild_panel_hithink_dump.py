"""
本地高内存 PC 专用：通过同花顺 Market Dumps (全市场 10 年未复权日K + 全市场复权事件 Parquet)
极速重建 5 年前复权 (QFQ) data/kline_panel.parquet。

安全与精度铁律：
- 受低内存护栏 check_low_ram_guard 保护（严禁在 1.7 GB 云主机运行）；
- S3 预签名 URL 仅在进程内短暂使用，绝不写入日志、stdout 或持久文件，临时 Parquet 用完即删；
- 严格遵循同花顺官方复权公式（references/Financial-API/python/marketdb/calculations/adjustment.py）；
- 在全量 10 年日 K 上统计真实 list_days 后再截取目标窗口，防止老股上市天数被截断误杀；
- 自动保留现有本地面板近期的 turn / is_st / is_suspended / name 字段并合并更新交易日。
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.data.hithink_provider import _hithink_get
from src.data.history_panel import (
    is_valid_a_share_symbol,
    validate_ohlc_dataframe,
    validate_panel_health_for_training,
)
from src.risk.intelligence_client import validate_safe_public_url
from src.utils.system_guard import LowMemoryGuardError, check_low_ram_guard

_ALLOWED_PREFIXES = ("600", "601", "603", "605", "000", "001", "002", "003", "300", "301", "688")


def _download_presigned_parquet(endpoint_path: str, dest_path: Path, timeout: float = 180.0) -> int:
    """签名获取 S3 预签名下载链接并立即流式下载至 dest_path（绝不打印/记录预签名 URL）。"""
    data = _hithink_get(endpoint_path, timeout=30.0)
    url = str(data.get("presigned_url") or "").strip()
    if not url:
        raise RuntimeError(f"Market Dump 端点未返回有效 presigned_url: {endpoint_path}")
    validate_safe_public_url(url)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".dl_tmp")
    total_bytes = 0
    try:
        with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Market Dump 文件下载失败 (HTTP {resp.status_code}, endpoint={endpoint_path})")
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        total_bytes += len(chunk)
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return total_bytes


def _ms_to_shanghai_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")


def _compute_qfq_panel(
    df_k: pd.DataFrame,
    df_ev: pd.DataFrame,
    start_date: str,
) -> pd.DataFrame:
    """向量化复现同花顺官方前复权计算，并保留全量 10 年统计的 list_days。"""
    # 1. 清洗日 K（必须在剥离 .SH/.SZ 之前按交易所+代码段配对过滤，彻底杜绝 000xxx.SH 指数覆盖深市股票！）
    df_k = df_k.copy()
    raw_thscode_k = df_k["thscode"].astype(str).str.strip()
    valid_k_mask = raw_thscode_k.apply(lambda x: is_valid_a_share_symbol(x, include_bj=False))
    dropped_k = int((~valid_k_mask).sum())
    if dropped_k > 0:
        print(f"      [防撞码] daily-k 已剔除非 A 股/指数代码记录: {dropped_k:,} 行")
    df_k = df_k.loc[valid_k_mask].copy()
    df_k["code"] = df_k["thscode"].astype(str).str.split(".").str[0].str.zfill(6)
    df_k = df_k[df_k["code"].str.startswith(_ALLOWED_PREFIXES)].copy()
    df_k["date"] = _ms_to_shanghai_date(df_k["date_ms"])
    df_k["date_ts"] = pd.to_datetime(df_k["date"])

    rename_map = {
        "open_price": "open",
        "high_price": "high",
        "low_price": "low",
        "close_price": "close",
        "turnover": "amount",
    }
    df_k = df_k.rename(columns=rename_map)
    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in df_k.columns:
            df_k[col] = pd.to_numeric(df_k[col], errors="coerce")
        else:
            df_k[col] = np.nan

    df_k = (
        df_k[["code", "date", "date_ts", "open", "high", "low", "close", "volume", "amount"]]
        .dropna(subset=["code", "date", "close"])
        .drop_duplicates(subset=["code", "date"], keep="last")
        .sort_values(["code", "date"])
        .reset_index(drop=True)
    )

    # 在全量 10 年历史基础上计算真实累计交易日数 list_days（避免截断误杀老股）
    df_k["list_days"] = df_k.groupby("code", sort=False).cumcount().astype(np.int32) + 1
    df_k["prev_close"] = df_k.groupby("code", sort=False)["close"].shift(1)

    # 2. 清洗复权事件并 merge_asof 对齐到 >= ex_date 的首个交易日（同样先按交易所+代码段配对过滤）
    ev = df_ev.copy()
    ev_valid_mask = ev["thscode"].astype(str).str.strip().apply(lambda x: is_valid_a_share_symbol(x, include_bj=False))
    ev = ev.loc[ev_valid_mask].copy()
    ev["code"] = ev["thscode"].astype(str).str.split(".").str[0].str.zfill(6)
    ev = ev[ev["code"].isin(set(df_k["code"].unique()))].copy()
    ev["ex_date"] = _ms_to_shanghai_date(ev["ex_date_ms"])
    ev["ex_date_ts"] = pd.to_datetime(ev["ex_date"])
    for col in ("dividend_per_share", "per_share_bonus", "allotment_ratio", "allotment_price"):
        ev[col] = pd.to_numeric(ev[col], errors="coerce").fillna(0.0) if col in ev.columns else 0.0

    kline_keys = df_k[["code", "date_ts", "date", "prev_close"]].sort_values(["date_ts", "code"]).reset_index(drop=True)
    ev_sorted = ev[["code", "ex_date_ts", "dividend_per_share", "per_share_bonus", "allotment_ratio", "allotment_price"]].sort_values(["ex_date_ts", "code"]).reset_index(drop=True)

    aligned = pd.merge_asof(
        ev_sorted,
        kline_keys,
        left_on="ex_date_ts",
        right_on="date_ts",
        by="code",
        direction="forward",
    )
    del ev, ev_sorted, kline_keys
    gc.collect()

    aligned = aligned.dropna(subset=["date", "prev_close"])
    denom = aligned["prev_close"] - aligned["dividend_per_share"] + aligned["allotment_ratio"] * aligned["allotment_price"]
    numer = aligned["prev_close"] * (1.0 + aligned["per_share_bonus"] + aligned["allotment_ratio"])
    valid = (aligned["prev_close"] > 0) & (denom > 0) & (numer > 0)
    aligned = aligned.loc[valid].copy()
    aligned["ln_ratio"] = np.log(numer.loc[valid] / denom.loc[valid])
    aligned = aligned[np.isfinite(aligned["ln_ratio"])]

    daily_ln = aligned.groupby(["code", "date"], as_index=False)["ln_ratio"].sum()
    del aligned
    gc.collect()

    df_k = df_k.merge(daily_ln, on=["code", "date"], how="left")
    df_k["ln_ratio"] = df_k["ln_ratio"].fillna(0.0)
    del daily_ln
    gc.collect()

    df_k = df_k.sort_values(["code", "date"]).reset_index(drop=True)
    cum_ln = df_k.groupby("code", sort=False)["ln_ratio"].cumsum()
    last_ln = cum_ln.groupby(df_k["code"], sort=False).transform("last")
    ff = np.exp((cum_ln - last_ln).to_numpy(dtype=np.float64))

    for col in ("open", "high", "low", "close"):
        df_k[col] = (df_k[col].to_numpy(dtype=np.float64) * ff).astype(np.float32)
    df_k["volume"] = df_k["volume"].astype(np.float32)
    df_k["amount"] = df_k["amount"].astype(np.float32)
    df_k["price"] = df_k["close"]
    df_k["change_pct"] = (df_k.groupby("code", sort=False)["close"].pct_change() * 100.0).astype(np.float32)
    df_k["is_suspended"] = df_k["volume"].fillna(0.0) <= 0.0

    # 截取目标训练窗口（>= start_date）
    out = df_k[df_k["date"] >= start_date].copy()
    out = out[["code", "date", "open", "high", "low", "close", "volume", "amount", "price", "change_pct", "list_days", "is_suspended"]].reset_index(drop=True)
    del df_k
    gc.collect()
    return out


def rebuild_panel_from_hithink(start_date: str = "2021-01-01", force_low_ram: bool = False) -> Path:
    ram_ok, ram_mb, ram_msg = check_low_ram_guard(
        operation_name="同花顺 Market Dumps 5年面板重建",
        force=force_low_ram,
    )
    if not ram_ok:
        raise LowMemoryGuardError(ram_msg)

    t0 = time.time()
    settings = get_settings()
    data_dir = Path(settings.DATA_DIR)
    target_panel = data_dir / "kline_panel.parquet"
    tmp_dir = data_dir / ".dump_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    k_file = tmp_dir / "daily_k_full.parquet"
    ev_file = tmp_dir / "adjustment_factors.parquet"

    existing_recent_meta: Optional[pd.DataFrame] = None
    old_check_prices: Dict[str, tuple[str, float]] = {}
    if target_panel.exists():
        try:
            old_df = pd.read_parquet(target_panel)
            old_df["code"] = old_df["code"].astype(str).str.split(".").str[0].str.zfill(6)
            old_df["date"] = pd.to_datetime(old_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            for sym in ("600519", "000001"):
                sub = old_df[old_df["code"] == sym].sort_values("date")
                if not sub.empty:
                    old_check_prices[sym] = (str(sub["date"].iloc[-1]), float(sub["close"].iloc[-1]))
            keep_cols = [c for c in ("code", "date", "open", "high", "low", "close", "volume", "amount", "turn", "is_st", "is_suspended", "name", "price", "list_days", "change_pct") if c in old_df.columns]
            existing_recent_meta = old_df[keep_cols].copy()
            del old_df
            gc.collect()
        except Exception as exc:
            print(f"[提示] 读取现有面板辅助列跳过: {exc}")

    try:
        print(f"[1/4] 下载同花顺 Market Dumps (本机物理内存: {ram_mb:.0f} MB)...")
        t_dl = time.time()
        b_k = _download_presigned_parquet("/api/dump/market-dumps/daily-k/download-url", k_file)
        b_ev = _download_presigned_parquet("/api/dump/market-dumps/adjustment-factors/download-url", ev_file)
        print(f"      下载完成 ({time.time()-t_dl:.1f}s): daily-k={b_k/1024/1024:.1f}MB, adj-events={b_ev/1024/1024:.2f}MB")

        print(f"[2/4] 计算前复权 (QFQ) 与全量 list_days，截取 >= {start_date}...")
        df_k = pd.read_parquet(k_file)
        df_ev = pd.read_parquet(ev_file)
        print(f"      原始规模: daily-k={len(df_k):,} 行, adj-events={len(df_ev):,} 行")
        panel = _compute_qfq_panel(df_k, df_ev, start_date=start_date)
        del df_k, df_ev
        gc.collect()

        print("[3/4] 回填申万名称/ST/换手率并合并云端更新交易日...")
        sw_file = data_dir / "industry_sw.parquet"
        name_map: Dict[str, str] = {}
        if sw_file.exists():
            df_sw = pd.read_parquet(sw_file)
            df_sw["code"] = df_sw["code"].astype(str).str.split(".").str[0].str.zfill(6)
            name_map = df_sw.set_index("code")["name"].to_dict()

        panel["name"] = panel["code"].map(name_map).fillna(panel["code"])
        panel["turn"] = np.float32(np.nan)
        panel["is_st"] = panel["name"].astype(str).str.contains("ST|退", regex=True, na=False)

        if existing_recent_meta is not None and not existing_recent_meta.empty:
            # 1) 精确回填近期 turn / is_st / name 到重叠的 (code, date)，排除疑似指数撞码脏行避免污染换手率
            clean_meta_mask = ~(
                existing_recent_meta["code"].str.startswith("000")
                & (
                    (pd.to_numeric(existing_recent_meta["close"], errors="coerce") > 800.0)
                    | (
                        (pd.to_numeric(existing_recent_meta["close"], errors="coerce") > 100.0)
                        & (pd.to_numeric(existing_recent_meta["amount"], errors="coerce") > 3e10)
                    )
                )
            )
            clean_old_meta = existing_recent_meta.loc[clean_meta_mask]
            fill_cols = [c for c in ("turn", "is_st", "name") if c in clean_old_meta.columns]
            if fill_cols:
                meta_sub = clean_old_meta[["code", "date"] + fill_cols].drop_duplicates(subset=["code", "date"], keep="last")
                merged_meta = panel.merge(meta_sub, on=["code", "date"], how="left", suffixes=("", "_old"))
                for c in fill_cols:
                    old_c = f"{c}_old"
                    if old_c in merged_meta.columns:
                        merged_meta[c] = merged_meta[old_c].combine_first(merged_meta[c])
                        merged_meta = merged_meta.drop(columns=[old_c])
                panel = merged_meta
                del meta_sub, merged_meta, clean_old_meta
                gc.collect()

            # 2) 若现有云端面板包含比 daily-k 更新的交易日，仅保留通过 OHLC 物理校验的干净交易日
            max_dump_date = str(panel["date"].max())
            newer_rows = existing_recent_meta[existing_recent_meta["date"] > max_dump_date].copy()
            if not newer_rows.empty:
                kept_newer: List[pd.DataFrame] = []
                for dt_k, grp in newer_rows.groupby("date"):
                    try:
                        clean_grp = validate_ohlc_dataframe(grp, strict=True, context=f"rebuild_keep_{dt_k}")
                        kept_newer.append(clean_grp)
                    except ValueError as vexc:
                        print(f"      [丢弃旧脏日线] 跳过 {dt_k}: {vexc}")
                if kept_newer:
                    newer_clean = pd.concat(kept_newer, ignore_index=True)
                    for c in panel.columns:
                        if c not in newer_clean.columns:
                            newer_clean[c] = np.nan
                    newer_clean = newer_clean[panel.columns]
                    panel = pd.concat([panel, newer_clean], ignore_index=True)
                    print(f"      已合并干净较新交易日 {len(newer_clean):,} 行 (> {max_dump_date})")

        panel["turn"] = pd.to_numeric(panel["turn"], errors="coerce").astype(np.float32)
        panel["is_st"] = panel["is_st"].fillna(False).astype(bool)
        panel["is_suspended"] = panel["is_suspended"].fillna(False).astype(bool)
        panel = (
            panel.drop_duplicates(subset=["code", "date"], keep="last")
            .sort_values(["code", "date"])
            .reset_index(drop=True)
        )

        health = validate_panel_health_for_training(panel, context="rebuild_panel_hithink_dump")
        print(f"      健康预检通过: {health}")

        print(f"[4/4] 原子写入 {target_panel}...")
        out_tmp = target_panel.with_suffix(".parquet.rebuild_tmp")
        panel.to_parquet(out_tmp, compression="snappy", index=False)
        os.replace(out_tmp, target_panel)

        n_dates = int(panel["date"].nunique())
        n_codes = int(panel["code"].nunique())
        min_d, max_d = str(panel["date"].min()), str(panel["date"].max())
        size_mb = target_panel.stat().st_size / (1024 * 1024)
        print(
            f"✅ 5年前复权面板重建完成 ({time.time()-t0:.1f}s): "
            f"{len(panel):,} 行 | {n_codes} 只标的 | {n_dates} 个交易日 ({min_d} ~ {max_d}) | {size_mb:.1f} MB"
        )
        for sym in ("600519", "000001"):
            sub = panel[panel["code"] == sym]
            if not sub.empty:
                new_d, new_c = str(sub["date"].iloc[-1]), float(sub["close"].iloc[-1])
                old_info = old_check_prices.get(sym)
                if old_info:
                    diff_pct = (new_c - old_info[1]) / old_info[1] * 100.0 if old_info[1] > 0 else 0.0
                    print(f"   抽检 {sym}: 新 {new_d}={new_c:.2f} vs 原云端 {old_info[0]}={old_info[1]:.2f} (差异 {diff_pct:+.3f}%)")
                else:
                    print(f"   抽检 {sym}: 新 {new_d}={new_c:.2f}")
        return target_panel
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Rebuild 5-year QFQ kline_panel.parquet via Hithink Market Dumps")
    parser.add_argument("--start-date", default="2021-01-01", help="Start date YYYY-MM-DD (default: 2021-01-01)")
    parser.add_argument("--force-low-ram", action="store_true", help="Bypass <2500MB RAM guard")
    args = parser.parse_args()
    rebuild_panel_from_hithink(start_date=args.start_date, force_low_ram=args.force_low_ram)


if __name__ == "__main__":
    main()
