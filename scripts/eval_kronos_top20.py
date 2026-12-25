"""
P3 离线研究脚本：在严格纯样本外窗口 (2026 年，晚于 Kronos 2025 预训练截止日)
实测 Kronos-mini (4.1M, CPU) 对 LightGBM Top-20 候选池的预测与下行尾部风险过滤效果。

特性：
- 仅依赖本地 references/Kronos 与其隔离虚拟环境 references/Kronos/.venv；
- 绝不修改或污染 AIStock 生产代码与 AIStock/.venv；
- 严格无未来函数：每个调仓日 t 仅使用 <= t 的行情与 PIT 财务数据；
- 保留 Kronos 蒙特卡洛全部独立采样路径 (绕过 KronosPredictor 内部 np.mean)，计算真实上涨概率与 P10 下行风险。
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KRONOS_REPO = PROJECT_ROOT / "references" / "Kronos"
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.factors.alpha158 import compute_alpha_features
from src.factors.fundamental import merge_fundamental_features
from src.models.lgb_model import QuantLGBModel, cross_sectional_standardize
from src.storage.json_storage import atomic_write_json
from src.strategy.industry_filter import select_top_candidates_with_industry_exclusion
from src.strategy.sniper_points import compute_sniper_plan
from src.strategy.universe import apply_universe_admission_gates


def _import_kronos():
    if not KRONOS_REPO.exists():
        raise FileNotFoundError(f"未找到 Kronos 仓库: {KRONOS_REPO}")
    if str(KRONOS_REPO) not in sys.path:
        sys.path.insert(0, str(KRONOS_REPO))
    try:
        import torch
        from model.kronos import Kronos, KronosPredictor, KronosTokenizer, calc_time_stamps, sample_from_logits
    except ImportError as exc:
        raise ImportError(
            "缺少 PyTorch/Kronos 依赖，请使用 references/Kronos/.venv/Scripts/python.exe 运行本脚本。"
        ) from exc
    return torch, Kronos, KronosTokenizer, KronosPredictor, calc_time_stamps, sample_from_logits


_MODEL_REGISTRY: Dict[str, Tuple[str, str, int]] = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}


def _load_kronos_model(variant: str = "mini", hf_mirror: bool = False, device: str = "cpu"):
    if hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    torch, Kronos, KronosTokenizer, KronosPredictor, calc_time_stamps, sample_from_logits = _import_kronos()

    v_key = str(variant or "mini").lower()
    if v_key not in _MODEL_REGISTRY:
        raise ValueError(f"不支持的 Kronos 规格: {variant}（可选: {list(_MODEL_REGISTRY.keys())}）")
    mod_id, tok_id, max_ctx = _MODEL_REGISTRY[v_key]
    try:
        tokenizer = KronosTokenizer.from_pretrained(tok_id)
        model = Kronos.from_pretrained(mod_id)
        used_source = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    except Exception as exc:
        if os.environ.get("HF_ENDPOINT"):
            raise
        print(f"[下载提示] 直连 Hugging Face 失败 ({exc})，自动切换 hf-mirror.com 镜像重试...")
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        tokenizer = KronosTokenizer.from_pretrained(tok_id)
        model = Kronos.from_pretrained(mod_id)
        used_source = "https://hf-mirror.com"

    model.eval()
    tokenizer.eval()
    predictor = KronosPredictor(model=model, tokenizer=tokenizer, device=device, max_context=max_ctx)
    return torch, predictor, calc_time_stamps, sample_from_logits, used_source, mod_id, tok_id


def _batch_mc_predict(
    torch,
    predictor,
    calc_time_stamps,
    sample_from_logits,
    df_list: List[pd.DataFrame],
    x_ts_list: List[pd.Series],
    y_ts_list: List[pd.Series],
    pred_len: int = 5,
    sample_count: int = 5,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
) -> np.ndarray:
    """
    批量执行 Kronos 自回归蒙特卡洛采样，保留全部独立路径返回 shape=(N, sample_count, pred_len, 6)。
    绕过 KronosPredictor.predict_batch 内部 np.mean，以准确提取上涨概率与 P10 下行分位。
    """
    price_cols = ["open", "high", "low", "close"]
    clip = predictor.clip
    max_context = predictor.max_context
    device = predictor.device

    xs, x_stamps, y_stamps, means, stds = [], [], [], [], []
    for df, x_ts, y_ts in zip(df_list, x_ts_list, y_ts_list):
        work = df.copy()
        if "volume" not in work.columns:
            work["volume"] = 0.0
        if "amount" not in work.columns:
            work["amount"] = work["volume"] * work[price_cols].mean(axis=1)
        x = work[price_cols + ["volume", "amount"]].values.astype(np.float32)
        mean = np.mean(x, axis=0)
        std = np.std(x, axis=0)
        x_norm = np.clip((x - mean) / (std + 1e-5), -clip, clip)
        xs.append(x_norm)
        x_stamps.append(calc_time_stamps(x_ts).values.astype(np.float32))
        y_stamps.append(calc_time_stamps(y_ts).values.astype(np.float32))
        means.append(mean)
        stds.append(std)

    n_series = len(xs)
    x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device)
    x_st_t = torch.from_numpy(np.stack(x_stamps, axis=0)).to(device)
    y_st_t = torch.from_numpy(np.stack(y_stamps, axis=0)).to(device)

    with torch.no_grad():
        x_rep = x_t.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(-1, x_t.size(1), x_t.size(2))
        xs_rep = x_st_t.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(-1, x_st_t.size(1), x_st_t.size(2))
        ys_rep = y_st_t.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(-1, y_st_t.size(1), y_st_t.size(2))

        x_token = predictor.tokenizer.encode(x_rep, half=True)
        init_len = x_rep.size(1)
        batch_size = x_token[0].size(0)
        total_len = init_len + pred_len
        full_stamp = torch.cat([xs_rep, ys_rep], dim=1)

        gen_pre = x_token[0].new_empty(batch_size, pred_len)
        gen_post = x_token[1].new_empty(batch_size, pred_len)
        pre_buf = x_token[0].new_zeros(batch_size, max_context)
        post_buf = x_token[1].new_zeros(batch_size, max_context)

        buf_len = min(init_len, max_context)
        start_idx = max(0, init_len - max_context)
        pre_buf[:, :buf_len] = x_token[0][:, start_idx: start_idx + buf_len]
        post_buf[:, :buf_len] = x_token[1][:, start_idx: start_idx + buf_len]

        for i in range(pred_len):
            cur_len = init_len + i
            win_len = min(cur_len, max_context)
            in_tok = [pre_buf[:, :win_len], post_buf[:, :win_len]] if cur_len <= max_context else [pre_buf, post_buf]
            ctx_end = cur_len
            ctx_start = max(0, ctx_end - max_context)
            cur_stamp = full_stamp[:, ctx_start:ctx_end, :].contiguous()

            s1_logits, context = predictor.model.decode_s1(in_tok[0], in_tok[1], cur_stamp)
            s_pre = sample_from_logits(s1_logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p, sample_logits=True)
            s2_logits = predictor.model.decode_s2(context, s_pre)
            s_post = sample_from_logits(s2_logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p, sample_logits=True)

            gen_pre[:, i] = s_pre.squeeze(-1)
            gen_post[:, i] = s_post.squeeze(-1)

            if cur_len < max_context:
                pre_buf[:, cur_len] = s_pre.squeeze(-1)
                post_buf[:, cur_len] = s_post.squeeze(-1)
            else:
                pre_buf.copy_(torch.roll(pre_buf, shifts=-1, dims=1))
                post_buf.copy_(torch.roll(post_buf, shifts=-1, dims=1))
                pre_buf[:, -1] = s_pre.squeeze(-1)
                post_buf[:, -1] = s_post.squeeze(-1)

        full_pre = torch.cat([x_token[0], gen_pre], dim=1)
        full_post = torch.cat([x_token[1], gen_post], dim=1)
        ctx_start = max(0, total_len - max_context)
        z = predictor.tokenizer.decode(
            [full_pre[:, ctx_start:total_len].contiguous(), full_post[:, ctx_start:total_len].contiguous()],
            half=True,
        )
        z = z[:, -pred_len:, :].reshape(n_series, sample_count, pred_len, -1).cpu().numpy()

    means_arr = np.stack(means, axis=0)[:, None, None, :]
    stds_arr = np.stack(stds, axis=0)[:, None, None, :]
    return z * (stds_arr + 1e-5) + means_arr


def _load_panel_for_oos(panel_path: Path, lookback: int, weeks: int) -> Tuple[pd.DataFrame, List[str], List[str], Dict[str, int]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(panel_path)
    avail = set(pf.schema_arrow.names)
    wanted = [
        c for c in (
            "code", "name", "date", "open", "high", "low", "close", "volume", "amount",
            "industry", "is_st", "isST", "is_suspended", "tradestatus", "change_pct", "list_days",
        ) if c in avail
    ]

    unique_dates_set = set()
    code_counts: Counter = Counter()
    has_list_days = "list_days" in avail
    meta_cols = ["date"] if has_list_days else ["code", "date"]
    for batch in pf.iter_batches(batch_size=200_000, columns=meta_cols):
        b = batch.to_pandas()
        d_ser = pd.to_datetime(b["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        mask = d_ser.notna()
        if mask.any():
            unique_dates_set.update(d_ser[mask].unique().tolist())
            if not has_list_days:
                c_ser = b.loc[mask, "code"].astype(str).str.split(".").str[0].str.zfill(6)
                code_counts.update(c_ser.value_counts().to_dict())

    all_dates = sorted(unique_dates_set)
    # 严格限定 2026 年（晚于 Kronos 2025 预训练截止日，防预训练泄漏）
    oos_eligible: List[str] = []
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    for d in all_dates:
        if d >= "2026-01-01" and date_to_idx[d] + 5 < len(all_dates):
            oos_eligible.append(d)

    # 每周取最后一个交易日作为信号日（周一开盘买 -> 周五收盘卖，匹配 AIStock 实盘）
    by_week: Dict[Tuple[int, int], str] = {}
    for d in oos_eligible:
        dt_obj = datetime.date.fromisoformat(d)
        iso = dt_obj.isocalendar()
        by_week[(iso[0], iso[1])] = d
    rebalance_dates = [by_week[k] for k in sorted(by_week.keys())][-weeks:]
    if not rebalance_dates:
        raise RuntimeError("2026 年样本外可用完整周不足，无法执行 Kronos-mini 评估。")

    earliest_idx = max(0, date_to_idx[rebalance_dates[0]] - max(lookback + 20, 140))
    cutoff_date = all_dates[earliest_idx]

    parts = []
    for batch in pf.iter_batches(batch_size=200_000, columns=wanted):
        chunk = batch.to_pandas()
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        chunk = chunk.dropna(subset=["date"])
        chunk = chunk[chunk["date"] >= cutoff_date]
        if chunk.empty:
            continue
        chunk["code"] = chunk["code"].astype(str).str.split(".").str[0].str.zfill(6)
        for col in ("open", "high", "low", "close", "volume", "amount", "change_pct"):
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype(np.float32)
        parts.append(chunk)

    df = pd.concat(parts, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    return df, all_dates, rebalance_dates, dict(code_counts)


def _safe_spearman(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 5:
        return None
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    r = spearmanr(x, y).statistic
    return round(float(r), 4) if np.isfinite(r) else None


def _summarize_strategy(returns: List[float]) -> Dict[str, Any]:
    if not returns:
        return {"weeks": 0, "cum_ret_pct": 0.0, "avg_week_ret_pct": 0.0, "win_rate_pct": 0.0, "worst_week_pct": 0.0, "max_drawdown_pct": 0.0}
    arr = np.array(returns, dtype=np.float64)
    eq = np.cumprod(1.0 + arr)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dds = (eq / peaks) - 1.0
    return {
        "weeks": len(returns),
        "cum_ret_pct": round(float((eq[-1] - 1.0) * 100.0), 2),
        "avg_week_ret_pct": round(float(np.mean(arr) * 100.0), 2),
        "win_rate_pct": round(float(np.mean(arr > 0) * 100.0), 1),
        "worst_week_pct": round(float(np.min(arr) * 100.0), 2),
        "max_drawdown_pct": round(float(np.min(dds) * 100.0), 2),
    }


def _avg_pair_return(picks: List[Dict[str, Any]]) -> float:
    if not picks:
        return 0.0
    # 模拟 2 槽位等权 (未满 2 槽位部分计 0% 现金收益)
    vals = [float(p["actual_ret"]) for p in picks[:2]]
    return float(sum(vals) / 2.0)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Kronos OOS on LightGBM Top-20 candidates")
    parser.add_argument("--model-variant", choices=["mini", "small", "base"], default="mini", help="Kronos model size variant")
    parser.add_argument("--weeks", type=int, default=48, help="Number of completed 2026 weeks to evaluate")
    parser.add_argument("--lookback", type=int, default=120, help="Historical K-line window length for Kronos")
    parser.add_argument("--samples", type=int, default=10, help="Monte Carlo sample paths per stock")
    parser.add_argument("--hf-mirror", action="store_true", help="Use hf-mirror.com directly")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    t0 = time.time()
    settings = get_settings()
    panel_path = Path(settings.DATA_DIR) / "kline_panel.parquet"
    model_path = Path(settings.MODELS_DIR) / "lgb_model.txt"
    fin_path = Path(settings.FINANCE_DIR) / "finance_panel.parquet"
    sw_path = Path(settings.DATA_DIR) / "industry_sw.parquet"

    print(f"[1/4] 流式加载 2026 纯样本外面板: {panel_path}")
    df_all, all_dates, rebalance_dates, code_counts = _load_panel_for_oos(panel_path, args.lookback, args.weeks)
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    print(f"      最新交易日: {all_dates[-1]} | 评估周数: {len(rebalance_dates)} ({rebalance_dates[0]} ~ {rebalance_dates[-1]})")

    if sw_path.exists():
        df_sw = pd.read_parquet(sw_path)
        df_sw["code"] = df_sw["code"].astype(str).str.split(".").str[0].str.zfill(6)
        ind_map = df_sw.set_index("code")["industry"].to_dict()
        name_map = df_sw.set_index("code")["name"].to_dict()
        df_all["industry"] = df_all["code"].map(ind_map).fillna(df_all.get("industry", "其他"))
        df_all["name"] = df_all["code"].map(name_map).fillna(df_all.get("name", df_all["code"]))
    else:
        df_all["industry"] = df_all.get("industry", "其他")
        df_all["name"] = df_all.get("name", df_all["code"])

    fin_raw = pd.read_parquet(fin_path) if fin_path.exists() else None
    if fin_raw is not None and "code" in fin_raw.columns:
        fin_raw["code"] = fin_raw["code"].astype(str).str.split(".").str[0].str.zfill(6)

    lgb_model = QuantLGBModel()
    lgb_model.load(str(model_path))
    expected_cols = lgb_model.model.feature_name()

    print(f"[2/4] 加载 Kronos-{args.model_variant} 与对应 Tokenizer (CPU)...")
    torch, predictor, calc_time_stamps, sample_from_logits, hf_source, mod_id, tok_id = _load_kronos_model(
        variant=args.model_variant, hf_mirror=args.hf_mirror, device="cpu"
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"      模型加载完成: {mod_id} / {tok_id} (来源: {hf_source}, device=cpu)")

    # 预先按代码建立快速索引，方便提取真实未来收益与历史 120 日 K 线
    price_lookup = df_all.set_index(["code", "date"])[["open", "close"]]

    print(f"[3/4] 开始逐周评估 (Top-20, lookback={args.lookback}, samples={args.samples}, pred_len=5)...")
    weekly_records = []
    strat_rets = {"baseline_lgb": [], "kronos_only": [], "hybrid_a_tail_filter": [], "hybrid_b_rank_blend": []}
    ic_lists = {"lgb": [], "kronos": [], "hybrid_b": []}
    total_infer_sec = 0.0

    for wk_i, sig_date in enumerate(rebalance_dates, start=1):
        wk_t0 = time.time()
        sig_idx = date_to_idx[sig_date]
        future_dates = all_dates[sig_idx + 1: sig_idx + 6]
        buy_date, sell_date = future_dates[0], future_dates[-1]
        hist_start = all_dates[max(0, sig_idx - 75)]

        df_slice = df_all[(df_all["date"] >= hist_start) & (df_all["date"] <= sig_date)].copy().reset_index(drop=True)
        if "list_days" not in df_slice.columns and code_counts:
            # 近似截止 sig_date 的历史日数（按全量计数减去 sig_date 后交易日数）
            after_days = max(0, len(all_dates) - 1 - sig_idx)
            df_slice["list_days"] = df_slice["code"].map(lambda c: max(1, int(code_counts.get(c, 0)) - after_days))

        # 门禁衍生列（严格 <= sig_date）
        df_slice["price"] = df_slice["close"]
        amt_20 = df_slice.groupby("code", sort=False)["amount"].rolling(20, min_periods=5).mean().droplevel(0)
        df_slice["_amt_20"] = amt_20
        c_safe = df_slice["close"].replace(0.0, np.nan)
        amp_1d = (df_slice["high"] - df_slice["low"]) / c_safe
        df_slice["_amp_5"] = amp_1d.groupby(df_slice["code"], sort=False).rolling(5, min_periods=3).mean().droplevel(0)
        pct = df_slice.groupby("code", sort=False)["close"].pct_change().fillna(0.0)
        df_slice["is_consecutive_down_limit"] = (
            (pct <= -0.095).groupby(df_slice["code"], sort=False).rolling(3, min_periods=3).sum().droplevel(0).fillna(0.0) >= 3.0
        )
        df_slice["_cur_ma5"] = df_slice.groupby("code", sort=False)["close"].rolling(5, min_periods=1).mean().droplevel(0)

        feat = compute_alpha_features(df_slice)
        latest_mask = (df_slice["date"] == sig_date).to_numpy()
        df_latest = df_slice.loc[latest_mask].reset_index(drop=True)
        feat_latest = feat.loc[latest_mask].reset_index(drop=True)

        if "ret_5d" in feat_latest.columns:
            ind_mean = feat_latest["ret_5d"].groupby(df_latest["industry"], sort=False).transform("mean")
            feat_latest["stock_minus_ind_ret_5d"] = (feat_latest["ret_5d"] - ind_mean).astype(np.float32)

        df_latest["amount_20d_rank_pct"] = df_latest["_amt_20"].rank(ascending=False, pct=True)
        df_latest["amplitude_5d_rank_pct"] = df_latest["_amp_5"].rank(ascending=False, pct=True)

        fin_pit = None
        if fin_raw is not None:
            f_sub = fin_raw
            if "effective_date" in f_sub.columns:
                eff_str = pd.to_datetime(f_sub["effective_date"], errors="coerce").dt.strftime("%Y-%m-%d")
                f_sub = f_sub[eff_str <= sig_date].sort_values("effective_date")
            fin_pit = f_sub.drop_duplicates(subset=["code"], keep="last").reset_index(drop=True)
            for fc in ("debt_to_assets", "goodwill_to_net_assets", "cashflow_to_assets", "roe", "net_profit_growth"):
                if fc in fin_pit.columns:
                    df_latest[fc] = df_latest["code"].map(fin_pit.set_index("code")[fc].to_dict())

        feat_latest["code"] = df_latest["code"].values
        feat_latest["date"] = sig_date
        feat_latest = merge_fundamental_features(feat_latest, fin_pit)
        X_pred = pd.DataFrame(index=feat_latest.index)
        for c in expected_cols:
            X_pred[c] = feat_latest[c] if c in feat_latest.columns else np.float32(np.nan)
        X_pred = cross_sectional_standardize(X_pred)
        df_latest["score"] = lgb_model.predict(X_pred)
        df_latest["close_ma5"] = df_latest["_cur_ma5"].fillna(df_latest["close"])
        df_latest["bias_ma5"] = np.where(df_latest["close_ma5"] > 0, (df_latest["close"] - df_latest["close_ma5"]) / df_latest["close_ma5"], 0.0)

        admitted = apply_universe_admission_gates(df_latest)
        admitted = admitted.sort_values("score", ascending=False).reset_index(drop=True)

        top_rows = []
        for _, r in admitted.iterrows():
            sniper = compute_sniper_plan(r.to_dict(), stop_loss_pct=settings.STOP_LOSS_THRESHOLD, max_bias_ma5_pct=settings.MAX_BIAS_MA5_PCT)
            if sniper["is_overheated"]:
                continue
            code = str(r["code"])
            # 确认未来买卖价存在（剔除停牌无成交样本）
            try:
                open_t1 = float(price_lookup.loc[(code, buy_date), "open"])
                close_t5 = float(price_lookup.loc[(code, sell_date), "close"])
            except KeyError:
                continue
            if not (np.isfinite(open_t1) and open_t1 > 0 and np.isfinite(close_t5) and close_t5 > 0):
                continue

            hist_sub = df_all[(df_all["code"] == code) & (df_all["date"] <= sig_date)].tail(args.lookback)
            if len(hist_sub) < args.lookback:
                continue
            ohlcv = hist_sub[["open", "high", "low", "close", "volume", "amount"]].copy()
            if ohlcv.isnull().values.any() or float(ohlcv["close"].iloc[-1]) <= 0:
                continue
            top_rows.append({
                "code": code,
                "name": str(r.get("name", code)),
                "industry": str(r.get("industry", "其他")),
                "lgb_score": float(r["score"]),
                "lgb_rank": len(top_rows) + 1,
                "last_close": float(ohlcv["close"].iloc[-1]),
                "actual_ret": (close_t5 / open_t1) - 1.0,
                "ohlcv": ohlcv,
                "x_ts": pd.to_datetime(hist_sub["date"]).reset_index(drop=True),
            })
            if len(top_rows) >= 20:
                break

        if len(top_rows) < 6:
            print(f"      [{wk_i}/{len(rebalance_dates)}] {sig_date} 有效 Top-20 不足 ({len(top_rows)})，跳过")
            continue

        y_ts = pd.Series(pd.to_datetime(future_dates))
        infer_t0 = time.time()
        paths = _batch_mc_predict(
            torch,
            predictor,
            calc_time_stamps,
            sample_from_logits,
            df_list=[item["ohlcv"] for item in top_rows],
            x_ts_list=[item["x_ts"] for item in top_rows],
            y_ts_list=[y_ts for _ in top_rows],
            pred_len=5,
            sample_count=args.samples,
        )
        infer_sec = time.time() - infer_t0
        total_infer_sec += infer_sec

        cands = []
        for idx_r, item in enumerate(top_rows):
            pred_closes_t5 = paths[idx_r, :, -1, 3]
            ret_paths = (pred_closes_t5 / item["last_close"]) - 1.0
            cands.append({
                "code": item["code"],
                "name": item["name"],
                "industry": item["industry"],
                "score": item["lgb_score"],
                "lgb_score": round(item["lgb_score"], 5),
                "lgb_rank": item["lgb_rank"],
                "actual_ret": float(item["actual_ret"]),
                "kronos_mean_ret_5d": float(np.mean(ret_paths)),
                "kronos_up_prob": float(np.mean(ret_paths > 0.0)),
                "kronos_p10_ret_5d": float(np.percentile(ret_paths, 10)),
            })

        # 计算 Kronos 排名与融合分
        k_sorted = sorted(cands, key=lambda x: x["kronos_mean_ret_5d"], reverse=True)
        for rk, c in enumerate(k_sorted, start=1):
            c["kronos_rank"] = rk
        for c in cands:
            c["hybrid_b_score"] = -(0.5 * c["lgb_rank"] + 0.5 * c["kronos_rank"])

        # 4 组策略选票
        picks_lgb = select_top_candidates_with_industry_exclusion(
            sorted(cands, key=lambda x: x["lgb_score"], reverse=True), n=2
        )
        picks_k = select_top_candidates_with_industry_exclusion(k_sorted, n=2)

        p10_q25 = float(np.percentile([c["kronos_p10_ret_5d"] for c in cands], 25))
        safe_pool = [
            c for c in cands
            if c["kronos_mean_ret_5d"] >= 0.0 and c["kronos_p10_ret_5d"] > p10_q25
        ]
        picks_ha = select_top_candidates_with_industry_exclusion(
            sorted(safe_pool, key=lambda x: x["lgb_score"], reverse=True), n=2
        )
        picks_hb = select_top_candidates_with_industry_exclusion(
            sorted(cands, key=lambda x: x["hybrid_b_score"], reverse=True), n=2
        )

        r_lgb = _avg_pair_return(picks_lgb)
        r_k = _avg_pair_return(picks_k)
        r_ha = _avg_pair_return(picks_ha)
        r_hb = _avg_pair_return(picks_hb)

        strat_rets["baseline_lgb"].append(r_lgb)
        strat_rets["kronos_only"].append(r_k)
        strat_rets["hybrid_a_tail_filter"].append(r_ha)
        strat_rets["hybrid_b_rank_blend"].append(r_hb)

        act_arr = [c["actual_ret"] for c in cands]
        ic_lgb = _safe_spearman([c["lgb_score"] for c in cands], act_arr)
        ic_k = _safe_spearman([c["kronos_mean_ret_5d"] for c in cands], act_arr)
        ic_hb = _safe_spearman([c["hybrid_b_score"] for c in cands], act_arr)
        if ic_lgb is not None:
            ic_lists["lgb"].append(ic_lgb)
        if ic_k is not None:
            ic_lists["kronos"].append(ic_k)
        if ic_hb is not None:
            ic_lists["hybrid_b"].append(ic_hb)

        wk_sec = round(time.time() - wk_t0, 2)
        print(
            f"      [{wk_i}/{len(rebalance_dates)}] {sig_date} -> ({buy_date}~{sell_date}) | "
            f"LGB={r_lgb*100:+.2f}% | Kronos={r_k*100:+.2f}% | HybridA={r_ha*100:+.2f}%(池{len(safe_pool)}) | "
            f"HybridB={r_hb*100:+.2f}% | 推理 {infer_sec:.1f}s (周总 {wk_sec:.1f}s)"
        )
        weekly_records.append({
            "signal_date": sig_date,
            "buy_date": buy_date,
            "sell_date": sell_date,
            "pool_size": len(cands),
            "hybrid_a_safe_pool_size": len(safe_pool),
            "infer_sec": round(infer_sec, 2),
            "returns": {
                "baseline_lgb": round(r_lgb, 5),
                "kronos_only": round(r_k, 5),
                "hybrid_a_tail_filter": round(r_ha, 5),
                "hybrid_b_rank_blend": round(r_hb, 5),
            },
            "picks": {
                "baseline_lgb": [f"{p['code']}({p['industry']})" for p in picks_lgb],
                "kronos_only": [f"{p['code']}({p['industry']})" for p in picks_k],
                "hybrid_a_tail_filter": [f"{p['code']}({p['industry']})" for p in picks_ha],
                "hybrid_b_rank_blend": [f"{p['code']}({p['industry']})" for p in picks_hb],
            },
            "top20_rank_ic": {"lgb": ic_lgb, "kronos": ic_k, "hybrid_b": ic_hb},
        })
        del df_slice, feat, df_latest, feat_latest, X_pred
        gc.collect()

    summary = {k: _summarize_strategy(v) for k, v in strat_rets.items()}
    mean_ic = {k: (round(float(np.mean(v)), 4) if v else None) for k, v in ic_lists.items()}
    report = {
        "model": mod_id,
        "tokenizer": tok_id,
        "model_variant": args.model_variant,
        "hf_source": hf_source,
        "device": "cpu",
        "lookback": args.lookback,
        "samples": args.samples,
        "return_口径": "gross_t1_open_to_t5_close",
        "window": f"{rebalance_dates[0]} ~ {rebalance_dates[-1]}",
        "total_infer_sec": round(total_infer_sec, 2),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "mean_top20_rank_ic": mean_ic,
        "strategy_summary": summary,
        "weekly_records": weekly_records,
    }

    out_file = Path(settings.LOGS_DIR) / f"kronos_{args.model_variant}_eval_report.json"
    atomic_write_json(str(out_file), report)

    print(f"\n[4/4] === Kronos-{args.model_variant} 纯样本外实证汇总 (毛收益 T+1开盘->T+5收盘) ===")
    print(f"Top-20 平均 Spearman RankIC: LGB={mean_ic['lgb']} | Kronos-{args.model_variant}={mean_ic['kronos']} | HybridB={mean_ic['hybrid_b']}")
    print(f"策略对比 (总推理耗时 {total_infer_sec:.1f}s / 全流程 {report['total_elapsed_sec']:.1f}s):")
    for key, label in (
        ("baseline_lgb", "Baseline (纯 LightGBM)"),
        ("kronos_only", f"Kronos-{args.model_variant} 单独排序"),
        ("hybrid_a_tail_filter", "Hybrid A (下行尾部过滤)"),
        ("hybrid_b_rank_blend", "Hybrid B (50/50 排名融合)"),
    ):
        s = summary[key]
        print(
            f"  - {label:26s} | 累计={s['cum_ret_pct']:+6.2f}% | 周均={s['avg_week_ret_pct']:+5.2f}% | "
            f"胜率={s['win_rate_pct']:5.1f}% | 最差周={s['worst_week_pct']:+6.2f}% | 最大回撤={s['max_drawdown_pct']:+6.2f}%"
        )
    print(f"完整报告已写入: {out_file}")


if __name__ == "__main__":
    main()
