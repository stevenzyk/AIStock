import pandas as pd
import numpy as np

from src.config import get_settings
from src.strategy.sniper_points import compute_sniper_plan
from src.strategy.buffer_zone import evaluate_buffer_zone_rebalancing
from src.strategy.prediction_service import run_cross_sectional_prediction


def test_compute_sniper_plan_bias_and_rr():
    healthy = {"price": 10.10, "close_ma5": 10.00, "close_ma10": 9.80, "atr_14_pct": 0.03, "breakout_20d_pct": 0.02}
    plan = compute_sniper_plan(healthy, stop_loss_pct=-0.08, max_bias_ma5_pct=5.0)
    assert plan["is_overheated"] is False
    assert abs(plan["bias_ma5_pct"] - 1.0) < 0.05
    assert plan["stop_loss"] < 10.10
    assert plan["take_profit"] > 10.10
    assert plan["rr_ratio"] > 0

    hot = {"price": 11.00, "close_ma5": 10.00, "close_ma10": 9.60, "atr_14_pct": 0.04}
    hot_plan = compute_sniper_plan(hot, max_bias_ma5_pct=5.0)
    assert hot_plan["is_overheated"] is True
    assert hot_plan["bias_ma5_pct"] > 5.0


def test_buffer_zone_full_mode_margin_and_industry_inheritance():
    rankings = {
        "300001": {"rank": 4, "score": 0.06, "industry": "电子"},
        "300002": {"rank": 11, "score": 0.03, "industry": "医药"},
        "300003": {"rank": 18, "score": 0.01, "industry": "银行"},
    }
    scored = [
        {"code": "300010", "score": 0.05, "industry": "电子"},      # 与保留标的 300001 同属电子
        {"code": "300011", "score": 0.046, "industry": "计算机"},   # 跨行业，领先 300002 为 0.016 >= 0.015
    ]

    res = evaluate_buffer_zone_rebalancing(
        current_holdings=["300001", "300002", "300003"],
        market_rankings=rankings,
        scored_candidates=scored,
        keep_top=8,
        drop_top=15,
        buy_margin=0.015,
        max_positions=2,
    )
    assert "300001" in res["holds"]
    assert "300003" in res["sells"]
    assert "300002" in res["sells"]
    assert [b["code"] for b in res["buys"]] == ["300011"]

    # 若领先幅度仅有 0.020，但 300002 被 Tier-2 降级需 >= 0.030 才能替换 -> 保留 300002
    scored_narrow = [{"code": "300011", "score": 0.050, "industry": "计算机"}]
    res_tier2 = evaluate_buffer_zone_rebalancing(
        current_holdings=["300001", "300002"],
        market_rankings=rankings,
        scored_candidates=scored_narrow,
        keep_top=8,
        drop_top=15,
        buy_margin=0.015,
        max_positions=2,
        risk_downgraded_codes={"300002"},
    )
    assert set(res_tier2["holds"]) == {"300001", "300002"}

    # 兼容旧 2 参签名
    legacy = evaluate_buffer_zone_rebalancing(["300001", "300002", "300003"], rankings)
    assert set(legacy["holds"]) == {"300001", "300002"}
    assert legacy["sells"] == ["300003"]


def test_prediction_service_skips_overheated_bias_and_cascades_industry(tmp_path, monkeypatch):
    import os
    settings = get_settings()
    monkeypatch.setattr(settings, "ALLOW_CHINEXT", True)
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(settings, "PORTFOLIO_DIR", str(tmp_path / "storage" / "portfolio"))
    monkeypatch.setattr(settings, "MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(settings, "FINANCE_DIR", str(tmp_path / "data" / "finance_parquet"))

    os.makedirs(settings.DATA_DIR, exist_ok=True)
    os.makedirs(settings.PORTFOLIO_DIR, exist_ok=True)
    os.makedirs(settings.MODELS_DIR, exist_ok=True)

    dates = pd.bdate_range("2026-01-05", periods=25)
    rows = []
    stocks = [
        ("300001", "过热股", "电子", 10.0, 12.5),     # 最后一日跳涨远高于 5MA
        ("300002", "健康甲", "计算机", 10.0, 10.1),   # 健康，应入选
        ("300003", "健康同业", "计算机", 11.0, 11.1), # 同属计算机，互斥剔除
        ("300004", "健康乙", "医药生物", 12.0, 12.1), # 跨行业，应入选
        ("300005", "健康丙", "基础化工", 13.0, 13.05),
    ]
    for d_idx, d in enumerate(dates):
        for code, name, ind, p0, p_last in stocks:
            c = p_last if d_idx >= len(dates) - 2 else p0
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "code": code,
                "name": name,
                "industry": ind,
                "open": c,
                "high": c * 1.01,
                "low": c * 0.99,
                "close": c,
                "price": c,
                "volume": 100000.0,
                "amount": 1000000.0,
                "amount_20d_rank_pct": 0.4,
                "amplitude_5d_rank_pct": 0.5,
                "list_days": 500,
                "debt_to_assets": 0.35,
                "goodwill_to_net_assets": 0.05,
                "roe": 12.0,
                "net_profit_growth": 18.0,
                "is_consecutive_loss": False,
            })

    data_path = os.path.join(settings.DATA_DIR, "kline_panel.parquet")
    pd.DataFrame(rows).to_parquet(data_path, index=False)

    # Mock QuantLGBModel.predict 以确定性分数排序：过热股最高 -> 健康甲 -> 健康同业 -> 健康乙
    from src.models import lgb_model
    class _FixedModel:
        def __init__(self):
            self.model = None
        def load(self, p):
            return None
        def predict(self, X):
            return np.array([0.9, 0.8, 0.7, 0.6, 0.5][: len(X)])

    monkeypatch.setattr("src.strategy.prediction_service.QuantLGBModel", _FixedModel)
    # 创建一个假模型文件让 prediction_service 走 load 分支
    with open(os.path.join(settings.MODELS_DIR, "lgb_model.txt"), "w", encoding="utf-8") as f:
        f.write("dummy")

    results = run_cross_sectional_prediction(data_path=data_path)
    by_code = {r["code"]: r for r in results}
    assert "乖离过热" in by_code["300001"]["status"]
    assert "✅" in by_code["300002"]["status"]
    assert by_code["300003"]["status"].startswith("⏸️")
    assert "排他" in by_code["300003"]["status"]
    assert "✅" in by_code["300004"]["status"]
    assert os.path.exists(os.path.join(settings.PORTFOLIO_DIR, "filter_waterfall.json"))

    import json
    from src.strategy.universe import check_hard_filters
    cand_path = os.path.join(settings.PORTFOLIO_DIR, "ai_candidates.json")
    with open(cand_path, "r", encoding="utf-8") as f:
        persisted = json.load(f)
    persisted_by_code = {r["code"]: r for r in persisted}
    top1 = persisted_by_code["300002"]
    for field in (
        "amount_20d_rank_pct",
        "list_days",
        "amplitude_5d_rank_pct",
        "debt_to_assets",
        "goodwill_to_net_assets",
        "is_consecutive_loss",
        "secondary_buy",
        "rr_ok",
    ):
        assert field in top1
    assert top1["debt_to_assets"] == 0.35
    assert isinstance(top1["secondary_buy"], float) and top1["secondary_buy"] > 0
    assert isinstance(top1["rr_ok"], bool)
    assert check_hard_filters(top1, settings=settings)["passed"] is True


def test_prediction_service_trims_120d_cloud_panel_and_preserves_list_days(tmp_path, monkeypatch):
    import os
    import src.strategy.prediction_service as pred_mod

    settings = get_settings()
    monkeypatch.setattr(settings, "ALLOW_CHINEXT", True)
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(settings, "PORTFOLIO_DIR", str(tmp_path / "storage" / "portfolio"))
    monkeypatch.setattr(settings, "MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(settings, "FINANCE_DIR", str(tmp_path / "data" / "finance_parquet"))

    os.makedirs(settings.DATA_DIR, exist_ok=True)
    os.makedirs(settings.PORTFOLIO_DIR, exist_ok=True)
    os.makedirs(settings.MODELS_DIR, exist_ok=True)

    dates = pd.bdate_range("2026-06-01", periods=120)
    stocks = [
        ("300001", "云端甲", "电子", 10.0),
        ("300002", "云端乙", "计算机", 11.0),
        ("300003", "云端丙", "医药生物", 12.0),
    ]
    rows = []
    for d in dates:
        for code, name, ind, p in stocks:
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "code": code,
                "name": name,
                "industry": ind,
                "open": p,
                "high": p * 1.01,
                "low": p * 0.99,
                "close": p,
                "price": p,
                "volume": 100000.0,
                "amount": 1000000.0,
                "list_days": 500,
                "debt_to_assets": 0.35,
                "goodwill_to_net_assets": 0.05,
                "roe": 12.0,
                "net_profit_growth": 18.0,
                "is_consecutive_loss": False,
            })

    data_path = os.path.join(settings.DATA_DIR, "kline_panel.parquet")
    pd.DataFrame(rows).to_parquet(data_path, index=False)

    observed = {}
    orig_compute_alpha = pred_mod.compute_alpha_features

    def _spy_compute_alpha(df_in):
        observed["nunique_dates"] = int(df_in["date"].nunique())
        observed["list_days_min"] = float(df_in["list_days"].min())
        return orig_compute_alpha(df_in)

    class _FixedModel:
        def __init__(self):
            self.model = None
        def load(self, p):
            return None
        def predict(self, X):
            observed["pred_dtypes"] = {str(dt) for dt in X.dtypes}
            return np.array([0.9, 0.8, 0.7][: len(X)])

    monkeypatch.setattr(pred_mod, "compute_alpha_features", _spy_compute_alpha)
    monkeypatch.setattr(pred_mod, "QuantLGBModel", _FixedModel)
    with open(os.path.join(settings.MODELS_DIR, "lgb_model.txt"), "w", encoding="utf-8") as f:
        f.write("dummy")

    results = run_cross_sectional_prediction(data_path=data_path)
    assert observed["nunique_dates"] <= 75
    assert observed["list_days_min"] == 500
    assert observed["pred_dtypes"] == {"float32"}
    assert len([r for r in results if "✅" in r["status"]]) >= 2
    by_code = {r["code"]: r for r in results}
    assert by_code["300001"]["list_days"] >= 180
    assert by_code["300002"]["list_days"] >= 180


def test_prediction_service_batched_vs_single_batch_equivalence(tmp_path, monkeypatch):
    import os
    import src.strategy.prediction_service as pred_mod

    settings = get_settings()
    monkeypatch.setattr(settings, "ALLOW_CHINEXT", True)
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(settings, "PORTFOLIO_DIR", str(tmp_path / "storage" / "portfolio"))
    monkeypatch.setattr(settings, "MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(settings, "FINANCE_DIR", str(tmp_path / "data" / "finance_parquet"))

    os.makedirs(settings.DATA_DIR, exist_ok=True)
    os.makedirs(settings.PORTFOLIO_DIR, exist_ok=True)
    os.makedirs(settings.MODELS_DIR, exist_ok=True)

    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-08-01", periods=30)
    industries = ["电子", "计算机", "医药生物", "基础化工"]
    rows = []
    for i in range(12):
        code = f"300{101 + i:03d}"
        ind = industries[i % len(industries)]
        base = 10.0 + i * 0.5
        rets = rng.normal(0.001, 0.015, size=len(dates))
        closes = base * np.cumprod(1.0 + rets)
        for d, c in zip(dates, closes):
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "code": code,
                "name": f"标的{i}",
                "industry": ind,
                "open": float(c * 0.995),
                "high": float(c * 1.015),
                "low": float(c * 0.985),
                "close": float(c),
                "price": float(c),
                "volume": float(100000.0 + i * 5000.0),
                "amount": float(c * (100000.0 + i * 5000.0)),
                "list_days": 400 + i,
                "debt_to_assets": 0.30 + 0.01 * i,
                "goodwill_to_net_assets": 0.05,
                "roe": 12.0 + i,
                "net_profit_growth": 15.0 + i,
                "is_consecutive_loss": False,
            })

    data_path = os.path.join(settings.DATA_DIR, "kline_panel.parquet")
    pd.DataFrame(rows).to_parquet(data_path, index=False)

    class _LinearScoreModel:
        def __init__(self):
            self.model = None
        def load(self, p):
            return None
        def predict(self, X):
            cols = [c for c in ("ret_5d", "stock_minus_ind_ret_5d", "bias_ma5", "atr_14_pct") if c in X.columns]
            return X[cols].fillna(0.0).sum(axis=1).to_numpy()

    monkeypatch.setattr(pred_mod, "QuantLGBModel", _LinearScoreModel)
    with open(os.path.join(settings.MODELS_DIR, "lgb_model.txt"), "w", encoding="utf-8") as f:
        f.write("dummy")

    monkeypatch.setattr(pred_mod, "_INFERENCE_BATCH_SIZE", 1000)
    single_res = run_cross_sectional_prediction(data_path=data_path)

    monkeypatch.setattr(pred_mod, "_INFERENCE_BATCH_SIZE", 3)
    batched_res = run_cross_sectional_prediction(data_path=data_path)

    assert len(batched_res) == len(single_res) == 12
    single_map = {r["code"]: r for r in single_res}
    batched_map = {r["code"]: r for r in batched_res}
    for code in single_map:
        assert batched_map[code]["score"] == single_map[code]["score"]
        assert batched_map[code]["amount_20d_rank_pct"] == single_map[code]["amount_20d_rank_pct"]
        assert batched_map[code]["amplitude_5d_rank_pct"] == single_map[code]["amplitude_5d_rank_pct"]
        assert batched_map[code]["status"] == single_map[code]["status"]
    assert [r["code"] for r in batched_res if "✅" in r["status"]] == [r["code"] for r in single_res if "✅" in r["status"]]
