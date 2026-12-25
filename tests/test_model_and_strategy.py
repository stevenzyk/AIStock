from src.strategy.industry_filter import select_top_candidates_with_industry_exclusion
from src.strategy.buffer_zone import evaluate_buffer_zone_rebalancing

def test_industry_exclusion():
    scored_stocks = [
        {"code": "300001", "name": "个股A", "score": 0.85, "industry": "电子", "price": 20.0},
        {"code": "300002", "name": "个股B", "score": 0.82, "industry": "电子", "price": 18.0}, # 同行业需跳过
        {"code": "600003", "name": "个股C", "score": 0.79, "industry": "医药生物", "price": 22.0}, # 不同行业
    ]
    selected = select_top_candidates_with_industry_exclusion(scored_stocks, n=2)
    assert len(selected) == 2
    assert selected[0]["code"] == "300001"
    assert selected[1]["code"] == "600003"
    assert selected[1]["industry"] != selected[0]["industry"]

def test_buffer_zone_hold():
    current_holdings = ["300001", "600003"]
    # 300001 排名第 3 (<= 8), 600003 排名第 7 (<= 8)
    market_rankings = {
        "300001": {"rank": 3, "score": 0.80, "industry": "电子"},
        "600003": {"rank": 7, "score": 0.72, "industry": "医药生物"},
    }
    decision = evaluate_buffer_zone_rebalancing(current_holdings, market_rankings)
    assert decision["sells"] == []
    assert decision["holds"] == ["300001", "600003"]

def test_buffer_zone_trigger_sell():
    current_holdings = ["300001", "600003"]
    # 300001 维持前 3，600003 跌到第 18 (> 15)
    market_rankings = {
        "300001": {"rank": 3, "score": 0.80, "industry": "电子"},
        "600003": {"rank": 18, "score": 0.50, "industry": "医药生物"},
    }
    decision = evaluate_buffer_zone_rebalancing(current_holdings, market_rankings)
    assert decision["sells"] == ["600003"]
    assert decision["holds"] == ["300001"]

def test_alpha_features_no_lookahead():
    import pandas as pd
    import numpy as np
    from src.factors.alpha158 import compute_alpha_features

    df = pd.DataFrame({
        "code": ["000001"] * 30,
        "date": pd.date_range("2024-01-01", periods=30),
        "close": np.linspace(10, 20, 30),
        "volume": [1000] * 30,
    })
    feat = compute_alpha_features(df)
    assert "ret_1d" in feat.columns
    assert "close_ma20" in feat.columns
    assert feat.shape[1] >= 32
    # Check that t=0 has no future leakage (warmup stays NaN)
    assert pd.isna(feat["ret_1d"].iloc[0])

def test_lgb_model_train_predict(tmp_path):
    import pandas as pd
    import numpy as np
    from src.models.lgb_model import QuantLGBModel

    X = pd.DataFrame(np.random.randn(100, 4), columns=["f1", "f2", "f3", "f4"])
    y = pd.Series(np.random.randn(100))

    model = QuantLGBModel()
    model.train(X, y)
    preds = model.predict(X)
    assert len(preds) == 100
    assert model.get_num_trees() == 100
    imp = model.get_feature_importance()
    assert len(imp) == 4

    model_path = str(tmp_path / "model.txt")
    model.save(model_path)
    loaded_model = QuantLGBModel()
    loaded_model.load(model_path)
    preds_loaded = loaded_model.predict(X)
    assert np.allclose(preds, preds_loaded)

def test_train_pipeline_execution(tmp_path):
    import numpy as np
    import pandas as pd
    from scripts.train_model import train_pipeline

    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2026-01-05", periods=70)
    codes = [f"300{str(i).zfill(3)}" for i in range(1, 13)]
    rows = []
    for c_idx, code in enumerate(codes):
        price = 12.0 + c_idx * 0.8
        for d in dates:
            ret = rng.normal(0.001, 0.02)
            open_p = round(price * (1.0 + rng.normal(0.0, 0.004)), 2)
            close_p = round(max(2.0, open_p * (1.0 + ret)), 2)
            high_p = round(max(open_p, close_p) * 1.015, 2)
            low_p = round(min(open_p, close_p) * 0.985, 2)
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "code": code,
                "name": f"样本股{c_idx}",
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": float(rng.integers(20000, 80000)),
                "amount": float(rng.integers(200000, 800000)),
                "industry": "电子" if c_idx % 2 == 0 else "机械设备",
            })
            price = close_p

    panel_path = str(tmp_path / "kline_panel.parquet")
    pd.DataFrame(rows).to_parquet(panel_path, index=False)

    model_path = str(tmp_path / "model.txt")
    model = train_pipeline(data_path=panel_path, output_path=model_path)
    assert hasattr(model, "summary")
    summary = model.summary
    assert summary["status"] == "success"
    assert summary["objective"] == "huber"
    assert summary["sample_count"] > 0
    assert summary["num_trees"] > 0
    assert summary["feature_count"] >= 30
    assert "oos_rank_ic" in summary


