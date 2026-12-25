import pandas as pd
from src.risk.market_light import evaluate_market_light


def test_market_light_green_yellow_red_transitions():
    green_idx = {
        "status": "BULL_SAFE",
        "is_full_melted": False,
        "sh_index": {"close": 3400.0, "ma20": 3300.0, "ma5": 3380.0, "change_pct": 0.6},
        "sz_index": {"close": 11000.0, "ma20": 10700.0, "ma5": 10950.0, "change_pct": 0.8},
        "cyb_index": {"close": 2300.0, "ma20": 2200.0, "ma5": 2280.0, "change_pct": 1.1},
    }
    broad_up = pd.DataFrame({"change_pct": [1.5, 2.0, 0.8, 10.0, -0.5, 1.2, 3.0, 10.0]})
    res_g = evaluate_market_light(green_idx, broad_up)
    assert res_g["light"] == "GREEN"
    assert res_g["target_positions"] == 2
    assert res_g["freeze_buying"] is False
    assert res_g["score"] >= 60.0

    # 权重护盘背离：指数均值涨 >= 0.3% 但全市场上涨家数占比 <= 45% -> 封顶 55 分并降为 YELLOW 1 票
    breadth_weak = pd.DataFrame({"change_pct": [-1.2, -0.8, -2.0, 0.5, -1.5, -0.3, 0.2, -3.0, -1.0, 1.0]})
    res_div = evaluate_market_light(green_idx, breadth_weak)
    assert res_div["divergence_triggered"] is True
    assert res_div["score"] <= 55.0
    assert res_div["light"] == "YELLOW"
    assert res_div["target_positions"] == 1
    assert res_div["max_position_limit"] == 0.5

    # 三大指数全线共振熔断 -> RED 全面禁买留纯现金
    red_idx = {
        "status": "FULL_MELT",
        "is_full_melted": True,
        "sh_index": {"close": 3100.0, "ma20": 3300.0, "ma5": 3150.0, "change_pct": -1.5},
        "sz_index": {"close": 10000.0, "ma20": 10700.0, "ma5": 10200.0, "change_pct": -2.0},
        "cyb_index": {"close": 2000.0, "ma20": 2200.0, "ma5": 2050.0, "change_pct": -2.5},
    }
    res_r = evaluate_market_light(red_idx, breadth_weak)
    assert res_r["light"] == "RED"
    assert res_r["target_positions"] == 0
    assert res_r["max_position_limit"] == 0.0
    assert res_r["freeze_buying"] is True
