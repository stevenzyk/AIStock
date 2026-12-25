from src.strategy.capital import allocate_positions

def test_allocate_two_positions_normal():
    candidates = [
        {"code": "300001", "name": "特锐德", "price": 24.50, "industry": "电力设备"},
        {"code": "600002", "name": "齐鲁石化", "price": 12.00, "industry": "基础化工"}
    ]
    alloc = allocate_positions(total_cash=50000.0, target_count=2, candidates=candidates)
    
    assert len(alloc["orders"]) == 2
    # 特锐德: 25,000 / 24.5 = 1020 -> 向下整手为 1000 股
    order1 = alloc["orders"][0]
    assert order1["code"] == "300001"
    assert order1["shares"] == 1000
    assert order1["cost"] == 24500.0
    assert order1["stop_loss_price"] == round(24.50 * 0.92, 2)
    
    # 齐鲁石化: 25,000 / 12.0 = 2083 -> 向下整手为 2000 股
    order2 = alloc["orders"][1]
    assert order2["code"] == "600002"
    assert order2["shares"] == 2000
    assert order2["cost"] == 24000.0
    
    assert alloc["remaining_cash"] == 1500.0
    assert alloc["is_fee_warning"] is False

def test_allocate_position_under_15000_warning():
    candidates = [
        {"code": "300001", "name": "特锐德", "price": 34.00, "industry": "电力设备"}
    ]
    # 单笔尝试分配 12000 触发告警
    alloc = allocate_positions(total_cash=24000.0, target_count=2, candidates=candidates)
    assert alloc["is_fee_warning"] is True


def test_allocate_position_below_free5_threshold_flag():
    candidates = [
        {"code": "300001", "name": "特锐德", "price": 18.00, "industry": "电力设备"},
        {"code": "600002", "name": "齐鲁石化", "price": 19.00, "industry": "基础化工"},
    ]
    # 每票约 18000 / 19000 元，高于 15000 但低于 20000 免5平衡线
    alloc = allocate_positions(total_cash=39000.0, target_count=2, candidates=candidates)
    assert alloc["is_fee_warning"] is False
    assert alloc["min_commission_penalty_warning"] is True
    assert alloc["orders"][0]["below_free5_threshold"] is True
    assert alloc["orders"][0]["effective_commission_rate"] > 0.00025
