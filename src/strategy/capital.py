import math
from typing import List, Dict, Any
from src.config import get_settings


def allocate_positions(
    total_cash: float,
    target_count: int,
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    5 万元小资金仓位切分与免 5 平衡线护栏:
    - 整手（100 股）向下取整
    - 单笔分配 < 15,000 元触发强制费率告警 (is_fee_warning)
    - 单笔实际成交额 < 20,000 元额外标记免 5 惩罚警告 (min_commission_penalty_warning) 与真实佣金率
    """
    settings = get_settings()
    if target_count <= 0 or not candidates:
        return {
            "orders": [],
            "remaining_cash": round(total_cash, 2),
            "is_fee_warning": False,
            "min_commission_penalty_warning": False,
        }

    target_per_stock = total_cash / target_count
    orders = []
    spent_cash = 0.0
    is_fee_warning = target_per_stock < settings.MIN_TRADE_AMOUNT
    min_comm_penalty = False

    for stock in candidates[:target_count]:
        price = float(stock["price"])
        if price <= 0:
            continue
        raw_shares = target_per_stock / price
        shares = math.floor(raw_shares / 100.0) * 100
        cost = round(shares * price, 2)
        if cost < settings.MIN_TRADE_AMOUNT:
            is_fee_warning = True
        if cost > 0 and cost < 20000.0:
            min_comm_penalty = True
        eff_comm_rate = round(max(settings.MIN_COMMISSION, cost * settings.COMMISSION_RATE) / cost, 6) if cost > 0 else 0.0
        stop_loss = round(price * (1.0 + settings.STOP_LOSS_THRESHOLD), 2)

        orders.append({
            "code": stock["code"],
            "name": stock.get("name", stock["code"]),
            "industry": stock.get("industry", "其他"),
            "price": price,
            "shares": shares,
            "cost": cost,
            "effective_commission_rate": eff_comm_rate,
            "below_free5_threshold": cost < 20000.0,
            "stop_loss_price": stop_loss,
        })
        spent_cash += cost

    remaining = round(total_cash - spent_cash, 2)
    return {
        "orders": orders,
        "remaining_cash": remaining,
        "is_fee_warning": is_fee_warning,
        "min_commission_penalty_warning": min_comm_penalty,
    }
