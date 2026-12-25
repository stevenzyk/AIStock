import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import datetime
from typing import Dict, Any
from src.config import get_settings
from src.storage.json_storage import read_json_safe, atomic_write_json
from src.notify.feishu import build_portfolio_sync_card, send_feishu_card


def apply_cli_trade_confirmation(
    portfolio: Dict[str, Any],
    code: str,
    action: str,
    price: float,
    shares: int,
    name: str = "自选股",
    industry: str = "其他",
    trade_date: str | None = None,
) -> Dict[str, Any]:
    """
    执行单笔实盘成交通知账本核算（与 Web Tab 4 及免 5 税费口径严格对齐）：
    - 买入：扣除万 2.5（最低 5 元）佣金 + 万 0.08 过户费，按加权平均计算 cost_price，并置 T+1 锁定
    - 卖出：扣除万 2.5（最低 5 元）佣金 + 千 0.5 印花税 + 万 0.08 过户费
    """
    settings = get_settings()
    today_str = trade_date or datetime.date.today().strftime("%Y-%m-%d")
    if shares <= 0 or shares % 100 != 0:
        raise ValueError("成交股数必须大于 0 且为 100 股整倍数")
    if price <= 0:
        raise ValueError("成交均价必须大于 0")

    positions = portfolio.setdefault("positions", {})
    act = action.strip().upper()
    trade_amt = round(price * shares, 2)
    commission = max(round(trade_amt * settings.COMMISSION_RATE, 2), settings.MIN_COMMISSION)
    transfer_fee = round(trade_amt * settings.TRANSFER_FEE_RATE, 2)

    if act == "B":
        total_debit = round(trade_amt + commission + transfer_fee, 2)
        if total_debit > float(portfolio.get("cash", 0.0)):
            raise ValueError(f"账户可用资金不足 (需 ¥{total_debit:,.2f}, 可用 ¥{portfolio.get('cash', 0.0):,.2f})")

        portfolio["cash"] = round(float(portfolio["cash"]) - total_debit, 2)
        existing = positions.get(code, {})
        old_shares = int(existing.get("total_shares", existing.get("shares", 0)))
        old_cost = float(existing.get("cost_price", 0.0))
        new_total_shares = old_shares + shares
        avg_cost = round((old_cost * old_shares + price * shares) / new_total_shares, 4) if old_shares > 0 else price

        old_avail = int(existing.get("available_shares", 0))
        preserved_entry_date = existing.get("entry_date") or today_str
        lock_status = "UNLOCKED" if old_avail > 0 else "T1_LOCKED"
        entry_anchor = existing.get("entry_anchor")
        if not isinstance(entry_anchor, dict):
            from src.risk.holding_health import build_entry_anchor
            entry_anchor = build_entry_anchor(code, settings, entry_price=avg_cost, entry_date=preserved_entry_date)

        positions[code] = {
            "name": name or existing.get("name", "自选股"),
            "stock_name": name or existing.get("stock_name", "自选股"),
            "industry": industry or existing.get("industry", "其他"),
            "industry_sw1": industry or existing.get("industry_sw1", "其他"),
            "entry_date": preserved_entry_date,
            "shares": new_total_shares,
            "total_shares": new_total_shares,
            "available_shares": old_avail,
            "cost_price": avg_cost,
            "current_price": price,
            "stop_loss_price": round(avg_cost * (1.0 + settings.STOP_LOSS_THRESHOLD), 2),
            "max_price_since_entry": max(float(existing.get("max_price_since_entry", price)), price),
            "lock_status": lock_status,
            "entry_anchor": entry_anchor,
        }
        fee_total = round(commission + transfer_fee, 2)
    elif act == "S":
        if code not in positions:
            raise ValueError(f"当前未持有股票 {code}，无法卖出")
        current_shares = int(positions[code].get("total_shares", positions[code].get("shares", 0)))
        avail_shares = int(positions[code].get("available_shares", 0))
        if shares > avail_shares:
            raise ValueError(
                f"T+1 锁定拦截：当前可用可卖股数 ({avail_shares}) 不足，无法卖出 ({shares}) 股（总持仓 {current_shares} 股）"
            )
        if shares > current_shares:
            raise ValueError(f"卖出股数 ({shares}) 超过在手持仓 ({current_shares})")

        stamp_duty = round(trade_amt * settings.STAMP_DUTY_RATE, 2)
        fee_total = round(commission + stamp_duty + transfer_fee, 2)
        net_credit = round(trade_amt - fee_total, 2)
        portfolio["cash"] = round(float(portfolio["cash"]) + net_credit, 2)

        rem = current_shares - shares
        if rem <= 0:
            del positions[code]
        else:
            new_avail = max(0, avail_shares - shares)
            positions[code]["shares"] = rem
            positions[code]["total_shares"] = rem
            positions[code]["available_shares"] = new_avail
            positions[code]["current_price"] = price
            if new_avail == 0:
                positions[code]["lock_status"] = "T1_LOCKED"
    else:
        raise ValueError(f"不支持的交易方向: {action}")

    pos_val = sum(
        float(p.get("current_price", p.get("cost_price", 0.0))) * int(p.get("total_shares", p.get("shares", 0)))
        for p in positions.values()
    )
    portfolio["total_equity"] = round(float(portfolio["cash"]) + pos_val, 2)
    portfolio["total_asset"] = portfolio["total_equity"]
    portfolio["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {"portfolio": portfolio, "fee": fee_total, "trade_amount": trade_amt}


def cli_confirm():
    settings = get_settings()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    portfolio = read_json_safe(settings.LIVE_PORTFOLIO_FILE, {
        "updated_at": now_str,
        "cash": settings.TOTAL_CAPITAL,
        "total_asset": settings.TOTAL_CAPITAL,
        "positions": {}
    })
    print("=== AIStock 人机执行确认 CLI (v6 标准) ===")
    print(f"当前可用现金: {portfolio.get('cash', 0.0)} 元 | 当前持仓: {list(portfolio.get('positions', {}).keys())}")

    code = input("请输入成交股票代码 (直接回车退出): ").strip()
    if not code:
        return

    action = input("交易方向 (B=买入, S=卖出) [默认B]: ").strip().upper() or "B"
    price = float(input("请输入实际成交均价: ").strip())
    shares = int(input("请输入实际成交股数 (必须为100的整倍数): ").strip())

    name = "自选股"
    industry = "其他"
    if action == "B":
        name = input("请输入股票名称: ").strip() or "自选股"
        industry = input("请输入申万一级行业: ").strip() or "其他"

    try:
        res = apply_cli_trade_confirmation(
            portfolio=portfolio,
            code=code,
            action=action,
            price=price,
            shares=shares,
            name=name,
            industry=industry,
        )
    except ValueError as exc:
        print(f"❌ 错误: {exc}")
        return

    atomic_write_json(settings.LIVE_PORTFOLIO_FILE, res["portfolio"])
    print(
        f"✅ 实盘账本已成功原子写入！手续费: ¥{res['fee']:.2f} | "
        f"当前可用现金: ¥{res['portfolio']['cash']:,.2f} | 总资产: ¥{res['portfolio']['total_asset']:,.2f}"
    )

    try:
        card = build_portfolio_sync_card(
            total_asset=res["portfolio"]["total_asset"],
            cash=res["portfolio"]["cash"],
            positions_count=len(res["portfolio"]["positions"])
        )
        send_feishu_card(card)
    except Exception as e:
        print(f"飞书同步卡片通知提示: {e}")


if __name__ == "__main__":
    cli_confirm()
