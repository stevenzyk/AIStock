from typing import Dict, Any
from src.config import get_settings
from src.storage.json_storage import atomic_write_json, read_json_safe


class PaperTradingSandbox:
    def __init__(self, portfolio_path: str, initial_cash: float = 50000.0):
        self.path = portfolio_path
        self.settings = get_settings()
        self.initial_cash = initial_cash
        self.portfolio = read_json_safe(portfolio_path, default={
            "initial_cash": initial_cash,
            "cash": initial_cash,
            "positions": {},
            "history": []
        })
        self.cash = float(self.portfolio.get("cash", initial_cash))
        self.positions = self.portfolio.get("positions", {})
        self.history = self.portfolio.get("history", [])

    def execute_order(
        self,
        code: str,
        name: str,
        direction: str,
        open_price: float,
        shares: int,
        industry: str = "",
        trade_date: str = "",
    ) -> Dict[str, Any]:
        direction = direction.upper()
        if shares <= 0 or shares % 100 != 0:
            return {"success": False, "msg": "申报股数必须大于 0 且为 100 股整数倍"}

        if direction == "BUY":
            exec_price = round(open_price * (1.0 + self.settings.SLIPPAGE_RATE), 2)
            amount = round(exec_price * shares, 2)
            commission = max(round(amount * self.settings.COMMISSION_RATE, 2), self.settings.MIN_COMMISSION)
            transfer_fee = round(amount * self.settings.TRANSFER_FEE_RATE, 2)
            total_cost = round(amount + commission + transfer_fee, 2)

            if total_cost > self.cash:
                return {"success": False, "msg": f"可用资金不足: 需 {total_cost}，在手 {self.cash}"}

            self.cash = round(self.cash - total_cost, 2)
            existing = self.positions.get(code, {})
            old_shares = int(existing.get("shares", 0))
            old_cost = float(existing.get("cost_price", 0.0))
            new_shares = old_shares + shares
            avg_cost = round((old_cost * old_shares + exec_price * shares) / new_shares, 4) if old_shares > 0 else exec_price

            self.positions[code] = {
                "name": name or existing.get("name", code),
                "shares": new_shares,
                "available_shares": int(existing.get("available_shares", 0)),
                "cost_price": avg_cost,
                "industry": industry or existing.get("industry", ""),
                "entry_date": trade_date or existing.get("entry_date", ""),
                "lock_status": "T1_LOCKED",
            }
            fee = round(commission + transfer_fee, 2)
        elif direction == "SELL":
            if code not in self.positions:
                return {"success": False, "msg": f"未持有标的 {code}，无法卖出"}
            pos = self.positions[code]
            total_shares = int(pos.get("shares", 0))
            avail_shares = int(pos.get("available_shares", total_shares))
            if shares > avail_shares:
                return {
                    "success": False,
                    "msg": f"T+1 锁定拦截: {code} 可卖股份 {avail_shares} 股，不足以卖出 {shares} 股"
                }

            exec_price = round(open_price * (1.0 - self.settings.SLIPPAGE_RATE), 2)
            amount = round(exec_price * shares, 2)
            commission = max(round(amount * self.settings.COMMISSION_RATE, 2), self.settings.MIN_COMMISSION)
            stamp_duty = round(amount * self.settings.STAMP_DUTY_RATE, 2)
            transfer_fee = round(amount * self.settings.TRANSFER_FEE_RATE, 2)
            fee = round(commission + stamp_duty + transfer_fee, 2)

            self.cash = round(self.cash + (amount - fee), 2)
            rem_shares = total_shares - shares
            if rem_shares <= 0:
                del self.positions[code]
            else:
                pos["shares"] = rem_shares
                pos["available_shares"] = max(0, avail_shares - shares)
        else:
            return {"success": False, "msg": f"不支持的交易方向: {direction}"}

        self.save()
        return {"success": True, "exec_price": exec_price, "amount": amount, "fee": fee}

    def settle_t_plus_one(self) -> None:
        """日终/次日解锁全部在手持仓的 T+1 锁定股份。"""
        for pos in self.positions.values():
            tot = int(pos.get("shares", 0))
            pos["available_shares"] = tot
            pos["lock_status"] = "UNLOCKED"
        self.save()

    def settle_daily_nav(self, date_str: str, current_prices: Dict[str, float]) -> Dict[str, Any]:
        positions_val = 0.0
        for code, pos in self.positions.items():
            price = current_prices.get(code, pos["cost_price"])
            positions_val += price * pos["shares"]
            # 盘后清算完成，解除当日及以前建仓的 T+1 锁定以供次日可卖
            pos["available_shares"] = int(pos.get("shares", 0))
            pos["lock_status"] = "UNLOCKED"

        total_asset = round(self.cash + positions_val, 2)
        init_val = float(self.portfolio.get("initial_cash", self.initial_cash))
        return_pct = round((total_asset - init_val) / init_val, 4)

        nav_record = {
            "date": date_str,
            "cash": round(self.cash, 2),
            "positions_val": round(positions_val, 2),
            "total_asset": total_asset,
            "return_pct": return_pct
        }
        self.history.append(nav_record)
        self.save()
        return nav_record

    def save(self):
        self.portfolio["cash"] = round(self.cash, 2)
        self.portfolio["positions"] = self.positions
        self.portfolio["history"] = self.history
        atomic_write_json(self.path, self.portfolio)
