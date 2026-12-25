import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import datetime
from src.config import get_settings
from src.execution.paper_trading import PaperTradingSandbox

if __name__ == "__main__":
    settings = get_settings()
    sandbox = PaperTradingSandbox(settings.SIMULATION_PORTFOLIO_FILE)
    today = datetime.date.today().strftime("%Y-%m-%d")
    nav = sandbox.settle_daily_nav(today, {})
    print(f"[{today}] 模拟盘净值核算完成: 总资产 = {nav['total_asset']}, 累计收益率 = {nav['return_pct']*100:.2f}%")
