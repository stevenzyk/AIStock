import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.notify.feishu import build_weekly_rebalance_card, send_feishu_card

if __name__ == "__main__":
    card = build_weekly_rebalance_card(
        date_str="2026-10-12",
        sells=[],
        buys=[{"code": "300001", "name": "特锐德", "price": 24.50, "shares": 1000, "industry": "电力设备", "stop_loss_price": 22.54}],
        holds=[]
    )
    send_feishu_card(card)
    print("飞书调仓卡片发送测试完成。")
