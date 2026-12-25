import argparse
import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.sync import sync_daily_market_data
from src.data.history_panel import sync_historical_panel


def main():
    parser = argparse.ArgumentParser(description="AIStock Market Data Sync & Historical Panel Builder")
    parser.add_argument("trade_date", nargs="?", default=None, help="Trade date YYYY-MM-DD (default: today)")
    parser.add_argument("--history", action="store_true", help="Backfill 5-year QFQ historical panel via BaoStock")
    parser.add_argument("--start-date", default="2021-01-01", help="Start date for --history")
    parser.add_argument("--end-date", default=None, help="End date for --history")
    parser.add_argument("--force-low-ram", action="store_true", help="Bypass <2500MB low-RAM safety guard for --history")
    args = parser.parse_args()

    if args.history:
        out_path = sync_historical_panel(
            start_date=args.start_date,
            end_date=args.end_date,
            force_low_ram=args.force_low_ram,
        )
        print(f"Historical panel synced to {out_path}")
        sys.exit(0)

    today = datetime.date.today().strftime("%Y-%m-%d")
    trade_date = args.trade_date or today
    success = sync_daily_market_data(trade_date)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
