import datetime
from src.utils.market_time import (
    MarketPhase,
    get_effective_daily_bar_date,
    get_market_phase_context,
    get_previous_trading_day,
    is_trading_day,
    is_trading_time,
)


def test_statutory_cn_holidays_are_non_trading():
    # 2026-10-01 周四（国庆节休市），2026-02-17 周二（春节休市）
    assert is_trading_day(datetime.date(2026, 10, 1)) is False
    assert is_trading_day(datetime.date(2026, 2, 17)) is False
    assert is_trading_time(datetime.datetime(2026, 10, 1, 10, 0, 0)) is False

    ctx_holiday = get_market_phase_context(datetime.datetime(2026, 10, 1, 10, 0, 0))
    assert ctx_holiday.phase == MarketPhase.NON_TRADING
    assert ctx_holiday.is_trading_day is False
    assert ctx_holiday.is_market_open_now is False
    assert ctx_holiday.effective_daily_bar_date == datetime.date(2026, 9, 30)


def test_closing_auction_and_partial_bar_isolation():
    # 2026-10-14 14:58 尾盘集合竞价 -> 当日日线未收盘，有效基准日必须为上一交易日 2026-10-13
    ctx_auc = get_market_phase_context(datetime.datetime(2026, 10, 14, 14, 58, 0))
    assert ctx_auc.phase == MarketPhase.CLOSING_AUCTION
    assert ctx_auc.is_trading_day is True
    assert ctx_auc.is_partial_bar is True
    assert ctx_auc.effective_daily_bar_date == datetime.date(2026, 10, 13)

    # 2026-10-14 15:05 收盘后 -> 当日日线已完成
    ctx_post = get_market_phase_context(datetime.datetime(2026, 10, 14, 15, 5, 0))
    assert ctx_post.phase == MarketPhase.POSTMARKET
    assert ctx_post.is_partial_bar is False
    assert ctx_post.effective_daily_bar_date == datetime.date(2026, 10, 14)
    assert get_effective_daily_bar_date(datetime.datetime(2026, 10, 14, 15, 5, 0)) == datetime.date(2026, 10, 14)
    assert get_previous_trading_day(datetime.date(2026, 10, 14)) == datetime.date(2026, 10, 13)
