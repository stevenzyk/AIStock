from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

# 兜底法定节假日休市日表（仅当 exchange-calendars 不可用或超出日历范围时启用）
_FALLBACK_CN_HOLIDAYS = {
    # 2025 主要法定休市日
    "2025-01-01",
    "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
    "2025-02-03", "2025-02-04",
    "2025-04-04",
    "2025-05-01", "2025-05-02", "2025-05-05",
    "2025-06-02",
    "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08",
    # 2026 主要法定休市日
    "2026-01-01", "2026-01-02",
    "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20", "2026-02-23",
    "2026-04-06",
    "2026-05-01", "2026-05-04", "2026-05-05",
    "2026-06-19",
    "2026-09-25",
    "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    # 2027 元旦兜底（确保 2026-12-31 恒被识别为年末最后交易日）
    "2027-01-01",
}

_XSHG_CALENDAR = None
_XSHG_INIT_FAILED = False


class MarketPhase(str, Enum):
    """中国 A 股常规交易日市场阶段状态机。"""

    PREMARKET = "premarket"
    INTRADAY = "intraday"
    LUNCH_BREAK = "lunch_break"
    CLOSING_AUCTION = "closing_auction"
    POSTMARKET = "postmarket"
    NON_TRADING = "non_trading"
    UNKNOWN = "unknown"


@dataclass
class MarketPhaseContext:
    """A 股时序状态与有效日线基准日上下文。"""

    phase: MarketPhase
    market_local_time: datetime.datetime
    session_date: datetime.date
    effective_daily_bar_date: datetime.date
    is_trading_day: bool
    is_market_open_now: bool
    is_partial_bar: bool
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase.value,
            "market_local_time": self.market_local_time.isoformat(),
            "session_date": self.session_date.isoformat(),
            "effective_daily_bar_date": self.effective_daily_bar_date.isoformat(),
            "is_trading_day": self.is_trading_day,
            "is_market_open_now": self.is_market_open_now,
            "is_partial_bar": self.is_partial_bar,
            "warnings": list(self.warnings),
        }


def _get_xshg_calendar():
    global _XSHG_CALENDAR, _XSHG_INIT_FAILED
    if _XSHG_CALENDAR is not None:
        return _XSHG_CALENDAR
    if _XSHG_INIT_FAILED:
        return None
    try:
        import exchange_calendars as xcals
        _XSHG_CALENDAR = xcals.get_calendar("XSHG")
        return _XSHG_CALENDAR
    except Exception as e:
        _XSHG_INIT_FAILED = True
        logger.warning(f"exchange-calendars XSHG 初始化失败，启用静态兜底日历: {e}")
        return None


def _to_shanghai_dt(dt: Optional[datetime.datetime] = None) -> datetime.datetime:
    if dt is None:
        return datetime.datetime.now(SHANGHAI_TZ)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=SHANGHAI_TZ)
    return dt.astimezone(SHANGHAI_TZ)


def _to_date(d: Optional[datetime.date | datetime.datetime] = None) -> datetime.date:
    if d is None:
        return _to_shanghai_dt().date()
    if isinstance(d, datetime.datetime):
        return _to_shanghai_dt(d).date()
    return d


def is_trading_day(d: Optional[datetime.date | datetime.datetime] = None) -> bool:
    """
    判断指定日期是否为中国 A 股法定交易日（基于 XSHG 上交所日历，含法定节假日校验）。
    """
    target_date = _to_date(d)
    if target_date.weekday() >= 5:
        return False

    cal = _get_xshg_calendar()
    if cal is not None:
        try:
            date_str = target_date.strftime("%Y-%m-%d")
            if cal.first_session.date() <= target_date <= cal.last_session.date():
                return bool(cal.is_session(date_str))
        except Exception as e:
            logger.warning(f"XSHG is_session 查询异常，回退兜底休市表: {e}")

    return target_date.strftime("%Y-%m-%d") not in _FALLBACK_CN_HOLIDAYS


def get_previous_trading_day(d: Optional[datetime.date | datetime.datetime] = None) -> datetime.date:
    """
    获取严格早于指定日期的最近一个 A 股已完成交易日。
    """
    target_date = _to_date(d)
    cal = _get_xshg_calendar()
    if cal is not None:
        try:
            prev_day = target_date - datetime.timedelta(days=1)
            if cal.first_session.date() <= prev_day <= cal.last_session.date():
                session = cal.date_to_session(prev_day.strftime("%Y-%m-%d"), direction="previous")
                return session.date()
        except Exception as e:
            logger.warning(f"XSHG previous session 查询异常，使用回退扫描: {e}")

    cursor = target_date - datetime.timedelta(days=1)
    for _ in range(30):
        if is_trading_day(cursor):
            return cursor
        cursor -= datetime.timedelta(days=1)
    return cursor


def get_next_trading_day(d: Optional[datetime.date | datetime.datetime] = None) -> datetime.date:
    """
    获取严格晚于指定日期的最近一个 A 股交易日（兼容 XSHG 日历与静态休市兜底表）。
    """
    target_date = _to_date(d)
    cal = _get_xshg_calendar()
    if cal is not None:
        try:
            next_day = target_date + datetime.timedelta(days=1)
            if cal.first_session.date() <= next_day <= cal.last_session.date():
                session = cal.date_to_session(next_day.strftime("%Y-%m-%d"), direction="next")
                return session.date()
        except Exception as e:
            logger.warning(f"XSHG next session 查询异常，使用回退扫描: {e}")

    cursor = target_date + datetime.timedelta(days=1)
    for _ in range(30):
        if is_trading_day(cursor):
            return cursor
        cursor += datetime.timedelta(days=1)
    return cursor


def is_first_trading_day_of_week(d: Optional[datetime.date | datetime.datetime] = None) -> bool:
    """
    判断指定日期是否为其所在自然周（周一至周日）内的首个 A 股交易日。
    - 若本身非交易日，返回 False；
    - 若周一为法定节假日休市，则本周周二（或首个开市日）自动返回 True。
    """
    target_date = _to_date(d)
    if not is_trading_day(target_date):
        return False
    week_monday = target_date - datetime.timedelta(days=target_date.weekday())
    cursor = week_monday
    while cursor < target_date:
        if is_trading_day(cursor):
            return False
        cursor += datetime.timedelta(days=1)
    return True


def is_last_trading_day_of_month(d: Optional[datetime.date | datetime.datetime] = None) -> bool:
    """判断指定日期是否为其所在自然月最后一个 A 股交易日。"""
    target_date = _to_date(d)
    if not is_trading_day(target_date):
        return False
    return get_next_trading_day(target_date).month != target_date.month


def is_last_trading_day_of_year(d: Optional[datetime.date | datetime.datetime] = None) -> bool:
    """判断指定日期是否为其所在自然年最后一个 A 股交易日。"""
    target_date = _to_date(d)
    if not is_trading_day(target_date):
        return False
    return get_next_trading_day(target_date).year != target_date.year


def get_effective_daily_bar_date(dt: Optional[datetime.datetime] = None) -> datetime.date:
    """
    解析当前时刻可安全作为“完整收盘日线”使用的最新基准交易日：
    - 非交易日：最近一个已收盘交易日
    - 交易日 15:00 前（盘前/盘中/午休/尾盘竞价）：上一已收盘交易日
    - 交易日 15:00 及以后：当日
    """
    local_dt = _to_shanghai_dt(dt)
    today = local_dt.date()
    if not is_trading_day(today):
        return get_previous_trading_day(today)
    if local_dt.time() >= datetime.time(15, 0):
        return today
    return get_previous_trading_day(today)


def get_market_phase_context(dt: Optional[datetime.datetime] = None) -> MarketPhaseContext:
    """
    构建完整的 A 股市场时序状态上下文（支持 7 态 MarketPhase 与 partial-bar 隔离）。
    """
    local_dt = _to_shanghai_dt(dt)
    today = local_dt.date()
    warnings: List[str] = []

    if _get_xshg_calendar() is None:
        warnings.append("exchange_calendars_fallback")

    trading_day = is_trading_day(today)
    t = local_dt.time()

    if not trading_day:
        return MarketPhaseContext(
            phase=MarketPhase.NON_TRADING,
            market_local_time=local_dt,
            session_date=today,
            effective_daily_bar_date=get_previous_trading_day(today),
            is_trading_day=False,
            is_market_open_now=False,
            is_partial_bar=False,
            warnings=warnings,
        )

    if t < datetime.time(9, 30):
        phase = MarketPhase.PREMARKET
        is_open = False
        is_partial = False
        eff_date = get_previous_trading_day(today)
    elif datetime.time(9, 30) <= t <= datetime.time(11, 30):
        phase = MarketPhase.INTRADAY
        is_open = True
        is_partial = True
        eff_date = get_previous_trading_day(today)
    elif datetime.time(11, 30) < t < datetime.time(13, 0):
        phase = MarketPhase.LUNCH_BREAK
        is_open = False
        is_partial = True
        eff_date = get_previous_trading_day(today)
    elif datetime.time(13, 0) <= t < datetime.time(14, 57):
        phase = MarketPhase.INTRADAY
        is_open = True
        is_partial = True
        eff_date = get_previous_trading_day(today)
    elif datetime.time(14, 57) <= t < datetime.time(15, 0):
        phase = MarketPhase.CLOSING_AUCTION
        is_open = True
        is_partial = True
        eff_date = get_previous_trading_day(today)
    else:
        phase = MarketPhase.POSTMARKET
        is_open = False
        is_partial = False
        eff_date = today

    return MarketPhaseContext(
        phase=phase,
        market_local_time=local_dt,
        session_date=today,
        effective_daily_bar_date=eff_date,
        is_trading_day=True,
        is_market_open_now=is_open,
        is_partial_bar=is_partial,
        warnings=warnings,
    )


def is_trading_time(dt: Optional[datetime.datetime] = None) -> bool:
    """
    判断时间是否处于中国 A 股法定交易日盘中交易时段:
    - 法定交易日（排除周末与法定节假日）
    - 早盘: 09:30:00 ~ 11:30:00
    - 午盘: 13:00:00 ~ 15:00:00
    """
    local_dt = _to_shanghai_dt(dt)
    if not is_trading_day(local_dt.date()):
        return False
    t = local_dt.time()
    morning = datetime.time(9, 30) <= t <= datetime.time(11, 30)
    afternoon = datetime.time(13, 0) <= t <= datetime.time(15, 0)
    return morning or afternoon
