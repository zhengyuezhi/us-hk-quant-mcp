from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

TZ_HK = ZoneInfo("Asia/Hong_Kong")
TZ_US = ZoneInfo("America/New_York")

# 固定/高频法定休市日兜底表（可通过安装 exchange_calendars 自动升级为全量官方日历）
_US_FIXED_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1),    # New Year's Day
    (6, 19),   # Juneteenth
    (7, 4),    # Independence Day
    (12, 25),  # Christmas Day
}

_HK_FIXED_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1),    # 元旦
    (5, 1),    # 劳动节
    (7, 1),    # 香港回归纪念日
    (10, 1),   # 国庆节
    (12, 25),  # 圣诞节
    (12, 26),  # 节礼日
}

# 港股常见半日市（仅上午 09:30-12:00 交易）
_HK_HALF_DAYS: set[tuple[int, int]] = {
    (12, 24),
    (12, 31),
}

try:
    import exchange_calendars as _xcals  # type: ignore
except Exception:
    _xcals = None


@dataclass(frozen=True)
class SessionStatus:
    market: str           # "US" | "HK"
    is_open: bool
    is_trading_day: bool
    is_half_day: bool
    phase: str            # "regular" | "lunch_break" | "pre_market" | "after_hours" | "closed"
    local_time_str: str
    tz_label: str


class MarketCalendar:
    """统一美港股交易日历与时段引擎（支持夏冬令时、港股午休/半日市与 T+N 交易日计算）。"""

    _cal_cache: dict[str, object] = {}

    @classmethod
    def _get_xcal(cls, market: str):
        if _xcals is None:
            return None
        code = "XHKG" if market.upper() == "HK" else "XNYS"
        if code not in cls._cal_cache:
            try:
                cls._cal_cache[code] = _xcals.get_calendar(code)
            except Exception:
                cls._cal_cache[code] = None
        return cls._cal_cache[code]

    @staticmethod
    def detect_market(ticker: str) -> str:
        return "HK" if str(ticker).strip().upper().endswith(".HK") else "US"

    @classmethod
    def is_trading_day(cls, d: date, market: str = "US") -> bool:
        mkt = market.upper()
        if d.weekday() >= 5:
            return False
        xcal = cls._get_xcal(mkt)
        if xcal is not None:
            try:
                return bool(xcal.is_session(d.isoformat()))
            except Exception:
                pass
        fixed = _HK_FIXED_HOLIDAYS if mkt == "HK" else _US_FIXED_HOLIDAYS
        return (d.month, d.day) not in fixed

    @classmethod
    def is_half_day(cls, d: date, market: str = "HK") -> bool:
        if market.upper() == "HK":
            return (d.month, d.day) in _HK_HALF_DAYS and cls.is_trading_day(d, "HK")
        return False

    @classmethod
    def add_trading_days(cls, start_date: date, n: int, market: str = "US") -> date:
        """精确向前/向后推进 n 个交易日（用于 T+5 台账成熟日与财报窗口计算）。"""
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        curr = start_date
        while remaining > 0:
            curr += timedelta(days=step)
            if cls.is_trading_day(curr, market=market):
                remaining -= 1
        return curr

    @classmethod
    def trading_days_between(cls, start_date: date, end_date: date, market: str = "US") -> int:
        if end_date < start_date:
            return -cls.trading_days_between(end_date, start_date, market=market)
        cnt = 0
        curr = start_date
        while curr < end_date:
            curr += timedelta(days=1)
            if cls.is_trading_day(curr, market=market):
                cnt += 1
        return cnt

    @classmethod
    def get_session_status(cls, market: str, now_utc: datetime | None = None) -> SessionStatus:
        mkt = market.upper()
        utc_dt = now_utc or datetime.now(timezone.utc)
        if mkt == "HK":
            local_dt = utc_dt.astimezone(TZ_HK)
            d = local_dt.date()
            t = local_dt.time()
            trading = cls.is_trading_day(d, "HK")
            half = cls.is_half_day(d, "HK")
            if not trading:
                phase, is_open = "closed", False
            elif time(9, 30) <= t <= time(12, 0):
                phase, is_open = "regular", True
            elif not half and time(12, 0) < t < time(13, 0):
                phase, is_open = "lunch_break", False
            elif not half and time(13, 0) <= t <= time(16, 10):
                phase, is_open = "regular", True
            elif time(9, 0) <= t < time(9, 30):
                phase, is_open = "pre_market", False
            else:
                phase, is_open = "after_hours", False
            return SessionStatus(
                market="HK",
                is_open=is_open,
                is_trading_day=trading,
                is_half_day=half,
                phase=phase,
                local_time_str=local_dt.strftime("%H:%M"),
                tz_label="HKT",
            )

        local_dt = utc_dt.astimezone(TZ_US)
        d = local_dt.date()
        t = local_dt.time()
        trading = cls.is_trading_day(d, "US")
        if not trading:
            phase, is_open = "closed", False
        elif time(9, 30) <= t <= time(16, 0):
            phase, is_open = "regular", True
        elif time(4, 0) <= t < time(9, 30):
            phase, is_open = "pre_market", False
        elif time(16, 0) < t <= time(20, 0):
            phase, is_open = "after_hours", False
        else:
            phase, is_open = "closed", False
        return SessionStatus(
            market="US",
            is_open=is_open,
            is_trading_day=trading,
            is_half_day=False,
            phase=phase,
            local_time_str=local_dt.strftime("%H:%M"),
            tz_label=local_dt.tzname() or "ET",
        )

    @classmethod
    def format_dual_session_banner(cls, now_utc: datetime | None = None) -> str:
        hk = cls.get_session_status("HK", now_utc)
        us = cls.get_session_status("US", now_utc)
        hk_tag = "🟢 交易中" if hk.is_open else ("🟡 午休" if hk.phase == "lunch_break" else "⚪ 休市/盘外")
        us_tag = "🟢 交易中" if us.is_open else ("🟡 盘前/盘后" if us.phase in {"pre_market", "after_hours"} else "⚪ 休市")
        return f"港股 {hk_tag} ({hk.local_time_str} {hk.tz_label}) · 美股 {us_tag} ({us.local_time_str} {us.tz_label})"
