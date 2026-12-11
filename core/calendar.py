"""NYSE trading calendar (full-day holidays and 1 pm early closes) for the
unattended jobs.

The scheduler has to answer "has a session closed that I haven't processed?"
without hitting Yahoo: a holiday must not look like a failed download, and the
weekly rebalance decision must land on the first session of each week, exactly
like ``core.backtest.weekly_rebalance_dates``. Unscheduled closures (national
days of mourning, weather) are not encoded: the expected close never arrives, so
the job keeps retrying and emails a problem report the next morning, then
processes the next session normally (decision periods and the regime trigger
are evaluated over every session since the last processed one).
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
# Yahoo's daily bar is final shortly after the 16:00 close; give it a margin.
CLOSE_PROCESSING_TIME = time(16, 35)
REGULAR_CLOSE, EARLY_CLOSE = time(16, 0), time(13, 0)
# every session opens at 9:30 ET (early closes end early; none opens late)
SESSION_OPEN = time(9, 30)


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ll = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ll) // 451
    month, day = divmod(h + ll - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day: date) -> date:
    """Saturday holidays close the Friday before, Sunday ones the Monday after."""
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


@lru_cache(maxsize=64)
def nyse_holidays(year: int) -> frozenset[date]:
    days = set()
    new_year = date(year, 1, 1)
    # NYSE does not close the prior Dec 31 when Jan 1 falls on a Saturday
    if new_year.weekday() != 5:
        days.add(_observed(new_year))
    days.add(_nth_weekday(year, 1, 0, 3))          # Martin Luther King Jr. Day
    days.add(_nth_weekday(year, 2, 0, 3))          # Washington's Birthday
    days.add(_easter(year) - timedelta(days=2))    # Good Friday
    days.add(_last_weekday(year, 5, 0))            # Memorial Day
    if year >= 2022:
        days.add(_observed(date(year, 6, 19)))     # Juneteenth
    days.add(_observed(date(year, 7, 4)))          # Independence Day
    days.add(_nth_weekday(year, 9, 0, 1))          # Labor Day
    days.add(_nth_weekday(year, 11, 3, 4))         # Thanksgiving
    days.add(_observed(date(year, 12, 25)))        # Christmas
    return frozenset(days)


def is_trading_day(day: date) -> bool:
    return day.weekday() < 5 and day not in nyse_holidays(day.year)


@lru_cache(maxsize=64)
def nyse_early_closes(year: int) -> frozenset[date]:
    """Scheduled 1:00 pm ET closes: the day after Thanksgiving, and Christmas
    Eve and July 3 when they are regular sessions (not weekends or observed
    holidays)."""
    days = {_nth_weekday(year, 11, 3, 4) + timedelta(days=1),
            date(year, 12, 24), date(year, 7, 3)}
    return frozenset(d for d in days if is_trading_day(d))


def session_close(day: date) -> time:
    """When the session on ``day`` closes (ET)."""
    return EARLY_CLOSE if day in nyse_early_closes(day.year) else REGULAR_CLOSE


def previous_trading_day(day: date) -> date:
    day -= timedelta(days=1)
    while not is_trading_day(day):
        day -= timedelta(days=1)
    return day


def next_trading_day(day: date) -> date:
    day += timedelta(days=1)
    while not is_trading_day(day):
        day += timedelta(days=1)
    return day


def latest_completed_session(now: datetime | None = None) -> date:
    """Most recent session whose close should be processable by ``now``.

    A session counts once ``CLOSE_PROCESSING_TIME`` ET has passed that day.
    Naive datetimes are interpreted as ET.
    """
    now = now or datetime.now(ET)
    now = now.replace(tzinfo=ET) if now.tzinfo is None else now.astimezone(ET)
    today = now.date()
    if is_trading_day(today) and now.time() >= CLOSE_PROCESSING_TIME:
        return today
    return previous_trading_day(today)


def is_first_session_of_week(day: date) -> bool:
    """True for the week's first trading session (Monday, or Tuesday after a
    holiday Monday) — the weekly rebalance decision day used by the backtest."""
    if not is_trading_day(day):
        return False
    return previous_trading_day(day).isocalendar()[:2] != day.isocalendar()[:2]


def week_key(day: date) -> str:
    """ISO year-week label, e.g. '2026-W49'."""
    iso = day.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"
