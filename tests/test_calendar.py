from datetime import date, datetime

import pytest

from core.calendar import (
    ET,
    is_first_session_of_week,
    is_trading_day,
    latest_completed_session,
    next_trading_day,
    nyse_early_closes,
    nyse_holidays,
    previous_trading_day,
    session_close,
    week_key,
)


def test_known_holidays_2025_2026():
    assert nyse_holidays(2025) == {
        date(2025, 1, 1), date(2025, 1, 20), date(2025, 2, 17), date(2025, 4, 18),
        date(2025, 5, 26), date(2025, 6, 19), date(2025, 7, 4), date(2025, 9, 1),
        date(2025, 11, 27), date(2025, 12, 25),
    }
    # July 4 2026 is a Saturday -> observed Friday July 3
    assert date(2026, 7, 3) in nyse_holidays(2026)
    assert date(2026, 4, 3) in nyse_holidays(2026)  # Good Friday


def test_observance_rules():
    # New Year's Day on a Saturday is NOT observed on the prior Friday
    assert date(2021, 12, 31) not in nyse_holidays(2021)
    assert date(2022, 1, 1) not in nyse_holidays(2022)
    # Sunday holiday -> Monday; Juneteenth only from 2022
    assert date(2022, 6, 20) in nyse_holidays(2022)
    assert not any(d.month == 6 and d.day in (18, 19, 20) for d in nyse_holidays(2021))
    # Christmas 2027 is a Saturday -> Friday Dec 24
    assert date(2027, 12, 24) in nyse_holidays(2027)


def test_session_navigation():
    assert not is_trading_day(date(2026, 11, 26))           # Thanksgiving
    assert previous_trading_day(date(2026, 11, 27)) == date(2026, 11, 25)
    assert next_trading_day(date(2026, 11, 25)) == date(2026, 11, 27)
    assert previous_trading_day(date(2026, 1, 20)) == date(2026, 1, 16)  # over MLK + weekend


@pytest.mark.parametrize("now, expected", [
    ("2026-12-01 10:00", date(2026, 11, 30)),   # before the close: previous session
    ("2026-12-01 16:34", date(2026, 11, 30)),   # bar not final yet
    ("2026-12-01 16:35", date(2026, 12, 1)),
    ("2026-11-28 12:00", date(2026, 11, 27)),   # Saturday -> Friday
    ("2026-11-26 18:00", date(2026, 11, 25)),   # Thanksgiving evening
])
def test_latest_completed_session(now, expected):
    assert latest_completed_session(datetime.fromisoformat(now).replace(tzinfo=ET)) == expected


def test_latest_completed_session_converts_timezones():
    from zoneinfo import ZoneInfo
    # 13:40 in Los Angeles == 16:40 ET -> today's session is complete
    la = datetime(2026, 12, 1, 13, 40, tzinfo=ZoneInfo("America/Los_Angeles"))
    assert latest_completed_session(la) == date(2026, 12, 1)


def test_first_session_of_week_matches_backtest_schedule():
    assert is_first_session_of_week(date(2026, 11, 30))     # Monday
    assert not is_first_session_of_week(date(2026, 12, 1))
    assert is_first_session_of_week(date(2026, 1, 20))      # Tuesday after MLK
    assert not is_first_session_of_week(date(2026, 1, 19))  # the holiday itself
    assert week_key(date(2026, 11, 30)) == "2026-W49"


def test_early_closes():
    # NYSE published schedules: 1:00 pm closes
    assert nyse_early_closes(2025) == {date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)}
    # 2026: July 3 is the observed Independence Day holiday, not a half day
    assert nyse_early_closes(2026) == {date(2026, 11, 27), date(2026, 12, 24)}
    # 2021: Christmas Eve was the observed holiday (Christmas on a Saturday)
    assert nyse_early_closes(2021) == {date(2021, 11, 26)}
    assert session_close(date(2026, 11, 27)).hour == 13
    assert session_close(date(2026, 11, 30)).hour == 16
