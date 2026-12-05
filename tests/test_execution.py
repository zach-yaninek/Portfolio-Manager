from datetime import time

import pytest

from core.execution import check_sell, pdt_status, recommend_tactic
from core.portfolio import Ledger


@pytest.fixture
def ledger():
    led = Ledger(":memory:")
    yield led
    led.close()


def _burn_day_trades(ledger, n, date="2026-06-08"):
    for i in range(n):
        sym = f"T{i}"
        ledger.record_trade(sym, "buy", 1, 100.0, date)
        ledger.record_trade(sym, "sell", 1, 101.0, date)


def test_pdt_status_counts_and_expirations(ledger):
    _burn_day_trades(ledger, 2)
    status = pdt_status(ledger, as_of="2026-06-10", budget=3)
    assert status.used == 2
    assert status.remaining == 1
    assert not status.at_limit
    assert all(exp > "2026-06-08" for exp in status.expirations.values())


def test_check_sell_paths(ledger):
    # overnight position: never a day trade
    ledger.record_trade("SPY", "buy", 1, 700.0, "2026-06-01")
    res = check_sell(ledger, "SPY", 1, "2026-06-10")
    assert res == {"allowed": True, "is_day_trade": False, "reason": ""}

    # same-day buy: selling it consumes budget -> warn
    ledger.record_trade("QQQ", "buy", 1, 500.0, "2026-06-10")
    res = check_sell(ledger, "QQQ", 1, "2026-06-10")
    assert res["allowed"] and res["is_day_trade"]
    assert "1/3" in res["reason"]

    # budget exhausted -> block
    _burn_day_trades(ledger, 3, "2026-06-10")
    res = check_sell(ledger, "QQQ", 1, "2026-06-10")
    assert not res["allowed"]
    assert "defer" in res["reason"]


def test_tactics_rules():
    midday = time(12, 0)
    assert recommend_tactic(3.0, urgent=True, now_et=time(9, 35))["tactic"] == "marketable_limit"
    assert recommend_tactic(3.0, urgent=False, now_et=midday)["tactic"] == "marketable_limit"
    assert recommend_tactic(20.0, urgent=False, now_et=midday)["tactic"] == "limit_mid"
    assert recommend_tactic(3.0, urgent=False, now_et=time(9, 35))["tactic"] == "defer"
    assert recommend_tactic(3.0, urgent=False, now_et=midday, vol_spike=True)["tactic"] == "defer"


def test_the_tactic_window_ends_half_an_hour_before_the_close():
    """P2 (check of 6c2cec8): the window ended at 15:30 whatever the
    session's close — at 14:00 on a 1 pm early close the tactic said
    "marketable limit" with the market closed. It ends half an hour before
    the close, which it names; on a day the market doesn't open, it says so."""
    early = time(13, 0)
    assert recommend_tactic(3.0, urgent=False, now_et=time(12, 15),
                            session_close=early)["tactic"] == "marketable_limit"
    for now in (time(12, 45), time(14, 0)):
        late = recommend_tactic(3.0, urgent=False, now_et=now, session_close=early)
        assert late["tactic"] == "defer"
        assert "outside the 10:00-12:30 ET window (the market closes at 13:00 today)" \
            in late["note"]
    regular = recommend_tactic(3.0, urgent=False, now_et=time(15, 0))
    assert regular["tactic"] == "marketable_limit"
    assert "outside the 10:00-15:30 ET window —" in recommend_tactic(
        3.0, urgent=False, now_et=time(15, 45))["note"]
    closed = recommend_tactic(3.0, urgent=False, now_et=time(11, 0), session_close=None)
    assert closed["tactic"] == "defer"
    assert closed["note"].startswith("the market is closed today")


@pytest.mark.parametrize("now, tactic", [
    ("2026-11-27 12:15", "marketable_limit"),   # the day after Thanksgiving: 1 pm close
    ("2026-11-27 14:00", "defer"),
    ("2026-11-26 11:00", "defer"),              # Thanksgiving: closed
    ("2026-11-28 11:00", "defer"),              # a Saturday
    ("2026-11-25 15:00", "marketable_limit"),   # a regular close
])
def test_the_pages_tactic_reads_todays_close(now, tactic):
    """The Execution page's tactic (/api/tactic) is for now: today's close."""
    from datetime import datetime

    from app.services import Services
    from core.calendar import ET
    at = datetime.fromisoformat(now).replace(tzinfo=ET)
    assert Services.tactic(object(), 3.0, False, now=at)["tactic"] == tactic
