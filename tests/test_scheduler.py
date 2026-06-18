"""Scheduler cadence + the startup refresh that backstops a closed app.

The scheduler only fires while the backend runs and never replays a missed cron
fire, so opening the app must pull fresh data when the cache is behind. These
tests lock the 4:35pm cadence and verify the startup-refresh wiring.
"""

import asyncio

import pandas as pd
import pytest

import app.main as main
import app.services as svc
from app.jobs import make_scheduler
from app.services import Services


def _fields(trigger):
    return {f.name: str(f) for f in trigger.fields}


def test_daily_and_weekly_trigger_fields(monkeypatch):
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    sched = make_scheduler(Services())
    sched.start(paused=True)
    try:
        daily = _fields(sched.get_job("daily_inference").trigger)
        weekly = _fields(sched.get_job("weekly_refit").trigger)
    finally:
        sched.shutdown(wait=False)

    assert daily["day_of_week"] == "mon-fri"
    assert daily["hour"] == "16"
    assert daily["minute"] == "35"
    assert weekly["day_of_week"] == "sat"
    assert weekly["hour"] == "8"


class _InlineThread:
    """Runs the target synchronously on start() so lifespan tests stay deterministic."""

    def __init__(self, target=None, name=None, daemon=None):
        self._target = target

    def start(self):
        if self._target:
            self._target()


def _run_lifespan():
    """Enter and exit the app lifespan (runs startup + shutdown)."""
    async def go():
        async with main.lifespan(main.app):
            pass
    asyncio.run(go())


@pytest.fixture
def stub_scheduler(monkeypatch):
    """Replace the real APScheduler + Thread so startup wiring is observable."""
    class _DummyScheduler:
        started = False

        def start(self):
            self.started = True

        def shutdown(self, wait=False):
            pass

    dummy = _DummyScheduler()
    monkeypatch.setattr(main, "make_scheduler", lambda services: dummy)
    monkeypatch.setattr(main.threading, "Thread", _InlineThread)
    return dummy


def test_startup_refreshes_when_stale(monkeypatch, stub_scheduler):
    monkeypatch.setenv("PFM_SCHEDULER", "1")
    monkeypatch.setattr(main.services, "is_stale", lambda: True)
    refreshed = {"n": 0}
    monkeypatch.setattr(main.services, "refresh_prices", lambda: refreshed.__setitem__("n", refreshed["n"] + 1))

    _run_lifespan()

    assert stub_scheduler.started
    assert refreshed["n"] == 1


def test_startup_skips_when_fresh(monkeypatch, stub_scheduler):
    monkeypatch.setenv("PFM_SCHEDULER", "1")
    monkeypatch.setattr(main.services, "is_stale", lambda: False)
    refreshed = {"n": 0}
    monkeypatch.setattr(main.services, "refresh_prices", lambda: refreshed.__setitem__("n", refreshed["n"] + 1))

    _run_lifespan()

    assert stub_scheduler.started
    assert refreshed["n"] == 0


def test_startup_skips_when_scheduler_disabled(monkeypatch):
    monkeypatch.setenv("PFM_SCHEDULER", "0")
    made = {"n": 0}
    monkeypatch.setattr(main, "make_scheduler", lambda services: made.__setitem__("n", made["n"] + 1))
    refreshed = {"n": 0}
    monkeypatch.setattr(main.services, "refresh_if_stale",
                        lambda: refreshed.__setitem__("n", refreshed["n"] + 1))

    _run_lifespan()

    assert made["n"] == 0
    assert refreshed["n"] == 0


def test_is_stale_logic(monkeypatch, tmp_path):
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    cache = tmp_path / "prices.parquet"
    monkeypatch.setattr(svc, "PRICES_PATH", cache)
    s = Services()

    # missing cache -> stale
    assert s.is_stale()

    def write_through(date):
        pd.DataFrame({"date": [pd.Timestamp(date)], "symbol": ["SPY"]}).to_parquet(cache)

    # cache current to the latest expected close -> fresh
    write_through(s._latest_expected_close())
    assert not s.is_stale()

    # cache a week behind -> stale
    write_through(s._latest_expected_close() - pd.Timedelta(days=7))
    assert s.is_stale()
