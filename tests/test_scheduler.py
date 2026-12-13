"""Scheduler cadence + the startup catch-up that backstops a closed/asleep app.

The scheduler only fires while the backend runs and never replays a missed cron
fire, so startup (and a 20-minute timer) must run whatever is due. These tests
lock the 4:35pm cadence and verify the startup wiring.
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


def test_catch_up_job_registered(monkeypatch):
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    sched = make_scheduler(Services())
    sched.start(paused=True)
    try:
        job = sched.get_job("catch_up")
    finally:
        sched.shutdown(wait=False)
    assert job is not None
    assert job.trigger.interval.total_seconds() == 20 * 60


class _InlineThread:
    """Runs the target synchronously on start() so lifespan tests stay deterministic."""

    def __init__(self, target=None, args=(), kwargs=None, name=None, daemon=None):
        self._target, self._args, self._kwargs = target, args, kwargs or {}

    def start(self):
        if self._target:
            self._target(*self._args, **self._kwargs)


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


def test_startup_runs_catch_up(monkeypatch, stub_scheduler):
    monkeypatch.setenv("PFM_SCHEDULER", "1")
    calls = []
    monkeypatch.setattr(main, "catch_up", lambda services: calls.append(services))

    _run_lifespan()

    assert stub_scheduler.started
    assert calls == [main.services]


def test_startup_skips_when_scheduler_disabled(monkeypatch):
    monkeypatch.setenv("PFM_SCHEDULER", "0")
    made = {"n": 0}
    monkeypatch.setattr(main, "make_scheduler", lambda services: made.__setitem__("n", made["n"] + 1))
    calls = []
    monkeypatch.setattr(main, "catch_up", lambda services: calls.append(services))

    _run_lifespan()

    assert made["n"] == 0
    assert calls == []


def test_is_stale_logic(monkeypatch, tmp_path):
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    cache = tmp_path / "prices.parquet"
    monkeypatch.setattr(svc, "PRICES_PATH", cache)
    s = Services()

    # missing cache -> stale
    assert s.is_stale()

    def write_through(date):
        # a real download: stamped with when it was fetched (now)
        pd.DataFrame({"date": [pd.Timestamp(date)], "symbol": ["SPY"],
                      "fetched_at": [pd.Timestamp.now(tz="UTC")]}).to_parquet(cache)

    # cache current to the latest expected close -> fresh
    write_through(s._latest_expected_close())
    assert not s.is_stale()

    # cache a week behind -> stale
    write_through(s._latest_expected_close() - pd.Timedelta(days=7))
    assert s.is_stale()
