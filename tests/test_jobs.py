"""Unattended daily job: idempotency, back-off, alert delivery and retries.

Runs against FakeServices with the state file and lock in tmp_path; email is
captured, never sent.
"""

from datetime import datetime, timedelta

import pytest
from fakes import FakeServices, regime_path

import app.jobs as jobs
import app.notify as notify
import app.state as state_mod
from app.state import load_state
from core.calendar import ET


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    monkeypatch.setattr(state_mod, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(state_mod, "LOCK_PATH", tmp_path / ".lock")
    sent = []
    monkeypatch.setattr(notify, "configured", lambda: True)
    monkeypatch.setattr(notify, "send_email",
                        lambda subject, text, html=None, **kw: sent.append(subject))
    return sent


def et(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=ET)


def test_processes_each_session_once(outbox):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)          # data through Mon 11-09
    first = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert first["status"] == "processed" and first["kind"] == "rebalance"
    assert len(outbox) == 1 and "Rebalance" in outbox[0]
    # cron + catch-up + manual run the same evening: nothing new, nothing re-sent
    again = jobs.run_daily(svc, now=et("2026-11-09 17:00"))
    assert again["status"] == "up_to_date"
    assert len(outbox) == 1 and svc.refreshes == 1
    st = load_state()
    assert st["last_processed_session"] == "2026-11-09"
    assert st["last_decision_period"] == "2026-W46"
    assert svc.ledger.snapshots == [("2026-11-09", 6000.0, 500.0)]


def test_next_session_same_week_is_quiet(outbox):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.advance_on_refresh = True
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res == {"status": "processed", "session": "2026-11-10", "kind": "quiet",
                   "emailed": None}
    assert len(outbox) == 1


def test_missing_bar_backs_off_then_retries(outbox):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    # Tuesday's bar hasn't landed yet (refresh returns nothing new)
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["status"] == "no_new_bar"
    assert jobs.run_daily(svc, now=et("2026-11-10 17:00"))["status"] == "backoff"
    svc.advance_on_refresh = True
    late = jobs.run_daily(svc, now=et("2026-11-10 17:45"))          # after RETRY_MINUTES
    assert late["status"] == "processed" and late["session"] == "2026-11-10"


def test_missed_evening_is_processed_on_wake(outbox):
    """Mac asleep at 16:35 Monday: the catch-up tick Tuesday morning still
    processes Monday's close and sends the alert before the open."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    res = jobs.run_daily(svc, now=et("2026-11-10 07:15"))
    assert res["status"] == "processed" and res["session"] == "2026-11-09"
    assert len(outbox) == 1


def test_failed_send_is_queued_and_retried(outbox, monkeypatch):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)

    def boom(*a, **k):
        raise OSError("smtp down")

    monkeypatch.setattr(notify, "send_email", boom)
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert res["status"] == "processed" and res["emailed"] is None
    assert load_state()["pending_email"]["subject"].startswith("[PFM] Rebalance")

    monkeypatch.setattr(notify, "send_email",
                        lambda subject, text, html=None, **kw: outbox.append(subject))
    jobs.run_daily(svc, now=et("2026-11-09 17:00"))                  # up to date, but flushes
    assert len(outbox) == 1 and "pending_email" not in load_state()


def test_unconfigured_email_is_not_an_error(outbox, monkeypatch):
    monkeypatch.setattr(notify, "configured", lambda: False)
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert res["status"] == "processed" and res["emailed"] is None
    st = load_state()
    assert "pending_email" not in st and "last_error" not in st
    assert st["last_report"]["kind"] == "rebalance"   # still visible in the dashboard


def test_failure_is_recorded_and_alerted_once_a_day(outbox):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.refresh_error = ConnectionError("yahoo unreachable")
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert res["status"] == "error"
    assert "yahoo unreachable" in load_state()["last_error"]["error"]
    assert outbox == ["[PFM] Problem: daily update failed"]
    jobs.run_daily(svc, now=et("2026-11-09 18:00"))                  # retry fails again
    assert len(outbox) == 1                                          # no spam
    svc.refresh_error = None
    ok = jobs.run_daily(svc, now=et("2026-11-09 19:00"))
    assert ok["status"] == "processed" and "last_error" not in load_state()


def test_email_preferences_respected(outbox):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.ledger.set_setting("email_enabled", "0")
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert res["status"] == "processed" and outbox == []


def test_weekly_refit_due_logic(outbox, monkeypatch):
    calls = []
    monkeypatch.setattr(jobs, "weekly_refit", lambda services: calls.append(1))
    svc = FakeServices(regime_path(["bull"] * 10))
    key = jobs.model_settings_key(svc.cfg)
    sat = et("2026-11-14 08:00")
    state_mod.save_state({"last_refit_at": (sat - timedelta(days=3)).isoformat(),
                          "model_settings": key})
    assert jobs.run_weekly_refit(svc, now=sat)["status"] == "up_to_date"
    state_mod.save_state({"last_refit_at": (sat - timedelta(days=7)).isoformat(),
                          "model_settings": key})
    assert jobs.run_weekly_refit(svc, now=sat)["status"] == "refit"
    # weekday: wait for the weekend unless overdue
    tue = et("2026-11-17 12:00")
    state_mod.save_state({"last_refit_at": (tue - timedelta(days=7)).isoformat(),
                          "model_settings": key})
    assert jobs.run_weekly_refit(svc, now=tue)["status"] == "waiting_for_weekend"
    state_mod.save_state({"last_refit_at": (tue - timedelta(days=9)).isoformat(),
                          "model_settings": key})
    assert jobs.run_weekly_refit(svc, now=tue)["status"] == "refit"
    # changed model settings (e.g. a new train_start) -> refit right away, any day
    state_mod.save_state({"last_refit_at": (tue - timedelta(days=1)).isoformat(),
                          "model_settings": "lambda=50.0|old"})
    assert jobs.run_weekly_refit(svc, now=tue)["status"] == "refit"
    assert load_state()["model_settings"] == key
    assert len(calls) == 3


def test_forced_recompute_keeps_the_sessions_decision_context(outbox):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    res = jobs.run_daily(svc, force=True, send=False, now=et("2026-11-09 18:00"))
    assert res["kind"] == "rebalance"            # not downgraded to "quiet"
    assert load_state()["last_report"]["kind"] == "rebalance"
    assert len(outbox) == 1                      # send=False: no second email


def _real_ledger_services(auto: bool):
    from core.portfolio import Ledger
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.ledger = Ledger(":memory:")
    svc.ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")
    svc.ledger.set_cash(500.0)
    svc.ledger.set_setting("auto_record_fills", "1" if auto else "0")
    return svc


def test_auto_record_books_alert_fills_at_next_close(outbox):
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))      # alert: sell TLT $1200, buy SPY $1200
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))      # Tuesday's close: book the fills
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == pytest.approx({"TLT": 20 - 1200 / 80, "SPY": 1200 / 700})
    assert svc.ledger.cash == pytest.approx(500.0)          # +1200 -1200
    st = load_state()
    assert st["last_auto_record"] == {"alert_session": "2026-11-09",
                                      "fill_session": "2026-11-10", "count": 2}
    assert st["last_report"]["notes"][0].startswith("Auto-recorded 2 trades")
    assert "pending_fills" not in st
    svc.ledger.close()


def test_auto_record_stands_down_when_fills_were_recorded_by_hand(outbox):
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.ledger.record_trade("SPY", "buy", 1.7, 705.0, "2026-11-10", "suggestion")
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == {"TLT": 20.0, "SPY": 1.7}                 # nothing auto-booked
    assert load_state()["last_auto_record"]["skipped"].startswith("fills were recorded")
    svc.ledger.close()


def test_auto_record_off_by_default_and_never_books_stale_alerts(outbox):
    svc = _real_ledger_services(auto=False)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert "pending_fills" not in load_state()               # consumed, not booked
    assert svc.ledger.positions().set_index("symbol")["quantity"].to_dict() == {"TLT": 20.0}
    svc.ledger.close()
