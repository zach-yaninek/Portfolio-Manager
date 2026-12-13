"""Unattended daily job: idempotency, back-off, alert delivery and retries.

Runs against FakeServices with the state file and lock in tmp_path; email is
captured, never sent.
"""

import json
import sqlite3
from datetime import datetime, timedelta

import pandas as pd
import pytest
from fakes import FakeServices, regime_path

import app.state as state_mod
from app import jobs, notify
from app.state import load_state
from core.calendar import ET, latest_completed_session
from core.portfolio.ledger import LedgerChanged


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
    monkeypatch.setattr(jobs, "weekly_refit",
                        lambda services, refit_all=False: calls.append(1) or [])
    svc = FakeServices(regime_path(["bull"] * 10))
    key = jobs.model_settings_key(svc.cfg)
    # (models_ready is True on the fake; missing vintages force a refit — tested below)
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


def _real_ledger_services(auto: bool, sessions: int = 10, clock=None):
    """A real ledger (TLT 20 shares, $500 cash). ``clock``: when it writes
    a trade (created_at) — the tests' clock, not the real one."""
    from core.portfolio import Ledger
    svc = FakeServices(regime_path(["bull"] * sessions), upto=5)
    svc.ledger = Ledger(":memory:")
    if clock is not None:
        svc.ledger.clock = clock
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


def _record_as_executed(svc, alert, rows):
    """What the Execution page's Record as executed does for an alert's orders:
    the fills, the cash they moved and the alert's marker, in one go."""
    jobs.record_as_executed(svc.ledger, rows, alert=alert, cash_delta=sum(
        q * p * (1 if side == "sell" else -1) for _s, side, q, p, _at in rows))


# Monday's alert's orders as you'd record them as executed (sell TLT $1,200,
# buy SPY $1,200): the sale's proceeds pay for the buy
BY_HAND = [("TLT", "sell", 15, 80.0, "2026-11-10"), ("SPY", "buy", 1.7, 705.0, "2026-11-10")]


def test_auto_record_stands_down_when_fills_were_recorded_by_hand(outbox):
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    _record_as_executed(svc, "2026-11-09", BY_HAND)
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == {"TLT": 5.0, "SPY": 1.7}                  # nothing auto-booked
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


# ------------------------------------------- review follow-ups (PR #3, P1/P2)


def test_recompute_without_email_never_arms_auto_record(outbox):
    """P1: 'Recompute signal now' (send=False) used to queue fills that the
    next close booked although no alert went out."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, force=True, send=False, now=et("2026-11-09 16:40"))
    assert "pending_fills" not in load_state() and outbox == []
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert svc.ledger.positions().set_index("symbol")["quantity"].to_dict() == {"TLT": 20.0}
    svc.ledger.close()


def test_paused_or_unconfigured_email_never_arms_auto_record(outbox, monkeypatch):
    svc = _real_ledger_services(auto=True)
    svc.ledger.set_setting("email_enabled", "0")
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert "pending_fills" not in load_state()
    svc.ledger.close()
    svc = _real_ledger_services(auto=True)
    monkeypatch.setattr(notify, "configured", lambda: False)
    state_mod.save_state({})
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert "pending_fills" not in load_state()
    svc.ledger.close()


def _failing_then(monkeypatch, outbox, fail_times):
    calls = {"n": 0}

    def send(subject, text, html=None, **kw):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise OSError("smtp down")
        outbox.append(subject)
    monkeypatch.setattr(notify, "send_email", send)
    return calls


def test_retry_delivered_in_time_arms_fills_late_delivery_does_not(outbox, monkeypatch):
    svc = _real_ledger_services(auto=True)
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))            # send fails, queued
    queued = load_state()["pending_email"]
    assert queued["deadline"].startswith("2026-11-10T15:30")   # the end of its window
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))            # retry succeeds pre-open
    assert outbox and load_state()["pending_fills"]["alert_session"] == "2026-11-09"
    svc.ledger.close()

    svc = _real_ledger_services(auto=True)
    state_mod.save_state({})
    outbox.clear()
    _failing_then(monkeypatch, outbox, fail_times=10)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    jobs.run_daily(svc, now=et("2026-11-10 17:00"))            # past the deadline
    st = load_state()
    assert "pending_email" not in st and "pending_fills" not in st and outbox == []
    svc.ledger.close()


def test_failed_retry_keeps_original_queue_time(outbox, monkeypatch):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    _failing_then(monkeypatch, outbox, fail_times=10)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    first = load_state()["pending_email"]["queued_at"]
    jobs.run_daily(svc, now=et("2026-11-09 18:00"))
    pending = load_state()["pending_email"]
    assert pending["queued_at"] == first and pending["attempts"] == 2


def test_queued_email_respects_send_false_and_paused_alerts(outbox, monkeypatch):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))            # queued
    jobs.run_daily(svc, send=False, now=et("2026-11-09 17:00"))
    assert outbox == [] and "pending_email" in load_state()
    svc.ledger.set_setting("email_enabled", "0")
    jobs.run_daily(svc, now=et("2026-11-09 17:30"))
    assert outbox == [] and "pending_email" in load_state()


def test_flush_during_backoff_is_persisted_no_double_send(outbox):
    """P2: a retry sent during a back-off tick returned without saving state,
    so the same alert went out again on the next tick."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=4)    # Monday's close not in yet
    state_mod.save_state({
        "last_processed_session": "2026-11-06",
        "last_attempt_at": et("2026-11-09 16:40").isoformat(),
        "last_attempt_for": "2026-11-09",
        "pending_email": {"subject": "[PFM] Check-in", "text": "t", "html": None,
                          "kind": "hold", "session": "2026-11-06",
                          "queued_at": et("2026-11-09 08:00").isoformat(),
                          "deadline": et("2026-11-11 08:00").isoformat(), "fills": None},
    })
    assert jobs.run_daily(svc, now=et("2026-11-09 16:50"))["status"] == "backoff"
    assert jobs.run_daily(svc, now=et("2026-11-09 17:00"))["status"] == "backoff"
    assert outbox == ["[PFM] Check-in"]                       # once, not per tick
    assert "pending_email" not in load_state()


def test_models_not_ready_leaves_the_decision_pending(outbox):
    """P2: a model-less decision-day 'hold' used to consume the period."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.ready = False
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert res["status"] == "models_not_ready" and outbox == []
    st = load_state()
    assert "last_processed_session" not in st and "last_decision_period" not in st
    svc.ready = True
    res = jobs.run_daily(svc, force=True, now=et("2026-11-09 17:45"))
    assert res["kind"] == "rebalance"                          # the decision still happens


def test_models_ready_after_a_refit_are_used_on_the_same_tick(outbox):
    """No back-off after models_not_ready: the catch-up tick that refits
    decides right away instead of an hour later."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.ready = False
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["status"] == "models_not_ready"
    svc.ready = True                                           # the refit ran
    res = jobs.run_daily(svc, now=et("2026-11-09 17:00"))
    assert res["status"] == "processed" and len(outbox) == 1


def test_a_recompute_never_emails_but_a_new_session_alerts_as_usual(outbox):
    """'Recompute signal now' sends send=true: recomputing a processed session
    stays quiet, while a session nothing has processed yet gets its alert."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))           # Monday: rebalance alert
    assert len(outbox) == 1
    res = jobs.run_daily(svc, force=True, now=et("2026-11-09 18:00"))
    assert res["kind"] == "rebalance" and res["emailed"] is None and len(outbox) == 1
    # the next week's first close lands before the 16:35 job: the button
    # processes it, and its decision-day alert still goes out
    svc.mp = regime_path(["bull"] * 15)
    svc.pos = 10
    res = jobs.run_daily(svc, force=True, now=et("2026-11-16 16:50"))
    assert res["session"] == "2026-11-16" and res["kind"] == "rebalance"
    assert len(outbox) == 2 and res["emailed"]


def test_catch_up_refits_before_deciding(outbox, monkeypatch):
    order = []
    monkeypatch.setattr(jobs, "run_weekly_refit", lambda s: order.append("refit"))
    monkeypatch.setattr(jobs, "run_daily", lambda s: order.append("daily"))
    jobs.catch_up(object())
    assert order == ["refit", "daily"]


def test_incomplete_closes_keep_the_session_retryable(outbox):
    """P1: never finalize a session on missing/forward-filled closes."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.missing = ["TLT"]
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert res["status"] == "incomplete_closes" and res["missing"] == ["TLT"]
    assert "last_processed_session" not in load_state() and outbox == []
    res = jobs.run_daily(svc, now=et("2026-11-10 08:00"))      # still missing next morning
    assert "closing-price download" in load_state()["last_error"]["what"]
    svc.missing = []
    res = jobs.run_daily(svc, now=et("2026-11-10 09:15"))
    assert res["status"] == "processed" and res["session"] == "2026-11-09"


def test_an_older_bar_is_not_processed_as_the_expected_session(outbox):
    """P1: when the expected close isn't final, don't decide on an older one."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=4)    # data through Fri 11-06
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))     # expected Mon 11-09
    assert res["status"] == "no_new_bar" and res["latest"] == "2026-11-06"
    assert "last_processed_session" not in load_state()


def test_auto_record_skips_blocked_sells_and_never_books_unfunded_buys(outbox, monkeypatch):
    """P1: the auto-recorder booked PDT-blocked sells and unfunded buys,
    then floored the cash deficit to zero."""
    import fakes
    svc = _real_ledger_services(auto=True)
    blocked = [dict(fakes.TRADES[0], pdt={"allowed": False, "is_day_trade": True,
                                         "reason": "budget"}),
               dict(fakes.TRADES[1], dollars=5000.0)]
    monkeypatch.setattr(svc, "suggestions", lambda cash=None: {
        **FakeServices.suggestions(svc), "trades": [dict(t, actionable=True) for t in blocked]})
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos["TLT"] == 20.0                                  # blocked sell not booked
    assert pos["SPY"] == pytest.approx(500.0 / 700.0)          # buy limited to the $500 cash
    assert svc.ledger.cash == pytest.approx(0.0, abs=0.02)
    svc.ledger.close()


# ---------------------------------------------- follow-ups from re-verification


def test_a_problem_email_never_displaces_a_queued_trade_alert(outbox, monkeypatch):
    """Friday's urgent alert fails to send; Saturday's refit fails while SMTP
    is still down, then again once it's back. The trade alert must survive
    both and go out before its Monday deadline."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=4)          # Fri 11-06
    calls = _failing_then(monkeypatch, outbox, fail_times=2)
    jobs.run_daily(svc, now=et("2026-11-06 16:40"))                 # alert queued
    queued = load_state()["pending_email"]["subject"]
    assert queued.startswith("[PFM] Rebalance")

    def broken(services):
        raise ConnectionError("yahoo unreachable")
    monkeypatch.setattr(jobs, "weekly_refit", broken)
    jobs.run_weekly_refit(svc, force=True, now=et("2026-11-07 08:00"))   # error email fails too
    assert load_state()["pending_email"]["subject"] == queued
    jobs.run_weekly_refit(svc, force=True, now=et("2026-11-07 08:20"))   # SMTP back: error sent
    assert outbox == ["[PFM] Problem: model refit failed"]
    assert load_state()["pending_email"]["subject"] == queued
    jobs.run_daily(svc, now=et("2026-11-07 08:21"))                  # the flush delivers it
    assert outbox[-1] == queued and "pending_email" not in load_state()
    assert calls["n"] == 4


def test_flushing_a_queued_problem_email_starts_the_once_a_day_clock(outbox, monkeypatch):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.refresh_error = ConnectionError("yahoo unreachable")
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                  # error email queued
    jobs.run_daily(svc, now=et("2026-11-09 17:00"))                  # back-off tick flushes it
    jobs.run_daily(svc, now=et("2026-11-09 17:45"))                  # fails again: no 2nd email
    assert outbox == ["[PFM] Problem: daily update failed"]


def test_refit_failures_respect_paused_alerts(outbox, monkeypatch):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.ledger.set_setting("email_enabled", "0")

    def broken(services):
        raise ConnectionError("yahoo unreachable")
    monkeypatch.setattr(jobs, "weekly_refit", broken)
    assert jobs.run_weekly_refit(svc, force=True, now=et("2026-11-07 08:00"))["status"] == "error"
    assert outbox == []


def test_a_trade_alert_queued_by_the_old_code_expires_at_its_orders_deadline(outbox):
    """Upgrade path: entries queued before deadlines were stored."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    state_mod.save_state({"last_processed_session": "2026-11-09", "pending_email": {
        "subject": "[PFM] Rebalance: 2 trades", "text": "t", "html": None,
        "kind": "rebalance", "session": "2026-11-06", "queued_at": "2026-11-09T09:00:00-05:00"}})
    jobs.run_daily(svc, now=et("2026-11-10 10:00"))     # Friday's orders were for Monday
    assert outbox == [] and "pending_email" not in load_state()


def test_trade_alert_deadline_is_the_early_close(outbox, monkeypatch):
    """Wednesday-before-Thanksgiving alert: its orders are for Friday's 1 pm
    close; delivering it at 2 pm would be too late to trade or auto-record."""
    assert jobs.execution_deadline("2026-11-25") == et("2026-11-27 13:00")
    svc = FakeServices(regime_path(["bull"] * 10, start="2026-11-16"), upto=7)   # Wed 11-25
    _failing_then(monkeypatch, outbox, fail_times=99)
    jobs.run_daily(svc, now=et("2026-11-25 16:40"))
    _failing_then(monkeypatch, outbox, fail_times=0)
    jobs.run_daily(svc, now=et("2026-11-27 14:00"))
    assert outbox == [] and "pending_fills" not in load_state()


def test_fills_recorded_on_the_alert_evening_stop_auto_record(outbox):
    """Record as executed dates fills 'today' — the alert's own session date —
    so a date comparison missed them and auto-record booked the trades twice."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                  # alert delivered, armed
    _record_as_executed(svc, "2026-11-09", [("TLT", "sell", 15, 80.0, "2026-11-09"),
                                            ("SPY", "buy", 1.7, 700.0, "2026-11-09")])
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == pytest.approx({"TLT": 5.0, "SPY": 1.7})           # nothing booked twice
    assert load_state()["last_auto_record"]["skipped"].startswith("fills were recorded")
    svc.ledger.close()


def test_a_send_free_run_over_a_new_session_is_only_a_preview(outbox):
    """`pfm daily --no-email` (or an old dashboard's send=false recompute) on a
    session nothing has processed must not swallow its alert."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=4)
    jobs.run_daily(svc, now=et("2026-11-06 16:40"))                  # Friday processed
    svc.pos = 5                                                       # Monday's close lands
    res = jobs.run_daily(svc, force=True, send=False, now=et("2026-11-09 17:00"))
    assert res["status"] == "preview" and res["report"]["kind"] == "rebalance"
    st = load_state()
    assert st["last_processed_session"] == "2026-11-06"
    assert st["pending_fills"]["alert_session"] == "2026-11-06"     # untouched by the preview
    res = jobs.run_daily(svc, now=et("2026-11-09 17:20"))            # the scheduled run
    assert res["status"] == "processed" and res["emailed"]
    assert outbox[-1].startswith("[PFM] Rebalance")


def test_auto_record_books_no_dust_when_a_fill_is_unfundable(outbox, monkeypatch):
    """The sell can't be booked (no close for it on the fill day) and $0.37 of
    cash would have become a 0.0005-share 'auto' buy."""
    svc = _real_ledger_services(auto=True)
    svc.ledger.set_cash(0.37)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.advance_on_refresh = True
    real_closes = svc.close_prices
    monkeypatch.setattr(svc, "close_prices",
                        lambda: real_closes().assign(TLT=float("nan")))
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == {"TLT": 20.0} and svc.ledger.cash == pytest.approx(0.37)
    svc.ledger.close()


def test_a_send_free_run_never_delays_the_scheduled_job(outbox):
    """`pfm daily --no-email` while Monday's close isn't final yet must not put
    the 17:00 catch-up into an hour's back-off."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=4)
    jobs.run_daily(svc, now=et("2026-11-06 16:40"))                  # Friday processed
    res = jobs.run_daily(svc, send=False, now=et("2026-11-09 16:45"))
    assert res["status"] == "no_new_bar"
    assert load_state()["last_attempt_for"] == "2026-11-06"           # untouched
    svc.advance_on_refresh = True                                     # the close lands
    res = jobs.run_daily(svc, now=et("2026-11-09 17:00"))
    assert res["status"] == "processed" and res["emailed"]


def test_a_refit_that_fails_for_a_series_reports_it_and_keeps_its_status(outbox, monkeypatch):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    statuses = {"AAA": "active", "BBB": "active", "CCC": "provisional", "DDD": "active"}
    svc.universe = lambda: pd.DataFrame({"symbol": list(statuses),
                                         "status": list(statuses.values())})
    svc.ledger.set_asset_status = lambda sym, st: statuses.__setitem__(sym, st)
    # AAA fitted, BBB failed, CCC too short, DDD: no prices cached at all
    svc.ensure_vintages = lambda symbols=None, n_jobs=-1, refit_all=False: {
        "AAA": True, "BBB": None, "CCC": False}
    res = jobs.run_weekly_refit(svc, force=True, now=et("2026-11-14 08:00"))
    assert res["status"] == "error" and "BBB" in res["error"]
    assert statuses == {"AAA": "active", "BBB": "active", "CCC": "insufficient-history",
                        "DDD": "insufficient-history"}
    assert outbox == ["[PFM] Problem: model refit failed"]


def test_a_decision_stuck_on_models_is_reported_the_next_morning(outbox):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.ready = False
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["missing"] == ["TLT"]
    assert outbox == []                                        # quietly retried at first
    jobs.run_daily(svc, now=et("2026-11-10 07:00"))
    assert outbox == ["[PFM] Problem: model refit failed"]


def test_an_alert_that_goes_out_after_its_deadline_arms_nothing(outbox, monkeypatch):
    """Re-verification: the 'delivered in time' check used the job's start
    time; a Mac asleep mid-job could arm fills for orders it delivered late."""
    svc = _real_ledger_services(auto=True)
    wall = {"t": 0.0}
    monkeypatch.setattr(jobs, "_wall_seconds", lambda: wall["t"])

    def slow_send(subject, text, html=None, **kw):
        wall["t"] += 3 * 24 * 3600                   # asleep for three days mid-send
        outbox.append(subject)
    monkeypatch.setattr(notify, "send_email", slow_send)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))       # orders for Tue's session
    st = load_state()
    assert "pending_fills" not in st and st["last_email"]["at"].startswith("2026-11-12")
    svc.ledger.close()


def test_the_email_outcome_is_stored_on_the_signal(outbox, monkeypatch):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))            # send fails: queued
    st = load_state()
    assert st["last_report_meta"]["email"] == "queued" and st["last_alert"]["email"] == "queued"
    res = jobs.run_daily(svc, now=et("2026-11-09 17:00"))      # the retry goes out
    st = load_state()
    assert st["last_report_meta"]["email"] == "sent" and st["last_alert"]["email"] == "sent"
    assert res["email_sent"].startswith("[PFM] Rebalance")
    svc.advance_on_refresh = True                               # a quiet close follows
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    st = load_state()
    assert st["last_report"]["kind"] == "quiet"
    assert st["last_alert"]["report"]["session"] == "2026-11-09"  # orders kept


def test_auto_record_stands_down_if_a_fill_lands_while_it_plans(outbox, monkeypatch):
    """Review round 4 (P1): a manual confirmation committed between the
    version check and the bookings, and the ledger ended with two SPY fills.
    The check and the bookings are now one transaction."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))              # alert delivered, armed
    svc.advance_on_refresh = True
    real_positions = svc.ledger.positions

    def a_fill_lands_meanwhile():
        if not svc.ledger.has_trades_after("2026-11-09"):
            _record_as_executed(svc, "2026-11-09", BY_HAND)
        return real_positions()
    monkeypatch.setattr(svc.ledger, "positions", a_fill_lands_meanwhile)
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    monkeypatch.setattr(svc.ledger, "positions", real_positions)
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == pytest.approx({"TLT": 5.0, "SPY": 1.7})             # booked once, by hand
    assert load_state()["last_auto_record"]["skipped"].startswith("fills were recorded")
    svc.ledger.close()


def test_a_new_trade_alert_past_its_deadline_is_never_sent(outbox, monkeypatch):
    """Review round 4: the job clock moved from Monday to Thursday during the
    refresh, and Thursday's email still carried Tuesday's orders."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)          # Monday 11-09
    wall = {"t": 0.0}
    monkeypatch.setattr(jobs, "_wall_seconds", lambda: wall["t"])
    real_refresh = svc.refresh_prices

    def slow_refresh():
        wall["t"] += 3 * 24 * 3600                                   # asleep until Thursday
        return real_refresh()
    monkeypatch.setattr(svc, "refresh_prices", slow_refresh)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    st = load_state()
    assert outbox == [] and "pending_fills" not in st and "pending_email" not in st
    assert st["last_report_meta"]["email"] == "expired"


def test_a_recompute_never_relabels_the_issued_alert(outbox, monkeypatch):
    """Review round 4: the email (queued) carried a $1,200 sell; a recompute
    for the same session made it $3,400, and the dashboard then showed the
    $3,400 orders as the ones the email sent."""
    import fakes
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                 # queued, not sent
    bigger = [dict(fakes.TRADES[0], dollars=-3400.0), fakes.TRADES[1]]
    monkeypatch.setattr(svc, "suggestions", lambda cash=None: {
        **FakeServices.suggestions(svc), "trades": [dict(t, actionable=True) for t in bigger]})
    jobs.run_daily(svc, force=True, now=et("2026-11-09 16:50"))      # recompute: no email
    jobs.run_daily(svc, now=et("2026-11-09 17:00"))                  # SMTP back: queued goes
    st = load_state()
    assert outbox == ["[PFM] Rebalance: 2 trades for Tue Nov 10 · market BULL"]
    assert st["last_alert"]["report"]["trades"][0]["dollars"] == -1200.0   # what was sent
    assert st["last_alert"]["email"] == "sent"
    assert st["last_report"]["trades"][0]["dollars"] == -3400.0
    assert st["last_report_meta"]["email"] == "recomputed"


@pytest.mark.parametrize("how", ["moved", "set"])
def test_auto_record_replans_when_cash_moves_before_the_write(outbox, monkeypatch, how):
    """Review round 5 (P1): cash lowered from $400 to $100 between the plan
    and the write still booked the full $400 buy and floored cash to $0.
    Moved, it re-plans the buy from the $100. Check of 9f1861d (cash-time-3):
    *set* — your brokerage's balance typed in, the app's only write that
    moves the cash without recording a fill (one that does makes it stand
    down) — on the fill day, it may already include the fills, so the
    booking holds the batch instead, as a set before the run would, and
    books nothing against either balance."""
    import fakes
    rec = {"t": et("2026-11-09 12:00")}
    svc = _real_ledger_services(auto=True, clock=lambda: rec["t"])
    svc.ledger.set_cash(400.0)
    only_buy = [dict(fakes.TRADES[1], dollars=400.0)]
    monkeypatch.setattr(svc, "suggestions", lambda cash=None: {
        **FakeServices.suggestions(svc), "trades": [dict(t, actionable=True) for t in only_buy]})
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    real = svc.ledger.record_trades
    moved = {"done": False}

    def cash_moves_first(*a, **k):
        if not moved["done"]:
            moved["done"] = True
            if how == "moved":      # a write that moves it, no set, no fill
                real([], cash_delta=-300.0)
            else:
                svc.ledger.set_cash(100.0)
        return real(*a, **k)
    monkeypatch.setattr(svc.ledger, "record_trades", cash_moves_first)
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert moved["done"]
    if how == "moved":
        assert svc.ledger.position_quantity("SPY") == pytest.approx(100.0 / 700.0)
        assert svc.ledger.cash == pytest.approx(0.0, abs=0.01)
    else:
        assert res["status"] == "awaiting_reconciliation"
        (hold,) = load_state()["needs_reconciliation"]["holds"]
        assert hold["reason"] == jobs._CASH_SET_SINCE
        assert svc.ledger.position_quantity("SPY") == 0.0
        assert svc.ledger.cash == pytest.approx(100.0)
    svc.ledger.close()


def test_a_fill_batch_waits_for_a_missing_execution_day_price(outbox, monkeypatch):
    """Review round 5: Tuesday's SPY close was missing, so only the TLT sell
    was booked and the alert consumed; the buy could never be recovered."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                # alert for Tuesday
    svc.advance_on_refresh = True
    real_closes = svc.close_prices
    gap = {"on": True}

    def closes():
        out = real_closes()
        if gap["on"]:
            out.loc[pd.Timestamp("2026-11-10"), "SPY"] = float("nan")
        return out
    monkeypatch.setattr(svc, "close_prices", closes)
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert svc.ledger.position_quantity("SPY") == 0.0
    assert svc.ledger.position_quantity("TLT") == 20.0               # nothing half-booked
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"
    gap["on"] = False                                                 # the close arrives
    jobs.run_daily(svc, now=et("2026-11-11 16:40"))
    assert svc.ledger.position_quantity("SPY") == pytest.approx(1200.0 / 700.0)
    assert svc.ledger.position_quantity("TLT") == pytest.approx(5.0)
    svc.ledger.close()


def test_an_identical_recompute_shares_the_delivery(outbox, monkeypatch):
    """Review round 5 (P3): an identical recompute copied 'queued' under a new
    id, so the retry's success never reached it."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                  # queued
    # identical recompute (send-free, so it doesn't flush the queue itself)
    jobs.run_daily(svc, force=True, send=False, now=et("2026-11-09 16:50"))
    jobs.run_daily(svc, now=et("2026-11-09 17:00"))                  # retry succeeds
    st = load_state()
    assert st["last_report_meta"]["email"] == "sent" and st["last_alert"]["email"] == "sent"


def _bull_then_bear_ledger():
    from core.portfolio import Ledger
    svc = FakeServices(regime_path(["bull"] * 7 + ["bear"] * 3), upto=5)  # through Mon 11-09
    svc.ledger = Ledger(":memory:")
    svc.ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")
    svc.ledger.set_cash(500.0)
    svc.ledger.set_setting("auto_record_fills", "1")
    return svc


def _without_tuesdays_spy_close(monkeypatch, svc):
    real, gap = svc.close_prices, {"on": True}

    def closes():
        out = real()
        if gap["on"]:
            out.loc[pd.Timestamp("2026-11-10"), "SPY"] = float("nan")
        return out
    monkeypatch.setattr(svc, "close_prices", closes)
    return gap


def _auto_days(svc):
    return sorted({r["executed_at"] for r in svc.ledger._conn.execute(
        "SELECT executed_at FROM trades WHERE source = 'auto'")})


def _queue_behind(alert_session):
    """A newer delivered alert's fills queued behind the pending batch (a
    decision no longer goes out while a batch waits, so it is set up here)."""
    st = load_state()
    st["queued_fills"] = [dict(st["pending_fills"], alert_session=alert_session)]
    state_mod.save_state(st)


def test_a_decision_waits_while_a_fill_batch_waits(outbox, monkeypatch):
    """Review (P1): a batch waiting for Tuesday's missing SPY close left the
    ledger without its fills, and Wednesday's urgent alert, sized on that
    ledger, repeated the same orders; both then booked (100% SPY). The
    decision now waits until the batch is booked (or left to you)."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                   # alert A, emailed
    sent = len(outbox)
    gap = _without_tuesdays_spy_close(monkeypatch, svc)
    svc.pos = 7                                                        # Wednesday: a bear flip
    res = jobs.run_daily(svc, now=et("2026-11-11 16:40"))
    assert res["status"] == "awaiting_fills" and res["alert_session"] == "2026-11-09"
    assert len(outbox) == sent and load_state()["last_processed_session"] == "2026-11-09"
    gap["on"] = False                                                  # Tuesday's close arrives
    res = jobs.run_daily(svc, now=et("2026-11-11 17:45"))
    assert res["status"] == "processed" and res["session"] == "2026-11-11"
    assert _auto_days(svc) == ["2026-11-10"]                          # A, sized once
    svc.ledger.close()


def _alert_then_no_tuesday_close(monkeypatch):
    from core.portfolio import Ledger
    svc = FakeServices(regime_path(["bull"] * 12), upto=5)              # through Tue 11-17
    svc.ledger = Ledger(":memory:")
    svc.ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")
    svc.ledger.set_cash(500.0)
    svc.ledger.set_setting("auto_record_fills", "1")
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # alert A
    _without_tuesdays_spy_close(monkeypatch, svc)                      # it never comes
    svc.pos = 9
    assert jobs.run_daily(svc, now=et("2026-11-13 16:40"))["status"] == "awaiting_fills"
    return svc


def _nothing_more_to_record(client, hold_id, cash):
    """Settle a hold by hand, with the cash your brokerage shows."""
    return client.post("/api/holdings/confirm", json={"hold_id": hold_id, "cash": cash})


def _settled_by_hand(svc, monkeypatch, cash):
    """Nothing more to record for the one open hold, as the page sends it."""
    from asgi import ASGIClient

    from app import main
    monkeypatch.setattr(main, "services", svc)
    client = ASGIClient(main.app)
    (hold,) = client.get("/api/alerts/status").json()["needs_reconciliation"]["holds"]
    return _nothing_more_to_record(client, hold["id"], cash)


def test_when_auto_record_gives_up_no_orders_go_out_until_you_reconcile(outbox, monkeypatch):
    """Review (P1): when the five days ran out, the batch was left to you and
    the same run sized new orders from the unchanged holdings, repeating the
    first alert's orders to a user who may already have traded them. Now no
    orders go out until that alert is settled: you are told once, and your
    word that there is nothing more to record (for that hold, with your
    brokerage cash) ends it."""
    from asgi import ASGIClient

    from app import main
    svc = _alert_then_no_tuesday_close(monkeypatch)
    sent = len(outbox)
    svc.pos = 10                                                        # Monday: patience spent
    res = jobs.run_daily(svc, now=et("2026-11-16 16:40"))
    assert res["status"] == "awaiting_reconciliation" and res["alerts"] == ["2026-11-09"]
    assert outbox[sent:] == ["[PFM] Action needed: the 2026-11-09 alert's trades"]
    jobs.run_daily(svc, now=et("2026-11-16 17:45"))                    # told once
    assert len(outbox) == sent + 1
    monkeypatch.setattr(main, "services", svc)
    hold = load_state()["needs_reconciliation"]["holds"][0]
    assert _nothing_more_to_record(ASGIClient(main.app), hold["id"], 500.0).status_code == 200
    assert jobs.run_daily(svc, now=et("2026-11-16 18:50"))["status"] == "processed"
    assert "needs_reconciliation" not in load_state()
    svc.ledger.close()


def test_entering_one_leg_doesnt_end_the_wait_nor_recording_the_other(outbox, monkeypatch):
    """Review (P1): one leg entered by hand (the TLT sale) ended the hold, and
    the job emailed the SPY buy again. Check of the fix (P2): Record as
    executed for the SPY buy then ended it, with cash missing the sale's
    proceeds — a Portfolio-page entry moves no cash. Only your word that there
    is nothing more to record, with your brokerage cash, settles it (or a
    sync with cash)."""
    from asgi import ASGIClient

    from app import main
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    monkeypatch.setattr(main, "services", svc)
    client = ASGIClient(main.app)
    res = client.post("/api/trades", json={"symbol": "TLT", "side": "sell", "quantity": 15,
                                           "price": 80.0, "executed_at": "2026-11-10"})
    assert res.status_code == 200                                      # one leg, Portfolio page
    assert jobs.run_daily(svc, now=et("2026-11-16 17:45"))["status"] == "awaiting_reconciliation"
    signal = client.get("/api/signals/latest").json()
    assert signal["alert"]["session"] == "2026-11-09"
    res = client.post("/api/trades/executed", json={
        "trades": [{"symbol": "SPY", "side": "buy", "quantity": 1.7, "price": 700.0}],
        "executed_at": "2026-11-10", "expected_version": signal["ledger_version"],
        "alert_session": "2026-11-09"})
    assert res.status_code == 200                                      # the other, for the alert
    assert svc.ledger.cash == 0.0                    # $500 - $1,190: the sale's $1,200 is missing
    assert jobs.run_daily(svc, now=et("2026-11-16 18:50"))["status"] == "awaiting_reconciliation"
    hold = client.get("/api/alerts/status").json()["needs_reconciliation"]["holds"][0]
    assert _nothing_more_to_record(client, hold["id"], 510.0).status_code == 200
    assert svc.ledger.cash == 510.0                                    # what orders are sized from
    assert jobs.run_daily(svc, now=et("2026-11-16 19:55"))["status"] == "processed"
    svc.ledger.close()


def test_a_brokerage_sync_with_cash_ends_the_wait_even_with_nothing_to_adjust(
        outbox, monkeypatch):
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-16")   # positions only
    assert jobs.run_daily(svc, now=et("2026-11-16 17:45"))["status"] == "awaiting_reconciliation"
    svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-16", cash=500.0)
    assert jobs.run_daily(svc, now=et("2026-11-16 18:50"))["status"] == "processed"
    svc.ledger.close()


def test_a_sync_the_next_morning_doesnt_mark_the_alert_it_releases_as_recorded(
        outbox, monkeypatch):
    """Check of the review-5 fix (P2): a brokerage sync dated the next morning
    ended the hold, and the alert computed right after for the previous
    session counted as already recorded (a trade dated after it): auto-record
    stood down and the page hid its orders. The version decides, not dates."""
    from asgi import ASGIClient

    from app import main
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    svc.ledger.sync_positions({"TLT": 5, "SPY": 1.7}, {"TLT": 80.0, "SPY": 700.0},
                              "2026-11-17", cash=500.0)                # Tuesday morning
    res = jobs.run_daily(svc, now=et("2026-11-17 09:30"))
    assert res["status"] == "processed" and res["kind"] == "rebalance"   # alert C, 11-16
    monkeypatch.setattr(main, "services", svc)
    alert = ASGIClient(main.app).get("/api/signals/latest").json()["alert"]
    assert alert["session"] == "2026-11-16" and alert["recorded"] is False
    svc.pos = 11
    jobs.run_daily(svc, now=et("2026-11-17 16:40"))
    assert "2026-11-17" in _auto_days(svc)                            # C booked
    svc.ledger.close()


def test_an_unrelated_fill_doesnt_end_the_hold(outbox, monkeypatch):
    """Check of the review-5 fix (P2): any recorded trade ended the hold, so
    a fill in an unmanaged stock (or an import not covering the fill day)
    released new orders that repeated the given-up alert's."""
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    svc.ledger.record_trades([("AAPL", "buy", 1, 200.0, "2026-11-16")])   # unrelated
    svc.ledger.record_trades([("TLT", "buy", 1, 80.0, "2026-11-06")])     # before the fill day
    assert jobs.run_daily(svc, now=et("2026-11-16 17:45"))["status"] == "awaiting_reconciliation"
    assert _settled_by_hand(svc, monkeypatch, cash=220.0).status_code == 200
    assert jobs.run_daily(svc, now=et("2026-11-16 18:50"))["status"] == "processed"
    svc.ledger.close()


def test_a_batch_booked_after_one_was_given_up_on_doesnt_end_the_wait(outbox, monkeypatch):
    """Auto-record's own booking of a later batch in the same pass moved the
    change counter, which read as you having reconciled the earlier one."""
    svc = _alert_then_no_tuesday_close(monkeypatch)
    _queue_behind("2026-11-12")                                        # B: its closes are there
    svc.pos = 10
    res = jobs.run_daily(svc, now=et("2026-11-16 16:40"))
    assert _auto_days(svc) == ["2026-11-13"]                          # B booked, A given up
    assert res["status"] == "awaiting_reconciliation" and res["alerts"] == ["2026-11-09"]
    svc.ledger.close()


def test_arming_keeps_batches_in_alert_order():
    state = {}
    a, b, c = ({"alert_session": d, "trades": []} for d in ("2026-11-09", "2026-11-11", "2026-11-06"))
    jobs._arm_fills(state, a)
    jobs._arm_fills(state, b)                                          # newer: queued behind
    assert state["pending_fills"] is a and state["queued_fills"] == [b]
    jobs._arm_fills(state, c)                                          # older: goes first
    assert state["pending_fills"] is c and state["queued_fills"] == [a, b]


def test_recording_one_queued_alert_settles_only_that_one(outbox, monkeypatch):
    """Verification of review round 5 (second pass), and review (P1): with two
    batches queued, recording one alert's fills by hand made both stand down
    as "recorded by hand". Now Record as executed settles only its own alert;
    the other is held until you settle it, and the page lists both."""
    from asgi import ASGIClient

    from app import main
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                   # alert A, armed
    _queue_behind("2026-11-10")                                        # and B behind it
    monkeypatch.setattr(main, "services", svc)
    client = ASGIClient(main.app)
    alert = client.get("/api/signals/latest").json()["alert"]
    assert alert["session"] == "2026-11-09" and alert["auto_record"] is True
    _record_as_executed(svc, "2026-11-10", [("SPY", "buy", 0.1, 650.0, "2026-11-11")])  # B's
    svc.pos = 7
    res = jobs.run_daily(svc, now=et("2026-11-11 16:40"))
    assert res["status"] == "awaiting_reconciliation" and res["alerts"] == ["2026-11-09"]
    log = client.get("/api/alerts/status").json()["auto_record_log"]
    unknown = ("the ledger changed since the alert, so auto-record can't tell which of its "
               "trades were made")
    assert [(r["alert_session"], r["skipped"]) for r in log] == [
        ("2026-11-09", unknown), ("2026-11-10", "fills were recorded by hand")]
    svc.ledger.close()


def test_an_error_while_booking_keeps_the_queue(outbox, monkeypatch):
    """Verification of review round 5 (second pass): the queue was taken out
    of state before booking, so an error (a locked database, say) lost every
    batch behind the one being booked."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    _queue_behind("2026-11-10")
    real, calls = svc.ledger.record_trades, {"n": 0}

    def locked_once(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(*a, **k)
    monkeypatch.setattr(svc.ledger, "record_trades", locked_once)
    svc.pos = 7
    assert jobs.run_daily(svc, now=et("2026-11-11 16:40"))["status"] == "error"
    st = load_state()
    assert st["pending_fills"]["alert_session"] == "2026-11-09"
    assert [b["alert_session"] for b in st["queued_fills"]] == ["2026-11-10"]
    jobs.run_daily(svc, now=et("2026-11-11 17:45"))                   # the retry
    assert _auto_days(svc) == ["2026-11-10", "2026-11-11"]
    svc.ledger.close()


def test_a_hand_entry_landing_after_a_booking_is_not_taken_for_auto_records(
        outbox, monkeypatch):
    """Verification of review round 5 (second pass): the version handed to
    the queued batch was read after the booking's transaction, so a fill
    entered by hand in between passed for auto-record's own, and the queued
    batch booked on top of it."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    _queue_behind("2026-11-10")
    real = svc.ledger.record_trades

    def then_a_hand_entry(*a, **k):
        ids = real(*a, **k)
        monkeypatch.setattr(svc.ledger, "record_trades", real)
        real([("SPY", "buy", 0.1, 650.0, "2026-11-10")])                 # B's, by hand
        return ids
    monkeypatch.setattr(svc.ledger, "record_trades", then_a_hand_entry)
    svc.pos = 7
    res = jobs.run_daily(svc, now=et("2026-11-11 16:40"))
    assert _auto_days(svc) == ["2026-11-10"]                         # B stood down
    assert load_state()["last_auto_record"]["skipped"].startswith("the ledger changed")
    assert res["status"] == "awaiting_reconciliation" and res["alerts"] == ["2026-11-10"]
    svc.ledger.close()


def test_switching_auto_record_off_replaces_a_waiting_status(outbox, monkeypatch):
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    _queue_behind("2026-11-10")
    _without_tuesdays_spy_close(monkeypatch, svc)
    svc.pos = 7
    assert jobs.run_daily(svc, now=et("2026-11-11 16:40"))["status"] == "awaiting_fills"
    assert load_state()["last_auto_record"].get("waiting")
    svc.ledger.set_setting("auto_record_fills", "0")
    jobs.run_daily(svc, now=et("2026-11-11 17:45"))
    st = load_state()
    assert (st.get("pending_fills") or {}).get("alert_session") != "2026-11-09"   # dropped
    assert "2026-11-10" not in [b["alert_session"] for b in st.get("queued_fills", [])]
    # the "waiting" line is replaced; the batch the page never showed goes quietly
    assert [(r["alert_session"], r["skipped"]) for r in st["last_auto_records"]] \
        == [("2026-11-09", "auto-record is off")]
    svc.ledger.close()


def test_with_auto_record_off_dropped_batches_say_nothing(outbox, monkeypatch):
    """Verification of review round 5 (third pass): with auto-record never
    switched on, every alert's (armed) batch was later reported on the page
    as "skipped: auto-record is off"."""
    svc = _real_ledger_services(auto=False)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                   # alert: armed anyway
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    st = load_state()
    assert "last_auto_records" not in st and "last_auto_record" not in st
    svc.ledger.close()


def test_the_problem_email_says_why_a_symbols_closes_are_stuck(outbox, monkeypatch):
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.missing = ["TLT"]
    monkeypatch.setattr(svc, "refused_histories", lambda: {
        "TLT": "its full price history from the provider starts 2010-01-04"})
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))                    # next morning
    assert "TLT: its full price history from the provider starts 2010-01-04" \
        in load_state()["last_error"]["error"]


def test_an_error_after_a_booking_keeps_its_outcome(outbox, monkeypatch):
    """Verification of review round 5 (third pass): with A booked and B's
    write failing in the same run, A's outcome reached neither the report nor
    the page, which kept saying A was waiting — inviting a second booking."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    _queue_behind("2026-11-10")
    real, calls = svc.ledger.record_trades, {"n": 0}

    def second_write_fails(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise sqlite3.OperationalError("database is locked")
        return real(*a, **k)
    monkeypatch.setattr(svc.ledger, "record_trades", second_write_fails)
    svc.pos = 7
    assert jobs.run_daily(svc, now=et("2026-11-11 16:40"))["status"] == "error"
    st = load_state()
    assert [(r["alert_session"], r.get("count")) for r in st["last_auto_records"]] \
        == [("2026-11-09", 2)]                                       # booked, not "waiting"
    jobs.run_daily(svc, now=et("2026-11-11 17:45"))
    notes = " ".join(load_state()["last_report"]["notes"])
    assert "from the 2026-11-09 alert" in notes and "from the 2026-11-10 alert" in notes
    svc.ledger.close()


def test_a_waiting_note_gives_way_to_the_booking(outbox, monkeypatch):
    """Verification of review round 5 (third pass): a 'waiting' note kept from
    an earlier run was reported next to the same batch's booking."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    gap = _without_tuesdays_spy_close(monkeypatch, svc)
    svc.pos = 7
    assert jobs.run_daily(svc, now=et("2026-11-11 16:40"))["status"] == "awaiting_fills"
    gap["on"] = False
    jobs.run_daily(svc, now=et("2026-11-11 17:45"))
    notes = " ".join(load_state()["last_report"]["notes"])
    assert "Auto-recorded" in notes and "waiting" not in notes
    svc.ledger.close()


def test_an_unexplained_change_holds_orders_instead_of_repeating_the_alert(
        outbox, monkeypatch):
    """Review (P1): a version change made auto-record stand down as if the
    alert's fills had been recorded by hand, though the change was an
    unrelated AAPL buy; the next decision emailed both orders again. An
    unexplained change now holds orders until you settle the alert."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                   # alert, emailed
    svc.ledger.record_trades([("AAPL", "buy", 1, 200.0, "2026-11-10")])   # unrelated
    svc.advance_on_refresh = True
    sent = len(outbox)
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["status"] == "awaiting_reconciliation"
    assert outbox[sent:] == ["[PFM] Action needed: the 2026-11-09 alert's trades"]
    jobs.run_daily(svc, now=et("2026-11-11 16:40"))                   # nothing new to say
    assert len(outbox) == sent + 1
    svc.ledger.close()


def test_a_sync_with_cash_after_the_fill_session_stands_auto_record_down_without_a_hold(
        outbox):
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.ledger.sync_positions({"TLT": 5, "SPY": 1.7}, {"TLT": 80.0, "SPY": 700.0},
                              "2026-11-10", cash=500.0, at=et("2026-11-10 16:20"))
    svc.advance_on_refresh = True
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "your brokerage sync replaced them"
    svc.ledger.close()


def test_prices_only_you_can_fix_are_noted_and_emailed_once(outbox, monkeypatch):
    """Verification of review round 5 (third pass): a refused history for a
    symbol no decision waits on (^IRX, a held stock) stayed frozen and nothing
    said so."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    stuck = {"^IRX": "its full price history from the provider starts 1962-01-02"}
    monkeypatch.setattr(svc, "stuck_prices", lambda: dict(stuck))
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.advance_on_refresh = True
    sent = len(outbox)
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                   # quiet: told already
    assert len(outbox) == sent
    assert any(n.startswith("^IRX:") for n in load_state()["last_report"]["notes"])
    stuck["HYG"] = "its full price history from the provider lacks 40 cached sessions"
    jobs.run_daily(svc, now=et("2026-11-11 16:40"))                   # something new
    assert len(outbox) == sent + 1


def _held_with_smtp_down(monkeypatch, outbox, fail_times, sessions=10):
    """An alert, then an unexplained change: Tuesday's run holds orders, and
    its notice can't be sent (SMTP down)."""
    svc = _real_ledger_services(auto=True, sessions=sessions)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.ledger.record_trades([("AAPL", "buy", 1, 200.0, "2026-11-10")])
    _failing_then(monkeypatch, outbox, fail_times=fail_times)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    if fail_times:
        assert load_state()["pending_email"]["holds"]                  # the notice, queued
    return svc


def test_a_hold_notice_that_expires_undelivered_is_sent_again(outbox, monkeypatch):
    """Review (P2): the notice marked its hold notified when merely queued;
    after an outage longer than its retry window it expired, and no later run
    tried again while the hold stood."""
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=10)
    svc.pos = 9
    jobs.run_daily(svc, now=et("2026-11-13 16:40"))                   # past its 2-day window
    monkeypatch.setattr(notify, "send_email",
                        lambda subject, text, html=None, **kw: outbox.append(subject))
    jobs.run_daily(svc, now=et("2026-11-13 17:45"))
    assert "[PFM] Action needed: the 2026-11-09 alert's trades" in outbox
    hold = load_state()["needs_reconciliation"]["holds"][0]
    assert hold["notified"] is True
    svc.ledger.close()


def test_a_settled_holds_queued_notice_is_never_sent(outbox, monkeypatch):
    """Review (P2): settled before SMTP came back, the obsolete "no new
    orders" notice still went out, ahead of the fresh rebalance."""
    from asgi import ASGIClient

    from app import main
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=1)
    monkeypatch.setattr(main, "services", svc)
    hold = load_state()["needs_reconciliation"]["holds"][0]
    assert _nothing_more_to_record(ASGIClient(main.app), hold["id"], 500.0).status_code == 200
    svc.pos = 7
    jobs.run_daily(svc, now=et("2026-11-11 16:40"))
    assert not any(s.startswith("[PFM] Action needed") for s in outbox)
    assert "pending_email" not in load_state()
    svc.ledger.close()


def test_a_restart_after_a_crash_recognizes_a_booked_batch(outbox, monkeypatch):
    """Review (P2): the job stopped right after SQLite committed the first
    batch, before its state was saved; the restart took that booking for a
    fill entered by hand and dropped both batches, the unbooked one too."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    _queue_behind("2026-11-10")
    real_record, real_save = svc.ledger.record_trades, jobs.save_state

    def killed_after_commit(*a, **k):
        real_record(*a, **k)
        raise KeyboardInterrupt                                         # the process dies here
    monkeypatch.setattr(svc.ledger, "record_trades", killed_after_commit)
    monkeypatch.setattr(jobs, "save_state", lambda state: None)        # so nothing is saved
    svc.pos = 7
    with pytest.raises(KeyboardInterrupt):
        jobs.run_daily(svc, now=et("2026-11-11 16:40"))
    monkeypatch.setattr(svc.ledger, "record_trades", real_record)
    monkeypatch.setattr(jobs, "save_state", real_save)
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"   # as before
    jobs.run_daily(svc, now=et("2026-11-11 16:45"))                   # the restart
    assert _auto_days(svc) == ["2026-11-10", "2026-11-11"]
    assert svc.ledger._conn.execute("SELECT COUNT(*) FROM trades WHERE source = 'auto'"
                                    " AND executed_at = '2026-11-10'").fetchone()[0] == 2
    svc.ledger.close()


def test_a_stale_pages_confirmation_cant_settle_a_newer_hold(outbox, monkeypatch):
    """Review (P2): the no-trade confirmation took no identity, so a tab left
    open on an old hold cleared a newer one nobody had seen."""
    from asgi import ASGIClient

    from app import main
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=0)
    monkeypatch.setattr(main, "services", svc)
    client = ASGIClient(main.app)
    assert _nothing_more_to_record(client, "an-old-tab", 123.0).status_code == 409
    assert svc.ledger.cash == 500.0                                    # its cash isn't taken
    assert jobs.run_daily(svc, now=et("2026-11-10 17:45"))["status"] == "awaiting_reconciliation"
    svc.ledger.close()


def test_a_hold_notice_queued_then_delivered_is_not_sent_twice(outbox, monkeypatch):
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=1)
    svc.pos = 7
    jobs.run_daily(svc, now=et("2026-11-11 16:40"))                   # the queued one goes
    jobs.run_daily(svc, now=et("2026-11-12 16:40"))
    assert outbox.count("[PFM] Action needed: the 2026-11-09 alert's trades") == 1
    svc.ledger.close()


def test_an_import_alone_doesnt_end_the_wait_it_sets_no_cash(outbox, monkeypatch):
    """Review (P2): a Robinhood import of both legs released the hold, but an
    import sets no cash, so the rebalance was sized on the old balance. A
    sync with the cash balance completes it."""
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    rows = pd.DataFrame([
        {"symbol": "TLT", "side": "sell", "quantity": 15, "price": 80.0,
         "executed_at": "2026-11-10"},
        {"symbol": "SPY", "side": "buy", "quantity": 2, "price": 700.0,
         "executed_at": "2026-11-10"}])
    svc.ledger.replace_trades(rows, "2026-11-10", "2026-11-10")
    assert jobs.run_daily(svc, now=et("2026-11-16 17:45"))["status"] == "awaiting_reconciliation"
    svc.ledger.sync_positions({"TLT": 5, "SPY": 2}, {"TLT": 80.0, "SPY": 700.0},
                              "2026-11-16", cash=300.0)
    assert jobs.run_daily(svc, now=et("2026-11-16 18:50"))["status"] == "processed"
    assert svc.ledger.cash == 300.0
    svc.ledger.close()


# ------------------------------------------- check of the review-6 fix (69f7c4b)


def test_a_sync_before_the_trades_doesnt_settle_the_alert(outbox):
    """P1: a sync with cash on the alert's evening (fixing a small drift)
    counted as a snapshot of trades made the next day: auto-record stood down
    without a word, and the ledger never got them. A sync settles an alert
    only if it was made after the alert's fill session closed."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                   # alert, armed
    svc.ledger.sync_positions({"TLT": 20.05}, {"TLT": 80.0}, "2026-11-09", cash=500.0,
                              at=et("2026-11-09 21:00"))              # before the trades
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    assert outbox[-1] == "[PFM] Action needed: the 2026-11-09 alert's trades"
    svc.ledger.close()


def test_an_in_sync_check_before_the_trades_still_lets_auto_record_book_them(outbox):
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-09", cash=500.0,
                                     at=et("2026-11-09 21:00")) == []   # already in sync
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert _auto_days(svc) == ["2026-11-10"]
    svc.ledger.close()


def test_an_in_sync_check_then_an_import_holds_orders(outbox):
    """The same, reaching review comment 5's outcome: the next morning's
    import of the trades passed for settled by the evening's sync, and the
    next orders were sized with the cash from before the trades."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-09", cash=500.0,
                              at=et("2026-11-09 21:00"))
    svc.ledger.replace_trades(pd.DataFrame([
        {"symbol": "TLT", "side": "sell", "quantity": 15, "price": 80.0,
         "executed_at": "2026-11-10"},
        {"symbol": "SPY", "side": "buy", "quantity": 2, "price": 700.0,
         "executed_at": "2026-11-10"}]), "2026-11-10", "2026-11-10")
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    svc.ledger.close()


def test_a_sync_after_the_fill_session_settles_the_alert_even_with_nothing_to_adjust(outbox):
    """You didn't trade, and your sync after the close found nothing to
    adjust: it changed no trade, but it is the complete snapshot that says
    the alert's trades weren't made, so auto-record mustn't book them."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-10", cash=500.0,
                                     at=et("2026-11-10 16:20")) == []
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "your brokerage sync replaced them"
    assert _auto_days(svc) == []
    svc.ledger.close()


def _while_auto_record_plans(monkeypatch, write):
    """Run ``write`` once auto-record has checked the ledger and planned its
    fills, before it books them."""
    real = jobs.fund_buys
    done = []

    def fund_buys(*args, **kwargs):
        out = real(*args, **kwargs)
        if not done:
            done.append(write())
        return out
    monkeypatch.setattr(jobs, "fund_buys", fund_buys)
    return done


def test_an_unrelated_fill_landing_while_auto_record_plans_holds_orders(outbox, monkeypatch):
    """P2: the re-check inside the booking's transaction still read any
    change as "fills were recorded by hand": an unrelated fill landing
    meanwhile skipped the hold, and the next decision repeated the orders."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    landed = _while_auto_record_plans(monkeypatch, lambda: svc.ledger.record_trades(
        [("AAPL", "buy", 1, 200.0, "2026-11-10")]))
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    assert landed and _auto_days(svc) == []
    svc.pos = 7
    assert jobs.run_daily(svc, now=et("2026-11-11 16:40"))["status"] == "awaiting_reconciliation"
    svc.ledger.close()


def test_a_sync_landing_while_auto_record_plans_stands_it_down(outbox, monkeypatch):
    """A sync after the close that changed no trade and kept the cash slipped
    past the booking's re-check: auto-record booked trades the snapshot said
    weren't made."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    _while_auto_record_plans(monkeypatch, lambda: svc.ledger.sync_positions(
        {"TLT": 20}, {"TLT": 80.0}, "2026-11-10", cash=500.0, at=et("2026-11-10 16:39")))
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "your brokerage sync replaced them"
    assert _auto_days(svc) == []
    svc.ledger.close()


def test_a_settled_holds_queued_problem_report_is_never_sent(outbox, monkeypatch):
    """P2: only a hold's own notice was tied to it. The daily problem report
    ("no new orders until ... settled"), queued while SMTP was down, still
    went out after you settled, ahead of the rebalance."""
    from asgi import ASGIClient

    from app import main
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et("2026-11-17 07:00"))                   # next morning: queued
    state = load_state()
    assert state["pending_email"]["subject"] == "[PFM] Waiting for you: orders on hold"
    monkeypatch.setattr(main, "services", svc)
    hold = state["needs_reconciliation"]["holds"][0]
    assert _nothing_more_to_record(ASGIClient(main.app), hold["id"], 500.0).status_code == 200
    sent = len(outbox)
    assert jobs.run_daily(svc, now=et("2026-11-17 09:00"))["status"] == "processed"
    assert not any(s.startswith("[PFM] Problem") for s in outbox[sent:])
    assert "pending_email" not in load_state()
    svc.ledger.close()


def test_the_hold_notice_offers_a_true_answer_when_your_fills_are_already_in(
        outbox, monkeypatch):
    """P2: the notice told you to Record as executed the trades you made,
    which books again the ones you had entered yourself. It asks only for
    trades not in the ledger yet, and offers "Nothing more to record"."""
    texts = {}
    monkeypatch.setattr(notify, "send_email",
                        lambda subject, text, html=None, **kw: texts.setdefault(subject, text))
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.ledger.record_trades([("TLT", "sell", 15, 80.0, "2026-11-10"),
                              ("SPY", "buy", 1.7, 700.0, "2026-11-10")])   # entered by hand
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    notice = texts["[PFM] Action needed: the 2026-11-09 alert's trades"]
    assert "aren't in the ledger yet" in notice and "Nothing more to record" in notice
    assert "the cash your brokerage shows" in notice
    svc.ledger.close()


def test_a_settled_hold_leaves_the_page_at_once(outbox, monkeypatch):
    """A hold you settled stayed on the Execution page, its button live,
    until the next run."""
    from asgi import ASGIClient

    from app import main
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=0)
    monkeypatch.setattr(main, "services", svc)
    client = ASGIClient(main.app)
    hold = client.get("/api/alerts/status").json()["needs_reconciliation"]["holds"][0]
    assert _nothing_more_to_record(client, hold["id"], 500.0).status_code == 200
    assert client.get("/api/alerts/status").json()["needs_reconciliation"] is None
    assert _nothing_more_to_record(client, hold["id"], 500.0).status_code == 409  # settled
    svc.ledger.close()


# ------------------------------------- check of the review-6 follow-up (c381e45)


def test_settling_by_hand_takes_your_brokerage_cash(outbox, monkeypatch):
    """P2 (review comment 5 again): "Nothing more to record" after fills you
    entered yourself — an import, or the Portfolio page — released the hold
    with the cash from before them, and the rebalance was sized from the old
    $500 instead of $300. Settling by hand now takes the cash your brokerage
    shows; the page lists the ledger's beside it."""
    from asgi import ASGIClient

    from app import main
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    rows = pd.DataFrame([
        {"symbol": "TLT", "side": "sell", "quantity": 15, "price": 80.0,
         "executed_at": "2026-11-10"},
        {"symbol": "SPY", "side": "buy", "quantity": 2, "price": 700.0,
         "executed_at": "2026-11-10"}])
    svc.ledger.replace_trades(rows, "2026-11-10", "2026-11-10")      # imported: cash unchanged
    monkeypatch.setattr(main, "services", svc)
    client = ASGIClient(main.app)
    status = client.get("/api/alerts/status").json()
    assert status["cash"] == 500.0                                    # what the ledger has
    hold = status["needs_reconciliation"]["holds"][0]
    res = client.post("/api/holdings/confirm", json={"hold_id": hold["id"]})
    assert res.status_code == 422                                     # no cash, no settling
    assert _nothing_more_to_record(client, hold["id"], -1.0).status_code == 422
    assert jobs.run_daily(svc, now=et("2026-11-16 17:45"))["status"] == "awaiting_reconciliation"
    assert _nothing_more_to_record(client, hold["id"], 300.0).status_code == 200
    assert svc.ledger.cash == 300.0                                   # what orders are sized from
    assert jobs.run_daily(svc, now=et("2026-11-16 18:50"))["status"] == "processed"
    svc.ledger.close()


# ------------------------------------------ check of the cash follow-up (f4efd68)


def test_the_booking_note_says_an_import_leaves_your_cash_to_you(outbox):
    """P2: after a booking, the report said "If you traded differently, fix it
    with Sync with brokerage or a Robinhood import". An import doesn't change
    cash, so after one (you sold TLT, skipped the SPY buy) the ledger kept
    auto-record's $500 while your brokerage had $1,700, and the next orders
    were sized from it. The note now says to set your cash after an import."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))      # alert: sell TLT $1200, buy SPY $1200
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))      # auto-record books both legs
    note = next(n for n in load_state()["last_report"]["notes"]
                if n.startswith("Auto-recorded"))
    assert "shares and cash" in note                     # the sync: with your cash
    assert "an import doesn't change it" in note         # the import: then your cash
    svc.ledger.close()


def test_a_preview_during_a_hold_shows_no_orders(outbox, monkeypatch):
    """P3: a send-free run (`pfm daily --no-email`) skipped the hold and
    returned orders sized from the ledger the hold distrusts, while the run
    itself sends none. It now says orders are on hold, and leaves no trace."""
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    before = load_state()
    svc.pos = 11
    res = jobs.run_daily(svc, send=False, now=et("2026-11-17 17:30"))   # a new close
    assert res["status"] == "awaiting_reconciliation" and res["alerts"] == ["2026-11-09"]
    assert "report" not in res
    after = load_state()
    for key in ("needs_reconciliation", "pending_email", "last_attempt_at", "last_report",
                "last_processed_session"):
        assert after.get(key) == before.get(key), key
    svc.ledger.close()


def test_a_preview_before_auto_record_books_shows_no_orders(outbox):
    """A preview after the fill session's close, before the scheduled run
    booked the alert's fills, sized orders from a ledger without them: the
    alert's own orders again. It says auto-record settles them first."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                   # alert, armed
    svc.advance_on_refresh = True
    res = jobs.run_daily(svc, send=False, now=et("2026-11-10 16:40"))
    assert res["status"] == "awaiting_fills" and res["alert_session"] == "2026-11-09"
    assert "report" not in res
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"   # nothing booked
    assert jobs.run_daily(svc, now=et("2026-11-10 16:45"))["status"] == "processed"
    assert load_state()["last_auto_record"]["count"] == 2           # the run books them
    svc.ledger.close()


def test_the_daily_reminder_of_a_hold_says_it_waits_for_you(outbox, monkeypatch):
    """P3: the daily report while orders were on hold read "auto-record
    failed ... It will keep retrying automatically", and the page added
    "retrying automatically". No retry ends a hold; only you can."""
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    texts = {}
    monkeypatch.setattr(notify, "send_email", lambda subject, text, html=None, **kw:
                        texts.setdefault(subject, text))
    jobs.run_daily(svc, now=et("2026-11-17 07:00"))                    # the next morning
    text = texts["[PFM] Waiting for you: orders on hold"]
    assert text.startswith("No new orders until the 2026-11-09 alert's trades are settled")
    assert "retrying" not in text and "waits for you" in text
    error = load_state()["last_error"]
    assert error["waits_for_you"] is True and "RuntimeError" not in error["error"]
    svc.ledger.close()


# ----------------------- check of the preview gate and hold reminder (81c0e38)


def _pfm(monkeypatch, capsys, svc, up=True):
    """``pfm ...`` while the login service runs: the CLI calls the app's API,
    whose jobs run at the time passed with each command. Not ``up``, the CLI
    does it all in-process."""
    from asgi import ASGIClient

    from app import cli, main
    monkeypatch.setattr(main, "services", svc)
    client = ASGIClient(main.app)

    def api(path, method="GET", timeout=0):
        res = client.request(method, path)
        assert res.status_code == 200, res.text
        return res.json()
    monkeypatch.setattr(cli, "_api", api if up else lambda *a, **k: None)
    if not up:
        monkeypatch.setattr(cli, "_services", lambda: svc)
        monkeypatch.setattr(cli, "_setup_logging", lambda to_file=True: None)
    clock = {"t": None}
    real_now = jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or clock["t"]))

    def pfm(when, *argv):
        clock["t"] = et(when)
        capsys.readouterr()
        cli.main(list(argv))
        return capsys.readouterr().out
    return pfm


SETTLE = "No new orders until the 2026-11-09 alert's trades are settled"


@pytest.mark.parametrize("argv", [["daily", "--show"], ["daily", "--no-email", "--show"]])
def test_daily_show_in_back_off_during_a_hold_says_what_settles_it(
        outbox, monkeypatch, capsys, argv):
    """P3: `pfm daily --show` printed the held alert's ORDERS whenever the run
    was in back-off — nearly always, with the service retrying every hour —
    as the README promised it wouldn't. It now reads what holds orders back
    from the state the run left, whatever the run's own status."""
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=0)      # held at Tue 16:40
    pfm = _pfm(monkeypatch, capsys, svc)
    out = pfm("2026-11-10 17:00", *argv)
    assert '"backoff"' in out
    assert SETTLE in out and "ORDERS" not in out
    svc.ledger.close()


def test_daily_show_in_back_off_while_auto_record_waits_says_so(outbox, monkeypatch, capsys):
    """The same gap while auto-record waits for a missing close: the run says
    "No orders yet", the back-off tick printed the alert's orders again."""
    svc = _bull_then_bear_ledger()
    pfm = _pfm(monkeypatch, capsys, svc)
    out = pfm("2026-11-09 16:40", "daily", "--show")                  # the alert
    assert "ORDERS" in out                                             # yours to place
    _without_tuesdays_spy_close(monkeypatch, svc)
    svc.pos = 7
    assert '"awaiting_fills"' in pfm("2026-11-11 16:40", "daily")
    out = pfm("2026-11-11 17:00", "daily", "--show")
    assert '"backoff"' in out and "ORDERS" not in out
    assert ("No orders yet: auto-record settles the 2026-11-09 alert's fills first "
            "(no final 2026-11-10 close yet for SPY)") in out
    svc.ledger.close()


def test_a_hold_replaces_the_retrying_error_of_the_wait_it_ends(outbox, monkeypatch, capsys):
    """P3: for a hold's first evening the page said "auto-record failed ...
    the decision waits for auto-record ... — retrying automatically", and
    `pfm status` printed it as the last error, beside a hold saying
    auto-record gave up. The hold is recorded as waiting for you at once;
    its reminder email still waits for the next morning."""
    svc = _alert_then_no_tuesday_close(monkeypatch)
    jobs.run_daily(svc, now=et("2026-11-14 07:00"))                    # still waiting
    assert load_state()["last_error"]["what"] == "auto-record"
    sent = len(outbox)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    assert outbox[sent:] == ["[PFM] Action needed: the 2026-11-09 alert's trades"]
    assert load_state()["last_error"]["waits_for_you"] is True
    out = _pfm(monkeypatch, capsys, svc)("2026-11-16 16:50", "status")
    assert f"WAITING FOR YOU  {SETTLE[:1].lower()}{SETTLE[1:]}" in out
    assert "LAST ERROR" not in out and "retrying" not in out
    svc.ledger.close()


def _held_since_monday(monkeypatch):
    """A hold from Monday's 16:40 run, its close never having come."""
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    return svc


def test_a_failing_refit_doesnt_take_the_holds_daily_reminder(outbox, monkeypatch):
    """P3: the hold's daily reminder shared the failure reports' once-a-day
    clock, and the catch-up tick runs the refit first: a refit failing every
    day took the slot, and no "Waiting for you" went out while the hold
    stood. The reminder has its own clock."""
    svc = _held_since_monday(monkeypatch)
    monkeypatch.setattr(jobs, "weekly_refit", lambda services, refit_all=False: ["XYZ"])
    sent = len(outbox)
    for day, pos in (("2026-11-17", 10), ("2026-11-18", 11)):
        svc.pos = pos
        jobs.run_weekly_refit(svc, now=et(f"{day} 06:20"))             # the tick: refit first
        jobs.run_daily(svc, now=et(f"{day} 06:20"))
    assert outbox[sent:] == ["[PFM] Problem: model refit failed",
                             "[PFM] Waiting for you: orders on hold"] * 2
    svc.ledger.close()


def test_a_reminder_delivered_late_keeps_to_its_own_clock(outbox, monkeypatch):
    """Queued while SMTP was down and delivered by a later run, the reminder
    started the failure reports' clock instead of its own: that day's real
    failure report was held back, and a second reminder went out."""
    svc = _held_since_monday(monkeypatch)
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et("2026-11-17 06:20"))                    # reminder: queued
    assert load_state()["pending_email"]["subject"] == "[PFM] Waiting for you: orders on hold"
    jobs.run_daily(svc, now=et("2026-11-17 07:30"))                    # delivered from the queue
    monkeypatch.setattr(jobs, "weekly_refit", lambda services, refit_all=False: ["XYZ"])
    jobs.run_weekly_refit(svc, now=et("2026-11-17 08:40"))
    jobs.run_daily(svc, now=et("2026-11-17 08:40"))
    assert outbox.count("[PFM] Waiting for you: orders on hold") == 1
    assert outbox[-1] == "[PFM] Problem: model refit failed"
    svc.ledger.close()


@pytest.mark.parametrize("woke", ["07:00", "05:30"])
def test_a_hold_found_in_the_morning_sends_one_email_not_two(outbox, monkeypatch, woke):
    """A hold first found by a morning run (the Mac slept through the close)
    sent its notice and that morning's reminder together, saying the same
    thing twice. The notice is that day's reminder — found before 6 am too,
    when the reminder followed it with the next run."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.ledger.record_trades([("AAPL", "buy", 1, 200.0, "2026-11-10")])
    svc.pos = 6
    sent = len(outbox)
    assert jobs.run_daily(svc, now=et(f"2026-11-11 {woke}"))["status"] == "awaiting_reconciliation"
    jobs.run_daily(svc, now=et("2026-11-11 08:10"))                    # the next run
    assert outbox[sent:] == ["[PFM] Action needed: the 2026-11-09 alert's trades"]
    svc.pos = 7
    jobs.run_daily(svc, now=et("2026-11-12 07:00"))                    # the next morning
    assert outbox[-1] == "[PFM] Waiting for you: orders on hold"
    svc.ledger.close()


def test_pfm_status_stops_waiting_for_you_once_you_settle(outbox, monkeypatch, capsys):
    """P3: after "Nothing more to record", `pfm status` (which the reminder
    points you to) still said WAITING FOR YOU ... settle it, until a run
    processed a session — up to an hour with the service backing off."""
    svc = _held_since_monday(monkeypatch)
    jobs.run_daily(svc, now=et("2026-11-17 07:00"))                    # the reminder
    pfm = _pfm(monkeypatch, capsys, svc)
    assert "WAITING FOR YOU" in pfm("2026-11-17 07:05", "status")
    assert _settled_by_hand(svc, monkeypatch, 500.0).status_code == 200
    out = pfm("2026-11-17 07:10", "status")
    assert "WAITING FOR YOU" not in out and "LAST ERROR" not in out
    assert jobs.run_daily(svc, now=et("2026-11-17 07:20"))["status"] == "backoff"
    assert "last_error" not in load_state()                            # nor in the API
    svc.ledger.close()


@pytest.mark.parametrize("settle", ["record as executed", "sync after the close"])
def test_a_preview_shows_the_orders_the_run_sends_after_standing_down(
        outbox, monkeypatch, capsys, settle):
    """P3: a preview withheld orders for any batch auto-record had yet to
    settle, saying the run would book it — even one the run stands down for
    (you recorded or synced the alert's trades), whose orders it then sent.
    It shows them."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                   # alert, armed
    if settle == "record as executed":
        _record_as_executed(svc, "2026-11-09", BY_HAND)
    else:
        svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-10", cash=500.0,
                                  at=et("2026-11-10 16:20"))
    svc.pos = 7                                                        # Wednesday: bear flip
    pfm = _pfm(monkeypatch, capsys, svc)
    out = pfm("2026-11-11 16:38", "daily", "--no-email", "--show")
    assert '"preview"' in out and "ORDERS" in out
    preview = jobs.run_daily(svc, send=False, now=et("2026-11-11 16:39"))
    run = jobs.run_daily(svc, now=et("2026-11-11 16:40"))
    assert run["status"] == "processed" and run["kind"] == preview["kind"] == "urgent"
    assert _orders(preview["report"]["trades"]) == _orders(load_state()["last_report"]["trades"])
    assert _auto_days(svc) == []                                       # it booked nothing
    svc.ledger.close()


def _orders(trades):
    return [(t["symbol"], t["side"], round(t["dollars"], 2)) for t in trades]


def test_a_preview_says_when_the_run_will_hold_orders(outbox, monkeypatch, capsys):
    """P3: with a fill entered since the alert, the preview said the
    scheduled run would book the alert's fills and then size orders; the run
    booked nothing and held orders instead. The preview says it will hold
    them (and places no hold itself)."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.ledger.record_trades([("AAPL", "buy", 1, 200.0, "2026-11-10")])   # unrelated
    svc.pos = 6
    before = load_state()
    out = _pfm(monkeypatch, capsys, svc)("2026-11-10 16:38", "daily", "--no-email", "--show")
    assert '"would_hold"' in out and "ORDERS" not in out
    assert "the scheduled run books them" not in out
    assert ("auto-record can't book the 2026-11-09 alert's trades (the ledger changed since "
            "the alert, so auto-record can't tell which of its trades were made)") in out
    after = load_state()
    for key in ("needs_reconciliation", "pending_fills", "last_auto_record", "pending_email"):
        assert after.get(key) == before.get(key), key
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    svc.ledger.close()


def test_a_preview_while_a_close_is_missing_says_what_the_run_waits_for(outbox, monkeypatch):
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    _without_tuesdays_spy_close(monkeypatch, svc)
    svc.pos = 7
    preview = jobs.run_daily(svc, send=False, now=et("2026-11-11 16:38"))
    run = jobs.run_daily(svc, now=et("2026-11-11 16:40"))
    assert preview == {**run, "status": "awaiting_fills"}
    assert preview["waiting"] == "no final 2026-11-10 close yet for SPY"
    svc.ledger.close()


def test_a_preview_after_a_crash_sees_the_batch_the_run_recognizes_as_booked(
        outbox, monkeypatch):
    """A batch booked by a run that died before saving it: the run takes the
    booking as its own and books the batch queued behind it; a preview that
    took it for a fill entered by hand would say orders will be held."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    _queue_behind("2026-11-10")
    real_record, real_save = svc.ledger.record_trades, jobs.save_state

    def killed_after_commit(*a, **k):
        real_record(*a, **k)
        raise KeyboardInterrupt
    monkeypatch.setattr(svc.ledger, "record_trades", killed_after_commit)
    monkeypatch.setattr(jobs, "save_state", lambda state: None)
    svc.pos = 7
    with pytest.raises(KeyboardInterrupt):
        jobs.run_daily(svc, now=et("2026-11-11 16:40"))
    monkeypatch.setattr(svc.ledger, "record_trades", real_record)
    monkeypatch.setattr(jobs, "save_state", real_save)
    preview = jobs.run_daily(svc, send=False, now=et("2026-11-11 16:44"))
    assert preview["status"] == "awaiting_fills" and preview["alert_session"] == "2026-11-10"
    jobs.run_daily(svc, now=et("2026-11-11 16:45"))
    assert _auto_days(svc) == ["2026-11-10", "2026-11-11"]
    svc.ledger.close()


# ------------------------ check of the hold reminder and --show (ad50486)


NOTICE = "[PFM] Action needed: the 2026-11-09 alert's trades"
REMINDER = "[PFM] Waiting for you: orders on hold"


def _hourly(svc, outbox, start, end, before=lambda when: None):
    """The service's runs from ``start`` to ``end``, hourly as it retries,
    with each close coming in on time: [(run, email sent)]."""
    emails, when = [], et(start)
    while when < et(end):
        before(when)
        svc.pos = svc.mp.index.get_loc(pd.Timestamp(latest_completed_session(when)))
        sent = len(outbox)
        jobs.run_daily(svc, now=when)
        emails += [(when.strftime("%a %H:%M"), subject) for subject in outbox[sent:]]
        when += timedelta(hours=1)
    return emails


def test_a_hold_is_reminded_once_each_morning_weekends_too(outbox, monkeypatch):
    """P3: the reminder waited 20 hours from the last one, and "the next
    morning" lasts all weekend (Friday's close stays the latest): each came
    4 hours earlier than the one before — Sunday at 2:40 and 22:40, Monday
    none — not each morning, as promised. It follows the calendar: the first
    run from 6 am, once a day."""
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=0, sessions=15)   # Tue 16:40
    assert _hourly(svc, outbox, "2026-11-10 17:40", "2026-11-18 12:00") == [
        (f"{day} 06:40", REMINDER) for day in ("Wed", "Thu", "Fri", "Sat", "Sun", "Mon", "Tue",
                                               "Wed")]
    svc.ledger.close()


def test_a_notice_held_up_for_days_is_the_reminder_of_the_day_it_goes(outbox, monkeypatch):
    """SMTP down from the hold until Saturday morning: no reminder is tried
    while the notice waits in the queue (it expires once, and is queued
    again); it goes out on Saturday as that day's reminder, and Sunday and
    Monday are reminded as usual."""
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=10**6, sessions=15)   # Tue 16:40

    def smtp_back(when):
        if when == et("2026-11-14 09:40"):
            _failing_then(monkeypatch, outbox, fail_times=0)
    assert _hourly(svc, outbox, "2026-11-10 17:40", "2026-11-17 12:00", smtp_back) == [
        ("Sat 09:40", NOTICE), ("Sun 06:40", REMINDER), ("Mon 06:40", REMINDER),
        ("Tue 06:40", REMINDER)]
    svc.ledger.close()


@pytest.mark.parametrize("runs, back_at", [
    (["07:00", "08:00"], "07:00"),
    (["07:00", "08:00"], "08:00"),
    (["05:40", "06:20", "06:40"], "06:20"),     # a tick in back-off only retries the queue
], ids=["back by 7", "back by 8", "sent by a tick in back-off"])
def test_a_notice_going_out_from_the_queue_is_that_days_reminder(
        outbox, monkeypatch, runs, back_at):
    """P3: queued overnight, the hold's notice went out with the morning's
    first run — and the reminder right behind it; with SMTP still down at 7,
    the reminder took the notice's place in the retry queue and went out
    first. The notice is that day's reminder, and no reminder is tried while
    the notice waits in the queue: it would displace it."""
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=99)   # Tue 16:40: queued
    sent = len(outbox)
    for at in runs:
        if at == back_at:
            _failing_then(monkeypatch, outbox, fail_times=0)          # SMTP is back
        jobs.run_daily(svc, now=et(f"2026-11-11 {at}"))
        if at < back_at:
            assert load_state()["pending_email"]["kind"] == "reconcile"   # still the notice
    assert outbox[sent:] == [NOTICE]
    svc.pos = 7
    jobs.run_daily(svc, now=et("2026-11-12 06:40"))                   # the next morning
    assert outbox[sent + 1:] == [REMINDER]
    svc.ledger.close()


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
def test_daily_show_once_auto_record_is_off_doesnt_wait_for_it(outbox, monkeypatch, capsys, up):
    """P3: switched off while it waited for a missing close, auto-record was
    still said to settle the alert's fills first, though the next run drops
    its batches and sends orders. As on the Execution page, a waiting batch
    means nothing once auto-record is off: --show prints the latest signal,
    as in any back-off."""
    svc = _bull_then_bear_ledger()
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    pfm("2026-11-09 16:40", "daily")                                   # the alert
    _without_tuesdays_spy_close(monkeypatch, svc)
    svc.pos = 7
    assert '"awaiting_fills"' in pfm("2026-11-11 16:40", "daily")
    svc.ledger.set_setting("auto_record_fills", "0")                   # unticked on the page
    out = pfm("2026-11-11 17:00", "daily", "--show")
    assert '"backoff"' in out and "auto-record settles" not in out
    assert "Rebalance" in out                                          # the latest signal
    assert jobs.run_daily(svc, now=et("2026-11-11 17:45"))["status"] == "processed"
    svc.ledger.close()


# ------------------------- check of the reminder clock and --show (2001823)


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
@pytest.mark.parametrize("change", ["record as executed", "sync after the close",
                                    "unrelated fill"])
def test_daily_show_in_back_off_decides_a_waiting_batch_again(
        outbox, monkeypatch, capsys, change, up):
    """P3: in back-off, --show repeated the last run's "auto-record settles
    the alert's fills first" after you recorded them or synced after their
    close (the next run stands down and sends orders), or entered another
    fill (it holds orders). The waiting batch is decided again, as the run
    will decide it."""
    svc = _bull_then_bear_ledger()
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    pfm("2026-11-09 16:40", "daily")                                   # the alert
    _without_tuesdays_spy_close(monkeypatch, svc)
    svc.pos = 7
    assert '"awaiting_fills"' in pfm("2026-11-11 16:40", "daily")
    if change == "record as executed":
        _record_as_executed(svc, "2026-11-09", BY_HAND)
    elif change == "sync after the close":
        svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-11", cash=500.0,
                                  at=et("2026-11-11 16:50"))
    else:
        svc.ledger.record_trades([("AAPL", "buy", 1, 200.0, "2026-11-11")])
    out = pfm("2026-11-11 17:00", "daily", "--show")
    assert '"backoff"' in out and "auto-record settles" not in out
    run = jobs.run_daily(svc, now=et("2026-11-11 17:45"))["status"]
    if change == "unrelated fill":
        assert "the scheduled run will hold new orders until you settle them" in out
        assert "ORDERS" not in out and run == "awaiting_reconciliation"
    else:
        assert "Rebalance" in out and run == "processed"               # the latest signal
    svc.ledger.close()


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
@pytest.mark.parametrize("change", ["auto-record off", "fills recorded by hand",
                                    "sync after the close"])
def test_the_wait_for_auto_record_is_no_error_once_nothing_waits_for_it(
        outbox, monkeypatch, capsys, change, up):
    """P3: once the wait was reported (the next morning), switching
    auto-record off — or recording the alert's fills, or syncing after their
    close — left `pfm status` and the page saying "auto-record failed: the
    decision waits for auto-record ... retrying automatically" until a run
    got that far, up to an hour, though --show and that run no longer wait.
    Ticked on again, it waits."""
    from asgi import ASGIClient

    from app import main
    svc = _bull_then_bear_ledger()
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    pfm("2026-11-09 16:40", "daily")
    _without_tuesdays_spy_close(monkeypatch, svc)
    svc.pos = 7
    pfm("2026-11-11 16:40", "daily")
    assert '"awaiting_fills"' in pfm("2026-11-12 07:00", "daily")        # the next morning
    assert outbox[-1] == "[PFM] Problem: auto-record failed"
    assert ("LAST ERROR       2026-11-12T07:00:00-05:00 auto-record: RuntimeError: the "
            "decision waits for auto-record") in pfm("2026-11-12 07:05", "status")
    if change == "auto-record off":
        svc.ledger.set_setting("auto_record_fills", "0")               # unticked on the page
    elif change == "fills recorded by hand":
        _record_as_executed(svc, "2026-11-09", BY_HAND)
    else:
        svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-12", cash=500.0,
                                  at=et("2026-11-12 07:08"))
    assert "LAST ERROR" not in pfm("2026-11-12 07:10", "status")
    assert ASGIClient(main.app).get("/api/alerts/status").json()["last_error"] is None
    if change == "auto-record off":
        svc.ledger.set_setting("auto_record_fills", "1")               # ticked on again
        assert "LAST ERROR" in pfm("2026-11-12 07:15", "status")
        assert ASGIClient(main.app).get("/api/alerts/status").json()["last_error"]
    svc.ledger.close()


def test_a_failure_is_reported_once_each_day_not_every_20_hours(outbox, monkeypatch):
    """P3: failure reports waited 20 hours from the last one, so a refit
    failing on every catch-up tick was reported at drifting night hours —
    Sunday 4:20, Monday 0:40 and 21:00, two on one date — not once a day as
    promised. The first goes at once; then once a day, from the first run
    after 6 am."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    monkeypatch.setattr(jobs, "weekly_refit", lambda services, refit_all=False: ["XYZ"])
    reports, when = [], et("2026-11-14 08:00")
    while when < et("2026-11-17 12:00"):
        sent = len(outbox)
        jobs.run_weekly_refit(svc, now=when)                           # each catch-up tick
        reports += [when.strftime("%a %H:%M") for _ in outbox[sent:]]
        when += timedelta(minutes=jobs.CATCH_UP_MINUTES)
    assert reports == ["Sat 08:00", "Sun 06:00", "Mon 06:00", "Tue 06:00"]


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
@pytest.mark.parametrize("queued", ["notice", "reminder"])
def test_a_settled_holds_queued_email_isnt_said_to_be_retried(
        outbox, monkeypatch, capsys, queued, up):
    """P3: settled while its notice or reminder waited in the retry queue,
    the hold left `pfm status` and the page at once, but its email was still
    "(retrying)" — the next run drops it unsent."""
    from asgi import ASGIClient

    from app import main
    if queued == "notice":
        svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=1)    # Tue 16:40
        at = "2026-11-10 16:50"
    else:
        svc = _held_since_monday(monkeypatch)
        _failing_then(monkeypatch, outbox, fail_times=1)
        jobs.run_daily(svc, now=et("2026-11-17 06:40"))
        at = "2026-11-17 07:00"
    subject = load_state()["pending_email"]["subject"]
    assert subject == (NOTICE if queued == "notice" else REMINDER)
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    assert f"pending email    {subject} (retrying)" in pfm(at, "status")
    assert _settled_by_hand(svc, monkeypatch, 500.0).status_code == 200
    out = pfm(at, "status")
    assert "pending email" not in out and "WAITING FOR YOU" not in out
    assert ASGIClient(main.app).get("/api/alerts/status").json()["pending_email"] is False
    svc.ledger.close()


@pytest.mark.parametrize("back_at", ["16:20", "20:00"])
@pytest.mark.parametrize("refit", ["fails", "works"])
def test_a_failure_report_never_takes_a_holds_place_in_the_retry_queue(
        outbox, monkeypatch, refit, back_at):
    """P3: with SMTP down, a refit failing on every tick took the queued hold
    reminder's place in the retry slot (the same priority); after the 16:35
    run, when no new reminder is tried that day, it kept it — SMTP back that
    evening, the report went out twice and that day's reminder never. A
    failure report doesn't displace a hold's notice or reminder: its clock
    isn't started, so the next failure tries it again."""
    svc = _held_since_monday(monkeypatch)                              # its notice went out
    failed = ["XYZ"] if refit == "fails" else []
    monkeypatch.setattr(jobs, "weekly_refit", lambda services, refit_all=False: failed)
    _failing_then(monkeypatch, outbox, fail_times=10**6)               # SMTP down from 05:00
    ticks = [et("2026-11-17 05:00") + timedelta(minutes=20 * k) for k in range(48)]  # to 20:40
    emails = []
    for when in sorted(ticks + [et("2026-11-17 16:35")]):              # and the 16:35 cron run
        if when == et(f"2026-11-17 {back_at}"):
            _failing_then(monkeypatch, outbox, fail_times=0)           # SMTP is back
        svc.pos = svc.mp.index.get_loc(pd.Timestamp(latest_completed_session(when)))
        sent = len(outbox)
        if when in ticks:
            jobs.run_weekly_refit(svc, now=when)                       # a tick refits first
        jobs.run_daily(svc, now=when)
        emails += [(when.strftime("%H:%M"), subject) for subject in outbox[sent:]]
    report = [(back_at, "[PFM] Problem: model refit failed")] if refit == "fails" else []
    assert emails == report + [(back_at, REMINDER)]
    svc.ledger.close()


def test_a_failure_report_queued_then_sent_afresh_goes_out_once(outbox, monkeypatch):
    """P3: SMTP down for a catch-up tick queued the failing refit's report;
    back for the next tick, the refit sent a fresh one and the daily run then
    flushed the queued copy — the same report twice in a minute. One that
    goes out drops a queued report on the same once-a-day clock."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=4)              # Fri 11-06
    jobs.run_daily(svc, now=et("2026-11-06 16:40"))
    sent = len(outbox)
    monkeypatch.setattr(jobs, "weekly_refit", lambda services, refit_all=False: ["XYZ"])
    _failing_then(monkeypatch, outbox, fail_times=2)                    # down for the 08:00 tick
    for at in ("08:00", "08:20"):                                       # refit first, then the run
        jobs.run_weekly_refit(svc, now=et(f"2026-11-07 {at}"))
        jobs.run_daily(svc, now=et(f"2026-11-07 {at}"))
    assert outbox[sent:] == ["[PFM] Problem: model refit failed"]
    assert "pending_email" not in load_state()


# --------------- check of the live status view and the failure clock (ea08d96)


def _waiting_and_reported(monkeypatch, capsys, up=True):
    """The 2026-11-09 alert's batch waits for Tuesday's missing SPY close, and
    the next morning's run reports it: "auto-record failed"."""
    svc = _bull_then_bear_ledger()
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    pfm("2026-11-09 16:40", "daily")                                   # the alert
    _without_tuesdays_spy_close(monkeypatch, svc)
    svc.pos = 7
    pfm("2026-11-11 16:40", "daily")
    assert '"awaiting_fills"' in pfm("2026-11-12 07:00", "daily")      # the next morning
    return svc, pfm


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
@pytest.mark.parametrize("cache", ["deleted", "unreadable", "empty"])
def test_the_status_view_answers_while_the_price_cache_cant_be_read(
        outbox, monkeypatch, capsys, tmp_path, cache, up):
    """P2: deciding a waiting batch again (ea08d96), the status view read the
    price cache — and deleted, as the stuck-prices note tells you to, or
    unreadable until the next refresh rebuilds it, the page's status call
    failed (its whole Alerts section vanished), and `pfm status` and `pfm
    daily --show` crashed. Without closes to decide on, they say what the
    last run left. P3s (854f0ad): a cache rebuilt while no provider answered
    holds no closes, and was decided on — every leg "missing" (past
    auto-record's patience, --show predicted a hold the run doesn't place);
    and `pfm status` printed the fallback's traceback."""
    import logging
    import types

    from asgi import ASGIClient

    import app.services as services_mod
    from app import cli, main
    from core.data import prices
    svc, pfm = _waiting_and_reported(monkeypatch, capsys, up)
    path = tmp_path / "prices.parquet"
    if cache == "unreadable":
        path.write_bytes(b"PAR1 cut short")
    elif cache == "empty":                     # deleted, then rebuilt while offline
        monkeypatch.setattr(prices.yf, "download", lambda *a, **k: pd.DataFrame())
        prices.update_price_cache(["SPY", "TLT"], path)
    monkeypatch.setattr(services_mod, "PRICES_PATH", path)             # the app's own read
    monkeypatch.setattr(svc, "_cached", lambda key, compute: compute(), raising=False)
    monkeypatch.setattr(svc, "close_prices",
                        types.MethodType(services_mod.Services.close_prices, svc))
    if cache == "empty":
        assert svc.close_prices().empty
    else:
        with pytest.raises((OSError, ValueError)):
            svc.close_prices()
    res = ASGIClient(main.app).get("/api/alerts/status")
    assert res.status_code == 200, res.text
    assert res.json()["held_back"]["alert_session"] == "2026-11-09"
    assert res.json()["held_back"]["waiting"] == "no final 2026-11-10 close yet for SPY"
    assert ("LAST ERROR       2026-11-12T07:00:00-05:00 auto-record: RuntimeError: the "
            "decision waits for auto-record") in pfm("2026-11-12 07:20", "status")
    root = logging.getLogger()      # a fresh `pfm` sets no handler: Python's last resort
    handlers = root.handlers[:]
    root.handlers.clear()
    try:
        cli.main(["status"])
    finally:
        root.handlers[:] = handlers
    assert "Traceback" not in capsys.readouterr().err
    out = pfm("2026-11-12 07:20", "daily", "--show")                   # in back-off
    assert '"backoff"' in out and "ORDERS" not in out
    assert ("No orders yet: auto-record settles the 2026-11-09 alert's fills first "
            "(no final 2026-11-10 close yet for SPY)") in out
    svc.ledger.close()


def _prices_unreadable(monkeypatch, svc, tmp_path, cache):
    """The app's own reads (FakeServices' ignore the cache) of a price cache
    deleted, unreadable, or rebuilt while no provider answered."""
    import types

    import app.services as services_mod
    from core.data import prices
    path = tmp_path / "prices.parquet"
    if cache == "unreadable":
        path.write_bytes(b"PAR1 cut short")
    elif cache == "empty":
        monkeypatch.setattr(prices.yf, "download", lambda *a, **k: pd.DataFrame())
        prices.update_price_cache(["SPY", "TLT"], path)
    monkeypatch.setattr(services_mod, "PRICES_PATH", path)
    monkeypatch.setattr(svc, "_cached", lambda key, compute: compute(), raising=False)
    for name in ("close_prices", "returns", "latest_session"):
        monkeypatch.setattr(svc, name, types.MethodType(getattr(services_mod.Services, name), svc),
                            raising=False)


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
@pytest.mark.parametrize("cache", ["deleted", "unreadable", "empty"])
def test_a_hold_is_said_without_a_readable_price_cache(
        outbox, monkeypatch, capsys, tmp_path, cache, up):
    """Check of the fix (P3): the status view read the price cache's newest
    close before it looked at holds, which need no prices — deleted (as the
    stuck-prices note says to), unreadable, or rebuilt empty, it said
    nothing held orders back, and `pfm daily --show` in back-off printed
    the held alert's orders. Holds come first; with a batch waiting too,
    the hold is what's said, as the run says it."""
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=0)      # held at Tue 16:40
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    _prices_unreadable(monkeypatch, svc, tmp_path, cache)
    held = jobs.held_back(svc, load_state(), now=et("2026-11-10 17:00"))
    assert (held["status"], held["alerts"]) == ("awaiting_reconciliation", ["2026-11-09"])
    out = pfm("2026-11-10 17:00", "daily", "--show")                   # in back-off
    assert '"backoff"' in out and SETTLE in out and "ORDERS" not in out
    svc.ledger.close()


@pytest.mark.parametrize("cache", ["deleted", "unreadable", "empty"])
def test_a_hold_outranks_a_waiting_batch_without_a_readable_price_cache(
        outbox, monkeypatch, capsys, tmp_path, cache):
    svc, _ = _waiting_and_reported(monkeypatch, capsys, up=False)
    st = load_state()
    st["needs_reconciliation"] = {"holds": [{"id": "h-older", "alert_session": "2026-11-02",
                                             "confirmations": 0, "notified": True}]}
    state_mod.save_state(st)
    _prices_unreadable(monkeypatch, svc, tmp_path, cache)
    held = jobs.held_back(svc, load_state(), now=et("2026-11-12 07:20"))
    assert (held["status"], held["alerts"]) == ("awaiting_reconciliation", ["2026-11-02"])
    svc.ledger.close()


@pytest.mark.parametrize("job, reported", [
    ("daily run asleep mid-job", [("Tue 07:00", "[PFM] Problem: daily update failed")]),
    ("refit past midnight", [("Tue 06:00", "[PFM] Problem: model refit failed")]),
    ("first refit past midnight", [("Tue 00:10", "[PFM] Problem: model refit failed")]),
])
def test_a_failure_found_after_midnight_is_that_days_report(outbox, monkeypatch, job, reported):
    """P3: a failure was judged, and booked on the once-a-day clock, at its
    job's start: one that started Monday evening and failed after midnight —
    the Mac asleep mid-job, or a long refit — was reported on Tuesday but
    booked on Monday, so the first attempt after 6 am reported it again. A
    failure now counts when it is found: one report on Tuesday, at once if
    it's the first ever, else from 6 am."""
    wall, first, emails = {"t": 0.0}, [], []
    monkeypatch.setattr(jobs, "_wall_seconds", lambda: wall["t"])
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)             # through Mon 11-09
    known = {} if job.startswith("first") else {
        "last_error_email_at": "2026-10-20T07:00:00-04:00"}            # an old problem's report

    def run(job_fn, when, **kw):           # each email, with the time it went out
        start, before = wall["t"], len(outbox)
        job_fn(svc, now=when, **kw)
        went = when + timedelta(seconds=wall["t"] - start)
        emails.extend((went.strftime("%a %H:%M"), subject) for subject in outbox[before:])

    def asleep(seconds):                   # only the first call takes this long
        if not first:
            first.append(True)
            wall["t"] += seconds

    if job == "daily run asleep mid-job":
        state_mod.save_state({"last_processed_session": "2026-11-06",
                              "last_refit_at": "2026-11-07T08:00:00-05:00",
                              "model_settings": jobs.model_settings_key(svc.cfg), **known})

        def refresh():                     # the lid closes mid-download; awake, it fails
            asleep((et("2026-11-10 07:00") - et("2026-11-09 22:50")).total_seconds())
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(svc, "refresh_prices", refresh)
        run(jobs.run_daily, et("2026-11-09 22:50"))
        when = et("2026-11-10 07:20")
    else:
        svc.ready = False                  # a series that won't fit: each tick refits
        state_mod.save_state({"last_processed_session": "2026-11-09", **known})

        def refit(services, refit_all=False):
            asleep(40 * 60)                # every vintage: 40 minutes
            return ["XYZ"]
        monkeypatch.setattr(jobs, "weekly_refit", refit)
        if job == "refit past midnight":
            run(jobs.run_weekly_refit, et("2026-11-09 23:40"), force=True)   # pfm refit
        else:
            run(jobs.run_weekly_refit, et("2026-11-09 23:30"))       # a new install's first
        when = et("2026-11-10 00:40")
    while when <= et("2026-11-10 09:00"):                              # the catch-up's ticks
        run(jobs.run_weekly_refit, when)
        run(jobs.run_daily, when)
        when += timedelta(minutes=jobs.CATCH_UP_MINUTES)
    assert emails == reported


def _page_lines(status):
    """The auto-record lines the Execution page shows: a batch still waiting
    means nothing with auto-record off (Execution.jsx)."""
    return [r for r in status["auto_record_log"]
            if status["auto_record_fills"] or not r.get("waiting")]


@pytest.mark.parametrize("change", ["record as executed", "sync after the close",
                                    "auto-record off", "none"])
def test_the_page_stops_saying_auto_record_waits_once_nothing_waits_for_it(
        outbox, monkeypatch, capsys, change):
    """P3: with the alert's fills recorded by hand, or synced after their
    close, the page kept saying "Auto-record is waiting to book the
    2026-11-09 alert's fills" — up to an hour, until a run got that far —
    though the next run stands down for them and sends orders. The page's
    log is the last pass's as it stands now (switched off, the page already
    hid the line; ticked on again, it is back)."""
    from asgi import ASGIClient

    from app import main
    svc, _ = _waiting_and_reported(monkeypatch, capsys)
    waits = [("2026-11-09", "no final 2026-11-10 close yet for SPY")]

    def waiting():
        status = ASGIClient(main.app).get("/api/alerts/status").json()
        return [(r["alert_session"], r["waiting"]) for r in _page_lines(status)
                if r.get("waiting")]
    assert waiting() == waits
    if change == "record as executed":
        _record_as_executed(svc, "2026-11-09", BY_HAND)
    elif change == "sync after the close":
        svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-12", cash=500.0,
                                  at=et("2026-11-12 07:05"))
    elif change == "auto-record off":
        svc.ledger.set_setting("auto_record_fills", "0")               # unticked on the page
    assert waiting() == (waits if change == "none" else [])
    if change == "auto-record off":
        svc.ledger.set_setting("auto_record_fills", "1")               # ticked on again
        assert waiting() == waits
    svc.ledger.close()


@pytest.mark.parametrize("change", ["a buy recorded beyond the cash",
                                    "a fill entered otherwise"])
def test_the_page_says_the_next_run_holds_once_auto_record_cant_book_them(
        outbox, monkeypatch, capsys, change):
    """Check of the fix (P3): the alert's SPY buy recorded as executed
    beyond the cash ($690 owed, its sale not recorded), or a fill entered
    otherwise, while its batch waited for a close: the page kept saying
    "Auto-record is waiting to book the 2026-11-09 alert's fills", though
    the next run holds new orders. Its line says that run's verdict now
    (held_back), as `pfm daily --show` does."""
    from asgi import ASGIClient

    from app import main
    svc, _ = _waiting_and_reported(monkeypatch, capsys)
    client = ASGIClient(main.app)
    if change == "a buy recorded beyond the cash":
        assert _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)]).status_code == 200
        assert svc.ledger.cash_owed == pytest.approx(690.0)
        reason = jobs._recorded_short(690.0)
    else:
        assert _entered_on_the_portfolio_page(client, "AAPL", "buy", 1, 200.0).status_code == 200
        reason = jobs._UNKNOWN
    status = client.get("/api/alerts/status").json()
    assert [(r["alert_session"], r.get("waiting"), r.get("will_hold"))
            for r in _page_lines(status)] == [("2026-11-09", None, reason)]
    assert status["held_back"]["status"] == "would_hold"
    svc.pos = 8
    assert jobs.run_daily(svc, now=et("2026-11-12 16:40"))["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == reason
    svc.ledger.close()


@pytest.mark.parametrize("auto", [True, False], ids=["auto-record on", "off"])
def test_orders_a_sync_after_their_close_accounts_for_arent_offered(outbox, monkeypatch, auto):
    """Check of the fix (P3, there before this round): Monday's alert, not
    traded, and a sync after Tuesday's close, as the README says to — it
    adjusted nothing, so nothing looked recorded: the Execution page said
    auto-record will book the orders (the run stands down for that sync,
    booking nothing), and with auto-record off, or once the run had stood
    down, pre-selected them, one click from recording trades the sync says
    weren't made. It says the sync accounts for them now, pre-selecting
    nothing. A sync before that close still leaves them to auto-record."""
    svc = _real_ledger_services(auto=auto)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # emailed, armed
    client = _client(monkeypatch, svc)

    def offered():
        alert = client.get("/api/signals/latest").json()["alert"]
        return alert["session"], alert["recorded"], alert["auto_record"], alert["synced_after"]
    assert offered() == ("2026-11-09", False, auto, False)
    assert svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-09", cash=500.0,
                                     at=et("2026-11-09 18:00")) == []   # before: says nothing
    assert offered() == ("2026-11-09", False, auto, False)
    assert svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-10", cash=500.0,
                                     at=et("2026-11-10 16:20")) == []
    assert offered() == ("2026-11-09", False, False, True)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    if auto:
        assert load_state()["last_auto_record"]["skipped"] == "your brokerage sync replaced them"
    assert _auto_days(svc) == []
    assert offered() == ("2026-11-09", False, False, True)            # after the run too
    svc.ledger.close()


def test_a_waiting_batch_a_sync_after_its_close_accounts_for_isnt_offered(
        outbox, monkeypatch, capsys):
    """...and the batch a run left waiting for Tuesday's missing close: a
    sync Thursday morning that adjusted nothing — the run stands down for
    it, so the page doesn't say auto-record will book its orders."""
    svc, _ = _waiting_and_reported(monkeypatch, capsys)
    client = _client(monkeypatch, svc)
    assert svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-12", cash=500.0,
                                     at=et("2026-11-12 07:05")) == []
    alert = client.get("/api/signals/latest").json()["alert"]
    assert (alert["session"], alert["auto_record"], alert["synced_after"]) == (
        "2026-11-09", False, True)
    svc.pos = 8
    assert jobs.run_daily(svc, now=et("2026-11-12 16:40"))["status"] == "processed"
    assert _auto_days(svc) == []
    svc.ledger.close()


def test_the_page_says_what_the_next_run_does_at_auto_records_patience_limit(
        outbox, monkeypatch):
    """Check of the fix (P3): the 2026-11-09 batch has waited since
    Wednesday for Tuesday's SPY close, which never comes. Monday 11-16, the
    16:35 run finds Monday's close not final yet: it still waits, its
    patience counted on its own session (Friday's, the newest final close).
    The status view counted it on the calendar's (Monday's), so the page
    said the next run holds — while the run went on waiting, and the orders
    section, from the same page load, said auto-record will book them. The
    view decides on the run's own session; once that run will hold, the
    orders aren't said to be auto-record's either."""
    svc = _alert_then_no_tuesday_close(monkeypatch)
    real_now = jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or et("2026-11-16 16:50")))
    assert jobs.run_daily(svc, now=et("2026-11-16 16:35"))["status"] == "no_new_bar"
    client = _client(monkeypatch, svc)

    def shown():
        status = client.get("/api/alerts/status").json()
        alert = client.get("/api/signals/latest").json()["alert"]
        return ([(r["alert_session"], r.get("waiting"), r.get("will_hold"))
                 for r in _page_lines(status)], status["held_back"]["status"],
                alert["auto_record"])
    assert shown() == ([("2026-11-09", "no final 2026-11-10 close yet for SPY", None)],
                       "awaiting_fills", True)
    assert jobs.run_daily(svc, now=et("2026-11-16 17:40"))["status"] == "no_new_bar"
    assert "needs_reconciliation" not in load_state()                 # still waiting
    svc.pos = 10                                                       # Monday's close lands
    assert shown() == ([("2026-11-09", None, "no final 2026-11-10 close for SPY")],
                       "would_hold", False)
    assert jobs.run_daily(svc, now=et("2026-11-16 18:45"))["status"] == "awaiting_reconciliation"
    svc.ledger.close()


# ---------------- check of the status view and the failure clock (854f0ad)


@pytest.mark.parametrize("change", ["fall back", "spring forward"])
def test_a_job_asleep_across_a_dst_change_keeps_the_true_time(outbox, monkeypatch, change):
    """P3: the job clock added the time a job took to New York's wall clock,
    so asleep across a DST change it was an hour off — and since 854f0ad
    failures are judged on it: after the fall-back a refit failure found at
    5:45 counted as 6:45 (a report before 6 am, its time an hour late);
    after spring-forward one found at 0:45 Monday counted as Sunday 23:45,
    and 6 am brought a second report. Time is counted on the instant."""
    wall, sent = {"t": 0.0}, []            # epoch seconds: what time.time() would say
    monkeypatch.setattr(jobs, "_wall_seconds", lambda: wall["t"])
    monkeypatch.setattr(notify, "send_email", lambda subject, text, html=None, **kw: sent.append(
        (datetime.fromtimestamp(wall["t"], ET).isoformat(), subject)))
    repeated = datetime(2026, 11, 1, 1, 30, tzinfo=ET, fold=1)        # 1:30 EST, the second
    wall["t"] = repeated.timestamp()
    assert jobs._job_clock(repeated)().isoformat() == "2026-11-01T01:30:00-05:00"  # not EDT
    start, wake, tick = {
        "fall back": ("2026-10-31 23:20", "2026-11-01 05:45", "2026-11-01 06:05"),
        "spring forward": ("2027-03-13 23:20", "2027-03-15 00:45", "2027-03-15 06:05"),
    }[change]
    state_mod.save_state({"last_error_email_at":                       # reported that morning
                          (et(start) - timedelta(hours=16, minutes=10)).isoformat()})
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.ready = False                      # a series that won't fit: each tick refits
    asleep = []

    def refit(services, refit_all=False):
        if not asleep:                     # the lid closes mid-refit
            asleep.append(True)
            wall["t"] = et(wake).timestamp()
        return ["XYZ"]
    monkeypatch.setattr(jobs, "weekly_refit", refit)
    wall["t"] = et(start).timestamp()
    jobs.run_weekly_refit(svc, now=et(start))
    assert sent == []                                                 # found before 6 am
    assert load_state()["last_error"]["at"] == et(wake).isoformat()
    wall["t"] = et(tick).timestamp()
    jobs.run_weekly_refit(svc, now=et(tick))
    assert sent == [(et(tick).isoformat(), "[PFM] Problem: model refit failed")]


# ------------------------ check of the job clock and the empty cache (6c2cec8)


def test_an_alert_for_an_early_close_says_when_the_market_closes(outbox, monkeypatch):
    """P2: Wednesday 11-25's alert is for Friday 11-27, a 1 pm close — but it
    said to trade "between 10:00 and 15:30 ET": followed, the orders met a
    closed market (and, with auto-record on, were booked at that day's
    closes all the same). Its window ends at 12:30 and it says the market
    closes at 13:00, in a retry that goes out on the day too (until 12:30:
    the window's end is its deadline)."""
    monkeypatch.setattr(jobs, "_wall_seconds", lambda: 0.0)
    calls, mails = [], []

    def send(subject, text, html=None, **kw):
        calls.append(subject)
        if len(calls) == 1:                                            # Wednesday: SMTP down
            raise OSError("smtp down")
        mails.append((subject, text, html))
    monkeypatch.setattr(notify, "send_email", send)
    svc = FakeServices(regime_path(["bull"] * 10, start="2026-11-16"), upto=7)   # Wed 11-25
    assert jobs.run_daily(svc, now=et("2026-11-25 16:40"))["kind"] == "rebalance"
    assert load_state()["pending_email"]["deadline"] == "2026-11-27T12:30:00-05:00"
    jobs.run_daily(svc, now=et("2026-11-27 12:15"))                    # in time: it goes
    (subject, text, html), = mails
    assert subject.startswith("[PFM] Rebalance: 2 trades for Fri Nov 27")
    assert load_state()["last_email"]["at"] == "2026-11-27T12:15:00-05:00"
    close = "(Fri Nov 27 is an early close: the market closes at 13:00 ET)"
    assert f"Timing: between 10:00 and 12:30 ET {close}." in text
    assert f"Trade between 10:00 and 12:30 ET {close}." in html
    assert "15:30" not in text + html


def test_a_report_built_on_waking_says_it_was_computed_then(outbox, monkeypatch):
    """P3: a report's "computed" time (generated_at, the Execution page's
    "computed …") was its job's start: with the Mac asleep mid-download from
    Monday's 16:35 run to Tuesday 7:00, the report was built — and emailed —
    on Tuesday, but the page said it was computed on Monday, beside the
    alert's Tuesday send time. It is when the report is built; the run still
    counts for the session it started for."""
    wall = {"t": et("2026-11-09 16:35").timestamp()}
    monkeypatch.setattr(jobs, "_wall_seconds", lambda: wall["t"])
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)             # through Mon 11-09
    refresh = svc.refresh_prices

    def asleep():                       # the lid closes mid-download; it ends on wake
        wall["t"] = et("2026-11-10 07:00").timestamp()
        refresh()
    monkeypatch.setattr(svc, "refresh_prices", asleep)
    res = jobs.run_daily(svc, now=et("2026-11-09 16:35"))
    assert res["status"] == "processed" and res["session"] == "2026-11-09"
    st, woke = load_state(), "2026-11-10T07:00:00-05:00"
    assert st["last_report"]["generated_at"] == woke == st["last_email"]["at"]
    assert st["last_alert"]["report"]["generated_at"] == woke


def _restarted_service(monkeypatch, tmp_path, cache):
    """The app's own Services, freshly started (a login, a reboot, `pfm
    service restart` — or a page action that clears its memo), over a price
    cache that's deleted (as a refused history's note says, to download
    every series afresh), unreadable, or empty (rebuilt while no provider
    answered). The provider serves closes through Tue 2026-11-10 while
    ``online``. The models are fitted (vintages are the refit's business):
    reading them reads the cache. Returns the service, the provider, and a
    setter for the jobs' clock."""
    import app.services as services_mod
    from core.data import prices
    path = tmp_path / "prices.parquet"
    for name, value in (("PRICES_PATH", path), ("LEDGER_PATH", tmp_path / "ledger.sqlite"),
                        ("MODELS_DIR", tmp_path / "models")):
        monkeypatch.setattr(services_mod, name, value)
    monkeypatch.setattr(services_mod, "load_universe_seed",
                        lambda: [{"symbol": "AAA", "category": "broad_equity"}])
    monkeypatch.setattr(services_mod.Services, "_stitched",
                        lambda self, name, series, fit_missing=False: series.to_frame("bear"))
    days = pd.bdate_range("2026-09-01", "2026-11-10")
    provider = {"online": True, "asked": []}

    def fetch_history(symbols, start=None):
        provider["asked"].append(sorted(symbols))
        rows = [{"date": d, "symbol": s, "open": 1.0, "high": 1.0, "low": 1.0,
                 "close": 100.0 + i, "volume": 1e6}
                for s in symbols for i, d in enumerate(days)] if provider["online"] else []
        return pd.DataFrame(rows, columns=["date", "symbol", *prices.FIELDS])
    monkeypatch.setattr(prices, "fetch_history", fetch_history)
    if cache == "unreadable":
        path.write_bytes(b"PAR1 cut short")
    elif cache == "empty":
        provider["online"] = False
        prices.update_price_cache(["SPY"], path)
        provider.update(online=True, asked=[])
    clock, real_now = {}, jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or clock["t"]))
    svc = services_mod.Services()
    if cache == "deleted, service running":      # its closes are in memory
        svc.refresh_prices()
        assert svc.models_ready()
        path.unlink()
        provider["asked"] = []
    state_mod.save_state({"last_processed_session": "2026-11-10",     # Tuesday's report went out
                          "last_refit_at": "2026-11-07T08:00:00-05:00",   # Saturday's refit
                          "model_settings": jobs.model_settings_key(svc.cfg)})
    return svc, provider, lambda when: clock.update(t=et(when))


@pytest.mark.parametrize("cache", ["deleted", "deleted, service running", "unreadable",
                                   "empty"])
def test_a_price_cache_deleted_as_told_is_downloaded_by_the_next_tick(
        outbox, monkeypatch, tmp_path, cache):
    """P3: a refused history's note says to delete data/prices.parquet to
    download every series afresh. After a restart (or a page action that
    clears the service's memo) each catch-up tick ran the refit's due-check
    first, which read the missing cache: "model refit failed" — a report at
    once (then every morning), LAST ERROR on the page and in `pfm status`,
    and a traceback each tick. The daily run, up to date, never refreshed:
    nothing rebuilt the cache until the next session's run. The due-check
    downloads a cache it can't read first (the refit's own first step), and
    keeps the weekly schedule — deleted while the service holds the closes
    in memory too: nothing failed, but nothing downloaded it until then."""
    svc, provider, at = _restarted_service(monkeypatch, tmp_path, cache)
    at("2026-11-10 21:00")
    jobs.catch_up(svc)
    assert len(provider["asked"]) == 1                                 # every series, afresh
    assert not svc.close_prices().empty
    st = load_state()
    assert outbox == [] and "last_error" not in st
    assert st["last_refit_at"] == "2026-11-07T08:00:00-05:00"          # no weekday refit
    at("2026-11-10 21:20")
    jobs.catch_up(svc)
    assert len(provider["asked"]) == 1                                 # nothing more to fetch
    svc.ledger.close()


def test_a_deleted_price_cache_that_cant_be_downloaded_says_so(outbox, monkeypatch, tmp_path):
    """Offline, that download rebuilds nothing: the refit fails saying so
    (reported like any failure: the first at once), and the next tick tries
    again."""
    svc, provider, at = _restarted_service(monkeypatch, tmp_path, "deleted")
    provider["online"] = False
    at("2026-11-10 21:00")
    jobs.catch_up(svc)
    assert load_state()["last_error"] == {
        "at": "2026-11-10T21:00:00-05:00", "what": "model refit",
        "error": "RuntimeError: price cache has no market data after refresh"}
    assert outbox == ["[PFM] Problem: model refit failed"]
    provider["online"] = True
    at("2026-11-10 21:20")
    jobs.catch_up(svc)
    assert len(provider["asked"]) == 2 and not svc.close_prices().empty
    assert outbox == ["[PFM] Problem: model refit failed"]
    svc.ledger.close()


# ------------------------- check of the early-close window and cache (ca33471)


@pytest.mark.parametrize("path", ["first refit", "changed model settings", "pfm refit"])
def test_a_refit_offline_without_a_price_cache_says_so(outbox, monkeypatch, tmp_path, path):
    """P3: a refit that skips the due-check — the first one, one after the
    model settings changed, or `pfm refit` — over a price cache deleted while
    no provider answers failed on "KeyError: '^GSPC'" (the problem email,
    LAST ERROR, what `pfm refit` printed), where the due-check and the daily
    run say what's wrong."""
    svc, provider, at = _restarted_service(monkeypatch, tmp_path, "deleted")
    provider["online"] = False
    state = load_state()
    if path == "first refit":
        state.pop("last_refit_at")
    elif path == "changed model settings":
        state["model_settings"] = "an older model's settings"
    state_mod.save_state(state)
    at("2026-11-10 21:00")
    error = "price cache has no market data after refresh"
    assert jobs.run_weekly_refit(svc, force=path == "pfm refit") == {
        "status": "error", "error": error}
    assert load_state()["last_error"] == {
        "at": "2026-11-10T21:00:00-05:00", "what": "model refit",
        "error": f"RuntimeError: {error}"}
    assert outbox == ["[PFM] Problem: model refit failed"]
    svc.ledger.close()


# ------------------------------------------------- review 6183704961 (c301356)


def _client(monkeypatch, svc):
    """The app's API over ``svc``, as the dashboard calls it."""
    from asgi import ASGIClient

    from app import main
    monkeypatch.setattr(main, "services", svc)
    return ASGIClient(main.app)


def _record_from_the_page(client, rows, **how):
    """Record as executed as the Execution page sends it: the last alert's
    orders ticked, against the ledger version and cash revision the page
    loaded. ``how``: cash=<your brokerage's, now> (asked for once your cash
    was set after the alert), or adjust_cash=False (shares only)."""
    page = client.get("/api/signals/latest").json()
    return client.post("/api/trades/executed", json={
        "trades": [{"symbol": s, "side": side, "quantity": q, "price": p}
                   for s, side, q, p in rows],
        "executed_at": page["alert"]["execution_date"],
        "expected_version": page["ledger_version"],
        "expected_cash_version": page["cash_version"],
        "alert_session": page["alert"]["session"], **how})


def _entered_on_the_portfolio_page(client, symbol, side, quantity, price):
    """A fill entered on the Portfolio page: it moves no cash."""
    return client.post("/api/trades", json={"symbol": symbol, "side": side,
                                            "quantity": quantity, "price": price,
                                            "executed_at": "2026-11-10"})


REBALANCE_TUE = "[PFM] Rebalance: 2 trades for Tue Nov 10 · market BULL"


def _queued_during_an_outage(monkeypatch, outbox):
    """Monday's alert (sell TLT $1,200, buy SPY $1,200) couldn't be sent:
    SMTP was down for that run, and is back for every later send."""
    svc = _real_ledger_services(auto=True)
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] is None
    assert load_state()["pending_email"]["subject"] == REBALANCE_TUE
    return svc, _client(monkeypatch, svc)


@pytest.mark.parametrize("how", ["recorded as executed", "entered on the Portfolio page"])
def test_queued_orders_you_acted_on_are_withdrawn_unsent(outbox, monkeypatch, how):
    """P1: Monday's alert was queued while SMTP was down; its fills were
    recorded from the dashboard, and when SMTP came back the catch-up run
    emailed the same orders, the ledger having moved on: placed, they'd
    repeat trades you made. A queued trade alert whose orders you recorded,
    or since which trades were recorded (its ledger version says), is
    withdrawn: never sent, nor armed — and the page and the status say so
    at once, not "being retried"."""
    svc, client = _queued_during_an_outage(monkeypatch, outbox)
    if how == "recorded as executed":
        res = _record_from_the_page(client, [("TLT", "sell", 15, 80.0),
                                             ("SPY", "buy", 1.7, 700.0)])
    else:
        res = _entered_on_the_portfolio_page(client, "SPY", "buy", 1.7, 700.0)
    assert res.status_code == 200, res.text
    assert client.get("/api/alerts/status").json()["pending_email"] is False
    page = client.get("/api/signals/latest").json()
    assert page["email"] == page["alert"]["email"] == "withdrawn"
    jobs.run_daily(svc, now=et("2026-11-09 17:00"))                    # SMTP is back
    st = load_state()
    assert outbox == [] and "pending_email" not in st and "pending_fills" not in st
    assert st["last_alert"]["email"] == st["last_report_meta"]["email"] == "withdrawn"
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["kind"] == "quiet"
    assert outbox == [] and "needs_reconciliation" not in load_state()
    svc.ledger.close()


@pytest.mark.parametrize("first", ["you recorded", "a run came"])
def test_orders_recorded_after_their_window_hold_nothing_whenever_the_run_comes(
        outbox, monkeypatch, capsys, first):
    """Check of the step (P2): a withdrawn alert was checked at its close,
    so its buy recorded after the 15:30 deadline, the sale not yet ($690
    owed), held new orders if no run came between the deadline and the
    record — none if one did — and the page and `pfm status` turned from
    expired to "withdrawn ... before it could go out", untrue by then. An
    alert whose email never reached you in time is neither booked nor
    checked, withdrawn or expired: nothing waits for what's owed, as with
    auto-record off (the header shows it), and each says why truly."""
    svc, client = _queued_during_an_outage(monkeypatch, outbox)
    pfm = _pfm(monkeypatch, capsys, svc)
    assert "(expired unsent: its orders expired" in pfm("2026-11-10 15:31", "status")
    if first == "a run came":
        jobs.run_daily(svc, now=et("2026-11-10 15:32"))                # drops it: expired
    assert _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)]).status_code == 200
    out = pfm("2026-11-10 15:35", "status")
    email = client.get("/api/signals/latest").json()["alert"]["email"]
    if first == "you recorded":         # the next run withdraws it, as both say now
        assert email == "withdrawn"
        assert (f"pending email    {REBALANCE_TUE} (withdrawn unsent: trades were "
                "recorded since it was computed)") in out
    else:
        assert email == "expired" and "pending email" not in out
    jobs.run_daily(svc, now=et("2026-11-10 15:40"))
    st = load_state()
    assert st["last_alert"]["email"] == email and "pending_fills" not in st
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["kind"] == "quiet"
    assert outbox == [] and "needs_reconciliation" not in load_state()
    assert svc.ledger.cash_owed == pytest.approx(690.0)            # the header shows it
    svc.ledger.close()


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
def test_queued_orders_past_their_window_arent_said_to_be_retried(outbox, monkeypatch,
                                                                   capsys, up):
    """Check of the round: a rebalance's queued email stops at the end of
    the window it names (15:30), not the close — but until the next run
    dropped it (up to 20 minutes later, the market still open) the page said
    it was being retried, pre-selecting its orders, and `pfm status` said
    "(retrying)". Past its deadline it reads expired at once, as the run
    then stores it."""
    svc, client = _queued_during_an_outage(monkeypatch, outbox)
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    assert f"pending email    {REBALANCE_TUE} (retrying)" in pfm("2026-11-10 15:25", "status")
    assert client.get("/api/signals/latest").json()["alert"]["email"] == "queued"
    out = pfm("2026-11-10 15:35", "status")
    assert "(retrying)" not in out
    assert (f"pending email    {REBALANCE_TUE} (expired unsent: its orders expired before "
            "it could go out)") in out
    page = client.get("/api/signals/latest").json()
    assert page["email"] == page["alert"]["email"] == "expired"
    assert client.get("/api/alerts/status").json()["pending_email"] is False
    jobs.run_daily(svc, now=et("2026-11-10 15:40"))           # the next run drops it unsent
    assert outbox == [] and load_state()["last_alert"]["email"] == "expired"
    svc.ledger.close()


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
def test_pfm_status_stops_saying_recorded_orders_are_retried(outbox, monkeypatch, capsys, up):
    svc, client = _queued_during_an_outage(monkeypatch, outbox)
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    assert f"pending email    {REBALANCE_TUE} (retrying)" in pfm("2026-11-10 10:30", "status")
    assert _record_from_the_page(client, [("TLT", "sell", 15, 80.0)]).status_code == 200
    out = pfm("2026-11-10 10:35", "status")
    assert "(retrying)" not in out
    assert (f"pending email    {REBALANCE_TUE} (withdrawn unsent: trades were recorded "
            "since it was computed)") in out
    svc.ledger.close()


def test_pfm_status_names_only_a_queued_email_in_the_state_it_read(outbox, monkeypatch,
                                                                    capsys):
    """`pfm status` reads the state, then asks the service what the retry
    queue holds now: an email a run queued in between, past its deadline
    already, isn't in the state it read — nothing to name (no crash)."""
    from app import cli
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=0)      # held at Tue 16:40
    assert "pending_email" not in load_state()
    pfm = _pfm(monkeypatch, capsys, svc)
    asked = cli._api

    def api(path, method="GET", timeout=0):
        res = asked(path, method, timeout)
        return {**res, "queued_email": "expired"} if path == "/api/alerts/status" else res
    monkeypatch.setattr(cli, "_api", api)
    out = pfm("2026-11-10 17:00", "status")
    assert "WAITING FOR YOU" in out and "pending email" not in out
    svc.ledger.close()


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
def test_pfm_status_says_a_trade_alert_older_code_queued_expired(outbox, monkeypatch,
                                                                 capsys, up):
    """Check of 7502033: a trade alert queued by the first email versions —
    no fills, deadline or report id — read expired past its window on the
    page and in the service's status, but `pfm status` looked at the queue
    only for an alert carrying fills, and still said "(retrying)"."""
    svc = _real_ledger_services(auto=False, clock=lambda: et("2026-10-01 18:00"))
    subject = "[PFM] Rebalance: 2 trades for Tue Nov 10"
    state_mod.save_state({"last_processed_session": "2026-11-09", "pending_email": {
        "subject": subject, "text": "t", "html": None, "kind": "rebalance",
        "session": "2026-11-09", "queued_at": "2026-11-09T16:40:00-05:00"}})
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    assert f"pending email    {subject} (retrying)" in pfm("2026-11-10 10:00", "status")
    out = pfm("2026-11-10 15:35", "status")
    assert "(retrying)" not in out
    assert (f"pending email    {subject} (expired unsent: its orders expired before it "
            "could go out)") in out


@pytest.mark.parametrize("change", ["a fill entered", "cash edited"])
@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
def test_a_trade_alert_older_code_queued_is_withdrawn_once_you_trade(outbox, monkeypatch,
                                                                     capsys, up, change):
    """Check of 066d733 (P2): a trade alert the first email versions queued
    — no fills, deadline or report id — was never withdrawn: after you
    entered a fill, `pfm status` still said "(retrying)" and the next run in
    its window emailed the orders you had acted on. Like one queued before
    ledger versions, it is withdrawn by a trade recorded since its orders
    were computed — with nothing to say when, since its session closed (a
    cash edit moves no trade: it still goes)."""
    rec = {"t": et("2026-10-01 18:00")}
    svc = _real_ledger_services(auto=False, clock=lambda: rec["t"])
    subject = "[PFM] Rebalance: 2 trades for Tue Nov 10"
    state_mod.save_state({"last_processed_session": "2026-11-09", "pending_email": {
        "subject": subject, "text": "t", "html": None, "kind": "rebalance",
        "session": "2026-11-09", "queued_at": "2026-11-09T16:40:00-05:00"}})
    client = _client(monkeypatch, svc)
    rec["t"] = et("2026-11-10 09:30")
    if change == "a fill entered":
        assert _entered_on_the_portfolio_page(client, "SPY", "buy", 1.7, 700.0).status_code == 200
    else:
        assert client.put("/api/settings", json={"cash": 450.0}).status_code == 200
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    out = pfm("2026-11-10 10:00", "status")
    withdrawn = change == "a fill entered"
    # nothing says when its orders were computed: it says so (check of 3fb74c6)
    assert (f"pending email    {subject} " + (
        "(withdrawn unsent: trades were recorded after its session closed, and the earlier "
        "version of this app that queued it didn't note when its orders were computed)"
        if withdrawn else "(retrying)")) in out
    jobs.run_daily(svc, now=et("2026-11-10 10:05"))                 # SMTP is up
    assert outbox == ([] if withdrawn else [subject]) and "pending_email" not in load_state()
    svc.ledger.close()


def _queued_by_older_code(svc, monkeypatch, outbox, shape, at="2026-11-09 16:40"):
    """Monday's alert (sell TLT $1,200, buy SPY $1,200), built at ``at``
    while SMTP was down, as older code saved it — with no email status, last
    alert or report ids. ``shape`` "bbab40b": the first email versions,
    whose queued email carries no fills, deadline or report id, and which
    armed auto-record with its orders when they computed them, email or
    not. "1fd8331": the next, whose queued email carries its fills (no
    ledger version) and its deadline (the close), arming them on delivery.
    SMTP is back for every later send."""
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et(at))["emailed"] is None
    st = load_state()
    left = {k: st[k] for k in ("last_attempt_at", "last_attempt_for", "last_context",
                               "last_decision_period", "last_processed_session",
                               "last_report") if k in st}
    queued = st["pending_email"]
    left["pending_email"] = {**{k: queued[k] for k in ("subject", "text", "html", "kind",
                                                       "session", "queued_at")},
                             "error": "smtp down"}
    trades = st["last_report"]["trades"]
    if shape == "bbab40b":
        left["pending_fills"] = {"alert_session": "2026-11-09", "trades": trades}
    else:
        left["pending_email"].update(fills={"alert_session": "2026-11-09", "trades": trades},
                                     deadline="2026-11-10T16:00:00-05:00", attempts=1)
    state_mod.save_state(left)


# what the first email versions' Record as executed wrote for Monday's orders
# pressed that evening: the fills, dated the day it was pressed (no marker)
THEIR_RECORD = [("TLT", "sell", 15, 80.0, "2026-11-09"), ("SPY", "buy", 1.7, 705.0, "2026-11-09")]


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331"])
@pytest.mark.parametrize("recorded", ["that evening", "before a catch-up built it"])
@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
def test_an_alert_older_code_queued_goes_by_when_trades_were_recorded(outbox, monkeypatch,
                                                                      capsys, up, recorded,
                                                                      shape):
    """Check of 214cc1f (P2): a trade alert queued before ledger versions
    was withdrawn only by a trade dated after its session. The first email
    versions' Record as executed dated the fills the day you pressed it, so
    pressed on the alert's evening it withdrew nothing — nor did an evening
    sync, or Monday's fills imported — and SMTP back the next morning
    emailed orders you had recorded. And a fill dated Tuesday, entered
    before a catch-up that morning built the alert, withdrew it, though its
    orders took it in. It goes by when trades were recorded, as one queued
    since does: the report its orders came with says when they were
    computed (auto-record's own bookings aside)."""
    rec = {"t": et("2026-10-01 18:00")}
    svc = _real_ledger_services(auto=False, clock=lambda: rec["t"])
    if recorded == "that evening":
        _queued_by_older_code(svc, monkeypatch, outbox, shape)
        rec["t"] = et("2026-11-09 18:30")
        for row in THEIR_RECORD:
            svc.ledger.record_trade(*row, source="suggestion")
    else:
        rec["t"] = et("2026-11-10 09:50")
        svc.ledger.record_trade("SPY", "buy", 0.1, 700.0, "2026-11-10")    # entered, then
        _queued_by_older_code(svc, monkeypatch, outbox, shape, at="2026-11-10 10:00")
    withdrawn = recorded == "that evening"
    client = _client(monkeypatch, svc)
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    assert (f"pending email    {REBALANCE_TUE} " + (
        "(withdrawn unsent: trades were recorded since it was computed)" if withdrawn
        else "(retrying)")) in pfm("2026-11-10 10:05", "status")
    assert client.get("/api/signals/latest").json()["email"] == (
        "withdrawn" if withdrawn else "queued")
    jobs.run_daily(svc, now=et("2026-11-10 10:10"))                       # SMTP is up
    assert outbox == ([] if withdrawn else [REBALANCE_TUE])
    assert "pending_email" not in load_state()
    svc.ledger.close()


def test_a_recompute_keeps_when_an_alert_older_code_queued_was_computed(outbox, monkeypatch):
    """...and a recompute replacing the report it came with doesn't lose
    when that was: Monday's fills imported after it still withdraw the alert
    queued since Monday evening."""
    rec = {"t": et("2026-10-01 18:00")}
    svc = _real_ledger_services(auto=False, clock=lambda: rec["t"])
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    _failing_then(monkeypatch, outbox, fail_times=99)                     # SMTP still down
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, "hold")
    real_now = jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or et("2026-11-10 09:00")))
    assert client.post("/api/jobs/daily?force=true", json={}).json()["kind"] == "hold"
    rec["t"] = et("2026-11-10 09:10")
    svc.ledger.record_trade("SPY", "buy", 1.7, 705.0, "2026-11-09", source="csv")
    _failing_then(monkeypatch, outbox, fail_times=0)                      # SMTP back
    jobs.run_daily(svc, now=et("2026-11-10 09:15"))
    assert outbox == [] and "pending_email" not in load_state()
    svc.ledger.close()


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331"])
def test_the_page_says_at_once_what_became_of_an_alert_older_code_queued(outbox, monkeypatch,
                                                                         shape):
    """Check of 214cc1f (P3): older code saved no email status with its
    signal, so the Execution page said "no alert email went out for it"
    while its alert waited in the retry queue — and went on saying so past
    the orders' window, or once you recorded a trade, until the next run
    dropped it, while `pfm status` said expired or withdrawn at once. The
    page reads the queue for it now: being retried, then expired or
    withdrawn, at once."""
    rec = {"t": et("2026-10-01 18:00")}
    svc = _real_ledger_services(auto=False, clock=lambda: rec["t"])
    _queued_by_older_code(svc, monkeypatch, outbox, shape)
    client = _client(monkeypatch, svc)
    clock = {"t": et("2026-11-10 08:55")}
    real_now = jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or clock["t"]))
    assert client.get("/api/signals/latest").json()["email"] == "queued"
    clock["t"] = et("2026-11-10 15:35")
    assert client.get("/api/signals/latest").json()["email"] == "expired"
    clock["t"] = rec["t"] = et("2026-11-10 15:40")      # recorded before the next run
    assert _entered_on_the_portfolio_page(client, "SPY", "buy", 1.7, 700.0).status_code == 200
    assert client.get("/api/signals/latest").json()["email"] == "withdrawn"
    svc.ledger.close()


@pytest.mark.parametrize("how", ["expired", "withdrawn", "expired, its session's email sent"])
def test_the_batch_the_first_email_versions_armed_goes_with_their_alert(outbox, monkeypatch,
                                                                        how):
    """Check of 214cc1f (P2): the first email versions armed auto-record
    when they computed an alert, email or not. Dropped unsent from the retry
    queue — expired, or withdrawn by a trade recorded since — its batch
    stayed: Tuesday's close booked trades whose email never reached you, or,
    after the fill, held new orders for an alert the page said was
    withdrawn. It goes with its alert now, as one this version queues is
    never armed — unless an alert email for that session went out before
    (those versions emailed a recompute too, and armed its orders: the
    first may have reached you)."""
    rec = {"t": et("2026-10-01 18:00")}
    svc = _real_ledger_services(auto=True, clock=lambda: rec["t"])
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    if how == "withdrawn":
        rec["t"] = et("2026-11-10 10:30")
        client = _client(monkeypatch, svc)
        assert _entered_on_the_portfolio_page(client, "SPY", "buy", 1.7, 700.0).status_code == 200
        jobs.run_daily(svc, now=et("2026-11-10 10:35"))
    else:
        if how == "expired, its session's email sent":
            st = load_state()
            st["last_email"] = {"at": "2026-11-09T16:40:00-05:00", "subject": REBALANCE_TUE,
                                "kind": "rebalance", "session": "2026-11-09"}
            state_mod.save_state(st)
        _failing_then(monkeypatch, outbox, fail_times=99)                 # down all day
        jobs.run_daily(svc, now=et("2026-11-10 15:45"))
    st = load_state()
    kept = how == "expired, its session's email sent"
    assert "pending_email" not in st and ("pending_fills" in st) == kept
    _failing_then(monkeypatch, outbox, fail_times=0)
    svc.advance_on_refresh = True
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["status"] == "processed" and res["kind"] == "quiet"
    assert not [s for s in outbox if s.startswith("[PFM] Action needed")]
    held = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    if kept:
        assert load_state()["last_auto_record"]["count"] == 2
        assert held == pytest.approx({"TLT": 5.0, "SPY": 1200 / 700})
    else:
        assert "last_auto_record" not in load_state()
        assert held == ({"TLT": 20.0, "SPY": 1.7} if how == "withdrawn" else {"TLT": 20.0})
    svc.ledger.close()


@pytest.mark.parametrize("smtp", ["back in time", "down all day"])
def test_the_page_says_auto_record_books_older_codes_batch_once_its_email_goes(outbox,
                                                                               monkeypatch,
                                                                               smtp):
    """...so the Execution page doesn't say auto-record will book those
    orders while their email waits in the retry queue — as for an alert
    this version queues, armed only once it goes out in time. Once it does,
    it says so; past the window, never."""
    rec = {"t": et("2026-10-01 18:00")}
    svc = _real_ledger_services(auto=True, clock=lambda: rec["t"])
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    _failing_then(monkeypatch, outbox, fail_times=99)
    client = _client(monkeypatch, svc)
    clock = {"t": et("2026-11-10 09:00")}
    real_now = jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or clock["t"]))
    # a Recompute signal now puts Monday's orders on the page (older code saved no alert)
    assert client.post("/api/jobs/daily?force=true", json={}).json()["status"] == "processed"
    alert = client.get("/api/signals/latest").json()["alert"]
    assert (alert["email"], alert["auto_record"]) == ("queued", False)
    if smtp == "back in time":
        _failing_then(monkeypatch, outbox, fail_times=0)
    clock["t"] = et("2026-11-10 10:00") if smtp == "back in time" else et("2026-11-10 15:45")
    jobs.run_daily(svc, now=clock["t"])
    alert = client.get("/api/signals/latest").json()["alert"]
    assert (alert["email"], alert["auto_record"]) == (
        ("sent", True) if smtp == "back in time" else ("expired", False))
    svc.ledger.close()


def test_auto_record_doesnt_book_a_batch_older_code_armed_over_a_record_since(outbox,
                                                                              monkeypatch):
    """Check of 214cc1f: a batch armed before ledger versions went by the
    date of what was recorded since. The first email versions' Record as
    executed pressed on the alert's evening, dated that day, didn't count,
    and Tuesday's close booked the alert's trades over the ones you had
    recorded. Like one armed since, it goes by when trades were recorded:
    it stands down, and — those records carrying no marker — new orders
    wait for you."""
    rec = {"t": et("2026-10-01 18:00")}
    svc = _real_ledger_services(auto=True, clock=lambda: rec["t"])
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    jobs.run_daily(svc, now=et("2026-11-09 17:00"))                 # the retry goes out
    assert outbox == [REBALANCE_TUE]
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"
    rec["t"] = et("2026-11-09 18:30")
    for row in THEIR_RECORD:
        svc.ledger.record_trade(*row, source="suggestion")
    svc.advance_on_refresh = True
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    held = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert held == {"TLT": 5.0, "SPY": 1.7}                          # nothing booked over them
    svc.ledger.close()


def test_recorded_then_first_run_after_the_window_stays_withdrawn(outbox, monkeypatch):
    """What the page said since you recorded (withdrawn) is what is kept,
    even when the next run comes after the orders' window: not "expired"."""
    svc, client = _queued_during_an_outage(monkeypatch, outbox)
    assert _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)]).status_code == 200
    svc.pos = 6
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert load_state()["last_alert"]["email"] == "withdrawn" and outbox == []
    svc.ledger.close()


@pytest.mark.parametrize("change", ["cash edited", "in-sync check with cash"])
def test_queued_orders_still_go_when_no_trade_was_recorded(outbox, monkeypatch, change):
    """...whereas a cash edit, or a sync that adjusted no share, moved no
    trade: the orders still go once SMTP is back (as an alert already sent
    isn't taken back for one), are armed, and booked at the close. Both made
    that evening (check of 1379039: a balance set once the trades could be
    made may include them, and holds them instead)."""
    svc, client = _queued_during_an_outage(monkeypatch, outbox)
    svc.ledger.clock = lambda: et("2026-11-09 18:00")
    if change == "cash edited":
        assert client.put("/api/settings", json={"cash": 450.0}).status_code == 200
    else:
        svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-09", cash=500.0,
                                  at=et("2026-11-09 18:00"))
    jobs.run_daily(svc, now=et("2026-11-10 11:00"))
    assert outbox == [REBALANCE_TUE]
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert load_state()["last_auto_record"]["count"] == 2
    svc.ledger.close()


def test_a_queued_check_in_isnt_said_to_be_withdrawn_after_a_trade(outbox, monkeypatch):
    """Only a trade alert is withdrawn: a check-in queued while SMTP was
    down carries no orders a trade could repeat, so after a fill is entered
    the page still says it's being retried — and the next run sends it."""
    svc = _real_ledger_services(auto=False)
    svc.action = "hold"
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "hold"
    client = _client(monkeypatch, svc)
    assert _entered_on_the_portfolio_page(client, "SPY", "buy", 0.1, 700.0).status_code == 200
    assert client.get("/api/signals/latest").json()["email"] == "queued"
    assert client.get("/api/alerts/status").json()["pending_email"] is True
    jobs.run_daily(svc, now=et("2026-11-09 17:30"))
    assert outbox == ["[PFM] Check-in: no trades needed · market BULL"]
    assert client.get("/api/signals/latest").json()["email"] == "sent"
    svc.ledger.close()


@pytest.mark.parametrize("stored", ["as this version stores it", "as older code left it"])
def test_a_check_in_pushed_out_of_the_retry_slot_isnt_said_to_be_retried(
        outbox, monkeypatch, capsys, stored):
    """Check of the fix (P2): Monday's check-in couldn't be sent (queued);
    Tuesday's run failed, and its failure report couldn't be sent either —
    it took the retry slot (it outranks a check-in), so the check-in would
    never go. The page kept saying its email "failed to send and is being
    retried", while the status and `pfm status` said nothing was. Pushed
    out, it is said not to be sent (and so it reads for a state older code
    left with the label unchanged)."""
    from app import cli
    svc = _real_ledger_services(auto=False)
    svc.action = "hold"
    _failing_then(monkeypatch, outbox, fail_times=3)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "hold"   # queued
    client = _client(monkeypatch, svc)
    assert client.get("/api/signals/latest").json()["email"] == "queued"
    svc.refresh_error = ConnectionError("yahoo unreachable")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "error"
    assert load_state()["pending_email"]["subject"] == "[PFM] Problem: daily update failed"
    if stored == "as older code left it":
        state = load_state()
        state["last_report_meta"]["email"] = "queued"
        state_mod.save_state(state)
    else:
        assert load_state()["last_report_meta"]["email"] == "dropped"
    assert client.get("/api/signals/latest").json()["email"] == "dropped"
    jobs.run_daily(svc, now=et("2026-11-10 17:45"))                    # SMTP back
    assert outbox == ["[PFM] Problem: daily update failed"]           # the check-in: never
    assert client.get("/api/alerts/status").json()["pending_email"] is False
    monkeypatch.setattr(cli, "_api", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_services", lambda: svc)
    capsys.readouterr()
    cli.main(["status"])
    assert "pending email" not in capsys.readouterr().out
    assert client.get("/api/signals/latest").json()["email"] == "dropped"
    svc.ledger.close()


@pytest.mark.parametrize("steps", [
    ["portfolio TLT 15", "execution SPY"],                      # the reviewer's
    ["execution SPY", "portfolio TLT 15"],                      # the other way round
    ["execution TLT 10", "portfolio TLT 5", "execution SPY"]])  # between two records
def test_an_alert_recorded_partly_elsewhere_waits_for_your_cash(outbox, monkeypatch, steps):
    """P1: the alert's TLT sale entered on the Portfolio page (moving no
    cash), its SPY buy recorded as executed: the ledger's cash went to $0
    instead of $510, but auto-record took the alert's own record for settled
    and the next rebalance went out, sized from $0. Its records vouch for
    the cash only if nothing else changed the ledger since the alert —
    before them, after them or between them: else no new orders until you
    settle the alert with the cash your brokerage shows."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # emailed, armed
    client = _client(monkeypatch, svc)
    for step in steps:
        page, sym, *qty = step.split()
        leg = ("TLT", "sell", float(qty[0]), 80.0) if sym == "TLT" else ("SPY", "buy", 1.7,
                                                                         700.0)
        res = (_record_from_the_page(client, [leg]) if page == "execution"
               else _entered_on_the_portfolio_page(client, *leg))
        assert res.status_code == 200, res.text
    sent = len(outbox)
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["status"] == "awaiting_reconciliation" and res["alerts"] == ["2026-11-09"]
    assert outbox[sent:] == ["[PFM] Action needed: the 2026-11-09 alert's trades"]
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._RECORDED_AMID
    assert _settled_by_hand(svc, monkeypatch, 510.0).status_code == 200
    svc.pos = 7
    assert jobs.run_daily(svc, now=et("2026-11-11 16:40"))["status"] == "processed"
    assert svc.ledger.cash == pytest.approx(510.0)
    svc.ledger.close()


def test_an_alert_recorded_as_executed_in_two_goes_needs_nothing_more(outbox, monkeypatch):
    """...whereas its legs recorded as executed one at a time each moved the
    cash: auto-record stands down for the alert, as before, and orders go on."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    client = _client(monkeypatch, svc)
    assert _record_from_the_page(client, [("TLT", "sell", 15, 80.0)]).status_code == 200
    assert _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)]).status_code == 200
    assert svc.ledger.cash == pytest.approx(510.0)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    svc.ledger.close()


@pytest.mark.parametrize("auto", [True, False])
def test_a_buy_recorded_before_its_sale_is_paid_for_by_it(outbox, monkeypatch, auto):
    """Check of the fix: the alert's SPY buy recorded as executed before its
    TLT sale, each in a go of its own. Cash stopped at $0, so the buy's
    $1,190 against $500 left $0 and the sale then made it $1,200, not $510 —
    with auto-record off, nothing held the next orders sized from it. What
    the buy cost beyond the cash is owed until the sale's proceeds pay it:
    $510 whichever goes first, the page saying what's owed meanwhile, and
    the alert's records stand auto-record down as before."""
    svc = _real_ledger_services(auto=auto)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # emailed
    client = _client(monkeypatch, svc)
    res = _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)])
    assert res.status_code == 200
    assert res.json()["cash"] == 0.0 and res.json()["cash_owed"] == pytest.approx(690.0)
    assert client.get("/api/settings").json()["cash_owed"] == pytest.approx(690.0)
    res = _record_from_the_page(client, [("TLT", "sell", 15, 80.0)])
    assert res.status_code == 200
    assert res.json()["cash"] == pytest.approx(510.0) and res.json()["cash_owed"] == 0.0
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    if auto:
        assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert svc.ledger.cash == pytest.approx(510.0)
    svc.ledger.close()


def test_a_cent_of_fill_rounding_beyond_the_cash_holds_nothing(outbox, monkeypatch):
    """Check of the fix (P3): both legs recorded in one go as the brokerage
    shows them, the buy spending all the cash at an average price shown to
    the cent — $1,700.01 against $1,700. That cent was owed, and the next
    run held new orders ("Action needed") until you entered your cash."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    client = _client(monkeypatch, svc)
    assert _record_from_the_page(client, [("TLT", "sell", 15, 80.0),
                                          ("SPY", "buy", 2.428586, 700.0)]).status_code == 200
    assert svc.ledger.cash == 0.0 and svc.ledger.cash_owed == 0.0
    sent = len(outbox)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert not any(s.startswith("[PFM] Action needed") for s in outbox[sent:])
    svc.ledger.close()


@pytest.mark.parametrize("goes", ["in one go", "the buy first", "the sale first",
                                  "the sale in two goes around the buy"])
def test_rounding_on_a_buy_of_over_200_shares_holds_nothing(outbox, monkeypatch, goes):
    """Check of the fix (P3): rounding was a flat $1, but an average price
    shown to the cent is up to half a cent a share off — past 200 shares,
    over $1. $150,000 of cash, the alert's 15-share TLT sale ($1,200) and a
    SPY buy spending all of it at an average $700.005, shown as $700.01
    (215.998457 shares): $1.08 beyond the cash was owed, and the next run
    held new orders ("Action needed") until you entered your cash. Record
    as executed says what the alert's fills recorded so far may be off by,
    half a cent a share: the legs in any order come out at $0, nothing
    owed."""
    svc = _real_ledger_services(auto=True)
    svc.ledger.set_cash(150_000.0)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # emailed, armed
    client = _client(monkeypatch, svc)
    sale, buy = ("TLT", "sell", 15, 80.0), ("SPY", "buy", 215.998457, 700.01)
    for rows in {"in one go": [[sale, buy]],
                 "the buy first": [[buy], [sale]],
                 "the sale first": [[sale], [buy]],
                 "the sale in two goes around the buy": [
                     [("TLT", "sell", 10, 80.0)], [buy], [("TLT", "sell", 5, 80.0)]]}[goes]:
        assert _record_from_the_page(client, rows).status_code == 200
    assert svc.ledger.cash == 0.0 and svc.ledger.cash_owed == 0.0
    sent = len(outbox)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert not any(s.startswith("[PFM] Action needed") for s in outbox[sent:])
    svc.ledger.close()


@pytest.mark.parametrize("goes", ["in one go", "the buy first", "the sale first"])
def test_the_sales_shares_count_toward_the_alerts_rounding(outbox, monkeypatch, goes):
    """...the sale's as much as the buy's (a check of the fix found no test
    pinned it): 2,000 TLT sold at an average $80.0049, shown as $80.00, and
    SPY bought with all of it at $700 — $9.80 beyond the $0 cash, within
    the $11.14 of the alert's 2,228.59 shares, not the buy's $1.14."""
    svc = _real_ledger_services(auto=True)
    svc.ledger.record_trade("TLT", "buy", 1_980, 85.0, "2026-10-01")
    svc.ledger.set_cash(0.0)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # emailed, armed
    client = _client(monkeypatch, svc)
    sale, buy = ("TLT", "sell", 2_000, 80.0), ("SPY", "buy", 160_009.80 / 700, 700.0)
    for rows in {"in one go": [[sale, buy]], "the buy first": [[buy], [sale]],
                 "the sale first": [[sale], [buy]]}[goes]:
        assert _record_from_the_page(client, rows).status_code == 200
    assert svc.ledger.cash == 0.0 and svc.ledger.cash_owed == 0.0
    sent = len(outbox)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert not any(s.startswith("[PFM] Action needed") for s in outbox[sent:])
    svc.ledger.close()


def test_a_shortfall_past_half_a_cent_a_share_is_owed_in_full(outbox, monkeypatch):
    """...and no more than half a cent a share: 300 TLT sold at $80 and 100
    SPY bought at $240.0201 — $2.01 beyond the $0 cash, past the $2.00 of
    the alert's 400 shares — is owed, all of it, and the next run holds."""
    svc = _real_ledger_services(auto=True)
    svc.ledger.record_trade("TLT", "buy", 280, 85.0, "2026-10-01")
    svc.ledger.set_cash(0.0)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    client = _client(monkeypatch, svc)
    assert _record_from_the_page(client, [("TLT", "sell", 300, 80.0),
                                          ("SPY", "buy", 100, 240.0201)]).status_code == 200
    assert svc.ledger.cash == 0.0 and svc.ledger.cash_owed == pytest.approx(2.01)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._recorded_short(2.01)
    svc.ledger.close()


def test_rounding_isnt_carried_from_one_alert_to_the_next():
    """Check of the fix (P3): rounding was carried in the ledger from record
    to record until the cash stopped at $0 or was set — and alert after
    alert leaving cash above $0, it grew: 20 alerts of 2,228 shares made it
    $222.80, and a buy recorded $150 beyond the cash before its sale owed
    nothing, the sale then leaving $150 your brokerage doesn't have. It is
    each alert's own now: half a cent a share of its fills so far."""
    from core.portfolio import Ledger
    ledger = Ledger(":memory:")
    ledger.record_trade("TLT", "buy", 50_000, 80.0, "2026-10-01")
    ledger.set_cash(0.0)
    for week in range(20):
        jobs.record_as_executed(ledger, [("TLT", "sell", 2_000, 80.0, "2026-11-10"),
                                         ("SPY", "buy", 228, 700.0, "2026-11-10")],
                                alert=f"alert {week}", cash_delta=400.0)   # $400 left
    assert ledger.cash == pytest.approx(8_000.0)
    jobs.record_as_executed(ledger, [("SPY", "buy", 8_150 / 700, 700.0, "2026-11-10")],
                            alert="alert 20", cash_delta=-8_150.0)
    assert ledger.cash == 0.0 and ledger.cash_owed == pytest.approx(150.0)
    jobs.record_as_executed(ledger, [("TLT", "sell", 1.875, 80.0, "2026-11-10")],
                            alert="alert 20", cash_delta=150.0)
    assert ledger.cash == 0.0 and ledger.cash_owed == 0.0
    ledger.close()


def test_a_buy_still_owed_for_at_the_close_waits_for_your_cash(outbox, monkeypatch):
    """...but a buy recorded as executed for more than the ledger's cash,
    with nothing recorded since to pay for it (its sale not recorded yet,
    or entered where it moves no cash; bought on margin): the cash is $0
    with $690 owed, and the alert's record vouches for none of it — no new
    orders until you settle the alert, which settles what's owed too."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # emailed, armed
    client = _client(monkeypatch, svc)
    assert _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)]).status_code == 200
    sent = len(outbox)
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["status"] == "awaiting_reconciliation" and res["alerts"] == ["2026-11-09"]
    assert outbox[sent:] == ["[PFM] Action needed: the 2026-11-09 alert's trades"]
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    # check of the fix (P3): said as it stood then, with what was owed — it
    # stays true once the sale is recorded, and blames no buy in particular
    assert hold["reason"] == jobs._recorded_short(690.0)
    assert "$690.00" in hold["reason"] and "since" not in hold["reason"]
    assert hold["reason"].isascii()                    # `pfm daily` prints it via json.dumps
    # ...and (check of the fix, P3) true both ways it's read: the page and
    # --show say it while it's owed, the hold once the sale is recorded
    assert "left $690.00 owed" in hold["reason"] and "the ledger owed" not in hold["reason"]
    assert _settled_by_hand(svc, monkeypatch, 0.0).status_code == 200
    assert svc.ledger.cash == 0.0 and svc.ledger.cash_owed == 0.0
    svc.pos = 7
    assert jobs.run_daily(svc, now=et("2026-11-11 16:40"))["status"] == "processed"
    svc.ledger.close()


@pytest.mark.parametrize("how", ["by their net", "with your brokerage's cash"])
def test_a_sync_before_the_close_then_the_alerts_records_holds_for_what_it_is(
        outbox, monkeypatch, how):
    """A sync with cash that evening adjusted a share count (you could still
    trade after it), then both legs were recorded as executed by their net
    (the sync was made before they could be, so the page takes it: check of
    1379039, revision F4): held, as before — saying the ledger changed
    otherwise too, and (check of the fix) that a sync before the trades
    could be made can't vouch for them, not only that a Portfolio-page fill
    moves no cash. Recorded with the cash your brokerage shows now, that
    balance holds all before it, the sync included: the run stands down
    (revision F3: it held, "so the cash may be off", about that balance)."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.ledger.sync_positions({"TLT": 20.05}, {"TLT": 80.0}, "2026-11-09", cash=496.0,
                              at=et("2026-11-09 18:00"))
    client = _client(monkeypatch, svc)
    fills = [("TLT", "sell", 15, 80.0), ("SPY", "buy", 1.7, 700.0)]
    res = _record_from_the_page(client, fills, **(
        {} if how == "by their net" else {"cash": 506.0}))
    assert (res.status_code, svc.ledger.cash) == (200, pytest.approx(506.0)), res.text
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    if how != "by their net":
        assert res["status"] == "processed"
        assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
        svc.ledger.close()
        return
    assert res["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._RECORDED_AMID and "otherwise" in hold["reason"]
    assert "a brokerage sync before" in hold["reason"]
    assert hold["reason"].isascii()                    # `pfm daily` prints it via json.dumps
    svc.ledger.close()


def _recorded_by_older_code(svc, rows, cash_before):
    """Record as executed as the version before this one did it: the fills,
    cash moved but stopping at $0 (what a buy cost beyond it was lost), and
    a marker that is the fills' date alone. That code counted no cash
    revision: the cash is written as it left it, not set as your brokerage's."""
    svc.ledger.record_trades(rows, source="suggestion",
                             settings={jobs.recorded_key("2026-11-09"): "2026-11-10"})
    svc.ledger.set_setting("cash", repr(max(cash_before + sum(
        q * p * (1 if side == "sell" else -1) for _s, side, q, p, _at in rows), 0.0)))


@pytest.mark.parametrize("before", ["the sale", "the buy",
                                    "part of the sale, the rest on the Portfolio page"])
def test_an_alert_recorded_partly_by_older_code_waits_for_your_cash(
        outbox, monkeypatch, before):
    """Check of the fix (P1): part of the alert recorded as executed by the
    version before this one (its marker a bare date), the rest by this one.
    Taken at its word, the chain vouched for cash older code can't account
    for: its buy recorded first stopped the cash at $0, losing $690 (the
    sale then made it $1,200, not $510); a fill entered on the Portfolio
    page between its record and this one's moved none ($110). Its records
    can't vouch for the cash, so no new orders until you settle the alert
    with the cash your brokerage shows — as with any fill entered between."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # emailed, armed
    client = _client(monkeypatch, svc)
    sale, buy = ("TLT", "sell", 15, 80.0), ("SPY", "buy", 1.7, 700.0)
    if before == "the buy":
        _recorded_by_older_code(svc, [(*buy, "2026-11-10")], 500.0)
        assert svc.ledger.cash == 0.0                                  # the $690 lost
        assert _record_from_the_page(client, [sale]).status_code == 200
        assert svc.ledger.cash == pytest.approx(1200.0)
    else:
        if before == "the sale":
            _recorded_by_older_code(svc, [(*sale, "2026-11-10")], 500.0)
        else:
            _recorded_by_older_code(svc, [("TLT", "sell", 10, 80.0, "2026-11-10")], 500.0)
            assert _entered_on_the_portfolio_page(client, "TLT", "sell", 5,
                                                  80.0).status_code == 200
        assert _record_from_the_page(client, [buy]).status_code == 200
    sent = len(outbox)
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["status"] == "awaiting_reconciliation" and res["alerts"] == ["2026-11-09"]
    assert outbox[sent:] == ["[PFM] Action needed: the 2026-11-09 alert's trades"]
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._RECORDED_OLDER and hold["reason"].isascii()
    assert _settled_by_hand(svc, monkeypatch, 510.0).status_code == 200
    svc.pos = 7
    assert jobs.run_daily(svc, now=et("2026-11-11 16:40"))["status"] == "processed"
    assert svc.ledger.cash == pytest.approx(510.0)
    svc.ledger.close()


OLDER_SALE = ("TLT", "sell", 15, 80.0, "2026-11-10")
OLDER_BUY = ("SPY", "buy", 1.7, 700.0, "2026-11-10")


@pytest.mark.parametrize("how,cash", [
    ("in one go", 510.0),
    ("leg by leg, its sale first", 510.0),
    ("leg by leg, its buy first", 1200.0),
    ("its buy alone", 0.0),
    ("its buy, then the sale entered on the Portfolio page", 0.0),
    ("none of it", 500.0)])
def test_whatever_older_code_recorded_for_an_alert_is_taken_at_its_word(outbox, monkeypatch,
                                                                        how, cash):
    """...whereas an alert only the version before this one recorded as
    executed is taken at its word, as that version took it, whatever was
    entered since. Its marker, the fills' date alone, says neither which
    legs it put in, nor what else changed the ledger, nor what a buy it
    recorded beyond the cash lost (it stopped the cash at $0): any reading
    of the ledger misjudges some record — one of none, legs dated two days,
    another alert's fills that day — holding for nothing, or booking legs
    it said weren't made. So it stands auto-record down, nothing booked,
    the cash as that version left it (a sync with your brokerage's cash
    puts it right)."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # emailed, armed
    if how == "in one go":
        _recorded_by_older_code(svc, [OLDER_SALE, OLDER_BUY], 500.0)
    elif how == "leg by leg, its sale first":
        _recorded_by_older_code(svc, [OLDER_SALE], 500.0)
        _recorded_by_older_code(svc, [OLDER_BUY], 1700.0)
    elif how == "leg by leg, its buy first":
        _recorded_by_older_code(svc, [OLDER_BUY], 500.0)               # $690 lost
        _recorded_by_older_code(svc, [OLDER_SALE], 0.0)
    elif how.startswith("its buy"):
        _recorded_by_older_code(svc, [OLDER_BUY], 500.0)
        if how.endswith("Portfolio page"):
            client = _client(monkeypatch, svc)
            assert _entered_on_the_portfolio_page(client, *OLDER_SALE[:4]).status_code == 200
    else:
        _recorded_by_older_code(svc, [], 500.0)       # none of its legs made
    held = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert svc.ledger.positions().set_index("symbol")["quantity"].to_dict() == held
    assert (svc.ledger.cash, svc.ledger.cash_owed) == pytest.approx((cash, 0.0))
    svc.ledger.close()


def test_a_fill_entered_between_two_records_outranks_a_record_without_cash(
        outbox, monkeypatch):
    """Check of the fix (P3): the alert's TLT sale recorded as executed
    without moving cash (the API's adjust_cash off), an AAPL buy entered on
    the Portfolio page, then the SPY buy recorded with its cash. The chain
    kept its first gap, so the hold said the fills were recorded without
    moving cash — not that the ledger was changed otherwise too, the fill
    entered between them. What else changed the ledger comes first."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    client = _client(monkeypatch, svc)
    page = client.get("/api/signals/latest").json()
    assert client.post("/api/trades/executed", json={
        "trades": [{"symbol": "TLT", "side": "sell", "quantity": 15, "price": 80.0}],
        "executed_at": "2026-11-10", "expected_version": page["ledger_version"],
        "alert_session": "2026-11-09", "adjust_cash": False}).status_code == 200
    assert _entered_on_the_portfolio_page(client, "AAPL", "buy", 1, 200.0).status_code == 200
    assert _record_from_the_page(client, [("SPY", "buy", 0.5, 700.0)]).status_code == 200
    assert svc.ledger.cash == pytest.approx(150.0) and svc.ledger.cash_owed == 0.0
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._RECORDED_AMID
    svc.ledger.close()


def test_an_older_alerts_record_holds_too_while_buys_are_owed_for(outbox, monkeypatch):
    """Upgrade: an alert armed and recorded as executed by the version
    before this one (its batch without ledger versions, its marker a date),
    then a buy recorded here beyond the cash, nothing yet to pay for it: the
    older record is taken at its word, but the cash is off by what's owed —
    held, saying so."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    state = load_state()
    state["pending_fills"].pop("ledger_version")                      # armed by older code
    state_mod.save_state(state)
    svc.ledger.record_trades([("TLT", "sell", 15, 80.0, "2026-11-10")], source="suggestion",
                             cash_delta=1200.0,
                             settings={jobs.recorded_key("2026-11-09"): "2026-11-10"})
    svc.ledger.record_trades([("SPY", "buy", 3, 700.0, "2026-11-10")], cash_delta=-2100.0)
    assert svc.ledger.cash == 0.0 and svc.ledger.cash_owed == pytest.approx(400.0)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._recorded_short(400.0)
    svc.ledger.close()


def test_the_alerts_record_says_which_ledger_versions_it_covers():
    """The marker Record as executed writes for an alert: the versions its
    records went from and through, chained while nothing else intervenes —
    and refused (nothing recorded) for a stale form."""
    from core.portfolio import Ledger
    ledger = Ledger(":memory:")

    def mark():
        return json.loads(ledger.get_setting(jobs.recorded_key("2026-11-09")))

    def marker(alert):
        return json.loads(ledger.get_setting(jobs.recorded_key(alert)))

    ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")          # version 1
    assert jobs.record_as_executed(ledger, [("TLT", "sell", 10, 80.0, "2026-11-10")],
                                   alert="2026-11-09", cash_delta=800.0,
                                   expected_version=1) == [2]
    assert mark() == {"at": "2026-11-10", "since": 1, "gap": False, "through": 2,
                      "shares": 10}
    jobs.record_as_executed(ledger, [("TLT", "sell", 5, 80.0, "2026-11-10")],
                            alert="2026-11-09", cash_delta=400.0)
    assert mark() == {"at": "2026-11-10", "since": 1, "gap": False, "through": 3,
                      "shares": 15}
    with pytest.raises(LedgerChanged):
        jobs.record_as_executed(ledger, [("SPY", "buy", 1, 700.0, "2026-11-10")],
                                alert="2026-11-09", cash_delta=-700.0, expected_version=2)
    ledger.record_trade("AAPL", "buy", 1, 200.0, "2026-11-10")         # entered otherwise
    jobs.record_as_executed(ledger, [("SPY", "buy", 1, 700.0, "2026-11-10")],
                            alert="2026-11-09", cash_delta=-700.0)
    assert mark() == {"at": "2026-11-10", "since": 1, "gap": "otherwise", "through": 5,
                      "shares": 16}
    jobs.record_as_executed(ledger, [("SPY", "buy", 1, 700.0, "2026-11-10")],
                            alert="2026-11-12")                        # moving no cash
    assert marker("2026-11-12")["gap"] == "no cash"
    assert marker("2026-11-12")["shares"] == 0                        # moved no cash
    assert ledger.cash == pytest.approx(500.0)
    jobs.record_as_executed(ledger, [("SPY", "buy", 1, 700.0, "2026-11-10")],
                            alert="2026-11-13", cash_delta=-700.0)
    assert ledger.cash == 0.0 and ledger.cash_owed == pytest.approx(200.0)   # owed, not lost
    assert marker("2026-11-13")["gap"] is False                       # the ledger says it
    jobs.record_as_executed(ledger, [("SPY", "sell", 1, 700.0, "2026-11-10")],
                            alert="2026-11-13", cash_delta=700.0)
    assert ledger.cash == pytest.approx(500.0) and ledger.cash_owed == 0.0
    ledger.set_setting(jobs.recorded_key("2026-11-16"), "2026-11-17")  # older code's marker
    version = ledger.trades_version()
    jobs.record_as_executed(ledger, [("SPY", "sell", 1, 700.0, "2026-11-17")],
                            alert="2026-11-16", cash_delta=700.0)
    assert marker("2026-11-16") == {"at": "2026-11-17", "since": None, "gap": "older",
                                    "through": version + 1, "shares": 1}  # can't vouch for it
    jobs.record_as_executed(ledger, [("SPY", "buy", 1, 700.0, "2026-11-17")],
                            alert="2026-11-16")
    assert marker("2026-11-16")["gap"] == "older"                     # outranks no cash...
    ledger.record_trade("AAPL", "sell", 1, 200.0, "2026-11-17")       # entered otherwise
    jobs.record_as_executed(ledger, [("SPY", "sell", 1, 700.0, "2026-11-17")],
                            alert="2026-11-16", cash_delta=700.0)
    assert marker("2026-11-16")["gap"] == "otherwise"                 # ...which this outranks
    jobs.record_as_executed(ledger, [("SPY", "buy", 1, 700.0, "2026-11-18")],
                            alert="2026-11-17")                        # no cash first,
    ledger.record_trade("AAPL", "buy", 1, 200.0, "2026-11-18")        # then a fill between
    jobs.record_as_executed(ledger, [("SPY", "sell", 1, 700.0, "2026-11-18")],
                            alert="2026-11-17", cash_delta=700.0)
    assert marker("2026-11-17")["gap"] == "otherwise"                 # whichever came first


@pytest.mark.parametrize("meanwhile", ["another tab settles it, then a purchase",
                                       "a purchase", "a sync with cash settles it"])
@pytest.mark.parametrize("page_sends_what_it_showed", [True, False])
def test_a_confirmation_overtaken_after_its_check_settles_nothing(
        outbox, monkeypatch, meanwhile, page_sends_what_it_showed):
    """P2: "Nothing more to record" checked that its hold was open, then set
    the cash: paused in between while another confirmation settled the hold
    at $900 and a $100 purchase was recorded, it returned 200 and put the
    cash back to $1,000, the purchased share still in the ledger. That the
    hold is still open, and the ledger and cash it was confirmed against,
    are checked inside the write transaction."""
    from app import main
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=0)      # held, notice sent
    client = _client(monkeypatch, svc)
    status = client.get("/api/alerts/status").json()
    (hold,) = status["needs_reconciliation"]["holds"]
    real, paused = main.open_holds, []

    def checked_then_overtaken(services, state):
        found = real(services, state)
        if not paused:                     # this request pauses here; meanwhile:
            paused.append(True)
            if meanwhile.startswith("another tab"):
                main.confirm_holdings(main.ConfirmIn(hold_id=hold["id"], cash=900.0))
            if meanwhile.startswith("a sync"):
                svc.ledger.sync_positions({"TLT": 20, "AAPL": 1}, {"TLT": 80.0, "AAPL": 200.0},
                                          "2026-11-10", cash=650.0, at=et("2026-11-10 17:00"))
            else:
                svc.ledger.record_trades([("SPY", "buy", 1 / 7, 700.0, "2026-11-10")],
                                         source="suggestion", cash_delta=-100.0)
        return found
    monkeypatch.setattr(main, "open_holds", checked_then_overtaken)
    after = {"another tab settles it, then a purchase": 800.0,
             "a purchase": svc.ledger.cash - 100.0, "a sync with cash settles it": 650.0}
    body = {"hold_id": hold["id"], "cash": 1000.0}
    if page_sends_what_it_showed:
        body |= {"expected_version": status["ledger_version"], "expected_cash": status["cash"]}
    res = client.post("/api/holdings/confirm", json=body)
    assert res.status_code == 409, res.text
    assert ("already settled" in res.json()["detail"]) == (meanwhile != "a purchase")
    assert svc.ledger.cash == pytest.approx(after[meanwhile])
    svc.ledger.close()


def test_a_confirmation_from_a_page_older_than_the_ledger_settles_nothing(outbox, monkeypatch):
    """...and from a tab loaded before a fill was recorded elsewhere: what it
    says (nothing more to record) was said of a ledger that's gone. Reloaded,
    it settles."""
    svc = _held_with_smtp_down(monkeypatch, outbox, fail_times=0)
    client = _client(monkeypatch, svc)
    status = client.get("/api/alerts/status").json()
    (hold,) = status["needs_reconciliation"]["holds"]
    svc.ledger.record_trades([("SPY", "buy", 1 / 7, 700.0, "2026-11-10")],
                             source="suggestion", cash_delta=-100.0)
    res = client.post("/api/holdings/confirm", json={
        "hold_id": hold["id"], "cash": 1000.0,
        "expected_version": status["ledger_version"], "expected_cash": status["cash"]})
    assert res.status_code == 409 and "nothing was settled" in res.json()["detail"]
    assert svc.ledger.cash == pytest.approx(400.0)
    status = client.get("/api/alerts/status").json()                  # reloaded
    assert status["needs_reconciliation"]
    res = client.post("/api/holdings/confirm", json={
        "hold_id": hold["id"], "cash": 380.0,
        "expected_version": status["ledger_version"], "expected_cash": status["cash"]})
    assert res.status_code == 200 and svc.ledger.cash == pytest.approx(380.0)
    svc.ledger.close()


def test_a_decision_built_too_late_to_follow_leaves_its_period_due(outbox):
    """P2: Monday's close came in only at 16:20 on Tuesday: its rebalance,
    the week's decision, was built after its orders' window had ended and
    rightly not sent — but it used up the week, Tuesday's 16:40 run with
    Tuesday's close was quiet, and no rebalance went out. A decision too
    late to follow decides nothing: the next completed close makes it."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)             # Monday's close...
    res = jobs.run_daily(svc, now=et("2026-11-10 16:20"))              # ...in at 16:20 Tuesday
    assert res["status"] == "processed" and res["kind"] == "rebalance"
    st = load_state()
    assert outbox == [] and st["last_alert"]["email"] == "expired"
    assert "last_decision_period" not in st
    assert st["last_report"]["notes"][-1] == (
        "These orders were for Tue Nov 10, and came too late to place: the next close "
        "decides again.")
    svc.pos = 6                                                         # Tuesday's close
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["kind"] == "rebalance" and res["emailed"].startswith("[PFM] Rebalance")
    assert outbox == [res["emailed"]] and "Wed Nov 11" in outbox[0]
    st = load_state()
    assert st["last_decision_period"] == "2026-W46" and "undecided" not in st


@pytest.mark.parametrize("when", ["in time", "too late, email on", "too late, alerts paused"])
def test_orders_that_came_too_late_arent_offered_to_record(outbox, monkeypatch, when):
    """Check of the round: orders built after their window (the Mac woke at
    15:45) go nowhere, and the report says they came too late to place —
    but with alerts paused there was no email to expire, so the Execution
    page pre-selected them, one click from recording trades that weren't
    made. The page is told they came too late, email or not."""
    svc = _real_ledger_services(auto=False)
    if when.endswith("paused"):
        svc.ledger.set_setting("email_enabled", "0")
    at = "2026-11-09 16:40" if when == "in time" else "2026-11-10 15:45"
    assert jobs.run_daily(svc, now=et(at))["kind"] == "rebalance"
    alert = _client(monkeypatch, svc).get("/api/signals/latest").json()["alert"]
    assert alert["late"] is (when != "in time")
    assert alert["email"] == {"in time": "sent", "too late, email on": "expired",
                              "too late, alerts paused": None}[when]
    svc.ledger.close()


@pytest.mark.parametrize("case", ["changed, in time", "changed, after the window",
                                  "the same, after the window"])
def test_orders_a_recompute_changes_after_their_window_arent_offered_to_record(
        outbox, monkeypatch, case):
    """Check of the step (P2, from before it): Monday's close decided in
    time — a hold — and on Tuesday, the optimizer having turned (cash
    added), Recompute signal now made it a rebalance. At 15:45 its orders
    had never been on the page in their window, yet the page pre-selected
    them, saying nothing, one click from recording trades that weren't
    made. Orders a recompute changes after their window read too late, as
    orders built after it do — the hold still decided the week, so nothing
    says the next close decides again. Before the window ends they can
    still be placed, and orders it leaves as they were (alerts paused, the
    same rebalance) were on the page in time."""
    svc = _real_ledger_services(auto=False)
    if case.startswith("the same"):
        svc.ledger.set_setting("email_enabled", "0")
    else:
        svc.action = "hold"
    first = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert first["kind"] == ("rebalance" if case.startswith("the same") else "hold")
    svc.action = "rebalance"
    at = et("2026-11-10 09:00" if case.endswith("in time") else "2026-11-10 15:45")
    real_now = jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or at))
    client = _client(monkeypatch, svc)
    res = client.post("/api/jobs/daily?force=true", json={}).json()
    assert (res["kind"], res["session"]) == ("rebalance", "2026-11-09")
    page = client.get("/api/signals/latest").json()
    assert page["alert"]["late"] is (case == "changed, after the window")
    assert page["alert"]["email"] == (None if case.startswith("the same") else "recomputed")
    assert not any("decides again" in note for note in page["notes"])
    st = load_state()
    assert st["last_decision_period"] == "2026-W46" and "undecided" not in st
    svc.ledger.close()


A, B = 1.0, 1.5     # Monday's orders, and the optimizer's once cash was added


def _optimizer_finds(svc, orders):
    """What the optimizer finds now: a hold, or Monday's orders scaled."""
    svc.action = "hold" if orders == "hold" else "rebalance"
    scale = 1.0 if orders == "hold" else orders

    def suggestions(cash=None):
        out = FakeServices.suggestions(svc, cash)
        out["trades"] = [dict(t, dollars=t["dollars"] * scale, quantity=t["quantity"] * scale)
                         for t in out["trades"]]
        return out
    svc.suggestions = suggestions


@pytest.mark.parametrize("start,steps", [
    # Monday's close, then each Recompute signal now on Tuesday: its time, the
    # orders it finds, and whether the page then says they came too late
    ("hold", [("15:45", B, True), ("15:50", B, True)]),
    (A, [("15:45", B, True), ("15:50", B, True)]),
    (A, [("15:45", B, True), ("15:50", A, False)]),
    (A, [("11:00", B, False), ("15:45", A, False)]),
    (A, [("11:00", B, False), ("15:45", B, False)]),
    (A, [("15:45", "hold", False), ("15:50", A, False)]),
], ids=["twice after the window", "twice after it, alerts paused",
        "back to the orders it offered", "back after a change in the window",
        "the change in the window again", "back after a hold"])
def test_orders_read_late_only_if_the_page_never_offered_them_in_their_window(
        outbox, monkeypatch, start, steps):
    """Check of the step: a recompute's orders were judged late against the
    computation before it, not against what the page offered in their
    window. A second Recompute after the window found its own orders the
    same, and pre-selected again orders the page never offered while they
    could be placed (P2); one going back to Monday's orders — on the page
    all through their window, alerts paused — said they came too late (P3).
    Orders read late only if the page never offered them in their window,
    however many recomputes come after it."""
    svc = _real_ledger_services(auto=False)
    if start != "hold":                    # emailed, they'd stay on the page as sent
        svc.ledger.set_setting("email_enabled", "0")
    _optimizer_finds(svc, start)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["status"] == "processed"
    client = _client(monkeypatch, svc)
    real_now = jobs._now
    shown = None if start == "hold" else A     # a hold leaves the orders before it
    for at, orders, late in steps:
        _optimizer_finds(svc, orders)
        when = et(f"2026-11-10 {at}")
        monkeypatch.setattr(jobs, "_now", lambda now=None, when=when: real_now(now or when))
        res = client.post("/api/jobs/daily?force=true", json={}).json()
        assert (res["status"], res["session"]) == ("processed", "2026-11-09")
        shown = shown if orders == "hold" else orders
        page = client.get("/api/signals/latest").json()
        alert = page["alert"]
        assert [t["dollars"] for t in alert["trades"]] == [-1200.0 * shown, 1200.0 * shown]
        assert alert["late"] is late, at
        # the signal says so too (`pfm daily --show` prints its notes), but not
        # that the next close decides again: the run it repeats decided
        assert [n for n in page["notes"] if "too late" in n] == (
            [LATE_RECOMPUTE] if late and orders != "hold" else []), at
    svc.ledger.close()


LATE_RECOMPUTE = "These orders were for Tue Nov 10, and came too late to place."


@pytest.mark.parametrize("email,times", [("sent", ("10:00", "10:05")),
                                         ("queued", ("10:00", "10:05")),
                                         ("sent", ("15:45", "15:50"))],
                         ids=["sent", "queued", "sent, both after their window"])
def test_a_recompute_back_to_the_emailed_orders_reads_as_their_email(outbox, monkeypatch,
                                                                     email, times):
    """Check of 066d733 (P3): Monday's alert emailed, or queued; Recompute
    signal now found other orders (the alert kept, as it should be), then
    Monday's own orders again. The signal said "recomputed after the alert:
    these orders were not emailed" over the very orders the email carried,
    and the Orders section below said they were. Orders equal to those of
    the alert on the page are its delivery, as the same orders twice are:
    they read as its email does, and a retry that lands later updates both.
    After their window, the other orders came too late to place; Monday's,
    put back, were offered in it: not late, and still the email's."""
    svc = _real_ledger_services(auto=False)
    if email == "queued":
        _failing_then(monkeypatch, outbox, fail_times=99)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
    client = _client(monkeypatch, svc)
    real_now = jobs._now
    for at, orders in zip(times, (B, A)):
        _optimizer_finds(svc, orders)
        when = et(f"2026-11-10 {at}")
        monkeypatch.setattr(jobs, "_now", lambda now=None, when=when: real_now(now or when))
        assert client.post("/api/jobs/daily?force=true", json={}).json()["status"] == "processed"
        page = client.get("/api/signals/latest").json()
        assert page["alert"]["email"] == email, at                     # the alert kept
        assert page["alert"]["late"] is False, at                      # offered in time
        assert page["email"] == (email if orders == A else "recomputed"), at
        late = at > "15:30" and orders == B
        assert [n for n in page["notes"] if "too late" in n] == (
            [LATE_RECOMPUTE] if late else []), at
    if email == "queued":
        _failing_then(monkeypatch, outbox, fail_times=0)                # SMTP back
        jobs.run_daily(svc, now=et("2026-11-10 10:30"))
        page = client.get("/api/signals/latest").json()
        assert outbox == [REBALANCE_TUE]
        assert page["email"] == page["alert"]["email"] == "sent"
    svc.ledger.close()


@pytest.mark.parametrize("email", ["sent", "queued"])
def test_orders_older_code_saved_as_recomputed_read_as_the_alerts_email_again(outbox,
                                                                              monkeypatch,
                                                                              email):
    """Check of 214cc1f (P3): code before it compared a recompute only with
    the report before it, so Monday's orders recomputed into others and back
    were saved as recomputed (not emailed) under an id of their own, the
    alert on the page still carrying the email. A recompute finding them
    again matched that report first and went on saying they weren't
    emailed, under the Orders section saying they were; a retry landing
    later updated only the alert. The alert on the page is the email's own
    record, so it is checked first: they read as its email again."""
    svc = _real_ledger_services(auto=False)
    if email == "queued":
        _failing_then(monkeypatch, outbox, fail_times=99)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    client = _client(monkeypatch, svc)
    real_now = jobs._now
    for at, orders in (("10:00", B), ("10:05", A), ("10:10", A)):
        _optimizer_finds(svc, orders)
        when = et(f"2026-11-10 {at}")
        monkeypatch.setattr(jobs, "_now", lambda now=None, when=when: real_now(now or when))
        assert client.post("/api/jobs/daily?force=true", json={}).json()["status"] == "processed"
        if at == "10:05":                       # as older code saved Monday's orders back
            st = load_state()
            st["last_report_meta"].update(email="recomputed", id="older-code-id")
            state_mod.save_state(st)
    page = client.get("/api/signals/latest").json()
    assert page["email"] == page["alert"]["email"] == email
    st = load_state()
    assert st["last_report_meta"]["id"] == st["last_alert"]["id"]
    if email == "queued":
        _failing_then(monkeypatch, outbox, fail_times=0)                # SMTP back
        jobs.run_daily(svc, now=et("2026-11-10 10:30"))
        page = client.get("/api/signals/latest").json()
        assert outbox == [REBALANCE_TUE]
        assert page["email"] == page["alert"]["email"] == "sent"
    svc.ledger.close()


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
def test_pfm_daily_show_says_a_recomputes_orders_came_too_late(outbox, monkeypatch, capsys,
                                                               up):
    """Check of 7502033: Monday's close decided a hold; at 15:45 Tuesday,
    the optimizer having turned, `pfm daily --force --show` printed the
    recomputed orders with their window and "After trading, record the
    fills", while the page said they came too late to place."""
    svc = _real_ledger_services(auto=False)
    svc.action = "hold"
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "hold"
    svc.action = "rebalance"
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    out = pfm("2026-11-10 15:45", "daily", "--force", "--show")
    assert "ORDERS" in out and f"Note: {LATE_RECOMPUTE}" in out
    assert "decides again" not in out
    svc.ledger.close()


def _as_older_code_left_it():
    """Neither the late flag nor the orders offered in time, as e59ec07 left
    the state (7502033 flagged only a late alert)."""
    st = load_state()
    st.pop("shown_in_time")
    st["last_alert"].pop("late")
    state_mod.save_state(st)


@pytest.mark.parametrize("when", ["in time", "too late", "built across the deadline",
                                  "built in the deadline's first second"])
def test_orders_older_code_saved_too_late_still_read_late(
        outbox, monkeypatch, when):
    """Check of 7502033 (P2): older code flagged no alert late. Monday's
    close it processed at 15:45 Tuesday with alerts paused had its orders
    pre-selected after upgrading — under its note saying they came too late
    to place, and until a newer alert, quiet closes in between. An alert
    saved without the flag reads late if it was computed after its
    deadline — or, check of 066d733 (P2), if its own note says its orders
    came too late: older code judged that by when the alert was issued,
    after the build, so one whose build began before 15:30 (the Mac asleep
    mid-build) or in its first second (computed when kept to the second)
    still read in time."""
    svc = _real_ledger_services(auto=False)
    svc.ledger.set_setting("email_enabled", "0")
    wall = {"t": 0.0}
    monkeypatch.setattr(jobs, "_wall_seconds", lambda: wall["t"])
    if when == "built across the deadline":
        build = jobs.build_report

        def asleep_mid_build(*args, **kw):
            report = build(*args, **kw)
            wall["t"] += 120
            return report
        monkeypatch.setattr(jobs, "build_report", asleep_mid_build)
    at = {"in time": et("2026-11-09 16:40"), "too late": et("2026-11-10 15:45"),
          "built across the deadline": et("2026-11-10 15:29"),
          "built in the deadline's first second": et("2026-11-10 15:30")
          + timedelta(milliseconds=400)}[when]
    assert jobs.run_daily(svc, now=at)["kind"] == "rebalance"
    late = when != "in time"
    assert load_state()["last_alert"]["late"] is late           # as this version judges it
    _as_older_code_left_it()
    client = _client(monkeypatch, svc)
    assert client.get("/api/signals/latest").json()["alert"]["late"] is late
    svc.action, svc.pos = "hold", 6       # Tuesday's close: decides again if Monday's didn't
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["kind"] == (
        "hold" if late else "quiet")
    alert = client.get("/api/signals/latest").json()["alert"]
    assert (alert["session"], alert["late"]) == ("2026-11-09", late)
    svc.ledger.close()


@pytest.mark.parametrize("orders", [A, B])
def test_a_recompute_after_upgrading_takes_the_orders_on_the_page_as_offered_in_time(
        outbox, monkeypatch, orders):
    """The version before this one kept no record of the orders the page
    offered in their window: a recompute after it, of a session that version
    processed in time, takes the orders on the page as offered then — the
    same orders don't read late, others do."""
    svc = _real_ledger_services(auto=False)
    svc.ledger.set_setting("email_enabled", "0")
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
    _as_older_code_left_it()
    _optimizer_finds(svc, orders)
    when = et("2026-11-10 15:45")
    real_now = jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or when))
    client = _client(monkeypatch, svc)
    assert client.post("/api/jobs/daily?force=true", json={}).json()["status"] == "processed"
    assert client.get("/api/signals/latest").json()["alert"]["late"] is (orders == B)
    svc.ledger.close()


def _monthly(states, start="2026-11-02", action="rebalance"):
    """The live config: monthly decisions, the regime trigger on."""
    from dataclasses import replace
    svc = FakeServices(regime_path(states, start=start), action=action)
    svc.cfg = replace(svc.cfg, rebalance_frequency="monthly")
    return svc


def _close(svc, day):
    """The newest final close the refresh finds is ``day``'s."""
    svc.pos = svc.mp.index.get_loc(pd.Timestamp(day))


def _november_decided(svc):
    _close(svc, "2026-11-02")
    assert jobs.run_daily(svc, now=et("2026-11-02 16:40"))["kind"] == svc.action
    _close(svc, "2026-11-30")
    assert jobs.run_daily(svc, now=et("2026-11-30 16:40"))["kind"] == "quiet"


DEC_3 = "[PFM] Rebalance: 2 trades for Thu Dec 3 · market BULL"


def test_the_months_first_rebalance_built_too_late_goes_out_with_the_next_close(outbox):
    """P2, as reported: Dec 1's close, December's first, came in at 16:20 on
    Dec 2, after its orders' window — rightly not sent, but December was
    decided, the 16:40 run with Dec 2's close was quiet, and no rebalance
    went out. December's decision is now made by Dec 2's close."""
    svc = _monthly(["bull"] * 30)
    _november_decided(svc)
    sent = len(outbox)
    _close(svc, "2026-12-01")
    res = jobs.run_daily(svc, now=et("2026-12-02 16:20"))
    assert (res["session"], res["kind"], res["emailed"]) == ("2026-12-01", "rebalance", None)
    assert outbox[sent:] == [] and load_state()["last_decision_period"] == "2026-11"
    _close(svc, "2026-12-02")
    res = jobs.run_daily(svc, now=et("2026-12-02 16:40"))
    assert (res["session"], res["kind"]) == ("2026-12-02", "rebalance")
    assert outbox[sent:] == [DEC_3] and load_state()["last_decision_period"] == "2026-12"


def test_an_urgent_alert_built_too_late_leaves_the_trigger_due(outbox):
    """The same for the regime trigger: the market flipped at Dec 2's close,
    processed at 16:20 on Dec 3 — its urgent orders were for Dec 3, closed.
    A flip fires on one close only: the next run, looking for it after Dec 2
    only, was quiet. The trigger is looked for since the last close that
    decided."""
    svc = _monthly(["bull"] * 22 + ["bear"] * 8)                       # bear from Wed Dec 2
    _november_decided(svc)
    _close(svc, "2026-12-01")
    assert jobs.run_daily(svc, now=et("2026-12-01 16:40"))["kind"] == "rebalance"
    sent = len(outbox)
    _close(svc, "2026-12-02")
    res = jobs.run_daily(svc, now=et("2026-12-03 16:20"))              # the Mac woke at 16:20
    assert (res["session"], res["kind"]) == ("2026-12-02", "urgent") and outbox[sent:] == []
    _close(svc, "2026-12-03")
    res = jobs.run_daily(svc, now=et("2026-12-03 16:40"))
    assert (res["session"], res["kind"]) == ("2026-12-03", "urgent")
    assert outbox[sent:] == [("[PFM] URGENT: market regime flipped to BEAR — 2 trades for "
                              "Fri Dec 4")]


def test_a_decision_built_after_an_early_close_is_made_by_that_days_close(outbox):
    """July 2, 2029 is July's first session; its orders are for Tuesday July
    3, an early close (window to 12:30). Processed at 14:00 that day, it is
    made by July 3's close instead (orders for Thursday July 5)."""
    svc = _monthly(["bull"] * 10, start="2029-06-25")
    _close(svc, "2029-06-25")
    assert jobs.run_daily(svc, now=et("2029-06-25 16:40"))["kind"] == "rebalance"
    _close(svc, "2029-06-29")
    assert jobs.run_daily(svc, now=et("2029-06-29 16:40"))["kind"] == "quiet"
    sent = len(outbox)
    _close(svc, "2029-07-02")
    res = jobs.run_daily(svc, now=et("2029-07-03 14:00"))
    assert (res["session"], res["kind"]) == ("2029-07-02", "rebalance") and outbox[sent:] == []
    _close(svc, "2029-07-03")
    assert jobs.run_daily(svc, now=et("2029-07-03 16:40"))["kind"] == "rebalance"
    assert outbox[sent:] == ["[PFM] Rebalance: 2 trades for Thu Jul 5 · market BULL"]


def test_closes_processed_too_late_two_days_running_leave_the_decision_to_the_next(outbox):
    """The Mac wakes at 16:20 and sleeps again before 16:35, two days
    running: the decision stays due through both, and goes out with the
    first close processed in time."""
    svc = _monthly(["bull"] * 30)
    _november_decided(svc)
    sent = len(outbox)
    for day, woke in (("2026-12-01", "2026-12-02 16:20"), ("2026-12-02", "2026-12-03 16:20")):
        _close(svc, day)
        assert jobs.run_daily(svc, now=et(woke))["kind"] == "rebalance"
        assert load_state()["undecided"] == {"last_processed": "2026-11-30",
                                             "last_period": "2026-11"}
    _close(svc, "2026-12-03")
    assert jobs.run_daily(svc, now=et("2026-12-03 16:40"))["kind"] == "rebalance"
    assert outbox[sent:] == ["[PFM] Rebalance: 2 trades for Fri Dec 4 · market BULL"]
    st = load_state()
    assert st["last_decision_period"] == "2026-12" and "undecided" not in st


def test_a_decision_too_late_to_follow_decides_nothing_without_email_either(
        outbox, monkeypatch):
    """Email unconfigured: nothing to expire, but the orders on the page came
    after their window — the next close decides."""
    monkeypatch.setattr(notify, "configured", lambda: False)
    svc = _monthly(["bull"] * 30)
    _november_decided(svc)
    _close(svc, "2026-12-01")
    assert jobs.run_daily(svc, now=et("2026-12-02 16:20"))["kind"] == "rebalance"
    _close(svc, "2026-12-02")
    assert jobs.run_daily(svc, now=et("2026-12-02 16:40"))["kind"] == "rebalance"
    assert load_state()["last_decision_period"] == "2026-12"


def test_a_recompute_of_a_decision_too_late_to_follow_leaves_it_due(outbox):
    svc = _monthly(["bull"] * 30)
    _november_decided(svc)
    _close(svc, "2026-12-01")
    jobs.run_daily(svc, now=et("2026-12-02 16:20"))
    res = jobs.run_daily(svc, force=True, now=et("2026-12-02 16:30"))
    assert (res["session"], res["kind"], res["emailed"]) == ("2026-12-01", "rebalance", None)
    st = load_state()
    assert st["last_report_meta"]["email"] == "expired"
    assert st["last_report"]["notes"][-1].endswith("the next close decides again.")
    sent = len(outbox)
    _close(svc, "2026-12-02")
    assert jobs.run_daily(svc, now=et("2026-12-02 16:40"))["kind"] == "rebalance"
    assert outbox[sent:] == [DEC_3]


def test_a_preview_of_a_decision_too_late_to_follow_says_so_and_uses_up_nothing(
        outbox, monkeypatch, capsys):
    svc = _monthly(["bull"] * 30)
    _november_decided(svc)
    _close(svc, "2026-12-01")
    out = _pfm(monkeypatch, capsys, svc)("2026-12-02 16:20", "daily", "--no-email", "--show")
    assert '"preview"' in out and "the next close decides again." in out
    st = load_state()
    assert st["last_processed_session"] == "2026-11-30" and "undecided" not in st


def test_a_hold_decision_built_late_still_decides_the_period(outbox):
    """Guard: a decision-day "hold" orders nothing, so nothing expires: its
    check-in goes out, and the period is decided."""
    svc = _monthly(["bull"] * 30, action="hold")
    _november_decided(svc)
    sent = len(outbox)
    _close(svc, "2026-12-01")
    assert jobs.run_daily(svc, now=et("2026-12-02 16:20"))["kind"] == "hold"
    assert outbox[sent:] == ["[PFM] Check-in: no trades needed · market BULL"]
    svc.action = "rebalance"
    _close(svc, "2026-12-02")
    assert jobs.run_daily(svc, now=et("2026-12-02 16:40"))["kind"] == "quiet"


def test_an_alert_built_in_time_then_stuck_in_the_queue_still_decides(outbox, monkeypatch):
    """Guard: built in time, its email failed until its window passed — but
    its orders were on the Execution page in time ("being retried"), and you
    may have placed them from there: it decided the period."""
    svc = _monthly(["bull"] * 30)
    _november_decided(svc)
    _failing_then(monkeypatch, outbox, fail_times=10**6)
    sent = len(outbox)
    _close(svc, "2026-12-01")
    assert jobs.run_daily(svc, now=et("2026-12-01 16:40"))["kind"] == "rebalance"
    _failing_then(monkeypatch, outbox, fail_times=0)
    _close(svc, "2026-12-02")
    assert jobs.run_daily(svc, now=et("2026-12-02 16:40"))["kind"] == "quiet"
    assert outbox[sent:] == []
    st = load_state()
    assert st["last_alert"]["email"] == "expired" and st["last_decision_period"] == "2026-12"


def test_a_recompute_after_the_window_never_reopens_a_decision_that_went_out(outbox):
    """Guard: Recompute signal now at 16:20 the next day recomputes a session
    whose alert went out in time: nothing reopens."""
    svc = _monthly(["bull"] * 30)
    _november_decided(svc)
    _close(svc, "2026-12-01")
    jobs.run_daily(svc, now=et("2026-12-01 16:40"))
    sent = len(outbox)
    res = jobs.run_daily(svc, force=True, now=et("2026-12-02 16:20"))
    assert (res["session"], res["kind"], res["emailed"]) == ("2026-12-01", "rebalance", None)
    assert not any("decides again" in n for n in load_state()["last_report"]["notes"])
    _close(svc, "2026-12-02")
    assert jobs.run_daily(svc, now=et("2026-12-02 16:40"))["kind"] == "quiet"
    assert outbox[sent:] == []


def _ledger_services_from(start, upto):
    from core.portfolio import Ledger
    svc = FakeServices(regime_path(["bull"] * 10, start=start), upto=upto)
    svc.ledger = Ledger(":memory:")
    svc.ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")
    svc.ledger.set_cash(500.0)
    svc.ledger.set_setting("auto_record_fills", "1")
    return svc


@pytest.mark.parametrize("start, upto, alert, back, window_end", [
    ("2026-11-16", 7, "2026-11-25", "2026-11-27 12:45", "2026-11-27T12:30:00-05:00"),
    ("2026-11-02", 5, "2026-11-09", "2026-11-10 15:45", "2026-11-10T15:30:00-05:00")])
def test_a_trade_alert_isnt_sent_or_armed_after_its_window(
        outbox, monkeypatch, start, upto, alert, back, window_end):
    """P2: the early-close alert says to trade by 12:30 ET, but its retry
    ran until the 13:00 close: SMTP back at 12:45, the job sent the expired
    window verbatim and armed auto-record, which booked fills nobody was
    told in time to make. Retrying and arming end with the advised window
    (15:30, or 12:30 on an early close), not the close."""
    svc = _ledger_services_from(start, upto)
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et(f"{alert} 16:40"))                      # queued
    assert load_state()["pending_email"]["deadline"] == window_end
    jobs.run_daily(svc, now=et(back))                                  # SMTP back: too late
    st = load_state()
    assert outbox == [] and "pending_email" not in st and "pending_fills" not in st
    assert st["last_alert"]["email"] == "expired"
    svc.ledger.close()


def test_an_urgent_alert_still_goes_until_the_close(outbox, monkeypatch):
    """...whereas an urgent alert advises marketable orders "near the open",
    with no window, placed any time the market is open: back at 12:45 on the
    early close, it goes and arms auto-record."""
    from core.calendar import is_trading_day
    days = pd.DatetimeIndex([d for d in pd.bdate_range("2026-11-16", "2026-12-11")
                             if is_trading_day(d.date())])
    bear = [0.95 if d >= pd.Timestamp("2026-11-25") else 0.05 for d in days]
    probs = pd.DataFrame({"bull": [1 - b for b in bear], "bear": bear}, index=days)
    svc = FakeServices(probs, upto=days.get_loc(pd.Timestamp("2026-11-23")))
    assert jobs.run_daily(svc, now=et("2026-11-23 16:40"))["kind"] == "rebalance"
    svc.pos += 1
    assert jobs.run_daily(svc, now=et("2026-11-24 16:40"))["kind"] == "quiet"
    _failing_then(monkeypatch, outbox, fail_times=1)
    svc.pos += 1
    sent = len(outbox)
    assert jobs.run_daily(svc, now=et("2026-11-25 16:40"))["kind"] == "urgent"
    assert load_state()["pending_email"]["deadline"] == "2026-11-27T13:00:00-05:00"
    jobs.run_daily(svc, now=et("2026-11-27 12:45"))
    assert outbox[sent:] == [
        "[PFM] URGENT: market regime flipped to BEAR — 2 trades for Fri Nov 27"]
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-25"


def test_an_alert_queued_by_older_code_with_its_close_expires_at_its_window(outbox):
    """Upgrade: one queued before carries its orders' close as its deadline;
    the retry works a trade alert's out afresh, so it isn't sent (and armed)
    at 15:45."""
    svc = _real_ledger_services(auto=True)
    state_mod.save_state({"last_processed_session": "2026-11-09", "pending_email": {
        "subject": REBALANCE_TUE, "text": "t", "html": None, "kind": "rebalance",
        "session": "2026-11-09", "queued_at": "2026-11-09T16:40:00-05:00",
        "deadline": "2026-11-10T16:00:00-05:00",
        "fills": {"alert_session": "2026-11-09", "trades": [],
                  "ledger_version": svc.ledger.trades_version(), "confirmations": 0},
        "report_id": "r1", "holds": None}})
    jobs.run_daily(svc, now=et("2026-11-10 15:45"))
    st = load_state()
    assert outbox == [] and "pending_email" not in st and "pending_fills" not in st
    svc.ledger.close()


@pytest.mark.parametrize("sync", ["in sync", "adjusting"])
def test_a_sync_after_the_window_but_before_the_close_doesnt_settle_the_alert(outbox, sync):
    """The deadline that moved is the alert's (sending, arming): its orders
    can still be placed until the close, so a complete brokerage sync at
    15:45 says nothing of trades made by 16:00: it doesn't settle the
    alert. Its cash, set once they could be made, may include some made
    before it (its share counts may not show them: the dialog starts from
    the ledger's), so it holds them, whether or not it adjusted a share
    (check of 1379039, revision F1: in sync, auto-record booked them by
    their net on top of it)."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # in time, armed
    holdings = {"TLT": 20} if sync == "in sync" else {"TLT": 20.05}
    svc.ledger.sync_positions(holdings, {"TLT": 80.0}, "2026-11-10", cash=500.0,
                              at=et("2026-11-10 15:45"))
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["status"] == "awaiting_reconciliation" and _auto_days(svc) == []
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == (jobs._CASH_SET_SINCE if sync == "in sync" else jobs._UNKNOWN)
    svc.ledger.close()


@pytest.mark.parametrize("outage, what", [
    ("no new close", "closing-price download"),
    ("an unrelated close is missing", "closing-price download"),
    ("the models aren't ready", "model refit"),
    ("the refresh fails", "daily update")])
def test_a_hold_gets_its_reminder_whatever_else_is_missing(outbox, monkeypatch, outage, what):
    """P2: orders were on hold, and a price outage unrelated to the hold
    lasted into the morning: the run stopped at the prices, and the hold got
    only the price problem, not its reminder. What the alerts already sent
    are owed comes first, on its own inputs: each morning the hold's
    reminder — and the outage is still reported, on its own clock."""
    svc = _held_since_monday(monkeypatch)                               # held Mon 11-16
    jobs.run_daily(svc, now=et("2026-11-17 06:20"))                    # Tuesday's reminder
    assert outbox[-1] == "[PFM] Waiting for you: orders on hold"
    if outage == "an unrelated close is missing":
        svc.pos, svc.missing = 11, ["GLD"]
    elif outage == "the models aren't ready":
        svc.pos, svc.ready = 11, False
    elif outage == "the refresh fails":
        svc.refresh_error = ConnectionError("yahoo unreachable")
    jobs.run_daily(svc, now=et("2026-11-17 16:40"))
    sent = len(outbox)
    jobs.run_daily(svc, now=et("2026-11-18 06:20"))                    # Wednesday morning
    assert outbox[sent:] == ["[PFM] Waiting for you: orders on hold",
                             f"[PFM] Problem: {what} failed"]
    svc.ledger.close()


def test_a_hold_found_during_an_outage_is_noticed_at_once(outbox, monkeypatch):
    """Auto-record gives up on a batch (its fill close never came) on a run
    that finds an unrelated close missing: its notice goes at once."""
    svc = _alert_then_no_tuesday_close(monkeypatch)                    # waiting since Fri
    svc.pos, svc.missing = 10, ["GLD"]                                  # Monday: patience spent
    sent = len(outbox)
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "incomplete_closes"
    assert outbox[sent:] == ["[PFM] Action needed: the 2026-11-09 alert's trades"]
    svc.ledger.close()


def _failure_shown(monkeypatch, svc):
    """What the Execution page's failure banner shows: the last error, unless
    it is a hold (that waits for you; the page says so on its own)."""
    from asgi import ASGIClient

    from app import main
    monkeypatch.setattr(main, "services", svc)
    err = ASGIClient(main.app).get("/api/alerts/status").json()["last_error"]
    return None if not err or err.get("waits_for_you") else err["what"]


@pytest.mark.parametrize("outage, what", [
    ("no new close", "closing-price download"),
    ("an unrelated close is missing", "closing-price download"),
    ("the models aren't ready", "model refit")])
def test_an_outage_still_going_on_stays_in_view_while_orders_are_on_hold(
        outbox, monkeypatch, capsys, outage, what):
    """Check of the fix: holds are served before the checks for new orders
    now, and the hold took the last error's place there — so an outage still
    going on dropped off `pfm status` and the Execution page from the next
    close until the next morning, and for good if you settled the hold that
    evening. A hold takes an error's place only once a run outlives it."""
    svc = _held_since_monday(monkeypatch)                               # held Mon 11-16
    jobs.run_daily(svc, now=et("2026-11-17 06:20"))                    # Tuesday's reminder
    if outage == "an unrelated close is missing":
        svc.pos, svc.missing = 11, ["GLD"]
    elif outage == "the models aren't ready":
        svc.pos, svc.ready = 11, False
    jobs.run_daily(svc, now=et("2026-11-17 16:40"))
    jobs.run_daily(svc, now=et("2026-11-18 06:20"))                    # reported
    assert outbox[-1] == f"[PFM] Problem: {what} failed"
    pfm = _pfm(monkeypatch, capsys, svc)
    jobs.run_daily(svc, now=et("2026-11-18 16:40"))                    # still going on
    out = pfm("2026-11-18 17:00", "status")
    assert "WAITING FOR YOU" in out and "LAST ERROR" in out and what in out
    assert _failure_shown(monkeypatch, svc) == what
    assert _settled_by_hand(svc, monkeypatch, 500.0).status_code == 200
    jobs.run_daily(svc, now=et("2026-11-18 17:45"))
    out = pfm("2026-11-18 17:50", "status")
    assert "WAITING FOR YOU" not in out and "LAST ERROR" in out and what in out
    assert _failure_shown(monkeypatch, svc) == what
    svc.ledger.close()


def test_an_outage_a_run_outlives_gives_way_to_the_hold(outbox, monkeypatch, capsys):
    """...and once a run gets past what new orders need, the outage is over:
    the hold takes its place, as before."""
    svc = _held_since_monday(monkeypatch)
    jobs.run_daily(svc, now=et("2026-11-17 06:20"))
    svc.pos, svc.ready = 11, False
    jobs.run_daily(svc, now=et("2026-11-17 16:40"))
    jobs.run_daily(svc, now=et("2026-11-18 06:20"))
    assert outbox[-1] == "[PFM] Problem: model refit failed"
    svc.ready = True                                                    # refitted
    assert jobs.run_daily(svc, now=et("2026-11-18 08:00"))["status"] == "awaiting_reconciliation"
    out = _pfm(monkeypatch, capsys, svc)("2026-11-18 08:05", "status")
    assert "WAITING FOR YOU" in out and "LAST ERROR" not in out
    assert _failure_shown(monkeypatch, svc) is None
    svc.ledger.close()


def test_due_fills_are_booked_while_new_orders_wait_for_other_closes(outbox):
    """P2: Tuesday's SPY and TLT closes were in, but the T-bill quote was
    missing: the run stopped at the missing decision input before
    auto-record, and Monday's alert's fills stayed unbooked. A batch is
    booked on its own fill session's closes first; only new orders wait for
    the rest. A preview still books nothing."""
    svc = _real_ledger_services(auto=True)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # alert, armed
    svc.missing = ["^IRX"]
    svc.pos = 6
    res = jobs.run_daily(svc, send=False, now=et("2026-11-10 16:40"))   # pfm daily --no-email
    assert res["status"] == "incomplete_closes" and svc.ledger.position_quantity("SPY") == 0
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res == {"status": "incomplete_closes", "session": "2026-11-10",
                   "missing": ["^IRX"]}
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == pytest.approx({"TLT": 5.0, "SPY": 1200 / 700})
    assert load_state()["last_auto_record"]["count"] == 2
    svc.missing = []
    assert jobs.run_daily(svc, now=et("2026-11-10 17:45"))["status"] == "processed"
    assert load_state()["last_report"]["notes"][0].startswith("Auto-recorded 2 trades")
    svc.ledger.close()
