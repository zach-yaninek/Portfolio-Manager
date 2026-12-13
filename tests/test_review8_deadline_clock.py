"""Review 6210881422, comment 4816961869 (P1): recheck the actual deadline
immediately before SMTP.

Both send paths judged a trade alert's deadline on a time sampled before a
ledger read, the email's rendering, or a sleep — the first send on the time
the run issued the alert, a retry on the time the run started — and _deliver
restarted a clock from that time, so the delivery was recorded at it too.
Started at 15:29 ET for a 15:30 cutoff with a two-minute pause on either
path, SMTP was called after 15:31, the app recorded 15:29, and auto-record
armed; a longer pause passed the close as well (an urgent alert's deadline).

Delivery runs on the live job clock: a trade alert's deadline is checked on
it immediately before SMTP, and what a delivery records (last_email.at, the
once-a-day clocks, a hold's notified_at, whether auto-record is armed) is
when the email went out. A new alert whose deadline passes before it can be
handed to SMTP came too late to place, like one built after it: never sent
nor armed, and it decides nothing — the next close decides again.
"""

from datetime import datetime

import pytest
import test_jobs
from fakes import FakeServices, regime_path
from test_jobs import (
    REBALANCE_TUE,
    _alert_then_no_tuesday_close,
    _bull_then_bear_ledger,
    _client,
    _failing_then,
    _queued_by_older_code,
    _real_ledger_services,
    et,
)

import app.state as state_mod
from app import jobs, notify
from app.state import load_state
from core.calendar import ET

# test_jobs' outbox: the state file and lock in tmp_path, email captured
outbox = pytest.fixture(test_jobs.outbox.__wrapped__)

URGENT_THU = "[PFM] URGENT: market regime flipped to BEAR — 2 trades for Thu Nov 12"


def _late(day: str) -> str:
    return (f"These orders were for {day}, and came too late to place: the next close "
            "decides again.")


def _wall_clock(monkeypatch, start: datetime) -> dict:
    """The clock the job clock reads (_wall_seconds: what time.time() would
    say), set to ``start``; each SMTP call is logged with the true time it
    was made (``smtp``) — SMTP works from here on."""
    wall = {"t": start.timestamp(), "smtp": []}
    monkeypatch.setattr(jobs, "_wall_seconds", lambda: wall["t"])

    def send(subject, text, html=None, **kw):
        wall["smtp"].append((datetime.fromtimestamp(wall["t"], ET).isoformat(), subject))
    monkeypatch.setattr(notify, "send_email", send)
    return wall


def _pause(monkeypatch, wall, obj, name, minutes, after=None):
    """The first call of ``obj.name`` (made once ``after`` holds something,
    if given) takes ``minutes``: the Mac asleep, a slow disk or keychain."""
    real, paused = getattr(obj, name), []

    def slow(*args, **kw):
        if not paused and (after is None or after):
            paused.append(True)
            wall["t"] += minutes * 60
        return real(*args, **kw)
    monkeypatch.setattr(obj, name, slow)


def _rendered(monkeypatch) -> list:
    """Whether the run has rendered its email yet (one entry per render)."""
    renders, real = [], jobs.render_email

    def render(report):
        renders.append(report.session)
        return real(report)
    monkeypatch.setattr(jobs, "render_email", render)
    return renders


def _held_up(monkeypatch, wall, svc, path, where, minutes):
    """Hold the run up ``minutes`` between the time it samples and SMTP:
    while it renders the alert's email (first send), reads the ledger (for
    the email's fills, after rendering it; for a retry, the withdrawal
    check's read), or looks up the SMTP settings (the keychain)."""
    if where == "rendering the email":
        _pause(monkeypatch, wall, jobs, "render_email", minutes)
    elif where == "reading the ledger" and path == "first send":
        _pause(monkeypatch, wall, svc.ledger, "holdings_confirmations", minutes,
               after=_rendered(monkeypatch))
    elif where == "reading the ledger":
        _pause(monkeypatch, wall, svc.ledger, "trades_version", minutes)
    else:
        _pause(monkeypatch, wall, notify, "configured", minutes)


def _queued_monday(monkeypatch, outbox):
    """Monday's rebalance (sell TLT $1,200, buy SPY $1,200; orders for
    Tuesday, window to 15:30) couldn't be sent: SMTP was down."""
    svc = _real_ledger_services(auto=True)
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] is None
    assert load_state()["pending_email"]["subject"] == REBALANCE_TUE
    return svc


def _wednesdays_flip(monkeypatch, outbox, queued):
    """Monday's rebalance sent and booked; the market flipped at Wednesday's
    close: an urgent alert, its orders for Thursday — its deadline the
    close. ``queued``: its run (Wed 16:40) couldn't send it. Else the
    caller's run builds it."""
    svc = _bull_then_bear_ledger()
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["kind"] == "quiet"
    assert svc.ledger.position_quantity("SPY") > 0                      # Monday's booked
    svc.pos = 7
    if queued:
        _failing_then(monkeypatch, outbox, fail_times=1)
        assert jobs.run_daily(svc, now=et("2026-11-11 16:40"))["kind"] == "urgent"
        assert load_state()["pending_email"]["subject"] == URGENT_THU
    return svc


def _never_sent(svc, monkeypatch, wall, res, alert, before):
    """What an alert whose deadline passed before SMTP leaves: no SMTP call
    for it, no delivery recorded, nothing armed — and the page says its email
    expired, and that auto-record won't book it."""
    st = load_state()
    assert wall["smtp"] == []                       # never handed to SMTP after it
    assert "email_sent" not in res and res.get("emailed") is None
    assert st.get("last_email") == before
    assert "pending_email" not in st
    assert alert not in {b["alert_session"]
                         for b in [st.get("pending_fills"), *st.get("queued_fills", [])] if b}
    assert st["last_alert"]["report"]["session"] == alert
    assert st["last_alert"]["email"] == st["last_report_meta"]["email"] == "expired"
    page = _client(monkeypatch, svc).get("/api/signals/latest").json()
    assert page["alert"]["email"] == "expired" and page["alert"]["auto_record"] is False
    return st, page


# ------------------------------------------- the reviewer's case: 15:29, two minutes


@pytest.mark.parametrize("where", ["rendering the email", "reading the ledger",
                                   "looking up the SMTP settings"])
def test_a_new_alert_held_up_past_its_window_is_never_sent(outbox, monkeypatch, where):
    """The first send: Monday's close processed at 15:29 Tuesday (the Mac
    woke then), its orders' window ending at 15:30. The run issued the alert
    at 15:29 and judged the deadline there; held up two minutes before SMTP,
    it emailed at 15:31, recorded 15:29 and armed auto-record. Checked on the
    live clock immediately before SMTP, it isn't sent: like an alert built
    after its deadline it came too late to place — nothing pre-selected, the
    note says so — and decided nothing: Tuesday's close decides again."""
    svc = _real_ledger_services(auto=True)
    wall = _wall_clock(monkeypatch, et("2026-11-10 15:29"))
    _held_up(monkeypatch, wall, svc, "first send", where, minutes=2)
    res = jobs.run_daily(svc, now=et("2026-11-10 15:29"))
    assert (res["status"], res["session"], res["kind"]) == ("processed", "2026-11-09",
                                                            "rebalance")
    st, page = _never_sent(svc, monkeypatch, wall, res, "2026-11-09", before=None)
    assert st["last_alert"]["late"] is True and page["alert"]["late"] is True
    assert st["undecided"] and "last_decision_period" not in st
    assert st["shown_in_time"] == {"session": "2026-11-09", "orders": [], "checked": True}
    assert page["notes"][-1] == _late("Tue Nov 10")
    svc.pos = 6                                       # Tuesday's close decides again
    wall["t"] = et("2026-11-10 16:40").timestamp()
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["kind"] == "rebalance"
    assert wall["smtp"] == [("2026-11-10T16:40:00-05:00",
                             "[PFM] Rebalance: 2 trades for Wed Nov 11 · market BULL")]
    assert svc.ledger.positions().set_index("symbol")["quantity"].to_dict() == {"TLT": 20.0}
    svc.ledger.close()


@pytest.mark.parametrize("where", ["reading the ledger", "looking up the SMTP settings"])
def test_a_queued_alert_held_up_past_its_window_is_never_sent(outbox, monkeypatch, where):
    """The retry: Monday's alert queued during an outage; SMTP is back for
    the 15:29 catch-up tick. The run judged the deadline on its start, 15:29;
    held up two minutes in the withdrawal check's ledger read (or the SMTP
    settings lookup), it emailed at 15:31, recorded 15:29 and armed. Checked
    on the live clock immediately before SMTP, it expires unsent — its
    decision standing, as for any queued alert that expires: its orders were
    on the page in their window."""
    svc = _queued_monday(monkeypatch, outbox)
    wall = _wall_clock(monkeypatch, et("2026-11-10 15:29"))
    _held_up(monkeypatch, wall, svc, "retry", where, minutes=2)
    res = jobs.run_daily(svc, now=et("2026-11-10 15:29"))
    assert res["status"] == "up_to_date"
    st, page = _never_sent(svc, monkeypatch, wall, res, "2026-11-09", before=None)
    assert st["last_alert"]["late"] is False and page["alert"]["late"] is False
    assert "undecided" not in st and st["last_decision_period"] == "2026-W46"
    svc.pos = 6
    wall["t"] = et("2026-11-10 16:40").timestamp()
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["kind"] == "quiet"
    assert svc.ledger.positions().set_index("symbol")["quantity"].to_dict() == {"TLT": 20.0}
    svc.ledger.close()


# ------------------------------------------------------------- past the close too


@pytest.mark.parametrize("path", ["first send", "retry"])
@pytest.mark.parametrize("kind", ["rebalance", "urgent"])
def test_an_alert_held_up_past_the_close_is_never_sent(outbox, monkeypatch, kind, path):
    """A longer pause passed the market close as well: a rebalance held up
    35 minutes from 15:29 (SMTP at 16:04), and an urgent alert — its
    deadline the close — held up two minutes from 15:59 (SMTP at 16:01)."""
    if kind == "rebalance":
        svc = _queued_monday(monkeypatch, outbox) if path == "retry" else (
            _real_ledger_services(auto=True))
        start, minutes, alert, day = et("2026-11-10 15:29"), 35, "2026-11-09", "Tue Nov 10"
    else:
        svc = _wednesdays_flip(monkeypatch, outbox, queued=path == "retry")
        start, minutes, alert, day = et("2026-11-12 15:59"), 2, "2026-11-11", "Thu Nov 12"
    before = load_state().get("last_email")
    wall = _wall_clock(monkeypatch, start)
    _held_up(monkeypatch, wall, svc, path,
             "rendering the email" if path == "first send" else "reading the ledger", minutes)
    res = jobs.run_daily(svc, now=start)
    if path == "first send":
        assert (res["session"], res["kind"]) == (alert, kind)
    st, page = _never_sent(svc, monkeypatch, wall, res, alert, before)
    assert st["last_alert"]["late"] is (path == "first send")
    assert page["alert"]["late"] is (path == "first send")
    assert bool(st.get("undecided")) is (path == "first send")
    if path == "first send":
        assert page["notes"][-1] == _late(day)
    svc.ledger.close()


# ----------------------------------------------------- what an in-time send records


@pytest.mark.parametrize("path", ["first send", "retry"])
def test_an_alert_held_up_but_sent_in_time_is_recorded_when_it_went_out(outbox, monkeypatch,
                                                                        path):
    """Held up two minutes from 15:27, the alert still goes in its window
    (15:29) and arms auto-record — recorded at 15:29, when it went out, not
    at 15:27, when the run sampled the time."""
    svc = _queued_monday(monkeypatch, outbox) if path == "retry" else (
        _real_ledger_services(auto=True))
    wall = _wall_clock(monkeypatch, et("2026-11-10 15:27"))
    _held_up(monkeypatch, wall, svc, path,
             "rendering the email" if path == "first send" else "reading the ledger", 2)
    res = jobs.run_daily(svc, now=et("2026-11-10 15:27"))
    st = load_state()
    assert wall["smtp"] == [("2026-11-10T15:29:00-05:00", REBALANCE_TUE)]
    assert res["email_sent"] == REBALANCE_TUE
    assert st["last_email"]["at"] == "2026-11-10T15:29:00-05:00"
    assert st["pending_fills"]["alert_session"] == "2026-11-09"
    assert st["last_alert"]["email"] == "sent" and st["last_alert"]["late"] is False
    page = _client(monkeypatch, svc).get("/api/signals/latest").json()
    assert page["alert"]["email"] == "sent" and page["alert"]["auto_record"] is True
    svc.ledger.close()


# ------------------------------------- the other senders: the same stale time


def test_a_failure_report_that_goes_out_after_midnight_is_that_days(outbox, monkeypatch):
    """A failure found at 23:55 Monday, its report held up ten minutes (the
    keychain lookup, the Mac asleep) and sent at 00:05 Tuesday: its
    once-a-day clock started at 23:55, the time the failure was found, so
    the first run after 6 am sent Tuesday's report again. The clock starts
    when a report goes out."""
    svc = FakeServices(regime_path(["bull"] * 10), upto=5)
    svc.refresh_error = ConnectionError("yahoo unreachable")
    wall = _wall_clock(monkeypatch, et("2026-11-09 23:55"))
    _pause(monkeypatch, wall, notify, "configured", minutes=10)
    assert jobs.run_daily(svc, now=et("2026-11-09 23:55"))["status"] == "error"
    st = load_state()
    assert wall["smtp"] == [("2026-11-10T00:05:00-05:00", "[PFM] Problem: daily update failed")]
    assert st["last_error"]["at"] == "2026-11-09T23:55:00-05:00"       # when it was found
    assert st["last_email"]["at"] == st["last_error_email_at"] == "2026-11-10T00:05:00-05:00"
    wall["t"] = et("2026-11-10 06:20").timestamp()
    assert jobs.run_daily(svc, now=et("2026-11-10 06:20"))["status"] == "error"
    assert len(wall["smtp"]) == 1                    # Tuesday's report went at 00:05


def test_a_hold_notice_that_goes_out_after_midnight_is_that_days_reminder(outbox, monkeypatch):
    """A hold found at 23:55 Monday, its notice held up ten minutes and sent
    at 00:05 Tuesday: the hold was marked notified at 23:55, so the morning
    run sent Tuesday's reminder as well. A notice that went out that day is
    that day's reminder: it is marked when it went out."""
    svc = _alert_then_no_tuesday_close(monkeypatch)                    # waiting since Fri
    svc.pos = 10                                                        # Monday: patience spent
    wall = _wall_clock(monkeypatch, et("2026-11-16 23:55"))
    _pause(monkeypatch, wall, notify, "configured", minutes=10)
    res = jobs.run_daily(svc, now=et("2026-11-16 23:55"))
    assert res["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert wall["smtp"] == [("2026-11-17T00:05:00-05:00",
                             "[PFM] Action needed: the 2026-11-09 alert's trades")]
    assert hold["notified_at"] == "2026-11-17T00:05:00-05:00"
    wall["t"] = et("2026-11-17 06:20").timestamp()
    jobs.run_daily(svc, now=et("2026-11-17 06:20"))
    assert len(wall["smtp"]) == 1                    # no second message that day
    svc.ledger.close()


def test_back_to_back_hold_notices_are_each_marked_when_they_went_out(outbox, monkeypatch):
    """Two holds' notices go in one run, on one time sampled before the
    first: SMTP took ten minutes for the first (23:55 to 00:05), and the
    second, sent at 00:05, was marked notified at 23:55 — the day before, so
    the morning run sent that day's reminder as well."""
    svc = FakeServices(regime_path(["bull"] * 15), upto=10)             # through Mon 11-16
    holds = [{"id": f"h{i}", "alert_session": alert, "reason": "no final close came",
              "legs": [{"symbol": "SPY", "side": "buy"}], "confirmations": 0,
              "notified": False} for i, alert in enumerate(["2026-11-09", "2026-11-10"])]
    state_mod.save_state({"last_processed_session": "2026-11-13",
                          "needs_reconciliation": {"holds": holds}})
    wall = _wall_clock(monkeypatch, et("2026-11-16 23:55"))
    logged = notify.send_email

    def slow_first(subject, text, html=None, **kw):
        logged(subject, text, html)
        if len(wall["smtp"]) == 1:
            wall["t"] += 10 * 60                     # the first takes ten minutes
    monkeypatch.setattr(notify, "send_email", slow_first)
    res = jobs.run_daily(svc, now=et("2026-11-16 23:55"))
    assert res["status"] == "awaiting_reconciliation"
    assert [at for at, _ in wall["smtp"]] == ["2026-11-16T23:55:00-05:00",
                                             "2026-11-17T00:05:00-05:00"]
    st = load_state()
    assert [h["notified_at"] for h in st["needs_reconciliation"]["holds"]] == [
        "2026-11-17T00:05:00-05:00"] * 2
    assert st["last_email"]["at"] == "2026-11-17T00:05:00-05:00"
    wall["t"] = et("2026-11-17 06:20").timestamp()
    jobs.run_daily(svc, now=et("2026-11-17 06:20"))
    assert len(wall["smtp"]) == 2                    # no reminder: both went out that day


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331"])
def test_an_alert_older_code_queued_held_up_past_its_window_is_never_sent(outbox, monkeypatch,
                                                                          shape):
    """A trade alert queued by older code, retried at 15:29 and held up two
    minutes between the retry's own deadline check and SMTP (the SMTP
    settings lookup): it expires unsent there — and takes with it the batch
    the first email versions armed when they computed it ("bbab40b"), as the
    retry does with one it finds expired: auto-record never books an alert
    whose email didn't reach you in time. The next one ("1fd8331") carries
    its fills: nothing is armed."""
    rec = {"t": et("2026-10-01 18:00")}           # when the ledger records a trade
    svc = _real_ledger_services(auto=True, clock=lambda: rec["t"])
    _queued_by_older_code(svc, monkeypatch, outbox, shape)
    if shape == "bbab40b":
        assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"
    wall = _wall_clock(monkeypatch, et("2026-11-10 15:29"))
    _pause(monkeypatch, wall, notify, "configured", minutes=2)
    jobs.run_daily(svc, now=et("2026-11-10 15:29"))
    st = load_state()
    assert wall["smtp"] == [] and "last_email" not in st
    assert st["last_report_meta"]["email"] == "expired"                 # not withdrawn
    assert "pending_email" not in st and "pending_fills" not in st
    svc.pos = 6
    wall["t"] = et("2026-11-10 16:40").timestamp()
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                    # Tuesday's close
    assert svc.ledger.positions().set_index("symbol")["quantity"].to_dict() == {"TLT": 20.0}
    svc.ledger.close()
