"""State older versions of this app left behind (the check of 913c8b1).

Older code saved no email status, last alert or report ids (bbab40b to
7f23859; 4fc071a, after it, changed only the app's icon: what's said of
7f23859 here holds for it). Its queued email carried no fills (bbab40b
to b62bf13: those versions armed auto-record with every actionable
report they computed, email or not), fills without a ledger version
(1fd8331), or with one (7f23859), armed on delivery. It logged the last
email sent, stamped with the job's start — when the report was built,
too (bbab40b to 7f23859; fcb279c on, with when it went out). Each test
builds Monday's alert (sell TLT $1,200, buy SPY $1,200) as that code
left it, then runs this version over it."""
import contextlib
import copy
import dataclasses
import logging
from datetime import timedelta

import pytest
from test_jobs import (
    REBALANCE_TUE,
    _client,
    _failing_then,
    _optimizer_finds,
    _real_ledger_services,
    et,
)

import app.state as state_mod
from app import jobs, notify
from app.signals import SignalReport, render_email
from app.state import load_state

S = "2026-11-09"                       # Monday: the alert's session
MONDAY = [("SPY", "buy", 1200), ("TLT", "sell", -1200)]
MORE = [("SPY", "buy", 1800), ("TLT", "sell", -1800)]       # once cash was added
KEPT = ("last_attempt_at", "last_attempt_for", "last_context", "last_decision_period",
        "last_processed_session", "last_report")


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    """The emails sent (subjects), the state file in a temporary directory."""
    monkeypatch.setattr(state_mod, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(state_mod, "LOCK_PATH", tmp_path / ".lock")
    sent = []
    monkeypatch.setattr(notify, "configured", lambda: True)
    monkeypatch.setattr(notify, "send_email",
                        lambda subject, text, html=None, **kw: sent.append(subject))
    return sent


def _orders(trades):
    return sorted((t["symbol"], t["side"], round(t["dollars"])) for t in trades or [])


def _services(auto):
    """A real ledger whose rows are written at the tests' time (``rec``)."""
    rec = {"t": et("2026-10-01 18:00")}
    return _real_ledger_services(auto=auto, clock=lambda: rec["t"]), rec


def _pin(monkeypatch, when):
    """The time the dashboard's calls run at."""
    real_now = jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or et(when)))


def _page(client):
    return client.get("/api/signals/latest").json()


def _recompute(client, monkeypatch, when):
    """Recompute signal now, on the Execution page."""
    _pin(monkeypatch, when)
    res = client.post("/api/jobs/daily?force=true", json={}).json()
    assert res["status"] == "processed"
    return res


def _queued_by_older_code(svc, monkeypatch, outbox, shape, at="2026-11-09 16:40"):
    """Monday's alert, built at ``at`` while SMTP was down, as ``shape``'s
    code left it queued (SMTP is back for every later send)."""
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et(at))["emailed"] is None
    st = load_state()
    left = {k: st[k] for k in KEPT if k in st}
    queued = st["pending_email"]
    left["pending_email"] = {**{k: queued[k] for k in ("subject", "text", "html", "kind",
                                                       "session", "queued_at")},
                             "error": "smtp down"}
    trades = st["last_report"]["trades"]
    if shape == "bbab40b":
        left["pending_fills"] = {"alert_session": S, "trades": trades}
    else:
        fills = {"alert_session": S, "trades": trades}
        if shape == "7f23859":
            fills["ledger_version"] = queued["fills"]["ledger_version"]
        left["pending_email"].update(fills=fills, deadline="2026-11-10T16:00:00-05:00",
                                     attempts=1)
    state_mod.save_state(left)


def _emailed_by_older_code(svc, shape):
    """Monday's alert, emailed at 16:40 by ``shape``'s code: its email
    logged with the job's start, auto-record armed with its orders."""
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] == REBALANCE_TUE
    st = load_state()
    left = {k: st[k] for k in KEPT}
    left["last_email"] = {"at": st["last_report"]["generated_at"], "subject": REBALANCE_TUE,
                          "kind": "rebalance", "session": S}
    left["pending_fills"] = {"alert_session": S, "trades": st["last_report"]["trades"]}
    if shape == "7f23859":
        left["pending_fills"]["ledger_version"] = st["pending_fills"]["ledger_version"]
    state_mod.save_state(left)


def _older_recompute(shape, at, found):
    """Older code's Recompute signal now (send=False) at ``at``: it saved
    what it found — ``found``: "rest", what's left of Monday's orders
    after a sale (the SPY buy); "hold"; or a scale of them — as the latest
    report. The first email versions' run retried the queued email first
    (stamped anew as it was queued again) and armed auto-record with what
    it found; 1fd8331's left both alone."""
    st = load_state()
    when = et(at).isoformat(timespec="seconds")
    report = {**st["last_report"], "generated_at": when}
    if found == "hold":
        report.update(kind="hold", trades=[])
    elif found == "rest":
        report["trades"] = [t for t in report["trades"] if t["symbol"] == "SPY"]
    else:
        report["trades"] = [dict(t, dollars=t["dollars"] * found,
                                 quantity=t["quantity"] * found) for t in report["trades"]]
    st["last_report"] = report
    st["last_attempt_at"] = when
    if shape == "bbab40b":
        if "pending_email" in st:
            st["pending_email"]["queued_at"] = when
        if report["trades"]:
            st["pending_fills"] = {"alert_session": S, "trades": report["trades"]}
    state_mod.save_state(st)


# ------------------------------------------- withdrawing older code's queued alert


@pytest.mark.parametrize("shape,sold,found", [
    ("bbab40b", "Tue", "rest"), ("bbab40b", "Mon eve", "rest"),
    ("bbab40b", "Mon eve", "hold"), ("1fd8331", "Mon eve", "rest"),
    ("1fd8331", "Tue", "rest")],
    ids=["first email versions, sold Tuesday", "first email versions, sold Monday evening",
         "first email versions, then a hold", "1fd8331, sold Monday evening",
         "1fd8331, sold Tuesday"])
def test_older_codes_queued_alert_is_withdrawn_by_a_sale_its_recompute_saw(
        outbox, monkeypatch, shape, sold, found):
    """Check of 913c8b1 (P2, P3): Monday's alert was queued by older code;
    you sold the TLT and Recompute signal now (older code's) replaced the
    report the alert came with. The run after the upgrade took the
    recompute's time as when the alert's orders were computed (the first
    email versions' alert carries no fills: matched on session and kind
    alone), or found nothing to say when (1fd8331's) and went by the sale's
    date — and emailed orders you'd acted on. An email is matched to a
    report only with the orders it carries (its text lists them); one
    queued with its fills was queued when they were computed; with nothing
    to say when, a trade recorded after its session closed withdraws it."""
    tuesday = sold == "Tue"
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, shape)
    rec["t"] = et("2026-11-10 09:45" if tuesday else "2026-11-09 18:30")
    svc.ledger.record_trade("TLT", "sell", 15, 80.0, "2026-11-10" if tuesday else S,
                            source="suggestion")
    _older_recompute(shape, "2026-11-10 09:50" if tuesday else "2026-11-09 18:35", found)
    jobs.run_daily(svc, now=et("2026-11-10 10:05" if tuesday else "2026-11-10 08:00"))
    st = load_state()
    assert outbox == [] and "pending_email" not in st
    assert "pending_fills" not in st          # the batch it took with it: never booked
    svc.ledger.close()


# ------------------------------------------------ older code's alert on the page


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331", "7f23859"])
def test_a_recompute_keeps_the_alert_older_code_queued(outbox, monkeypatch, shape):
    """Check of 913c8b1 (P2): older code saved no last alert, so a
    Recompute signal now that found other orders (cash added) put them on
    the page as the alert while Monday's email waited in the retry queue;
    when it went out they read as sent, and auto-record was said to book
    them — while it booked Monday's. Older code's queued alert is kept as
    this version keeps its own: Monday's orders stay on the page, their
    email's delivery lands on them, and the recompute's read as not
    emailed."""
    svc, _ = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, shape)
    _failing_then(monkeypatch, outbox, fail_times=99)              # SMTP still down
    client = _client(monkeypatch, svc)
    _recompute(client, monkeypatch, "2026-11-10 09:00")            # the same orders
    alert = _page(client)["alert"]
    assert (alert["email"], _orders(alert["trades"])) == ("queued", MONDAY)
    assert not alert["auto_record"]                  # armed only once its email goes out
    _optimizer_finds(svc, 1.5)
    _recompute(client, monkeypatch, "2026-11-10 09:30")
    page = _page(client)
    assert (page["email"], _orders(page["trades"])) == ("recomputed", MORE)
    assert (page["alert"]["email"], _orders(page["alert"]["trades"])) == ("queued", MONDAY)
    _failing_then(monkeypatch, outbox, fail_times=0)               # SMTP back
    jobs.run_daily(svc, now=et("2026-11-10 10:00"))
    assert outbox == [REBALANCE_TUE]
    _pin(monkeypatch, "2026-11-10 10:05")
    page = _page(client)
    assert (page["email"], _orders(page["trades"])) == ("recomputed", MORE)
    alert = page["alert"]
    assert (alert["email"], _orders(alert["trades"]), alert["auto_record"]) == (
        "sent", MONDAY, True)
    assert _orders(load_state()["pending_fills"]["trades"]) == MONDAY
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # books Monday's orders
    held = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert held == pytest.approx({"TLT": 5.0, "SPY": 1200 / 700})
    svc.ledger.close()


@pytest.mark.parametrize("first", ["the same orders first", "a hold first"])
def test_a_recompute_round_trip_keeps_older_codes_queued_orders_queued(
        outbox, monkeypatch, first):
    """Check of 913c8b1 (P3): a recompute that found Monday's orders again
    saved them with no status (older code's), so the page called them
    queued only while the email still waited, and the next recompute that
    found other orders replaced them; one back from a hold read as not
    emailed."""
    svc, _ = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    _failing_then(monkeypatch, outbox, fail_times=99)
    client = _client(monkeypatch, svc)
    steps = ([(1.0, "18:00")] if first == "the same orders first" else []) + [
        ("hold", "18:05"), (1.0, "18:10"), (1.5, "18:15")]
    for found, at in steps:
        _optimizer_finds(svc, found)
        _recompute(client, monkeypatch, f"2026-11-09 {at}")
        page = _page(client)
        assert (page["alert"]["email"], _orders(page["alert"]["trades"])) == (
            "queued", MONDAY)
        assert page["email"] == {"hold": None, 1.0: "queued", 1.5: "recomputed"}[found]
    assert "pending_email" in load_state()
    svc.ledger.close()


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331", "7f23859"])
def test_an_alert_older_code_emailed_reads_as_sent(outbox, monkeypatch, shape):
    """Check of 913c8b1 (P3): older code saved no email status, so the page
    said "no alert email went out for it" of an alert it had emailed — and
    a recompute that found other orders replaced it on the page (auto-record
    still booking Monday's beside them). Its log of the last email says
    it went out: for the session and kind of the report, sent when it was
    built (a send-free recompute was built after it)."""
    svc, _ = _services(auto=True)
    _emailed_by_older_code(svc, shape)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:00")
    assert _page(client)["email"] == "sent"
    _recompute(client, monkeypatch, "2026-11-09 18:05")             # the same orders
    page = _page(client)
    assert page["email"] == page["alert"]["email"] == "sent"
    _optimizer_finds(svc, 1.5)
    _recompute(client, monkeypatch, "2026-11-09 18:10")
    page = _page(client)
    assert (page["email"], _orders(page["trades"])) == ("recomputed", MORE)
    alert = page["alert"]
    assert (alert["email"], _orders(alert["trades"]), alert["auto_record"]) == (
        "sent", MONDAY, True)
    svc.ledger.close()


def test_orders_older_code_recomputed_after_its_email_dont_read_as_sent(outbox, monkeypatch):
    """Their email went out before they were built: not known to carry
    them (the check of 3fb74c6: an alert for the session went out — with
    these orders, if the recompute found the same ones; nothing says). They
    are the alert all the same, never pre-selected: off the page, auto-record
    booked them unsaid, and there was nothing to record from (the check of
    bc245b5)."""
    svc, _ = _services(auto=False)
    _emailed_by_older_code(svc, "bbab40b")
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:30")
    page = _page(client)
    assert (page["email"], _orders(page["trades"])) == ("unconfirmed", MORE)
    jobs.run_daily(svc, now=et("2026-11-09 18:40"))
    _pin(monkeypatch, "2026-11-09 18:45")
    alert = _page(client)["alert"]
    assert (alert["email"], _orders(alert["trades"])) == ("unconfirmed", MORE)
    svc.ledger.close()


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331"])
def test_orders_older_code_recomputed_dont_read_as_its_queued_email(
        outbox, monkeypatch, shape):
    """Check of 913c8b1 (P3): older code's queued email was matched to the
    saved signal by session and kind alone, so orders its send-free
    recompute found (cash added) read as that email's retry, and as sent
    once it went out — with auto-record said to book them while it booked
    the email's (1fd8331 armed them on delivery). Matched by the orders
    it carries, they read as never emailed."""
    svc, _ = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, shape)
    _older_recompute(shape, "2026-11-09 18:00", 1.5)
    _failing_then(monkeypatch, outbox, fail_times=99)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:30")
    assert _page(client)["email"] is None
    _optimizer_finds(svc, 1.5)
    _recompute(client, monkeypatch, "2026-11-09 18:35")
    alert = _page(client)["alert"]
    assert (alert["email"], _orders(alert["trades"])) == (None, MORE)
    _failing_then(monkeypatch, outbox, fail_times=0)
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    assert outbox == [REBALANCE_TUE]                  # Monday's orders went out
    _pin(monkeypatch, "2026-11-10 09:05")
    page = _page(client)
    assert page["email"] is None                  # the recompute's: never emailed
    # the orders the email carried are the alert once it goes, and auto-record
    # books them: 1fd8331's fills, armed on delivery, or the orders the first
    # email versions' text lists — not the recompute's orders they armed (the
    # checks of 3fb74c6 and bc245b5)
    alert = page["alert"]
    assert (alert["email"], _orders(alert["trades"]), alert["auto_record"]) == (
        "sent", MONDAY, True)
    assert _orders(load_state()["pending_fills"]["trades"]) == MONDAY
    svc.ledger.close()


@pytest.mark.parametrize("email", ["sent", "queued"])
def test_orders_older_code_saved_as_recomputed_read_as_the_alerts_until_a_run(
        outbox, monkeypatch, email):
    """Check of 913c8b1 (P3): code before 214cc1f saved Monday's orders
    put back by a recompute as not emailed, under their own id: the page
    contradicted itself about them until the next recompute, and a retry
    that landed meanwhile marked only the alert. They read as the alert's
    email, and the next run gives them its status and id."""
    svc, _ = _services(auto=False)
    if email == "queued":
        _failing_then(monkeypatch, outbox, fail_times=99)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    client = _client(monkeypatch, svc)
    for found, at in ((1.5, "10:00"), (1.0, "10:05")):
        _optimizer_finds(svc, found)
        _recompute(client, monkeypatch, f"2026-11-10 {at}")
    st = load_state()
    st["last_report_meta"].update(email="recomputed", id="older-code-id")
    state_mod.save_state(st)
    _pin(monkeypatch, "2026-11-10 10:08")
    page = _page(client)
    assert page["email"] == page["alert"]["email"] == email
    _failing_then(monkeypatch, outbox, fail_times=0)
    jobs.run_daily(svc, now=et("2026-11-10 10:30"))                 # a retry lands
    _pin(monkeypatch, "2026-11-10 10:35")
    page = _page(client)
    assert page["email"] == page["alert"]["email"] == "sent"
    svc.ledger.close()


# ------------------------------------------------------ batches older code armed


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331"])
def test_a_sync_after_the_fill_session_accounts_for_a_batch_older_code_armed(
        outbox, monkeypatch, shape):
    """Check of 913c8b1 (P3): a batch armed without a count of brokerage
    syncs (code before 4cd2637, or this version from such a queued email)
    was booked over a complete sync made after its fill session closed —
    one that adjusted nothing. Any complete sync after it accounts for it."""
    svc, rec = _services(auto=True)
    if shape == "bbab40b":
        _emailed_by_older_code(svc, shape)
    else:
        _queued_by_older_code(svc, monkeypatch, outbox, shape)
        rec["t"] = et("2026-11-10 09:00")
        assert jobs.run_daily(svc, now=et("2026-11-10 09:00"))["status"] == "up_to_date"
        assert outbox == [REBALANCE_TUE] and "confirmations" not in load_state()["pending_fills"]
    rec["t"] = et("2026-11-10 16:10")
    assert svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-10", cash=500.0,
                                     at=et("2026-11-10 16:10")) == []
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert svc.ledger.positions().set_index("symbol")["quantity"].to_dict() == {"TLT": 20.0}
    st = load_state()
    assert st["last_auto_record"] == {"alert_session": S, "count": 0,
                                      "skipped": "your brokerage sync replaced them"}
    assert "pending_fills" not in st
    svc.ledger.close()


def test_a_batch_armed_from_older_codes_queue_keeps_when_its_orders_were_computed(
        outbox, monkeypatch):
    """Check of 913c8b1 (P3): when its orders were computed was noted on
    1fd8331's queued email, not on the batch its delivery armed — so when
    a Recompute signal now that found other orders delivered it, the batch
    lost it, and a trade dated Monday entered after the alert was booked
    over."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "1fd8331")
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, 1.5)
    rec["t"] = et("2026-11-10 08:00")
    _recompute(client, monkeypatch, "2026-11-10 08:00")            # it goes out in this run
    assert outbox == [REBALANCE_TUE]
    assert load_state()["pending_fills"]["computed_at"] == "2026-11-09T16:40:00-05:00"
    rec["t"] = et("2026-11-10 11:00")
    svc.ledger.record_trade("TLT", "sell", 2, 80.0, S, source="manual")
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == \
        "awaiting_reconciliation"
    svc.ledger.close()


def test_a_problem_report_doesnt_hide_that_older_codes_alert_went_out(outbox, monkeypatch):
    """Check of 913c8b1 (P3): the first email versions emailed Monday's
    alert, then `pfm daily --force` while SMTP was down queued it again
    (re-arming its batch). After the upgrade you bought, and the next tick's
    failed refit emailed its report before the daily run withdrew the
    re-queued alert — which then dropped the batch as if no alert email had
    gone out: Tuesday's close neither held nor told you. The last trade
    alert sent is kept apart from the last email."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    st = load_state()
    st["last_email"] = {"at": st["last_report"]["generated_at"], "subject": REBALANCE_TUE,
                        "kind": "rebalance", "session": S}
    state_mod.save_state(st)
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.0)           # --force: queued again
    rec["t"] = et("2026-11-10 08:50")
    svc.ledger.record_trade("SPY", "buy", 1.7, 705.0, "2026-11-10", source="manual")

    def broken(services, refit_all=False):
        raise ConnectionError("could not reach the price provider")
    monkeypatch.setattr(jobs, "weekly_refit", broken)
    rec["t"] = et("2026-11-10 09:00")
    jobs.run_weekly_refit(svc, force=True, now=et("2026-11-10 09:00"))
    assert outbox == ["[PFM] Problem: model refit failed"]
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    st = load_state()
    assert "pending_email" not in st and st["pending_fills"]["alert_session"] == S
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == \
        "awaiting_reconciliation"
    assert outbox[-1].startswith("[PFM] Action needed")
    svc.ledger.close()


def test_an_older_email_is_matched_to_the_orders_its_text_lists():
    text = ("ORDERS (place sells first; their proceeds fund the buys):\n"
            "  1. SELL TLT       $1,200.00  (~15.0000 sh @ $80.00)  12.0% -> 0.0%\n"
            "  2. BUY  BRK.B    $12,345.67  (~1.0000 sh @ $12,345.67)  0.0% -> 9.0%\n")
    assert jobs._text_orders(text) == [("BRK.B", "buy", 12345.67), ("TLT", "sell", 1200.0)]
    assert jobs._text_orders("No trades needed this period.") is None
    assert jobs._text_orders(None) is None


# ------------------------------------------------------------ the check of 3fb74c6


def _sent_by_older_codes_tick(at):
    """The first email versions' next tick sent the email waiting in the
    retry queue (its text: Monday's orders), logged with the tick's start."""
    st = load_state()
    sent = st.pop("pending_email")
    st["last_email"] = {"at": et(at).isoformat(timespec="seconds"), "subject": sent["subject"],
                        "kind": sent["kind"], "session": sent["session"]}
    state_mod.save_state(st)


def _held(svc):
    return svc.ledger.positions().set_index("symbol")["quantity"].to_dict()


def test_a_note_913c8b1_took_on_a_first_version_queued_alert_isnt_trusted(
        outbox, monkeypatch):
    """Check of 3fb74c6 (P2): 913c8b1 matched an email queued without fills
    to the latest report by session and kind alone, and noted that report's
    time on it as when its orders were computed: you sold the TLT at 18:30,
    the first email versions' Recompute at 18:35 saved the SPY buy left,
    913c8b1's tick at 18:40 noted 18:35 — and the next run read the sale as
    recorded before Monday's orders, and emailed SELL TLT / BUY SPY. Only
    the orders its text lists tie such an email to a report: a note it took
    otherwise is ignored."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    rec["t"] = et("2026-11-09 18:30")
    svc.ledger.record_trade("TLT", "sell", 15, 80.0, S, source="suggestion")
    _older_recompute("bbab40b", "2026-11-09 18:35", "rest")
    st = load_state()                                    # 913c8b1's tick at 18:40
    st["pending_email"]["computed_at"] = "2026-11-09T18:35:00-05:00"
    state_mod.save_state(st)
    jobs.run_daily(svc, now=et("2026-11-10 08:00"))
    assert outbox == [] and "pending_email" not in load_state()
    svc.ledger.close()


def test_a_hold_says_what_is_known_when_nothing_says_when_older_codes_orders_were_computed(
        outbox, monkeypatch):
    """Check of 3fb74c6 (P3): no report carries the orders of the batch
    1fd8331 armed on delivery (its send-free Recompute saved others), so
    nothing says when they were computed: their session's close bounds it,
    and a buy recorded at 16:20 — before the run that computed them — holds
    Tuesday's orders. The hold said "the ledger changed since the alert",
    which nothing says: it says what is known."""
    svc, rec = _services(auto=True)
    rec["t"] = et("2026-11-09 16:20")
    svc.ledger.record_trade("UUP", "buy", 1.0, 28.0, S, source="manual")
    _emailed_by_older_code(svc, "1fd8331")
    _older_recompute("1fd8331", "2026-11-09 17:30", 1.5)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == \
        "awaiting_reconciliation"
    hold, = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == (
        "trades were recorded after the alert's session closed, and the earlier version of "
        "this app that armed it didn't note when its orders were computed, so auto-record "
        "can't tell which of its trades were made")
    svc.ledger.close()


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
def test_pfm_status_says_what_is_known_of_older_codes_queued_alert_it_withdraws(
        outbox, monkeypatch, capsys, up):
    """Check of 3fb74c6 (P3): the first email versions queued Monday's
    alert, and their send-free Recompute saved other orders (cash added): no
    report carries the email's, so nothing says when they were computed —
    their session's close bounds it. A trade recorded after it withdraws the
    email, and `pfm status` said "trades were recorded since it was
    computed", which nothing says. It says what is known."""
    from test_jobs import _pfm
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    rec["t"] = et("2026-11-09 18:10")
    svc.ledger.record_trade("UUP", "buy", 1.0, 28.0, S, source="manual")
    out = _pfm(monkeypatch, capsys, svc, up=up)("2026-11-09 18:15", "status")
    assert (f"pending email    {REBALANCE_TUE} (withdrawn unsent: trades were recorded after "
            "its session closed, and the earlier version of this app that queued it didn't "
            "note when its orders were computed)") in out
    jobs.run_daily(svc, now=et("2026-11-09 18:20"))
    assert outbox == [] and "pending_email" not in load_state()
    svc.ledger.close()


def test_a_sent_mark_913c8b1_put_on_recomputed_orders_doesnt_make_them_the_alert(
        outbox, monkeypatch):
    """Check of 3fb74c6 (P3): 1fd8331 queued Monday's alert ($1,200) and
    its send-free Recompute saved $1,800 (cash added); 913c8b1 delivered the
    email, arming auto-record with its $1,200, and — matching it to the
    saved signal by session and kind alone — marked the $1,800 "sent". The
    next run took the mark at its word: the $1,800 became the alert, "sent",
    pre-selected to record. A status older code marked without an id isn't
    the email's once auto-record is armed with other orders for that
    session: the $1,800 read as recomputed after it — and the email's own
    orders, the batch 913c8b1 armed as it went out, are the alert (the check
    of 1e1362b: nothing showed them)."""
    svc, _ = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "1fd8331")
    _older_recompute("1fd8331", "2026-11-09 18:00", 1.5)
    st = load_state()                                    # 913c8b1's tick at 18:20
    queued = st.pop("pending_email")
    st["last_email"] = {"at": "2026-11-09T18:20:00-05:00", "subject": queued["subject"],
                        "kind": "rebalance", "session": S}
    st["pending_fills"] = queued["fills"]
    st["last_report_meta"] = {"email": "sent"}
    state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:30")
    assert _page(client)["email"] == "recomputed"
    jobs.run_daily(svc, now=et("2026-11-09 18:40"))
    _pin(monkeypatch, "2026-11-09 18:45")
    page = _page(client)
    assert page["email"] == "recomputed"
    assert (_orders(page["alert"]["trades"]), page["alert"]["email"]) == (MONDAY, "sent")
    svc.ledger.close()


@pytest.mark.parametrize("auto", [False, True], ids=["auto-record off", "auto-record on"])
def test_orders_older_code_recomputed_while_its_email_was_queued_arent_said_to_be_its(
        outbox, monkeypatch, auto):
    """Check of 3fb74c6 (P2): the first email versions re-queued Monday's
    alert unchanged (its text: the $1,200 orders) as their send-free
    Recompute, after you added cash, saved $1,800 and re-armed auto-record
    with them; their next tick sent the email. Their log says an alert for
    the session went out after the $1,800 were built, and the batch holds
    them: they read as what it carried, and went on the page as the alert,
    pre-selected to record. Nothing says which orders it carried: the page
    says that — and, as the check of bc245b5 asked, keeps them as the alert
    all the same, never pre-selected (auto-record books their batch: off the
    page, it did so unsaid)."""
    svc, _ = _services(auto=auto)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    _sent_by_older_codes_tick("2026-11-09 18:20")
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:30")
    page = _page(client)
    assert (_orders(page["trades"]), page["email"]) == (MORE, "unconfirmed")
    jobs.run_daily(svc, now=et("2026-11-09 18:40"))                # the next tick
    _pin(monkeypatch, "2026-11-09 18:45")
    page = _page(client)
    assert page["email"] == page["alert"]["email"] == "unconfirmed"
    assert page["alert"]["auto_record"] is auto
    svc.ledger.close()


def test_orders_older_code_recomputed_arent_the_queued_email_this_version_sends(
        outbox, monkeypatch):
    """Check of 3fb74c6 (P2): the same, the queued email ($1,200) sent by
    this version's next run. It logged it as the last trade alert sent, at
    delivery — after the $1,800 were built — so they read as what it
    carried, and went on the page as the alert. It logs the orders the email
    carried: not these. And the batch the first email versions armed with the
    $1,800 goes: no email carried them, so auto-record doesn't book them —
    the orders the email carried do, and they're the alert (the check of
    bc245b5: nothing took their place). The $1,800 read as recomputed after
    it (the check of 1e1362b)."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    rec["t"] = et("2026-11-10 09:00")
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))                # delivers the queued email
    assert outbox == [REBALANCE_TUE]
    st = load_state()
    assert [(s, side, round(d)) for s, side, d in st["last_alert_email"]["orders"]] == [
        ("SPY", "buy", 1200), ("TLT", "sell", 1200)]
    assert _orders(st["pending_fills"]["trades"]) == MONDAY
    client = _client(monkeypatch, svc)
    jobs.run_daily(svc, now=et("2026-11-10 09:20"))
    _pin(monkeypatch, "2026-11-10 09:25")
    page = _page(client)
    assert page["email"] == "recomputed"
    assert (_orders(page["alert"]["trades"]), page["alert"]["email"]) == (MONDAY, "sent")
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == pytest.approx(BOOKED)
    svc.ledger.close()


@pytest.mark.parametrize("auto", [True, False], ids=["auto-record on", "auto-record off"])
def test_orders_older_code_recomputed_arent_the_email_once_its_batch_is_gone(
        outbox, monkeypatch, auto):
    """Check of 3fb74c6 (P3): 1fd8331 queued Monday's alert with its fills,
    and its send-free Recompute found $1,800 (cash added). This version
    sends the email, armed with Monday's orders: the $1,800 read as not
    emailed only while that batch was there — once Tuesday's run booked or
    dropped it (stopping short of a report: a decision symbol's close
    missing), they read as what the email carried, and went on the page as
    the alert. The email log keeps the orders it carried — and those are the
    alert (the check of bc245b5), the $1,800 recomputed after it (the check
    of 1e1362b)."""
    svc, rec = _services(auto=auto)
    _queued_by_older_code(svc, monkeypatch, outbox, "1fd8331")
    _older_recompute("1fd8331", "2026-11-09 18:00", 1.5)
    rec["t"] = et("2026-11-10 09:00")
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))                # delivers it, armed
    assert outbox == [REBALANCE_TUE]
    svc.advance_on_refresh = True
    svc.missing = ["UUP"]
    rec["t"] = et("2026-11-10 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "incomplete_closes"
    assert "pending_fills" not in load_state()
    svc.advance_on_refresh = False
    jobs.run_daily(svc, now=et("2026-11-10 17:45"))                # still missing: no report
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 17:50")
    page = _page(client)
    assert page["email"] == "recomputed"
    assert (_orders(page["alert"]["trades"]), page["alert"]["email"]) == (MONDAY, "sent")
    svc.ledger.close()


def test_a_recompute_that_finds_older_codes_queued_orders_reads_as_their_email(
        outbox, monkeypatch):
    """Check of 3fb74c6 (P3): while Monday's email ($1,200) waited in the
    retry queue, the first email versions' send-free Recompute saved $1,800
    (cash added) and re-armed auto-record with them. A Recompute here that
    found the $1,200 again said "recomputed: these orders were not emailed"
    while their email was being retried — and once it went out, auto-record
    still booked the $1,800 no email carried. They're its orders: queued, as
    the email is (sent once it goes); and the batch the email didn't carry
    gives way to the orders it did (the check of bc245b5)."""
    svc, _ = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    _failing_then(monkeypatch, outbox, fail_times=99)
    client = _client(monkeypatch, svc)
    _recompute(client, monkeypatch, "2026-11-09 18:40")             # finds Monday's again
    page = _page(client)
    assert (_orders(page["trades"]), page["email"], page["alert"]["email"]) == (
        MONDAY, "queued", "queued")
    _failing_then(monkeypatch, outbox, fail_times=0)
    jobs.run_daily(svc, now=et("2026-11-09 19:00"))
    assert outbox == [REBALANCE_TUE]
    _pin(monkeypatch, "2026-11-09 19:05")
    page = _page(client)
    assert page["email"] == page["alert"]["email"] == "sent"
    assert _orders(load_state()["pending_fills"]["trades"]) == MONDAY
    svc.ledger.close()


@pytest.mark.parametrize("sent", ["by the run that built it", "by a later tick"])
def test_older_codes_alert_that_came_too_late_isnt_booked(outbox, monkeypatch, sent):
    """Check of 3fb74c6 (P3): older code processed Monday's session on
    Tuesday at 15:45 — after the 15:30 end of the window its alert names —
    emailed it and armed auto-record with it. Adopted, it read too late to
    place ("nothing is pre-selected") while the page said auto-record would
    book it, and Tuesday's close did. This version arms no alert that came
    too late, nor keeps one older code armed — nor one it emailed on a later
    tick (SMTP down at 15:45), whose record reads only that an alert email
    for the session went out (unconfirmed: on the page all the same, never
    pre-selected): its orders came too late all the same (check of
    bc245b5). (A later tick: one before the close, 10 minutes on — any
    other time than the build's is another job's: the first email versions
    logged their job's start.)"""
    svc, rec = _services(auto=True)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] == REBALANCE_TUE
    st = load_state()
    late = "2026-11-10T15:45:00-05:00"
    report = {**st["last_report"], "generated_at": late}
    at = late if sent == "by the run that built it" else "2026-11-10T15:55:00-05:00"
    state_mod.save_state({
        **{k: st[k] for k in KEPT if k != "last_report"}, "last_report": report,
        "last_email": {"at": at, "subject": REBALANCE_TUE, "kind": "rebalance", "session": S},
        "pending_fills": {"alert_session": S, "trades": report["trades"]}})
    rec["t"] = et("2026-11-10 15:57")
    jobs.run_daily(svc, now=et("2026-11-10 15:57"))                # a tick: adopted
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 15:58")
    alert = _page(client)["alert"]
    assert (alert["email"], alert["late"], alert["auto_record"]) == (
        "sent" if sent == "by the run that built it" else "unconfirmed", True, False)
    assert "pending_fills" not in load_state()
    before = _held(svc)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == before and "last_auto_record" not in load_state()
    svc.ledger.close()


def test_an_alert_7f23859_emailed_then_recomputed_unchanged_reads_as_sent(
        outbox, monkeypatch):
    """Check of 3fb74c6 (P3): 7f23859 emailed Monday's alert and armed
    auto-record with its orders on delivery (with a ledger version); its
    send-free Recompute found the same orders, stamping the report anew. The
    email went out before that, so the orders read "no alert email went out
    for it", and a Recompute here that found others put those on the page
    pre-selected, while auto-record booked Monday's. A batch armed on
    delivery with these orders says they went out."""
    svc, _ = _services(auto=True)
    _emailed_by_older_code(svc, "7f23859")
    _older_recompute("7f23859", "2026-11-09 18:00", 1.0)
    client = _client(monkeypatch, svc)
    jobs.run_daily(svc, now=et("2026-11-09 18:20"))
    _pin(monkeypatch, "2026-11-09 18:25")
    page = _page(client)
    assert (_orders(page["trades"]), page["email"], page["alert"]["email"]) == (
        MONDAY, "sent", "sent")
    _optimizer_finds(svc, 1.5)
    _recompute(client, monkeypatch, "2026-11-09 18:30")
    page = _page(client)
    alert = page["alert"]
    assert (page["email"], _orders(alert["trades"]), alert["email"], alert["auto_record"]) == (
        "recomputed", MONDAY, "sent", True)
    svc.ledger.close()


@pytest.mark.parametrize("how", ["entered", "imported"])
@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331"])
def test_the_page_doesnt_say_auto_record_books_an_older_alert_the_run_holds(
        outbox, monkeypatch, shape, how):
    """Check of 3fb74c6 (P3): for an alert older code emailed (saved
    without a ledger version) the page looked only for a trade dated after
    its session, while the run goes by when trades were recorded since its
    orders were computed: a fill dated Monday entered (or imported) on
    Tuesday left the page saying auto-record would book Monday's orders at
    Tuesday's close — the run held new orders instead — and then
    pre-selecting them. The page reads it as the run does."""
    import pandas as pd
    svc, rec = _services(auto=True)
    _emailed_by_older_code(svc, shape)
    rec["t"] = et("2026-11-10 09:00")
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))                # adopts it
    rec["t"] = et("2026-11-10 11:00")
    if how == "entered":
        svc.ledger.record_trade("TLT", "sell", 2, 80.0, S, source="manual")
    else:
        svc.ledger.import_trades(pd.DataFrame([{"symbol": "TLT", "side": "sell", "quantity": 2,
                                                "price": 80.0, "executed_at": S}]))
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 11:05")
    alert = _page(client)["alert"]
    assert (alert["email"], alert["recorded"]) == ("sent", True)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == \
        "awaiting_reconciliation"
    _pin(monkeypatch, "2026-11-10 16:45")
    assert _page(client)["alert"]["recorded"]          # nothing pre-selected after the hold
    svc.ledger.close()


# ------------------------------------------------------------ the check of bc245b5

BOOKED = {"TLT": 5.0, "SPY": 1200 / 700}      # Monday's orders, booked at Tuesday's closes


def _fcb279c_recomputed(svc, at):
    """fcb279c emailed Monday's alert at 16:40 and armed auto-record with a
    ledger version; its Recompute signal now at ``at`` found the same
    orders, and saved them as the latest report and as the last alert,
    stamped anew (no ids, nothing said of lateness)."""
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] == REBALANCE_TUE
    st = load_state()
    v = st["pending_fills"]["ledger_version"]
    report = {**st["last_report"], "generated_at": et(at).isoformat(timespec="seconds")}
    state_mod.save_state({
        **{k: st[k] for k in KEPT if k != "last_report"}, "last_report": report,
        "last_report_meta": {"ledger_version": v, "email": "sent"},
        "last_alert": {"report": report, "ledger_version": v, "email": "sent"},
        "last_email": {"at": "2026-11-09T16:40:00-05:00", "subject": REBALANCE_TUE,
                       "kind": "rebalance", "session": S},
        "pending_fills": {"alert_session": S, "trades": report["trades"], "ledger_version": v}})


def _sent_by_older_codes_retry(at):
    """Older code's retry sent the email waiting in the queue, logged with
    that tick's start: 1fd8331 on armed auto-record with its fills on
    delivery, up to the close (the first email versions had armed it when
    they computed them)."""
    st = load_state()
    queued = st.pop("pending_email")
    st["last_email"] = {"at": et(at).isoformat(timespec="seconds"), "subject": queued["subject"],
                        "kind": queued["kind"], "session": queued["session"]}
    if queued.get("fills"):
        st["pending_fills"] = queued["fills"]
    state_mod.save_state(st)


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331", "7f23859", "fcb279c"])
def test_an_alert_older_code_emailed_in_time_is_booked_though_recomputed_after_its_window(
        outbox, monkeypatch, shape):
    """Check of bc245b5 (P2): older code emailed Monday's alert on Monday
    evening, in time, and armed auto-record with it; its Recompute signal
    now on Tuesday at 15:45 — after the 15:30 end of the window, before the
    close — found the same orders, stamping the report anew. bc245b5 read
    them as too late to place by that stamp, and dropped the batch the
    in-time email armed: Tuesday's close booked nothing. When the email
    went out is the log's to say."""
    svc, rec = _services(auto=True)
    if shape == "fcb279c":
        _fcb279c_recomputed(svc, "2026-11-10 15:45")
    else:
        _emailed_by_older_code(svc, shape)
        _older_recompute(shape, "2026-11-10 15:45", 1.0)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))                # a tick after the upgrade
    assert load_state().get("pending_fills")
    if shape in ("7f23859", "fcb279c"):        # a batch with a version says what it carried
        client = _client(monkeypatch, svc)
        _pin(monkeypatch, "2026-11-10 15:55")
        alert = _page(client)["alert"]
        assert (alert["email"], alert["late"], alert["auto_record"]) == ("sent", False, True)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == pytest.approx(BOOKED)
    svc.ledger.close()


@pytest.mark.parametrize("shape", ["1fd8331", "7f23859"])
def test_an_alert_older_code_retried_after_its_window_isnt_booked(outbox, monkeypatch, shape):
    """Check of bc245b5 (P3): older code queued Monday's alert while SMTP
    was down, and its retry sent it on Tuesday at 15:45 — after the 15:30
    end of the window its email names (older code's deadline was the
    close) — arming auto-record with it. Built in time, it read in time,
    and Tuesday's close booked it. Orders whose email went out after their
    window came too late to place, as the log says: this version arms none
    such, nor keeps one older code armed."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, shape)
    _sent_by_older_codes_retry("2026-11-10 15:45")
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))
    assert "pending_fills" not in load_state()
    if shape == "7f23859":
        client = _client(monkeypatch, svc)
        _pin(monkeypatch, "2026-11-10 15:55")
        alert = _page(client)["alert"]
        assert (alert["email"], alert["late"], alert["auto_record"]) == ("sent", True, False)
    before = _held(svc)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == before and "last_auto_record" not in load_state()
    svc.ledger.close()


def test_an_adopted_alert_reads_the_same_on_its_signal_once_its_batch_is_booked(
        outbox, monkeypatch):
    """Check of bc245b5 (P3): 7f23859 emailed Monday's alert at 16:40 (armed
    with a ledger version), and its Recompute signal now at 18:00 found the
    same orders: the batch says they went out — adopted as the alert,
    "sent". Tuesday's run booked the batch and stopped short of a report (a
    decision symbol's close missing): the alert still read "sent", but the
    very same report, as the signal, read "unconfirmed" — one above the
    other on the page. The status adopted is saved with the signal too."""
    svc, rec = _services(auto=True)
    _emailed_by_older_code(svc, "7f23859")
    _older_recompute("7f23859", "2026-11-09 18:00", 1.0)
    rec["t"] = et("2026-11-09 18:20")
    jobs.run_daily(svc, now=et("2026-11-09 18:20"))
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:25")
    page = _page(client)
    assert page["email"] == page["alert"]["email"] == "sent"
    svc.advance_on_refresh = True
    svc.missing = ["UUP"]
    rec["t"] = et("2026-11-10 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "incomplete_closes"
    assert "pending_fills" not in load_state()                     # booked
    _pin(monkeypatch, "2026-11-10 16:45")
    page = _page(client)
    assert page["email"] == page["alert"]["email"] == "sent"
    svc.ledger.close()


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331"])
def test_a_recompute_that_finds_the_orders_the_email_log_says_went_out_reads_as_sent(
        outbox, monkeypatch, shape):
    """Check of bc245b5 (P3): older code queued Monday's alert ($1,200), and
    its send-free Recompute, after you added cash, saved $1,800. This
    version sent the queued email, and logged the orders it carried. You
    took the cash back out, and a Recompute here found the $1,200 again: it
    said "recomputed after the alert: these orders were not emailed", on
    the signal and as the alert — the log says the email carried exactly
    these."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, shape)
    _older_recompute(shape, "2026-11-09 18:00", 1.5)
    rec["t"] = et("2026-11-09 18:20")
    jobs.run_daily(svc, now=et("2026-11-09 18:20"))                # this version sends it
    assert outbox == [REBALANCE_TUE] and load_state()["last_alert_email"]["orders"]
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, 1.0)
    _recompute(client, monkeypatch, "2026-11-09 18:40")             # Monday's again
    page = _page(client)
    assert (_orders(page["alert"]["trades"]), page["email"], page["alert"]["email"]) == (
        MONDAY, "sent", "sent")
    svc.ledger.close()


@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331"])
def test_an_older_alert_stays_offered_after_the_next_close(outbox, monkeypatch, shape):
    """Check of bc245b5 (P2): auto-record off (the default). A fill was
    entered on Monday at 16:20 — after the close, before older code's 16:40
    run computed Monday's alert — dated Monday. Once Tuesday's run replaced
    the report, the page read the alert (saved before ledger versions) by
    its session's close: "recorded since", so nothing to record from it,
    though nothing was recorded after its orders were computed. The alert's
    own report says when they were."""
    svc, rec = _services(auto=False)
    rec["t"] = et("2026-11-09 16:20")
    svc.ledger.record_trade("UUP", "buy", 1.0, 28.0, S, source="manual")
    _emailed_by_older_code(svc, shape)                              # its 16:40 run
    rec["t"] = et("2026-11-09 17:00")
    jobs.run_daily(svc, now=et("2026-11-09 17:00"))                 # adopts it
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 17:05")
    assert _page(client)["alert"]["recorded"] is False
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["session"] == "2026-11-10"
    _pin(monkeypatch, "2026-11-10 16:45")
    alert = _page(client)["alert"]
    assert (alert["session"], alert["recorded"]) == (S, False)
    svc.ledger.close()


# ------------------------------------------------ the check of bc245b5, continued


@pytest.mark.parametrize("auto", [False, True], ids=["auto-record off", "auto-record on"])
@pytest.mark.parametrize("shape", ["bbab40b", "1fd8331"])
def test_an_alert_older_code_sent_on_a_retry_stays_on_the_page(outbox, monkeypatch, shape, auto):
    """Check of bc245b5 (P3): older code queued Monday's alert while SMTP
    was down, and its retry sent it at 17:00, logged with that tick's start,
    not the 16:40 its orders were built at. Nothing says whether it carried
    them: their batch has no ledger version, so it can't say ("unconfirmed").
    bc245b5 left the record off the page: no Orders section to record from,
    and no word that auto-record would book them. A recompute here that
    found other orders then took the alert's place, pre-selected, while
    Tuesday's close booked Monday's. Orders an alert email for the session
    may have carried are the alert, kept through recomputes and never
    pre-selected."""
    svc, rec = _services(auto=auto)
    _queued_by_older_code(svc, monkeypatch, outbox, shape)
    _sent_by_older_codes_retry("2026-11-09 17:00")
    rec["t"] = et("2026-11-09 17:20")
    jobs.run_daily(svc, now=et("2026-11-09 17:20"))                # a tick after the upgrade
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 17:25")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["email"], alert["auto_record"]) == (
        MONDAY, "unconfirmed", auto)
    _optimizer_finds(svc, 1.5)
    _recompute(client, monkeypatch, "2026-11-09 17:40")             # cash added
    page = _page(client)
    assert (_orders(page["trades"]), page["email"]) == (MORE, "recomputed")
    assert (_orders(page["alert"]["trades"]), page["alert"]["email"]) == (MONDAY, "unconfirmed")
    if auto:
        svc.advance_on_refresh = True
        rec["t"] = et("2026-11-10 16:40")
        jobs.run_daily(svc, now=et("2026-11-10 16:40"))
        assert _held(svc) == pytest.approx(BOOKED)
    svc.ledger.close()


@pytest.mark.parametrize("tick", ["2026-11-09 18:20", "2026-11-09 18:03"],
                         ids=["the next tick", "a tick 3 minutes on"])
@pytest.mark.parametrize("marked_by", ["913c8b1", "3fb74c6"])
def test_a_sent_mark_older_code_put_on_its_recompute_reads_unconfirmed(
        outbox, monkeypatch, marked_by, tick):
    """Check of bc245b5 (P3): the first email versions queued Monday's alert
    ($1,200), and their send-free Recompute, after you added cash, saved
    $1,800 and re-armed auto-record with them. 913c8b1's tick sent the
    queued email and, matching by session and kind alone, marked the $1,800
    "sent"; 3fb74c6's next tick took them as the alert, "sent", the same
    way. Their batch agrees with the $1,800 and has no ledger version, so
    nothing contradicted the mark: they read as the orders the email
    carried. A mark made without a report id is only as sure as the log
    makes it: the email went out after the $1,800 were built, on a later
    tick, so nothing says which orders it carried. Check of 5c0a07e (C,
    P3): so too with that tick 3 minutes after the Recompute — a send
    logged within five minutes of the build read as that job's, though the
    first email versions logged their job's start, the time they stamped
    the report with: a send logged at another time was another job's."""
    svc, rec = _services(auto=False)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    _sent_by_older_codes_tick(tick)
    st = load_state()
    if marked_by == "913c8b1":
        st["last_report_meta"] = {"email": "sent"}
    else:
        st["last_alert"] = {"report": st["last_report"], "ledger_version": None,
                            "email": "sent", "id": None}
    state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:30")
    page = _page(client)
    assert page["email"] == "unconfirmed"
    if marked_by == "3fb74c6":
        assert page["alert"]["email"] == "unconfirmed"
    rec["t"] = et("2026-11-09 18:40")
    jobs.run_daily(svc, now=et("2026-11-09 18:40"))
    _pin(monkeypatch, "2026-11-09 18:45")
    page = _page(client)
    assert (page["email"], page["alert"]["email"], _orders(page["alert"]["trades"])) == (
        "unconfirmed", "unconfirmed", MORE)
    svc.ledger.close()


@pytest.mark.parametrize("auto", [False, True], ids=["auto-record off", "auto-record on"])
def test_the_orders_a_first_version_email_carried_are_offered_and_armed_once_it_goes(
        outbox, monkeypatch, auto):
    """Check of bc245b5 (P2): the first email versions queued Monday's alert
    ($1,200) while SMTP was down. Their send-free Recompute, after you added
    cash, saved $1,800 and re-armed auto-record with them. This version sent
    the email on Tuesday at 09:00 and dropped the batch no email carried. But
    nothing took its place: the orders the email told you to place were
    never offered to record, nor booked, nor held for (Tuesday's close
    passed in silence). The orders its text lists are the alert, "sent",
    and auto-record is armed with them: it books what reached you — the
    $1,800 recomputed after it (the check of 1e1362b)."""
    svc, rec = _services(auto=auto)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    emailed = [(t["symbol"], round(t["quantity"], 4), round(t["price"], 2),
                round(t["target_weight"], 3)) for t in load_state()["last_report"]["trades"]]
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    rec["t"] = et("2026-11-10 09:00")
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))                # delivers the queued email
    assert outbox == [REBALANCE_TUE]
    assert _orders(load_state()["pending_fills"]["trades"]) == MONDAY
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 09:05")
    page = _page(client)
    assert (_orders(page["trades"]), page["email"]) == (MORE, "recomputed")
    alert = page["alert"]
    assert (_orders(alert["trades"]), alert["email"], alert["recorded"], alert["late"],
            alert["auto_record"]) == (MONDAY, "sent", False, False, auto)
    assert [(t["symbol"], t["quantity"], t["price"], t["target_weight"])
            for t in alert["trades"]] == emailed            # as its text lists them
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    before = _held(svc)
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == (pytest.approx(BOOKED) if auto else before)
    svc.ledger.close()


@pytest.mark.parametrize("auto", [False, True], ids=["auto-record off", "auto-record on"])
def test_the_orders_an_older_queued_email_carried_are_the_alert_once_it_goes(
        outbox, monkeypatch, auto):
    """Check of bc245b5 (P2), the same for 1fd8331's queued email (with its
    fills): this version sent it and armed auto-record with them, but the
    record of the orders it carried was gone, replaced by 1fd8331's
    Recompute ($1,800): with auto-record off there was nothing on the page
    to record them from. The email's orders are the alert, "sent" — the
    $1,800 recomputed after it (the check of 1e1362b)."""
    svc, rec = _services(auto=auto)
    _queued_by_older_code(svc, monkeypatch, outbox, "1fd8331")
    _older_recompute("1fd8331", "2026-11-09 18:00", 1.5)
    rec["t"] = et("2026-11-10 09:00")
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    assert outbox == [REBALANCE_TUE]
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 09:05")
    page = _page(client)
    assert (_orders(page["trades"]), page["email"]) == (MORE, "recomputed")
    alert = page["alert"]
    assert (_orders(alert["trades"]), alert["email"], alert["recorded"], alert["auto_record"]) == (
        MONDAY, "sent", False, auto)
    svc.ledger.close()


def test_a_note_later_code_took_by_a_queued_alerts_text_still_says_when_it_was_computed(
        outbox, monkeypatch):
    """Check of bc245b5 (P3): a fill was entered on Monday at 16:20. That was
    after the close, but before the first email versions' 16:40 run computed
    Monday's alert, which SMTP being down left queued. 1379039's tick noted
    on it when its orders were computed, matched by the orders its text
    lists, and took its report as the alert ("queued"). Its Recompute, after
    you added cash, then saved $1,800. bc245b5 ignored every such note, not
    only 913c8b1's (which matched by session and kind alone). With the
    report replaced, it fell back to the session's close and withdrew the
    alert ("trades were recorded after its session closed"), dropping its
    batch. The alert 1379039 kept carries the orders the email lists, and
    says when they were computed: the email goes."""
    svc, rec = _services(auto=True)
    rec["t"] = et("2026-11-09 16:20")
    svc.ledger.record_trade("UUP", "buy", 1.0, 28.0, S, source="manual")
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    st = load_state()                                   # 1379039's 17:00 tick, SMTP down
    report = st["last_report"]
    st["pending_email"]["computed_at"] = report["generated_at"]
    st["last_alert"] = {"report": report, "ledger_version": None, "email": "queued", "id": None}
    state_mod.save_state(st)
    _older_recompute("1379039", "2026-11-09 17:10", 1.5)          # its Recompute: the report
    st = load_state()
    st["last_report_meta"] = {"ledger_version": None, "email": "recomputed", "id": "r2"}
    state_mod.save_state(st)
    rec["t"] = et("2026-11-09 17:30")
    jobs.run_daily(svc, now=et("2026-11-09 17:30"))
    assert outbox == [REBALANCE_TUE]
    st = load_state()
    assert st["last_alert"]["email"] == "sent" and st["pending_fills"]["alert_session"] == S
    svc.ledger.close()


# ------------------------------------------------------------ the check of 1e1362b


def _fcb279c_saved(email):
    """fcb279c's records: the latest report, saved as the last alert too (it
    kept one), both with the email status ``email`` and no ids."""
    st = load_state()
    fills = st.get("pending_fills") or (st.get("pending_email") or {}).get("fills") or {}
    v = fills.get("ledger_version")
    st["last_report_meta"] = {"ledger_version": v, "email": email}
    st["last_alert"] = {"report": st["last_report"], "ledger_version": v, "email": email}
    state_mod.save_state(st)


def _older_retry_after_its_recompute(svc, monkeypatch, outbox, shape, sent_at):
    """Older code (``shape``: 1fd8331, 7f23859 or fcb279c) queued Monday's
    alert ($1,200) while SMTP was down; its Recompute signal now at 18:00,
    after you added cash, saved $1,800 (fcb279c: as the last alert too,
    "recomputed"); its retry sent the queued email at ``sent_at``, arming
    auto-record with the $1,200 (older code armed up to the close), and
    fcb279c marked its records "sent", by session and kind."""
    _queued_by_older_code(svc, monkeypatch, outbox, "1fd8331" if shape == "1fd8331" else "7f23859")
    _older_recompute(shape, "2026-11-09 18:00", 1.5)
    if shape == "fcb279c":
        _fcb279c_saved("recomputed")
    _sent_by_older_codes_retry(sent_at)
    if shape == "fcb279c":
        _fcb279c_saved("sent")


@pytest.mark.parametrize("shape", ["1fd8331", "7f23859", "fcb279c"])
def test_older_codes_late_retry_books_nothing_though_its_recompute_replaced_the_orders(
        outbox, monkeypatch, shape):
    """Check of 1e1362b (older F1, P2; B, P3): older code queued Monday's
    alert ($1,200) while SMTP was down; its Recompute signal now at 18:00,
    after you added cash, saved $1,800; its retry sent the queued email on
    Tuesday at 15:45 — after the 15:30 end of the window it names (older
    code's deadline was the close) — arming auto-record with the $1,200.
    This version dropped such a batch only if its orders were the alert's or
    the latest report's — the $1,800, here: Tuesday's close booked orders
    whose email came too late to place, never on the page. And fcb279c's
    $1,800, its last alert, read too late to place by that email's time,
    though no email carried them and the page offered them from Monday
    evening. The batch older code armed on a late delivery goes, whatever
    its orders; orders that email didn't carry are judged by when they were
    computed."""
    svc, rec = _services(auto=True)
    _older_retry_after_its_recompute(svc, monkeypatch, outbox, shape, "2026-11-10 15:45")
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))                # a tick after the upgrade
    assert "pending_fills" not in load_state()
    if shape == "fcb279c":
        client = _client(monkeypatch, svc)
        _pin(monkeypatch, "2026-11-10 15:55")
        alert = _page(client)["alert"]
        assert (_orders(alert["trades"]), alert["email"], alert["late"], alert["recorded"],
                alert["auto_record"]) == (MORE, "recomputed", False, False, False)
    before = _held(svc)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == before and "last_auto_record" not in load_state()
    svc.ledger.close()


@pytest.mark.parametrize("shape", ["1fd8331", "7f23859", "fcb279c"])
def test_a_recompute_here_after_the_window_keeps_the_alert_older_code_emailed_in_time(
        outbox, monkeypatch, shape):
    """Check of 1e1362b (older G, P2): older code emailed Monday's alert
    ($1,200) at 16:40, in time, and armed auto-record with it; its Recompute
    signal now at 18:00, after you added cash, saved $1,800. After the
    upgrade, a Recompute here on Tuesday at 15:45 — after the 15:30 end of
    the window, the cash taken back out — found the $1,200 again: they read
    too late to place (nothing pre-selected) beside "auto-record will book
    these", and the next run dropped the batch the in-time email armed:
    Tuesday's close booked nothing. The batch older code armed on delivery
    says what the email carried, and when it went out: those orders are the
    alert, offered in time."""
    svc, rec = _services(auto=True)
    _emailed_by_older_code(svc, "1fd8331" if shape == "1fd8331" else "7f23859")
    if shape == "fcb279c":
        _fcb279c_saved("sent")
    _older_recompute(shape, "2026-11-09 18:00", 1.5)
    if shape == "fcb279c":
        _fcb279c_saved("recomputed")
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, 1.0)
    rec["t"] = et("2026-11-10 15:45")
    _recompute(client, monkeypatch, "2026-11-10 15:45")
    _pin(monkeypatch, "2026-11-10 15:50")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["email"], alert["late"], alert["auto_record"]) == (
        MONDAY, "sent", False, True)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == pytest.approx(BOOKED)
    svc.ledger.close()


@pytest.mark.parametrize("auto", [False, True], ids=["auto-record off", "auto-record on"])
@pytest.mark.parametrize("shape", ["1fd8331", "7f23859", "fcb279c"])
def test_the_orders_an_email_older_code_sent_after_its_recompute_carried_are_the_alert(
        outbox, monkeypatch, shape, auto):
    """Check of 1e1362b (older-new-2, P2): older code queued Monday's alert
    ($1,200) while SMTP was down; its Recompute signal now at 18:00, after
    you added cash, saved $1,800; its retry sent the queued email at 18:20,
    in time, arming auto-record with the $1,200. This version made an
    email's orders the alert when it sent one older code had queued — not
    when older code did: the page showed no alert to record them from
    (1fd8331, 7f23859), or offered the $1,800 no email carried, pre-selected,
    while auto-record booked the $1,200 (fcb279c: its last alert, marked
    "sent" by session and kind). The batch older code armed on delivery says
    what the email carried: those orders are the alert, "sent"."""
    svc, rec = _services(auto=auto)
    _older_retry_after_its_recompute(svc, monkeypatch, outbox, shape, "2026-11-09 18:20")
    rec["t"] = et("2026-11-09 18:40")
    jobs.run_daily(svc, now=et("2026-11-09 18:40"))                # a tick after the upgrade
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:45")
    page = _page(client)
    assert (_orders(page["trades"]), page["email"]) == (MORE, "recomputed")
    alert = page["alert"]
    assert (_orders(alert["trades"]), alert["email"], alert["recorded"], alert["late"],
            alert["auto_record"]) == (MONDAY, "sent", False, False, auto)
    before = _held(svc)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == (pytest.approx(BOOKED) if auto else before)
    svc.ledger.close()


@pytest.mark.parametrize("seconds,armed,email", [
    (0, False, "unconfirmed"), (2, False, "unconfirmed"), (90, False, "unconfirmed"),
    (20 * 60, False, "unconfirmed"), (90, True, "sent")],
    ids=["an instant job", "a 2-second job", "a 90-second job", "the next tick",
         "a 90-second job, its batch armed"])
def test_an_alert_fcb279c_emailed_reads_as_sent_only_as_far_as_its_records_say(
        outbox, monkeypatch, seconds, armed, email):
    """Check of 1e1362b (older SLOW, P3): fcb279c on logged when an email
    went out — after the price refresh, the build and SMTP — not the job's
    start its report was stamped with (only bbab40b to 7f23859 stamped both
    so). The batch that said what the email carried gone (with auto-record
    off, the next session's run clears it: here, as if it had), an alert it
    emailed in time, in a job of a second or more, read "unconfirmed":
    nothing pre-selected, beside a note that an earlier version didn't
    record which orders its email carried. 5c0a07e read a send logged
    within five minutes of the build as that job's; the check of 5c0a07e
    (C, P3) found a tick that sent a queued email minutes after fcb279c's
    Recompute logged the same way, and the Recompute's orders, never
    emailed, pre-selected as sent. Nothing fcb279c kept tells the two
    apart: while the batch it armed on delivery says what its email
    carried, its alert reads sent; once that batch is gone, unconfirmed —
    true either way. The check of 9364abc (P3) found a send logged in the
    build's own second no surer: fcb279c's Recompute retried the queue at
    its start, in that second, and marked the orders it rebuilt "sent"."""
    from datetime import datetime, timedelta
    svc, rec = _services(auto=False)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] == REBALANCE_TUE
    st = load_state()
    report, v = st["last_report"], st["last_alert"]["ledger_version"]
    at = datetime.fromisoformat(report["generated_at"]) + timedelta(seconds=seconds)
    state_mod.save_state({
        **{k: st[k] for k in KEPT},
        "last_report_meta": {"ledger_version": v, "email": "sent"},
        "last_alert": {"report": report, "ledger_version": v, "email": "sent"},
        "last_email": {"at": at.isoformat(), "subject": REBALANCE_TUE, "kind": "rebalance",
                       "session": S},
        **({"pending_fills": {"alert_session": S, "trades": report["trades"],
                              "ledger_version": v}} if armed else {})})
    rec["t"] = et("2026-11-09 17:30")
    jobs.run_daily(svc, now=et("2026-11-09 17:30"))                # judged once, and kept
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 17:35")
    page = _page(client)
    assert page["email"] == page["alert"]["email"] == email
    svc.ledger.close()


@pytest.mark.parametrize("target,dollars,shares,left", [
    (0.0004, 1200.0, 13.2, 5.0),           # "-> 0.0%": under 0.05%, not an exit
    (0.0, 20 * 90.9, 20.0, 0.0),           # the shares it names cover the holding
], ids=["under 0.05%", "an exit"])
def test_a_sell_a_first_version_email_lists_at_0_0_percent_sells_all_only_if_its_shares_do(
        outbox, monkeypatch, target, dollars, shares, left):
    """Check of 1e1362b (older-new-3, P3): the first email versions' text
    gives weights to a tenth of a percent, so a sell whose target is under
    0.05% reads "-> 0.0%". Armed from that text (their Recompute had armed
    other orders: _arm_carried), auto-record took it for an exit and sold
    every share held — 20, where the email said $1,200, 15 at Tuesday's
    close, and where the same order booked from its own batch sells 15. A
    target the text rounds to 0.0% is an exit only if the shares it names
    cover the holding."""
    from fakes import FakeServices
    svc, rec = _services(auto=True)

    def suggestions(cash=None):
        out = FakeServices.suggestions(svc, cash)
        out["trades"] = [dict(t, dollars=-dollars, quantity=shares, target_weight=target)
                         if t["symbol"] == "TLT" else t for t in out["trades"]]
        return out
    svc.suggestions = suggestions
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    assert "20.0% -> 0.0%" in load_state()["pending_email"]["text"]
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    rec["t"] = et("2026-11-10 09:00")
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))                # sent, armed from its text
    assert outbox == [REBALANCE_TUE]
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc).get("TLT", 0.0) == pytest.approx(left)
    svc.ledger.close()


# ------------------------------------------------------------ the check of 5c0a07e


def _retried_with_a_report_id(svc, monkeypatch, outbox, at):
    """57a45c1 to c301356 — report ids, nothing said of lateness — queued
    Monday's alert while SMTP was down; their retry sent it at ``at`` (their
    deadline was the close), arming auto-record with its fills, and marked
    the latest report and the last alert sent by report id."""
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] is None
    st = load_state()
    queued, rid = st["pending_email"], st["last_report_meta"]["id"]
    v = queued["fills"]["ledger_version"]
    state_mod.save_state({
        **{k: st[k] for k in KEPT},
        "last_report_meta": {"ledger_version": v, "email": "sent", "id": rid},
        "last_alert": {"report": st["last_report"], "ledger_version": v, "email": "sent",
                       "id": rid},
        "last_email": {"at": et(at).isoformat(timespec="seconds"), "subject": REBALANCE_TUE,
                       "kind": "rebalance", "session": S},
        "pending_fills": {"alert_session": S, "trades": queued["fills"]["trades"],
                          "ledger_version": v}})


@pytest.mark.parametrize("cleared", [False, True],
                         ids=["its batch armed", "its batch cleared by the next run"])
def test_an_alert_with_a_report_id_older_code_retried_after_its_window_reads_too_late(
        outbox, monkeypatch, cleared):
    """Check of 5c0a07e (A, P3): 57a45c1 to c301356 kept report ids but said
    nothing of lateness, and retried an alert up to the close: Monday's,
    queued while SMTP was down, went out on Tuesday at 15:45 — after the
    15:30 end of its window. 5c0a07e judged only alerts without an id by
    when their email went out: the first run after the upgrade dropped the
    batch that retry armed, as too late to place, while the page offered
    the alert in time, both orders pre-selected — as it did with that batch
    already gone (auto-record off: older code's next run cleared it). Only
    alerts that say whether they came too late (this version's, and those
    from 066d733 on) aren't judged again."""
    svc, rec = _services(auto=not cleared)
    _retried_with_a_report_id(svc, monkeypatch, outbox, "2026-11-10 15:45")
    if cleared:
        st = load_state()
        st.pop("pending_fills")
        state_mod.save_state(st)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))                # a tick after the upgrade
    assert "pending_fills" not in load_state()
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 15:55")
    alert = _page(client)["alert"]
    assert (alert["email"], alert["late"], alert["auto_record"]) == ("sent", True, False)
    before = _held(svc)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == before and "last_auto_record" not in load_state()
    svc.ledger.close()


@pytest.mark.parametrize("sent_at", ["2026-11-09 18:03", "2026-11-09 18:20"],
                         ids=["a tick 3 minutes on", "the next tick"])
def test_orders_fcb279c_recomputed_dont_read_as_the_queued_email_a_tick_sent_minutes_on(
        outbox, monkeypatch, sent_at):
    """Check of 5c0a07e (C, P3): fcb279c queued Monday's alert ($1,200)
    while SMTP was down; its Recompute signal now at 18:00, after you added
    cash, saved $1,800 as the latest report and the last alert
    ("recomputed"); a tick sent the queued $1,200 email, and fcb279c marked
    the $1,800 "sent", by session and kind. Auto-record off, its next run
    cleared the batch that delivery armed (here, as if it had). 5c0a07e read
    a send logged within five minutes of the orders' build as the job that
    built them: with the tick 3 minutes on, the $1,800 — never emailed —
    read sent, pre-selected. Nothing says which orders that email carried:
    unconfirmed, as with a tick 20 minutes on."""
    svc, rec = _services(auto=False)
    _older_retry_after_its_recompute(svc, monkeypatch, outbox, "fcb279c", sent_at)
    st = load_state()
    st.pop("pending_fills")
    state_mod.save_state(st)
    rec["t"] = et("2026-11-09 18:30")
    jobs.run_daily(svc, now=et("2026-11-09 18:30"))
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:35")
    page = _page(client)
    assert (_orders(page["alert"]["trades"]), page["email"], page["alert"]["email"]) == (
        MORE, "unconfirmed", "unconfirmed")
    svc.ledger.close()


# ------------------------------------------------------------ the check of 9364abc


@pytest.mark.parametrize("cleared", [False, True],
                         ids=["its batch armed", "its batch cleared by the next run"])
def test_orders_fcb279c_recomputed_dont_read_as_the_queued_email_its_next_recompute_sent(
        outbox, monkeypatch, cleared):
    """Check of 9364abc (P3): fcb279c queued Monday's alert ($1,200) while
    SMTP was down; its Recompute signal now at 18:00, after you added cash,
    saved $1,800 as the latest report and the last alert ("recomputed"). A
    second Recompute at 18:10, SMTP back, retried the queue first, in its
    own job: the $1,200 email went out at the job's start, logged in the
    second the rebuild was stamped with, fcb279c marked the $1,800 "sent"
    by session and kind, and the rebuild, finding them again, kept that.
    While the batch that delivery armed says the email carried the $1,200,
    those are the alert, sent, and the $1,800 recomputed. Auto-record off,
    its next run cleared that batch (here, as if it had): 9364abc read the
    $1,800 — never emailed — as sent, by that second, pre-selected.
    fcb279c's own send came after the price refresh, the build and SMTP; a
    send it logged in the build's second is its Recompute's retry as
    likely: nothing it kept says which orders that email carried —
    unconfirmed."""
    svc, rec = _services(auto=False)
    _older_retry_after_its_recompute(svc, monkeypatch, outbox, "fcb279c", "2026-11-09 18:10")
    _older_recompute("fcb279c", "2026-11-09 18:10", 1)      # the rebuild after its retry
    _fcb279c_saved("sent")
    if cleared:
        st = load_state()
        st.pop("pending_fills")
        state_mod.save_state(st)
    rec["t"] = et("2026-11-09 18:30")
    jobs.run_daily(svc, now=et("2026-11-09 18:30"))                # a tick after the upgrade
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:35")
    page = _page(client)
    alert = page["alert"]
    if cleared:
        assert (_orders(alert["trades"]), page["email"], alert["email"]) == (
            MORE, "unconfirmed", "unconfirmed")
    else:
        assert (_orders(page["trades"]), page["email"]) == (MORE, "recomputed")
        assert (_orders(alert["trades"]), alert["email"]) == (MONDAY, "sent")
    svc.ledger.close()


def test_orders_7502033_put_back_after_their_window_read_in_time_as_it_offered_them(
        outbox, monkeypatch):
    """Check of 9364abc (P3): 7502033, alert emails paused, offered Monday's
    orders ($1,200) on the page at 16:40, in their window; its Recompute at
    18:00, cash added, offered $1,800; one on Tuesday at 15:45, after the
    15:30 end of the window, found the $1,200 again — orders it had offered
    in their window: it kept which it had (shown_in_time), and flagged only
    orders that came too late. The first run after the upgrade judged them
    by when they were computed: too late to place, nothing pre-selected.
    No email in the log saying when they reached you, orders older code
    kept as offered in their window read in time, as a recompute here
    reads them."""
    svc, rec = _services(auto=False)
    svc.ledger.set_setting("email_enabled", "0")
    _optimizer_finds(svc, 1.0)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
    client = _client(monkeypatch, svc)
    for at, found in (("2026-11-09 18:00", 1.5), ("2026-11-10 15:45", 1.0)):
        _optimizer_finds(svc, found)
        rec["t"] = et(at)
        _recompute(client, monkeypatch, at)
    st = load_state()                   # as 7502033 left it: orders in time unflagged
    assert st["last_alert"].pop("late") is False
    st["last_alert"].pop("cash_version", None)
    assert st["shown_in_time"]["session"] == S and len(st["shown_in_time"]["orders"]) == 2
    state_mod.save_state(st)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))                # a tick after the upgrade
    _pin(monkeypatch, "2026-11-10 15:52")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["late"]) == (MONDAY, False)
    assert load_state()["last_alert"]["late"] is False              # judged once, and kept
    svc.ledger.close()


# ------------------------------------------------------------ the check of af8b8a2


def _as_7502033_left_it(alone=False):
    """The records as 7502033 left them: no lateness kept but its flag on
    orders that came too late (here, none), no cash revision, no note that
    they came too late (it added one only if the run it repeated did) — and,
    ``alone``, the orders it kept as offered on the page in their window
    the last alert's alone (as it began a list on a Recompute of a session
    older code ran)."""
    st = load_state()
    alert = st["last_alert"]
    alert.pop("late")
    alert.pop("cash_version", None)
    for report in (alert["report"], st["last_report"]):
        report["notes"] = [n for n in report["notes"] if "came too late to place" not in n]
    if alone:
        st["shown_in_time"] = {"session": S, "orders": [jobs._as_kept(alert["report"]["trades"])]}
    state_mod.save_state(st)


@pytest.mark.parametrize("found", [1.5, 1.0], ids=[
    "older code's Recompute after the window found them", "older code's run came after it"])
def test_orders_older_code_computed_after_their_window_dont_read_in_time_by_7502033s_list(
        outbox, monkeypatch, found):
    """Check of af8b8a2 (P3): alert emails paused, older code (fcb279c) left
    Monday's alert computed on Tuesday at 15:40, after the 15:30 end of the
    window it names — by its Recompute, cash added ($1,800: its run had
    offered $1,200 on Monday evening), or by its run itself, the Mac asleep
    through the evening and the window ($1,200) — and flagged nothing (no
    version before 7502033 did). 7502033's Recompute at 15:45 found them
    again: with no list for Monday yet, it began one with the last alert's
    orders, taken as offered in their window — it checked only its own
    flag — so it didn't flag them, and kept them as offered in time.
    af8b8a2 read them so: in time, pre-selected. A list of one entry may be
    just that: they're judged by when they were computed, too late to
    place — and a recompute here that finds them again doesn't take that
    list for them either. Either path leaves the same records, built here:
    the orders a Recompute at 15:45 found, as 7502033 left them, its list
    holding them alone (the check of 4af1538 ran both paths with the real
    fcb279c and 7502033 code: they read the same)."""
    svc, rec = _services(auto=False)
    svc.ledger.set_setting("email_enabled", "0")
    _optimizer_finds(svc, 1.0)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, found)
    rec["t"] = et("2026-11-10 15:45")
    _recompute(client, monkeypatch, "2026-11-10 15:45")
    _as_7502033_left_it(alone=True)
    expected = MORE if found == 1.5 else MONDAY
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))                # a tick after the upgrade
    _pin(monkeypatch, "2026-11-10 15:52")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["late"]) == (expected, True)
    assert load_state()["last_alert"]["late"] is True
    rec["t"] = et("2026-11-10 15:55")
    _recompute(client, monkeypatch, "2026-11-10 15:55")             # finds them once more
    _pin(monkeypatch, "2026-11-10 15:57")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["late"]) == (expected, True)
    svc.ledger.close()


LESS = [("SPY", "buy", 900), ("TLT", "sell", -900)]


@pytest.mark.parametrize("session,offered,late", [
    (S, [MONDAY, MORE], False),
    (S, [MONDAY], True),
    ("2026-11-06", [MONDAY, MORE], True),
    (S, [MORE, LESS], True),
], ids=["offered in their window", "a list of one entry: maybe 7502033's start",
        "another session's list", "a list of other orders"])
def test_7502033s_list_vouches_only_for_orders_it_offered_in_their_window(
        session, offered, late):
    """Check of af8b8a2 (test coverage): orders older code saved, computed
    after their window, nothing in the email log saying when they reached
    you, read in time only if 7502033's list for their session holds them
    — and holds more than that one entry, which it may have begun with the
    last alert's orders unchecked."""
    def trades(orders):
        return [{"symbol": s, "side": side, "dollars": float(d)} for s, side, d in orders]

    report = {"session": S, "kind": "rebalance", "trades": trades(MONDAY), "notes": [],
              "generated_at": "2026-11-10T15:45:00-05:00"}
    state = {"shown_in_time": {"session": session,
                               "orders": [jobs._as_kept(trades(o)) for o in offered]}}
    assert jobs._older_late(state, report) is late


def test_a_report_2a3a7fd_took_as_the_alert_reads_as_sent_by_its_time(outbox, monkeypatch):
    """Check of af8b8a2 (test coverage): bbab40b emailed Monday's alert at
    16:40, logged with the job's start — the second it stamped the report
    with. 2a3a7fd's first run, finding no last alert, took that report as
    the alert, "sent": the alert with the id key (None), and the meta
    {"ledger_version", "email"}, fcb279c's shape — but beside an alert with
    the key. Both read "sent", by that second, as the first versions'
    records do: only fcb279c's read unconfirmed whenever its email went
    out."""
    svc, rec = _services(auto=False)
    _emailed_by_older_code(svc, "bbab40b")
    st = load_state()
    st["last_alert"] = {"report": st["last_report"], "ledger_version": None, "email": "sent",
                        "id": None, "late": False}
    st["last_report_meta"] = {"ledger_version": None, "email": "sent"}
    state_mod.save_state(st)
    rec["t"] = et("2026-11-09 18:30")
    jobs.run_daily(svc, now=et("2026-11-09 18:30"))                # a tick after the upgrade
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:35")
    page = _page(client)
    assert (_orders(page["alert"]["trades"]), page["email"], page["alert"]["email"]) == (
        MONDAY, "sent", "sent")
    svc.ledger.close()


@pytest.mark.parametrize("case", ["7502033's list", "fcb279c's email log"])
def test_the_page_reads_an_older_alerts_lateness_as_the_first_run_will(
        outbox, monkeypatch, case):
    """Check of af8b8a2 (P3): before the first run after the upgrade (catch-up's
    refit holding the job lock, say), the page read older code's alert by
    when its orders were computed alone — late, nothing pre-selected — and
    after it, as that run judged it, by the email log or the orders 7502033
    kept as offered in their window: in time. The page reads it as the run
    will: 7502033 offered Monday's orders ($1,200) in their window, its
    Recompute put them back after it, alert emails paused (as
    test_orders_7502033_put_back_after_their_window_read_in_time_as_it_offered_them);
    or fcb279c emailed them on Monday evening and its Recompute on Tuesday
    at 15:45, after the window, found them again, stamping them anew."""
    svc, rec = _services(auto=False)
    client = _client(monkeypatch, svc)
    if case == "7502033's list":
        svc.ledger.set_setting("email_enabled", "0")
        _optimizer_finds(svc, 1.0)
        assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
        for at, found in (("2026-11-09 18:00", 1.5), ("2026-11-10 15:45", 1.0)):
            _optimizer_finds(svc, found)
            rec["t"] = et(at)
            _recompute(client, monkeypatch, at)
        _as_7502033_left_it()
        assert len(load_state()["shown_in_time"]["orders"]) == 2
    else:
        _fcb279c_recomputed(svc, "2026-11-10 15:45")
    _pin(monkeypatch, "2026-11-10 15:48")
    alert = _page(client)["alert"]                                  # before the first run
    assert (_orders(alert["trades"]), alert["late"]) == (MONDAY, False)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))
    _pin(monkeypatch, "2026-11-10 15:52")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["late"]) == (MONDAY, False)
    svc.ledger.close()


def _913c8b1_rebuilt(svc, monkeypatch, outbox):
    """7f23859 queued Monday's alert ($1,200) while SMTP was down; its
    Recompute at 18:00, cash added, saved $1,800. 913c8b1's Recompute at
    18:10, SMTP back, retried the queue at its start — the $1,200 email went
    out, arming auto-record with them — marked the records of its session
    and kind "sent", and its rebuild kept the $1,800 so, under a report id
    of its own."""
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    _sent_by_older_codes_retry("2026-11-09 18:10")           # 913c8b1's Recompute, at its start
    st = load_state()                                          # ...and its rebuild
    report = {**st["last_report"], "generated_at": "2026-11-09T18:10:00-05:00"}
    v = st["pending_fills"]["ledger_version"]
    st["last_report"] = report
    st["last_report_meta"] = {"ledger_version": v, "email": "sent", "id": "rebuilt"}
    st["last_alert"] = {"report": report, "ledger_version": v, "email": "sent", "id": "rebuilt",
                        "late": False}
    state_mod.save_state(st)


@pytest.mark.parametrize("auto", [False, True], ids=["auto-record off", "auto-record on"])
def test_orders_913c8b1_rebuilt_dont_read_as_the_queued_email_its_recompute_sent(
        outbox, monkeypatch, auto):
    """Check of af8b8a2 (pre-existing, P3): 7f23859 queued Monday's alert
    ($1,200) while SMTP was down; its Recompute signal now at 18:00, cash
    added, saved $1,800. After the upgrade to 913c8b1 (any version from
    57a45c1 to it), its Recompute at 18:10, SMTP back, retried the queue at
    its start: the $1,200 email went out, arming auto-record with them on
    delivery, and — the email carrying no report id — 913c8b1 marked the
    records of its session and kind "sent": the $1,800, which its rebuild
    found again and kept so, under a report id of its own. With an id they
    read as sent, pre-selected, while auto-record booked the $1,200. The
    batch that email armed as it went out says it carried others: the
    $1,800 were recomputed, and the $1,200 it carried are the alert on the
    page — judged once, and kept so once that batch is gone."""
    svc, rec = _services(auto=auto)
    _913c8b1_rebuilt(svc, monkeypatch, outbox)
    rec["t"] = et("2026-11-09 18:30")
    jobs.run_daily(svc, now=et("2026-11-09 18:30"))                # a tick after the upgrade
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:35")
    page = _page(client)
    alert = page["alert"]
    assert (_orders(page["trades"]), page["email"]) == (MORE, "recomputed")
    assert (_orders(alert["trades"]), alert["email"], alert["auto_record"]) == (
        MONDAY, "sent", auto)
    st = load_state()                  # the batch gone (booked, say: here, as if it had)
    st.pop("pending_fills")
    state_mod.save_state(st)
    page = _page(client)
    assert (page["email"], page["alert"]["email"]) == ("recomputed", "sent")   # judged once
    svc.ledger.close()


def test_orders_fcb279c_recomputed_after_their_window_dont_read_in_time_by_its_email(
        outbox, monkeypatch):
    """Check of af8b8a2 (pre-existing, P3): fcb279c emailed Monday's alert
    ($1,200) at 16:40, in time, auto-record off; its Recompute on Tuesday at
    15:45, after the 15:30 end of the window, found $1,800 (cash added) and
    saved them as the last alert, "recomputed" — its own record: the email
    didn't carry them. The batch gone (the next session's run clears it:
    here, as if it had), nothing said what that email carried, and the
    $1,800 were judged by its time: in time, pre-selected — orders computed
    after their window, never emailed. Orders older code saved as
    recomputed are judged by when they were computed, unless something
    says the email carried them."""
    svc, rec = _services(auto=False)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] == REBALANCE_TUE
    st = load_state()
    v = st["last_alert"]["ledger_version"]
    report = {**st["last_report"], "generated_at": "2026-11-10T15:45:00-05:00",
              "trades": [dict(t, dollars=t["dollars"] * 1.5, quantity=t["quantity"] * 1.5)
                         for t in st["last_report"]["trades"]]}
    state_mod.save_state({
        **{k: st[k] for k in KEPT if k != "last_report"}, "last_report": report,
        "last_report_meta": {"ledger_version": v, "email": "recomputed"},
        "last_alert": {"report": report, "ledger_version": v, "email": "recomputed"},
        "last_email": {"at": "2026-11-09T16:40:00-05:00", "subject": REBALANCE_TUE,
                       "kind": "rebalance", "session": S}})
    client = _client(monkeypatch, svc)
    for at in ("2026-11-10 15:48", "2026-11-10 15:52"):            # before the first run, after
        if at > "2026-11-10 15:50":
            rec["t"] = et("2026-11-10 15:50")
            jobs.run_daily(svc, now=et("2026-11-10 15:50"))
        _pin(monkeypatch, at)
        alert = _page(client)["alert"]
        assert (_orders(alert["trades"]), alert["email"], alert["late"]) == (
            MORE, "recomputed", True)
    svc.ledger.close()


def test_orders_fcb279c_marked_sent_read_unconfirmed_once_its_log_moved_on(
        outbox, monkeypatch):
    """Check of af8b8a2 (pre-existing, P3): the check of 9364abc's case —
    fcb279c's second Recompute retried the queued $1,200 email at its start
    and marked the $1,800 it had saved "sent", by session and kind, its
    rebuild keeping that; auto-record off, the next run cleared the batch —
    but before the upgrade fcb279c sent one more email, a problem report:
    its log, one email long, no longer had the alert's. Nothing said what
    that email carried, and the $1,800, never emailed, read sent,
    pre-selected. fcb279c's "sent", nothing saying which orders its email
    carried, is unconfirmed, whether its log still has that email or not."""
    svc, rec = _services(auto=False)
    _older_retry_after_its_recompute(svc, monkeypatch, outbox, "fcb279c", "2026-11-09 18:10")
    _older_recompute("fcb279c", "2026-11-09 18:10", 1)      # the rebuild after its retry
    _fcb279c_saved("sent")
    st = load_state()
    st.pop("pending_fills")
    st["last_email"] = {"at": "2026-11-09T18:20:00-05:00",
                        "subject": "[PFM] Problem: closing-price download failed",
                        "kind": "error", "session": None}
    state_mod.save_state(st)
    rec["t"] = et("2026-11-09 18:30")
    jobs.run_daily(svc, now=et("2026-11-09 18:30"))                # a tick after the upgrade
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:35")
    page = _page(client)
    assert (_orders(page["alert"]["trades"]), page["email"], page["alert"]["email"]) == (
        MORE, "unconfirmed", "unconfirmed")
    svc.ledger.close()


def test_the_page_doesnt_say_auto_record_books_older_codes_alert_the_first_run_drops(
        outbox, monkeypatch):
    """Check of af8b8a2 (P3): fcb279c processed Monday's session on Tuesday at
    15:45, after the 15:30 end of the window its alert names, emailed it —
    it sent and armed until the close — and armed auto-record with it.
    Before the first run after the upgrade, the page read it too late to
    place, and said auto-record would book it: that run drops the batch
    (this version arms no alert that came too late). The page says what
    that run will do."""
    svc, rec = _services(auto=True)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] == REBALANCE_TUE
    st = load_state()
    v = st["pending_fills"]["ledger_version"]
    report = {**st["last_report"], "generated_at": "2026-11-10T15:45:00-05:00"}
    state_mod.save_state({
        **{k: st[k] for k in KEPT if k != "last_report"}, "last_report": report,
        "last_report_meta": {"ledger_version": v, "email": "sent"},
        "last_alert": {"report": report, "ledger_version": v, "email": "sent"},
        "last_email": {"at": "2026-11-10T15:45:20-05:00", "subject": REBALANCE_TUE,
                       "kind": "rebalance", "session": S},
        "pending_fills": {"alert_session": S, "trades": report["trades"],
                          "ledger_version": v}})
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 15:48")
    alert = _page(client)["alert"]                                  # before the first run
    assert (alert["late"], alert["auto_record"]) == (True, False)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))
    assert "pending_fills" not in load_state()
    _pin(monkeypatch, "2026-11-10 15:52")
    alert = _page(client)["alert"]
    assert (alert["late"], alert["auto_record"]) == (True, False)
    svc.ledger.close()


# ------------------------------------------------------------ the check of 4af1538


@pytest.mark.parametrize("listed,flagged", [(1.5, 1.0), (1.0, 1.5)], ids=[
    "its list began with orders a Recompute found after the window",
    "its list began with the orders its run offered in time"])
def test_a_list_7502033_began_unchecked_doesnt_vouch_under_another_alert_it_flagged(
        outbox, monkeypatch, listed, flagged):
    """Check of 4af1538 (P3): alert emails paused. fcb279c offered Monday's
    orders ($1,200) at 16:40 — and, the first case, its Recompute on Tuesday
    at 15:40, after the 15:30 end of their window, cash added, found $1,800.
    7502033's Recompute at 15:45 found the page's orders again and began its
    list of the orders the page offered in their window with them,
    unchecked; its Recompute at 15:47 found others (the cash back, or
    added), not on that list: it flagged those too late, and they became the
    alert, the list left as it was. A Recompute here that found the list's
    orders again read them in time, pre-selected — in the first case orders
    computed after their window, never offered in it: 4af1538 emptied such a
    list only when the alert held its orders. A list 7502033 left with one
    entry says nothing, whatever the alert: they read too late — in the
    second case, orders its run did offer in their window (the cost, the
    check of 389ec6e: nothing it kept says which — nothing pre-selected, you
    can still tick them). What 7502033 left is the same either way: the test
    builds the list's orders with the run at 16:40."""
    svc, rec = _services(auto=False)
    svc.ledger.set_setting("email_enabled", "0")
    _optimizer_finds(svc, listed)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
    kept = jobs._as_kept(load_state()["last_report"]["trades"])
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, flagged)
    rec["t"] = et("2026-11-10 15:47")
    _recompute(client, monkeypatch, "2026-11-10 15:47")
    st = load_state()                        # as 7502033 left it: the others flagged too late
    assert st["last_alert"]["late"] is True and st["last_alert"]["email"] == "recomputed"
    st["last_alert"].pop("cash_version", None)
    for report in (st["last_alert"]["report"], st["last_report"]):    # (it noted nothing)
        report["notes"] = [n for n in report["notes"] if "came too late to place" not in n]
    st["shown_in_time"] = {"session": S, "orders": [kept]}          # ...its list, as it began it
    state_mod.save_state(st)
    listed_orders, flagged_orders = (MORE, MONDAY) if listed == 1.5 else (MONDAY, MORE)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))                # a tick after the upgrade
    _pin(monkeypatch, "2026-11-10 15:52")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["late"]) == (flagged_orders, True)
    _optimizer_finds(svc, listed)
    rec["t"] = et("2026-11-10 15:55")
    _recompute(client, monkeypatch, "2026-11-10 15:55")             # finds the list's orders
    _pin(monkeypatch, "2026-11-10 15:57")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["late"]) == (listed_orders, True)
    svc.ledger.close()


@pytest.mark.parametrize("judged", [None, "unconfirmed"],
                         ids=["as fcb279c saved it", "as 4af1538 judged it"])
def test_a_check_in_fcb279c_emailed_reads_as_sent(outbox, monkeypatch, judged):
    """Check of 4af1538 (P3): fcb279c's run for Monday found nothing to trade
    (a hold) and emailed the check-in (on by default), marking its report
    "sent" — the meta {"ledger_version", "email"}, no report id — beside no
    alert. 4af1538 read every "sent" fcb279c marked as unconfirmed: the
    Execution page said of the hold that an alert email for its session went
    out without a record of which orders it carried — and the first run
    kept that. Only an alert's mark is that unsure (any alert email for its
    session and kind made it); a check-in carries no orders, and reads as
    sent — as does one 4af1538 judged so, and kept (check of 389ec6e, P3)."""
    svc, rec = _services(auto=False)
    svc.action = "hold"
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert res["kind"] == "hold" and res["emailed"]
    st = load_state()
    state_mod.save_state({
        **{k: st[k] for k in KEPT if k in st},
        "last_report_meta": {"ledger_version": st["last_report_meta"]["ledger_version"],
                             "email": "sent", **({"email": judged, "judged": True} if judged
                                                 else {})},
        "last_email": {"at": "2026-11-09T16:40:00-05:00", "subject": res["emailed"],
                       "kind": "hold", "session": S}})
    client = _client(monkeypatch, svc)
    for at in ("2026-11-09 18:00", "2026-11-09 18:10"):             # before the first run, after
        if at > "2026-11-09 18:05":
            rec["t"] = et("2026-11-09 18:05")
            jobs.run_daily(svc, now=et("2026-11-09 18:05"))
        _pin(monkeypatch, at)
        page = _page(client)
        assert (page["kind"], page["email"], page.get("alert")) == ("hold", "sent", None)
    assert load_state()["last_report_meta"]["email"] == "sent"
    svc.ledger.close()


def _as_read(page):
    """What the Execution page says of the latest signal, and of the alert."""
    alert = page.get("alert")
    return (_orders(page["trades"]), page["email"],
            alert and (_orders(alert["trades"]), alert["email"], alert["late"],
                       alert["auto_record"], alert["recorded"]))


@pytest.mark.parametrize("case", ["913c8b1's rebuild", "fcb279c's retry", "bbab40b's report"])
def test_the_page_shows_the_alert_the_first_run_after_the_upgrade_makes(
        outbox, monkeypatch, case):
    """Check of 4af1538 (P3): 7f23859 queued Monday's alert ($1,200) while
    SMTP was down, and its Recompute at 18:00, cash added, saved $1,800;
    913c8b1's Recompute retried the queue, sending the $1,200 and arming
    auto-record with them, and kept the $1,800 as "sent" under a report id
    (or fcb279c's retry did, marking its last alert, the $1,800, "sent").
    The first run after the upgrade makes the $1,200 the alert, sent, for
    auto-record to book. Before it (catch-up's refit holding the job lock,
    say), the page showed the $1,800 as the alert, pre-selected, auto-record
    booking nothing — or, for bbab40b's emailed alert, no alert to record
    until that run took its report as the alert. The page reads older
    code's records as that run will (and saves nothing: the run does)."""
    svc, rec = _services(auto=True)
    if case == "913c8b1's rebuild":
        _913c8b1_rebuilt(svc, monkeypatch, outbox)
    elif case == "fcb279c's retry":
        _older_retry_after_its_recompute(svc, monkeypatch, outbox, "fcb279c", "2026-11-09 18:20")
    else:
        _emailed_by_older_code(svc, "bbab40b")
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:25")
    saved = load_state()
    before = _as_read(_page(client))                                # before the first run
    assert load_state() == saved
    rec["t"] = et("2026-11-09 18:30")
    jobs.run_daily(svc, now=et("2026-11-09 18:30"))
    _pin(monkeypatch, "2026-11-09 18:35")
    after = _as_read(_page(client))
    assert after[2][:2] == (MONDAY, "sent") and after[2][3]          # auto-record books them
    assert before == after
    svc.ledger.close()


def test_reading_older_codes_records_leaves_this_versions_as_saved(outbox, monkeypatch):
    """Each run starts by reading what older code saved (_older_records), and
    the page reads it so before the first run: this version's own records —
    an alert emailed, a recompute that found it again — stay as it saved
    them, through later runs."""
    svc, rec = _services(auto=True)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] == REBALANCE_TUE
    client = _client(monkeypatch, svc)
    rec["t"] = et("2026-11-09 18:00")
    _recompute(client, monkeypatch, "2026-11-09 18:00")            # the same orders: sent
    keys = ("last_alert", "last_report_meta", "shown_in_time", "pending_fills")
    saved = {k: load_state()[k] for k in keys}
    assert saved["last_report_meta"]["email"] == "sent"
    for at in ("2026-11-09 18:30", "2026-11-10 09:00"):
        _pin(monkeypatch, at)
        _page(client)
        rec["t"] = et(at)
        jobs.run_daily(svc, now=et(at))
        assert {k: load_state()[k] for k in keys} == saved
    svc.ledger.close()


def test_orders_this_version_emailed_for_older_code_stay_offered_beside_its_recompute(
        outbox, monkeypatch):
    """Check of 4af1538: 7f23859 queued Monday's alert ($1,200) while SMTP
    was down, and its Recompute at 18:00, cash added, saved $1,800. After
    the upgrade, a Recompute here at 18:05, SMTP still down, offered the
    $1,800 in their window; then this version sent the queued email, in the
    window too: the $1,200 it carried are the alert, offered beside the
    $1,800 (shown_in_time). A Recompute here after the window (Tuesday
    15:45), the cash taken back out, that finds them again puts back orders
    you could place — not orders that came too late."""
    svc, rec = _services(auto=False)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    client = _client(monkeypatch, svc)
    _failing_then(monkeypatch, outbox, fail_times=1)                # SMTP still down
    _optimizer_finds(svc, 1.5)
    rec["t"] = et("2026-11-09 18:05")
    _recompute(client, monkeypatch, "2026-11-09 18:05")
    assert outbox == []
    rec["t"] = et("2026-11-09 18:30")
    jobs.run_daily(svc, now=et("2026-11-09 18:30"))                 # sends the queued email
    assert outbox == [REBALANCE_TUE]
    _optimizer_finds(svc, 1.0)
    rec["t"] = et("2026-11-10 15:45")
    _recompute(client, monkeypatch, "2026-11-10 15:45")
    report = load_state()["last_report"]
    assert _orders(report["trades"]) == MONDAY
    assert not [n for n in report["notes"] if "too late" in n]
    _pin(monkeypatch, "2026-11-10 15:50")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["email"], alert["late"]) == (MONDAY, "sent", False)
    svc.ledger.close()



@pytest.mark.parametrize("first_run", ["this version's", "5c0a07e's to 4af1538's"])
def test_orders_an_older_email_carried_dont_vouch_for_those_7502033_listed_unchecked(
        outbox, monkeypatch, first_run):
    """Check of 4af1538: 7f23859 queued Monday's alert ($1,200) while SMTP
    was down; its retry sent it at 18:20, in time, arming auto-record with
    it. fcb279c's Recompute on Tuesday at 15:40, after the 15:30 end of the
    window, cash added, saved $1,800 as the latest report and the last
    alert; 7502033's at 15:45 found them again and began its list of the
    orders the page offered in their window with them, unchecked. The first
    run after the upgrade makes the $1,200 the email carried the alert,
    offered in their window — and 4af1538 added them to that list, which
    then vouched for the $1,800 too: a Recompute here that found those
    again read them in time. A list that says nothing is left so (the
    $1,200 read offered as the alert on the page): the $1,800 came too
    late. Check of 389ec6e (P3): 5c0a07e to 4af1538 all added them so —
    the versions that make the orders an email older code sent the alert
    (1e1362b to 9f1861d did so only for one they sent) — and one of theirs
    may have made that first run, leaving the list two entries long,
    unmarked: the orders of an email made the alert are set aside (the
    alert says they were offered), and what's left, as 7502033 began it,
    says nothing (the latest report, with its orders, came after the
    window)."""
    svc, rec = _services(auto=False)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    _sent_by_older_codes_retry("2026-11-09 18:20")
    _older_recompute("fcb279c", "2026-11-10 15:40", 1.5)
    _fcb279c_saved("recomputed")
    st = load_state()                          # 7502033's Recompute at 15:45, as it left them
    st["last_report_meta"]["id"] = st["last_alert"]["id"] = "7502033" + "0" * 25
    st["shown_in_time"] = {"session": S, "orders": [jobs._as_kept(st["last_report"]["trades"])]}
    state_mod.save_state(st)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))                # the first run after 7502033
    if first_run != "this version's":
        st = load_state()          # ...which, making the $1,200 the alert, added them to its list
        st["shown_in_time"]["orders"].append(jobs._as_kept(st["last_alert"]["report"]["trades"]))
        state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 15:52")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["email"], alert["late"]) == (MONDAY, "sent", False)
    _optimizer_finds(svc, 1.5)
    rec["t"] = et("2026-11-10 15:55")
    _recompute(client, monkeypatch, "2026-11-10 15:55")             # finds the $1,800 again
    report = load_state()["last_report"]
    assert _orders(report["trades"]) == MORE
    assert [n for n in report["notes"] if "came too late to place" in n]
    svc.ledger.close()

@contextlib.contextmanager
def _logged():
    """The warnings the jobs log meanwhile."""
    said = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: said.append(record.getMessage())
    logger = logging.getLogger("pfm.jobs")
    logger.addHandler(handler)
    try:
        yield said
    finally:
        logger.removeHandler(handler)


@pytest.mark.parametrize("sent_at,said", [
    ("2026-11-09 18:20", "carried orders the saved alert doesn't"),
    ("2026-11-10 15:45", "its orders came too late to place")],
    ids=["sent in time: its orders are the alert", "sent too late: its batch goes"])
def test_the_page_reads_older_codes_records_quietly_the_run_says_what_it_changes(
        outbox, monkeypatch, sent_at, said):
    """Check of 4af1538: the page reads what older code saved as the next
    run will (read_older_records) — on every read, saving nothing, so
    logging nothing: that run says what it changes, once."""
    svc, rec = _services(auto=True)
    _older_retry_after_its_recompute(svc, monkeypatch, outbox, "7f23859", sent_at)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 15:50")
    with _logged() as page_said:
        _page(client)
        _page(client)
    rec["t"] = et("2026-11-10 15:55")
    with _logged() as run_said:
        jobs.run_daily(svc, now=et("2026-11-10 15:55"))
    assert page_said == []
    assert [m for m in run_said if said in m]
    svc.ledger.close()


# ------------------------------------------------------------ the check of 389ec6e


# what older code saved as it flagged them too late: their email status,
# whether it noted that they came too late to place, and whether the list it
# began then holds fcb279c's $1,800
FLAGGED_BY = {"7502033": ("recomputed", False, True),
              "066d733 to bc245b5": ("recomputed", True, False),
              "2a3a7fd to 9f1861d": ("sent", True, True)}


def _older_code_flagged_the_emailed_orders(svc, monkeypatch, outbox, by="7502033",
                                            queued=True):
    """7f23859 queued Monday's alert ($1,200) while SMTP was down; its retry
    sent it at 18:20, in time, arming auto-record with them. fcb279c's
    Recompute on Tuesday at 15:40, after the 15:30 end of the window, cash
    added, saved $1,800 as the latest report and the last alert — or, not
    ``queued``, 7f23859 emailed the $1,200 at 16:40, and its Recompute at
    18:00, cash added, saved the $1,800. A Recompute of ``by``'s at 15:45,
    the cash back, found the $1,200 again — not on the list of the orders
    offered in their window it began then, unchecked (_offered) — and
    flagged them too late under a report id (FLAGGED_BY): 7502033 as
    recomputed, noting nothing; 066d733 to bc245b5 so, noting that they
    came too late to place; 2a3a7fd to 9f1861d as sent (the batch armed on
    delivery holds them), noting it. Each began that list empty, but for
    7502033 and 2a3a7fd to 9f1861d after fcb279c's Recompute: with the
    $1,800. (5c0a07e on make them the alert first, in time:
    _delivered_alert.)"""
    email, noted, took = FLAGGED_BY[by]
    if queued:
        _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
        _sent_by_older_codes_retry("2026-11-09 18:20")
        _older_recompute("fcb279c", "2026-11-10 15:40", 1.5)
        _fcb279c_saved("recomputed")
    else:
        _emailed_by_older_code(svc, "7f23859")
        _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
        took = False
    st = load_state()
    listed = jobs._as_kept(st["last_report"]["trades"])
    found = {**st["last_report"], "trades": st["pending_fills"]["trades"],
             "generated_at": et("2026-11-10 15:45").isoformat(timespec="seconds")}
    if noted:
        found["notes"] = [*(found.get("notes") or []),
                          "These orders were for Tue Nov 10, and came too late to place."]
    meta = {"ledger_version": st["pending_fills"]["ledger_version"], "email": email,
            "id": by[:7] + "0" * 25}
    st.update(last_report=found, last_report_meta=meta,
              last_alert={"report": found, **meta, "late": True},
              shown_in_time={"session": S, "orders": [listed] if took else []})
    state_mod.save_state(st)


def _too_late_notes(page):
    """The notes the Execution page shows, of the latest signal and of the
    alert, saying their orders came too late to place."""
    return [n for n in page["notes"] + (page.get("alert") or {}).get("notes", [])
            if "came too late to place" in n]


@pytest.mark.parametrize("queued", [True, False], ids=["queued, sent by its retry",
                                                       "emailed at once"])
@pytest.mark.parametrize("by", list(FLAGGED_BY))
@pytest.mark.parametrize("auto", [False, True], ids=["auto-record off", "auto-record on"])
def test_orders_7502033_flagged_though_their_email_went_out_in_time_read_sent_in_time(
        outbox, monkeypatch, auto, by, queued):
    """Check of 389ec6e (P3): _older_code_flagged_the_emailed_orders, by
    7502033. Its flag, with a report id, was kept as saved: the page said
    the $1,200 came too late — and, auto-record on, that auto-record books
    them (4af1538 said it wouldn't), as the next close did. The email that
    the log and the batch armed on delivery say carried them went out in
    their window: they read sent, in time — offered to record, or booked by
    auto-record. Check of bbe6b44 (P3): flagged so by 066d733 to 9f1861d,
    they read so too — but the note those versions kept with the orders,
    that they came too late to place, stayed beside them on the page: it
    goes with the flag. Check of 2591de2 (P3): a Recompute here after the
    window that found the $1,200 again noted them too late once more, under
    a list begun empty after the window — 066d733's to bc245b5's, or, the
    $1,200 emailed at once, any of them: it said nothing went on the page in
    time — beside the alert that read sent, in time. The email offered them
    in their window, whatever that list says."""
    svc, rec = _services(auto=auto)
    _older_code_flagged_the_emailed_orders(svc, monkeypatch, outbox, by, queued)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 15:48")
    page = _page(client)                                            # before the first run
    before = _as_read(page)
    assert _too_late_notes(page) == []
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))
    st = load_state()
    assert jobs.read_older_records(copy.deepcopy(st)) == st         # read once, and kept
    _pin(monkeypatch, "2026-11-10 15:52")
    page = _page(client)
    assert (_as_read(page), _too_late_notes(page)) == (before, [])
    assert before == (MONDAY, "sent", (MONDAY, "sent", False, auto, False))
    _optimizer_finds(svc, 1.0)
    rec["t"] = et("2026-11-10 15:55")
    _recompute(client, monkeypatch, "2026-11-10 15:55")             # the $1,200 again
    assert _orders(load_state()["last_report"]["trades"]) == MONDAY
    _pin(monkeypatch, "2026-11-10 15:56")
    page = _page(client)
    assert (_as_read(page), _too_late_notes(page)) == (before, [])
    held = _held(svc)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == (pytest.approx(BOOKED) if auto else held)
    svc.ledger.close()


def test_orders_7502033_flagged_that_nothing_times_arent_auto_records_to_book(
        outbox, monkeypatch):
    """Check of 389ec6e (P3): _older_code_flagged_the_emailed_orders, by
    7502033 — then a problem report took the alert email's place in
    7502033's log, one email long: nothing says when the email that carried
    the $1,200 went out (older code armed auto-record on delivery up to the
    close). They read as 7502033 flagged them, too late — yet auto-record,
    armed with them, booked them at the next close, and the page said both.
    Orders that read too late aren't auto-record's to book: the run drops
    their batch, as it does for older code's it judges so (nothing
    pre-selected, but you can still tick them). Check of 649e375 (P3): they
    read as not emailed, as 7502033 saved them, beside the batch that says
    the email carried them (2a3a7fd to 9f1861d, reading it, saved them sent
    as they flagged them): they read sent — still too late, nothing saying
    when that email went out."""
    svc, rec = _services(auto=True)
    _older_code_flagged_the_emailed_orders(svc, monkeypatch, outbox)
    st = load_state()
    st["last_email"] = {"at": "2026-11-10T15:46:00-05:00",
                        "subject": "[PFM] Problem: closing-price download failed",
                        "kind": "error", "session": None}
    state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 15:48")
    before = _as_read(_page(client))                                # before the first run
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))
    _pin(monkeypatch, "2026-11-10 15:52")
    assert _as_read(_page(client)) == before
    assert before == (MONDAY, "sent", (MONDAY, "sent", True, False, False))
    held = _held(svc)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == held
    svc.ledger.close()


@pytest.mark.parametrize("shape", ["1fd8331", "7f23859"])
def test_older_codes_late_retry_after_its_recompute_reads_the_same_on_every_run(
        outbox, monkeypatch, shape):
    """Check of 389ec6e (P3): older code queued Monday's alert ($1,200)
    while SMTP was down; its Recompute at 18:00, cash added, saved $1,800;
    its retry sent the queued email on Tuesday at 15:45, after the 15:30
    end of the window, arming auto-record with the $1,200. The first run
    after the upgrade read the $1,800 as a recompute's, by that batch — and,
    that email too late, dropped the batch, keeping nothing of that reading:
    the next run, the batch gone, read them as unconfirmed and made them the
    alert, too late; the page said both before it. What older code saved is
    read once, and kept: the page reads the same before the first run,
    after it and after the next — the $1,800 a recompute's, no alert."""
    svc, rec = _services(auto=True)
    _older_retry_after_its_recompute(svc, monkeypatch, outbox, shape, "2026-11-10 15:45")
    client = _client(monkeypatch, svc)
    read = []
    for at in ("2026-11-10 15:50", "2026-11-10 15:55"):
        _pin(monkeypatch, at)
        read.append(_as_read(_page(client)))
        rec["t"] = et(at)
        jobs.run_daily(svc, now=et(at))
    _pin(monkeypatch, "2026-11-10 15:58")
    read.append(_as_read(_page(client)))
    assert read == [(MORE, "recomputed", None)] * 3
    svc.ledger.close()


def test_older_codes_report_reads_as_judged_once_auto_record_books_the_batch(
        outbox, monkeypatch):
    """Check of 389ec6e: older code queued Monday's alert ($1,200) while
    SMTP was down; its Recompute at 18:00, cash added, saved $1,800; its
    retry sent the queued email at 18:20, in time, arming auto-record with
    the $1,200. The first run after the upgrade makes those the alert, and
    reads the $1,800 as a recompute's by that batch. Once Tuesday's close
    booked it — the run stopping short of a report, a decision symbol's
    close missing — nothing said so: they read as unconfirmed (an alert
    email for their session went out, carrying them or others). Their
    status is judged once, and kept."""
    svc, rec = _services(auto=True)
    _older_retry_after_its_recompute(svc, monkeypatch, outbox, "7f23859", "2026-11-09 18:20")
    rec["t"] = et("2026-11-10 09:00")
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))                # the first run after it
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 09:05")
    assert _as_read(_page(client)) == (MORE, "recomputed", (MONDAY, "sent", False, True, False))
    svc.advance_on_refresh = True
    svc.missing = ["UUP"]
    rec["t"] = et("2026-11-10 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "incomplete_closes"
    assert _held(svc) == pytest.approx(BOOKED)
    _pin(monkeypatch, "2026-11-10 16:45")
    page = _page(client)
    assert (_orders(page["trades"]), page["email"]) == (MORE, "recomputed")
    svc.ledger.close()


# ------------------------------------------------------------ the check of bbe6b44


def test_orders_a_recompute_here_flagged_that_nothing_times_arent_auto_records_to_book(
        outbox, monkeypatch):
    """Check of bbe6b44 (P3): 7f23859 queued Monday's alert ($1,200) while
    SMTP was down; its retry sent it at 18:20, in time, arming auto-record
    with them. fcb279c's Recompute on Tuesday at 15:40, after the 15:30 end
    of the window, cash added, saved $1,800 as the latest report and the
    last alert; then a problem report took the alert email's place in its
    log, one email long. A Recompute here at 15:45, the cash back, finds the
    $1,200 again: nothing says when the email that carried them went out
    (older code armed auto-record on delivery up to the close), nor that the
    page offered them in their window. They read too late, and aren't
    auto-record's to book: the batch goes, as when 7502033 flagged them so
    (the test above) — 389ec6e kept it for a flag of this version's, booked
    at the close, the page saying both."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    _sent_by_older_codes_retry("2026-11-09 18:20")
    _older_recompute("fcb279c", "2026-11-10 15:40", 1.5)
    _fcb279c_saved("recomputed")
    st = load_state()
    st["last_email"] = {"at": "2026-11-10T15:42:00-05:00",
                        "subject": "[PFM] Problem: daily update failed",
                        "kind": "error", "session": None}
    state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    rec["t"] = et("2026-11-10 15:45")
    _recompute(client, monkeypatch, "2026-11-10 15:45")             # finds the $1,200 again
    _pin(monkeypatch, "2026-11-10 15:47")
    assert _as_read(_page(client)) == (MONDAY, "sent", (MONDAY, "sent", True, False, False))
    held = _held(svc)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert _held(svc) == held
    svc.ledger.close()


@pytest.mark.parametrize("listed_by", ["this version", "1e1362b to 4af1538"])
def test_orders_offered_in_their_window_beside_an_email_older_code_queued_stay_in_time(
        outbox, monkeypatch, listed_by):
    """Check of bbe6b44 (P3): 7f23859 queued Monday's alert ($1,200) while
    SMTP was down, and its Recompute at 18:00, cash added, saved $1,800.
    After the upgrade, a Recompute at 18:05, SMTP still down, offered the
    $1,800 in their window; then the queued email went out, in the window
    too: the $1,200 it carried are the alert, added to the list of the
    orders offered in their window — which 1e1362b to 4af1538 left
    unmarked. A Recompute here after the window (Tuesday 15:45), cash added
    again, finds the $1,800 again: with the $1,200 set aside, the one entry
    left said nothing (7502033 may have begun a list so, with orders it
    never checked), and they read too late. They're the latest report's
    orders, computed in their window: offered then."""
    svc, rec = _services(auto=False)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    client = _client(monkeypatch, svc)
    _failing_then(monkeypatch, outbox, fail_times=1)                # SMTP still down
    _optimizer_finds(svc, 1.5)
    rec["t"] = et("2026-11-09 18:05")
    _recompute(client, monkeypatch, "2026-11-09 18:05")
    rec["t"] = et("2026-11-09 18:30")
    jobs.run_daily(svc, now=et("2026-11-09 18:30"))                 # sends the queued email
    assert outbox == [REBALANCE_TUE]
    st = load_state()
    listed = [sorted((sym, side, round(dollars)) for sym, side, dollars in kept)
              for kept in st["shown_in_time"]["orders"]]
    assert sorted(listed) == [MONDAY, MORE]
    if listed_by != "this version":
        del st["shown_in_time"]["checked"]
        state_mod.save_state(st)
    rec["t"] = et("2026-11-10 15:45")
    _recompute(client, monkeypatch, "2026-11-10 15:45")             # finds the $1,800 again
    report = load_state()["last_report"]
    assert _orders(report["trades"]) == MORE
    assert not [n for n in report["notes"] if "too late" in n]
    _pin(monkeypatch, "2026-11-10 15:50")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["email"], alert["late"]) == (MONDAY, "sent", False)
    svc.ledger.close()


@pytest.mark.parametrize("latest,offered", [
    ({}, True),
    ({"generated_at": "2026-11-10T15:45:00-05:00"}, False),
    ({"notes": ["These orders were for Tue Nov 10, and came too late to place."]}, False),
    ({"session": "2026-11-06", "generated_at": "2026-11-06T18:05:00-05:00"}, False),
    ({"generated_at": None}, False),
    ({"orders": LESS}, False),
], ids=["computed in their window", "computed after it", "noted as too late",
        "another session's", "no time kept", "other orders"])
def test_a_list_of_one_entry_says_for_the_latest_reports_orders_computed_in_their_window(
        latest, offered):
    """Check of bbe6b44 (test coverage): a list older code left (7502033 to
    4af1538) with one entry says nothing (7502033 may have begun it after
    the window, with orders it never checked) — unless that entry is the
    latest report's orders, computed in their window: they were on the
    page then. Not if they came after it, or were noted as too late, or
    are another session's, or nothing says when they were computed."""
    def trades(orders):
        return [{"symbol": s, "side": side, "dollars": float(d)} for s, side, d in orders]

    latest = dict(latest)
    report = {"session": S, "kind": "rebalance", "trades": trades(latest.pop("orders", MORE)),
              "notes": [], "generated_at": "2026-11-09T18:05:00-05:00", **latest}
    state = {"shown_in_time": {"session": S, "orders": [jobs._as_kept(trades(MORE))]},
             "last_report": report}
    assert jobs._shown_in_time(state, S) == ([jobs._as_kept(trades(MORE))] if offered else [])


@pytest.mark.parametrize("listed", [[], [MORE, LESS]],
                         ids=["an empty list", "a list of two entries, one the email's orders"])
def test_an_email_older_code_made_the_alert_is_set_aside_only_from_its_own_sessions_list(listed):
    """Check of bbe6b44 (test coverage): the orders of an alert email made
    the alert (older code sent it in their window) are set aside from the
    list for their session, older code's, and added to it if it says
    (_offered). Friday's email, still the alert on the page, isn't Monday's:
    on Monday's list its orders would read offered in their window — a
    Recompute after it that found them again would put back orders you
    couldn't place — and set aside from a list of two, they'd leave one
    entry that says nothing."""
    def trades(orders):
        return [{"symbol": s, "side": side, "dollars": float(d)} for s, side, d in orders]

    friday = {"session": "2026-11-06", "kind": "rebalance", "trades": trades(MORE), "notes": [],
              "generated_at": "2026-11-06T18:05:00-05:00"}
    state = {"shown_in_time": {"session": S, "orders": [jobs._as_kept(trades(o)) for o in listed]},
             "last_alert": {"report": friday, "ledger_version": None, "email": "sent", "id": None,
                            "judged": True, "late": False}}
    assert jobs._shown_in_time(state, S) == [jobs._as_kept(trades(o)) for o in listed]


@pytest.mark.parametrize("found", [1.5, 1.0], ids=["the $1,800 again", "the $1,200 again"])
@pytest.mark.parametrize("adopted_by", ["this version", "389ec6e and bbe6b44"])
def test_orders_7502033_offered_in_their_window_beside_the_email_its_retry_sent_stay_in_time(
        outbox, monkeypatch, adopted_by, found):
    """Check of bbe6b44: 7f23859 queued Monday's alert ($1,200) while SMTP
    was down, and its Recompute at 18:00, cash added, saved $1,800.
    7502033's Recompute at 18:10, SMTP back, sent the queued email first,
    arming auto-record with the $1,200, then found the $1,800 again: the
    alert, on its list of the orders offered in their window, marked sent.
    The first run after the upgrade reads the $1,800 as a recompute's (the
    batch says the email carried others) and makes the $1,200 the alert,
    offered in their window by the email — added to that list, as 4af1538
    added them (389ec6e and bbe6b44 left them off it: one entry, it said
    nothing). Both were offered
    in their window: a Recompute here after it (Tuesday 15:45) that finds
    either again puts back orders you could place."""
    svc, rec = _services(auto=False)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    _sent_by_older_codes_retry("2026-11-09 18:10")
    st = load_state()
    report = {**st["last_report"], "generated_at": "2026-11-09T18:10:00-05:00"}
    meta = {"ledger_version": st["pending_fills"]["ledger_version"], "email": "sent",
            "id": "7502033" + "0" * 25}
    st.update(last_report=report, last_report_meta=meta, last_alert={"report": report, **meta},
              shown_in_time={"session": S, "orders": [jobs._as_kept(report["trades"])]})
    state_mod.save_state(st)
    rec["t"] = et("2026-11-09 18:30")
    jobs.run_daily(svc, now=et("2026-11-09 18:30"))                 # the first run after it
    st = load_state()
    assert _orders(st["last_alert"]["report"]["trades"]) == MONDAY
    if adopted_by != "this version":
        adopted = jobs._as_kept(st["last_alert"]["report"]["trades"])
        st["shown_in_time"]["orders"] = [o for o in st["shown_in_time"]["orders"] if o != adopted]
        state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, found)
    rec["t"] = et("2026-11-10 15:45")
    _recompute(client, monkeypatch, "2026-11-10 15:45")
    report = load_state()["last_report"]
    assert _orders(report["trades"]) == (MORE if found == 1.5 else MONDAY)
    assert not [n for n in report["notes"] if "too late" in n]
    _pin(monkeypatch, "2026-11-10 15:50")
    alert = _page(client)["alert"]
    assert (_orders(alert["trades"]), alert["email"], alert["late"]) == (MONDAY, "sent", False)
    svc.ledger.close()


# ------------------------------------------------------------ the check of 1a68be1


@pytest.mark.parametrize("batch", ["armed, auto-record on", "armed, auto-record off", "gone"])
@pytest.mark.parametrize("again", ["2026-11-09 18:30", "2026-11-10 15:40"],
                         ids=["found again on Monday evening", "found again after the window"])
def test_orders_fcb279c_recomputed_back_to_those_its_email_carried_read_sent(
        outbox, monkeypatch, again, batch):
    """Check of 1a68be1 (pre-existing, P3): fcb279c emailed Monday's alert
    ($1,200) at 16:40, in time, arming auto-record with them as it went out
    — whatever auto-record's setting: its next session's run booked the
    batch, or cleared it — and its Recompute at 18:00, cash added, found
    $1,800 and saved them as the last alert too, "recomputed"; a later
    Recompute of its own (``again``), the cash back, found the $1,200 again:
    other orders than the report before them, so "recomputed" too. The
    Execution page said of them that they were not emailed, beside the
    batch that says the email carried them: they read sent — judged once,
    and kept so once that batch goes — and a Recompute here that finds them
    again keeps them as the alert (2591de2 flagged them too late, and read
    them sent again by the email log; 1a68be1 kept "recomputed"); auto-record
    off, the next close books nothing. With the batch gone (check of
    feee84a), nothing says which orders that email carried: they read
    recomputed, and by when they were computed. (Check of 649e375: a later
    version's run of the next session clears it so, auto-record off — e59ec07
    to 1a68be1 settle the batch before they check the closes, and one
    missing, stop short of the report; fcb279c's own run stops first, or,
    every close in, replaces the report with the next session's.)"""
    auto = batch == "armed, auto-record on"
    svc, rec = _services(auto=auto)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] == REBALANCE_TUE
    held = _held(svc)
    st = load_state()
    v = st["last_alert"]["ledger_version"]
    report = {**st["last_report"], "generated_at": et(again).isoformat(timespec="seconds")}
    left = {**{k: st[k] for k in KEPT if k != "last_report"}, "last_report": report,
            "last_report_meta": {"ledger_version": v, "email": "recomputed"},
            "last_alert": {"report": report, "ledger_version": v, "email": "recomputed"},
            "last_email": {"at": "2026-11-09T16:40:00-05:00", "subject": REBALANCE_TUE,
                           "kind": "rebalance", "session": S}}
    if batch != "gone":
        left["pending_fills"] = {"alert_session": S, "trades": report["trades"],
                                 "ledger_version": v}
    state_mod.save_state(left)
    email = "recomputed" if batch == "gone" else "sent"
    late = batch == "gone" and again > "2026-11-10"
    first = "2026-11-10 15:50"
    if batch == "gone":                      # after that run, at Tuesday's close: a close missing
        first = "2026-11-10 16:50"
        svc.advance_on_refresh, svc.missing = True, ["TLT"]
    client = _client(monkeypatch, svc)
    for at in (et(first) - timedelta(minutes=2), et(first) + timedelta(minutes=2)):
        if at > et(first):                                          # the first run, then
            rec["t"] = et(first)
            assert jobs.run_daily(svc, now=et(first))["status"] == (
                "incomplete_closes" if batch == "gone" else "up_to_date")
        _pin(monkeypatch, at.strftime("%Y-%m-%d %H:%M"))
        page = _page(client)
        alert = page["alert"]
        assert (_orders(alert["trades"]), page["email"], alert["email"], alert["late"]) == (
            MONDAY, email, email, late)
    if batch == "gone":
        svc.ledger.close()
        return
    st = load_state()
    assert (st["last_alert"]["email"], st["last_alert"].get("judged")) == ("sent", True)
    _optimizer_finds(svc, 1.0)
    rec["t"] = et("2026-11-10 15:55")
    _recompute(client, monkeypatch, "2026-11-10 15:55")             # finds them again
    assert not [n for n in load_state()["last_report"]["notes"] if "too late" in n]
    _pin(monkeypatch, "2026-11-10 15:57")
    page = _page(client)
    alert = page["alert"]
    assert (page["email"], alert["email"], alert["late"], alert["auto_record"]) == (
        "sent", "sent", False, auto)
    st = load_state()                  # the batch gone: the alert's email judged once, kept
    kept = st.pop("pending_fills")
    state_mod.save_state(st)
    assert _page(client)["alert"]["email"] == "sent"
    st["pending_fills"] = kept
    state_mod.save_state(st)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == pytest.approx(BOOKED if auto else held)    # (auto-record off: none)
    svc.ledger.close()


def test_orders_put_back_beside_an_alert_fcb279c_emailed_keep_the_alerts_reading(
        outbox, monkeypatch):
    """Found checking 1a68be1 (pre-existing, P3): fcb279c emailed Monday's
    alert ($1,200) at 16:40, in time, arming auto-record with them as it
    went out. After the upgrade to 066d733 (any version from 57a45c1 to
    it), its Recompute on Tuesday at 10:00, cash added, found $1,800 — the
    emailed alert kept — and its Recompute at 10:05, the cash back, found
    the $1,200 again: put back, saved as not emailed under an id of its
    own. They read as the alert's email (_put_back): sent, as the batch
    says — but the alert's reading was judged once and kept, theirs not.
    Auto-record turned off since, the first run after the upgrade dropped
    that batch (at Tuesday's close, the TLT's close not in yet: the report
    stays), and the page then said of the latest signal that an
    earlier version didn't record which orders the email carried, beside
    the same orders on the alert, sent — and the next run saved them anew.
    They take the alert's reading as judged."""
    svc, rec = _services(auto=True)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] == REBALANCE_TUE
    st = load_state()
    v = st["pending_fills"]["ledger_version"]
    alert = st["last_report"]
    report = {**alert, "generated_at": "2026-11-10T10:05:00-05:00"}
    state_mod.save_state({
        **{k: st[k] for k in KEPT if k != "last_report"}, "last_report": report,
        "last_report_meta": {"ledger_version": v, "email": "recomputed",
                             "id": "066d733" + "0" * 25},
        "last_alert": {"report": alert, "ledger_version": v, "email": "sent"},
        "last_email": {"at": "2026-11-09T16:40:00-05:00", "subject": REBALANCE_TUE,
                       "kind": "rebalance", "session": S},
        "pending_fills": {"alert_session": S, "trades": alert["trades"], "ledger_version": v}})
    svc.ledger.set_setting("auto_record_fills", "0")                  # turned off since
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 16:35")
    page = _page(client)                                              # before the first run
    assert (_orders(page["trades"]), page["email"], page["alert"]["email"]) == (
        MONDAY, "sent", "sent")
    svc.advance_on_refresh, svc.missing = True, ["TLT"]
    rec["t"] = et("2026-11-10 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "incomplete_closes"
    assert "pending_fills" not in load_state()                       # dropped: auto-record off
    _pin(monkeypatch, "2026-11-10 16:45")
    page = _page(client)
    assert (_orders(page["trades"]), page["email"], page["alert"]["email"]) == (
        MONDAY, "sent", "sent")
    before = load_state()
    rec["t"] = et("2026-11-10 16:50")
    jobs.run_daily(svc, now=et("2026-11-10 16:50"))                  # nothing left to judge
    after = load_state()
    assert (after["last_report_meta"], after["last_alert"]) == (
        before["last_report_meta"], before["last_alert"])
    svc.ledger.close()


# ------------------------------------------------------------ the check of feee84a


FOUND_AGAIN_BY = {
    # its Recompute, the cash back: when, the late flag it kept, the list it left
    "57a45c1, Monday evening": ("57a45c1", "2026-11-09 19:00", None, None),
    "57a45c1, after the window": ("57a45c1", "2026-11-10 15:45", None, None),
    "066d733": ("066d733", "2026-11-09 19:00", False, "unmarked"),
    "1a68be1": ("1a68be1", "2026-11-09 19:00", False, "checked"),
}


@pytest.mark.parametrize("case", list(FOUND_AGAIN_BY))
def test_orders_a_later_versions_recompute_found_again_under_a_report_id_read_sent(
        outbox, monkeypatch, case):
    """Check of feee84a (pre-existing, P3): 7f23859 emailed Monday's alert
    ($1,200) at 16:40, in time, arming auto-record with them as it went out;
    its Recompute at 18:00, cash added, saved $1,800. A later version's
    Recompute, the cash back, found the $1,200 again — other orders than the
    report before them — and saved them as the last alert, "recomputed",
    under a report id of its own (57a45c1 to bbd97ee so; 1a68be1 so after
    fcb279c's Recompute found them again first: it took that reading). The
    page said of them that they were not emailed, beside the batch that
    says the email carried them — though, found again after the window and
    flagged too late (7502033 to 9f1861d), they read sent, in time, by the
    email log. They read sent too, judged once and kept: a Recompute here,
    cash added again, keeps them as the alert, the orders it finds not
    taken as offered in their window, and the next close books them."""
    by, again, late, listed = FOUND_AGAIN_BY[case]
    svc, rec = _services(auto=True)
    _emailed_by_older_code(svc, "7f23859")
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    st = load_state()
    v = st["pending_fills"]["ledger_version"]
    report = {**st["last_report"], "trades": st["pending_fills"]["trades"],
              "generated_at": et(again).isoformat(timespec="seconds")}
    meta = {"ledger_version": v, "email": "recomputed", "id": by + "0" * 25}
    st.update(last_report=report, last_report_meta=meta,
              last_alert={"report": report, **meta, **({} if late is None else {"late": late})})
    if listed:
        st["shown_in_time"] = {"session": S, "orders": [jobs._as_kept(report["trades"])],
                               **({"checked": True} if listed == "checked" else {})}
    state_mod.save_state(st)
    first = "2026-11-10 15:50" if again > "2026-11-10" else "2026-11-09 19:10"
    client = _client(monkeypatch, svc)
    for at in (et(first) - timedelta(minutes=2), et(first) + timedelta(minutes=2)):
        if at > et(first):                                          # the first run, then
            rec["t"] = et(first)
            assert jobs.run_daily(svc, now=et(first))["status"] == "up_to_date"
        _pin(monkeypatch, at.strftime("%Y-%m-%d %H:%M"))
        assert _as_read(_page(client)) == (MONDAY, "sent", (MONDAY, "sent", False, True, False))
    st = load_state()
    assert (st["last_alert"]["email"], st["last_alert"]["judged"],
            st["last_report_meta"]["email"]) == ("sent", True, "sent")
    _optimizer_finds(svc, 1.5)                                       # cash added again
    here = (et(first) + timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M")
    rec["t"] = et(here)
    _recompute(client, monkeypatch, here)
    assert load_state()["shown_in_time"]["orders"] == [jobs._as_kept(report["trades"])]
    _pin(monkeypatch, (et(here) + timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M"))
    assert _as_read(_page(client)) == (MORE, "recomputed", (MONDAY, "sent", False, True, False))
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close books them
    assert _held(svc) == pytest.approx(BOOKED)
    svc.ledger.close()


@pytest.mark.parametrize("by", ["fcb279c", "1379039"])
def test_orders_older_code_recomputed_back_to_those_its_queued_email_carries_read_queued(
        outbox, monkeypatch, by):
    """Check of feee84a (pre-existing, P3): older code queued Monday's alert
    ($1,200) while SMTP was down — fcb279c, or 7f23859 (the same: its fills,
    with a ledger version) — and its Recompute at 18:00, cash added, saved
    $1,800 (fcb279c: as the last alert too, "recomputed"). A Recompute at
    18:30 — fcb279c's own, or 1379039's (57a45c1 to it so; bc245b5 read the
    retry queue) — the cash back, found the $1,200 again and saved them
    "recomputed" (1379039: as the last alert, under an id of its own). The
    page said of them that they were not emailed, while the email waiting
    in the retry queue carries them, and a Recompute here, cash added again,
    replaced them on the page with the $1,800, pre-selected, the $1,200
    still to go out (once sent, they were the alert again). They read
    queued, as a Recompute here reads the orders an email older code queued
    carries: kept as the alert while it waits, and sent with it. Other
    orders than it carries — fcb279c's $1,800, its last alert from 18:00 —
    still read as not emailed."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    st = load_state()
    monday, v = st["last_report"], st["pending_email"]["fills"]["ledger_version"]
    client = _client(monkeypatch, svc)
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    if by == "fcb279c":
        _fcb279c_saved("recomputed")
        _pin(monkeypatch, "2026-11-09 18:10")      # the $1,800: that email carries the $1,200
        assert _as_read(_page(client)) == (MORE, "recomputed",
                                           (MORE, "recomputed", False, False, False))
    st = load_state()
    again = {**monday, "generated_at": "2026-11-09T18:30:00-05:00"}
    meta = {"ledger_version": v, "email": "recomputed"}
    alert = {"report": again, "ledger_version": v, "email": "recomputed"}
    if by != "fcb279c":
        meta["id"] = alert["id"] = by + "0" * 25
        alert["late"] = False
        st["shown_in_time"] = {"session": S, "orders": [jobs._as_kept(again["trades"])]}
    st.update(last_report=again, last_report_meta=meta, last_alert=alert)
    state_mod.save_state(st)
    _pin(monkeypatch, "2026-11-09 18:50")
    assert _as_read(_page(client)) == (MONDAY, "queued", (MONDAY, "queued", False, False, False))
    _failing_then(monkeypatch, outbox, fail_times=1)                 # SMTP still down
    _optimizer_finds(svc, 1.5)                                       # cash added again
    rec["t"] = et("2026-11-09 19:00")
    _recompute(client, monkeypatch, "2026-11-09 19:00")
    st = load_state()
    assert st["pending_email"]["subject"] == REBALANCE_TUE
    assert st["shown_in_time"]["orders"] == [jobs._as_kept(again["trades"])]
    _pin(monkeypatch, "2026-11-09 19:02")
    assert _as_read(_page(client)) == (MORE, "recomputed",
                                       (MONDAY, "queued", False, False, False))
    monkeypatch.setattr(notify, "send_email",                       # SMTP back
                        lambda subject, text, html=None, **kw: outbox.append(subject))
    rec["t"] = et("2026-11-10 09:00")
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))                # sends it
    assert outbox[-1] == REBALANCE_TUE and "pending_email" not in load_state()
    _pin(monkeypatch, "2026-11-10 09:02")
    assert _as_read(_page(client)) == (MORE, "recomputed", (MONDAY, "sent", False, True, False))
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close books them
    assert _held(svc) == pytest.approx(BOOKED)
    svc.ledger.close()


# ------------------------------------------------------------ the check of 649e375


# what older code saved of the orders its Recompute found again after the
# email that carried them went out late: their email status, whether it kept
# them as too late (None: it said nothing of that), and whether it noted that
# they came too late to place
LATE_FOUND_AGAIN_BY = {"57a45c1 to e59ec07": ("recomputed", None, False),
                       "7502033": ("recomputed", True, False),
                       "066d733 to bbd97ee": ("recomputed", True, True),
                       "2a3a7fd to 9f1861d": ("sent", True, True)}


@pytest.mark.parametrize("by", list(LATE_FOUND_AGAIN_BY))
def test_orders_older_code_flagged_that_their_late_email_carried_read_sent_too_late(
        outbox, monkeypatch, by):
    """Check of 649e375 (P3): 7f23859 queued Monday's alert ($1,200) while
    SMTP was down; its Recompute at 18:00, cash added, saved $1,800; its
    tick on Tuesday at 15:35, after the 15:30 end of the window, sent the
    queued email, late, arming auto-record with the $1,200 as it went out.
    A Recompute of ``by``'s at 15:45, the cash back, found the $1,200 again
    and saved them as the last alert under a report id of its own
    (LATE_FOUND_AGAIN_BY). The page read them sent, too late, as 57a45c1 to
    e59ec07 and 2a3a7fd to 9f1861d left them — but not emailed, too late,
    beside the batch that says the email carried them, as 7502033 to
    bbd97ee flagged them; and a Recompute here, cash added again, put the
    $1,800 on the page as the alert in their place. They read sent, too
    late, whichever version flagged them: kept as the alert, the note that
    they came too late to place kept too, and nothing booked."""
    email, late, noted = LATE_FOUND_AGAIN_BY[by]
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    _sent_by_older_codes_retry("2026-11-10 15:35")                 # after the window
    st = load_state()
    found = {**st["last_report"], "trades": st["pending_fills"]["trades"],
             "generated_at": et("2026-11-10 15:45").isoformat(timespec="seconds")}
    if noted:
        found["notes"] = [*(found.get("notes") or []),
                          "These orders were for Tue Nov 10, and came too late to place."]
    meta = {"ledger_version": st["pending_fills"]["ledger_version"], "email": email,
            "id": by[:7] + "0" * 25}
    st.update(last_report=found, last_report_meta=meta,
              last_alert={"report": found, **meta, **({} if late is None else {"late": late})})
    if late:
        st["shown_in_time"] = {"session": S, "orders": []}       # the list it began then
    state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    alert = (MONDAY, "sent", True, False, False)
    for at in ("2026-11-10 15:48", "2026-11-10 15:52"):            # before the first run, after
        if at > "2026-11-10 15:50":
            rec["t"] = et("2026-11-10 15:50")
            assert jobs.run_daily(svc, now=et("2026-11-10 15:50"))["status"] == "up_to_date"
        _pin(monkeypatch, at)
        page = _page(client)
        assert (_as_read(page), bool(_too_late_notes(page))) == ((MONDAY, "sent", alert), noted)
    st = load_state()
    assert jobs.read_older_records(copy.deepcopy(st)) == st         # read once, and kept
    assert (st["last_alert"]["email"], st["last_alert"]["late"]) == ("sent", True)
    held = _held(svc)
    _optimizer_finds(svc, 1.5)                                       # cash added again
    rec["t"] = et("2026-11-10 15:55")
    _recompute(client, monkeypatch, "2026-11-10 15:55")
    _pin(monkeypatch, "2026-11-10 15:57")
    assert _as_read(_page(client)) == (MORE, "recomputed", alert)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # too late: none booked
    svc.ledger.close()


FOUND_AGAIN_BESIDE = {"57a45c1 to e59ec07": (None, False), "7502033": (None, True),
                      "066d733 to 913c8b1": (False, True)}


@pytest.mark.parametrize("by", list(FOUND_AGAIN_BESIDE))
def test_orders_older_code_found_again_beside_the_alert_it_marked_sent_are_the_alert(
        outbox, monkeypatch, by):
    """Check of 649e375 (pre-existing, P3): 7f23859 queued Monday's alert
    ($1,200) while SMTP was down, auto-record on, and its Recompute at
    18:00, cash added, saved $1,800. After the upgrade to ``by``, its
    Recompute at 18:10, SMTP still down, saved the $1,800 as the last alert
    under a report id; its tick at 18:20 sent the queued email — the
    $1,200, arming auto-record with them on delivery — and marked the
    records of its session and kind "sent": the $1,800 too. Its Recompute
    at 19:00, the cash back, found the $1,200 again and saved them as the
    latest report, "recomputed", under an id of their own, beside that
    alert. The page said the $1,200 weren't emailed, and offered the $1,800
    — never emailed — pre-selected, saying nothing of auto-record, which
    booked the $1,200 at Tuesday's close. The orders that email carried
    are the alert, sent, for auto-record to book — as they were before
    that Recompute (the first test of 4af1538's check above) — and the
    $1,200 it found again read as theirs."""
    late, listed = FOUND_AGAIN_BESIDE[by]
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    monday = load_state()["last_report"]
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    more = {**load_state()["last_report"], "generated_at": "2026-11-09T18:10:00-05:00"}
    _sent_by_older_codes_retry("2026-11-09 18:20")                 # its tick sends the $1,200
    st = load_state()
    v = st["pending_fills"]["ledger_version"]
    st["last_alert"] = {"report": more, "ledger_version": v, "email": "sent",
                        "id": by[:7] + "1" * 25, **({} if late is None else {"late": late})}
    st["last_report"] = {**monday, "generated_at": "2026-11-09T19:00:00-05:00"}
    st["last_report_meta"] = {"ledger_version": v, "email": "recomputed", "id": by[:7] + "2" * 25}
    if listed:
        st["shown_in_time"] = {"session": S, "orders": [jobs._as_kept(more["trades"])]}
    state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    for at in ("2026-11-09 19:05", "2026-11-09 19:15"):            # before the first run, after
        if at > "2026-11-09 19:10":
            rec["t"] = et("2026-11-09 19:10")
            jobs.run_daily(svc, now=et("2026-11-09 19:10"))
        _pin(monkeypatch, at)
        assert _as_read(_page(client)) == (MONDAY, "sent", (MONDAY, "sent", False, True, False))
    st = load_state()
    assert (st["last_alert"]["email"], st["last_report_meta"]["email"]) == ("sent", "sent")
    assert jobs.read_older_records(copy.deepcopy(st)) == st         # read once, and kept
    _optimizer_finds(svc, 1.5)                                       # cash added again
    rec["t"] = et("2026-11-09 19:20")
    _recompute(client, monkeypatch, "2026-11-09 19:20")
    _pin(monkeypatch, "2026-11-09 19:22")
    assert _as_read(_page(client)) == (MORE, "recomputed", (MONDAY, "sent", False, True, False))
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close books them
    assert _held(svc) == pytest.approx(BOOKED)
    svc.ledger.close()


def test_the_report_7f23859_emailed_is_the_alert_as_it_saved_it(outbox, monkeypatch):
    """Check of 649e375: the first email versions (bbab40b to 7f23859) saved
    no last alert. 7f23859's report whose email went out in its window is
    that alert — itself, with the market and the notes it saved — not the
    orders auto-record was armed with as the email went out, rebuilt
    without them: those are the alert only where a saved alert holds
    others (_delivered_alert)."""
    svc, rec = _services(auto=True)
    _emailed_by_older_code(svc, "7f23859")
    report = load_state()["last_report"]
    assert report["notes"] and report["market"]
    client = _client(monkeypatch, svc)
    for at in ("2026-11-09 18:25", "2026-11-09 18:35"):            # before the first run, after
        if at > "2026-11-09 18:30":
            rec["t"] = et("2026-11-09 18:30")
            jobs.run_daily(svc, now=et("2026-11-09 18:30"))
        _pin(monkeypatch, at)
        alert = _page(client)["alert"]
        assert (alert["email"], alert["auto_record"], alert.get("market"), alert["notes"]) == (
            "sent", True, report["market"], report["notes"])
    svc.ledger.close()


# ------------------------------------------------------------ the check of e5ca706


def test_a_note_older_code_kept_that_the_orders_its_email_carried_came_too_late_goes(
        outbox, monkeypatch):
    """Check of e5ca706 (P3): as in the test of 649e375's check above,
    066d733 to 913c8b1 saved the $1,800 as the last alert while SMTP was
    down, and their tick at 18:20 sent the queued $1,200 in their window,
    arming auto-record with them, and marked the $1,800 sent. Their
    Recompute back to the $1,200 ran on Tuesday at 15:45, after the 15:30
    end of the window, and saved them as the latest report, noting that
    they came too late to place. They're the alert, sent, and Tuesday's
    close books them — but the page kept that note beside them. Their
    email went out in their window: the note goes, as it does from orders
    older code flagged too late that their email carried in time."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    monday = load_state()["last_report"]
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    more = {**load_state()["last_report"], "generated_at": "2026-11-09T18:10:00-05:00"}
    _sent_by_older_codes_retry("2026-11-09 18:20")                 # in the window
    st = load_state()
    v = st["pending_fills"]["ledger_version"]
    st["last_alert"] = {"report": more, "ledger_version": v, "email": "sent",
                        "id": "066d733" + "1" * 25, "late": False}
    st["last_report"] = {**monday, "generated_at": "2026-11-10T15:45:00-05:00",
                         "notes": [*(monday.get("notes") or []), jobs._too_late_note(S, False)]}
    st["last_report_meta"] = {"ledger_version": v, "email": "recomputed",
                              "id": "066d733" + "2" * 25}
    st["shown_in_time"] = {"session": S, "orders": [jobs._as_kept(more["trades"])]}
    state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    for at in ("2026-11-10 15:48", "2026-11-10 15:52"):            # before the first run, after
        if at > "2026-11-10 15:50":
            rec["t"] = et("2026-11-10 15:50")
            assert jobs.run_daily(svc, now=et("2026-11-10 15:50"))["status"] == "up_to_date"
        _pin(monkeypatch, at)
        page = _page(client)
        assert (_as_read(page), _too_late_notes(page)) == (
            (MONDAY, "sent", (MONDAY, "sent", False, True, False)), [])
    st = load_state()
    assert jobs.read_older_records(copy.deepcopy(st)) == st         # read once, and kept
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close books them
    assert _held(svc) == pytest.approx(BOOKED)
    svc.ledger.close()


def test_a_note_older_code_kept_that_other_orders_came_too_late_stays(outbox, monkeypatch):
    """As in the test above — but 066d733's to 913c8b1's Recompute on
    Tuesday at 15:45, after the window, found $2,400, more cash added, and
    noted on the latest report that they came too late to place. No email
    carried those: the note is true, and stays beside the $1,200 their
    email carried in its window, made the alert, which Tuesday's close
    books."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    monday = load_state()["last_report"]
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    more = {**load_state()["last_report"], "generated_at": "2026-11-09T18:10:00-05:00"}
    _sent_by_older_codes_retry("2026-11-09 18:20")                 # in the window
    st = load_state()
    v = st["pending_fills"]["ledger_version"]
    st["last_alert"] = {"report": more, "ledger_version": v, "email": "sent",
                        "id": "066d733" + "1" * 25, "late": False}
    twice = [dict(t, dollars=t["dollars"] * 2, quantity=t["quantity"] * 2)
             for t in monday["trades"]]
    st["last_report"] = {**monday, "generated_at": "2026-11-10T15:45:00-05:00", "trades": twice,
                         "notes": [*(monday.get("notes") or []), jobs._too_late_note(S, False)]}
    st["last_report_meta"] = {"ledger_version": v, "email": "recomputed",
                              "id": "066d733" + "2" * 25}
    st["shown_in_time"] = {"session": S, "orders": [jobs._as_kept(more["trades"])]}
    state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    for at in ("2026-11-10 15:48", "2026-11-10 15:52"):            # before the first run, after
        if at > "2026-11-10 15:50":
            rec["t"] = et("2026-11-10 15:50")
            assert jobs.run_daily(svc, now=et("2026-11-10 15:50"))["status"] == "up_to_date"
        _pin(monkeypatch, at)
        page = _page(client)
        assert (_as_read(page), _too_late_notes(page)) == (
            ([("SPY", "buy", 2400), ("TLT", "sell", -2400)], "recomputed",
             (MONDAY, "sent", False, True, False)),
            [jobs._too_late_note(S, False)])
    st = load_state()
    assert jobs.read_older_records(copy.deepcopy(st)) == st         # read once, and kept
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close books them
    assert _held(svc) == pytest.approx(BOOKED)
    svc.ledger.close()


def test_orders_older_code_found_again_after_their_email_went_out_late_read_sent_too_late(
        outbox, monkeypatch):
    """Check of e5ca706 (the item left open by 649e375's check, P3): as in
    the test of 649e375's check above, 57a45c1 to c301356 saved the $1,800
    as the last alert while SMTP was down — but their tick sent the queued
    $1,200 on Tuesday at 15:35, after the 15:30 end of the window, arming
    auto-record with them, and marked the $1,800 sent. Their Recompute at
    15:45, the cash back, found the $1,200 again and saved them as the
    latest report, "recomputed", under an id of their own. The page said
    they weren't emailed. They read sent, too late to place: the email
    that carried them went out after their window. The $1,800, offered on
    the page in their window though never emailed, stay the alert, as
    before; nothing is booked."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    monday = load_state()["last_report"]
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    more = {**load_state()["last_report"], "generated_at": "2026-11-09T18:10:00-05:00"}
    _sent_by_older_codes_retry("2026-11-10 15:35")                 # after the window
    st = load_state()
    v = st["pending_fills"]["ledger_version"]
    st["last_alert"] = {"report": more, "ledger_version": v, "email": "sent",
                        "id": "57a45c1" + "1" * 25}
    st["last_report"] = {**monday, "generated_at": "2026-11-10T15:45:00-05:00"}
    st["last_report_meta"] = {"ledger_version": v, "email": "recomputed",
                              "id": "57a45c1" + "2" * 25}
    state_mod.save_state(st)
    held = _held(svc)
    client = _client(monkeypatch, svc)
    for at in ("2026-11-10 15:48", "2026-11-10 15:52"):            # before the first run, after
        if at > "2026-11-10 15:50":
            rec["t"] = et("2026-11-10 15:50")
            assert jobs.run_daily(svc, now=et("2026-11-10 15:50"))["status"] == "up_to_date"
        _pin(monkeypatch, at)
        page = _page(client)
        assert (_as_read(page), _too_late_notes(page)) == (
            (MONDAY, "sent", (MORE, "recomputed", False, False, False)),
            [jobs._too_late_note(S, False)])
    st = load_state()
    assert st["last_report_meta"]["email"] == "sent"
    assert jobs.read_older_records(copy.deepcopy(st)) == st         # read once, and kept
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # too late: none booked
    svc.ledger.close()


# ------------------------------------------------------------ the check of e83814c


@pytest.mark.parametrize("shape", ["1fd8331", "7f23859"])
@pytest.mark.parametrize("sent", ["by its tick after its Recompute",
                                  "before its Recompute"])
def test_fills_armed_as_a_late_email_went_out_arent_booked_beside_a_later_recompute(
        outbox, monkeypatch, shape, sent):
    """Check of e83814c (P3, a booking): 1fd8331 queued Monday's $1,200
    while SMTP was down, auto-record on — its fills without a ledger
    version. 57a45c1's Recompute, cash added, saved $1,800: at 18:10, as the
    last alert, before its tick sent the queued $1,200 on Tuesday at 15:35,
    after the 15:30 end of the window (and marked the $1,800 sent); or at
    15:45, after 1fd8331's own tick sent it at 15:35. The tick armed
    auto-record with the $1,200, which came too late to place, as the log
    says — but nothing said that batch was armed as the email went out: no
    ledger version, and a report saved since ledger versions beside it.
    Tuesday's close booked the $1,200. 7f23859's fills, with a version, went.
    A batch without a version for the session of an alert email that went
    out after its window goes too: that email's fills, or orders no email
    carried in time (the first email versions armed every report's orders)
    — or, where older code's forced run sent a second alert email late,
    the fills an earlier one armed in time, or the very orders it carried,
    armed again as the first versions' forced run found them the same,
    nothing telling them apart
    (test_a_batch_beside_a_second_alert_email_a_forced_run_sent_late_goes)."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, shape)
    if sent == "before its Recompute":
        _sent_by_older_codes_retry("2026-11-10 15:35")             # after the window
    at = "2026-11-09 18:10" if sent != "before its Recompute" else "2026-11-10 15:45"
    _older_recompute("7f23859", at, 1.5)                            # 57a45c1's: no queue, no batch
    if sent != "before its Recompute":
        _sent_by_older_codes_retry("2026-11-10 15:35")             # after the window
    st = load_state()
    v, more = svc.ledger.trades_version(), st["last_report"]
    email = "sent" if sent != "before its Recompute" else "recomputed"
    st["last_alert"] = {"report": more, "ledger_version": v, "email": email,
                        "id": "57a45c1" + "1" * 25}
    st["last_report_meta"] = {"ledger_version": v, "email": email, "id": "57a45c1" + "1" * 25}
    state_mod.save_state(st)
    assert jobs._batches(load_state())                              # armed as it went out
    held = _held(svc)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))
    assert not jobs._batches(load_state())
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # too late: none booked
    svc.ledger.close()


def test_orders_a_recompute_here_finds_again_after_their_email_went_out_late_read_sent(
        outbox, monkeypatch):
    """Check of e83814c (P3, the page): 7f23859 queued Monday's $1,200
    while SMTP was down, auto-record on; 57a45c1 to c301356 saved $1,800,
    cash added, as the last alert, and their tick sent the queued $1,200 on
    Tuesday at 15:35, after the 15:30 end of the window, arming auto-record
    with them, and marked the $1,800 sent. After the upgrade, a Recompute
    here at 15:45, the cash taken back out, found the $1,200 again: they
    read recomputed — not emailed — though older code's own Recompute back
    to them reads them sent
    (test_orders_older_code_found_again_after_their_email_went_out_late_read_sent_too_late).
    The run that judged that
    email late dropped the batch armed as it went out, the one record of
    what it carried: its log kept no orders. The log keeps them as the batch
    goes: they read sent, too late to place; nothing is booked."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "7f23859")
    _older_recompute("7f23859", "2026-11-09 18:00", 1.5)
    more = {**load_state()["last_report"], "generated_at": "2026-11-09T18:10:00-05:00"}
    _sent_by_older_codes_retry("2026-11-10 15:35")                 # after the window
    st = load_state()
    v = st["pending_fills"]["ledger_version"]
    marked = {"ledger_version": v, "email": "sent", "id": "57a45c1" + "1" * 25}
    st.update(last_alert={"report": more, **marked}, last_report=more, last_report_meta=marked)
    state_mod.save_state(st)
    held = _held(svc)
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, 1.0)                                      # the cash back out
    rec["t"] = et("2026-11-10 15:45")
    _recompute(client, monkeypatch, "2026-11-10 15:45")
    assert not jobs._batches(load_state())
    for at in ("2026-11-10 15:48", "2026-11-10 15:52"):            # before the next run, after
        if at > "2026-11-10 15:50":
            rec["t"] = et("2026-11-10 15:50")
            assert jobs.run_daily(svc, now=et("2026-11-10 15:50"))["status"] == "up_to_date"
        _pin(monkeypatch, at)
        page = _page(client)
        assert _as_read(page) == (MONDAY, "sent", (MONDAY, "sent", True, False, False))
        assert set(_too_late_notes(page)) == {jobs._too_late_note(S, False)}
    st = load_state()
    assert jobs.read_older_records(copy.deepcopy(st)) == st         # read once, and kept
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # too late: none booked
    svc.ledger.close()


def test_orders_the_first_email_versions_armed_beside_a_versioned_report_arent_kept_as_emailed(
        outbox, monkeypatch):
    """Check of e83814c (the log rule's batch test): bbab40b queued Monday's
    $1,200 while SMTP was down, auto-record on, arming it with them as it
    computed them; its Recompute at 18:00, cash added, found $1,800 and
    armed it with those instead, the queued email still carrying the $1,200.
    A later version's Recompute, the cash back out, saved the $1,200 as the
    last alert; its tick sent the queued email on Tuesday at 15:35, after
    the 15:30 end of the window, and marked them sent. The batch left — the
    first versions', no ledger version, beside a report saved with one — says
    nothing of what that email carried, and nothing keeps its orders in the
    log as the batch goes: a Recompute here at 15:45, cash added again, finds
    the $1,800, which no email carried, and they read recomputed. (Beside a
    report 1fd8331's Recompute saved, without a version, it would read as
    1fd8331's fills, armed as the email went out, and its orders would be
    kept: test_fills_1fd8331_armed_as_its_email_went_out_late_read_sent_when_found_again.)"""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    monday = load_state()["last_report"]
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)            # re-armed: the $1,800
    _sent_by_older_codes_retry("2026-11-10 15:35")                 # after the window
    st = load_state()
    assert _orders(st["pending_fills"]["trades"]) == MORE
    back = {**monday, "generated_at": "2026-11-09T18:10:00-05:00"}
    marked = {"ledger_version": svc.ledger.trades_version(), "email": "sent",
              "id": "57a45c1" + "1" * 25}
    st.update(last_alert={"report": back, **marked}, last_report=back, last_report_meta=marked)
    state_mod.save_state(st)
    held = _held(svc)
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, 1.5)                                      # cash added again
    rec["t"] = et("2026-11-10 15:45")
    _recompute(client, monkeypatch, "2026-11-10 15:45")
    st = load_state()
    assert not jobs._batches(st) and st.get("last_alert_email", {}).get("orders") is None
    _pin(monkeypatch, "2026-11-10 15:48")
    page = _page(client)
    assert (_orders(page["trades"]), page["email"]) == (MORE, "recomputed")
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # too late: none booked
    svc.ledger.close()


# ------------------------------------------------------------ the check of eb22d1e


def test_orders_the_first_email_versions_armed_arent_booked_beside_a_later_versions_late_alert(
        outbox, monkeypatch):
    """Check of eb22d1e (a booking e83814c made, which eb22d1e's drop ended):
    bbab40b queued Monday's $1,200 while SMTP was down, auto-record on,
    arming it with them as it computed them; its Recompute at 18:00, cash
    added, armed the $1,800 instead, the queued email still carrying the
    $1,200. 57a45c1's (to c301356's) Recompute at 18:10, the cash back out,
    saved the $1,200 as the last alert under a ledger version; its tick sent
    the queued email on Tuesday at 15:35, after the 15:30 end of the window,
    and marked them sent. e83814c kept the batch — without a version, beside
    a report saved with one, it said nothing of being armed as that email
    went out — and Tuesday's close booked the $1,800, which no email
    carried. Every batch armed for the session of an alert email that went
    out late goes: nothing is booked."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    monday = load_state()["last_report"]
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)            # re-armed: the $1,800
    _sent_by_older_codes_retry("2026-11-10 15:35")                 # after the window
    st = load_state()
    back = {**monday, "generated_at": "2026-11-09T18:10:00-05:00"}
    marked = {"ledger_version": svc.ledger.trades_version(), "email": "sent",
              "id": "57a45c1" + "1" * 25}
    st.update(last_alert={"report": back, **marked}, last_report=back, last_report_meta=marked)
    state_mod.save_state(st)
    assert [_orders(b["trades"]) for b in jobs._batches(load_state())] == [MORE]
    held = _held(svc)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))                # the first run here
    assert not jobs._batches(load_state())
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


def test_fills_1fd8331_armed_as_its_email_went_out_late_read_sent_when_found_again(
        outbox, monkeypatch):
    """Check of eb22d1e (the log rule, 1fd8331's fills): 1fd8331 queued
    Monday's $1,200 while SMTP was down, auto-record on; its Recompute at
    18:00, cash added, found $1,800, arming nothing; its tick on Tuesday at
    15:35, after the 15:30 end of the window, sent the queued $1,200 and
    armed auto-record with its fills — no ledger version, but the latest
    report holds other orders: armed as that email went out
    (_armed_on_delivery). After the upgrade, a Recompute here at 15:45, the
    cash back out, finds the $1,200 again: they read sent, too late to place
    — the log keeps them as the batch goes — and nothing is booked. (Taking
    the log's orders only from a batch with a version would read them
    recomputed.) The first email versions' batch beside a report 1fd8331's
    Recompute saved after theirs reads the same, though that email may not
    have carried its orders: nothing tells the two apart (DESIGN.md)."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "1fd8331")
    _older_recompute("1fd8331", "2026-11-09 18:00", 1.5)            # arms nothing
    _sent_by_older_codes_retry("2026-11-10 15:35")                 # after the window: armed
    fills = load_state()["pending_fills"]
    assert _orders(fills["trades"]) == MONDAY and "ledger_version" not in fills
    held = _held(svc)
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, 1.0)                                      # the cash back out
    rec["t"] = et("2026-11-10 15:45")
    _recompute(client, monkeypatch, "2026-11-10 15:45")
    st = load_state()
    assert not jobs._batches(st)
    assert st["last_alert_email"]["orders"] == [list(o) for o in jobs._order_set(fills["trades"])]
    _pin(monkeypatch, "2026-11-10 15:48")
    page = _page(client)
    assert _as_read(page) == (MONDAY, "sent", (MONDAY, "sent", True, False, False))
    assert set(_too_late_notes(page)) == {jobs._too_late_note(S, False)}
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # too late: none booked
    svc.ledger.close()


def _emailed_again_by_older_codes_forced_run(shape, at, found):
    """Older code's `pfm daily --force` at ``at``, after the close, the next
    close not yet final: it computed Monday's session again — ``found``, a
    scale of its orders — saved that as the latest report, and emailed it,
    logged with the job's start. The first email versions armed auto-record
    with what they computed; 1fd8331 armed on delivery, only up to the
    close."""
    _older_recompute(shape, at, found)
    st = load_state()
    st["last_email"] = {"at": et(at).isoformat(timespec="seconds"), "subject": REBALANCE_TUE,
                        "kind": "rebalance", "session": S}
    state_mod.save_state(st)


@pytest.mark.parametrize("shape,found", [("bbab40b", 1.5), ("1fd8331", 1.5), ("bbab40b", 1.0)],
                         ids=["bbab40b", "1fd8331", "bbab40b, the same orders"])
def test_a_batch_beside_a_second_alert_email_a_forced_run_sent_late_goes(
        outbox, monkeypatch, shape, found):
    """Check of eb22d1e (P3): older code emailed Monday's $1,200 in time, at
    16:40, auto-record on, arming it with them. Its `pfm daily --force` on
    Tuesday at 16:05 — after the close, Tuesday's not yet final, so it
    computed Monday's session again — found $1,800, cash added, and emailed
    them, after the 15:30 end of their window; its Recompute at 16:10 found
    a hold. The first email versions armed the $1,800 as they computed them,
    and e83814c booked them at Tuesday's close, though no email carried them
    in time. 1fd8331 armed nothing after the close: its batch holds the
    $1,200 its first email carried in time, which e83814c booked too. The
    saved states are alike — a batch without a ledger version for the
    session of an alert email that went out late — and nothing tells them
    apart: that batch goes (DESIGN.md), and nothing is booked. Check of
    6d14309: so does the first versions' batch where the forced run found the
    same $1,200 — the very orders their first email carried in time, which
    e83814c booked too."""
    svc, rec = _services(auto=True)
    _emailed_by_older_code(svc, shape)
    _emailed_again_by_older_codes_forced_run(shape, "2026-11-10 16:05", found)
    _older_recompute(shape, "2026-11-10 16:10", "hold")
    armed = [_orders(b["trades"]) for b in jobs._batches(load_state())]
    assert armed == [MORE if (shape, found) == ("bbab40b", 1.5) else MONDAY]
    held = _held(svc)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert not jobs._batches(load_state())
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


# ------------------------------------------------------------ the check of 6d14309


def _run_by_e59ec07(st, at):
    """e59ec07's run at ``at`` — its Recompute's too, sending on (`pfm
    daily --force`) — retried the email waiting in the queue first, SMTP
    still down: its deadline stamped afresh (the 15:30 end of the window),
    the attempt counted; and the run's attempt was stamped."""
    if queued := st.get("pending_email"):
        queued.update(deadline="2026-11-10T15:30:00-05:00", error="smtp down",
                      attempts=int(queued.get("attempts", 0)) + 1)
    st.update(last_attempt_at=et(at).isoformat(timespec="seconds"), last_attempt_for=S)


def _recomputed_by_e59ec07(svc, at, found):
    """e59ec07's Recompute signal now at ``at``: it retried the email in the
    queue (_run_by_e59ec07), then saved what it found — a scale of Monday's
    orders — as the latest report and the last alert, under a ledger version
    and a report id, and left the batch the first email versions armed as it
    was."""
    st = load_state()
    _run_by_e59ec07(st, at)
    report = {**st["last_report"], "generated_at": et(at).isoformat(timespec="seconds")}
    report["trades"] = [dict(t, dollars=t["dollars"] * found, quantity=t["quantity"] * found)
                        for t in report["trades"]]
    marks = {"ledger_version": svc.ledger.trades_version(), "id": "e59ec07" + "1" * 25,
             "email": None if found == 1.0 else "recomputed"}
    st.update(last_report=report, last_alert={"report": report, **marks},
              last_report_meta=dict(marks))
    state_mod.save_state(st)


def _held_by_e59ec07s_recompute(svc, at):
    """e59ec07's Recompute signal now at ``at`` found a hold: it saved that as
    the latest report, under a ledger version and a report id, not emailed,
    and left the last alert as it was."""
    st = load_state()
    _run_by_e59ec07(st, at)
    report = {**st["last_report"], "kind": "hold", "trades": [],
              "generated_at": et(at).isoformat(timespec="seconds")}
    st.update(last_report=report,
              last_report_meta={"ledger_version": svc.ledger.trades_version(),
                                "id": "e59ec07" + "2" * 25, "email": None})
    state_mod.save_state(st)


def _dropped_by_older_codes_retry(status):
    """Older code's retry took the email waiting in the queue out of it
    unsent, marking so each saved signal of its session and kind (it was
    queued before reports had ids), and left the batch the first email
    versions armed with its orders. Their own email: "expired", fcb279c to
    e015f5a, its deadline passed (the close, before e59ec07; then the 15:30
    end of the window); "withdrawn", 214cc1f to e015f5a, you recorded its
    orders or a trade dated after its session (913c8b1 on took the batch
    with the email). 1fd8331's in its place, carrying fills: "expired",
    fcb279c to 5f877e3; "withdrawn", e59ec07 to 5f877e3; "unfunded",
    1379039 to 5f877e3."""
    st = load_state()
    queued = st.pop("pending_email")
    for key, report in (("last_report_meta", st.get("last_report")),
                        ("last_alert", (st.get("last_alert") or {}).get("report"))):
        if report and (report["session"], report["kind"]) == (queued["session"],
                                                              queued["kind"]):
            st[key] = {**(st.get(key) or {}), "email": status}
    state_mod.save_state(st)


def _expired_by_older_codes_retry():
    _dropped_by_older_codes_retry("expired")


@pytest.mark.parametrize("case", ["queued", "re-armed", "recomputed, the same",
                                  "recomputed, others", "recomputed, then a hold"])
def test_a_batch_the_first_email_versions_armed_goes_once_older_code_dropped_its_email_unsent(
        outbox, monkeypatch, case):
    """Check of 6d14309 (P3, a booking, there since e59ec07): bbab40b queued
    Monday's $1,200 while SMTP was down, auto-record on, arming it with them
    as it computed them — its Recompute at 18:00, cash added, re-armed it
    with $1,800; or, after an upgrade, e59ec07's Recompute at 18:10 saved the
    $1,200 or $1,800 as the last alert, leaving the batch. e59ec07's (to
    e015f5a's) retry on Tuesday at 15:35, SMTP still down, dropped the email
    unsent, its deadline passed, marking it expired, and left the batch:
    e83814c booked its orders at Tuesday's close, though no email carried
    them, and its page said auto-record would book an expired alert. 913c8b1
    on took that batch with the email, as this version's retry does
    (_drop_its_batch): it goes, and nothing is booked — also where e59ec07's
    Recompute at 15:40 found a hold, and only the last alert says expired.
    (One that found other orders put them in its place, "recomputed"; with
    no alert of its own saved, a hold left nothing to say it: then nothing
    tells that the email expired, and the batch is still booked.)"""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    if case == "re-armed":
        _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    elif case.startswith("recomputed"):
        _recomputed_by_e59ec07(svc, "2026-11-09 18:10", 1.5 if case.endswith("others") else 1.0)
    _expired_by_older_codes_retry()
    if case.endswith("a hold"):
        _held_by_e59ec07s_recompute(svc, "2026-11-10 15:40")
    assert [b.get("ledger_version") for b in jobs._batches(load_state())] == [None]
    held = _held(svc)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 15:45")
    alert = _page(client).get("alert")
    assert alert is None or (alert["email"], alert["auto_record"]) == ("expired", False)
    rec["t"] = et("2026-11-10 15:50")
    jobs.run_daily(svc, now=et("2026-11-10 15:50"))                # the first run here
    assert not jobs._batches(load_state())
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


def _back_by_1fd8331s_recompute(monday, at):
    """1fd8331's Recompute signal now at ``at``, the cash taken back out: it
    saved Monday's orders again as the latest report, and left the batch and
    the retry queue as they were."""
    st = load_state()
    when = et(at).isoformat(timespec="seconds")
    st.update(last_report={**monday, "generated_at": when}, last_attempt_at=when)
    state_mod.save_state(st)


def test_orders_a_recompute_here_finds_while_the_first_versions_email_waits_read_not_emailed(
        outbox, monkeypatch):
    """Check of 6d14309 (P3, the page, there since 5c0a07e): bbab40b queued
    Monday's $1,200 while SMTP was down, auto-record on, arming it with them;
    its Recompute at 18:00, cash added, re-armed it with $1,800; 1fd8331's at
    18:30, the cash back out, saved the $1,200, arming nothing. After the
    upgrade, SMTP still down, a Recompute here on Tuesday at 09:45, cash
    added again, found the $1,800. No email had gone out — the $1,200 still
    waited in the retry queue — but they read sent: the batch, beside
    1fd8331's report with other orders, read as armed as an email went out
    (_armed_on_delivery), and they still did once the email expired, taking
    the batch with it. The first email versions' batch for an alert whose
    email still waits in the queue isn't armed until it goes out in time
    (_its_batch, armed_alerts): the $1,800 read recomputed — not emailed —
    and nothing is booked."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    monday = load_state()["last_report"]
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)            # re-armed: the $1,800
    _back_by_1fd8331s_recompute(monday, "2026-11-09 18:30")         # arms nothing
    held = _held(svc)
    client = _client(monkeypatch, svc)
    _failing_then(monkeypatch, outbox, fail_times=100)              # SMTP down all day
    rec["t"] = et("2026-11-10 09:35")
    jobs.run_daily(svc, now=et("2026-11-10 09:35"))                # the first run here
    _optimizer_finds(svc, 1.5)                                      # cash added again
    rec["t"] = et("2026-11-10 09:45")
    _recompute(client, monkeypatch, "2026-11-10 09:45")
    st = load_state()
    assert st["pending_email"]["session"] == S                      # still queued
    assert st["last_report_meta"]["email"] == "recomputed"
    _pin(monkeypatch, "2026-11-10 09:48")
    page = _page(client)
    assert (_orders(page["trades"]), page["email"]) == (MORE, "recomputed")
    assert (_orders(page["alert"]["trades"]), page["alert"]["email"]) == (MONDAY, "queued")
    rec["t"] = et("2026-11-10 15:35")
    jobs.run_daily(svc, now=et("2026-11-10 15:35"))                # the email expires
    st = load_state()
    assert "pending_email" not in st and not jobs._batches(st)
    _pin(monkeypatch, "2026-11-10 15:40")
    assert _page(client)["email"] == "recomputed"
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


@pytest.mark.parametrize("found", [1.0, 1.5])
def test_orders_found_again_after_a_forced_runs_late_email_read_as_its_batch_says(
        outbox, monkeypatch, found):
    """Check of 6d14309 (P3, documented): 1fd8331 emailed Monday's $1,200 in
    time, at 16:40, auto-record on, arming it with its fills. Its `pfm daily
    --force` on Tuesday at 16:05 found $1,800, cash added, and emailed them
    late, arming nothing after the close; no Recompute followed. The first
    run here drops the batch — the email the log holds went out late — and
    the log keeps its orders as that email's (_armed_on_delivery: no ledger
    version, beside a report with others), though it carried the $1,800: the
    $1,200 went out in time, in the first. A Recompute here that finds the
    $1,200 again reads them sent, too late to place; one that finds the
    $1,800, recomputed. Nothing tells this from 1fd8331's tick sending a
    queued email late before the close, arming the batch with what it
    carried, where both read right — and taking the batch's orders only up to
    the close would read the $1,200 not emailed (DESIGN.md). Nothing is
    booked."""
    svc, rec = _services(auto=True)
    _emailed_by_older_code(svc, "1fd8331")
    _emailed_again_by_older_codes_forced_run("1fd8331", "2026-11-10 16:05", 1.5)
    fills = load_state()["pending_fills"]
    assert _orders(fills["trades"]) == MONDAY and "ledger_version" not in fills
    held = _held(svc)
    client = _client(monkeypatch, svc)
    _optimizer_finds(svc, found)
    rec["t"] = et("2026-11-10 16:20")
    _recompute(client, monkeypatch, "2026-11-10 16:20")
    st = load_state()
    assert not jobs._batches(st)
    assert st["last_alert_email"]["orders"] == [list(o) for o in jobs._order_set(fills["trades"])]
    _pin(monkeypatch, "2026-11-10 16:22")
    orders, email = (MONDAY, "sent") if found == 1.0 else (MORE, "recomputed")
    assert _as_read(_page(client)) == (orders, email, (orders, email, True, False, False))
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


def _rendered(report):
    """The subject, text and html of ``report``'s email as this version
    renders them — older code listed the orders alike (_text_orders)."""
    fields = {f.name for f in dataclasses.fields(SignalReport)}
    return render_email(SignalReport(**{k: v for k, v in report.items() if k in fields}))


def _queued_by_older_codes_forced_run(at, found, shape="bbab40b", orders_of=None):
    """``shape``'s `pfm daily --force` at ``at``, SMTP down: it computed
    Monday's session again — ``found``, a scale of Monday's orders (the
    latest report's, or ``orders_of``'s) — saved that as the latest report
    and queued its email, listing them, in the retry queue's one slot. The
    first email versions armed auto-record with them as they computed them;
    1fd8331 armed nothing, its email carrying their fills."""
    st = load_state()
    when = et(at).isoformat(timespec="seconds")
    base = orders_of or st["last_report"]
    report = {**base, "kind": "rebalance", "generated_at": when,
              "trades": [dict(t, dollars=t["dollars"] * found, quantity=t["quantity"] * found)
                         for t in base["trades"]]}
    subject, text, html = _rendered(report)
    queued = {"subject": subject, "text": text, "html": html, "kind": "rebalance",
              "session": S, "queued_at": when, "error": "smtp down"}
    if shape == "bbab40b":
        st["pending_fills"] = {"alert_session": S, "trades": report["trades"]}
    else:
        queued.update(fills={"alert_session": S, "trades": report["trades"]},
                      deadline="2026-11-10T16:00:00-05:00", attempts=1)
    st.update(last_report=report, last_attempt_at=when, pending_email=queued)
    state_mod.save_state(st)


@pytest.mark.parametrize("retry,found", [("e59ec07's", 1.0), ("this version's", 1.0),
                                         ("e59ec07's", 0.75), ("this version's", 0.75)])
def test_a_batch_stays_when_a_forced_runs_email_expires_beside_one_that_went_out(
        outbox, monkeypatch, retry, found):
    """Check of 6d14309: bbab40b emailed Monday's $1,200 in time, at 16:40,
    auto-record on, arming it with them; its `pfm daily --force` at 18:00,
    SMTP down, found the same orders, armed them again and queued its email.
    Dropped unsent on Tuesday at 15:35 by e59ec07's retry or this version's,
    its deadline passed, that email doesn't take the batch: the first one
    went out, and nothing tells the very orders it carried, found again, from
    others the forced run might have found (_its_batch). Tuesday's close
    books the $1,200. Check of 5f877e3: had the forced run found other
    orders — $900, cash taken out — it armed them in place of the first
    email's, and those are booked, though no email carried them in time: the
    log keeps no orders of older code's to tell them apart (DESIGN.md)."""
    svc, rec = _services(auto=True)
    _emailed_by_older_code(svc, "bbab40b")
    _queued_by_older_codes_forced_run("2026-11-09 18:00", found)
    held = _held(svc)
    _failing_then(monkeypatch, outbox, fail_times=100)
    if retry == "e59ec07's":
        _expired_by_older_codes_retry()
    rec["t"] = et("2026-11-10 15:35")
    jobs.run_daily(svc, now=et("2026-11-10 15:35"))
    st = load_state()
    assert "pending_email" not in st and st["last_report_meta"]["email"] == "expired"
    armed = MONDAY if found == 1.0 else LESS
    assert [_orders(b["trades"]) for b in jobs._batches(st)] == [armed]
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert not jobs._batches(load_state())
    assert _held(svc) == pytest.approx(
        {"TLT": held["TLT"] - 15 * found, "SPY": held.get("SPY", 0) + 1200 * found / 700})
    svc.ledger.close()


# ------------------------------------------------------------ the check of 5f877e3


def _made_urgent():
    """Monday's alert as the first email versions left an urgent one — a
    regime flip's, its orders and its email's text the same: its signal and
    its queued email say so."""
    st = load_state()
    st["last_report"]["kind"] = st["pending_email"]["kind"] = "urgent"
    state_mod.save_state(st)


@pytest.mark.parametrize("kind,forced", [("rebalance", False), ("urgent", False),
                                         ("rebalance", True)],
                         ids=["rebalance", "urgent", "1fd8331's email in its place"])
def test_a_batch_the_first_email_versions_armed_goes_once_older_code_withdrew_its_email(
        outbox, monkeypatch, kind, forced):
    """Check of 5f877e3 (F2, a reconciliation hold, there since 214cc1f):
    bbab40b queued Monday's $1,200 while SMTP was down, auto-record on,
    arming it with them as it computed them. You sold 1 TLT on Tuesday at
    09:00 and recorded it; 214cc1f's (to e015f5a's) retry at 09:35 withdrew
    the email — a trade recorded after its session closed, nothing saying
    when its orders were computed — marking it so, and left the batch.
    5f877e3 kept it, and Tuesday's close, a trade recorded since the batch
    was armed, held it for you to reconcile, emailing you of orders no email
    had carried.
    913c8b1 on took that batch with the email, as this version's own
    withdrawal does (_withdraw): the first run here drops it
    (_drop_unsent_batches), and the close books and holds nothing — an
    urgent alert's alike. Check of ce73ef9: so it does where 1fd8331's
    `pfm daily --force` queued its email in that one's place, with fills,
    and e59ec07's (to 5f877e3's) retry withdrew it, the sale recorded since,
    leaving the batch (it took none with an email carrying fills): the log
    stops before the session (_log_stops_before). (Older code marked no
    email with fills "withdrawn_since_close": from bc245b5 on, when it was
    queued says when its orders were computed.)"""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    if kind == "urgent":
        _made_urgent()
    if forced:
        _queued_by_older_codes_forced_run("2026-11-09 18:00", 1.0, shape="1fd8331")
    rec["t"] = et("2026-11-10 09:00")
    svc.ledger.record_trade("TLT", "sell", 1, 85.0, "2026-11-10")
    _dropped_by_older_codes_retry("withdrawn")
    held = _held(svc)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-10 09:45")
    alert = _page(client).get("alert")
    assert alert is None or (alert["email"], alert["auto_record"]) == ("withdrawn", False)
    rec["t"] = et("2026-11-10 09:50")
    jobs.run_daily(svc, now=et("2026-11-10 09:50"))                # the first run here
    assert not jobs._batches(load_state())
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))          # Tuesday's close
    assert res["status"] == "processed" and not load_state().get("needs_reconciliation")
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


@pytest.mark.parametrize("dropped", ["expired", "withdrawn"])
def test_a_batch_the_first_email_versions_armed_goes_as_this_version_drops_a_later_email(
        outbox, monkeypatch, dropped):
    """Check of 5f877e3 (F3, a booking — or a hold — by when the runs fell):
    bbab40b queued Monday's $1,200 while SMTP was down, auto-record on,
    arming it with them as it computed them. After an upgrade, 1fd8331's
    `pfm daily --force` at 18:00, SMTP still down, found them again and
    queued its email in that one's place, with their fills (it armed
    nothing). This version's retry drops that email unsent — its deadline
    passed — but, carrying fills, it took no batch with it (_its_batch), and
    only the next run dropped the batch (_drop_unsent_batches): Tuesday's
    close, run late with that retry in it, booked the $1,200 no email had
    carried. Withdrawn, you having sold 1 TLT on Tuesday at 09:00, the batch
    stayed — 5f877e3's next run left it too — and the close held them for
    you to reconcile, whenever it ran. The retry now decides at once: the
    batch goes (the log stops before the session: _withdraw), and the close
    books and holds nothing."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    _queued_by_older_codes_forced_run("2026-11-09 18:00", 1.0, shape="1fd8331")
    assert [_orders(b["trades"]) for b in jobs._batches(load_state())] == [MONDAY]
    if dropped == "withdrawn":
        rec["t"] = et("2026-11-10 09:00")
        svc.ledger.record_trade("TLT", "sell", 1, 85.0, "2026-11-10")
    held = _held(svc)
    _failing_then(monkeypatch, outbox, fail_times=100)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))          # the first run here: the close
    st = load_state()
    assert "pending_email" not in st or st["pending_email"]["session"] != S
    assert res["status"] == "processed" and not st.get("needs_reconciliation")
    assert not jobs._batches(st)
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


CHECK_IN = "[PFM] Check-in: no trades needed · market BULL"


def _checked_in_by_older_code(at, alert):
    """Older code's run at ``at`` found a hold for ``alert``'s session and
    emailed a check-in, logged in the last email's place (older code kept
    no other), and armed nothing."""
    st = load_state()
    when = et(at).isoformat(timespec="seconds")
    st.update(last_report={**alert, "kind": "hold", "trades": [], "generated_at": when},
              last_attempt_at=when,
              last_email={"at": when, "subject": CHECK_IN, "kind": "hold",
                          "session": alert["session"]})
    state_mod.save_state(st)


@pytest.mark.parametrize("shape,retry", [
    ("1fd8331", "e59ec07's"), ("1fd8331", "this version's"),
    ("bbab40b", "e59ec07's"), ("bbab40b", "this version's")],
    ids=["1fd8331, emailed in time, e59ec07's retry", "1fd8331, emailed in time, this version's",
         "bbab40b, a check-in only, e59ec07's retry", "bbab40b, a check-in only, this version's"])
def test_a_batch_goes_with_a_forced_runs_expired_email_once_a_check_in_moved_the_log_on(
        outbox, monkeypatch, shape, retry):
    """Check of 5f877e3 (F1, documented): 1fd8331 emailed Monday's $1,200 in
    time, at 16:40, arming auto-record with them as it went out; its `pfm
    daily --force` at 17:00 found a hold and emailed a check-in for the
    session — older code logged only the last email — and its `--force` at
    18:00, SMTP down, found the $1,200 again and queued its email with their
    fills. That email expired unsent on Tuesday, at e59ec07's retry or this
    version's. Nothing left says the first email went out: the state reads
    as the first email versions', where bbab40b's run at 16:40 found a hold
    and emailed a check-in, and its forced run at 18:00 armed the $1,200 as
    it computed them and queued its email — orders no email carried. That
    batch goes, as it must there (_drop_unsent_batches); so the $1,200
    1fd8331 emailed in time aren't booked either, and you record them
    (DESIGN.md). This version's retry drops it at once, as the next run
    would — it took no batch with an email carrying fills (_its_batch)."""
    svc, rec = _services(auto=True)
    _emailed_by_older_code(svc, shape)
    monday = load_state()["last_report"]
    if shape == "bbab40b":                       # its run at 16:40 found a hold
        st = load_state()
        st.pop("pending_fills")
        state_mod.save_state(st)
    _checked_in_by_older_code("2026-11-09 17:00" if shape == "1fd8331" else "2026-11-09 16:40",
                              monday)
    _queued_by_older_codes_forced_run("2026-11-09 18:00", 1.0, shape=shape, orders_of=monday)
    assert [_orders(b["trades"]) for b in jobs._batches(load_state())] == [MONDAY]
    held = _held(svc)
    _failing_then(monkeypatch, outbox, fail_times=100)
    if retry == "e59ec07's":
        _expired_by_older_codes_retry()
    rec["t"] = et("2026-11-10 15:35")
    jobs.run_daily(svc, now=et("2026-11-10 15:35"))
    st = load_state()
    assert "pending_email" not in st and st["last_report_meta"]["email"] == "expired"
    assert not jobs._batches(st)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


FRI = "2026-11-06"                      # the Friday before
REBALANCE_MON = "[PFM] Rebalance: 2 trades for Mon Nov 9 · market BULL"


@pytest.mark.parametrize("checked_in", ["2026-11-06 17:00", "2026-11-06 16:40"],
                         ids=["after the alert went out", "before a forced run armed it"])
@pytest.mark.parametrize("retry", ["e59ec07's", "this version's"])
def test_a_batch_stays_when_a_check_in_of_its_session_expires_over_the_weekend(
        outbox, monkeypatch, retry, checked_in):
    """Found mutation-testing the check of 5f877e3 (a booking lost, there
    since 5f877e3): bbab40b or 1fd8331 emailed Friday's $1,200 in time, at
    16:40, auto-record on, arming it with them; its `pfm daily --force` at
    17:00 found a hold and emailed a check-in for the session — older code
    logged only the last email — and its `--force` at 18:00, SMTP down,
    found a hold again and queued that check-in, till Sunday at 18:00. It
    expired unsent over the weekend — at e59ec07's run on Sunday, or this
    version's tick on Monday — its signal, the hold, saying so. 5f877e3
    read that as the alert's email dropped unsent, logging that it never
    went out, and dropped the batch: Monday's close booked none of the
    orders you were emailed in time. A check-in's email says nothing of the
    alert's: only a trade alert's signal counts (_drop_unsent_batches), and
    Monday's close books the $1,200. Check of ce73ef9 (documented): so it
    does where bbab40b's run at 16:40 found a hold and emailed a check-in,
    and its forced run at 17:00 armed the $1,200 and queued them, never
    emailed — the state reads the same but for when the logged check-in
    went out, which says nothing of when the alert was computed: the log
    names the session, so it doesn't stop before it (_log_stops_before)."""
    svc, rec = _services(auto=True)
    svc.pos -= 1                                                     # Friday's close
    assert jobs.run_daily(svc, now=et("2026-11-06 16:40"))["emailed"] == REBALANCE_MON
    st = load_state()
    friday = st["last_report"]
    left = {k: st[k] for k in KEPT}
    left["last_email"] = {"at": friday["generated_at"], "subject": REBALANCE_MON,
                          "kind": "rebalance", "session": FRI}
    left["pending_fills"] = {"alert_session": FRI, "trades": friday["trades"]}
    state_mod.save_state(left)
    _checked_in_by_older_code(checked_in, friday)
    st = load_state()
    when = et("2026-11-06 18:00").isoformat(timespec="seconds")
    st.update(last_report={**friday, "kind": "hold", "trades": [], "generated_at": when},
              last_attempt_at=when,
              pending_email={"subject": CHECK_IN, "text": "t", "html": None, "kind": "hold",
                             "session": FRI, "queued_at": when, "error": "smtp down",
                             "deadline": "2026-11-08T18:00:00-05:00", "attempts": 1})
    state_mod.save_state(st)
    held = _held(svc)
    if retry == "e59ec07's":
        _expired_by_older_codes_retry()
    rec["t"] = et("2026-11-09 09:35")
    jobs.run_daily(svc, now=et("2026-11-09 09:35"))                # Monday's tick
    st = load_state()
    assert "pending_email" not in st and st["last_report_meta"]["email"] == "expired"
    assert [b["alert_session"] for b in jobs._batches(st)] == [FRI]
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-09 16:40")
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                # Monday's close
    assert FRI not in [b["alert_session"] for b in jobs._batches(load_state())]
    assert _held(svc) == pytest.approx(
        {"TLT": held["TLT"] - 15, "SPY": held.get("SPY", 0) + 1200 / 700})
    svc.ledger.close()


# ------------------------------------------------------------ the check of ce73ef9


THURSDAY_CHECK_IN = {"at": "2026-11-05T16:40:00-05:00", "subject": CHECK_IN, "kind": "hold",
                     "session": "2026-11-05"}
PROBLEM = {"at": "2026-11-06T09:00:00-05:00", "subject": "[PFM] Problem: daily job failed",
           "kind": "error", "session": None}


@pytest.mark.parametrize("logged", ["nothing", "Thursday's check-in",
                                    "a problem report before the close"])
@pytest.mark.parametrize("retry", ["e59ec07's", "this version's"])
def test_a_batch_goes_when_a_check_in_took_its_alerts_place_and_expired_over_the_weekend(
        outbox, monkeypatch, retry, logged):
    """Check of ce73ef9 (F2, a booking — ce73ef9): bbab40b computed Friday's
    $1,200 while SMTP was down, auto-record on, arming it with them, and
    queued them; its `pfm daily --force` at 17:00, SMTP still down, found a
    hold and queued a check-in in their place — the queue's one slot — till
    Sunday at 17:00. It expired unsent over the weekend, at e59ec07's run on
    Sunday or this version's tick on Monday. ce73ef9 counted only a trade
    alert's signal, and Monday's close booked the $1,200, which no email
    carried. The log stops before the session (_log_stops_before) — it logs
    no email; or Thursday's check-in, for an earlier session; or a problem
    report sent before Friday's close — so no alert email for it went out,
    and an email for it was queued: the first run here drops the batch, and
    Monday's close books nothing."""
    svc, rec = _services(auto=True)
    svc.pos -= 1                                                     # Friday's close
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et("2026-11-06 16:40"))["emailed"] is None
    st = load_state()
    friday = st["last_report"]
    left = {k: st[k] for k in KEPT}
    left["pending_fills"] = {"alert_session": FRI, "trades": friday["trades"]}
    if logged != "nothing":
        left["last_email"] = THURSDAY_CHECK_IN if logged.startswith("Thursday") else PROBLEM
    when = et("2026-11-06 17:00").isoformat(timespec="seconds")
    left.update(last_report={**friday, "kind": "hold", "trades": [], "generated_at": when},
                last_attempt_at=when,
                pending_email={"subject": CHECK_IN, "text": "t", "html": None, "kind": "hold",
                               "session": FRI, "queued_at": when, "error": "smtp down"})
    state_mod.save_state(left)
    held = _held(svc)
    if retry == "e59ec07's":
        _expired_by_older_codes_retry()
    rec["t"] = et("2026-11-09 09:35")
    jobs.run_daily(svc, now=et("2026-11-09 09:35"))                # Monday's tick
    st = load_state()
    assert "pending_email" not in st and st["last_report_meta"]["email"] == "expired"
    assert not jobs._batches(st)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-09 16:40")
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                # Monday's close
    assert FRI not in [b["alert_session"] for b in jobs._batches(load_state())]
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


@pytest.mark.parametrize("logged", ["nothing", "Friday's check-in"])
def test_a_batch_goes_when_a_check_in_took_its_alerts_place_in_the_queue(
        outbox, monkeypatch, logged):
    """Check of ce73ef9 (F2, a booking, there before it): bbab40b computed
    Monday's $1,200 while SMTP was down, auto-record on, arming it with
    them, and queued them; its `pfm daily --force` at 17:00, SMTP still
    down, found a hold and queued a check-in in their place. This version's
    tick on Tuesday sent that check-in, and the close booked the $1,200 no
    email carried (DESIGN.md said so). The log stops before the session
    (_log_stops_before), and an email for it waits in the queue: the first
    run here drops the batch before it sends the check-in, and the close
    books nothing."""
    svc, rec = _services(auto=True)
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    st = load_state()
    when = et("2026-11-09 17:00").isoformat(timespec="seconds")
    st.update(last_report={**st["last_report"], "kind": "hold", "trades": [],
                           "generated_at": when},
              last_attempt_at=when,
              pending_email={"subject": CHECK_IN, "text": "t", "html": None, "kind": "hold",
                             "session": S, "queued_at": when, "error": "smtp down"})
    if logged != "nothing":
        st["last_email"] = {"at": "2026-11-06T16:40:00-05:00", "subject": CHECK_IN,
                            "kind": "hold", "session": FRI}
    state_mod.save_state(st)
    held = _held(svc)
    rec["t"] = et("2026-11-10 09:35")
    jobs.run_daily(svc, now=et("2026-11-10 09:35"))                # Tuesday's tick
    st = load_state()
    assert CHECK_IN in outbox and "pending_email" not in st
    assert not jobs._batches(st)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))                # Tuesday's close
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


def _checked_in_then_queued(svc, shape, first, orders=None):
    """Monday's alert — its orders as ``orders`` makes them, if given — then
    a check-in emailed for its session, then the alert queued again:
    ``first`` "the alert" — ``shape``'s code emailed it in time at 16:40,
    arming auto-record with its orders; its `pfm daily --force` at 17:00
    found a hold and emailed a check-in, logged in the alert's place; its
    `--force` at 18:00, SMTP down, found the alert again and queued it. "a
    check-in": bbab40b's run at 16:40 found a hold and emailed a check-in,
    and ``shape``'s forced run at 18:00 found the alert and queued its email
    (bbab40b's armed its orders as it computed them: orders no email
    carried)."""
    _emailed_by_older_code(svc, "bbab40b" if first == "a check-in" else shape)
    st = load_state()
    if orders is not None:
        st["last_report"] = orders(st["last_report"])
        st["pending_fills"]["trades"] = st["last_report"]["trades"]
    monday = st["last_report"]
    if first == "a check-in":
        st.pop("pending_fills")
    state_mod.save_state(st)
    _checked_in_by_older_code("2026-11-09 16:40" if first == "a check-in"
                              else "2026-11-09 17:00", monday)
    _queued_by_older_codes_forced_run("2026-11-09 18:00", 1.0, shape=shape, orders_of=monday)
    return monday


@pytest.mark.parametrize("shape,first,retry,then", [
    ("1fd8331", "the alert", "older", None), ("1fd8331", "the alert", "this version's", None),
    ("bbab40b", "the alert", "older", None), ("bbab40b", "the alert", "this version's", None),
    ("bbab40b", "a check-in", "older", None), ("bbab40b", "a check-in", "this version's", None),
    ("1fd8331", "the alert", "this version's", "a problem report")],
    ids=["1fd8331, emailed in time, e59ec07's retry", "1fd8331, emailed in time, this version's",
         "bbab40b, emailed in time, 214cc1f's retry", "bbab40b, emailed in time, this version's",
         "bbab40b, a check-in only, 214cc1f's retry", "bbab40b, a check-in only, this version's",
         "1fd8331, emailed in time, then a problem report, this version's"])
def test_a_batch_is_held_once_a_forced_runs_email_is_withdrawn_after_a_check_in_moved_the_log_on(
        outbox, monkeypatch, shape, first, retry, then):
    """Check of ce73ef9 (F3, a reconciliation hold lost — ce73ef9): 1fd8331
    or bbab40b emailed Monday's $1,200 in time, at 16:40, arming auto-record
    with them; its `pfm daily --force` at 17:00 found a hold and emailed a
    check-in for the session — older code logged only the last email — and
    its `--force` at 18:00, SMTP down, found the $1,200 again and queued
    them. You sold 1 TLT on Tuesday at 09:00 and recorded it, and that email
    was withdrawn: by 214cc1f's (to e015f5a's) retry, or e59ec07's (to
    5f877e3's) of 1fd8331's, marking it so and leaving the batch; or by this
    version's. ce73ef9 dropped the batch, logging that its email never went
    out, and Tuesday's close held nothing: orders you were emailed in time,
    which the sale may be part of, went unasked. The log doesn't stop before
    the session (_log_stops_before): the batch stays, and the close holds it
    for you to reconcile, as 5f877e3's did — also where bbab40b's run at
    16:40 emailed a check-in and its forced run armed the $1,200 and queued
    them, orders no email carried: nothing tells the two apart (DESIGN.md).
    A problem report that went out after the session closed moves the log
    on as a check-in does: it names no session, and nothing says it went
    out before the alert."""
    svc, rec = _services(auto=True)
    _checked_in_then_queued(svc, shape, first)
    if then == "a problem report":                 # at 17:00, in the check-in's place
        st = load_state()
        st["last_email"] = {**PROBLEM, "at": "2026-11-09T17:00:00-05:00"}
        state_mod.save_state(st)
    assert [_orders(b["trades"]) for b in jobs._batches(load_state())] == [MONDAY]
    rec["t"] = et("2026-11-10 09:00")
    svc.ledger.record_trade("TLT", "sell", 1, 85.0, "2026-11-10")
    if retry == "older":
        _dropped_by_older_codes_retry("withdrawn")
    held = _held(svc)
    rec["t"] = et("2026-11-10 09:50")
    jobs.run_daily(svc, now=et("2026-11-10 09:50"))                # the first run here
    st = load_state()
    assert "pending_email" not in st
    assert st["last_report_meta"]["email"] in ("withdrawn", "withdrawn_since_close")
    assert [_orders(b["trades"]) for b in jobs._batches(st)] == [MONDAY]
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))          # Tuesday's close
    assert res["status"] == "awaiting_reconciliation"
    assert [h["alert_session"] for h in load_state()["needs_reconciliation"]["holds"]] == [S]
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()


def _buys_up(report):
    """``report``'s orders with their buys up by 40%: $1,680 of SPY against
    the $1,200 of TLT sold — the $500 cash funds them, $0 doesn't."""
    return {**report, "trades": [
        dict(t, dollars=t["dollars"] * 1.4, quantity=t["quantity"] * 1.4)
        if t["side"] == "buy" else t for t in report["trades"]]}


@pytest.mark.parametrize("shape,first,retry", [
    ("1fd8331", "the alert", "older"), ("1fd8331", "the alert", "this version's"),
    ("1fd8331", "a check-in", "older"), ("1fd8331", "a check-in", "this version's"),
    ("1fd8331", "nothing", "older")],
    ids=["1fd8331, emailed in time, 1379039's retry", "1fd8331, emailed in time, this version's",
         "bbab40b's check-in only, 1379039's retry", "bbab40b's check-in only, this version's",
         "bbab40b's alert queued, 1379039's retry"])
def test_a_batch_goes_once_a_forced_runs_email_is_withdrawn_unfunded(
        outbox, monkeypatch, shape, first, retry):
    """Check of ce73ef9 (F1, pinned — the claim that only this version's own
    withdrawal took the batch at once was wrong): Monday's alert (sell TLT
    $1,200, buy SPY $1,680), then 1fd8331's `pfm daily --force` at 18:00,
    SMTP down, queued it again with its fills — after 1fd8331 emailed it in
    time and a check-in moved the log on; after bbab40b emailed only a
    check-in and its forced run armed the orders; or after bbab40b queued
    it, arming them (the log stops before the session). You set the cash to
    $0 on Tuesday at 09:00: the email was withdrawn, its buys unfunded — by
    1379039's (to 5f877e3's) retry, which marked it so and left the batch
    (it took none with an email carrying fills), or by this version's, at
    the close. The batch goes (_drop_unsent_batches, _withdraw) — the next
    close decides again, sized from the cash then — as an expired email's
    does, though the log may have moved past one that carried its orders in
    time (DESIGN.md): the close books and holds nothing."""
    svc, rec = _services(auto=True)
    if first == "nothing":
        _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
        st = load_state()
        monday = st["last_report"] = _buys_up(st["last_report"])
        st["pending_fills"]["trades"] = monday["trades"]
        state_mod.save_state(st)
    else:
        monday = _checked_in_then_queued(svc, "1fd8331" if first == "the alert" else "bbab40b",
                                         first, orders=_buys_up)
    if first != "the alert":                      # 1fd8331's, in the first one's place
        _queued_by_older_codes_forced_run("2026-11-09 18:30", 1.0, shape=shape,
                                          orders_of=monday)
    assert [_orders(b["trades"]) for b in jobs._batches(load_state())] == [
        [("SPY", "buy", 1680), ("TLT", "sell", -1200)]]
    assert load_state()["pending_email"]["fills"]
    rec["t"] = et("2026-11-10 09:00")
    svc.ledger.set_cash(0.0)
    if retry == "older":
        _dropped_by_older_codes_retry("unfunded")
    held = _held(svc)
    _failing_then(monkeypatch, outbox, fail_times=100)
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))          # the first run here: the close
    st = load_state()
    assert res["status"] == "processed" and not st.get("needs_reconciliation")
    assert S not in [b["alert_session"] for b in jobs._batches(st)]
    assert _held(svc) == held                                        # none booked
    svc.ledger.close()
