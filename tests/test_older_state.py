"""State older versions of this app left behind (the check of 913c8b1).

Older code saved no email status, last alert or report ids (bbab40b to
4fc071a). Its queued email carried no fills (bbab40b to b62bf13: those
versions armed auto-record with every actionable report they computed,
email or not), fills without a ledger version (1fd8331), or with one
(7f23859), armed on delivery. It logged the last email sent, stamped with
the job's start — when the report was built, too. Each test builds Monday's
alert (sell TLT $1,200, buy SPY $1,200) as that code left it, then runs
this version over it."""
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
    """Their email went out before they were built: not what it carried."""
    svc, _ = _services(auto=False)
    _emailed_by_older_code(svc, "bbab40b")
    _older_recompute("bbab40b", "2026-11-09 18:00", 1.5)
    client = _client(monkeypatch, svc)
    _pin(monkeypatch, "2026-11-09 18:30")
    page = _page(client)
    assert (page["email"], _orders(page["trades"])) == (None, MORE)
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
    assert page["email"] is None and page["alert"]["email"] is None
    batch = _orders(load_state()["pending_fills"]["trades"])
    # auto-record books what it is armed with: said beside them only if they're those
    assert page["alert"]["auto_record"] == (batch == MORE)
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
