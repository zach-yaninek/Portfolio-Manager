"""Review 6210881422, comment 4816961878 (P2): match the cash revision when
recording from Execution.

The stale-form check compared trade versions only. A form loaded at $500 of
cash, your brokerage's $1,000 (after those fills) saved in another tab, then
the old form submitted: it added the fills' $500 net again ($1,500), and the
scheduler took the alert as accounted for. Every write of the cash is now
counted (the ledger's cash revision: a cash edit, a hold settled, a sync with
cash, fills recorded with their cash, auto-record's bookings), and the
ledger keeps which revision the last *set* of your brokerage's balance was.
A form filled against an older revision books nothing; and once your cash
was set after the alert was computed (it may already include its fills),
its fills are recorded with the cash your brokerage shows now (a fresh
confirmation, saved with them) or as shares only — never by adding their
net to that balance.
"""

import json

import pytest
from test_jobs import (  # noqa: F401  (outbox: the fixture, used below)
    _alert_then_no_tuesday_close,
    _client,
    _real_ledger_services,
    _settled_by_hand,
    et,
    outbox,
)

import app.state as state_mod
from app import jobs, main
from app.state import load_state

# every test with the state file and the outbox of its own (test_jobs.outbox)
pytestmark = pytest.mark.usefixtures("outbox")

# Monday's alert (sell TLT $1,200, buy SPY $1,200) as you traded it: the sale's
# $1,200 in, a smaller buy's $700 out, $500 net — so the ledger's $500 of cash
# is your brokerage's $1,000 once they're made
FILLS = [("TLT", "sell", 15, 80.0), ("SPY", "buy", 1, 700.0)]
AFTER = {"TLT": 5.0, "SPY": 1.0}
SET_AFTER = "set after this alert"           # the 409 a balance saved since the alert gets
STALE_CASH = "cash was changed since"        # ...and a form older than the cash


def _monday_alert(monkeypatch, auto=True):
    """Monday's alert emailed (and, with auto-record on, armed), and the
    app's API over the same ledger: 20 TLT and $500 of cash."""
    svc = _real_ledger_services(auto=auto)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"]
    return svc, _client(monkeypatch, svc)


def _form(client):
    """The Execution page's fill form as it loads: the last alert's orders,
    and the ledger they're filled against."""
    return client.get("/api/signals/latest").json()


def _submit(client, form, rows, *, page="this", **how):
    """Record as executed from a form loaded as ``form``, ticking ``rows``.
    ``page``: "913c8b1" sends what that version's page sent (the trades
    version alone); this one's sends the cash revision it loaded too.
    ``how``: adjust_cash=False (shares only), or cash=<what your brokerage
    shows now> (a fresh confirmation, saved with the fills)."""
    body = {"trades": [{"symbol": s, "side": side, "quantity": q, "price": p}
                       for s, side, q, p in rows],
            "executed_at": form["alert"]["execution_date"],
            "expected_version": form["ledger_version"],
            "alert_session": form["alert"]["session"], **how}
    if page != "913c8b1":
        body["expected_cash_version"] = form.get("cash_version")
    return client.post("/api/trades/executed", json=body)


def _save_cash(client, cash):
    """Your cash saved in the header's box (another tab, say)."""
    assert client.put("/api/settings", json={"cash": cash}).status_code == 200


def _positions(svc):
    return svc.ledger.positions().set_index("symbol")["quantity"].to_dict()


def _verdict(svc, res):
    """What the record did, the cash and positions it left, and the
    scheduler's verdict on the armed alert (jobs._accounted_for: why
    auto-record would stand down for it, if it would)."""
    return (res.status_code, round(svc.ledger.cash, 2), _positions(svc),
            jobs._accounted_for(svc, load_state()["pending_fills"]))


@pytest.mark.parametrize("page", ["913c8b1", "this"])
def test_an_old_form_submitted_after_your_cash_was_saved_books_nothing(monkeypatch, page):
    """The reviewer's case, through the API as the page does it: the form
    loaded at $500, your brokerage's $1,000 (after those fills) saved in
    another tab, then the old form submitted — as 913c8b1's page sends it
    (the trades version alone) and as this one's does (the cash revision it
    loaded too). It booked the fills, added their $500 net to the $1,000
    ($1,500), and the scheduler took the alert as accounted for. Now nothing
    is recorded and the alert isn't accounted for; reloaded, the page says
    your cash was set after the alert and takes the cash your brokerage
    shows now, saved with the fills — then the alert is accounted for, at
    $1,000, and the next run stands down for it."""
    svc, client = _monday_alert(monkeypatch)
    form = _form(client)                                         # loaded: $500
    _save_cash(client, 1000.0)                                   # another tab
    res = _submit(client, form, FILLS, page=page)                # the old form
    assert _verdict(svc, res) == (409, 1000.0, {"TLT": 20.0}, None), res.text
    assert "nothing was recorded" in res.json()["detail"]
    assert svc.ledger.get_setting(jobs.recorded_key("2026-11-09")) is None
    form = _form(client)                                         # reloaded
    assert form["alert"]["cash_set_after"] is True and form["ledger_cash"] == 1000.0
    res = _submit(client, form, FILLS, cash=1000.0)              # your brokerage's, now
    assert _verdict(svc, res) == (200, 1000.0, AFTER, "fills were recorded by hand"), res.text
    assert res.json() == {"recorded": 2, "cash": 1000.0, "cash_owed": 0.0}
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert (svc.ledger.cash, _positions(svc)) == (1000.0, AFTER)
    svc.ledger.close()


@pytest.mark.parametrize("auto", [True, False])
def test_fills_recorded_after_your_cash_was_saved_dont_move_it_again(monkeypatch, auto):
    """...and the form loaded after your cash was saved, so not stale: that
    balance, saved after the alert was computed, may already include its
    fills, so recording them must not add their net to it — auto-record on
    or off (off, the next alert is sized from that cash). The page says so
    beside the orders, and a record that would move it is refused until it
    carries the cash your brokerage shows now (or moves none)."""
    svc, client = _monday_alert(monkeypatch, auto=auto)
    _save_cash(client, 1000.0)
    form = _form(client)                                         # loaded after it
    res = _submit(client, form, FILLS)                           # moving it by $500
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (409, 1000.0, {"TLT": 20.0}), \
        res.text
    assert SET_AFTER in res.json()["detail"]
    assert form["alert"]["cash_set_after"] is True               # the page said so
    res = _submit(client, _form(client), FILLS, cash=1000.0)
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (200, 1000.0, AFTER), res.text
    svc.ledger.close()


@pytest.mark.parametrize("how", [{"cash": 1000.0}, {"adjust_cash": False}],
                         ids=["your brokerage cash", "shares only"])
def test_a_form_older_than_the_cash_books_nothing_however_it_records(monkeypatch, how):
    """The form is filled against the cash as well as the trades: one loaded
    before your cash was saved again elsewhere books nothing, whether it
    carries the cash your brokerage showed then or moves none — what it
    shows (the balance, that it was set after the alert) is gone, and a
    confirmation would overwrite the newer balance. Reloaded, it records."""
    svc, client = _monday_alert(monkeypatch)
    _save_cash(client, 1000.0)
    form = _form(client)                                         # loaded at $1,000
    _save_cash(client, 1050.0)                                   # another tab
    res = _submit(client, form, FILLS, **how)
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (409, 1050.0, {"TLT": 20.0}), \
        res.text
    assert STALE_CASH in res.json()["detail"]
    res = _submit(client, _form(client), FILLS, **how)           # reloaded
    assert res.status_code == 200, res.text
    assert (svc.ledger.cash, _positions(svc)) == (how.get("cash", 1050.0), AFTER)
    svc.ledger.close()


def test_recording_shares_only_keeps_the_balance_you_saved(monkeypatch):
    """...or the fills recorded without moving cash (shares only): the
    balance stays as you saved it. A record that moved no cash vouches for
    none (its marker says so, as before): it may have been saved before
    the trades, so with auto-record on the run asks for your cash before new
    orders, as for any hold."""
    svc, client = _monday_alert(monkeypatch)
    _save_cash(client, 1000.0)
    res = _submit(client, _form(client), FILLS, adjust_cash=False)
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (200, 1000.0, AFTER), res.text
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._RECORDED_NO_CASH
    svc.ledger.close()


def test_each_leg_recorded_after_a_saved_balance_takes_your_brokerage_cash(monkeypatch):
    """Legs recorded one at a time after your brokerage's cash was saved: the
    sale with the cash your brokerage shows ($1,000, both trades made), then
    the buy — moving the cash by its $700 would take it from a balance that
    already paid for it ($300). A confirmation saves the balance too, so each
    leg recorded after one confirms the cash (or moves none); then the
    alert's records vouch for it."""
    svc, client = _monday_alert(monkeypatch)
    _save_cash(client, 1000.0)
    res = _submit(client, _form(client), FILLS[:1], cash=1000.0)
    assert (res.status_code, svc.ledger.cash) == (200, 1000.0), res.text
    res = _submit(client, _form(client), FILLS[1:])              # the page reloaded
    assert (res.status_code, svc.ledger.cash) == (409, 1000.0), res.text
    assert SET_AFTER in res.json()["detail"]
    res = _submit(client, _form(client), FILLS[1:], cash=1000.0)
    assert _verdict(svc, res) == (200, 1000.0, AFTER, "fills were recorded by hand"), res.text
    svc.ledger.close()


def test_a_balance_saved_before_the_alert_still_takes_its_fills_net(monkeypatch):
    """Nothing changes for a balance saved before the alert was computed: it
    can't include the fills, so recording them moves cash by their net, in
    one go or leg by leg — each from the page as reloaded after the last —
    and the alert's records vouch for it."""
    svc = _real_ledger_services(auto=True)
    svc.ledger.set_cash(500.0)                                   # Monday morning
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    client = _client(monkeypatch, svc)
    form = _form(client)
    assert not form["alert"].get("cash_set_after")
    assert _submit(client, form, FILLS[:1]).status_code == 200
    res = _submit(client, _form(client), FILLS[1:])
    assert _verdict(svc, res) == (200, 1000.0, AFTER, "fills were recorded by hand"), res.text
    svc.ledger.close()


def test_a_sync_with_cash_after_the_alert_is_a_saved_balance_too(monkeypatch):
    """A brokerage sync with cash sets your brokerage's balance like the
    header's box does: made once the alert's trades could be made, its
    fills recorded as executed don't move it (its share counts may not show
    them: the dialog starts from the ledger's). One made that evening, as a
    check, can't include them: its fills move it by their net (check of
    1379039, revision F4: test_review8_cash_set_when)."""
    svc, client = _monday_alert(monkeypatch)
    svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-10", cash=500.0,
                              at=et("2026-11-10 11:00"))
    res = _submit(client, _form(client), FILLS)
    assert (res.status_code, svc.ledger.cash) == (409, 500.0), res.text
    assert SET_AFTER in res.json()["detail"]
    res = _submit(client, _form(client), FILLS, cash=1000.0)
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (200, 1000.0, AFTER), res.text
    svc.ledger.close()


def test_a_record_after_the_hold_was_settled_doesnt_move_the_cash_it_settled(monkeypatch):
    """The hold settled first ("Nothing more to record" with your
    brokerage's $1,000, both trades made), its fills recorded as executed
    after: they added their net to the cash the hold was settled with. That
    balance was saved after the alert: the record takes your brokerage cash
    now, or moves none."""
    svc = _alert_then_no_tuesday_close(monkeypatch)
    svc.pos = 10                                                 # auto-record gives up
    assert jobs.run_daily(svc, now=et("2026-11-16 16:40"))["status"] == "awaiting_reconciliation"
    assert _settled_by_hand(svc, monkeypatch, 1000.0).status_code == 200
    client = _client(monkeypatch, svc)
    form = _form(client)
    assert form["alert"]["session"] == "2026-11-09"
    res = _submit(client, form, FILLS)
    assert (res.status_code, svc.ledger.cash) == (409, 1000.0), res.text
    assert SET_AFTER in res.json()["detail"] and form["alert"]["cash_set_after"] is True
    res = _submit(client, _form(client), FILLS, cash=1000.0)
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (200, 1000.0, AFTER), res.text
    svc.ledger.close()


def _as_older_code_left_it(svc):
    """The state and ledger as the version before this one left them: the
    alert and its armed batch carry no cash revision, and the ledger never
    counted one."""
    st = load_state()
    for kept in (st["last_alert"], st["pending_fills"]):
        kept.pop("cash_version", None)
    state_mod.save_state(st)
    svc.ledger._conn.execute("DELETE FROM settings WHERE key IN"
                             " ('cash_version', 'cash_set_version')")
    svc.ledger._conn.commit()


@pytest.mark.parametrize("saved_since", [True, False])
def test_an_alert_older_code_saved_takes_your_brokerage_cash_or_shares_only(
        monkeypatch, saved_since):
    """Upgrade: an alert older code saved carries no cash revision, and
    older code counted no set of the cash — a balance it saved after the
    alert (your brokerage's, its fills in it) can't be told from one saved
    before it. A balance saved since the upgrade was saved after it; and
    with none (integration: the conservative reading, a cash booking at
    stake) the balance older code left may have been. Either way its fills
    don't move the cash by their net, even from the page 913c8b1 served
    (still open): the page says why, and takes the cash your brokerage
    shows now, or records the shares only. Check of 9f1861d (cash-time-2):
    a balance saved since the upgrade — after the alert's trading day
    opened, as this version noted — is said to have been set then, not
    that it may have been; the balance older code left, its set untimed,
    is said to be an earlier version's, which didn't note when."""
    svc, client = _monday_alert(monkeypatch)
    _as_older_code_left_it(svc)
    if saved_since:
        _save_cash(client, 1000.0)
    form = _form(client)
    assert (form["alert"]["cash_set_after"], form["alert"]["cash_set_unknown"]) == (
        True, not saved_since)
    res = _submit(client, form, FILLS, page="913c8b1")
    before = 1000.0 if saved_since else 500.0
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (
        409, before, {"TLT": 20.0}), res.text
    assert res.json()["detail"] == (main._CASH_SET_AFTER if saved_since
                                    else main._CASH_MAYBE_SET_AFTER)
    assert svc.ledger.get_setting(jobs.recorded_key("2026-11-09")) is None
    res = _submit(client, _form(client), FILLS, cash=1000.0)     # your brokerage's, now
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (200, 1000.0, AFTER), res.text
    svc.ledger.close()


def test_an_alert_older_code_saved_can_be_recorded_as_shares_only(monkeypatch):
    """...or as shares only: the cash stays as older code left it."""
    svc, client = _monday_alert(monkeypatch)
    _as_older_code_left_it(svc)
    res = _submit(client, _form(client), FILLS, adjust_cash=False)
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (200, 500.0, AFTER), res.text
    svc.ledger.close()


def test_your_brokerage_cash_and_shares_only_dont_go_together(monkeypatch):
    """A record either saves the cash your brokerage shows or moves none:
    both asked, nothing is recorded."""
    svc, client = _monday_alert(monkeypatch)
    res = _submit(client, _form(client), FILLS, cash=1000.0, adjust_cash=False)
    assert res.status_code == 422 and "nothing was recorded" in res.json()["detail"]
    assert (svc.ledger.cash, _positions(svc)) == (500.0, {"TLT": 20.0})
    svc.ledger.close()


def test_the_ledger_counts_every_cash_write_and_which_set_it_last():
    """The cash revision: every write of the cash counts — a set (an edit, a
    hold settled, a sync with cash, fills recorded with your brokerage's
    cash) or a move by fills' cash (Record as executed, auto-record) — and
    the ledger keeps which revision the last set was. A write refuses if the
    cash was written since the revision it expects (CashChanged), or, if it
    moves cash, if the cash was set since a given revision (CashReconciled)."""
    from core.portfolio import Ledger
    from core.portfolio.ledger import CashChanged, CashReconciled
    ledger = Ledger(":memory:")

    def rev():
        return ledger.cash_version(), ledger.cash_set_version()

    assert rev() == (0, 0)                                       # never written: older ledgers
    ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")    # no cash moved
    assert rev() == (0, 0)
    ledger.set_cash(500.0)
    assert rev() == (1, 1)
    ledger.record_trades([("TLT", "sell", 5, 80.0, "2026-11-10")], cash_delta=400.0)
    assert rev() == (2, 1) and ledger.cash == pytest.approx(900.0)
    ledger.record_trades([("TLT", "sell", 1, 80.0, "2026-11-10")])         # shares only
    assert rev() == (2, 1)
    with pytest.raises(CashChanged):
        ledger.record_trades([("TLT", "sell", 1, 80.0, "2026-11-10")], cash_delta=80.0,
                             expected_cash_version=1)
    with pytest.raises(CashReconciled):
        ledger.record_trades([("TLT", "sell", 1, 80.0, "2026-11-10")], cash_delta=80.0,
                             cash_not_set_since=0)
    assert rev() == (2, 1) and ledger.position_quantity("TLT") == 14  # refused: nothing
    ledger.record_trades([("TLT", "sell", 1, 80.0, "2026-11-10")], cash_delta=80.0,
                         expected_cash_version=2, cash_not_set_since=1)
    assert rev() == (3, 1) and ledger.cash == pytest.approx(980.0)
    ledger.record_trades([("SPY", "buy", 2, 700.0, "2026-11-10")], cash_delta=-1400.0)
    assert (ledger.cash, ledger.cash_owed, rev()) == (0.0, pytest.approx(420.0), (4, 1))
    ledger.record_trades([("SPY", "sell", 1, 700.0, "2026-11-10")], cash=1000.0,
                         expected_cash_version=4)                          # your brokerage's
    assert (ledger.cash, ledger.cash_owed, rev()) == (1000.0, 0.0, (5, 5))
    ledger.sync_positions({"TLT": 12, "SPY": 1}, {"TLT": 80.0, "SPY": 700.0}, "2026-11-11")
    assert rev() == (5, 5)                                       # shares only
    ledger.sync_positions({"TLT": 12, "SPY": 1}, {}, "2026-11-11", cash=990.0)
    assert rev() == (6, 6)
    ledger.set_cash(990.0, settings={"hold_resolved:a": "nothing more to record"})
    assert rev() == (7, 7)                                       # the same amount: still a set
    with pytest.raises(ValueError):                              # set or moved, not both
        ledger.record_trades([("SPY", "sell", 1, 700.0, "2026-11-11")], cash=1.0,
                             cash_delta=700.0)
    with pytest.raises(ValueError):
        ledger.record_trades([("SPY", "sell", 1, 700.0, "2026-11-11")], cash=-1.0)
    assert rev() == (7, 7) and ledger.position_quantity("SPY") == 1
    ledger.close()


def test_a_record_with_your_brokerage_cash_vouches_for_it():
    """The alert's marker for a record that carried the cash your brokerage
    shows: the cash is set, not moved — it settles what's owed and counts no
    rounding — so the record vouches for the cash ("no cash" is no gap), and
    so does the chain: what an earlier record of the alert moved no cash
    for is in that balance, and so is whatever else changed the ledger
    before it (check of 1379039, revision F3: it said "otherwise", and the
    run held "so the cash may be off" about the balance just entered). The
    chain starts over from it, vouched for ("cash"); what changes the ledger
    after it still shows ("otherwise")."""
    from core.portfolio import Ledger
    ledger = Ledger(":memory:")

    def marker(alert):
        return json.loads(ledger.get_setting(jobs.recorded_key(alert)))

    ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")    # version 1
    jobs.record_as_executed(ledger, [("SPY", "buy", 1, 700.0, "2026-11-10")],
                            alert="2026-11-09", cash_delta=-700.0, expected_version=1)
    assert ledger.cash_owed == pytest.approx(700.0)
    jobs.record_as_executed(ledger, [("TLT", "sell", 15, 80.0, "2026-11-10")],
                            alert="2026-11-09", cash=520.0)
    assert (ledger.cash, ledger.cash_owed) == (520.0, 0.0)
    assert marker("2026-11-09") == {"at": "2026-11-10", "since": 2, "gap": False,
                                    "through": 3, "shares": 0, "cash": True}
    jobs.record_as_executed(ledger, [("TLT", "sell", 1, 80.0, "2026-11-17")],
                            alert="2026-11-16")                  # shares only first...
    assert marker("2026-11-16")["gap"] == "no cash"
    jobs.record_as_executed(ledger, [("TLT", "sell", 1, 80.0, "2026-11-17")],
                            alert="2026-11-16", cash=700.0)      # ...then your brokerage's
    assert marker("2026-11-16")["gap"] is False and ledger.cash == 700.0
    ledger.record_trade("AAPL", "buy", 1, 200.0, "2026-11-18")   # entered otherwise
    jobs.record_as_executed(ledger, [("TLT", "sell", 1, 80.0, "2026-11-18")],
                            alert="2026-11-16", cash=600.0)
    assert marker("2026-11-16") == {"at": "2026-11-18", "since": 6, "gap": False,
                                    "through": 7, "shares": 0, "cash": True}
    ledger.record_trade("AAPL", "buy", 1, 200.0, "2026-11-18")   # ...and after it
    jobs.record_as_executed(ledger, [("TLT", "sell", 1, 80.0, "2026-11-18")],
                            alert="2026-11-16", cash_delta=80.0)
    assert marker("2026-11-16") == {"at": "2026-11-18", "since": 6, "gap": "otherwise",
                                    "through": 9, "shares": 1, "cash": True}
    ledger.close()
