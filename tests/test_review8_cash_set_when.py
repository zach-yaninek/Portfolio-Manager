"""The independent check of 1379039 (review 6210881422's cash revision): a
balance set after an alert counts only once its fills could be in it.

Your brokerage's cash set after an alert's orders were computed may already
include their fills, but only once they could be made: from the open of the
trading day their email says to trade in. A balance set before then (a
deposit typed that evening, or a sync that evening as a check) can't include
them. Each set of the cash is now stamped with when it was made
(Ledger.cash_set_at), and:

- revision F1: auto-record no longer books an alert by its net from a
  balance set after its trading day opened (by hand, settling a hold, a sync
  or fills recorded with it). The page says it won't book them, and the run
  holds new orders until they're settled. A balance set before then is
  booked from, as before.
- revision F4: the form likewise takes the fills' net from a balance set
  before their trading day opened, and asks for the cash your brokerage
  shows only for one set after.
- revision F2: a form left open across the next alert sends the cash
  revision of the alert it shows. Its fills are then recorded by their net
  when nothing set your cash after them. Before, they were refused, and the
  page said your cash had changed when it hadn't.
- revision F3: a record with your brokerage's cash vouches for everything
  before it. The alert's marker says so, and auto-record stands down for the
  alert instead of holding it "so the cash may be off" and asking for the
  cash again.
"""

import json

import pytest
from test_jobs import _client, _real_ledger_services, et, outbox  # noqa: F401  (outbox: fixture)

from app import jobs
from app.state import load_state

pytestmark = pytest.mark.usefixtures("outbox")

# Monday's alert (sell TLT $1,200, buy SPY $1,200) as you traded it: the sale's
# $1,200 in, a smaller buy's $700 out, $500 net, so the ledger's $500 is your
# brokerage's $1,000 once they're made
FILLS = [("TLT", "sell", 15, 80.0), ("SPY", "buy", 1, 700.0)]
AFTER = {"TLT": 5.0, "SPY": 1.0}
SET_AFTER = "set after this alert"


def _monday_alert(monkeypatch, auto=True, sessions=10):
    """Monday's alert emailed (armed, with auto-record on), on a ledger
    whose clock is the scenario's: 20 TLT, and $500 of cash set Monday
    morning. Returns the services, the app's API over them, and the clock
    (set ``rec["t"]`` to move it)."""
    rec = {"t": et("2026-11-09 09:00")}
    svc = _real_ledger_services(auto=auto, sessions=sessions, clock=lambda: rec["t"])
    rec["t"] = et("2026-11-09 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"]
    return svc, _client(monkeypatch, svc), rec


def _form(client):
    return client.get("/api/signals/latest").json()


def _submit(client, form, rows, **how):
    """Record as executed as this version's page sends it: the alert it
    shows, the ledger version and cash revision it loaded, and the cash
    revision of that alert."""
    return client.post("/api/trades/executed", json={
        "trades": [{"symbol": s, "side": side, "quantity": q, "price": p}
                   for s, side, q, p in rows],
        "executed_at": form["alert"]["execution_date"],
        "expected_version": form["ledger_version"],
        "expected_cash_version": form["cash_version"],
        "alert_session": form["alert"]["session"],
        "alert_cash_version": form["alert"].get("cash_version"), **how})


def _save_cash(client, cash):
    assert client.put("/api/settings", json={"cash": cash}).status_code == 200


def _positions(svc):
    return svc.ledger.positions().set_index("symbol")["quantity"].to_dict()


# ----------------------------------------------- revision F1: auto-record


def test_auto_record_doesnt_book_from_a_balance_set_after_the_trading_day_opened(monkeypatch):
    """The reviewer's case: both legs traded on Tuesday, then the cash your
    brokerage shows ($1,000) typed in the header. That balance may already
    include the fills, so auto-record booking them by their net would count
    them twice. The page said "Auto-record will book these" right beside
    "it may already include these fills"; now it says auto-record won't book
    them, and the run holds new orders instead of booking them."""
    svc, client, rec = _monday_alert(monkeypatch)
    rec["t"] = et("2026-11-10 15:00")                   # traded; then the header
    _save_cash(client, 1000.0)
    alert = _form(client)["alert"]
    assert (alert["cash_set_after"], alert["auto_record"], alert["auto_record_held"]) == (
        True, False, True)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._CASH_SET_SINCE
    assert (svc.ledger.cash, _positions(svc)) == (1000.0, {"TLT": 20.0})   # nothing booked
    svc.ledger.close()


def test_recording_with_your_brokerage_cash_before_the_run_settles_it(monkeypatch):
    """...and what the page asks for settles it: the fills recorded with the
    cash your brokerage shows, the run stands down for them."""
    svc, client, rec = _monday_alert(monkeypatch)
    rec["t"] = et("2026-11-10 15:00")
    _save_cash(client, 1000.0)
    assert _submit(client, _form(client), FILLS, cash=1000.0).status_code == 200
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert (svc.ledger.cash, _positions(svc)) == (1000.0, AFTER)
    svc.ledger.close()


@pytest.mark.parametrize("how", ["typed in the header", "a sync with cash"])
def test_a_balance_set_before_the_trading_day_opened_is_still_booked_from(monkeypatch, how):
    """Nothing changes for a balance set that evening, before the trades
    could be made (a deposit typed in, or a sync as a check): auto-record
    books the alert by its net from it, and the page says it will."""
    svc, client, rec = _monday_alert(monkeypatch)
    rec["t"] = et("2026-11-09 20:00")
    if how == "typed in the header":
        _save_cash(client, 800.0)
    else:
        svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-09", cash=800.0,
                                  at=et("2026-11-09 20:00"))
    alert = _form(client)["alert"]
    assert (alert["cash_set_after"], alert["auto_record"], alert["auto_record_held"]) == (
        False, True, False)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["count"] == 2
    assert svc.ledger.cash == pytest.approx(800.0)                       # +1,200 - 1,200
    svc.ledger.close()


def test_a_sync_during_the_trading_day_that_moved_no_shares_holds_too(monkeypatch):
    """A sync with cash made while the trades could be made, adjusting no
    share count: the dialog shows the ledger's share counts to start from,
    so its cash may include trades its counts don't show. It holds, as a
    balance typed in then does (one made after the close still settles the
    alert: the sync replaced them)."""
    svc, client, _rec = _monday_alert(monkeypatch)
    assert svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-10", cash=1000.0,
                                     at=et("2026-11-10 11:00")) == []
    assert _form(client)["alert"]["auto_record_held"] is True
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._CASH_SET_SINCE
    svc.ledger.close()


@pytest.mark.parametrize("armed_by", ["this version", "older code"])
def test_a_balance_older_code_set_after_the_alert(monkeypatch, armed_by):
    """Upgrade in between: your cash set after the alert by a version that
    didn't note when (its stamp, if any, is another set's). It may have been
    after the trades, so the batch, armed with its cash revision, holds. One
    older code armed (no revision), with no time noted either, is booked
    from, as that code did."""
    import app.state as state_mod
    svc, _client, _rec = _monday_alert(monkeypatch)
    if armed_by == "older code":
        st = load_state()
        st["pending_fills"].pop("cash_version")
        state_mod.save_state(st)
    svc.ledger.set_cash(1000.0)
    svc.ledger.set_setting("cash_set_at", "")             # older code noted no time
    assert svc.ledger.cash_set_at() is None
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == (
        "awaiting_reconciliation" if armed_by == "this version" else "processed")
    svc.ledger.close()


# ------------------------------------------------- revision F4: the form


def test_a_sync_on_the_alerts_evening_still_takes_the_fills_net(monkeypatch):
    """The reviewer's case: a sync with cash that evening, as a check (share
    counts unchanged). It can't include fills made the next day, and
    auto-record books by their net after the very same sync. The page said
    "it may already include these fills" and refused the net; "shares only"
    then left the cash $500 short. Now the net is recorded from it."""
    svc, client, _rec = _monday_alert(monkeypatch, auto=False)
    svc.ledger.sync_positions({"TLT": 20}, {"TLT": 80.0}, "2026-11-09", cash=500.0,
                              at=et("2026-11-09 18:00"))
    form = _form(client)
    assert form["alert"]["cash_set_after"] is False
    res = _submit(client, form, FILLS)
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (200, 1000.0, AFTER), res.text
    svc.ledger.close()


def test_a_balance_typed_during_the_trading_day_still_takes_your_brokerage_cash(monkeypatch):
    """...while one set after the trading day opened still asks for the cash
    your brokerage shows now, or records the shares only: it may include
    them."""
    svc, client, rec = _monday_alert(monkeypatch, auto=False)
    rec["t"] = et("2026-11-10 09:30")                    # the open
    _save_cash(client, 1000.0)
    form = _form(client)
    assert form["alert"]["cash_set_after"] is True
    res = _submit(client, form, FILLS)
    assert (res.status_code, svc.ledger.cash) == (409, 1000.0), res.text
    assert "set after this alert's trading day opened" in res.json()["detail"]
    res = _submit(client, _form(client), FILLS, cash=1000.0)
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (200, 1000.0, AFTER), res.text
    svc.ledger.close()


# ------------------------------------- revision F2: a form left open


def _then_the_next_alert(svc):
    """The next Monday's run, nothing recorded for the last: a new alert,
    the cash not written."""
    before = (svc.ledger.cash_version(), svc.ledger.cash)
    svc.pos = 10
    jobs.run_daily(svc, now=et("2026-11-16 16:40"))
    assert load_state()["last_alert"]["report"]["session"] == "2026-11-16"
    assert (svc.ledger.cash_version(), svc.ledger.cash) == before


def test_a_form_left_open_across_the_next_alert_records_its_fills_by_net(monkeypatch):
    """The reviewer's case: the page loaded with Monday's alert and its
    fills edited; a run emits the next alert, the cash untouched; then
    Record. The state no longer holds Monday's alert, so its cash revision
    was unknown: refused, "your cash was changed since this page loaded"
    (it wasn't). The page sends the revision of the alert it shows, so the
    fills are recorded by their net, as 3fb74c6 did."""
    svc, client, _rec = _monday_alert(monkeypatch, auto=False, sessions=12)
    form = _form(client)
    assert form["alert"]["cash_version"] == svc.ledger.cash_version()
    _then_the_next_alert(svc)
    res = _submit(client, form, FILLS)
    assert (res.status_code, svc.ledger.cash, _positions(svc)) == (200, 1000.0, AFTER), res.text
    assert svc.ledger.get_setting(jobs.recorded_key("2026-11-09"))
    svc.ledger.close()


def test_without_its_revision_a_replaced_alert_still_takes_your_brokerage_cash(monkeypatch):
    """...and from a page that doesn't send it (an earlier version's), the
    revision is still unknown: your cash may have been set after the alert,
    so the net is refused, and says why — as it is (check of 9f1861d,
    cash-time-2): this set was noted, a week after the alert's trading day
    opened. The refusal said the app had no record of which came first, as
    an earlier version saved the alert or set your cash: neither was so."""
    from app import main
    svc, client, rec = _monday_alert(monkeypatch, auto=False, sessions=12)
    form = _form(client)
    form["alert"].pop("cash_version")
    _then_the_next_alert(svc)
    rec["t"] = et("2026-11-16 17:00")
    svc.ledger.set_cash(500.0)                           # after its trading day opened
    form["cash_version"] = svc.ledger.cash_version()
    res = _submit(client, form, FILLS)
    assert (res.status_code, svc.ledger.cash) == (409, 500.0), res.text
    assert res.json()["detail"] == main._CASH_SET_AFTER
    svc.ledger.close()


# ---------------------------------- revision F3: a record with your cash


def _marker(svc, alert="2026-11-09"):
    return json.loads(svc.ledger.get_setting(jobs.recorded_key(alert)))


def test_a_record_with_your_brokerage_cash_after_a_portfolio_fill_settles_the_alert(monkeypatch):
    """The reviewer's case: a fill entered on the Portfolio page (it moves
    no cash), your cash typed in the header, then "Record 2 with this cash"
    at $930. That balance holds everything before it, the Portfolio-page
    fill included. The run held anyway, saying "the ledger was changed
    otherwise too ..., so the cash may be off", and asked for the cash a
    second time. Now the alert's marker says the record set your cash, and
    the run stands down for it."""
    svc, client, rec = _monday_alert(monkeypatch)
    rec["t"] = et("2026-11-10 15:00")
    svc.ledger.record_trade("SPY", "buy", 0.1, 700.0, "2026-11-10")      # the Portfolio page
    _save_cash(client, 930.0)
    form = _form(client)
    assert form["alert"]["cash_set_after"] is True
    assert _submit(client, form, FILLS, cash=930.0).status_code == 200
    assert _marker(svc)["cash"] is True
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert svc.ledger.cash == 930.0
    svc.ledger.close()


def test_a_record_with_your_brokerage_cash_vouches_for_older_codes_records(monkeypatch):
    """...and for a sale the version before this one recorded (its marker a
    bare date: it says neither what else changed the ledger nor what cash it
    left). The buy recorded with the cash your brokerage shows settles the
    alert; the run said "recorded partly by an earlier version ..., so the
    cash may be off"."""
    svc, _client, _rec = _monday_alert(monkeypatch)
    key = jobs.recorded_key("2026-11-09")
    svc.ledger.record_trades([("TLT", "sell", 15, 80.0, "2026-11-10")], source="suggestion",
                             cash_delta=1200.0, settings={key: "2026-11-10"})
    jobs.record_as_executed(svc.ledger, [("SPY", "buy", 1, 700.0, "2026-11-10")],
                            alert="2026-11-09", cash=1000.0)
    assert (_marker(svc)["gap"], _marker(svc)["cash"]) == (False, True)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    svc.ledger.close()


def test_whatever_changes_the_ledger_after_that_record_still_holds(monkeypatch):
    """What a record with your brokerage's cash vouches for ends with it: a
    fill entered on the Portfolio page after it moved no cash, so the run
    still holds, saying so."""
    svc, client, rec = _monday_alert(monkeypatch)
    rec["t"] = et("2026-11-10 15:00")
    _save_cash(client, 1000.0)
    assert _submit(client, _form(client), FILLS, cash=1000.0).status_code == 200
    svc.ledger.record_trade("AAPL", "buy", 1, 200.0, "2026-11-10")      # after it
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._RECORDED_AMID
    svc.ledger.close()


# ------------------------------------------------------------ the ledger


def test_each_set_of_the_cash_notes_when_it_was_made():
    """Ledger.cash_set_at: when your brokerage's cash was last set, by any
    of the four (an edit, a hold settled, fills recorded with it, a sync
    with cash, which takes the snapshot's own time). It's unknown if older
    code set it last (no stamp for that set). A move that would add fills'
    net is refused (CashReconciled) if the cash was set after the revision
    given, unless the set came before those fills could be made
    (``fills_from``)."""
    from core.portfolio import Ledger
    from core.portfolio.ledger import CashReconciled
    t = {"now": et("2026-11-09 09:00")}
    ledger = Ledger(":memory:")
    ledger.clock = lambda: t["now"]
    assert ledger.cash_set_at() is None                               # never set
    ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")
    ledger.set_cash(500.0)
    assert ledger.cash_set_at() == et("2026-11-09 09:00")
    t["now"] = et("2026-11-10 15:00")
    ledger.record_trades([("TLT", "sell", 1, 80.0, "2026-11-10")], cash=600.0)
    assert ledger.cash_set_at() == et("2026-11-10 15:00")
    ledger.record_trades([("TLT", "sell", 1, 80.0, "2026-11-10")], cash_delta=80.0)
    assert ledger.cash_set_at() == et("2026-11-10 15:00")             # a move isn't a set
    ledger.sync_positions({"TLT": 18}, {}, "2026-11-10", cash=680.0, at=et("2026-11-10 18:00"))
    assert ledger.cash_set_at() == et("2026-11-10 18:00")
    opens = et("2026-11-11 09:30")
    version = ledger.cash_version()
    ledger.set_cash(680.0)                                            # still 11-10 15:00
    ledger.record_trades([("TLT", "sell", 1, 80.0, "2026-11-11")], cash_delta=80.0,
                         cash_not_set_since=version, fills_from=opens)
    t["now"] = opens
    ledger.set_cash(760.0)
    with pytest.raises(CashReconciled):
        ledger.record_trades([("TLT", "sell", 1, 80.0, "2026-11-11")], cash_delta=80.0,
                             cash_not_set_since=version, fills_from=opens)
    ledger._conn.execute("UPDATE settings SET value = '99' WHERE key = 'cash_set_version'")
    ledger._conn.commit()                                             # older code's set
    assert ledger.cash_set_at() is None
    ledger.close()


# ------------------------------------------------ the check of 9f1861d


def _set_by_an_earlier_version(svc, rec, when, cash):
    """Your cash set at ``when`` by a version that counted the set but noted
    no time for it (1379039 to 1e1362b), the upgrade after."""
    rec["t"] = et(when)
    svc.ledger.set_cash(cash)
    svc.ledger.set_setting("cash_set_at", "")
    assert svc.ledger.cash_set_at() is None


def test_a_set_an_earlier_version_made_after_the_alert_is_said_to_be_of_unknown_time(
        monkeypatch):
    """Check of 9f1861d (cash-time-1): your cash typed on the alert's
    evening ($800, a deposit) by the version before the upgrade, which
    noted no time. The batch, armed with its revision, holds, as it should
    — nothing says the set came before the trades — but the page, the hold
    and the refusal all said as fact that your cash was set after its
    trading day opened. They say what is known: an earlier version set it
    after the alert, and didn't note when."""
    from app import main
    svc, client, rec = _monday_alert(monkeypatch)
    _set_by_an_earlier_version(svc, rec, "2026-11-09 18:00", 800.0)
    rec["t"] = et("2026-11-10 08:00")
    alert = _form(client)["alert"]
    assert (alert["auto_record_held"], alert["cash_set_after"], alert["cash_set_unknown"]) == (
        True, True, True)
    res = _submit(client, _form(client), FILLS)
    assert (res.status_code, res.json()["detail"]) == (409, main._CASH_MAYBE_SET_AFTER)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._CASH_MAYBE_SET_SINCE
    assert (svc.ledger.cash, _positions(svc)) == (800.0, {"TLT": 20.0})
    svc.ledger.close()


def test_a_set_noted_after_the_open_is_said_so_for_an_alert_older_code_saved(monkeypatch):
    """...(cash-time-2, page F4): an alert older code saved (no revision
    kept) and your cash set, and noted, after its trading day opened. The
    page said an earlier version saved the alert and didn't note when your
    cash was set — it was noted — and the refusal that the app had no
    record of which came first. Both say it was set after the open."""
    import app.state as state_mod
    from app import main
    svc, client, rec = _monday_alert(monkeypatch, auto=False)
    st = load_state()
    st["last_alert"].pop("cash_version")                 # as older code saved it
    st.get("pending_fills", {}).pop("cash_version", None)
    state_mod.save_state(st)
    rec["t"] = et("2026-11-10 15:00")
    _save_cash(client, 1000.0)
    alert = _form(client)["alert"]
    assert (alert["cash_version"], alert["cash_set_after"], alert["cash_set_unknown"]) == (
        jobs.UNKNOWN_CASH_VERSION, True, False)
    res = _submit(client, _form(client), FILLS)
    assert (res.status_code, res.json()["detail"]) == (409, main._CASH_SET_AFTER)
    svc.ledger.close()


@pytest.mark.parametrize("cash", [1000.0, 500.0], ids=["a new balance", "the same typed again"])
@pytest.mark.parametrize("armed_by", ["this version", "older code"])
def test_a_set_that_lands_while_auto_record_plans_holds_the_batch(monkeypatch, armed_by, cash):
    """Check of 9f1861d (cash-time-3): your brokerage's cash typed in while
    the run's auto-record planned its booking — after it read the cash set,
    before its transaction. That transaction re-checked the cash, not the
    set: a new balance made it re-plan and book from it, the same one let
    it commit — the fills' net added to a balance that may include them,
    the rule the run had just applied left unapplied. Set after their
    trading day opened, it holds the batch, as one set before the run
    does — for a batch older code armed too."""
    import app.state as state_mod
    svc, _client, rec = _monday_alert(monkeypatch)
    if armed_by == "older code":
        st = load_state()
        st["pending_fills"].pop("cash_version")
        state_mod.save_state(st)
    real, landed = jobs.fund_buys, []

    def planning(*args, **kw):
        if not landed:
            landed.append(True)
            rec["t"] = et("2026-11-10 16:40")
            svc.ledger.set_cash(cash)
        return real(*args, **kw)
    monkeypatch.setattr(jobs, "fund_buys", planning)
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert landed and res["status"] == "awaiting_reconciliation"
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._CASH_SET_SINCE
    assert (svc.ledger.cash, _positions(svc)) == (cash, {"TLT": 20.0})
    svc.ledger.close()


@pytest.mark.parametrize("orders", ["the same orders", "other orders"])
def test_a_recompute_keeps_the_revision_its_alert_was_first_computed_at(monkeypatch, orders):
    """Check of 9f1861d (page F5, pre-existing): with alerts paused, Monday's
    alert isn't emailed, and Recompute signal now replaces it for the same
    session — saved at the cash revision of the recompute. Your brokerage's
    $1,000, typed in after you traded at Tuesday's open, was then older
    than the alert: the page pre-selected its orders to record by their net,
    and recording them added that net to a balance that already held it
    ($1,500). A recompute keeps the revision the session's alert was first
    computed at, so that balance still counts as set after it: its fills
    are recorded with the cash your brokerage shows, or as shares only."""
    from test_jobs import _optimizer_finds

    from app import main
    rec = {"t": et("2026-11-09 09:00")}
    svc = _real_ledger_services(auto=False, clock=lambda: rec["t"])
    svc.ledger.set_setting("email_enabled", "0")             # alerts paused
    rec["t"] = et("2026-11-09 16:40")
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
    client = _client(monkeypatch, svc)
    first = _form(client)["alert"]
    assert (first["email"], first["cash_set_after"]) == (None, False)
    rec["t"] = et("2026-11-10 10:00")
    _save_cash(client, 1000.0)                    # your brokerage's: the fills in it
    assert _form(client)["alert"]["cash_set_after"] is True
    if orders == "other orders":
        _optimizer_finds(svc, 1.5)
    rec["t"] = et("2026-11-10 10:30")
    res = jobs.run_daily(svc, force=True, now=et("2026-11-10 10:30"))
    assert (res["status"], res["session"]) == ("processed", "2026-11-09")
    form = _form(client)
    assert (form["alert"]["cash_version"], form["alert"]["cash_set_after"]) == (
        first["cash_version"], True)
    rows = [(t["symbol"], t["side"], t["quantity"], t["price"]) for t in form["alert"]["trades"]]
    res = _submit(client, form, rows)                          # by their net
    assert (res.status_code, svc.ledger.cash) == (409, 1000.0), res.text
    assert res.json()["detail"] == main._CASH_SET_AFTER
    res = _submit(client, _form(client), rows, cash=1000.0)
    assert (res.status_code, svc.ledger.cash) == (200, 1000.0), res.text
    svc.ledger.close()
