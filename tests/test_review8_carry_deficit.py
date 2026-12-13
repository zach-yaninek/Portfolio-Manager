"""Review 6210881422, comment 4816961880 (P2): preserve a temporary deficit
across separate fill submissions.

Record as executed takes an alert's legs in one go or leg by leg, in any
order. A shortfall within the alert's rounding allowance (half a cent a share
of its fills recorded so far, at least $1) was dropped by the record that
made it — cash stopped at $0, nothing owed, nothing kept — even when a later
leg of the same alert pays for it. The reviewer's numbers: $99,960 of cash,
the alert's $100,000 buy (10,000 shares at $10.00: a $50 allowance) and its
$1,000 sale. Together they leave $960; the buy recorded first left $0 with its
$40 shortfall discarded, so the sale then left $1,000.

The rounding applies to what the alert's records leave together, not to one
record's part of it: a shortfall within it is kept for the alert's next record
that moves cash. Meanwhile it isn't owed (the header shows $0 cash and nothing
owed, auto-record's check holds nothing, the next orders are sized from $0),
it is no other alert's to pay, and setting the cash (your brokerage's) settles
it like anything owed.
"""

import json

import pytest
from test_jobs import (
    _client,
    _real_ledger_services,
    _record_from_the_page,
    et,
    outbox,  # noqa: F401 — a fixture (emails)
)

from app import jobs
from app.state import load_state

MONDAY, TUESDAY = "2026-11-09", "2026-11-10"     # the alerts; Monday's orders are for Tuesday
BUY = ("SPY", "buy", 10_000, 10.0)                # $100,000 — half a cent a share is $50
SALE = ("TLT", "sell", 12.5, 80.0)                # $1,000
HALF_BUY = ("SPY", "buy", 5_000, 10.0)
HALF_SALE = ("TLT", "sell", 6.25, 80.0)


@pytest.fixture
def emails(request) -> list:
    """The subjects of the emails sent (test_jobs' outbox: the state file
    and lock in tmp_path, SMTP captured)."""
    return request.getfixturevalue("outbox")


def _ledger(cash: float = 99_960.0):
    """A real ledger: 20 TLT, and the cash the reviewer started from."""
    from core.portfolio import Ledger
    ledger = Ledger(":memory:")
    ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")
    ledger.set_cash(cash)
    return ledger


def _record(ledger, rows, alert=MONDAY):
    """Record as executed for ``alert``'s orders, one submission: the fills,
    the cash they moved and the alert's marker (sells first, as the page
    sends them)."""
    rows = sorted(((s, side, q, p, TUESDAY) for s, side, q, p in rows),
                  key=lambda r: r[1] != "sell")
    return jobs.record_as_executed(ledger, rows, alert=alert, cash_delta=sum(
        q * p * (1 if side == "sell" else -1) for _s, side, q, p, _at in rows))


def _emailed(monkeypatch, auto=True, cash=99_960.0):
    """Monday's alert emailed (auto-record armed when on), with the
    reviewer's cash, and the dashboard's API over it."""
    svc = _real_ledger_services(auto=auto)
    svc.ledger.set_cash(cash)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    return svc, _client(monkeypatch, svc)


GOES = {
    "in one go": [[SALE, BUY]],
    "the sale first": [[SALE], [BUY]],
    "the buy first": [[BUY], [SALE]],                                   # the reviewer's
    "the buy in two goes, then the sale": [[HALF_BUY], [HALF_BUY], [SALE]],
    "the buy, then the sale in two goes": [[BUY], [HALF_SALE], [HALF_SALE]],
}


@pytest.mark.parametrize("goes", list(GOES))
def test_an_alerts_legs_leave_the_same_cash_however_they_are_recorded(goes):
    """The reviewer's case at the ledger: $99,960, the alert's $100,000 buy
    and $1,000 sale. One go leaves $960; the buy recorded first dropped its
    $40 shortfall as rounding (within the buy's $50), so the sale then left
    $1,000 — and so did the buy in two goes, or the sale in two after it."""
    ledger = _ledger()
    for rows in GOES[goes]:
        _record(ledger, rows)
    assert (ledger.cash, ledger.cash_owed) == pytest.approx((960.0, 0.0))
    ledger.close()


def test_a_shortfall_owed_then_paid_down_into_the_rounding_is_kept_too():
    """...and one owed first: $99,900 and the $100,000 buy is $100 beyond
    the cash, past the $50 — owed. A $70 sale of the alert's leaves $30,
    within it: that was dropped too, so the alert's last sale ($1,000) left
    $1,000, not the $970 one go leaves."""
    ledger = _ledger(99_900.0)
    _record(ledger, [BUY])
    assert (ledger.cash, ledger.cash_owed) == pytest.approx((0.0, 100.0))
    _record(ledger, [("TLT", "sell", 0.875, 80.0)])
    assert (ledger.cash, ledger.cash_owed) == pytest.approx((0.0, 0.0))   # within: not owed
    _record(ledger, [SALE])
    assert (ledger.cash, ledger.cash_owed) == pytest.approx((970.0, 0.0))
    ledger.close()


@pytest.mark.parametrize("goes", ["in one go", "the buy first", "the sale first"])
def test_recorded_from_the_execution_page_the_buy_first_leaves_what_one_go_does(
        emails, monkeypatch, goes):
    """The same through Record as executed, with Monday's alert's orders as
    the Execution page sends them (against the version it loaded, for that
    alert). In between, the buy alone leaves the cash at $0 with nothing owed
    — within the alert's rounding, the header shows no debt — and its sale
    then leaves $960, as one go does, not $1,000."""
    svc, client = _emailed(monkeypatch)
    for n, rows in enumerate(GOES[goes], start=1):
        res = _record_from_the_page(client, rows)
        assert res.status_code == 200
        if rows == [BUY] and n < len(GOES[goes]):           # in between
            assert res.json() == {"recorded": 1, "cash": 0.0, "cash_owed": 0.0}
            header = client.get("/api/settings").json()
            assert (header["cash"], header["cash_owed"]) == (0.0, 0.0)
    assert res.json()["cash"] == pytest.approx(960.0) and res.json()["cash_owed"] == 0.0
    header = client.get("/api/settings").json()
    assert header["cash"] == pytest.approx(960.0) and header["cash_owed"] == 0.0
    svc.ledger.close()


def _sizing(svc) -> list:
    """What each run sizes new orders from: the ledger's cash, and what's owed."""
    seen, suggestions = [], svc.suggestions

    def sized(cash=None):
        seen.append((svc.ledger.cash, svc.ledger.cash_owed))
        return suggestions(cash)
    svc.suggestions = sized
    return seen


@pytest.mark.parametrize("auto", [True, False])
def test_a_run_between_the_buy_and_its_sale_holds_nothing_and_the_sale_still_pays_it(
        emails, monkeypatch, auto):
    """The buy recorded on Tuesday, its sale on Wednesday, the daily run in
    between: the shortfall is within the alert's rounding, so the run holds
    nothing (auto-record stands down: the alert's own records), and sizes
    the next orders from $0 cash with nothing owed. The sale recorded after
    it still pays the $40: $960."""
    svc, client = _emailed(monkeypatch, auto=auto)
    assert _record_from_the_page(client, [BUY]).status_code == 200
    sized = _sizing(svc)
    sent = len(emails)
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert not any(s.startswith("[PFM] Action needed") for s in emails[sent:])
    if auto:
        assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert sized == [(0.0, 0.0)]
    assert client.get("/api/signals/latest").json()["alert"]["session"] == MONDAY
    res = _record_from_the_page(client, [SALE])
    assert res.status_code == 200
    assert res.json()["cash"] == pytest.approx(960.0) and res.json()["cash_owed"] == 0.0
    svc.ledger.close()


@pytest.mark.parametrize("goes", ["in one go", "in two records"])
def test_a_later_buy_adds_to_the_shortfall_kept_and_past_rounding_owes_all_of_it(
        emails, monkeypatch, goes):
    """...and a later leg can add to it: the alert's buy recorded as $100,000
    and then $40 more (10,004 shares: a $50.02 allowance) is $80 beyond the
    $99,960 — past rounding, owed, as in one go, and the next run holds new
    orders until the alert is settled. The first record's $40 was dropped,
    so the second's $40 was within rounding too: nothing owed, no hold."""
    svc, client = _emailed(monkeypatch)
    for rows in {"in one go": [[("SPY", "buy", 10_004, 10.0)]],
                 "in two records": [[BUY], [("SPY", "buy", 4, 10.0)]]}[goes]:
        res = _record_from_the_page(client, rows)
        assert res.status_code == 200
    assert res.json()["cash"] == 0.0 and res.json()["cash_owed"] == pytest.approx(80.0)
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["status"] == "awaiting_reconciliation" and res["alerts"] == [MONDAY]
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert hold["reason"] == jobs._recorded_short(80.0)
    svc.ledger.close()


def test_another_alerts_record_between_the_buy_and_its_sale_neither_pays_nor_drops_it():
    """Monday's buy, then a $500 sale for Tuesday's alert, then Monday's
    sale. Tuesday's sale isn't Monday's to pay for ($500), and Monday's
    shortfall is still Monday's: its sale leaves $1,460 — Monday's legs in
    one go and Tuesday's sale, in either order. Dropped, it left $1,500."""
    ledger = _ledger()
    _record(ledger, [BUY])
    _record(ledger, [HALF_SALE], alert=TUESDAY)
    assert (ledger.cash, ledger.cash_owed) == pytest.approx((500.0, 0.0))
    _record(ledger, [SALE])
    assert (ledger.cash, ledger.cash_owed) == pytest.approx((1_460.0, 0.0))
    ledger.close()


def test_a_shortfall_left_within_rounding_isnt_the_next_alerts_to_pay():
    """(Pinned: unchanged.) Only Monday's buy was made: what its record left
    within its rounding stays rounding for every other alert. Tuesday's
    $1,000 sale leaves $1,000, not $960 — rounding is each alert's own, as
    before; nothing carries to the next alert."""
    ledger = _ledger()
    _record(ledger, [BUY])
    _record(ledger, [SALE], alert=TUESDAY)
    assert (ledger.cash, ledger.cash_owed) == pytest.approx((1_000.0, 0.0))
    ledger.close()


@pytest.mark.parametrize("how", ["typed in the header", "a sync with cash"])
def test_your_brokerage_cash_settles_a_shortfall_kept_for_the_alert(emails, monkeypatch, how):
    """The cash your brokerage shows, entered after the buy — typed in the
    header, or a sync with cash — settles anything owed, and the shortfall
    kept for the alert with it. That balance was set after the alert, so it
    may already include the sale (comment 4816961878, integrated with this
    one): the sale isn't added to it by its net — that record is refused —
    but recorded with the cash your brokerage shows now. Typed in the
    header, it's another amount than the header shows ($25): the header
    doesn't save the amount it shows again unless something is owed, and a
    shortfall kept within rounding isn't (check of 1379039, closes-docs F3:
    the same amount typed again sends nothing)."""
    svc, client = _emailed(monkeypatch)
    assert _record_from_the_page(client, [BUY]).status_code == 200
    assert svc.ledger.carried_shortfall(MONDAY) == pytest.approx(40.0)
    if how == "typed in the header":
        assert client.put("/api/settings", json={"cash": 25.0}).status_code == 200
    else:
        svc.ledger.sync_positions({"TLT": 20, "SPY": 10_000}, {"TLT": 80.0, "SPY": 10.0},
                                  TUESDAY, cash=25.0)
    assert (svc.ledger.cash, svc.ledger.cash_owed, svc.ledger.carried_shortfall(MONDAY)) == (
        25.0, 0.0, 0.0)
    res = _record_from_the_page(client, [SALE])
    assert res.status_code == 409 and "set after this alert" in res.json()["detail"]
    res = _record_from_the_page(client, [SALE], cash=1_000.0)
    assert res.status_code == 200
    assert res.json()["cash"] == pytest.approx(1_000.0) and res.json()["cash_owed"] == 0.0
    svc.ledger.close()


def test_a_buy_an_earlier_version_recorded_keeps_the_cash_it_left():
    """(Pinned: state from earlier commits.) The buy recorded by the version
    before this one, which dropped its $40 as rounding and kept nothing: its
    sale recorded now adds $1,000 to the $0 that version left — there's
    nothing to carry, and that version's record is taken as it stands."""
    ledger = _ledger()
    version = ledger.trades_version()
    # what 913c8b1's Record as executed wrote for the buy: its fill, the cash
    # moved within the alert's rounding, and the alert's marker
    ledger.record_trades([(*BUY, TUESDAY)], source="suggestion", cash_delta=-100_000.0,
                         expected_version=version, rounding=jobs.FILL_ROUNDING * 10_000,
                         settings={jobs.recorded_key(MONDAY): json.dumps(
                             {"at": TUESDAY, "since": version, "gap": False,
                              "through": version + 1, "shares": 10_000})})
    assert (ledger.cash, ledger.cash_owed) == (0.0, 0.0)
    _record(ledger, [SALE])
    assert (ledger.cash, ledger.cash_owed) == pytest.approx((1_000.0, 0.0))
    ledger.close()
