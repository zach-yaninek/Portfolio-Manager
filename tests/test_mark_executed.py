"""Mark an order executed from the Execution page.

Each of the last alert's orders can be marked executed on its own row: that
records its fill (Record as executed for that one leg, moving the cash by
it), and the page then shows the order as done. Which of the alert's legs
were recorded is written with the fills, in their transaction
(jobs.legs_key), and /api/signals/latest hands them to the page beside the
orders (alert.executed).
"""

import pytest
from test_jobs import (  # noqa: F401  (outbox: the fixture, used below)
    _client,
    _real_ledger_services,
    _record_from_the_page,
    et,
    outbox,
)

import app.state as state_mod
from app import jobs
from app.state import load_state

# every test with the state file and the outbox of its own (test_jobs.outbox)
pytestmark = pytest.mark.usefixtures("outbox")

SALE = {"symbol": "TLT", "side": "sell", "quantity": 15.0, "price": 80.0,
        "at": "2026-11-10"}
BUY = {"symbol": "SPY", "side": "buy", "quantity": 1.7, "price": 700.0, "at": "2026-11-10"}


def _mondays_alert(monkeypatch, auto=False):
    """Monday's alert (sell TLT $1,200, buy SPY $1,200), emailed; the page's API."""
    svc = _real_ledger_services(auto=auto)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    return svc, _client(monkeypatch, svc)


def _executed(client):
    return client.get("/api/signals/latest").json()["alert"]["executed"]


def test_orders_marked_one_at_a_time_show_as_executed(monkeypatch):
    svc, client = _mondays_alert(monkeypatch)
    assert _executed(client) == []
    assert _record_from_the_page(client, [("TLT", "sell", 15, 80.0)]).status_code == 200
    assert _executed(client) == [SALE]
    assert _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)]).status_code == 200
    assert _executed(client) == [SALE, BUY]
    # each moved the cash by its fill: $500 + $1,200 - $1,190
    assert svc.ledger.cash == pytest.approx(510.0)
    svc.ledger.close()


def test_marked_in_one_go_they_are_all_executed(monkeypatch):
    svc, client = _mondays_alert(monkeypatch)
    res = _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0), ("TLT", "sell", 15, 80.0)])
    assert res.status_code == 200
    assert _executed(client) == [SALE, BUY]           # booked sells first
    svc.ledger.close()


def test_a_refused_record_marks_nothing(monkeypatch):
    """All or nothing: an oversell books no fill, so no order reads executed."""
    svc, client = _mondays_alert(monkeypatch)
    res = _record_from_the_page(client, [("TLT", "sell", 15, 80.0), ("IEF", "sell", 5, 95.0)])
    assert res.status_code == 422
    assert _executed(client) == []
    assert svc.ledger.get_setting(jobs.legs_key("2026-11-09")) is None
    svc.ledger.close()


def test_a_stale_page_marks_nothing(monkeypatch):
    """The page's ledger version is checked first: a double click records
    the order once, and lists it once."""
    svc, client = _mondays_alert(monkeypatch)
    page = client.get("/api/signals/latest").json()
    body = {"trades": [{"symbol": "TLT", "side": "sell", "quantity": 15, "price": 80.0}],
            "executed_at": "2026-11-10", "expected_version": page["ledger_version"],
            "expected_cash_version": page["cash_version"], "alert_session": "2026-11-09"}
    assert client.post("/api/trades/executed", json=body).status_code == 200
    assert client.post("/api/trades/executed", json=body).status_code == 409
    assert _executed(client) == [SALE]
    svc.ledger.close()


def test_fills_entered_without_the_alert_mark_none_of_its_orders(monkeypatch):
    """A fill entered on the Portfolio page, or recorded for no alert, isn't
    one of the alert's orders marked executed."""
    svc, client = _mondays_alert(monkeypatch)
    client.post("/api/trades", json={"symbol": "TLT", "side": "sell", "quantity": 15,
                                     "price": 80.0, "executed_at": "2026-11-10"})
    client.post("/api/trades/executed", json={
        "trades": [{"symbol": "SPY", "side": "buy", "quantity": 1.7, "price": 700.0}],
        "executed_at": "2026-11-10"})
    alert = client.get("/api/signals/latest").json()["alert"]
    assert alert["recorded"] is True and alert["executed"] == []
    svc.ledger.close()


def test_orders_recomputed_since_start_with_none_executed(monkeypatch):
    """A recompute of the same session's orders, computed after a leg was
    recorded, is another set of orders: none of them reads executed."""
    svc, client = _mondays_alert(monkeypatch)
    assert _record_from_the_page(client, [("TLT", "sell", 15, 80.0)]).status_code == 200
    state = load_state()
    state["last_alert"]["ledger_version"] = svc.ledger.trades_version()
    state_mod.save_state(state)
    assert _executed(client) == []
    assert _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)]).status_code == 200
    assert _executed(client) == [BUY]
    svc.ledger.close()


def test_auto_record_leaves_an_alert_with_an_order_marked_executed(monkeypatch):
    """Marking one order executed says the alert's others weren't made (as
    Record as executed always has): auto-record books none of them."""
    svc, client = _mondays_alert(monkeypatch, auto=True)
    assert client.get("/api/signals/latest").json()["alert"]["auto_record"] is True
    assert _record_from_the_page(client, [("TLT", "sell", 15, 80.0)]).status_code == 200
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert load_state()["last_auto_record"]["skipped"] == "fills were recorded by hand"
    assert svc.ledger.position_quantity("SPY") == 0
    svc.ledger.close()


def test_an_unreadable_list_reads_as_none_executed(monkeypatch):
    svc, client = _mondays_alert(monkeypatch)
    svc.ledger.set_setting(jobs.legs_key("2026-11-09"), "not json")
    assert _executed(client) == []
    svc.ledger.set_setting(jobs.legs_key("2026-11-09"), '{"a": 1}')
    assert _executed(client) == []
    svc.ledger.close()


def _otherwise(client):
    return client.get("/api/signals/latest").json()["alert"]["recorded_otherwise"]


def test_fills_recorded_elsewhere_block_marking_orders(monkeypatch):
    """Review: a fill entered on the Portfolio page (or imported, or booked
    by auto-record) after the alert left every Mark executed button one click
    from booking it again. The page is told (recorded_otherwise) and blocks
    the buttons; ticking orders in the form still records them."""
    svc, client = _mondays_alert(monkeypatch)
    assert _otherwise(client) is False
    client.post("/api/trades", json={"symbol": "TLT", "side": "sell", "quantity": 15,
                                     "price": 80.0, "executed_at": "2026-11-10"})
    assert _otherwise(client) is True
    svc.ledger.close()


def test_orders_marked_here_leave_the_others_markable(monkeypatch):
    """Only fills recorded outside the alert's own marks block them: after
    one order is marked, the next can be; a fill entered elsewhere after
    the mark blocks the rest again."""
    svc, client = _mondays_alert(monkeypatch)
    assert _record_from_the_page(client, [("TLT", "sell", 15, 80.0)]).status_code == 200
    assert _otherwise(client) is False
    assert _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)],
                                 cash=510.0).status_code == 200
    assert _otherwise(client) is False
    client.post("/api/trades", json={"symbol": "IEF", "side": "buy", "quantity": 1,
                                     "price": 95.0, "executed_at": "2026-11-10"})
    assert _otherwise(client) is True
    svc.ledger.close()


def test_a_fill_entered_elsewhere_stays_flagged_after_a_record_here(monkeypatch):
    """Review: the flag compared only the ledger's version with the last
    mark's, so a fill entered elsewhere before (or between) the page's own
    records dropped out once the page recorded another order — and its
    button was one click from booking it again. The marks must account for
    every version from the alert's on."""
    svc, client = _mondays_alert(monkeypatch)
    client.post("/api/trades", json={"symbol": "SPY", "side": "buy", "quantity": 1.7,
                                     "price": 700.0, "executed_at": "2026-11-10"})
    assert _otherwise(client) is True
    # TLT ticked and recorded with the form: the SPY entry is still outside it
    assert _record_from_the_page(client, [("TLT", "sell", 15, 80.0)]).status_code == 200
    assert _otherwise(client) is True
    svc.ledger.close()


def test_a_fill_entered_between_marks_stays_flagged(monkeypatch):
    svc, client = _mondays_alert(monkeypatch)
    assert _record_from_the_page(client, [("TLT", "sell", 15, 80.0)]).status_code == 200
    client.post("/api/trades", json={"symbol": "IEF", "side": "buy", "quantity": 1,
                                     "price": 95.0, "executed_at": "2026-11-10"})
    assert _record_from_the_page(client, [("SPY", "buy", 1.7, 700.0)]).status_code == 200
    assert _otherwise(client) is True
    svc.ledger.close()
