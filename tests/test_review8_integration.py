"""Review 6210881422: where its six fixes meet.

Each comment's own tests are in tests/test_review8_*.py. These pin what the
fixes share, once integrated:

- one delivery path: a trade alert is checked against the ledger (the
  delivery check, comment 4816961864) and then its deadline on the live job
  clock (comment 4816961869), both immediately before SMTP, first send and
  retry alike; a first send either check stops decided nothing;
- one cash revision (Ledger.cash_version, comment 4816961878): the
  Execution page's form is stale once the cash was written at all, while
  the delivery check, for which an unchanged revision means unchanged
  funding, goes on to the amounts when it moved;
- one net cash (comment 4816961860): orders are sized from the cash less
  what's owed, so that is the funding snapshot an alert carries, and what
  its delivery check reads again — not a shortfall kept within an alert's
  rounding (comment 4816961880): that isn't owed, and nothing is sized for
  it;
- one reading of an alert with no cash revision kept (older code saved it,
  or the state no longer holds it): any balance may have been set after
  it, so its fills are recorded with your brokerage's cash, or as shares
  only — never by their net.
"""

from datetime import datetime

import pytest
import test_review8_cash_owed
from test_jobs import _client, _real_ledger_services, et
from test_review8_cash_owed import _RealSizing, _reviewers_ledger
from test_review8_delivery_check import _page_clock

import app.state as state_mod
from app import jobs, notify
from app.services import Services
from app.state import load_state
from core.calendar import ET

REBALANCE_TUE = "[PFM] Rebalance: 2 trades for Tue Nov 10 · market BULL"

# the cash-owed tests' outbox: the state file and lock in tmp_path, email
# configured, each email's text kept
mails = pytest.fixture(test_review8_cash_owed.mails.__wrapped__)


def _smtp_down_once(monkeypatch) -> list:
    """SMTP fails for the first email, then works: the subjects sent."""
    sent, calls = [], {"n": 0}

    def send(subject, text, html=None, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("smtp down")
        sent.append(subject)
    monkeypatch.setattr(notify, "send_email", send)
    return sent


# ------------------------------------------- the funding snapshot is net cash


@pytest.mark.parametrize("change", ["nothing", "the same $0 typed again"])
def test_an_alert_sized_while_cash_is_owed_carries_the_net_cash_it_was_sized_from(
        mails, monkeypatch, change):
    """The reviewer's ledger (cash-owed): $0 cash, $400 owed. Monday's alert
    is sized from -$400 — a $1,022.22 SPY sale pays what's owed and a
    $622.22 TLT buy — and that is its funding snapshot, with the cash
    revision it was sized at. Queued (SMTP down), its retry goes: unchanged
    (the revision says so), or with what's owed settled by the same $0
    typed again — more to spend than it was sized from, not less."""
    svc, client = _reviewers_ledger(monkeypatch)
    sent = _smtp_down_once(monkeypatch)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["emailed"] is None
    fills = load_state()["pending_email"]["fills"]
    assert fills["cash"] == pytest.approx(-400.0)
    assert fills["cash_version"] == svc.ledger.cash_version()
    _page_clock(monkeypatch, "2026-11-09 16:50")                 # what the page reads
    if change != "nothing":
        assert client.put("/api/settings", json={"cash": 0.0}).status_code == 200
        assert svc.ledger.cash_version() != fills["cash_version"]
        assert jobs._buying_power(svc) == 0.0                   # what's owed is settled
    assert client.get("/api/alerts/status").json()["queued_email"] == "retrying"
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    st = load_state()
    assert sent == [REBALANCE_TUE] and "pending_email" not in st
    assert st["last_alert"]["email"] == "sent"
    svc.ledger.close()


def test_a_shortfall_kept_for_an_alert_is_no_cash_to_size_or_fund():
    """A shortfall within an alert's rounding is kept for its next record
    (carry-deficit), not owed: the cash is $0, and the cash less what's owed
    — what orders are sized from (the real sizing), and what a delivery
    check reads — is $0, not -$40."""
    svc = _RealSizing()
    svc.ledger.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")
    svc.ledger.set_cash(99_960.0)
    jobs.record_as_executed(svc.ledger, [("SPY", "buy", 10_000, 10.0, "2026-11-10")],
                            alert="2026-11-09", cash_delta=-100_000.0)
    assert svc.ledger.carried_shortfall("2026-11-09") == pytest.approx(40.0)
    assert svc.ledger.cash_position() == (0.0, 0.0)
    assert Services.net_cash(svc) == 0.0 and jobs._buying_power(svc) == 0.0
    sugg = svc.suggestions()
    assert (sugg["cash"], sugg["cash_owed"], sugg["funding"]["cash"]) == (0.0, 0.0, 0.0)
    svc.ledger.close()


# ------------------------------------------------- the one cash revision


def test_a_cash_edit_makes_the_form_stale_but_not_the_queued_alert_it_still_funds(
        mails, monkeypatch):
    """Monday's alert queued (SMTP down), the Execution page loaded; then
    the same $500 saved in another tab. The cash revision moved: the form
    filled against the old one records nothing (409), while the retry —
    for which a moved revision only means "look at the amounts" — finds the
    cash its buys were sized from, and goes."""
    svc = _real_ledger_services(auto=True)
    sent = _smtp_down_once(monkeypatch)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    client = _client(monkeypatch, svc)
    form = client.get("/api/signals/latest").json()
    assert client.put("/api/settings", json={"cash": 500.0}).status_code == 200
    res = client.post("/api/trades/executed", json={
        "trades": [{"symbol": "TLT", "side": "sell", "quantity": 15, "price": 80.0}],
        "executed_at": form["alert"]["execution_date"],
        "expected_version": form["ledger_version"],
        "expected_cash_version": form["cash_version"],
        "alert_session": form["alert"]["session"]})
    assert res.status_code == 409 and "cash was changed since" in res.json()["detail"]
    assert svc.ledger.position_quantity("TLT") == 20.0          # nothing was recorded
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    st = load_state()
    assert sent == [REBALANCE_TUE] and st["last_alert"]["email"] == "sent"
    assert st["pending_fills"]["alert_session"] == "2026-11-09"     # armed
    svc.ledger.close()


# ------------------------------------------------------- one delivery path


def test_a_first_send_withdrawn_and_found_past_its_deadline_is_too_late_to_place(
        mails, monkeypatch):
    """Monday's close processed at 15:29 Tuesday (the Mac woke then), its
    window ending at 15:30; while its email renders, a fill is entered and
    two minutes pass. Immediately before SMTP the delivery check withdraws
    it (asked before the deadline, as a retry asks it), and the run decided
    nothing — and since the page gets its orders only as the run ends, past
    their window, they came too late to place as well: nothing pre-selected."""
    svc = _real_ledger_services(auto=True)
    client = _client(monkeypatch, svc)
    wall = {"t": et("2026-11-10 15:29").timestamp()}
    monkeypatch.setattr(jobs, "_wall_seconds", lambda: wall["t"])
    smtp = []
    monkeypatch.setattr(notify, "send_email", lambda subject, text, html=None, **kw:
                        smtp.append(datetime.fromtimestamp(wall["t"], ET)))
    real = jobs.render_email

    def render(report):
        out = real(report)
        assert client.post("/api/trades", json={
            "symbol": "SPY", "side": "buy", "quantity": 0.5, "price": 700.0,
            "executed_at": "2026-11-10"}).status_code == 200
        wall["t"] += 120
        return out
    monkeypatch.setattr(jobs, "render_email", render)
    res = jobs.run_daily(svc, now=et("2026-11-10 15:29"))
    st = load_state()
    assert (res["kind"], res["emailed"], res["withdrawn"]) == ("rebalance", None, "withdrawn")
    assert smtp == [] and "pending_fills" not in st and "pending_email" not in st
    assert st["last_alert"]["email"] == "withdrawn" and st["last_alert"]["late"] is True
    assert st["shown_in_time"] == {"session": "2026-11-09", "orders": [], "checked": True}
    assert st["undecided"] and "last_decision_period" not in st
    assert any(n.startswith("These orders were withdrawn before their email went out")
               for n in st["last_report"]["notes"])
    page = client.get("/api/signals/latest").json()
    assert page["alert"]["late"] is True and page["alert"]["email"] == "withdrawn"
    svc.ledger.close()


def test_a_queued_alert_older_code_saved_without_any_snapshot_is_checked_against_the_cash_now(
        mails, monkeypatch):
    """A trade alert 3fb74c6 (or e59ec07..913c8b1) queued carries its orders
    and ledger version, but neither the cash revision nor the cash they were
    sized from: its buys are checked against the cash now — the cash less
    what's owed — by the rule that sized them (its sells' proceeds count)."""
    svc = _real_ledger_services(auto=True)                       # TLT 20, $500
    sent = _smtp_down_once(monkeypatch)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    st = load_state()
    for key in ("cash", "cash_version"):
        st["pending_email"]["fills"].pop(key)
    st["last_alert"].pop("cash_version")
    state_mod.save_state(st)
    client = _client(monkeypatch, svc)
    _page_clock(monkeypatch, "2026-11-09 16:50")                 # what the page reads
    assert client.put("/api/settings", json={"cash": 0.0}).status_code == 200
    # sell TLT $1,200 and buy SPY $1,200: the sale still funds the buy from $0
    assert client.get("/api/alerts/status").json()["queued_email"] == "retrying"
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    assert sent == [REBALANCE_TUE] and load_state()["last_alert"]["email"] == "sent"
    svc.ledger.close()


# ------------------------------------- the cash revision an alert was computed at


def test_an_alerts_cash_revision_is_the_one_its_run_saved_else_before_any():
    """The cash revision an alert's orders were computed at, as the state
    keeps it — the last alert's, else its armed batch's. For one older code
    saved (none kept: it counted no set of the cash) or one the state no
    longer holds, it is before any revision: any balance may have been set
    after it — the conservative reading, as a cash booking is at stake."""
    alert = {"report": {"session": "2026-11-09"}, "cash_version": 3}
    batch = {"alert_session": "2026-11-09", "cash_version": 3}
    assert jobs.alert_cash_version({"last_alert": alert}, "2026-11-09") == 3
    assert jobs.alert_cash_version({"queued_fills": [batch]}, "2026-11-09") == 3
    assert jobs.alert_cash_version({"pending_fills": {**batch, "cash_version": 0}},
                                   "2026-11-09") == 0
    older = {"last_alert": {"report": {"session": "2026-11-09"}},
             "pending_fills": {"alert_session": "2026-11-09"}}
    for state, alert_session in ((older, "2026-11-09"), ({"last_alert": alert}, "2026-11-02"),
                                 ({}, "2026-11-09")):
        assert jobs.alert_cash_version(state, alert_session) == jobs.UNKNOWN_CASH_VERSION < 0


def test_an_alert_this_version_saved_says_your_cash_was_set_after_it(mails, monkeypatch):
    """One this version saved knows: its fills move the cash by their net
    until your brokerage's cash is set; once it is, the page and the refusal
    say it was set after the alert — not that it may have been."""
    svc = _real_ledger_services(auto=True)                       # TLT 20, $500
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    client = _client(monkeypatch, svc)
    _page_clock(monkeypatch, "2026-11-10 10:00")
    form = client.get("/api/signals/latest").json()
    assert (form["alert"]["cash_set_after"], form["alert"]["cash_set_unknown"]) == (False, False)
    assert client.put("/api/settings", json={"cash": 1000.0}).status_code == 200
    form = client.get("/api/signals/latest").json()
    assert (form["alert"]["cash_set_after"], form["alert"]["cash_set_unknown"]) == (True, False)
    res = client.post("/api/trades/executed", json={
        "trades": [{"symbol": "TLT", "side": "sell", "quantity": 15, "price": 80.0}],
        "executed_at": form["alert"]["execution_date"],
        "expected_version": form["ledger_version"],
        "expected_cash_version": form["cash_version"],
        "alert_session": form["alert"]["session"]})
    detail = res.json()["detail"]
    assert res.status_code == 409 and "your cash was set after this alert" in detail
    assert "may have been" not in detail and svc.ledger.cash == 1000.0
    svc.ledger.close()


def test_fills_for_an_alert_the_state_no_longer_holds_take_your_brokerage_cash(
        mails, monkeypatch):
    """Fills recorded for an alert the state no longer holds (an older page,
    the API): nothing says when its orders were computed relative to your
    cash, so they never move it by their net — your brokerage's cash now,
    saved with them, or shares only — even on a ledger whose cash was never
    set since revisions are counted."""
    svc = _real_ledger_services(auto=True)                       # TLT 20, $500
    svc.ledger._conn.execute("DELETE FROM settings WHERE key IN"
                             " ('cash_version', 'cash_set_version')")
    svc.ledger._conn.commit()
    assert svc.ledger.cash_set_version() == 0
    client = _client(monkeypatch, svc)
    body = {"trades": [{"symbol": "TLT", "side": "sell", "quantity": 15, "price": 80.0}],
            "executed_at": "2026-11-03", "alert_session": "2026-11-02"}
    res = client.post("/api/trades/executed", json=body)
    assert res.status_code == 409 and "may have been set after this alert" in res.json()["detail"]
    assert (svc.ledger.cash, svc.ledger.position_quantity("TLT")) == (500.0, 20.0)
    res = client.post("/api/trades/executed", json={**body, "cash": 1700.0})
    assert res.status_code == 200, res.text
    assert (svc.ledger.cash, svc.ledger.position_quantity("TLT")) == (1700.0, 5.0)
    svc.ledger.close()
