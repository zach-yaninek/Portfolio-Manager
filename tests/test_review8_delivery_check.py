"""Review 6210881422, comment 4816961864 (P1): check holdings and buying
power before both first delivery and retry.

The withdrawal check ran only on retries, and only for trades. Fills
committed after the report was built but before SMTP still went out with
the first send, arming auto-record; and a retry went out after a cash-only
change left its buys unfunded ($500 cash -> $0 under a $500 buy: current
sizing says hold). One delivery check, immediately before SMTP, first send
and retry alike, against the alert's holdings snapshot (its ledger version,
its Record-as-executed marker) and its funding snapshot (the cash its
orders were sized from).

Runs against FakeServices over a real ledger (tests/test_jobs.py helpers),
SMTP mocked by the ``outbox`` fixture.
"""

import pytest
from fakes import TRADES, FakeServices
from test_jobs import REBALANCE_TUE, _client, _failing_then, _pfm, _real_ledger_services, et

import app.state as state_mod
from app import jobs, notify
from app.state import load_state


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    """test_jobs' own: the state file and lock in tmp_path, email captured."""
    monkeypatch.setattr(state_mod, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(state_mod, "LOCK_PATH", tmp_path / ".lock")
    sent = []
    monkeypatch.setattr(notify, "configured", lambda: True)
    monkeypatch.setattr(notify, "send_email",
                        lambda subject, text, html=None, **kw: sent.append(subject))
    return sent

MONDAY = "2026-11-09 16:40"          # Monday's close processed; orders for Tue Nov 10
BUY_TUE = "[PFM] Rebalance: 1 trade for Tue Nov 10 · market BULL"
REBALANCE_WED = "[PFM] Rebalance: 2 trades for Wed Nov 11 · market BULL"
CHECK_IN = "[PFM] Check-in: no trades needed · market BULL"
BOTH_LEGS = [{"symbol": "TLT", "side": "sell", "quantity": 15, "price": 80.0},
             {"symbol": "SPY", "side": "buy", "quantity": 1.7, "price": 700.0}]


def _sized_from_the_cash(svc):
    """The optimizer wants SPY with all the cash, and has nothing to sell: a
    buy of the cash the ledger has (fundable by construction, as
    Services.suggestions sizes it), or a hold with none."""
    def suggestions(cash=None):
        cash = svc.cash() if cash is None else cash
        out = FakeServices.suggestions(svc, cash)
        buy = dict(TRADES[1], dollars=round(cash, 2), quantity=round(cash / 700.0, 6),
                   price=700.0, actionable=cash >= 1.0)
        out.update(action="rebalance" if cash >= 1.0 else "hold", cash=cash,
                   capital=cash + 1600.0, trades=[buy] if cash >= 1.0 else [])
        return out
    svc.suggestions = suggestions


def _while_its_email_is_rendered(monkeypatch, change):
    """``change()`` lands after the report is built, before SMTP: as the
    run renders its email (the first run's only)."""
    real, pending = jobs.render_email, [change]

    def render(report):
        out = real(report)
        while pending:
            pending.pop()()
        return out
    monkeypatch.setattr(jobs, "render_email", render)


def _ok(res):
    assert res.status_code == 200, res.text


def _alert_email(client):
    page = client.get("/api/signals/latest").json()
    return page["email"], page["alert"]["email"]


def _page_clock(monkeypatch, when):
    """What time the page and the status read (jobs._now): ``when``."""
    real_now = jobs._now
    monkeypatch.setattr(jobs, "_now", lambda now=None: real_now(now or et(when)))


# --------------------------------------------------------------- first send


@pytest.mark.parametrize("how", ["recorded as executed", "entered on the Portfolio page"])
def test_fills_committed_after_the_build_withdraw_the_first_send(outbox, monkeypatch, capsys,
                                                                how):
    """The reviewer's: both of Monday's fills committed after the report
    was built but before SMTP; the first send still emailed the same orders
    and armed auto-record. Checked immediately before SMTP, as a retry is,
    it is withdrawn: unsent, unarmed, and the page and `pfm status` say so.
    Its orders never reached you, nor the page, before then: like orders
    built too late, they decided nothing, so the next close decides again
    (and its email goes)."""
    svc = _real_ledger_services(auto=True)
    client = _client(monkeypatch, svc)

    def commit_both_fills():
        if how == "recorded as executed":
            # with the cash your brokerage shows ($500, the sale's $1,200 in,
            # the buy's $1,190 out): the state doesn't hold this alert yet —
            # its run saves it as it ends — so its fills don't move the cash
            # by their net (alert_cash_version: comment 4816961878)
            _ok(client.post("/api/trades/executed", json={
                "trades": BOTH_LEGS, "executed_at": "2026-11-10", "cash": 510.0,
                "alert_session": "2026-11-09"}))
        else:
            for leg in BOTH_LEGS:
                _ok(client.post("/api/trades", json={**leg, "executed_at": "2026-11-10"}))
    _while_its_email_is_rendered(monkeypatch, commit_both_fills)
    _page_clock(monkeypatch, "2026-11-09 16:50")
    res = jobs.run_daily(svc, now=et(MONDAY))
    assert (res["status"], res["kind"], res["emailed"]) == ("processed", "rebalance", None)
    assert res["withdrawn"] == "withdrawn"                      # `pfm daily` says why
    st = load_state()
    assert outbox == []                                         # not emailed...
    assert "pending_fills" not in st and "pending_email" not in st   # ...nor armed or queued
    assert st["last_alert"]["email"] == st["last_report_meta"]["email"] == "withdrawn"
    assert _alert_email(client) == ("withdrawn", "withdrawn")
    assert any("withdrawn before" in n for n in st["last_report"]["notes"])
    assert "undecided" in st and "last_decision_period" not in st      # decided nothing
    out = _pfm(monkeypatch, capsys, svc)("2026-11-09 16:50", "status")
    assert ("latest signal    rebalance for 2026-11-09 (its email withdrawn unsent: trades "
            "were recorded since it was computed)") in out and "pending email" not in out
    svc.pos = 6                                                 # Tuesday's close decides again
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert (res["kind"], outbox) == ("rebalance", [REBALANCE_WED])
    assert load_state()["last_decision_period"] == "2026-W46"
    svc.ledger.close()


@pytest.mark.parametrize("cash, goes", [(0.0, False), (300.0, False), (5000.0, True)],
                         ids=["cash to $0", "cash below the buy", "a deposit"])
def test_a_cash_change_after_the_build_withdraws_the_first_send_only_if_unfunded(
        outbox, monkeypatch, capsys, cash, goes):
    """...and its buying power: a $500 buy sized from $500 cash, the cash
    set to $0 (or $300) between the build and SMTP, can't be funded — it
    isn't sent nor armed, and the next close decides again from the cash
    then (a hold at $0: its check-in goes). A deposit leaves it fundable: it
    goes, and is armed, as built."""
    svc = _real_ledger_services(auto=True)
    _sized_from_the_cash(svc)
    client = _client(monkeypatch, svc)
    _while_its_email_is_rendered(
        monkeypatch, lambda: _ok(client.put("/api/settings", json={"cash": cash})))
    _page_clock(monkeypatch, "2026-11-09 16:50")
    res = jobs.run_daily(svc, now=et(MONDAY))
    assert res["kind"] == "rebalance" and svc.ledger.cash == pytest.approx(cash)
    st = load_state()
    if goes:
        assert outbox == [BUY_TUE] and st["pending_fills"]["alert_session"] == "2026-11-09"
        assert st["last_alert"]["email"] == "sent" and "withdrawn" not in res
        svc.ledger.close()
        return
    assert outbox == [] and "pending_fills" not in st and "pending_email" not in st
    assert st["last_alert"]["email"] == res["withdrawn"] == "unfunded"
    assert _alert_email(client) == ("unfunded", "unfunded")
    assert ("latest signal    rebalance for 2026-11-09 (its email withdrawn unsent: the cash "
            "changed since it was computed, and no longer covers its buys)"
            ) in _pfm(monkeypatch, capsys, svc)("2026-11-09 16:50", "status")
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["kind"] == ("hold" if cash == 0.0 else "rebalance")
    assert outbox == [CHECK_IN if cash == 0.0 else "[PFM] Rebalance: 1 trade for Wed Nov 11"
                      " · market BULL"]
    svc.ledger.close()


# -------------------------------------------------------------------- retry


def _queued_buy(monkeypatch, outbox):
    """Monday's alert, a $500 buy sized from the $500 cash, couldn't be
    sent (SMTP down for that run; back for every later send)."""
    svc = _real_ledger_services(auto=True)
    _sized_from_the_cash(svc)
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et(MONDAY))["emailed"] is None
    queued = load_state()["pending_email"]
    assert queued["subject"] == BUY_TUE
    assert [(t["side"], t["dollars"]) for t in queued["fills"]["trades"]] == [("buy", 500.0)]
    return svc, _client(monkeypatch, svc)


@pytest.mark.parametrize("up", [True, False], ids=["service up", "in-process"])
def test_a_queued_buy_the_cash_no_longer_covers_is_withdrawn(outbox, monkeypatch, capsys, up):
    """The reviewer's: a $500 buy was mailed after cash fell to $0, though
    current sizing returned hold. The retry checks the alert's funding
    snapshot too: its buys need more than the cash now plus its sells, so
    it's withdrawn unsent and unarmed — said at once on the page, in the
    status and by `pfm status` — and its decision stands, as for a queued
    alert whose orders you acted on: they were on the page in time."""
    svc, client = _queued_buy(monkeypatch, outbox)
    _page_clock(monkeypatch, "2026-11-09 16:50")
    assert client.put("/api/settings", json={"cash": 0}).status_code == 200
    assert svc.suggestions()["action"] == "hold"                 # current sizing
    assert _alert_email(client) == ("unfunded", "unfunded")
    status = client.get("/api/alerts/status").json()
    assert (status["pending_email"], status["queued_email"]) == (False, "unfunded")
    out = _pfm(monkeypatch, capsys, svc, up=up)("2026-11-09 16:50", "status")
    assert "(retrying)" not in out
    assert (f"pending email    {BUY_TUE} (withdrawn unsent: the cash changed since it was "
            "computed, and no longer covers its buys)") in out
    jobs.run_daily(svc, now=et("2026-11-09 17:00"))                    # SMTP is back
    st = load_state()
    assert outbox == [] and "pending_email" not in st and "pending_fills" not in st
    assert st["last_alert"]["email"] == st["last_report_meta"]["email"] == "unfunded"
    out = _pfm(monkeypatch, capsys, svc, up=up)("2026-11-09 17:05", "status")
    assert "pending email" not in out and (     # out of the retry queue: still said
        "(its email withdrawn unsent: the cash changed since it was computed") in out
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["kind"] == "quiet"
    assert outbox == [] and "needs_reconciliation" not in load_state()
    svc.ledger.close()


@pytest.mark.parametrize("cash, goes", [(0.0, False), (300.0, False), (499.99, False),
                                        (500.0, True), (5000.0, True)],
                         ids=["cash to $0", "cash below the buy", "a cent short",
                              "the same cash typed again", "a deposit"])
def test_a_queued_buy_goes_only_while_the_cash_funds_it(outbox, monkeypatch, cash, goes):
    """A cash edit withdraws the queued alert only if its buys no longer
    fit (fund_buys' rule: cash plus the proceeds of its sells that will
    execute). The same cash typed again, or a deposit, leaves it fundable:
    it goes, armed, and auto-record books it at the close."""
    svc, client = _queued_buy(monkeypatch, outbox)
    assert client.put("/api/settings", json={"cash": cash}).status_code == 200
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    st = load_state()
    assert outbox == ([BUY_TUE] if goes else []) and "pending_email" not in st
    assert st["last_alert"]["email"] == ("sent" if goes else "unfunded")
    assert ("pending_fills" in st) == goes
    if goes:
        svc.pos = 6
        jobs.run_daily(svc, now=et("2026-11-10 16:40"))
        assert load_state()["last_auto_record"]["count"] == 1
    svc.ledger.close()


def test_a_cash_drop_the_sells_still_cover_withdraws_nothing(outbox, monkeypatch):
    """Sell TLT $1,200, buy SPY $1,200 from $500 cash: the cash set to $0
    still funds the buy from the sale. The orders go, as before."""
    svc = _real_ledger_services(auto=True)
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et(MONDAY))
    client = _client(monkeypatch, svc)
    _page_clock(monkeypatch, "2026-11-09 16:50")
    assert client.put("/api/settings", json={"cash": 0}).status_code == 200
    assert _alert_email(client) == ("queued", "queued")
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    assert outbox == [REBALANCE_TUE] and load_state()["pending_fills"]
    svc.ledger.close()


@pytest.mark.parametrize("change", ["a fill entered", "the cash set to $0"])
def test_the_retry_is_checked_immediately_before_smtp(outbox, monkeypatch, change):
    """The retry's check ran before its deadline and the send's setup: a
    change landing after it — here as the retry asks whether email is set
    up, just before SMTP — went out. The check is in the delivery path
    itself, last before SMTP, as the deadline check is."""
    svc, client = _queued_buy(monkeypatch, outbox)
    armed = {"on": True}

    def configured():
        if armed.pop("on", False):
            _ok(client.post("/api/trades", json={
                "symbol": "SPY", "side": "buy", "quantity": 0.7, "price": 700.0,
                "executed_at": "2026-11-10"}) if change == "a fill entered"
                else client.put("/api/settings", json={"cash": 0}))
        return True
    monkeypatch.setattr(notify, "configured", configured)
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    st = load_state()
    assert outbox == [] and "pending_email" not in st and "pending_fills" not in st
    assert st["last_alert"]["email"] == ("withdrawn" if change == "a fill entered"
                                         else "unfunded")
    svc.ledger.close()


# ------------------------------------------------------------------ upgrade


@pytest.mark.parametrize("cash, goes", [(0.0, False), (500.0, True)],
                         ids=["cash to $0", "cash unchanged"])
def test_an_alert_queued_before_the_funding_snapshot_is_checked_against_the_cash_now(
        outbox, monkeypatch, cash, goes):
    """A trade alert e59ec07..913c8b1 queued carries its orders and ledger
    version but not the cash they were sized from: its buys are checked
    against the cash now (with no false withdrawal when it's unchanged)."""
    svc, client = _queued_buy(monkeypatch, outbox)
    st = load_state()
    for key in ("cash", "cash_version"):                         # as 913c8b1 saved it
        st["pending_email"]["fills"].pop(key, None)
    state_mod.save_state(st)
    assert client.put("/api/settings", json={"cash": cash}).status_code == 200
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    st = load_state()
    assert outbox == ([BUY_TUE] if goes else [])
    assert st["last_alert"]["email"] == ("sent" if goes else "unfunded")
    svc.ledger.close()
