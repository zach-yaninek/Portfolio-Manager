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

import smtplib
from datetime import datetime

import pytest
from fakes import TRADES, FakeServices, smtp_classes
from test_jobs import REBALANCE_TUE, _client, _failing_then, _pfm, _real_ledger_services, et

import app.state as state_mod
from app import jobs, notify
from app.notify import send_email as REAL_SEND_EMAIL
from app.state import load_state
from core.calendar import ET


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
    assert ("latest signal    rebalance for 2026-11-09 (its email withdrawn unsent: its buys "
            "need more than the cash, less what's owed, plus its sells)"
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
    status and by `pfm status` — and (check of 1379039, D1) it decided
    nothing: the next close decides again, from the cash then."""
    svc, client = _queued_buy(monkeypatch, outbox)
    _page_clock(monkeypatch, "2026-11-09 16:50")
    assert client.put("/api/settings", json={"cash": 0}).status_code == 200
    assert svc.suggestions()["action"] == "hold"                 # current sizing
    assert _alert_email(client) == ("unfunded", "unfunded")
    status = client.get("/api/alerts/status").json()
    assert (status["pending_email"], status["queued_email"]) == (False, "unfunded")
    out = _pfm(monkeypatch, capsys, svc, up=up)("2026-11-09 16:50", "status")
    assert "(retrying)" not in out
    assert (f"pending email    {BUY_TUE} (withdrawn unsent: its buys need more than the "
            "cash, less what's owed, plus its sells)") in out
    jobs.run_daily(svc, now=et("2026-11-09 17:00"))                    # SMTP is back
    st = load_state()
    assert outbox == [] and "pending_email" not in st and "pending_fills" not in st
    assert st["last_alert"]["email"] == st["last_report_meta"]["email"] == "unfunded"
    out = _pfm(monkeypatch, capsys, svc, up=up)("2026-11-09 17:05", "status")
    assert "pending email" not in out and (     # out of the retry queue: still said
        "(its email withdrawn unsent: its buys need more than the cash") in out
    # its orders, as computed, aren't what the cash funds: it decided nothing
    # (check of 1379039, D1), and Tuesday's close decides again — a hold at $0
    assert "undecided" in load_state()
    svc.pos = 6
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["kind"] == "hold"
    assert outbox == [CHECK_IN] and "needs_reconciliation" not in load_state()
    svc.ledger.close()


@pytest.mark.parametrize("cash, goes", [(0.0, False), (300.0, False), (489.99, False),
                                        (490.0, True), (499.99, True), (500.0, True),
                                        (5000.0, True)],
                         ids=["cash to $0", "cash below the buy", "a cent over $10 short",
                              "$10 short", "a cent short", "the same cash typed again",
                              "a deposit"])
def test_a_queued_buy_goes_only_while_the_cash_funds_it(outbox, monkeypatch, cash, goes):
    """A cash edit withdraws the queued alert only if its buys no longer
    fit (fund_buys' rule: cash plus the proceeds of its sells that will
    execute) by more than the smallest order the app sends ($10: check of
    1379039, D1 — a cent short no longer withdraws it). A few dollars short,
    the same cash typed again, or a deposit leaves it fundable: it goes,
    armed, and auto-record books it at the close (the buy it funds). The
    edit is made that evening (check of 1379039: a balance set once the
    trades could be made may include them, and holds them instead)."""
    svc, client = _queued_buy(monkeypatch, outbox)
    svc.ledger.clock = lambda: et("2026-11-09 18:00")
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


@pytest.mark.parametrize("held, typed, goes", [(1024.43, 1014.43, True),
                                               (1024.43, 1014.42, False)],
                         ids=["$10 short", "a cent over $10 short"])
def test_exactly_the_smallest_order_short_goes_whatever_the_amounts(outbox, monkeypatch,
                                                                    held, typed, goes):
    """Check of 1e1362b (D46-2): the allowance was compared in floats — a
    $1,024.43 buy with the cash typed as $1,014.43, exactly $10 short, read
    $1,014.43 + $10 = $1,024.4299999999998: withdrawn, where $500 typed as
    $490 went. Compared in cents, exactly $10 short goes, whatever the
    amounts; a cent more doesn't."""
    svc = _real_ledger_services(auto=True)
    svc.ledger.set_cash(held)
    _sized_from_the_cash(svc)                                   # a buy of all the cash
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et(MONDAY))["emailed"] is None
    assert [t["dollars"] for t in load_state()["pending_email"]["fills"]["trades"]] == [held]
    client = _client(monkeypatch, svc)
    svc.ledger.clock = lambda: et("2026-11-09 18:00")
    _ok(client.put("/api/settings", json={"cash": typed}))
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    assert load_state()["last_alert"]["email"] == ("sent" if goes else "unfunded")
    svc.ledger.close()


@pytest.mark.parametrize("net, goes", [(2000.37 - 1010.37, True), (989.99, False)],
                         ids=["$10 short", "a cent over $10 short"])
def test_exactly_the_smallest_order_short_with_whats_owed_goes(net, goes):
    """...(D46-2): the cash less what's owed — $2,000.37 held, $1,010.37
    owed: $989.9999999999999 in floats — under a $1,000 buy sized from
    $1,000, exactly $10 short."""
    from types import SimpleNamespace
    svc = SimpleNamespace(cfg=SimpleNamespace(min_trade_dollars=10.0),
                          ledger=SimpleNamespace(cash_version=lambda: 7), net_cash=lambda: net)
    message = {"subject": "s", "kind": "rebalance", "session": "2026-11-09",
               "fills": {"alert_session": "2026-11-09", "cash_version": 3, "cash": 1000.0,
                         "trades": [{"symbol": "SPY", "side": "buy", "dollars": 1000.0}]}}
    assert (jobs._unfunded(svc, message) is None) == goes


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


# ------------------------------------------------------ the check of 1379039


def _fully_invested_alert_queued(monkeypatch, outbox):
    """The real sizing (Services.suggestions, fund_buys) over a real ledger:
    $1,000 of SPY and $1,000 cash, a 50/50 SPY/TLT target. Monday's alert —
    buy TLT $1,000, all the cash — couldn't be sent (SMTP down for that run
    only)."""
    from test_review8_cash_owed import _RealSizing
    svc = _RealSizing(auto=True, target={"SPY": 0.5, "TLT": 0.5})
    svc.ledger.record_trade("SPY", "buy", 10, 100.0, "2026-10-01")
    svc.ledger.set_cash(1000.0)
    _failing_then(monkeypatch, outbox, fail_times=1)
    res = jobs.run_daily(svc, now=et(MONDAY))
    assert (res["kind"], res["emailed"]) == ("rebalance", None)
    queued = load_state()["pending_email"]
    assert [(t["symbol"], t["side"], t["dollars"]) for t in queued["fills"]["trades"]] == [
        ("TLT", "buy", 1000.0)]
    return svc, _client(monkeypatch, svc)


def _brokerage_cash(svc, client, how, cash):
    """Your brokerage's cash, typed in the header or synced (share counts
    as the ledger has them) the next morning, before the open."""
    morning = et("2026-11-10 08:30")
    svc.ledger.clock = lambda: morning
    if how == "cash edit":
        _ok(client.put("/api/settings", json={"cash": cash}))
    else:   # (the API stamps a sync with the real time: this one's is the test's)
        assert svc.ledger.sync_positions({"SPY": 10}, {"SPY": 100.0, "TLT": 100.0},
                                         "2026-11-10", cash=cash, at=morning) == []


@pytest.mark.parametrize("cash", [997.42, 990.0], ids=["$2.58 short", "$10 short"])
@pytest.mark.parametrize("how", ["cash edit", "sync with cash"])
def test_a_queued_alert_a_few_dollars_short_still_goes(outbox, monkeypatch, how, cash):
    """Check of 1379039 (D1, P2): queued overnight, the alert was a few
    dollars short once your brokerage's cash was typed in or synced the next
    morning — $997.42, not the $1,000 the ledger had (a fee, the fills' true
    prices) — and the delivery check withdrew it whole, its decision
    standing: Tuesday's close was quiet, though sizing still called for a
    $997.42 TLT buy. A shortfall no bigger than the smallest order the app
    sends (min_trade_dollars: $10) leaves the orders as computed: it goes,
    armed, and auto-record books the buy the cash funds."""
    svc, client = _fully_invested_alert_queued(monkeypatch, outbox)
    _brokerage_cash(svc, client, how, cash)
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))                # SMTP back: the retry
    st = load_state()
    assert outbox == [BUY_TUE] and "pending_email" not in st
    assert st["last_alert"]["email"] == "sent" and st["pending_fills"]
    svc.pos = 6
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert load_state()["last_auto_record"]["count"] == 1
    assert svc.ledger.cash == pytest.approx(0.0, abs=0.01)
    svc.ledger.close()


@pytest.mark.parametrize("when", ["before its deadline", "after it"])
@pytest.mark.parametrize("how", ["cash edit", "sync with cash"])
def test_a_queued_alert_the_cash_no_longer_funds_decides_nothing(outbox, monkeypatch, capsys,
                                                                 how, when):
    """...(D1): more than that short — $600, not $1,000 — it is withdrawn as
    unfunded, but its decision no longer stands. Its orders, as computed,
    can't be what your cash funds: like an alert withdrawn unfunded on its
    first send, it decided nothing — its signal says the next close decides
    again, and that close does, sized from the cash then. So too if the run
    that finds it is past its window (the Mac asleep through it)."""
    svc, client = _fully_invested_alert_queued(monkeypatch, outbox)
    _brokerage_cash(svc, client, how, 600.0)
    if when == "before its deadline":
        _page_clock(monkeypatch, "2026-11-10 09:05")
        jobs.run_daily(svc, now=et("2026-11-10 09:00"))
        st = load_state()
        assert outbox == [] and "pending_email" not in st and "pending_fills" not in st
        assert st["last_alert"]["email"] == st["last_report_meta"]["email"] == "unfunded"
        assert "undecided" in st and "last_decision_period" not in st
        for report in (st["last_report"], st["last_alert"]["report"]):
            assert any("withdrawn before their email went out" in n
                       and n.endswith("The next close decides again.") for n in report["notes"])
        assert _alert_email(client) == ("unfunded", "unfunded")
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res["kind"] == "rebalance"
    assert len(outbox) == 1 and "for Wed Nov 11" in outbox[0]
    st = load_state()
    assert st["last_decision_period"] == "2026-W46" and "undecided" not in st
    assert st["last_alert"]["email"] == "sent"
    buys = [t for t in st["last_alert"]["report"]["trades"] if t["side"] == "buy"]
    assert [t["symbol"] for t in buys] == ["TLT"]
    svc.ledger.close()


def _real_smtp_path(monkeypatch, wall, slow_lookup: int | None = None, minutes: float = 0,
                    quit_reply=(221, b"2.0.0 Bye"), on_login=None):
    """notify.send_email as it is (not mocked), over smtplib's own session
    (its I/O faked: fakes.smtp_classes): it loads the email config — the
    keychain lookup — then connects, logs in (``on_login()`` runs as the
    server takes the login), hands the message over and ends the session
    with QUIT, answered ``quit_reply``. The ``slow_lookup``-th config load
    takes ``minutes`` (a locked keychain's prompt, the Mac asleep
    mid-lookup); a message handed over is logged at the time it is."""
    cfg = notify.EmailConfig(host="smtp.example.invalid", port=587, user="me@example.invalid",
                             password="pw", recipients=("me@example.invalid",),
                             sender="me@example.invalid")
    loads = {"n": 0}

    def load(env_file=None):
        loads["n"] += 1
        if loads["n"] == slow_lookup:
            wall["t"] += minutes * 60
        return cfg

    def handed_over(msg):
        wall["smtp"].append((datetime.fromtimestamp(wall["t"], ET).isoformat(),
                             msg["Subject"]))
    smtp, _ = smtp_classes([], quit_reply=quit_reply, on_login=on_login, on_send=handed_over)
    monkeypatch.setattr(notify, "load_email_config", load)
    monkeypatch.setattr(notify, "configured", lambda: load() is not None)
    monkeypatch.setattr(notify, "send_email", REAL_SEND_EMAIL)
    monkeypatch.setattr(notify.smtplib, "SMTP", smtp)
    return loads


@pytest.mark.parametrize("minutes", [2, 0], ids=["past its window", "in time"])
@pytest.mark.parametrize("path", ["first send", "retry"])
def test_an_alert_whose_smtp_session_runs_past_its_window_isnt_handed_over(
        outbox, monkeypatch, path, minutes):
    """Check of 1379039 (D2): the deadline was checked before send_email's
    own config load (a keychain lookup) and the SMTP connection and login:
    two minutes there, and an alert for a 15:30 window was handed over at
    15:31 — taken as sent in time, decided, its orders pre-selected. The
    last check is made again in the SMTP session, once the server has taken
    the login, right before the message is handed over: past its window
    it isn't. It expired unsent; a first send decided nothing (the next
    close decides again), its orders too late to place. In time, it goes."""
    from test_review8_deadline_clock import _queued_monday, _wall_clock
    svc = _queued_monday(monkeypatch, outbox) if path == "retry" else (
        _real_ledger_services(auto=True))
    wall = _wall_clock(monkeypatch, et("2026-11-10 15:29"))
    # configured() is the first load; send_email's own is the second
    _real_smtp_path(monkeypatch, wall, slow_lookup=2, minutes=minutes)
    res = jobs.run_daily(svc, now=et("2026-11-10 15:29"))
    st = load_state()
    if not minutes:
        assert wall["smtp"] == [("2026-11-10T15:29:00-05:00", REBALANCE_TUE)]
        assert st["last_alert"]["email"] == "sent" and st["pending_fills"]
        svc.ledger.close()
        return
    assert wall["smtp"] == [] and "pending_email" not in st and "pending_fills" not in st
    assert st["last_alert"]["email"] == st["last_report_meta"]["email"] == "expired"
    if path == "first send":
        assert res["kind"] == "rebalance" and res["emailed"] is None
        assert st["last_alert"]["late"] is True
        assert "undecided" in st and "last_decision_period" not in st
    page = _client(monkeypatch, svc).get("/api/signals/latest").json()
    assert page["alert"]["email"] == "expired"                # nothing pre-selected
    svc.ledger.close()


_QUIT_FAILS = pytest.mark.parametrize(
    "quit_reply", [(421, b"4.4.2 timeout exceeded"),
                   smtplib.SMTPServerDisconnected("Connection unexpectedly closed")],
    ids=["QUIT answered 421", "the connection dropped"])


@_QUIT_FAILS
@pytest.mark.parametrize("path", ["first send", "retry"])
def test_an_alert_stopped_in_the_smtp_session_is_stopped_whatever_quit_gets(
        outbox, monkeypatch, path, quit_reply):
    """Check of 1e1362b (D46-1): the Mac asleep through the SMTP login, the
    last check in the session finds the alert's window passed — but the
    session's `with` (smtplib's) sends QUIT as it ends, and raises when that
    isn't answered 221: the server, having timed the idle session out
    meanwhile, answers 421, and that error replaced the stop. The run took it
    for a failed send: queued, its decision standing — the next tick dropped
    it as expired, and the next close, the period decided, was quiet. What
    the server answers QUIT changes nothing: it expired unsent, and a first
    send decided nothing — the next close decides again, and its email
    goes."""
    from test_review8_deadline_clock import _queued_monday, _wall_clock
    svc = _queued_monday(monkeypatch, outbox) if path == "retry" else (
        _real_ledger_services(auto=True))
    wall = _wall_clock(monkeypatch, et("2026-11-10 15:29"))

    def asleep():
        wall["t"] += 10 * 60
    _real_smtp_path(monkeypatch, wall, quit_reply=quit_reply, on_login=asleep)
    res = jobs.run_daily(svc, now=et("2026-11-10 15:29"))
    st = load_state()
    assert wall["smtp"] == [] and "pending_email" not in st and "pending_fills" not in st
    assert st["last_alert"]["email"] == st["last_report_meta"]["email"] == "expired"
    if path == "first send":
        assert res["kind"] == "rebalance" and res["emailed"] is None
        assert st["last_alert"]["late"] is True
        assert "undecided" in st and "last_decision_period" not in st
        monkeypatch.setattr(notify, "send_email",
                            lambda subject, text, html=None, **kw: outbox.append(subject))
        svc.pos = 6
        wall["t"] = et("2026-11-10 16:40").timestamp()
        res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
        assert (res["kind"], outbox[-1:]) == ("rebalance", [REBALANCE_WED])
    svc.ledger.close()


@_QUIT_FAILS
def test_a_first_send_withdrawn_in_the_smtp_session_decides_nothing_whatever_quit_gets(
        outbox, monkeypatch, quit_reply):
    """...(D46-1): so too an alert a fill withdraws while the server takes
    the login — its first send queued as a failed one, its decision
    standing, the retry withdrawing it. Withdrawn on its first send, it
    decided nothing."""
    from test_review8_deadline_clock import _wall_clock
    svc = _real_ledger_services(auto=True)
    wall = _wall_clock(monkeypatch, et(MONDAY))

    def a_fill_meanwhile():
        svc.ledger.record_trade("TLT", "sell", 15, 80.0, "2026-11-09")
    _real_smtp_path(monkeypatch, wall, quit_reply=quit_reply, on_login=a_fill_meanwhile)
    res = jobs.run_daily(svc, now=et(MONDAY))
    st = load_state()
    assert wall["smtp"] == [] and res["withdrawn"] == "withdrawn"
    assert "pending_email" not in st and "pending_fills" not in st
    assert st["last_alert"]["email"] == st["last_report_meta"]["email"] == "withdrawn"
    assert "undecided" in st and "last_decision_period" not in st
    svc.ledger.close()


@pytest.mark.parametrize("cash, goes", [(0.0, False), (500.0, True)],
                         ids=["cash to $0", "cash unchanged"])
def test_a_buy_the_first_email_versions_queued_is_checked_against_the_cash_now(
        outbox, monkeypatch, cash, goes):
    """Check of 1379039 (D3): the first email versions queued a trade alert
    without fills, so the funding check skipped it — its $500 buy was mailed
    after the cash fell to $0, though sizing said hold, and the batch they
    armed for it stayed armed. Its orders are in its text (_text_orders):
    with nothing saying what they were sized from, they're checked against
    the cash now — unfunded, withdrawn with that batch, deciding nothing —
    and with the cash unchanged it goes, as before."""
    from test_jobs import _queued_by_older_code
    rec = {"t": et("2026-10-01 18:00")}
    svc = _real_ledger_services(auto=True, clock=lambda: rec["t"])
    _sized_from_the_cash(svc)                                  # a $500 buy from the $500 cash
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")
    client = _client(monkeypatch, svc)
    _ok(client.put("/api/settings", json={"cash": cash}))
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    st = load_state()
    assert "pending_email" not in st
    if goes:
        assert outbox == [BUY_TUE] and st["pending_fills"]["alert_session"] == "2026-11-09"
        svc.ledger.close()
        return
    assert outbox == [] and "pending_fills" not in st
    assert st["last_report_meta"]["email"] == "unfunded"
    assert "undecided" in st and "last_decision_period" not in st
    svc.ledger.close()


@pytest.mark.parametrize("cash", [0.0, None], ids=["cash to $0", "cash unchanged"])
def test_a_sell_the_first_email_versions_marked_blocked_funds_no_buy(outbox, monkeypatch,
                                                                     cash):
    """Check of 1e1362b (D46-4): checked by the orders its text lists, the
    first email versions' alert counted every sell's proceeds as funding its
    buys — a sell its text marks BLOCKED (a day trade: it won't be placed)
    too. Its $1,200 buy went out on the $500 cash, or on $0, the blocked
    sell's $1,200 funding it. The text says which sells won't execute
    (_text_trades): theirs fund nothing, as a batch's blocked sell's don't —
    unfunded, it's withdrawn with the batch armed for it, deciding
    nothing."""
    from test_jobs import _queued_by_older_code
    rec = {"t": et("2026-10-01 18:00")}
    svc = _real_ledger_services(auto=True, clock=lambda: rec["t"])            # $500 cash
    _queued_by_older_code(svc, monkeypatch, outbox, "bbab40b")   # sell TLT, buy SPY $1,200
    st = load_state()
    blocked = "would be a day trade (3/3 used in 5 days)"
    lines = st["pending_email"]["text"].splitlines()
    sell = next(n for n, line in enumerate(lines) if " SELL TLT " in line)
    lines[sell] += f"  BLOCKED: {blocked}"                 # as their render_text marked it
    st["pending_email"]["text"] = "\n".join(lines)
    for t in st["pending_fills"]["trades"]:                # ...and their batch kept it
        if t["side"] == "sell":
            t["pdt"] = {"allowed": False, "is_day_trade": True, "reason": blocked}
    state_mod.save_state(st)
    if cash is not None:
        _ok(_client(monkeypatch, svc).put("/api/settings", json={"cash": cash}))
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    st = load_state()
    assert outbox == [] and "pending_email" not in st and "pending_fills" not in st
    assert st["last_report_meta"]["email"] == "unfunded"
    assert "undecided" in st and "last_decision_period" not in st
    svc.ledger.close()


def test_an_alert_sized_before_the_upgrade_says_what_its_buys_need(outbox, monkeypatch,
                                                                   capsys):
    """Check of 1379039 (D4): 3fb74c6 sized buys from the cash, not the cash
    less what's owed, and queued its alerts without a funding snapshot.
    Queued so while $50 was owed, the retry checks it against the cash now,
    less what's owed: unfunded — and the page and `pfm status` said "the
    cash changed since it was computed", though nothing wrote it. They say
    what is so: its buys need more than the cash, less what's owed, plus its
    sells. Withdrawn so, it decided nothing: the next close decides again."""
    svc = _real_ledger_services(auto=True)                       # $500 cash
    svc.ledger.record_trades([("SPY", "buy", 1, 550.0, "2026-11-02")], cash_delta=-550.0)
    assert svc.ledger.cash_position() == (0.0, pytest.approx(50.0))
    _failing_then(monkeypatch, outbox, fail_times=1)
    assert jobs.run_daily(svc, now=et(MONDAY))["emailed"] is None
    st = load_state()
    fills = st["pending_email"]["fills"]
    del fills["cash_version"], fills["cash"]                     # as 3fb74c6 queued it
    st["last_alert"].pop("cash_version", None)
    state_mod.save_state(st)
    revision = svc.ledger.cash_version()
    jobs.run_daily(svc, now=et("2026-11-10 09:00"))
    st = load_state()
    assert svc.ledger.cash_version() == revision                 # no cash write since
    assert outbox == [] and st["last_alert"]["email"] == "unfunded"
    assert "undecided" in st
    out = _pfm(monkeypatch, capsys, svc)("2026-11-10 09:05", "status")
    assert "changed since" not in out
    assert ("(its email withdrawn unsent: its buys need more than the cash, less what's "
            "owed, plus its sells)") in out
    notes = st["last_alert"]["report"]["notes"]
    assert not any("changed" in n for n in notes)
    svc.ledger.close()


@pytest.mark.parametrize("read", ["cash_version", "trades_version", "get_setting"])
def test_a_ledger_read_failing_in_the_first_sends_delivery_check_queues_the_alert(
        outbox, monkeypatch, read):
    """Check of 1379039 (D5): the first send's delivery check reads the
    ledger after the run took the session and the period; a read failing
    there (a lock held past the timeout, a disk error) propagated out of the
    run — the alert neither sent nor queued, nothing reported, the decision
    standing, the next tick up to date. A check that can't be made is a send
    that failed: the alert waits in the retry queue, and the next tick,
    the ledger readable, sends it."""
    import sqlite3
    svc = _real_ledger_services(auto=True)
    rendered, failing = [], {"on": True}
    real_render, real_read = jobs.render_email, getattr(svc.ledger, read)

    def render(report):
        rendered.append(1)
        return real_render(report)

    def flaky(*a, **kw):
        if rendered and failing["on"]:
            raise sqlite3.OperationalError("database is locked")
        return real_read(*a, **kw)
    monkeypatch.setattr(jobs, "render_email", render)
    monkeypatch.setattr(svc.ledger, read, flaky)
    res = jobs.run_daily(svc, now=et(MONDAY))
    failing["on"] = False
    st = load_state()
    assert (res["status"], res["emailed"]) == ("processed", None)
    assert outbox == [] and st["pending_email"]["subject"] == REBALANCE_TUE
    assert "database is locked" in st["pending_email"]["error"]
    assert st["last_alert"]["email"] == "queued"
    jobs.run_daily(svc, now=et("2026-11-09 17:05"))
    assert outbox == [REBALANCE_TUE] and load_state()["pending_fills"]
    svc.ledger.close()


@pytest.mark.parametrize("failing", ["once", "every time"])
def test_a_ledger_read_failing_in_the_retry_queues_check_is_a_send_that_failed(
        outbox, monkeypatch, failing):
    """Check of 1e1362b (docs-regress-3, P3): the retry queue asks the
    delivery check before its own deadline check, outside the run's error
    handling: a ledger read failing there propagated out of the run — no
    attempt counted, nothing reported, the session not processed — and, the
    failure lasting, every run stopped before the deadline check: the alert
    never expired, and the job stalled in silence. A check that can't be
    made is a send that failed: counted on the alert, which waits to its
    deadline, and the run goes on (a failure of its own reported as any)."""
    import sqlite3
    svc = _real_ledger_services(auto=True)
    _failing_then(monkeypatch, outbox, fail_times=1)
    jobs.run_daily(svc, now=et(MONDAY))                             # queued: SMTP down
    real_read, reads = svc.ledger.trades_version, {"n": 0}

    def flaky(*a, **kw):
        reads["n"] += 1
        if failing == "every time" or reads["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_read(*a, **kw)
    monkeypatch.setattr(svc.ledger, "trades_version", flaky)
    assert jobs.run_daily(svc, now=et("2026-11-10 09:00"))["status"] == "up_to_date"
    queued = load_state()["pending_email"]
    assert outbox == [] and queued["attempts"] == 2 and "database is locked" in queued["error"]
    if failing == "once":                                           # the next tick sends it
        jobs.run_daily(svc, now=et("2026-11-10 09:20"))
        assert outbox == [REBALANCE_TUE] and load_state()["pending_fills"]
    else:                                                           # it expires, and the
        svc.advance_on_refresh = True                               # run says what failed
        res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
        st = load_state()
        assert res["status"] == "error" and "database is locked" in res["error"]
        assert "pending_email" not in st and st["last_alert"]["email"] == "expired"
        assert "database is locked" in st["last_error"]["error"]
        assert outbox == ["[PFM] Problem: daily update failed"]
    svc.ledger.close()


def test_an_email_that_cant_be_rendered_leaves_the_session_to_the_next_try(outbox,
                                                                          monkeypatch):
    """...(D5): nor is an alert lost when its email can't be rendered (or
    the holdings snapshot it carries can't be read): that comes before the
    run records anything. It records the failure — reported, as any — and
    the session is left to the next try, which decides and sends it."""
    svc = _real_ledger_services(auto=True)
    real_render, broken = jobs.render_email, {"on": True}

    def render(report):
        if broken["on"]:
            raise RuntimeError("template error")
        return real_render(report)
    monkeypatch.setattr(jobs, "render_email", render)
    res = jobs.run_daily(svc, now=et(MONDAY))
    st = load_state()
    assert res["status"] == "error" and "template error" in res["error"]
    assert "last_processed_session" not in st and "last_alert" not in st
    assert "template error" in st["last_error"]["error"]
    assert outbox == ["[PFM] Problem: daily update failed"]
    broken["on"] = False
    res = jobs.run_daily(svc, now=et("2026-11-09 17:45"))          # past the back-off
    assert res["status"] == "processed" and outbox[-1] == REBALANCE_TUE
    assert load_state()["last_alert"]["email"] == "sent"
    svc.ledger.close()
