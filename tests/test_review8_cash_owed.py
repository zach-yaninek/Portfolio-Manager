"""Review 6210881422, comment 4816961860 (P1): what's owed is cash you don't have.

The ledger's cash is one signed balance, stored as its two halves: ``cash``
(never below $0) and ``cash_owed`` (what buys recorded as executed cost beyond
it). The fill writer moves the whole balance (Ledger._move_cash starts from
cash - cash_owed), but the portfolio's value, the strategy's sizing (its
capital, and the funding rule: buys never spend more than cash plus the
sells' proceeds) and auto-record's booking budget read the ``cash`` half
alone. The reviewer recorded an $800 buy against $400 cash ($400 owed); with
auto-record off, the next run valued the portfolio at $1,800 instead of
$1,400 and emailed an $800 TLT buy funded by an $800 SPY sale, of which only
$400 was left once what's owed was paid.

These tests run the real valuation and sizing (Services.portfolio_summary and
Services.suggestions: the capital, the trade rule, fund_buys) over a real
ledger, inside the real daily job and API; only the market, the models and
the optimizer's target are the test's.
"""

import pandas as pd
import pytest
from fakes import FakeServices, regime_path
from test_jobs import _client, _real_ledger_services, et

import app.state as state_mod
from app import jobs, notify
from app.services import Services
from app.signals import SignalReport, render_text
from app.state import load_state
from core.portfolio import Ledger
from core.portfolio.ledger import CashChanged

# the reviewer's ledger: $1,000 of SPY and $400 cash, then an $800 SPY buy
# recorded as executed: holdings $1,800, cash $0, $400 owed
SPY_TLT = {"SPY": 100.0, "TLT": 100.0}
# the optimizer's target: on the $1,800 the cash half alone makes it, a
# $800 SPY sale and an $800 TLT buy — the orders the reviewer was emailed
FIVE_NINTHS = {"SPY": 5 / 9, "TLT": 4 / 9}


class _RealSizing(FakeServices, Services):
    """FakeServices' market (a regime path, every close final, models fitted,
    a refresh that can land the next bar) over a real ledger, valued and
    sized by the real Services: portfolio_summary, suggestions and all they
    call (current_weights, fund_buys...). Closes, estimates and the target
    are the test's: flat prices, so a fill session closes where the alert
    was priced."""
    suggestions = Services.suggestions
    portfolio_summary = Services.portfolio_summary
    cash = Services.cash

    def __init__(self, auto=False, prices=SPY_TLT, target=FIVE_NINTHS):
        super().__init__(regime_path(["bull"] * 10), upto=5)      # data through Mon 11-09
        self.ledger = Ledger(":memory:")
        self.ledger.set_setting("auto_record_fills", "1" if auto else "0")
        self.prices, self.target = dict(prices), dict(target)

    def close_prices(self):
        return pd.DataFrame(self.prices, index=self.mp.index[: self.pos + 1])

    def session_prices(self):
        return pd.Series(self.prices, dtype=float)

    def latest_prices(self):
        return pd.Series(self.prices, dtype=float)

    def returns(self):
        return pd.DataFrame(0.0, index=self.mp.index[: self.pos + 1], columns=list(self.prices))

    def rf_daily(self):
        return 0.0

    def estimates(self):
        assets = list(self.target)
        sigma = pd.DataFrame(0.0, index=assets, columns=assets)
        for a in assets:
            sigma.loc[a, a] = 1e-4
        return {"mu": pd.Series(0.001, index=assets), "sigma": sigma}

    def optimal(self):
        return {"weights": dict(self.target), "top10": dict(self.target)}


@pytest.fixture
def mails(monkeypatch, tmp_path):
    """test_jobs' outbox, keeping each email's text: the state file and lock
    in tmp_path, email configured, nothing sent."""
    monkeypatch.setattr(state_mod, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(state_mod, "LOCK_PATH", tmp_path / ".lock")
    monkeypatch.setattr(notify, "configured", lambda: True)
    sent = []
    monkeypatch.setattr(notify, "send_email", lambda subject, text, html=None, **kw:
                        sent.append({"subject": subject, "text": text, "html": html}))
    return sent


def _owing(svc, client, quantity, price, executed_at="2026-11-06"):
    """A buy recorded as executed from the Execution page, for more than the
    ledger's cash: cash stops at $0, the rest is owed."""
    res = client.post("/api/trades/executed", json={
        "trades": [{"symbol": "SPY", "side": "buy", "quantity": quantity, "price": price}],
        "executed_at": executed_at})
    assert res.status_code == 200, res.text
    return res.json()


def _reviewers_ledger(monkeypatch, auto=False, prices=SPY_TLT):
    """$1,000 of SPY and $400 cash; then the reviewer's $800 SPY buy, recorded
    as executed (no alert's: nothing for auto-record to stand down for)."""
    svc = _RealSizing(auto=auto, prices=prices)
    svc.ledger.record_trade("SPY", "buy", 10, 100.0, "2026-10-01")
    svc.ledger.set_cash(400.0)
    client = _client(monkeypatch, svc)
    assert _owing(svc, client, 8, 100.0) == {"recorded": 1, "cash": 0.0,
                                              "cash_owed": pytest.approx(400.0)}
    return svc, client


def _orders(trades) -> dict:
    return {t["symbol"]: t["dollars"] for t in trades}


def _spent(trades) -> tuple[float, float]:
    """(buys, sell proceeds) of a list of orders."""
    return (sum(t["dollars"] for t in trades if t["side"] == "buy"),
            -sum(t["dollars"] for t in trades if t["side"] == "sell"))


# ------------------------------------------------------ the reviewer's case


def test_the_next_run_values_and_sizes_from_the_cash_less_whats_owed(mails, monkeypatch):
    """The reviewer's case, auto-record off: the next run valued the
    portfolio at $1,800 (its snapshot, the email's strategy capital) and
    emailed an $800 TLT buy funded by an $800 SPY sale — $400 of it owed.
    The portfolio is worth $1,400: 5/9 SPY and 4/9 TLT of that is a $1,022.22
    SPY sale, which pays the $400 owed and the $622.22 TLT buy."""
    svc, _ = _reviewers_ledger(monkeypatch)
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert (res["status"], res["kind"]) == ("processed", "rebalance")
    snap = svc.ledger.snapshots().set_index("date").loc["2026-11-09"]
    assert snap["total_value"] == pytest.approx(1_400.0)       # not $1,800
    assert snap["cash"] == pytest.approx(-400.0)               # the cash it counted
    report = load_state()["last_report"]
    assert report["capital"] == pytest.approx(1_400.0)
    buys, proceeds = _spent(report["trades"])
    assert buys <= proceeds - 400.0 + 0.01                     # the sale pays what's owed first
    assert _orders(report["trades"]) == pytest.approx({"SPY": -1_022.22, "TLT": 622.22})
    (mail,) = mails
    assert mail["subject"] == "[PFM] Rebalance: 2 trades for Tue Nov 10 · market BULL"
    line = "Strategy capital $1,400.00 (cash $0.00, less $400.00 owed)."
    assert line in mail["text"] and line in mail["html"]
    svc.ledger.close()


def test_the_portfolio_page_values_the_cash_less_whats_owed(mails, monkeypatch):
    """The Portfolio page's total value is the holdings plus the cash less
    what's owed — the cash shown as the ledger holds it, what's owed beside it."""
    svc, client = _reviewers_ledger(monkeypatch)
    body = client.get("/api/portfolio").json()
    assert body["total_value"] == pytest.approx(1_400.0)       # not $1,800
    assert (body["cash"], body.get("cash_owed")) == (0.0, pytest.approx(400.0))
    svc.ledger.close()


def test_the_execution_pages_preview_sizes_from_the_cash_less_whats_owed(mails, monkeypatch):
    """The Execution page's preview (/api/suggestions) is the same sizing:
    $1,400 of strategy capital, and buys only what the sells leave once
    they've paid what's owed."""
    svc, client = _reviewers_ledger(monkeypatch)
    body = client.get("/api/suggestions").json()
    assert body["capital"] == pytest.approx(1_400.0)
    assert _orders(body["trades"]) == pytest.approx({"SPY": -1_022.22, "TLT": 622.22})
    assert body["funding"]["cash"] == pytest.approx(-400.0)    # the budget's start
    assert (body["cash"], body.get("cash_owed")) == (0.0, pytest.approx(400.0))
    svc.ledger.close()


# ------------------------------------------------------- the funding rule


def test_buys_the_owed_leaves_unfunded_are_trimmed_and_the_alert_says_so(mails, monkeypatch):
    """Buys never spend more than cash plus the alert's sells — the cash less
    what's owed. $600 of SPY, $400 of TLT and $300 cash, then a $500 SPY buy
    recorded as executed ($200 owed): $1,300 to size. Half SPY, 30% TLT, 20%
    GLD of it is a $450 SPY sale, a TLT sale under the 2% band (dropped) and
    a $260 GLD buy; the sale leaves $250 once it has paid what's owed, and
    the buy is trimmed to that, the note saying why. (Sized on $1,500, the
    $350 of buys were funded by $350 of sales, $200 of it owed.)"""
    svc = _RealSizing(prices={"SPY": 100.0, "TLT": 100.0, "GLD": 100.0},
                      target={"SPY": 0.5, "TLT": 0.3, "GLD": 0.2})
    svc.ledger.record_trade("SPY", "buy", 6, 100.0, "2026-10-01")
    svc.ledger.record_trade("TLT", "buy", 4, 100.0, "2026-10-01")
    svc.ledger.set_cash(300.0)
    assert _owing(svc, _client(monkeypatch, svc), 5, 100.0)["cash_owed"] == pytest.approx(200.0)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
    report = load_state()["last_report"]
    assert _orders(report["trades"]) == pytest.approx({"SPY": -450.0, "GLD": 250.0})
    assert ("Buys trimmed by $10.00 to fit your cash, less $200.00 owed, plus this alert's "
            "sells ($250.00): no order spends money you don't have.") in report["notes"]
    (mail,) = mails
    assert "less $200.00 owed, plus this alert's sells ($250.00)" in mail["text"]
    svc.ledger.close()


def test_whats_owed_beyond_the_strategys_worth_sizes_nothing_and_says_why(mails, monkeypatch):
    """SPY fell to $20: the reviewer's 18 shares are worth $360, against $400
    owed. There's nothing to size orders from — the check-in says why (not
    that no holdings or cash are recorded), and a value below $0 breaks
    nothing. (Sized on the cash half alone, $360 sold SPY to buy TLT, all of
    it owed.)"""
    svc, client = _reviewers_ledger(monkeypatch, prices={"SPY": 20.0, "TLT": 100.0})
    assert client.get("/api/portfolio").json()["total_value"] == pytest.approx(-40.0)
    sugg = client.get("/api/suggestions").json()
    assert (sugg["capital"], sugg["action"], sugg["trades"]) == (pytest.approx(-40.0),
                                                                "hold", [])
    res = jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert (res["status"], res["kind"]) == ("processed", "hold")
    notes = load_state()["last_report"]["notes"]
    assert not any(n.startswith("No holdings or cash are recorded") for n in notes)
    assert any("$400.00 owed" in n and "can't be sized" in n for n in notes)
    (mail,) = mails
    assert "Strategy capital -$40.00 (cash $0.00, less $400.00 owed)." in mail["text"]
    assert "2026-11-09" not in set(svc.ledger.snapshots()["date"])   # no value to chart
    svc.ledger.close()


# -------------------------------------------- auto-record's funding path


def test_auto_record_sizes_and_books_the_alert_from_the_cash_less_whats_owed(mails, monkeypatch):
    """The reviewer's ledger with auto-record on (the $800 buy no alert's, so
    nothing holds): Monday's alert is sized from $1,400 and Tuesday's close,
    where it was priced, books it as sent — the SPY sale pays the $400 owed
    and the TLT buy, and nothing is owed after. (Sized and booked from the
    cash half, it bought $800 of TLT with the $400 still owed.)"""
    svc, _ = _reviewers_ledger(monkeypatch, auto=True)
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"
    svc.advance_on_refresh = True
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    st = load_state()
    assert st["last_auto_record"] == {"alert_session": "2026-11-09",
                                      "fill_session": "2026-11-10", "count": 2}
    assert (svc.ledger.cash, svc.ledger.cash_owed) == pytest.approx((0.0, 0.0), abs=0.01)
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == pytest.approx({"SPY": 18 - 10.2222, "TLT": 6.2222}, abs=1e-4)
    svc.ledger.close()


def test_auto_record_pays_whats_owed_from_the_sales_before_any_buy(mails):
    """Auto-record's own budget, for an alert not sized from what's owed
    (one the version before this one emailed, say): a $1,190 SPY buy
    recorded as executed against $500 on Friday ($690 owed, no alert's);
    Monday's alert sells TLT $1,200 and buys SPY $1,200. Tuesday's close
    books the sale, which pays the $690 owed first: $510 is left for the
    buy, and nothing is owed after. (Budgeted from the cash half, $0 plus
    the sale, it booked the whole buy and $690 stayed owed.)"""
    svc = _real_ledger_services(auto=True)                       # TLT 20, $500 cash
    jobs.record_as_executed(svc.ledger, [("SPY", "buy", 1.7, 700.0, "2026-11-06")],
                            cash_delta=-1_190.0)
    assert (svc.ledger.cash, svc.ledger.cash_owed) == (0.0, pytest.approx(690.0))
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))              # emailed in time: armed
    svc.advance_on_refresh = True
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "processed"
    assert (svc.ledger.cash, svc.ledger.cash_owed) == pytest.approx((0.0, 0.0), abs=0.01)
    pos = svc.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == pytest.approx({"TLT": 5.0, "SPY": 1.7 + 510 / 700})
    st = load_state()
    assert "needs_reconciliation" not in st
    assert st["last_auto_record"]["buys_scaled"] == pytest.approx(510 / 1_200, abs=1e-4)
    assert any("(buys trimmed to 42.5% to fit the cash, less the $690.00 owed, and sell "
               "proceeds at those prices)" in n for n in st["last_report"]["notes"])
    svc.ledger.close()


@pytest.mark.parametrize("how", ["paid", "set"])
def test_auto_record_plans_again_when_whats_owed_is_settled_while_it_plans(
        mails, monkeypatch, how):
    """...and what's owed settled while it plans makes it plan again: the
    whole $1,200 buy is funded now, not $510 of it with $690 left idle.
    (Passes at 913c8b1, whose budget never read what's owed: it pins the
    re-plan a budget that does read it needs.) Paid by a write that moves
    the cash, that is. Check of 9f1861d (cash-time-3): settled by the same
    $0 typed again — your brokerage's cash, nothing owed — it's a set on
    the fill day, which may already include the fills: the booking holds
    the batch instead, as a set before the run would."""
    rec = {"t": et("2026-11-06 17:00")}
    svc = _real_ledger_services(auto=True, clock=lambda: rec["t"])
    jobs.record_as_executed(svc.ledger, [("SPY", "buy", 1.7, 700.0, "2026-11-06")],
                            cash_delta=-1_190.0)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    svc.advance_on_refresh = True
    rec["t"] = et("2026-11-10 16:40")
    real, settled = svc.ledger.record_trades, []

    def you_settle_it_first(*a, **k):
        if not settled:
            settled.append(True)
            if how == "paid":       # a write that moves the cash: no set, no fill
                real([], cash_delta=690.0)
            else:
                svc.ledger.set_cash(0.0)
        return real(*a, **k)
    monkeypatch.setattr(svc.ledger, "record_trades", you_settle_it_first)
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert settled
    assert (svc.ledger.cash, svc.ledger.cash_owed) == pytest.approx((0.0, 0.0), abs=0.01)
    if how == "paid":
        assert svc.ledger.position_quantity("SPY") == pytest.approx(1.7 + 1_200 / 700)
    else:
        assert res["status"] == "awaiting_reconciliation"
        (hold,) = load_state()["needs_reconciliation"]["holds"]
        assert hold["reason"] == jobs._CASH_SET_SINCE
        assert svc.ledger.positions().set_index("symbol")["quantity"].to_dict() == (
            pytest.approx({"TLT": 20.0, "SPY": 1.7}))
    svc.ledger.close()


def test_a_write_planned_from_the_cash_less_whats_owed_is_refused_once_whats_owed_moves():
    """The ledger's half of that re-plan: both halves of the balance read
    together, and a write that expects what's owed is refused, writing
    nothing, once it moved — as one expecting the cash is. Setting the cash
    to what it was settles what's owed and leaves the cash as it was: only
    the owed half shows it. (Fails at 913c8b1: no such read or check.)"""
    ledger = Ledger(":memory:")
    ledger.record_trade("SPY", "buy", 10, 100.0, "2026-10-01")
    ledger.set_cash(400.0)
    jobs.record_as_executed(ledger, [("SPY", "buy", 8, 100.0, "2026-11-06")],
                            cash_delta=-800.0)
    assert ledger.cash_position() == (0.0, pytest.approx(400.0))
    version = ledger.trades_version()
    ledger.set_cash(0.0)                    # the same $0 typed again: nothing owed now
    assert ledger.cash_position() == (0.0, 0.0)
    with pytest.raises(CashChanged):
        ledger.record_trades([("SPY", "sell", 4, 100.0, "2026-11-10")], source="auto",
                             cash_delta=400.0, expected_version=version,
                             expected_cash=0.0, expected_owed=400.0)
    assert ledger.trades_version() == version and ledger.cash_position() == (0.0, 0.0)
    ledger.close()


# ------------------------------------------- what stays as it was (pins)


def test_a_cash_passed_to_the_api_is_your_brokerages_with_nothing_owed(mails, monkeypatch):
    """A cash passed to the API (?cash=, a what-if) is the cash, as setting
    it is: nothing owed comes off it. (Passes at 913c8b1: it pins what an
    explicit cash means once the ledger's own is read net.)"""
    svc, client = _reviewers_ledger(monkeypatch)
    assert client.get("/api/portfolio?cash=400").json()["total_value"] == pytest.approx(2_200.0)
    assert client.get("/api/suggestions?cash=400").json()["capital"] == pytest.approx(2_200.0)
    svc.ledger.close()


def test_a_report_saved_before_owed_was_reported_reads_as_nothing_owed(mails):
    """`pfm daily --show` renders the saved report: one earlier code saved has
    no cash_owed, and says nothing owed. (Passes at 913c8b1: it pins the new
    field's default.)"""
    old = {"session": "2026-11-09", "generated_at": "2026-11-09T16:40:00-05:00",
           "kind": "hold", "decision_day": True, "period": "2026-W46",
           "trigger_fired": False, "market": None, "action": "hold", "smart_rule": None,
           "trades": [], "target_top": [], "capital": 1_800.0, "cash": 0.0,
           "unmanaged": [], "asset_flips": [], "notes": []}
    text = render_text(SignalReport(**old))
    assert "Strategy capital $1,800.00 (cash $0.00)." in text and "owed" not in text


def test_auto_record_says_when_whats_owed_leaves_nothing_for_the_buys(mails):
    """Check of 1379039 (cash F3): an alert not sized from what's owed (as
    the version before this one sized it: FakeServices' fixed orders, sell
    TLT $1,200, buy SPY $1,200), armed with $1,320 owed from a buy recorded
    before it. Tuesday's booking budgets $0 - $1,320 + $1,200 < 0: the SPY
    buy isn't booked (scale 0), and the note said only that 1 trade was —
    neither the buy left out nor what was owed (a scale of 0 read as not
    scaled). It says both."""
    svc = _real_ledger_services(auto=True)                       # TLT 20, $500 cash
    jobs.record_as_executed(svc.ledger, [("SPY", "buy", 2.6, 700.0, "2026-11-06")],
                            cash_delta=-1_820.0)
    assert (svc.ledger.cash, svc.ledger.cash_owed) == (0.0, pytest.approx(1_320.0))
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"
    svc.advance_on_refresh = True
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    st = load_state()
    info = st["last_auto_record"]
    assert (info["count"], info["owed"]) == (1, 1_320.0)
    assert svc.ledger.position_quantity("SPY") == pytest.approx(2.6)   # the buy: not booked
    (note,) = [n for n in st["last_report"]["notes"] if n.startswith("Auto-recorded")]
    assert note.startswith("Auto-recorded 1 trades from the 2026-11-09 alert at 2026-11-10 "
                           "closing prices (its buys not booked: the cash, less the $1,320.00 "
                           "owed, and the sell proceeds at those prices fund none of them)."), note
    svc.ledger.close()


def _two_buys_emailed_monday(cash_that_evening):
    """Monday's alert: buy SPY $250 and TLT $250, nothing to sell, emailed
    and armed; the cash set that evening — before the orders could be
    made, so the batch books — to ``cash_that_evening``."""
    from fakes import TRADES
    svc = _real_ledger_services(auto=True, clock=lambda: et("2026-11-09 18:00"))

    def suggestions(cash=None):
        out = FakeServices.suggestions(svc, cash)
        out.update(action="rebalance", trades=[
            dict(TRADES[1], dollars=250.0, quantity=250 / 700, price=700.0),
            dict(TRADES[1], symbol="TLT", dollars=250.0, quantity=250 / 80, price=80.0)])
        return out
    svc.suggestions = suggestions
    assert jobs.run_daily(svc, now=et("2026-11-09 16:40"))["kind"] == "rebalance"
    assert load_state()["pending_fills"]["alert_session"] == "2026-11-09"
    svc.ledger.set_cash(cash_that_evening)
    svc.pos = 6
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    st = load_state()
    (note,) = [n for n in st["last_report"]["notes"] if n.startswith("Auto-recorded")]
    return svc, st["last_auto_record"], note


@pytest.mark.parametrize("cash, says", [
    (15.0, ("the cash funds only $15.00 of them, under the $10.00 smallest order for each "
            "once shared out; it stays in cash")),
    (0.0, "the cash funds none of them")], ids=["$15", "$0"])
def test_auto_record_says_why_it_booked_none_of_the_buys(mails, cash, says):
    """Check of 1e1362b (D46-3): two $250 buys, the cash set to $15 that
    evening — the booking scales them to $7.50 each, under the $10 smallest
    order it books, and books neither; the note said "the cash and the sell
    proceeds at those prices fund none of them": the $15 funds some of each,
    too little to book, and there were no sells. It says what is so: how
    much the cash funds, under the smallest order once shared out, and that
    it stays in cash — or, with $0, that the cash funds none of them; the
    sells' proceeds only when there were sells."""
    svc, info, note = _two_buys_emailed_monday(cash)
    assert (info["count"], info.get("buys_unbooked")) == (0, True)
    assert svc.ledger.position_quantity("SPY") == 0.0
    assert svc.ledger.cash == pytest.approx(cash)
    assert note.startswith("Auto-recorded 0 trades from the 2026-11-09 alert at 2026-11-10 "
                           f"closing prices (its buys not booked: {says})."), note
    svc.ledger.close()
