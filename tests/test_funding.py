"""Orders must be fundable (review P1: band filtering kept an unfunded buy)."""

import pandas as pd
import pytest

import app.services as svc
from app.services import Services
from core.execution import fund_buys


def _order(sym, side, dollars, price=100.0, allowed=True):
    return {"symbol": sym, "side": side, "dollars": dollars, "price": price,
            "quantity": abs(dollars) / price, "pdt": {"allowed": allowed}}


def test_band_dropped_sells_cannot_fund_a_buy():
    # fully invested $100k at 34/34/32 -> 33.1/33.1/33.8, both $900 sells under the band
    orders, funding = fund_buys([_order("C", "buy", 1800.0)], cash=0.0)
    assert orders == [] and funding["scale"] == 0.0


def test_buys_scale_to_cash_plus_executing_sells():
    orders, funding = fund_buys(
        [_order("A", "sell", -600.0), _order("B", "sell", -400.0, allowed=False),
         _order("C", "buy", 1000.0), _order("D", "buy", 1000.0)], cash=200.0)
    buys = {o["symbol"]: o["dollars"] for o in orders if o["side"] == "buy"}
    assert buys == {"C": 400.0, "D": 400.0}                  # (200 + 600) / 2000
    assert funding["sell_proceeds"] == 600.0                  # blocked sell funds nothing
    assert {o["symbol"] for o in orders if o["side"] == "sell"} == {"A", "B"}


def test_a_cash_deficit_is_covered_before_anything_is_bought():
    orders, funding = fund_buys([_order("A", "sell", -1000.0), _order("C", "buy", 1000.0)],
                                cash=-100.0)
    assert [o["dollars"] for o in orders] == [-1000.0, 900.0]
    assert funding["scale"] == pytest.approx(0.9)
    orders, _ = fund_buys([_order("C", "buy", 1000.0)], cash=-100.0)
    assert orders == []


def test_fully_funded_buys_untouched():
    orders, funding = fund_buys([_order("A", "sell", -500.0), _order("C", "buy", 450.0)],
                                cash=0.0)
    assert [o["dollars"] for o in orders] == [-500.0, 450.0] and funding["scale"] == 1.0


def test_suggestions_never_emit_an_unfunded_buy(monkeypatch):
    """The reviewer's portfolio through the real suggestion path."""
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    s = Services()
    s.cfg = s.cfg.__class__(**{**s.cfg.__dict__, "trade_rule": "smart_band",
                               "no_trade_band": 0.01, "min_trade_dollars": 10.0})
    for sym, qty in (("A", 340.0), ("B", 340.0), ("C", 320.0)):
        s.ledger.record_trade(sym, "buy", qty, 100.0, "2026-01-02")
    s.ledger.set_cash(0.0)
    assets = ["A", "B", "C"]
    mu = pd.Series(0.001, index=assets)
    sigma = pd.DataFrame(0.0, index=assets, columns=assets)
    for a in assets:
        sigma.loc[a, a] = 1e-4
    monkeypatch.setattr(s, "estimates", lambda: {"mu": mu, "sigma": sigma})
    monkeypatch.setattr(s, "optimal", lambda: {"weights": {"A": 0.331, "B": 0.331,
                                                           "C": 0.338}})
    monkeypatch.setattr(s, "session_prices", lambda: pd.Series(100.0, index=assets))
    monkeypatch.setattr(s, "rf_daily", lambda: 0.0)
    res = s.suggestions()
    buys = sum(t["dollars"] for t in res["trades"] if t["side"] == "buy")
    proceeds = -sum(t["dollars"] for t in res["trades"] if t["side"] == "sell")
    assert buys <= res["cash"] + proceeds + 0.01
    assert res["action"] == "hold"            # nothing fundable is left to do
    s.ledger.close()


def test_scaled_buys_never_overspend_by_rounding():
    """Re-verification: rounding each scaled buy to the nearest cent could
    spend ~half a cent per order more than the budget."""
    orders, funding = fund_buys([_order(f"S{i}", "buy", 1000.0, price=50.0)
                                 for i in range(10)], cash=1250.05)
    assert sum(o["dollars"] for o in orders) <= 1250.05
    assert funding["buys_funded"] == pytest.approx(sum(o["dollars"] for o in orders))
    assert funding["buys_requested"] == 10000.0


def test_a_pdt_blocked_sell_alone_is_not_a_rebalance(monkeypatch):
    """Zero cash; the only sell is PDT-blocked, so the buy it would fund is
    dropped: nothing executable is left, so this is a hold, not a 'rebalance'
    whose one order says BLOCKED."""
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    s = Services()
    s.cfg = s.cfg.__class__(**{**s.cfg.__dict__, "trade_rule": "smart_band",
                               "no_trade_band": 0.01, "min_trade_dollars": 10.0})
    s.ledger.record_trade("A", "buy", 100.0, 100.0, "2026-01-02")
    s.ledger.set_cash(0.0)
    assets = ["A", "C"]
    mu = pd.Series({"A": 0.0, "C": 0.002})
    sigma = pd.DataFrame(0.0, index=assets, columns=assets)
    for a in assets:
        sigma.loc[a, a] = 1e-4
    monkeypatch.setattr(s, "estimates", lambda: {"mu": mu, "sigma": sigma})
    monkeypatch.setattr(s, "optimal", lambda: {"weights": {"A": 0.0, "C": 1.0}})
    monkeypatch.setattr(s, "session_prices", lambda: pd.Series(100.0, index=assets))
    monkeypatch.setattr(s, "rf_daily", lambda: 0.0)
    monkeypatch.setattr(svc, "check_sell", lambda *a, **k: {
        "allowed": False, "is_day_trade": True, "reason": "PDT budget used"})
    res = s.suggestions()
    assert [t["side"] for t in res["trades"]] == ["sell"]
    assert res["action"] == "hold" and res["wanted_trade"] is True
    s.ledger.close()


def test_an_asset_without_a_close_this_session_gets_no_stale_priced_order(monkeypatch):
    """Re-verification: after five silent sessions a halted asset stopped
    blocking the alert, and its order was priced at a forward-filled close."""
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    s = Services()
    s.cfg = s.cfg.__class__(**{**s.cfg.__dict__, "trade_rule": "band",
                               "no_trade_band": 0.01, "min_trade_dollars": 10.0})
    s.ledger.record_trade("A", "buy", 100.0, 100.0, "2026-01-02")
    s.ledger.set_cash(1000.0)
    assets = ["A", "B"]
    mu = pd.Series(0.001, index=assets)
    sigma = pd.DataFrame([[1e-4, 0.0], [0.0, 1e-4]], index=assets, columns=assets)
    monkeypatch.setattr(s, "estimates", lambda: {"mu": mu, "sigma": sigma})
    monkeypatch.setattr(s, "optimal", lambda: {"weights": {"A": 0.5, "B": 0.5}})
    monkeypatch.setattr(s, "session_prices", lambda: pd.Series({"A": 100.0, "B": float("nan")}))
    monkeypatch.setattr(s, "rf_daily", lambda: 0.0)
    res = s.suggestions()
    assert res["unpriced"] == ["B"]
    assert "B" not in {t["symbol"] for t in res["trades"]}
    s.ledger.close()
