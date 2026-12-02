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
    monkeypatch.setattr(s, "latest_prices", lambda: pd.Series(100.0, index=assets))
    monkeypatch.setattr(s, "rf_daily", lambda: 0.0)
    res = s.suggestions()
    buys = sum(t["dollars"] for t in res["trades"] if t["side"] == "buy")
    proceeds = -sum(t["dollars"] for t in res["trades"] if t["side"] == "sell")
    assert buys <= res["cash"] + proceeds + 0.01
    assert res["action"] == "hold"            # nothing fundable is left to do
    s.ledger.close()
