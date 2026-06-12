import pandas as pd
import pytest

from core.portfolio import Ledger, market_value_weights


def test_weights_from_ledger_positions():
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 2.0, 700.0, "2026-06-01")
    led.record_trade("GLD", "buy", 3.0, 200.0, "2026-06-01")
    prices = pd.Series({"SPY": 750.0, "GLD": 220.0})

    weights, cash_w = market_value_weights(led.positions(), prices, cash=340.0)
    total = 2 * 750 + 3 * 220 + 340  # 2500
    assert weights["SPY"] == pytest.approx(1500 / total)
    assert weights["GLD"] == pytest.approx(660 / total)
    assert cash_w == pytest.approx(340 / total)
    assert weights.sum() + cash_w == pytest.approx(1.0)
    led.close()


def test_missing_price_raises():
    led = Ledger(":memory:")
    led.record_trade("NVDA", "buy", 1.0, 200.0, "2026-06-01")
    with pytest.raises(ValueError, match="NVDA"):
        market_value_weights(led.positions(), pd.Series({"SPY": 700.0}))
    led.close()


def test_empty_portfolio():
    led = Ledger(":memory:")
    weights, cash_w = market_value_weights(led.positions(), pd.Series(dtype=float), cash=100.0)
    assert weights.empty
    assert cash_w == 1.0
    led.close()
