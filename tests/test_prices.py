"""Data-layer robustness: calendar-safe returns and download retries."""

import numpy as np
import pandas as pd
import pytest

import core.data.prices as prices
from core.data import daily_returns


def test_weekend_symbol_does_not_erase_monday_returns():
    days = pd.date_range("2026-11-05", "2026-11-10")              # Thu..Tue incl. weekend
    close = pd.DataFrame({"BTC-USD": np.linspace(100, 105, 6)}, index=days)
    close["SPY"] = [100.0, 101.0, np.nan, np.nan, 103.02, 103.02]  # no weekend bars
    rets = daily_returns(close)
    assert rets.loc["2026-11-09", "SPY"] == pytest.approx(103.02 / 101.0 - 1)  # Fri->Mon
    assert np.isnan(rets.loc["2026-11-07", "SPY"])                # Saturday: no bar
    assert rets["BTC-USD"].notna().all()


def _frame(symbols, dates):
    cols = pd.MultiIndex.from_product([symbols, ["Open", "High", "Low", "Close", "Volume"]])
    return pd.DataFrame(1.0, index=pd.DatetimeIndex(dates, name="Date"), columns=cols)


def test_fetch_history_retries_symbols_that_failed(monkeypatch):
    calls = []

    def fake_download(symbols, threads, **kw):
        calls.append((list(symbols), threads))
        frame = _frame(symbols, ["2026-11-27", "2026-11-30"])
        if threads:  # threaded call: one symbol comes back all-NaN, like yfinance
            frame.loc[:, ("^GSPC", slice(None))] = np.nan
        return frame

    monkeypatch.setattr(prices.yf, "download",
                        lambda symbols, **kw: fake_download(symbols, kw["threads"]))
    out = prices.fetch_history(["SPY", "^GSPC"])
    assert set(out["symbol"]) == {"SPY", "^GSPC"}
    assert calls == [(["SPY", "^GSPC"], True), (["^GSPC"], False)]
