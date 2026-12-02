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


def _ts(s):
    return pd.Timestamp(s, tz="America/New_York")


def test_final_mask_separates_closes_from_intraday_quotes():
    panel = pd.DataFrame({
        "date": pd.to_datetime(["2026-11-30", "2026-11-30", "2026-11-25", "2026-11-27",
                                "2026-11-30"]),
        "symbol": ["A", "B", "C", "C", "D"],
        "close": 1.0,
        "fetched_at": [_ts("2026-11-30 14:00").tz_convert("UTC"),   # intraday quote
                       _ts("2026-11-30 16:40").tz_convert("UTC"),   # after the close
                       pd.NaT,    # legacy, re-downloaded when a later day was cached
                       pd.NaT,    # legacy newest row: may have been cached intraday
                       pd.NaT],   # legacy, today
    })
    mask = prices.final_mask(panel, now=_ts("2026-11-30 18:00"))
    assert mask.tolist() == [False, True, True, False, False]


def test_a_legacy_intraday_row_stays_unfinal_until_a_refresh_stamps_it(tmp_path, monkeypatch):
    """Upgrade path: the old code cached Friday's 3pm quote without a stamp. A
    failed refresh on Monday must not let it pass as Friday's close."""
    cache = tmp_path / "prices.parquet"
    days = pd.to_datetime(["2026-11-26", "2026-11-27"])
    legacy = pd.DataFrame({"date": days, "symbol": "SPY", "open": 1.0, "high": 1.0,
                           "low": 1.0, "close": [100.0, 99.0], "volume": 1.0})
    legacy.to_parquet(cache)                             # no fetched_at column at all
    monday = _ts("2026-11-30 09:00")
    final = prices.load_close_prices(cache, final_only=True, now=monday)
    assert list(final.index) == [days[0]]
    # the first successful refresh re-fetches from the last cached day and stamps it
    monkeypatch.setattr(prices, "fetch_history",
                        lambda symbols, start=None: legacy.iloc[[1]].assign(close=101.0))
    prices.update_price_cache(["SPY"], cache)
    final = prices.load_close_prices(cache, final_only=True, now=monday)
    assert final["SPY"].tolist() == [100.0, 101.0]


def test_zero_row_refresh_cannot_promote_an_intraday_row(tmp_path, monkeypatch):
    """Review P1: a failed download after the close left the 2pm quote
    looking like the day's close."""
    cache = tmp_path / "prices.parquet"
    day = pd.Timestamp("2026-11-30")
    monkeypatch.setattr(prices.pd.Timestamp, "now",
                        classmethod(lambda cls, tz=None: _ts("2026-11-30 14:00").tz_convert(tz)
                                    if tz else _ts("2026-11-30 14:00").tz_localize(None)))
    intraday = pd.DataFrame({"date": [day - pd.Timedelta(days=3), day], "symbol": ["SPY", "SPY"],
                             "open": 1.0, "high": 1.0, "low": 1.0, "close": [100.0, 101.0],
                             "volume": 1.0})
    monkeypatch.setattr(prices, "fetch_history", lambda symbols, start=None: intraday)
    prices.update_price_cache(["SPY"], cache)
    # 16:45: the refresh returns nothing (Yahoo down)
    monkeypatch.setattr(prices, "fetch_history",
                        lambda symbols, start=None: pd.DataFrame(columns=intraday.columns))
    prices.update_price_cache(["SPY"], cache)
    final = prices.load_close_prices(cache, final_only=True, now=_ts("2026-11-30 16:45"))
    assert list(final.index) == [day - pd.Timedelta(days=3)]   # 11-30 is not a close
