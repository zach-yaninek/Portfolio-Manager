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
    # the first refresh after the upgrade re-downloads the full history once
    # (the old code appended across dividend adjustments), stamped
    calls = []

    def full(symbols, start=None):
        calls.append(start)
        return legacy.assign(close=[100.5, 101.0])
    monkeypatch.setattr(prices, "fetch_history", full)
    prices.update_price_cache(["SPY"], cache)
    assert calls == [None]
    final = prices.load_close_prices(cache, final_only=True, now=monday)
    assert final["SPY"].tolist() == [100.5, 101.0]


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


def _rows(dates, closes, fetched):
    return pd.DataFrame({"date": pd.to_datetime(dates), "symbol": "BIL", "open": closes,
                         "high": closes, "low": closes, "close": closes, "volume": 1.0,
                         "fetched_at": pd.Timestamp(fetched, tz="UTC")})


def _provider(monkeypatch, rows):
    calls = []

    def fetch(symbols, start=None):
        calls.append(start)
        return rows if start is None else rows[rows["date"] >= pd.Timestamp(start)]
    monkeypatch.setattr(prices, "fetch_history", fetch)
    return calls


def test_a_dividend_is_not_lost_when_yahoo_back_adjusts_history(tmp_path, monkeypatch):
    """yfinance rescales every earlier price for each new dividend. The cache
    used to append the re-fetched window to rows on the old basis, so the day
    before the ex-date showed a spurious drop that cancelled the dividend.
    A changed final close in the re-fetched window now re-downloads the
    symbol's full history."""
    cache = tmp_path / "prices.parquet"
    old_days = pd.bdate_range("2026-10-01", "2026-11-20")
    _rows(old_days, [100.0] * len(old_days), "2026-11-21 00:00").to_parquet(cache)
    # Nov 24 ex-date, 1% dividend: Yahoo now serves every earlier close x0.99
    days = pd.bdate_range("2026-10-01", "2026-11-25")
    calls = _provider(monkeypatch, _rows(
        days, [99.0 if d < pd.Timestamp("2026-11-24") else 100.0 for d in days],
        "2026-11-25 22:00"))
    prices.update_price_cache(["BIL"], cache)
    assert calls[-1] is None                                          # history afresh
    close = prices.load_close_prices(cache)["BIL"]
    rets = close.pct_change().dropna()
    assert rets.loc["2026-11-24"] == pytest.approx(100 / 99 - 1)      # the dividend
    assert rets.drop(pd.Timestamp("2026-11-24")).abs().max() < 1e-12  # nothing spurious


def test_an_unreadable_cache_is_moved_aside_and_rebuilt(tmp_path, monkeypatch):
    cache = tmp_path / "prices.parquet"
    cache.write_bytes(b"PAR1 truncated by a crash")
    fresh = _rows(["2026-11-27"], [100.0], "2026-11-27 22:00")
    monkeypatch.setattr(prices, "fetch_history", lambda symbols, start=None: fresh)
    out = prices.update_price_cache(["BIL"], cache)
    assert out["close"].tolist() == [100.0]
    assert [p.name.split(".corrupt")[0] for p in tmp_path.glob("*.corrupt-*")] \
        == ["prices.parquet"]


def test_a_failed_write_leaves_the_previous_cache_intact(tmp_path, monkeypatch):
    cache = tmp_path / "prices.parquet"
    _rows(["2026-11-26"], [99.0], "2026-11-26 22:00").to_parquet(cache)
    monkeypatch.setattr(prices, "fetch_history", lambda symbols, start=None:
                        _rows(["2026-11-27"], [100.0], "2026-11-27 22:00"))

    def dies(self, path, **kw):
        open(path, "wb").close()
        raise OSError("disk full")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", dies)
    with pytest.raises(OSError):
        prices.update_price_cache(["BIL"], cache)
    monkeypatch.undo()
    assert pd.read_parquet(cache)["close"].tolist() == [99.0]
    assert not list(tmp_path.glob(".*.tmp"))


def test_a_one_off_correction_is_refetched_not_extrapolated(tmp_path, monkeypatch):
    """Review round 4: rescaling all history by the newest overlap ratio
    turned a single corrected close ($100 -> $105) into a 4.76% seam."""
    cache = tmp_path / "prices.parquet"
    old_days = pd.bdate_range("2026-10-01", "2026-11-20")
    _rows(old_days, [100.0] * len(old_days), "2026-11-21 00:00").to_parquet(cache)
    days = pd.bdate_range("2026-10-01", "2026-11-25")
    # the newest cached close is the one corrected
    provider = _rows(days, [105.0 if d == pd.Timestamp("2026-11-20") else 100.0
                            for d in days], "2026-11-25 22:00")
    _provider(monkeypatch, provider)
    prices.update_price_cache(["BIL"], cache)
    close = prices.load_close_prices(cache)["BIL"]
    assert close.tolist() == provider["close"].tolist()              # no seam, no rescale


def test_a_missing_final_close_is_fetched_even_with_todays_partial_cached(
        tmp_path, monkeypatch):
    """Review round 4: Monday final, Tuesday and Wednesday cached intraday —
    daytime refreshes skipped the provider because today's row existed."""
    cache = tmp_path / "prices.parquet"
    pd.concat([_rows(["2026-11-23"], [100.0], "2026-11-23 22:00"),
               _rows(["2026-11-24"], [101.0], "2026-11-24 19:00"),     # 14:00 ET: partial
               _rows(["2026-11-25"], [102.0], "2026-11-25 15:00")]     # 10:00 ET: partial
              ).to_parquet(cache)
    wed_11 = _ts("2026-11-25 11:00")
    monkeypatch.setattr(prices.pd.Timestamp, "now", classmethod(
        lambda cls, tz=None: wed_11.tz_convert(tz) if tz else wed_11.tz_localize(None)))
    # the re-fetched window, from before the newest final close (it overlaps it)
    calls = _provider(monkeypatch, _rows(["2026-11-23", "2026-11-24"], [100.0, 101.5],
                                         "2026-11-25 16:00"))
    prices.update_price_cache(["BIL"], cache)
    assert calls and calls[0] is not None                             # it asked
    assert prices.load_close_prices(cache, final_only=True, now=wed_11)["BIL"].tolist() \
        == [100.0, 101.5]


def test_a_symbol_whose_migration_download_failed_stays_pending(tmp_path, monkeypatch):
    """Review round 4: when the one-time full download failed for one symbol,
    its unstamped history was later refreshed incrementally, keeping old
    artificial jumps. It is now retried in full until it succeeds."""
    cache = tmp_path / "prices.parquet"
    stamped = _rows(["2026-11-20"], [100.0], "2026-11-21 00:00").assign(symbol="AAA")
    legacy = _rows(["2026-11-19", "2026-11-20"], [50.0, 25.0], "2026-11-21 00:00") \
        .assign(symbol="BBB", fetched_at=pd.NaT)
    pd.concat([stamped, legacy]).to_parquet(cache)
    starts = {}

    def flaky(symbols, start=None):
        for s in symbols:
            starts.setdefault(s, []).append(start)
        if start is None and len(starts["BBB"]) == 1:
            return _rows([], [], "2026-11-21 00:00")                   # BBB's download fails
        return pd.concat([_rows(["2026-11-19", "2026-11-20"], [100.0, 100.0],
                                "2026-11-21 00:00").assign(symbol=s) for s in symbols])
    monkeypatch.setattr(prices, "fetch_history", flaky)
    prices.update_price_cache(["AAA", "BBB"], cache)
    prices.update_price_cache(["AAA", "BBB"], cache)
    assert starts["BBB"] == [None, None]                              # full, then full again
    bbb = pd.read_parquet(cache).query("symbol == 'BBB'")
    assert bbb["close"].tolist() == [100.0, 100.0] and bbb["fetched_at"].notna().all()


def test_a_truncated_full_history_never_replaces_the_cache(tmp_path, monkeypatch):
    """Review round 5 (P1): after an overlap correction, a "full history"
    response with only the latest 12 rows replaced years of cached prices."""
    cache = tmp_path / "prices.parquet"
    days = pd.bdate_range("2026-01-02", "2026-11-20")
    _rows(days, [100.0] * len(days), "2026-11-21 00:00").to_parquet(cache)
    window = pd.bdate_range("2026-11-09", "2026-11-25")
    corrected = _rows(window, [105.0 if d == pd.Timestamp("2026-11-20") else 100.0
                               for d in window], "2026-11-25 22:00")
    monkeypatch.setattr(prices, "fetch_history", lambda symbols, start=None: corrected
                        if start is None else corrected[corrected["date"] >= pd.Timestamp(start)])
    prices.update_price_cache(["BIL"], cache)
    kept = pd.read_parquet(cache)
    assert kept["date"].min() == days[0] and len(kept) == len(days)   # nothing erased
    assert kept["close"].eq(100.0).all()                              # old coherent series


def test_full_histories_are_requested_from_a_fixed_start(monkeypatch):
    """Verification of review round 5: yfinance's period="max" is a rolling
    99-year window, so from mid-December every full ^GSPC download would start
    after the cached 1927-12-30 and be refused, freezing the market series."""
    spans = []

    def download(symbols, threads, span):
        spans.append(span)
        return pd.DataFrame(columns=["date", "symbol", *prices.FIELDS])
    monkeypatch.setattr(prices, "_download", download)
    prices.fetch_history(["^GSPC"])
    assert spans and all(s == {"start": "1900-01-01"} for s in spans)


def test_a_full_history_with_a_hole_never_replaces_the_cache(tmp_path, monkeypatch):
    """Verification of review round 5: coverage counted rows, so a download
    missing a block of sessions (under 2% of a long history: about two years
    of ^GSPC) still replaced the cache. Dates are compared now."""
    cache = tmp_path / "prices.parquet"
    days = pd.bdate_range("2020-01-01", "2026-11-20")
    _rows(days, [100.0] * len(days), "2026-11-21 00:00").to_parquet(cache)
    served = pd.bdate_range("2020-01-01", "2026-11-25")
    served = served[(served < "2023-03-01") | (served >= "2023-03-20")]    # 13 sessions gone
    provider = _rows(served, [100.0] * len(served), "2026-11-25 22:00")
    provider.loc[provider["date"] == pd.Timestamp("2026-11-20"), "close"] = 101.0  # corrected
    _provider(monkeypatch, provider)
    prices.update_price_cache(["BIL"], cache)
    kept = pd.read_parquet(cache)
    assert len(kept) == len(days) and kept["close"].eq(100.0).all()      # untouched


def test_a_bar_the_provider_dropped_alone_does_not_block_a_replacement(tmp_path, monkeypatch):
    cache = tmp_path / "prices.parquet"
    days = pd.bdate_range("2026-01-02", "2026-11-20")
    _rows(days, [100.0] * len(days), "2026-11-21 00:00").to_parquet(cache)
    served = pd.bdate_range("2026-01-02", "2026-11-25").drop(pd.Timestamp("2026-06-10"))
    _provider(monkeypatch, _rows(served, [99.0] * len(served), "2026-11-25 22:00"))  # re-based
    prices.update_price_cache(["BIL"], cache)
    kept = pd.read_parquet(cache)
    assert kept["close"].eq(99.0).all() and kept["date"].max() == pd.Timestamp("2026-11-25")


def test_a_full_history_must_reach_the_newest_final_close(tmp_path, monkeypatch):
    """Verification of review round 5: a ten-day end slack let a stale full
    download erase the newest week of final closes."""
    cache = tmp_path / "prices.parquet"
    days = pd.bdate_range("2026-01-02", "2026-11-19")
    _rows(days, [100.0] * len(days), "2026-11-20 00:00").to_parquet(cache)
    stale = pd.bdate_range("2026-01-02", "2026-11-10")
    window = pd.bdate_range("2026-11-05", "2026-11-20")

    def fetch(symbols, start=None):        # the window changed: a full download, stale
        if start is None:
            return _rows(stale, [99.0] * len(stale), "2026-11-20 22:00")
        return _rows(window, [99.0] * len(window), "2026-11-20 22:00")
    monkeypatch.setattr(prices, "fetch_history", fetch)
    prices.update_price_cache(["BIL"], cache)
    kept = pd.read_parquet(cache)
    assert kept["date"].max() == days[-1] and kept["close"].eq(100.0).all()


def _refusing_provider(monkeypatch, tmp_path, name, cached_days, served):
    """A cache of ``cached_days`` and a provider whose full history is
    ``served(until)``; returns refresh(hours_later, until) -> the cache."""
    cache = tmp_path / f"{name}.parquet"
    _rows(cached_days, [100.0] * len(cached_days), "2026-11-21 00:00").to_parquet(cache)
    state = {"until": None, "now": pd.Timestamp("2026-11-25 22:00", tz="UTC")}

    def fetch(symbols, start=None):          # re-based (a dividend): always "changed"
        days = served(state["until"])
        rows = _rows(days, [99.0] * len(days), "2026-11-30 22:00")
        return rows if start is None else rows[rows["date"] >= pd.Timestamp(start)]

    def refresh(hours_later, until):
        state["now"] += pd.Timedelta(hours=hours_later)
        state["until"] = until
        monkeypatch.setattr(prices, "fetch_history", fetch)
        monkeypatch.setattr(prices, "_utcnow", lambda: state["now"])
        prices.update_price_cache(["BIL"], cache)
        return pd.read_parquet(cache)
    return refresh, cache


def test_a_refused_history_is_taken_once_it_persists_grows_and_drops_little(
        tmp_path, monkeypatch):
    """Verification of review round 5: a provider that really dropped some
    early bars kept being refused, freezing the symbol. The identical history,
    served for a day and grown by a session since, is the provider's own:
    accepted when it drops at most 2% of the cache and 20 sessions. Served
    unchanged (over a weekend) it never is."""
    days = pd.bdate_range("2008-01-02", "2026-11-20")
    trimmed = lambda until: pd.bdate_range("2008-01-28", until)     # 18 sessions
    weekend, _ = _refusing_provider(monkeypatch, tmp_path, "weekend", days, trimmed)
    assert weekend(0, "2026-11-25")["date"].min() == days[0]          # refused, kept
    assert weekend(48, "2026-11-25")["date"].min() == days[0]         # unchanged: never
    changed, cache = _refusing_provider(monkeypatch, tmp_path, "changed", days, trimmed)
    assert changed(0, "2026-11-25")["date"].min() == days[0]          # refused, kept
    assert changed(6, "2026-11-26")["date"].min() == days[0]          # grew, but too soon
    kept = changed(18, "2026-11-27")                                   # a day, and grown
    assert kept["date"].min() == pd.Timestamp("2008-01-28") and kept["close"].eq(99.0).all()
    assert prices.refused_histories(cache) == {}


def test_a_truncated_history_is_never_taken_however_long_it_is_served(tmp_path, monkeypatch):
    """Verification of review round 5 (reopening its P1): the round-5 reviewer's
    "latest 12 rows" response, served unchanged from Friday to Saturday, was
    accepted after 20 hours and replaced years of prices. A rolling window
    moves its start with each session; and it would drop nearly everything."""
    days = pd.bdate_range("2008-01-02", "2026-11-20")
    latest_12 = lambda until: pd.bdate_range(end=until, periods=12)
    refresh, cache = _refusing_provider(monkeypatch, tmp_path, "bil", days, latest_12)
    for hours, until in [(0, "2026-11-25"), (21, "2026-11-25"), (24, "2026-11-26"),
                         (24, "2026-11-27"), (72, "2026-11-30")]:
        assert len(refresh(hours, until)) == len(days)                 # never taken
    assert prices.refused_histories(cache)["BIL"]["manual"] is True     # only the user can


def test_a_different_hole_of_the_same_size_is_not_the_same_history(tmp_path, monkeypatch):
    """Verification of review round 5: the refused history was keyed by its
    start and the number of missing sessions, so a new hole of the same size
    inherited the first one's clock and was accepted on first sight."""
    days = pd.bdate_range("2020-01-01", "2026-11-20")
    holes = {"first": ("2021-03-01", "2021-03-03"), "other": ("2023-06-05", "2023-06-07")}
    which = {"hole": "first"}

    def with_hole(until):
        lo, hi = holes[which["hole"]]
        served = pd.bdate_range("2020-01-01", until)
        return served[(served < lo) | (served > hi)]                    # 3 sessions gone
    refresh, _ = _refusing_provider(monkeypatch, tmp_path, "bil", days, with_hole)
    assert len(refresh(0, "2026-11-25")) == len(days)                  # refused
    which["hole"] = "other"
    assert len(refresh(24, "2026-11-26")) == len(days)                 # another hole: anew
    kept = refresh(24, "2026-11-27")                                    # that one persisted
    assert kept["date"].max() == pd.Timestamp("2026-11-27")
    assert not kept["date"].between("2023-06-05", "2023-06-07").any()


def test_automatic_acceptance_is_capped_at_twenty_sessions(tmp_path, monkeypatch):
    """Verification of review round 5 (third pass): a persistent hole of up to
    2% of a long history was taken automatically (for ^GSPC, two years of
    dates gone from every asset). At most 20 sessions are, whatever the size."""
    days = pd.bdate_range("2008-01-02", "2026-11-20")

    def hole_of(n):
        gone = pd.bdate_range("2015-03-02", periods=n)
        return lambda until: pd.bdate_range("2008-01-02", until).difference(gone)
    big, cache = _refusing_provider(monkeypatch, tmp_path, "big", days, hole_of(25))
    for hours, until in [(0, "2026-11-25"), (24, "2026-11-26"), (48, "2026-11-30")]:
        assert len(big(hours, until)) == len(days)                       # never taken
    assert prices.refused_histories(cache)["BIL"]["manual"] is True
    small, cache = _refusing_provider(monkeypatch, tmp_path, "small", days, hole_of(15))
    assert len(small(0, "2026-11-25")) == len(days)
    kept = small(24, "2026-11-26")                                       # a day, and grown
    assert kept["date"].max() == pd.Timestamp("2026-11-26")
    assert prices.refused_histories(cache) == {}


def test_isolated_stray_bars_do_not_restart_the_wait(tmp_path, monkeypatch):
    """Verification of review round 5 (third pass): the refused shape hashed
    every absent bar, so a small genuine change whose responses each lacked a
    different stray bar (tolerated on its own) was never accepted."""
    days = pd.bdate_range("2008-01-02", "2026-11-20")
    strays = {"2026-11-25": "2012-05-02", "2026-11-26": "2016-08-10"}  # one per refresh

    def trimmed_with_a_stray(until):
        return pd.bdate_range("2008-01-28", until).drop(pd.Timestamp(strays[until]))
    refresh, _ = _refusing_provider(monkeypatch, tmp_path, "bil", days, trimmed_with_a_stray)
    assert len(refresh(0, "2026-11-25")) == len(days)                    # refused
    kept = refresh(24, "2026-11-26")                                     # same history
    assert kept["date"].min() == pd.Timestamp("2008-01-28")


def test_a_rebuilt_cache_forgets_refusals_and_dropped_symbols_are_pruned(
        tmp_path, monkeypatch):
    import json
    cache = tmp_path / "prices.parquet"
    memory = tmp_path / "prices.coverage.json"
    entry = {"shape": "x", "since": "2026-11-20T22:00:00+00:00", "grown_from": "2026-11-20",
             "last": "2026-11-20", "problem": "starts later", "manual": True}
    memory.write_text(json.dumps({"BIL": entry}))
    fresh = _rows(pd.bdate_range("2026-11-02", "2026-11-25"), [100.0] * 18, "2026-11-25 22:00")
    monkeypatch.setattr(prices, "fetch_history", lambda symbols, start=None: fresh)
    prices.update_price_cache(["BIL"], cache)                          # rebuilt from scratch
    assert not memory.exists()
    memory.write_text(json.dumps({"GONE": entry}))
    prices.update_price_cache(["BIL"], cache)                          # GONE isn't refreshed
    assert prices.refused_histories(cache) == {}


def test_a_response_without_an_overlapping_close_never_clears_a_refusal(
        tmp_path, monkeypatch):
    """Review (P1): after a refused re-based history, a response holding only
    a newer bar ($90 against the cached $100) was appended and cleared the
    refusal: a false -10% day."""
    days = pd.bdate_range("2008-01-02", "2026-11-20")
    refresh, cache = _refusing_provider(monkeypatch, tmp_path, "bil", days,
                                        lambda until: pd.bdate_range("2010-01-04", until))
    assert len(refresh(0, "2026-11-25")) == len(days)                  # refused
    rebased = pd.bdate_range("2010-01-04", "2026-11-30")
    only_newer = _rows(["2026-11-30"], [90.0], "2026-11-30 22:00")
    monkeypatch.setattr(prices, "fetch_history", lambda symbols, start=None: only_newer
                        if start is not None else _rows(rebased, [90.0] * len(rebased),
                                                        "2026-11-30 22:00"))
    prices.update_price_cache(["BIL"], cache)
    kept = pd.read_parquet(cache)
    assert len(kept) == len(days) and kept["close"].eq(100.0).all()   # nothing appended
    assert "BIL" in prices.refused_histories(cache)                    # still refused


def test_an_empty_or_short_full_download_still_holds_the_decision(tmp_path, monkeypatch):
    """Review (P2): a full download that came back empty, or ended before the
    cached close, recorded no refusal, so the frozen symbol was soon taken for
    a halted one and decisions went ahead without it."""
    cache = tmp_path / "prices.parquet"
    days = pd.bdate_range("2026-01-02", "2026-11-20")
    _rows(days, [100.0] * len(days), "2026-11-21 00:00").to_parquet(cache)
    window = pd.bdate_range("2026-11-09", "2026-11-25")
    revised = _rows(window, [99.0] * len(window), "2026-11-25 22:00")   # a dividend re-basis
    monkeypatch.setattr(prices, "fetch_history", lambda symbols, start=None:
                        revised if start else revised.iloc[0:0])        # full: empty
    prices.update_price_cache(["BIL"], cache)
    entry = prices.refused_histories(cache)["BIL"]
    assert entry["last"] == "2026-11-25" and entry["manual"] is False   # the provider's newest
    short = pd.bdate_range("2026-01-02", "2026-11-13")
    monkeypatch.setattr(prices, "fetch_history", lambda symbols, start=None:
                        revised if start else _rows(short, [99.0] * len(short),
                                                    "2026-11-25 22:00"))  # full: ends early
    prices.update_price_cache(["BIL"], cache)
    assert prices.refused_histories(cache)["BIL"]["last"] == "2026-11-25"
    assert pd.read_parquet(cache)["date"].max() == days[-1]           # held as it was
