"""Price data layer: yfinance pulls behind a local parquet cache.

Cache-first by design (DESIGN.md section 10): a Yahoo outage degrades to stale
data, not a broken app. Stored long-format with columns
[date, symbol, open, high, low, close, volume]; prices are dividend/split
adjusted (yfinance auto_adjust).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

FIELDS = ["open", "high", "low", "close", "volume"]
MARKET_TZ = "America/New_York"
# A daily bar fetched at or after this time (ET) on its own date — or any time
# later — is that session's close. Earlier fetches are the live intraday quote.
FINAL_AFTER = pd.Timedelta(hours=16, minutes=15)


def _download(symbols: list[str], threads: bool, span: dict) -> pd.DataFrame:
    """One yfinance call, reshaped long-format; failed symbols simply have no rows."""
    raw = yf.download(
        symbols,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=threads,
        **span,
    )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["date", "symbol", *FIELDS])

    frames = []
    if not isinstance(raw.columns, pd.MultiIndex):  # single-symbol shape
        raw.columns = pd.MultiIndex.from_product([[symbols[0]], raw.columns])
    for symbol in raw.columns.get_level_values(0).unique():
        sub = raw[symbol].copy()
        sub.columns = [c.lower() for c in sub.columns]
        sub = sub[[c for c in FIELDS if c in sub.columns]].dropna(subset=["close"])
        if sub.empty:
            continue
        sub["symbol"] = symbol
        frames.append(sub.rename_axis("date").reset_index())
    if not frames:
        return pd.DataFrame(columns=["date", "symbol", *FIELDS])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    return out[["date", "symbol", *FIELDS]]


def fetch_history(symbols: list[str], start: str | None = None) -> pd.DataFrame:
    """Download adjusted daily OHLCV for symbols, returned long-format.

    yfinance's threaded downloader intermittently fails individual symbols
    (e.g. "database is locked" on its own tz cache) and reports them only as
    all-NaN columns. Those symbols are retried sequentially so a transient
    error can't silently drop a series from the cache.
    """
    # yfinance defaults to 1 month when start is omitted; new symbols need it all
    span = {"start": start} if start else {"period": "max"}
    out = _download(symbols, threads=True, span=span)
    for _ in range(2):
        missing = sorted(set(symbols) - set(out["symbol"]))
        if not missing:
            break
        out = pd.concat([out, _download(missing, threads=False, span=span)],
                        ignore_index=True)
    return out


def _stamped(frame: pd.DataFrame) -> pd.DataFrame:
    """Record when rows were downloaded, so final closes can be told apart
    from intraday quotes later (see final_mask)."""
    frame = frame.copy()
    frame["fetched_at"] = pd.Timestamp.now(tz="UTC")
    return frame


def update_price_cache(symbols: list[str], cache_path: Path) -> pd.DataFrame:
    """Incrementally refresh the parquet cache and return the full panel.

    New symbols get full history; known symbols get rows since their last
    cached date. Failed downloads leave existing cache rows untouched. Every
    downloaded row is stamped with ``fetched_at`` (UTC).
    """
    cache = pd.read_parquet(cache_path) if cache_path.exists() else None

    if cache is None or cache.empty:
        fresh = _stamped(fetch_history(symbols))
        merged = fresh
    else:
        last_dates = cache.groupby("symbol")["date"].max()
        new_symbols = [s for s in symbols if s not in last_dates.index]
        stale = last_dates[last_dates.index.isin(symbols)]

        frames = [cache]
        if new_symbols:
            frames.append(_stamped(fetch_history(new_symbols)))
        if not stale.empty:
            # re-fetch from the last cached day (not +1): if that bar was cached
            # intraday it's partial, and the fresh row wins in the dedupe below
            start = stale.min()
            if start < pd.Timestamp.today().normalize() or pd.Timestamp.now().hour >= 16:
                frames.append(_stamped(fetch_history(list(stale.index),
                                                     start=start.strftime("%Y-%m-%d"))))
        merged = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    if "fetched_at" in merged:
        merged["fetched_at"] = pd.to_datetime(merged["fetched_at"], utc=True)
    merged = (
        merged.drop_duplicates(subset=["date", "symbol"], keep="last")
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(cache_path, index=False)
    return merged


def final_mask(panel: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.Series:
    """True for rows that are a session's final close.

    A row is final when it was fetched at/after FINAL_AFTER ET on its own date.

    Rows cached before fetch stamps existed (fetched_at missing) are final only
    if they are not their symbol's newest row: the old refresh re-downloaded
    from each symbol's last cached day, so every earlier row was re-fetched
    after its session ended, while the newest one may be an intraday quote. The
    first successful refresh re-fetches and stamps it.
    """
    dates = pd.to_datetime(panel["date"])
    cutoff = ((dates + FINAL_AFTER).dt.tz_localize(MARKET_TZ, nonexistent="shift_forward",
                                                   ambiguous="NaT")
              .dt.tz_convert("UTC"))
    if "fetched_at" in panel:
        fetched = pd.to_datetime(panel["fetched_at"], utc=True)
    else:
        fetched = pd.Series(pd.NaT, index=panel.index, dtype="datetime64[ns, UTC]")
    now = (now or pd.Timestamp.now(tz="UTC")).tz_convert(MARKET_TZ)
    today = now.normalize().tz_localize(None)
    newest = dates.groupby(panel["symbol"].to_numpy()).transform("max")
    legacy_final = fetched.isna() & (dates < today) & (dates < newest)
    return legacy_final | (fetched >= cutoff)


def load_close_prices(cache_path: Path, symbols: list[str] | None = None,
                      final_only: bool = False, now: pd.Timestamp | None = None
                      ) -> pd.DataFrame:
    """Wide DataFrame of adjusted closes (index=date, columns=symbol).

    final_only drops rows that aren't a final close (see final_mask) — what
    anything that makes trading decisions should read.
    """
    panel = pd.read_parquet(cache_path)
    if symbols is not None:
        panel = panel[panel["symbol"].isin(symbols)]
    if final_only and len(panel):
        panel = panel[final_mask(panel, now).to_numpy()]
    return panel.pivot(index="date", columns="symbol", values="close").sort_index()


def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close returns, each column over its *own* trading calendar.

    The wide panel's index is the union of every symbol's dates, so a symbol
    that trades on weekends (BTC-USD, the IBIT proxy) adds Sat/Sun rows on
    which equities are NaN. A plain ``close.pct_change()`` then yields NaN for
    every Monday (pandas >= 3 no longer forward-fills), silently dropping ~20%
    of equity returns. Computing per column on its non-NaN closes gives the
    correct Friday->Monday return instead.
    """
    out = close.apply(lambda s: s.dropna().pct_change())
    return out.reindex(close.index).iloc[1:]


def risk_free_rate(cache_path: Path, symbol: str = "^IRX") -> float:
    """Latest annualized risk-free rate (decimal) from the 13-week T-bill index."""
    close = load_close_prices(cache_path, [symbol])
    if close.empty or close[symbol].dropna().empty:
        return 0.0
    return float(close[symbol].dropna().iloc[-1]) / 100.0
