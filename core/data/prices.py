"""Price data layer: yfinance pulls behind a local parquet cache.

Cache-first by design (DESIGN.md section 10): a Yahoo outage degrades to stale
data, not a broken app. Stored long-format with columns
[date, symbol, open, high, low, close, volume]; prices are dividend/split
adjusted (yfinance auto_adjust).
"""

from __future__ import annotations

import fcntl
import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import yfinance as yf

log = logging.getLogger("pfm.prices")
_REFRESH_LOCK = threading.Lock()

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


@contextmanager
def _one_refresh_at_a_time(cache_path: Path):
    """Serialize refreshes of one cache across threads (scheduler, dashboard
    requests) and processes (a hand-run ``pfm``/script next to the service)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with _REFRESH_LOCK, open(cache_path.with_name(cache_path.name + ".lock"), "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _read_cache(cache_path: Path) -> pd.DataFrame | None:
    """The cached panel; an unreadable file (truncated by a crash before
    writes were atomic) is moved aside and rebuilt rather than failing every
    refresh forever."""
    if not cache_path.exists():
        return None
    try:
        return pd.read_parquet(cache_path)
    except (OSError, ValueError) as exc:
        aside = cache_path.with_name(f"{cache_path.name}.corrupt-{int(time.time())}")
        os.replace(cache_path, aside)
        log.warning("price cache unreadable (%s): moved to %s, rebuilding", exc, aside.name)
        return None


def _write_cache(frame: pd.DataFrame, cache_path: Path) -> None:
    """Atomic: readers (the dashboard, mid-refresh) see the old file or the
    new one, never half of one."""
    tmp = cache_path.with_name(f".{cache_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, cache_path)
    finally:
        tmp.unlink(missing_ok=True)


def update_price_cache(symbols: list[str], cache_path: Path) -> pd.DataFrame:
    """Incrementally refresh the parquet cache and return the full panel.

    New symbols get full history; known symbols get rows since their last
    cached date. Failed downloads leave existing cache rows untouched. Every
    downloaded row is stamped with ``fetched_at`` (UTC). One refresh at a
    time; the file is replaced atomically.
    """
    with _one_refresh_at_a_time(cache_path):
        return _refresh(symbols, cache_path)


OVERLAP = pd.Timedelta(days=10)   # re-fetched window: includes final rows to compare


def _rebased(cache: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Bring cached history onto the fresh download's adjustment basis.

    yfinance back-adjusts every earlier price for each new dividend and split,
    so rows cached before the event sit on an older basis than the re-fetched
    ones. Appending as-is would lose every dividend (a spurious drop the day
    before the ex-date) and turn a split into a crash. Where a re-fetched row
    and the cached *final* row for the same date disagree, the symbol's whole
    cached history is rescaled by the ratio (prices only; returns before that
    date are unchanged by a uniform factor).
    """
    if fresh.empty or cache.empty:
        return cache
    final = cache[final_mask(cache).to_numpy()]
    both = final[["date", "symbol", "close"]].merge(
        fresh[["date", "symbol", "close"]], on=["date", "symbol"], suffixes=("_old", "_new"))
    both = both[(both["close_old"] > 0) & (both["close_new"] > 0)]
    if both.empty:
        return cache
    latest = both.sort_values("date").groupby("symbol").tail(1).set_index("symbol")
    ratio = latest["close_new"] / latest["close_old"]
    ratio = ratio[(ratio - 1).abs() > 1e-6]
    if ratio.empty:
        return cache
    log.info("re-basing cached prices for %s (dividend/split adjustments)",
             ", ".join(f"{sym} x{r:.6f}" for sym, r in ratio.items()))
    cache = cache.copy()
    factor = cache["symbol"].map(ratio).fillna(1.0)
    for col in ("open", "high", "low", "close"):
        if col in cache:
            cache[col] = cache[col] * factor
    return cache


def _refresh(symbols: list[str], cache_path: Path) -> pd.DataFrame:
    cache = _read_cache(cache_path)
    if cache is not None and not cache.empty and "fetched_at" not in cache:
        # cached before fetch stamps existed, by code that appended across
        # dividend adjustments: download the requested history once, afresh
        log.warning("price cache predates fetch stamps: re-downloading full history")
        fresh = _stamped(fetch_history(symbols))
        frames = [cache[~cache["symbol"].isin(set(fresh["symbol"]))], fresh]
        merged = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    elif cache is None or cache.empty:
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
            # re-fetch from before the last cached day: a bar cached intraday
            # is partial (the fresh row wins in the dedupe below), and final
            # rows in the overlap reveal adjustment changes (_rebased).
            # Decided in market time: the Mac's own clock may be in another zone
            now_et = pd.Timestamp.now(tz=MARKET_TZ)
            start = stale.min()
            if start < now_et.normalize().tz_localize(None) or now_et.hour >= 16:
                fresh = _stamped(fetch_history(
                    list(stale.index), start=(start - OVERLAP).strftime("%Y-%m-%d")))
                frames = [_rebased(cache, fresh), *frames[1:], fresh]
        merged = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    if "fetched_at" in merged:
        merged["fetched_at"] = pd.to_datetime(merged["fetched_at"], utc=True)
    merged = (
        merged.drop_duplicates(subset=["date", "symbol"], keep="last")
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    _write_cache(merged, cache_path)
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
