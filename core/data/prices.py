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


def fetch_history(symbols: list[str], start: str | None = None) -> pd.DataFrame:
    """Download adjusted daily OHLCV for symbols, returned long-format."""
    # yfinance defaults to 1 month when start is omitted; new symbols need it all
    span = {"start": start} if start else {"period": "max"}
    raw = yf.download(
        symbols,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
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
        sub["symbol"] = symbol
        frames.append(sub.rename_axis("date").reset_index())
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    return out[["date", "symbol", *FIELDS]]


def update_price_cache(symbols: list[str], cache_path: Path) -> pd.DataFrame:
    """Incrementally refresh the parquet cache and return the full panel.

    New symbols get full history; known symbols get rows since their last
    cached date. Failed downloads leave existing cache rows untouched.
    """
    cache = pd.read_parquet(cache_path) if cache_path.exists() else None

    if cache is None or cache.empty:
        fresh = fetch_history(symbols)
        merged = fresh
    else:
        last_dates = cache.groupby("symbol")["date"].max()
        new_symbols = [s for s in symbols if s not in last_dates.index]
        stale = last_dates[last_dates.index.isin(symbols)]

        frames = [cache]
        if new_symbols:
            frames.append(fetch_history(new_symbols))
        if not stale.empty:
            # re-fetch from the last cached day (not +1): if that bar was cached
            # intraday it's partial, and the fresh row wins in the dedupe below
            start = stale.min()
            if start < pd.Timestamp.today().normalize() or pd.Timestamp.now().hour >= 16:
                frames.append(fetch_history(list(stale.index), start=start.strftime("%Y-%m-%d")))
        merged = pd.concat(frames, ignore_index=True)

    merged = (
        merged.drop_duplicates(subset=["date", "symbol"], keep="last")
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(cache_path, index=False)
    return merged


def load_close_prices(cache_path: Path, symbols: list[str] | None = None) -> pd.DataFrame:
    """Wide DataFrame of adjusted closes (index=date, columns=symbol)."""
    panel = pd.read_parquet(cache_path, columns=["date", "symbol", "close"])
    if symbols is not None:
        panel = panel[panel["symbol"].isin(symbols)]
    return panel.pivot(index="date", columns="symbol", values="close").sort_index()


def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    return close.pct_change().iloc[1:]


def risk_free_rate(cache_path: Path, symbol: str = "^IRX") -> float:
    """Latest annualized risk-free rate (decimal) from the 13-week T-bill index."""
    close = load_close_prices(cache_path, [symbol])
    if close.empty or close[symbol].dropna().empty:
        return 0.0
    return float(close[symbol].dropna().iloc[-1]) / 100.0
