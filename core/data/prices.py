"""Price data layer: yfinance pulls behind a local parquet cache.

Cache-first by design (DESIGN.md section 10): a Yahoo outage degrades to stale
data, not a broken app. Stored long-format with columns
[date, symbol, open, high, low, close, volume]; prices are dividend/split
adjusted (yfinance auto_adjust).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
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
# A full history is requested from a fixed date before any Yahoo daily bar:
# yfinance's period="max" is a rolling 99-year window, so a long series
# (^GSPC from 1927) would lose its oldest day each day, and no "full" download
# would cover the cached history any more (see _covering).
FULL_HISTORY_START = "1900-01-01"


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
    span = {"start": start or FULL_HISTORY_START}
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


def _changed_history(cache: pd.DataFrame, fresh: pd.DataFrame) -> list[str]:
    """Symbols whose cached *final* closes inside the re-fetched window no
    longer match the provider's.

    yfinance back-adjusts every earlier price for each dividend and split, so
    rows cached before such an event sit on an older basis; a provider may
    also correct a single close. Telling the two apart from prices alone is
    guesswork (a correction isn't a uniform rescale), so either way the
    symbol's full history is downloaded afresh — appending across the change
    would lose the dividend, turn a split into a crash, or invent a seam.
    """
    if fresh.empty or cache.empty:
        return []
    final = cache[final_mask(cache).to_numpy()]
    both = final[["date", "symbol", "close"]].merge(
        fresh[["date", "symbol", "close"]], on=["date", "symbol"], suffixes=("_old", "_new"))
    both = both[(both["close_old"] > 0) & (both["close_new"] > 0)]
    changed = (both["close_new"] / both["close_old"] - 1).abs() > 1e-6
    return sorted(both.loc[changed, "symbol"].unique())


REPLACE_SLACK = pd.Timedelta(days=10)       # a full history may start this much later
PERSISTENT_AFTER = pd.Timedelta(hours=20)   # how long a refused history must persist...
MAX_AUTO_DROP = 0.02                        # ...to be accepted, if it drops this little:
MAX_AUTO_DROP_SESSIONS = 20                 # 2% of the cached sessions, and at most 20


def _utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _covering(replacement: pd.DataFrame, cache: pd.DataFrame, memory: dict) -> pd.DataFrame:
    """The part of a full-history download that may replace the cache.

    A symbol's download replaces its cached rows only if it covers them: it
    starts within ten days of the cached history, reaches the newest cached
    final close, and holds every cached final date in between — a few isolated
    bars the provider dropped aside, never a run of sessions. Otherwise the
    old, coherent rows stay and the symbol is downloaded again on the next
    refresh (the decision waits for it).

    A provider whose history really changed (it dropped a few early or
    missing bars for good) keeps serving that same history, extended by each
    new session. Once the identical history (its start, and the runs of
    sessions it lacks) has been served for a day and has grown by a session
    since, it is accepted — if it drops at most 2% of the cached sessions and
    no more than 20. A bad response served unchanged (a weekend), a rolling
    "latest rows" truncation, or anything dropping more is never taken
    automatically: only the user can (by rebuilding the cache). ``memory``
    (symbol -> the refused history's shape, when it was first seen, where it
    ended then and now, what is wrong, and whether only the user can resolve
    it) is updated in place.
    """
    if replacement.empty:
        return replacement
    keep = []
    now = _utcnow()
    final = cache[final_mask(cache).to_numpy()]
    for sym, rows in replacement.groupby("symbol"):
        cached = final[final["symbol"] == sym]
        if cached.empty:
            keep.append(sym)
            memory.pop(sym, None)
            continue
        first, last, newest = rows["date"].min(), rows["date"].max(), cached["date"].max()
        if last < newest:
            # short at the end: the cache doesn't move while this is refused,
            # so a later download reaches it — never accepted as is. Still a
            # refusal: the decision waits for the symbol meanwhile
            entry = memory.setdefault(sym, {
                "problem": f"ends {last.date()}, before the newest cached close {newest.date()}",
                "manual": False})
            entry["last"] = max(str(entry.get("last", "")), str(last.date()))
            log.warning("full history for %s ends %s, before the newest cached close %s: "
                        "keeping the cache, will retry", sym, last.date(), newest.date())
            continue
        inside = cached.loc[cached["date"] >= first, "date"].sort_values()
        lacking = (~inside.isin(rows["date"])).to_numpy()
        missing, run = int(lacking.sum()), _longest_run(lacking)
        oldest = cache.loc[cache["symbol"] == sym, "date"].min()
        if first > oldest + REPLACE_SLACK:
            problem = f"starts {first.date()}, after the cached history ({oldest.date()})"
        elif run > 1 or missing > max(2, 0.002 * len(inside)):
            problem = f"lacks {missing} cached sessions (up to {run} in a row)"
        else:
            keep.append(sym)
            memory.pop(sym, None)
            continue
        dropped = len(cached) - len(inside) + missing     # cached final sessions it loses
        manual = dropped > min(MAX_AUTO_DROP * len(cached), MAX_AUTO_DROP_SESSIONS)
        # its shape: where it starts, and the runs of sessions it lacks (an
        # isolated stray bar is tolerated, and may differ from one try to the next)
        runs = inside[_in_runs(lacking)]
        shape = f"{first.date()}|" + hashlib.sha1(
            ",".join(d.strftime("%Y-%m-%d") for d in runs).encode()).hexdigest()[:12]
        seen = memory.get(sym)
        grown_from = (seen or {}).get("grown_from", (seen or {}).get("last", ""))
        if (seen and seen.get("shape") == shape and str(last.date()) > grown_from
                and now - pd.Timestamp(seen["since"]) >= PERSISTENT_AFTER and not manual):
            log.warning("full history for %s %s, as it has since %s: accepting the "
                        "provider's history", sym, problem, seen["since"][:16])
            keep.append(sym)
            memory.pop(sym)
            continue
        if not seen or seen.get("shape") != shape:
            memory[sym] = {"shape": shape, "since": now.isoformat(),
                           "grown_from": str(last.date())}
        if manual:
            problem += (f", dropping {dropped} of the {len(cached)} cached sessions (more "
                        f"than {MAX_AUTO_DROP:.0%} or {MAX_AUTO_DROP_SESSIONS} is never "
                        "accepted automatically)")
        memory[sym].update(problem=problem, manual=manual, last=str(last.date()))
        log.warning("full history for %s %s: keeping the cache, will retry%s", sym, problem,
                    "; if the provider's history really changed, delete the price cache to "
                    "download it afresh" if manual else "")
    return replacement[replacement["symbol"].isin(keep)]


def refused_histories(cache_path: Path) -> dict[str, dict]:
    """Symbols whose full-history download is being refused (their cached
    rows are kept, so they get no new closes meanwhile): what is wrong
    (``problem``), the provider's newest bar (``last``) and whether only
    rebuilding the cache can resolve it (``manual``)."""
    return _read_memory(cache_path)


def _unchecked(cache: pd.DataFrame, fresh: pd.DataFrame) -> set[str]:
    """Symbols whose re-fetched rows share no date with a cached final close:
    nothing to check the provider's basis against (a symbol with no final
    close cached yet has nothing to check, and is fine)."""
    if fresh.empty or cache.empty:
        return set()
    final = cache[final_mask(cache).to_numpy()]
    both = final[["date", "symbol"]].merge(fresh[["date", "symbol"]], on=["date", "symbol"])
    return (set(fresh["symbol"]) & set(final["symbol"])) - set(both["symbol"])


def _in_runs(flags) -> list[bool]:
    """Which flags belong to a run of two or more."""
    out = [False] * len(flags)
    start = None
    for i, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > 1:
                out[start:i] = [True] * (i - start)
            start = None
    return out


def _longest_run(flags) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def _memory_path(cache_path: Path) -> Path:
    return cache_path.with_name(cache_path.stem + ".coverage.json")


def _read_memory(cache_path: Path) -> dict:
    try:
        return json.loads(_memory_path(cache_path).read_text())
    except (OSError, ValueError):
        return {}


def _write_memory(memory: dict, cache_path: Path) -> None:
    path = _memory_path(cache_path)
    if not memory:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(memory, sort_keys=True))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _refresh(symbols: list[str], cache_path: Path) -> pd.DataFrame:
    cache = _read_cache(cache_path)
    memory = None
    if cache is None or cache.empty:
        _write_memory({}, cache_path)   # rebuilt from scratch: nothing is refused
        merged = _stamped(fetch_history(symbols))
    else:
        if "fetched_at" not in cache:
            cache = cache.assign(fetched_at=pd.Series(pd.NaT, index=cache.index,
                                                      dtype="datetime64[ns, UTC]"))
        memory = _read_memory(cache_path)   # refused full downloads, by symbol
        for sym in [s for s in memory if s not in symbols]:
            memory.pop(sym)                 # no longer refreshed: nothing to wait for
        present = set(cache["symbol"])
        # full history for new symbols, and for any symbol still holding rows
        # cached before fetch stamps existed (appended across dividend
        # adjustments) — retried on every refresh until its download succeeds
        legacy = set(cache.loc[cache["fetched_at"].isna(), "symbol"])
        full = sorted(s for s in symbols if s not in present or s in legacy)
        incremental = [s for s in symbols if s in present and s not in legacy]
        if legacy & set(symbols):
            log.warning("re-downloading full history for %s (cached before fetch stamps)",
                        ", ".join(sorted(legacy & set(symbols))))
        replacements = [_stamped(fetch_history(full))] if full else []
        requested = set(full) & present        # full downloads that must replace rows
        newest_bar: dict[str, pd.Timestamp] = {}   # the provider's newest bar, by symbol
        fresh = pd.DataFrame()
        if incremental:
            # re-fetch from before each symbol's newest *final* close: a missing
            # close (yesterday's, while today's partial row is cached) is always
            # retried, and the overlap's final rows reveal changed history.
            # Decided in market time: the Mac's own clock may be in another zone
            sub = cache[cache["symbol"].isin(incremental)]
            newest = sub.groupby("symbol")["date"].max()
            newest_final = sub[final_mask(sub).to_numpy()].groupby("symbol")["date"].max()
            start = newest_final.reindex(newest.index).fillna(newest).min()
            now_et = pd.Timestamp.now(tz=MARKET_TZ)
            if start < now_et.normalize().tz_localize(None) or now_et.hour >= 16:
                fresh = _stamped(fetch_history(
                    incremental, start=(start - OVERLAP).strftime("%Y-%m-%d")))
                if len(fresh):
                    newest_bar = fresh.groupby("symbol")["date"].max().to_dict()
                # rows with no cached final close to compare against could sit
                # on another basis (a dividend, a split): never appended
                unchecked = _unchecked(cache, fresh)
                if unchecked:
                    log.warning("no cached close to check %s's new rows against: not "
                                "appending them, will retry", ", ".join(sorted(unchecked)))
                    fresh = fresh[~fresh["symbol"].isin(unchecked)]
                changed = _changed_history(cache, fresh)
                for sym in set(fresh["symbol"]) - set(changed):
                    memory.pop(sym, None)       # checked: the provider agrees with the cache
                # one that couldn't be checked gets the guarded full download too
                again = sorted(set(changed) | unchecked)
                if again:
                    if changed:
                        log.info("history changed for %s (dividend, split or correction): "
                                 "downloading it afresh", ", ".join(changed))
                    replacements.append(_stamped(fetch_history(again)))
                    requested |= set(again)
                    # until a full download lands, keep the old rows as they
                    # are: never append the new basis onto the old one
                    fresh = fresh[~fresh["symbol"].isin(changed)]
        replacements = [_covering(r, cache, memory) for r in replacements]
        replaced = set().union(*(set(r["symbol"]) for r in replacements)) if replacements \
            else set()
        for sym in requested - replaced:
            # refused, short, or empty: the symbol is held at its cached rows,
            # so the decision waits for it while the provider still prints it
            entry = memory.setdefault(sym, {"problem": "came back empty", "manual": False})
            if sym in newest_bar:
                entry["last"] = max(str(entry.get("last", "")), str(newest_bar[sym].date()))
        frames = [cache[~cache["symbol"].isin(replaced)], fresh, *replacements]
        merged = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    if "fetched_at" in merged:
        merged["fetched_at"] = pd.to_datetime(merged["fetched_at"], utc=True)
    merged = (
        merged.drop_duplicates(subset=["date", "symbol"], keep="last")
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    _write_cache(merged, cache_path)
    if memory is not None:
        _write_memory(memory, cache_path)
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
