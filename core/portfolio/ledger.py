"""Trade ledger: SQLite-backed FIFO lot accounting and day-trade detection.

Tables (DESIGN.md section 7):
  trades    — immutable trade rows (manual, CSV, or app-suggested; all count)
  lots      — open-lot FIFO state, decremented as sells consume them
  realized  — closed lots with P&L and short/long-term tax tagging
  snapshots — daily portfolio value for the equity curve
  universe  — membership + status for the GUI-managed universe (section 3.1)
  settings  — small key/value store (cash balance, alert preferences) so
              unattended jobs see the same state as the browser

Quantities are REAL throughout: Robinhood positions are fractional shares.
"""

from __future__ import annotations

import functools
import json
import math
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

LONG_TERM_DAYS = 365
_QTY_EPS = 1e-9
# a shortfall beyond the cash under this, or under the rounding a record says its
# prices may put the cash off by (an average price shown to the cent, on a buy that
# spends all the cash), is rounding, not a debt: cash just stops at $0 — for records
# that say whose they are (an alert's), once what they leave together says so: until
# then the shortfall is kept for their next record (_move_cash)
_ROUNDING = 1.0
# less than this left short isn't kept: the cash is in cents
_HALF_CENT = 0.005

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    quantity REAL NOT NULL CHECK (quantity > 0),
    price REAL NOT NULL CHECK (price >= 0),
    executed_at TEXT NOT NULL,           -- ISO date or datetime
    source TEXT NOT NULL DEFAULT 'manual',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS lots (
    id INTEGER PRIMARY KEY,
    trade_id INTEGER NOT NULL REFERENCES trades(id),
    symbol TEXT NOT NULL,
    quantity_open REAL NOT NULL,
    quantity_remaining REAL NOT NULL,
    price REAL NOT NULL,
    opened_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lots_fifo ON lots(symbol, opened_at, id);
CREATE TABLE IF NOT EXISTS realized (
    id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    quantity REAL NOT NULL,
    open_price REAL NOT NULL,
    close_price REAL NOT NULL,
    opened_at TEXT NOT NULL,
    closed_at TEXT NOT NULL,
    pnl REAL NOT NULL,
    term TEXT NOT NULL CHECK (term IN ('short', 'long'))
);
CREATE TABLE IF NOT EXISTS snapshots (
    date TEXT PRIMARY KEY,
    total_value REAL NOT NULL,
    cash REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS universe (
    symbol TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'provisional', 'retired', 'insufficient-history')),
    proxy_symbol TEXT,
    added_at TEXT NOT NULL DEFAULT (datetime('now')),
    retired_at TEXT,
    last_fit_at TEXT,
    notes TEXT
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class LedgerChanged(ValueError):
    """The trades changed since the caller looked: a stale form, a retried
    request, or auto-record racing a fill entered by hand."""


class CashChanged(LedgerChanged):
    """Cash moved since the caller planned against it."""


class CashReconciled(LedgerChanged):
    """Your brokerage's cash was set (a cash edit, a hold settled, a sync
    with cash, fills recorded with it) since the revision a caller would move
    it from: that balance may already include what the move adds. ``set_at``:
    when (cash_set_at), None if that isn't known (older code's set)."""

    def __init__(self, message: str, set_at: datetime | None = None):
        super().__init__(message)
        self.set_at = set_at


class OversellError(ValueError):
    """A sell beyond the open position (no shorting in v1)."""

    def __init__(self, symbol: str, quantity: float, day: str, open_qty: float,
                 trade_id: int | None = None):
        super().__init__(f"sell of {quantity} {symbol} on {day} exceeds open position "
                         f"of {open_qty}")
        self.symbol, self.day, self.trade_id = symbol, day, trade_id


_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


_YEAR_FIRST = re.compile(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")
_COMPACT = re.compile(r"(\d{4})(\d{2})(\d{2})$")
_US_DATE = re.compile(r"(\d{1,2})([/-])(\d{1,2})\2(\d{4}|\d{2})(?:[ T,]+(\S.*))?$")
_MONTH_NAME = re.compile(r"[A-Za-z]{3}")
_NUMBER = re.compile(r"\d+")
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*[AaPp]\.?[Mm]\.?)?"
                    r"|\b\d{1,2}\s*[AaPp]\.?[Mm]\.?(?![A-Za-z])")


def _names_a_year(text: str) -> bool:
    """Does a month-name date carry a year — not just a day and a time? A
    4-digit year (1900-2099), or a day and a two-digit year (20-Feb-26)."""
    numbers = _NUMBER.findall(_CLOCK.sub(" ", text))
    return (any(len(n) == 4 and 1900 <= int(n) <= 2099 for n in numbers)
            or (len(numbers) == 2 and all(len(n) <= 2 for n in numbers)))


def _full_year(year: str) -> int:
    """A two-digit year as POSIX reads one: 69-99 are 19xx, 00-68 20xx."""
    value = int(year)
    if len(year) == 2:
        value += 1900 if value >= 69 else 2000
    return value


def _iso_when(value) -> str:
    """A trade's date (or date and time) in ISO 8601: what SQLite's date() and
    FIFO's date order read. Accepts a date/datetime; ISO or another year-first
    date (2026-02-20, 2026/02/20, 20260220, with or without a time); a US date
    (2/20/2026, 2-20-26, optionally with a time, "2/20/2026, 3:30 PM"); or one
    with a month name and a year (Feb 20, 2026; 20-Feb-26). Anything else is
    refused rather than guessed: a day-first date (20/02/2026), a year-less
    one (2/20, Feb 20, Mar 3 10:00 AM), a dotted one (05.02.2026)."""
    if isinstance(value, (datetime, date)):   # pd.Timestamp too: nothing to guess
        ts = pd.Timestamp(value)
    else:
        text = "" if value is None else str(value).strip()
        ts = pd.NaT
        try:
            if _YEAR_FIRST.match(text):
                ts = pd.Timestamp(text)
            elif match := _COMPACT.match(text):
                ts = pd.Timestamp(year=int(match[1]), month=int(match[2]), day=int(match[3]))
            elif match := _US_DATE.match(text):
                month, _sep, day, year, clock = match.groups()
                ts = pd.Timestamp(year=_full_year(year), month=int(month), day=int(day))
                if clock:
                    ts = pd.Timestamp(f"{ts.date().isoformat()} {clock}")
            elif _MONTH_NAME.search(text) and _names_a_year(text):
                ts = pd.Timestamp(text)
        except (ValueError, TypeError, OverflowError):
            ts = pd.NaT
        if pd.isna(ts):
            raise ValueError(f"unreadable date {text!r} (use YYYY-MM-DD or M/D/YYYY)")
    if pd.isna(ts) or not 1900 <= ts.year <= 2099:   # a parser's year 1 is no trade date
        raise ValueError(f"unreadable date {value!r}")
    if ts.tzinfo is not None:  # the date as written (a picker's UTC midnight stays that day)
        ts = ts.tz_localize(None)
    return ts.date().isoformat() if ts == ts.normalize() else ts.isoformat()


def _stored_when(value) -> str | None:
    """A stored executed_at as an ISO stamp. Rows stored before dates were
    normalized may hold anything the old code accepted (2/20/2026, even a
    day-first 20/02/2026): read leniently, as it did — never refused or sorted
    first. None only if nothing can read it."""
    text = str(value)
    if len(text) == 10 and _ISO_DAY.match(text):
        return text
    try:
        return _iso_when(text)
    except ValueError:
        pass
    try:
        ts = pd.Timestamp(text)
    except (ValueError, TypeError, OverflowError):
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.date().isoformat() if ts == ts.normalize() else ts.isoformat()


def _day_of(value) -> str | None:
    """The ISO day of a stored executed_at (None if nothing can read it)."""
    text = str(value)
    if _ISO_DAY.match(text):
        return text[:10]
    stamp = _stored_when(text)
    return stamp[:10] if stamp else None


def _utc_stamp(when: datetime) -> str:
    """A time as a trade row's created_at holds it: UTC, to the second."""
    return when.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")


def _slot(stamp: str, side: str) -> tuple:
    """Where a trade falls within its day in a replay: by time where it is
    known. An untimed trade can't be placed among timed ones, so a buy without
    a time opens its day and a sale without one closes it (FIFO then can't go
    short, and a sale still takes the oldest lots)."""
    clock = stamp[11:]
    if clock:
        return (1, clock, side != "buy")
    return (0 if side == "buy" else 2, "", False)


def _replay_key(row) -> tuple:
    """Where a recorded trade falls in a replay: its day, its slot in the day
    (see _slot), then the order it was recorded in."""
    stamp = _stored_when(row["executed_at"]) or ""
    return (stamp[:10], _slot(stamp, row["side"]), row["id"])


def _clean_trade(symbol, side, quantity, price, executed_at) -> tuple:
    """One trade row validated and normalized (raises ValueError saying why)."""
    if symbol is None or (not isinstance(symbol, str) and pd.isna(symbol)) \
            or not str(symbol).strip():
        raise ValueError("no symbol")
    act = str(side).strip().lower()
    if act not in ("buy", "sell"):
        raise ValueError(f"side must be buy or sell, not {side!r}")
    try:
        qty, px = float(quantity), float(price)
    except (TypeError, ValueError):
        raise ValueError("quantity and price must be numbers") from None
    if not (math.isfinite(qty) and qty > 0):
        raise ValueError(f"quantity must be a positive number, not {quantity}")
    if not (math.isfinite(px) and px >= 0):
        raise ValueError(f"price must be a number of at least 0, not {price}")
    return str(symbol).strip().upper(), act, qty, px, _iso_when(executed_at)


def _serialized(method):
    """Run the method holding the ledger's lock.

    One sqlite3 connection is shared by the API's worker threads and the
    background jobs, and a transaction belongs to the connection, not the
    thread: without this, any thread's commit could commit another thread's
    half-finished work (e.g. a cash update landing between a Robinhood
    import's delete and its replay). Every public operation therefore runs as
    one complete, uninterleaved transaction scope: if the outermost call
    fails, whatever it left uncommitted is rolled back before the lock is
    released (so no other caller's commit can persist half of it, and the
    database's write lock isn't held open). Re-entrant, so methods can call
    each other.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            self._depth += 1
            try:
                return method(self, *args, **kwargs)
            except BaseException:
                if self._depth == 1:
                    try:
                        if self._conn.in_transaction:
                            self._conn.rollback()
                    except sqlite3.ProgrammingError:  # connection already closed
                        pass
                raise
            finally:
                self._depth -= 1
    return wrapper


@dataclass(frozen=True)
class DayTrade:
    symbol: str
    date: str  # trading date (YYYY-MM-DD) the round trip closed


class Ledger:
    def __init__(self, path: Path | str = ":memory:"):
        self._lock = threading.RLock()
        self._depth = 0   # nesting of _serialized calls (only touched under the lock)
        # when a trade is recorded: each row's created_at (_written_now) — the
        # real clock, or a test's
        self.clock = lambda: datetime.now(UTC)
        if str(path) != ":memory:":
            # fresh clones have no data/ yet (it's gitignored)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: FastAPI runs sync endpoints on a threadpool;
        # sqlite serializes writes internally and our write volume is tiny.
        # timeout: the background scheduler and a CLI run may write at once.
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._normalize_stored_dates()

    _ODD_DATES = (("trades", "executed_at"), ("lots", "opened_at"),
                  ("realized", "opened_at"), ("realized", "closed_at"))

    def _normalize_stored_dates(self) -> None:
        """Rewrite, once and in one transaction, every date older versions
        stored in another form than the canonical ISO one: as given
        (2/20/2026, 11/10/2026 3:30 PM), or with a UTC offset
        (2026-11-10T19:00:00-05:00, which SQLite's date() reads as Nov 11).
        A Robinhood import's replaced range, "anything recorded after this
        alert" and FIFO's lot order all missed or misplaced them. The trades
        are the same trades: their change counter doesn't move."""
        def odd():
            out = []
            for table, column in self._ODD_DATES:
                for r in self._conn.execute(
                        f"SELECT id, {column} AS value FROM {table}"   # fixed names, not input
                        f" WHERE {column} IS NOT NULL"):
                    stamp = _stored_when(r["value"])
                    if stamp is not None and stamp != r["value"]:
                        out.append((table, column, r["id"], stamp))
            return out
        if not odd():
            return
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            rewrote = False
            for table, column, row_id, stamp in odd():   # again, under the write lock
                self._conn.execute(f"UPDATE {table} SET {column} = ? WHERE id = ?",
                                   (stamp, row_id))
                rewrote = True
            if rewrote:
                # older code ran FIFO in the raw text's order (1/5/2026 before
                # 12/15/2025), so its lots and realized P&L may pair the wrong
                # sales and buys: rebuild them in true date order. A history
                # that can't replay keeps them, and every fill replays until it can
                self._conn.execute("SAVEPOINT redate")
                try:
                    self._replay()
                except OversellError:
                    self._conn.execute("ROLLBACK TO redate")
                    self._write_setting("needs_replay", "1")
                self._conn.execute("RELEASE redate")
        except Exception:
            self._conn.rollback()
            raise
        self._conn.commit()

    @_serialized
    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ trades

    @_serialized
    def record_trade(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        executed_at: str,
        source: str = "manual",
    ) -> int:
        """Record a trade and update FIFO state. Returns the trade id.

        Sells beyond the open position are rejected (no shorting in v1).
        """
        return self.record_trades([(symbol, side, quantity, price, executed_at)], source)[0]

    @_serialized
    def record_trades(self, rows, source: str = "manual", cash_delta: float | None = None,
                      expected_version: int | None = None,
                      expected_cash: float | None = None,
                      settings: dict[str, str] | None = None,
                      expected_settings: dict[str, str | None] | None = None,
                      rounding: float = 0.0, *, cash: float | None = None,
                      expected_owed: float | None = None,
                      expected_cash_version: int | None = None,
                      cash_not_set_since: int | None = None,
                      fills_from: datetime | None = None,
                      carry: str | None = None) -> list[int]:
        """Record several trades, in the given order, as one transaction: all
        of them or — if any is rejected, e.g. an oversell — none.

        The write transaction is taken *before* anything is read (BEGIN
        IMMEDIATE: writers in other processes wait), so within it this can
        refuse if the trades changed since ``expected_version``
        (LedgerChanged) and move cash by ``cash_delta`` from its current
        value (_move_cash: never below $0, what's beyond it owed — past
        ``rounding``, how far the prices may put the cash off, e.g. half a cent
        a share of an alert's fills, at average prices shown to the cent; within
        it, for the records ``carry`` names — an alert's — kept for their next
        record, carried_shortfall): concurrent
        submissions can neither lose a cash update nor book the same fills
        twice. Or, instead of moving it, set the cash to ``cash``: your
        brokerage's balance with these fills in it (it settles what's owed).
        ``expected_settings`` refuses
        likewise if any of these settings changed (None: unset) — e.g. a
        brokerage sync that moved no trade. ``expected_cash`` refuses
        (CashChanged) if cash moved since a plan was funded from it, and
        ``expected_owed`` likewise if what's owed did (a plan funded from the
        cash less what's owed: setting the cash settles what's owed, even
        when it leaves the cash as it was); ``expected_cash_version`` if the
        cash was written at all since that revision (cash_version: a form
        filled against it is stale); and ``cash_not_set_since``
        (CashReconciled) if your brokerage's cash was set after that revision
        (cash_set_version) — a balance that may already include the fills a
        move would add — unless it was set before ``fills_from``, when those
        fills could first be made (cash_set_at: a set whose time isn't known
        may have been after). Trades
        dated before existing ones are placed by replaying FIFO over the whole
        history (a historical oversell is refused). ``settings`` are written in
        the same transaction (what booked these, for recovery after a crash).
        Each recorded trade advances the change counter by one.
        """
        if cash is not None and cash_delta is not None:
            raise ValueError("set the cash or move it, not both")
        if cash is not None and not (math.isfinite(cash) and cash >= 0):
            raise ValueError("cash cannot be negative")
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._expect(expected_version, expected_cash, expected_settings,
                         owed=expected_owed, cash_version=expected_cash_version,
                         not_set_since=cash_not_set_since, fills_from=fills_from)
            ids = self._insert_rows(rows, source)
            if cash_delta is not None:
                self._move_cash(float(cash_delta), float(rounding), carry)
            elif cash is not None:
                self._write_cash(cash)
            for key, value in (settings or {}).items():
                self._write_setting(key, value)
        except Exception:
            self._conn.rollback()
            raise
        self._conn.commit()
        return ids

    def _move_cash(self, delta: float, rounding: float = 0.0,
                   carry: str | None = None) -> None:
        """Inside the caller's write transaction: move cash by ``delta``.
        Cash never goes below $0; what a buy costs beyond it is owed
        (cash_owed), and the next cash recorded pays that first — so a buy
        recorded before the sale that paid for it comes out right. A
        shortfall under $1 (_ROUNDING), or under ``rounding`` (how far the
        prices may put the cash off: the caller's to say, e.g. for all of an
        alert's legs so far), is rounding, not owed: cash stops at $0. Past
        it, all of it is owed.

        For the records ``carry`` names (an alert's) the rounding is said of
        what they leave together, not of one record's part: a shortfall
        within it isn't owed — cash shows $0, nothing is held or sized for it,
        and no one else's record pays it — but it is kept for them
        (carried_shortfall), and their next record that moves cash starts
        from it. A later leg that pays for it then comes out as in one go,
        and one that adds to it past the rounding owes all of it. What their
        last record leaves within it stays rounding; setting the cash
        (_write_cash) settles it. Every move is a write of the cash
        (cash_version)."""
        carried = self._carried()
        short = carried.pop(carry, 0.0) if carry else 0.0
        cash = self.cash - self.cash_owed - short + delta
        owed = -cash if -cash >= max(_ROUNDING, rounding) else 0.0
        if carry and not owed and -cash >= _HALF_CENT:
            carried[carry] = -cash
        self._write_setting("cash", repr(max(cash, 0.0)))
        if owed or self.cash_owed:
            self._write_setting("cash_owed", repr(owed))
        self._write_carried(carried)
        self._bump_cash_version(set_=False)

    def _write_cash(self, value: float, at: datetime | None = None) -> None:
        """Inside the caller's write transaction: set the cash — your
        brokerage's, which settles anything owed, and any shortfall kept for
        an alert's records. A set of the cash (cash_set_version), stamped
        with when it was made (cash_set_at): ``at``, a snapshot's own time,
        else now on the ledger's clock."""
        self._write_setting("cash", repr(float(value)))
        if self.cash_owed:
            self._write_setting("cash_owed", repr(0.0))
        self._write_carried({})
        self._bump_cash_version(set_=True)
        when = (at or self.clock()).astimezone(UTC).isoformat(timespec="seconds")
        self._write_setting("cash_set_at", json.dumps(
            {"version": self.cash_set_version(), "at": when}))

    def _carried(self) -> dict[str, float]:
        """The shortfalls kept within rounding, by whose records left them
        (_move_cash's ``carry``): none in a ledger no record kept one in."""
        try:
            kept = json.loads(self.get_setting("cash_carried") or "{}")
        except ValueError:
            return {}
        return ({str(k): float(v) for k, v in kept.items()}
                if isinstance(kept, dict) else {})

    def _write_carried(self, carried: dict[str, float]) -> None:
        """Inside the caller's write transaction: keep these shortfalls
        (written only when they change: a ledger that never kept one stays
        without the setting)."""
        if carried != self._carried():
            self._write_setting("cash_carried", json.dumps(carried, sort_keys=True))

    def _bump_cash_version(self, set_: bool) -> None:
        """Count a write of the cash, inside the caller's transaction: every
        set and every move, whatever amount (the same amount saved again
        still settles what's owed). A set — your brokerage's balance — also
        becomes the cash's latest set revision (cash_set_version): a balance
        that may include fills made before it."""
        version = self.cash_version() + 1
        self._write_setting("cash_version", str(version))
        if set_:
            self._write_setting("cash_set_version", str(version))

    def _expect(self, version: int | None, cash: float | None,
                settings: dict[str, str | None] | None, *, owed: float | None = None,
                cash_version: int | None = None,
                not_set_since: int | None = None,
                fills_from: datetime | None = None) -> None:
        """Inside the caller's write transaction: refuse (LedgerChanged) if
        the trades changed since ``version``, or any of ``settings`` (None:
        unset); (CashChanged) if cash moved since ``cash``, what's owed since
        ``owed``, or the cash was written at all since revision
        ``cash_version``; or (CashReconciled) if your brokerage's cash was set
        after revision ``not_set_since`` — and, given ``fills_from``, not
        known to have been set before then."""
        if version is not None and self.trades_version() != version:
            raise LedgerChanged(
                "trades were recorded since this was computed; reload and check "
                "before recording again")
        for key, value in (settings or {}).items():
            if self.get_setting(key) != value:
                raise LedgerChanged(f"{key} changed since this was planned")
        if cash is not None and abs(self.cash - cash) > 0.005:
            raise CashChanged("cash changed since this was planned")
        if owed is not None and abs(self.cash_owed - owed) > 0.005:
            raise CashChanged("what's owed changed since this was planned")
        if cash_version is not None and self.cash_version() != cash_version:
            raise CashChanged(
                "the cash was changed since this was read (another tab, a sync or the "
                "scheduled job); reload and check before recording again")
        if not_set_since is not None and self.cash_set_version() > not_set_since:
            at = self.cash_set_at()
            if not (fills_from is not None and at is not None and at < fills_from):
                raise CashReconciled(
                    "your brokerage's cash was set since this was computed, so it may "
                    "already include what this would add", set_at=at)

    def _insert_rows(self, rows, source: str) -> list[int]:
        """Insert trades inside the caller's transaction, each validated and
        dated in ISO first. Rows in order and stamped at or after every
        recorded trade (a same-day fill too, unless that day's trades carry
        later times) extend FIFO incrementally; anything else — a backdated
        fill — is placed by replaying the whole history in date order, so lots
        and realized P&L come out as if it had been recorded on time."""
        clean = []
        for n, row in enumerate(rows, start=1):
            try:
                clean.append(_clean_trade(*row))
            except ValueError as exc:
                symbol, side, quantity, _price, at = row
                what = f"{symbol} {side} {quantity} on {at}"
                raise ValueError(f"row {n} ({what}): {exc}" if len(rows) > 1
                                 else f"{what}: {exc}") from exc
        if not clean:
            return []
        # in the replay's own order (day, then slot: see _slot), rows that
        # fall after every recorded trade simply append; anything else replays
        keys = [(at[:10], _slot(at, side)) for _sym, side, _qty, _px, at in clean]
        tail = self._latest_slot()
        # a raw date, or a history re-dated at open that couldn't replay,
        # keeps every fill on the replay path until a replay succeeds
        replay_first = self._conn.execute(
            "SELECT 1 FROM trades WHERE date(executed_at) IS NULL UNION ALL"
            " SELECT 1 FROM settings WHERE key = 'needs_replay' LIMIT 1").fetchone()
        if not replay_first and keys == sorted(keys) and (tail is None or keys[0] >= tail):
            return [self._insert_trade(*row, source) for row in clean]
        ids = []
        for symbol, side, quantity, price, executed_at in clean:
            ids.append(self._conn.execute(
                "INSERT INTO trades (symbol, side, quantity, price, executed_at, source,"
                " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (symbol, side, quantity, price, executed_at, source,
                 self._written_now())).lastrowid)
            self._bump_trades_version()
        try:
            self._replay()
        except OversellError as exc:
            if exc.trade_id in ids:
                raise
            if not self._replays_cleanly(without=set(ids)):
                raise ValueError(
                    f"{exc}: that trade, recorded out of order, fails when the history is "
                    "replayed in date order to place this fill. Correct it (or re-import "
                    "its dates), then record this fill.") from exc
            raise ValueError(
                f"{exc} once this backdated fill is placed in date order: it uses shares "
                "that later sale needed.") from exc
        return ids

    def _replays_cleanly(self, without: set[int]) -> bool:
        """Would the recorded history, minus ``without``, replay in date order
        without a sale outrunning its position? (quantities only)"""
        rows = [r for r in self._conn.execute(
            "SELECT id, symbol, side, quantity, executed_at FROM trades").fetchall()
            if r["id"] not in without]
        rows.sort(key=_replay_key)
        held: dict[str, float] = {}
        for r in rows:
            have = held.get(r["symbol"], 0.0)
            if r["side"] == "sell" and r["quantity"] > have + _QTY_EPS:
                return False
            held[r["symbol"]] = have + (r["quantity"] if r["side"] == "buy" else -r["quantity"])
        return True

    def _latest_slot(self) -> tuple | None:
        """Where the last recorded trade falls in a replay: (day, slot)."""
        day = self._conn.execute(
            "SELECT MAX(date(executed_at)) AS d FROM trades").fetchone()["d"]
        if day is None:
            return None
        return max((day, _slot(_stored_when(r["executed_at"]) or day, r["side"]))
                   for r in self._conn.execute(
                       "SELECT executed_at, side FROM trades WHERE date(executed_at) = ?",
                       (day,)))

    def _insert_trade(self, symbol, side, quantity, price, executed_at, source) -> int:
        """record_trade without the commit (lets callers batch atomically)."""
        symbol = symbol.upper()
        cur = self._conn.execute(
            "INSERT INTO trades (symbol, side, quantity, price, executed_at, source,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (symbol, side, quantity, price, executed_at, source, self._written_now()),
        )
        self._apply_fifo(cur.lastrowid, symbol, side, quantity, price, executed_at)
        self._bump_trades_version()
        return cur.lastrowid

    def _bump_trades_version(self) -> None:
        """Count every change to the trades table, inside the caller's
        transaction: "was anything recorded since X?" must not depend on the
        dates people type in (fills recorded on the alert's own evening are
        dated that day) or on row ids, which SQLite reuses after deletes."""
        self._conn.execute(
            "INSERT INTO settings (key, value) VALUES ('trades_version', '1')"
            " ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1,"
            " updated_at = datetime('now')")

    def _written_now(self) -> str:
        """When a trade row is written (created_at): UTC, to the second, as
        SQLite's datetime('now') wrote it before."""
        return _utc_stamp(self.clock())

    @_serialized
    def trades_version(self) -> int:
        """Monotonic counter of trade inserts and replacements."""
        row = self._conn.execute(
            "SELECT value FROM settings WHERE key = 'trades_version'").fetchone()
        return int(row["value"]) if row else 0

    @_serialized
    def cash_version(self) -> int:
        """The cash's revision: a monotonic counter of its writes — every set
        (a cash edit, a hold settled, a sync with cash, fills recorded with
        your brokerage's cash) and every move by fills' cash (Record as
        executed, auto-record). 0 on a ledger older code last wrote the cash
        of: what it wrote wasn't counted."""
        return int(self.get_setting("cash_version", "0") or 0)

    @_serialized
    def cash_set_version(self) -> int:
        """The revision at which your brokerage's cash was last set (0: never,
        since revisions are counted). A balance set after an alert was
        computed may already include its fills."""
        return int(self.get_setting("cash_set_version", "0") or 0)

    @_serialized
    def cash_set_at(self) -> datetime | None:
        """When your brokerage's cash was last set (UTC): a balance set
        before an alert's fills could be made can't include them. None if
        that isn't known: never set, or last set by older code, which noted
        no time (a stamp left by an earlier set is that set's)."""
        try:
            stamp = json.loads(self.get_setting("cash_set_at") or "null")
            if isinstance(stamp, dict) and stamp.get("version") == self.cash_set_version():
                return datetime.fromisoformat(stamp["at"])
        except (ValueError, TypeError, KeyError):
            pass
        return None

    def _apply_fifo(self, trade_id, symbol, side, quantity, price, executed_at) -> None:
        if side == "sell":
            open_qty = self.position_quantity(symbol)
            if quantity > open_qty + _QTY_EPS:
                raise OversellError(symbol, quantity, str(executed_at)[:10], open_qty,
                                    trade_id)
            self._consume_lots_fifo(symbol, quantity, price, executed_at)
        else:
            self._conn.execute(
                "INSERT INTO lots (trade_id, symbol, quantity_open, quantity_remaining,"
                " price, opened_at) VALUES (?, ?, ?, ?, ?, ?)",
                (trade_id, symbol, quantity, quantity, price, executed_at),
            )

    @_serialized
    def replace_trades(self, frame: pd.DataFrame, start: str, end: str,
                       source: str = "robinhood") -> dict:
        """Make ``frame`` the record for trades dated ``start``..``end``.

        Every ledger trade in that date range (whatever recorded it: manual
        entry, Record-as-executed, auto-record, sync, an earlier import) is
        replaced by the frame's rows, then lots and realized P&L are rebuilt
        by replaying the whole history FIFO. Atomic: if the replay fails (the
        file sells shares the earlier history doesn't have) nothing changes.
        """
        required = {"symbol", "side", "quantity", "price", "executed_at"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN IMMEDIATE")
        try:
            removed = self._conn.execute(
                "DELETE FROM trades WHERE date(executed_at) BETWEEN date(?) AND date(?)",
                (start, end)).rowcount
            for row in frame.itertuples(index=False):
                self._conn.execute(
                    "INSERT INTO trades (symbol, side, quantity, price, executed_at, source,"
                    " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (str(row.symbol).upper(), row.side, float(row.quantity),
                     float(row.price), str(row.executed_at), source, self._written_now()))
            self._bump_trades_version()
            try:
                self._replay()
            except OversellError as exc:
                later = self._conn.execute(
                    "SELECT MAX(date(executed_at)) AS d FROM trades WHERE date(executed_at) >"
                    " date(?) AND source != ?", (end, source)).fetchone()["d"]
                if later is None or exc.day <= str(end)[:10]:
                    raise
                raise ValueError(
                    f"{exc}. Trades recorded in the app after {end} (through {later}) were "
                    f"sized on the history this file replaces: export through {later} so "
                    "they are replaced too. Nothing was changed.") from exc
        except Exception:
            self._conn.rollback()
            raise
        self._conn.commit()
        return {"replaced": removed, "added": len(frame)}

    @_serialized
    def rebuild(self) -> None:
        """Recompute lots and realized P&L from the trades table."""
        try:
            self._replay()
        except Exception:
            self._conn.rollback()
            raise
        self._conn.commit()

    def _replay(self) -> None:
        self._conn.execute("DELETE FROM lots")
        self._conn.execute("DELETE FROM realized")
        rows = self._conn.execute(
            "SELECT id, symbol, side, quantity, price, executed_at FROM trades").fetchall()
        # in execution order: by day, by time where it is known (see _replay_key)
        rows.sort(key=_replay_key)
        self._conn.execute("DELETE FROM settings WHERE key = 'needs_replay'")
        for r in rows:
            # lots and realized P&L are dated with the normalized stamp: FIFO
            # orders lots by it, and a raw 3/5/2026 would sort before 2026-...
            self._apply_fifo(r["id"], r["symbol"], r["side"], r["quantity"], r["price"],
                             _stored_when(r["executed_at"]) or r["executed_at"])

    def _consume_lots_fifo(
        self, symbol: str, quantity: float, price: float, closed_at: str
    ) -> None:
        remaining = quantity
        lots = self._conn.execute(
            "SELECT * FROM lots WHERE symbol = ? AND quantity_remaining > ?"
            " ORDER BY opened_at, id",
            (symbol, _QTY_EPS),
        ).fetchall()
        for lot in lots:
            if remaining <= _QTY_EPS:
                break
            take = min(remaining, lot["quantity_remaining"])
            holding_days = (_to_date(closed_at) - _to_date(lot["opened_at"])).days
            term = "long" if holding_days > LONG_TERM_DAYS else "short"
            self._conn.execute(
                "INSERT INTO realized (symbol, quantity, open_price, close_price,"
                " opened_at, closed_at, pnl, term) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    symbol,
                    take,
                    lot["price"],
                    price,
                    lot["opened_at"],
                    closed_at,
                    take * (price - lot["price"]),
                    term,
                ),
            )
            self._conn.execute(
                "UPDATE lots SET quantity_remaining = quantity_remaining - ? WHERE id = ?",
                (take, lot["id"]),
            )
            remaining -= take

    @_serialized
    def sync_positions(
        self, targets: dict[str, float], prices: dict[str, float], executed_at: str,
        cash: float | None = None, at: datetime | None = None,
    ) -> list[dict]:
        """Record adjustment trades so positions match a brokerage snapshot.

        targets: the complete set of positions (symbol -> shares); held symbols
        missing from it are treated as 0 (sold). Adjustments are booked at
        ``prices`` with source='sync' — fill prices of the unrecorded real
        trades are unknown, so realized P&L on synced sells is approximate.
        Sells are recorded before buys. ``cash``, the snapshot's balance, is
        set in the same transaction (a fill recorded meanwhile then moves it
        after, never under, the sync). With it, the sync is a complete
        snapshot, counted in holdings_confirmations (even one with nothing to
        adjust) and stamped with when it was made, ``at`` (now by default; see
        holdings_synced_at). Returns the adjustments made.
        """
        wanted = {s.upper(): float(q) for s, q in targets.items()}
        if any(q < 0 for q in wanted.values()):
            raise ValueError("share counts cannot be negative")
        if cash is not None and cash < 0:
            raise ValueError("cash cannot be negative")
        # the write lock before reading the positions it reconciles: another
        # process's fill can't land between the read and the adjustments
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN IMMEDIATE")
        try:  # all adjustments or none
            current = self.positions().set_index("symbol")["quantity"].to_dict()
            deltas = {s: wanted.get(s, 0.0) - current.get(s, 0.0)
                      for s in set(current) | set(wanted)}
            deltas = {s: d for s, d in deltas.items() if abs(d) > 1e-6}
            missing = [s for s in deltas if not prices.get(s) or prices[s] <= 0]
            if missing:
                raise ValueError(f"no price for {sorted(missing)}")
            made = []
            for sym, delta in sorted(deltas.items(), key=lambda kv: kv[1] > 0):
                side = "buy" if delta > 0 else "sell"
                qty = min(abs(delta), current.get(sym, 0.0)) if side == "sell" else delta
                made.append({"symbol": sym, "side": side, "quantity": qty,
                             "price": float(prices[sym])})
            # placed like any fill (a sync dated before recorded trades replays)
            self._insert_rows([(m["symbol"], m["side"], m["quantity"], m["price"], executed_at)
                               for m in made], "sync")
            if cash is not None:   # positions and cash: a complete snapshot
                when = at or datetime.now(UTC)
                self._write_cash(cash, at=when)
                self._count_confirmation()
                self._write_setting("holdings_synced_at",
                                    when.astimezone(UTC).isoformat(timespec="seconds"))
        except Exception:
            self._conn.rollback()
            raise
        self._conn.commit()
        return made

    @_serialized
    def import_trades(self, frame: pd.DataFrame, source: str = "csv") -> int:
        """Bulk import from a DataFrame with columns symbol, side, quantity, price,
        executed_at — all of it or none. Dates may be ISO or a US date
        (2/20/2026, as a spreadsheet writes it); see _iso_when. Rows are applied
        in date order (within a day, buys first, as a replay would). Returns
        count."""
        required = {"symbol", "side", "quantity", "price", "executed_at"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        rows = []
        for n, r in enumerate(frame.itertuples(index=False), start=1):
            try:
                rows.append(_clean_trade(r.symbol, r.side, r.quantity, r.price, r.executed_at))
            except ValueError as exc:  # name the file's row, so it can be fixed
                raise ValueError(f"row {n} ({r.symbol} {r.side} {r.quantity} on "
                                 f"{r.executed_at}): {exc}. Nothing was imported.") from exc
        rows.sort(key=lambda row: (row[4][:10], _slot(row[4], row[1])))   # the replay's order
        # all or nothing: a bad row must not leave the rows before it booked
        # (re-importing the corrected file would then double count them); and
        # the write lock before _insert_rows reads what it appends after
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._insert_rows(rows, source)
        except (ValueError, sqlite3.IntegrityError) as exc:
            self._conn.rollback()
            raise ValueError(f"{exc}. Nothing was imported.") from exc
        self._conn.commit()
        return len(rows)

    # --------------------------------------------------------------- positions

    @_serialized
    def position_quantity(self, symbol: str) -> float:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(quantity_remaining), 0) AS qty FROM lots WHERE symbol = ?",
            (symbol.upper(),),
        ).fetchone()
        return float(row["qty"])

    @_serialized
    def positions(self) -> pd.DataFrame:
        """Open positions with FIFO-weighted average cost."""
        return pd.read_sql_query(
            "SELECT symbol, SUM(quantity_remaining) AS quantity,"
            " SUM(quantity_remaining * price) / SUM(quantity_remaining) AS avg_cost"
            " FROM lots WHERE quantity_remaining > ? GROUP BY symbol ORDER BY symbol",
            self._conn,
            params=(_QTY_EPS,),
        )

    @_serialized
    def realized_pnl(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT symbol, quantity, open_price, close_price, opened_at, closed_at,"
            " pnl, term FROM realized ORDER BY closed_at",
            self._conn,
        )

    # -------------------------------------------------------------- PDT guard

    @_serialized
    def day_trades(self) -> list[DayTrade]:
        """Round trips opened and closed the same trading day.

        FINRA counts a day trade per same-day round trip; partial fills of one
        buy/sell pair are one day trade, so we count distinct (symbol, date).
        """
        rows = self._conn.execute(
            "SELECT DISTINCT symbol, date(closed_at) AS d FROM realized"
            " WHERE date(opened_at) = date(closed_at) ORDER BY d",
        ).fetchall()
        return [DayTrade(r["symbol"], r["d"]) for r in rows]

    @_serialized
    def day_trades_in_window(
        self, as_of: str, window_business_days: int = 5
    ) -> list[DayTrade]:
        end = _to_date(as_of)
        window = pd.bdate_range(end=end, periods=window_business_days)
        days = {d.date().isoformat() for d in window}
        return [dt for dt in self.day_trades() if dt.date in days]

    @_serialized
    def would_be_day_trade(self, symbol: str, sell_quantity: float, as_of: str) -> bool:
        """Would selling now close shares bought today? (FIFO-aware.)

        Under FIFO a sell consumes oldest lots first, so it only reaches
        today's lots once every earlier lot is exhausted.
        """
        symbol = symbol.upper()
        today = _to_date(as_of).date().isoformat()
        row = self._conn.execute(
            "SELECT COALESCE(SUM(quantity_remaining), 0) AS qty FROM lots"
            " WHERE symbol = ? AND quantity_remaining > ? AND date(opened_at) < ?",
            (symbol, _QTY_EPS, today),
        ).fetchone()
        older_qty = float(row["qty"])
        return sell_quantity > older_qty + _QTY_EPS

    # --------------------------------------------------------------- universe

    @_serialized
    def seed_universe(self, assets: list[dict]) -> None:
        """Idempotent bootstrap from universe_seed.yaml entries."""
        for asset in assets:
            self._conn.execute(
                "INSERT INTO universe (symbol, category, proxy_symbol, status)"
                " VALUES (?, ?, ?, 'active')"
                " ON CONFLICT(symbol) DO NOTHING",
                (asset["symbol"].upper(), asset["category"], asset.get("proxy_symbol")),
            )
        self._conn.commit()

    @_serialized
    def universe(self, status: str | None = None) -> pd.DataFrame:
        query = "SELECT * FROM universe"
        params: tuple = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        return pd.read_sql_query(query + " ORDER BY symbol", self._conn, params=params)

    @_serialized
    def add_asset(
        self, symbol: str, category: str, proxy_symbol: str | None = None,
        status: str = "provisional", notes: str | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO universe (symbol, category, proxy_symbol, status, notes)"
            " VALUES (?, ?, ?, ?, ?)",
            (symbol.upper(), category, proxy_symbol, status, notes),
        )
        self._conn.commit()

    @_serialized
    def set_asset_status(self, symbol: str, status: str) -> None:
        symbol = symbol.upper()
        if status == "retired" and self.position_quantity(symbol) > _QTY_EPS:
            raise ValueError(f"cannot retire {symbol}: position is open")
        self._conn.execute(
            "UPDATE universe SET status = ?,"
            " retired_at = CASE WHEN ? = 'retired' THEN datetime('now') ELSE retired_at END"
            " WHERE symbol = ?",
            (status, status, symbol),
        )
        self._conn.commit()

    # -------------------------------------------------------------- snapshots

    @_serialized
    def record_snapshot(self, date: str, total_value: float, cash: float = 0.0) -> None:
        self._conn.execute(
            "INSERT INTO snapshots (date, total_value, cash) VALUES (?, ?, ?)"
            " ON CONFLICT(date) DO UPDATE SET total_value = excluded.total_value,"
            " cash = excluded.cash",
            (date, total_value, cash),
        )
        self._conn.commit()

    @_serialized
    def snapshots(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT date, total_value, cash FROM snapshots ORDER BY date", self._conn
        )

    @_serialized
    def recorded_after(self, when: datetime) -> bool:
        """Whether a trade was recorded after ``when`` (its row written: an
        import replacing a date range rewrites its rows), whatever date it
        carries — entered, imported, synced or recorded as executed; not one
        auto-record booked (source 'auto'), which is its own."""
        row = self._conn.execute(
            "SELECT 1 FROM trades WHERE created_at > ? AND source != 'auto' LIMIT 1",
            (_utc_stamp(when),)).fetchone()
        return row is not None

    @_serialized
    def has_trades_after(self, day: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM trades WHERE date(executed_at) > date(?) LIMIT 1", (day,)
        ).fetchone()
        return row is not None

    @_serialized
    def last_trade_date(self) -> str | None:
        row = self._conn.execute("SELECT MAX(date(executed_at)) AS d FROM trades").fetchone()
        return row["d"]

    # --------------------------------------------------------------- settings

    @_serialized
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    @_serialized
    def set_setting(self, key: str, value: str) -> None:
        self._write_setting(key, value)
        self._conn.commit()

    def _write_setting(self, key: str, value: str) -> None:
        """set_setting without the commit (part of a caller's transaction)."""
        self._conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value,"
            " updated_at = datetime('now')",
            (key, str(value)),
        )

    @property
    @_serialized
    def cash(self) -> float:
        return float(self.get_setting("cash", "0") or 0.0)

    @property
    @_serialized
    def cash_owed(self) -> float:
        """What buys recorded with their cash cost beyond the cash there was
        (cash stops at $0): the next cash recorded pays it first, and setting
        the cash settles it."""
        return float(self.get_setting("cash_owed", "0") or 0.0)

    @_serialized
    def cash_position(self) -> tuple[float, float]:
        """(cash, cash_owed), read in one statement: the two halves of one
        signed balance (cash stops at $0, what a buy costs beyond it is
        owed), so a fill recorded between two reads can't pair one half from
        before it with the other from after. Cash less what's owed — below
        $0 while anything is owed — is what the portfolio's value counts and
        what buys can spend: a sale pays what's owed before it funds a buy,
        as _move_cash books it."""
        rows = dict(self._conn.execute(
            "SELECT key, value FROM settings WHERE key IN ('cash', 'cash_owed')").fetchall())
        return float(rows.get("cash") or 0.0), float(rows.get("cash_owed") or 0.0)

    @_serialized
    def carried_shortfall(self, carry: str) -> float:
        """What ``carry``'s records (an alert's) left beyond the cash within
        their rounding (record_trades): not owed — cash shows $0 for it, and
        no one else's record pays it — but their next record that moves cash
        starts from it. Setting the cash settles it."""
        return self._carried().get(carry, 0.0)

    @_serialized
    def _count_confirmation(self) -> None:
        self._conn.execute(
            "INSERT INTO settings (key, value) VALUES ('holdings_confirmations', '1')"
            " ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1,"
            " updated_at = datetime('now')")

    @_serialized
    def holdings_synced_at(self) -> datetime | None:
        """When the latest complete brokerage snapshot was synced (UTC): one
        made before an alert's trades could be made says nothing about them."""
        value = self.get_setting("holdings_synced_at")
        return datetime.fromisoformat(value) if value else None

    @_serialized
    def holdings_confirmations(self) -> int:
        """How many complete brokerage snapshots (positions and cash) were
        synced."""
        row = self._conn.execute(
            "SELECT value FROM settings WHERE key = 'holdings_confirmations'").fetchone()
        return int(row["value"]) if row else 0

    @_serialized
    def set_cash(self, value: float, settings: dict[str, str] | None = None, *,
                 expected_version: int | None = None, expected_cash: float | None = None,
                 expected_settings: dict[str, str | None] | None = None) -> None:
        """Set the cash balance, and ``settings`` in the same transaction:
        both or neither (e.g. a hold settled by hand with your brokerage
        cash). It's your brokerage's cash, so it settles anything owed
        (cash_owed), and any shortfall kept for an alert's records
        (carried_shortfall); it counts as a set of the cash (cash_version,
        cash_set_version), the same amount saved again included. Like
        record_trades, it takes the write transaction before it
        reads, and refuses, writing nothing, if the trades, cash or
        ``expected_settings`` changed since the caller read them."""
        if value < 0:
            raise ValueError("cash cannot be negative")
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._expect(expected_version, expected_cash, expected_settings)
            self._write_cash(value)
            for key, setting in (settings or {}).items():
                self._write_setting(key, setting)
        except Exception:
            self._conn.rollback()
            raise
        self._conn.commit()


def _to_date(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()
