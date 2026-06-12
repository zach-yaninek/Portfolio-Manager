"""Trade ledger: SQLite-backed FIFO lot accounting and day-trade detection.

Tables (DESIGN.md section 7):
  trades    — immutable trade rows (manual, CSV, or app-suggested; all count)
  lots      — open-lot FIFO state, decremented as sells consume them
  realized  — closed lots with P&L and short/long-term tax tagging
  snapshots — daily portfolio value for the equity curve
  universe  — membership + status for the GUI-managed universe (section 3.1)

Quantities are REAL throughout: Robinhood positions are fractional shares.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LONG_TERM_DAYS = 365
_QTY_EPS = 1e-9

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
"""


@dataclass(frozen=True)
class DayTrade:
    symbol: str
    date: str  # trading date (YYYY-MM-DD) the round trip closed


class Ledger:
    def __init__(self, path: Path | str = ":memory:"):
        # check_same_thread=False: FastAPI runs sync endpoints on a threadpool;
        # sqlite serializes writes internally and our write volume is tiny
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ trades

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
        symbol = symbol.upper()
        if side == "sell":
            open_qty = self.position_quantity(symbol)
            if quantity > open_qty + _QTY_EPS:
                raise ValueError(
                    f"sell of {quantity} {symbol} exceeds open position of {open_qty}"
                )

        cur = self._conn.execute(
            "INSERT INTO trades (symbol, side, quantity, price, executed_at, source)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (symbol, side, quantity, price, executed_at, source),
        )
        trade_id = cur.lastrowid

        if side == "buy":
            self._conn.execute(
                "INSERT INTO lots (trade_id, symbol, quantity_open, quantity_remaining,"
                " price, opened_at) VALUES (?, ?, ?, ?, ?, ?)",
                (trade_id, symbol, quantity, quantity, price, executed_at),
            )
        else:
            self._consume_lots_fifo(symbol, quantity, price, executed_at)

        self._conn.commit()
        return trade_id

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

    def import_trades(self, frame: pd.DataFrame, source: str = "csv") -> int:
        """Bulk import from a DataFrame with columns symbol, side, quantity, price,
        executed_at. Rows are applied in executed_at order. Returns count."""
        required = {"symbol", "side", "quantity", "price", "executed_at"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        ordered = frame.sort_values("executed_at")
        for row in ordered.itertuples(index=False):
            self.record_trade(
                row.symbol, row.side, float(row.quantity), float(row.price),
                str(row.executed_at), source=source,
            )
        return len(ordered)

    # --------------------------------------------------------------- positions

    def position_quantity(self, symbol: str) -> float:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(quantity_remaining), 0) AS qty FROM lots WHERE symbol = ?",
            (symbol.upper(),),
        ).fetchone()
        return float(row["qty"])

    def positions(self) -> pd.DataFrame:
        """Open positions with FIFO-weighted average cost."""
        return pd.read_sql_query(
            "SELECT symbol, SUM(quantity_remaining) AS quantity,"
            " SUM(quantity_remaining * price) / SUM(quantity_remaining) AS avg_cost"
            " FROM lots WHERE quantity_remaining > ? GROUP BY symbol ORDER BY symbol",
            self._conn,
            params=(_QTY_EPS,),
        )

    def realized_pnl(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT symbol, quantity, open_price, close_price, opened_at, closed_at,"
            " pnl, term FROM realized ORDER BY closed_at",
            self._conn,
        )

    # -------------------------------------------------------------- PDT guard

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

    def day_trades_in_window(
        self, as_of: str, window_business_days: int = 5
    ) -> list[DayTrade]:
        end = _to_date(as_of)
        window = pd.bdate_range(end=end, periods=window_business_days)
        days = {d.date().isoformat() for d in window}
        return [dt for dt in self.day_trades() if dt.date in days]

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

    def universe(self, status: str | None = None) -> pd.DataFrame:
        query = "SELECT * FROM universe"
        params: tuple = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        return pd.read_sql_query(query + " ORDER BY symbol", self._conn, params=params)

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

    def record_snapshot(self, date: str, total_value: float, cash: float = 0.0) -> None:
        self._conn.execute(
            "INSERT INTO snapshots (date, total_value, cash) VALUES (?, ?, ?)"
            " ON CONFLICT(date) DO UPDATE SET total_value = excluded.total_value,"
            " cash = excluded.cash",
            (date, total_value, cash),
        )
        self._conn.commit()

    def snapshots(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT date, total_value, cash FROM snapshots ORDER BY date", self._conn
        )


def _to_date(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()
