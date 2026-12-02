"""Robinhood account-activity CSV import.

Export it in Robinhood: Account → Reports and statements → Reports → Account
activity, pick a date range, download the CSV. Columns:

    Activity Date, Process Date, Settle Date, Instrument, Description,
    Trans Code, Quantity, Price, Amount

``Buy``/``Sell`` rows become ledger trades at their real fill prices. Other
activity (dividends CDIV, deposits ACH, interest INT, Gold fees, splits, option
trades BTO/STC/…) is counted and reported, not booked — the ledger tracks share
lots, and cash is set separately (Sync with brokerage or the header box).

The format isn't formally documented, so parsing is lenient: money like
"$1,234.56" / "($301.28)", multi-line quoted descriptions, and the disclaimer
footer row (an extra field) are all tolerated.
"""

from __future__ import annotations

import csv
import io
import re

import pandas as pd

HEADER_MARKERS = ("Activity Date", "Trans Code", "Instrument", "Quantity", "Price")
TRADE_CODES = {"Buy": "buy", "Sell": "sell"}


def looks_like_activity_csv(raw: bytes) -> bool:
    head = raw[:1000].decode("utf-8-sig", errors="replace")
    return all(marker in head for marker in HEADER_MARKERS)


def _number(value) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    negative = text.startswith("(") and text.endswith(")")
    text = re.sub(r"[^0-9.]", "", text)  # drop $ , ( ) and suffixes like "S"
    if not text or text == ".":
        return None
    number = float(text)
    return -number if negative else number


def parse_activity(raw: bytes) -> tuple[pd.DataFrame, dict]:
    """(trades, summary) from an activity CSV's bytes.

    trades: symbol, side, quantity, price, executed_at (ISO date), sorted by
    date with buys before sells inside a day. summary: counts, the activity
    date range the file covers, and skipped activity by transaction code.

    Strict, because an import *replaces* the ledger for the dates it covers:
    if any Buy/Sell row can't be read — a blank price, a bad date, or a line
    the CSV reader can't parse — it raises ValueError before anything is
    written, rather than importing the readable rows and silently dropping
    the rest from history. Robinhood's disclaimer footer is the one
    malformed line it tolerates.
    """
    # pandas' python engine silently drops a line with a stray or unclosed
    # quote (and a file cut off inside a quoted field); a strict pass doesn't
    # Every record must also be complete: a row cut off between quoted fields
    # is valid CSV, and pandas would pad it — its date would still widen the
    # range the import replaces while the trade itself goes unread.
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    try:
        header = next(reader, [])
        width = len(header)
        for record in reader:
            if not any(field.strip() for field in record):
                continue                                   # blank line
            footer = (len(record) == width + 1
                      and not any(f.strip() for f in record[:-1]))
            if len(record) != width and not footer:
                raise csv.Error(f"expected {width} fields, found {len(record)}")
    except csv.Error as exc:
        raise ValueError(
            f"refusing to import: line {reader.line_num} of the file can't be read ({exc}), "
            "and importing the rest would drop it from your history. Nothing was "
            "changed. Re-export the file from Robinhood.") from None

    malformed: list[str] = []

    def on_bad_line(fields: list[str]) -> None:
        # the disclaimer footer: every field empty except a trailing note
        if not any(str(f).strip() for f in fields[:-1]):
            return
        malformed.append(", ".join(str(f) for f in fields)[:120])

    frame = pd.read_csv(io.BytesIO(raw), dtype=str, engine="python",
                        on_bad_lines=on_bad_line, encoding="utf-8-sig")
    frame.columns = [str(c).strip() for c in frame.columns]
    missing = [m for m in HEADER_MARKERS if m not in frame.columns]
    if missing:
        raise ValueError(f"not a Robinhood activity CSV (missing {missing})")

    dates = pd.to_datetime(frame["Activity Date"].fillna("").str.strip(), format="%m/%d/%Y",
                           errors="coerce")
    codes = frame["Trans Code"].fillna("").str.strip()
    side = codes.str.lower().map({k.lower(): v for k, v in TRADE_CODES.items()})
    is_trade = side.notna()
    sub = frame[is_trade]
    trades = pd.DataFrame({
        # Yahoo spells share classes with a dash (BRK-B), Robinhood with a dot
        "symbol": sub["Instrument"].fillna("").str.strip().str.upper()
                  .str.replace(".", "-", regex=False),
        "side": side[is_trade],
        "quantity": sub["Quantity"].map(_number),
        "price": sub["Price"].map(_number),
        "executed_at": dates[is_trade],
    })
    bad = (trades["executed_at"].isna() | trades["symbol"].eq("")
           | trades["quantity"].isna() | trades["price"].isna()
           | (trades["quantity"] <= 0) | (trades["price"] < 0))
    # a dated row without a transaction code is neither a trade nor other
    # activity, yet its date would widen the range the import replaces
    uncoded = frame[(dates.notna() & codes.eq("")).to_numpy()]
    if bad.any() or malformed or len(uncoded):
        problems = [f"{r['Activity Date']} {r['Trans Code']} {r['Instrument']} "
                    f"qty={r['Quantity']!s} price={r['Price']!s}"
                    for _, r in sub[bad.to_numpy()].fillna("").iterrows()]
        problems += [f"{r['Activity Date']} (no transaction code) {r['Instrument']}"
                     for _, r in uncoded.fillna("").iterrows()]
        problems += [f"unparseable line: {m}" for m in malformed]
        raise ValueError(
            f"refusing to import: {len(problems)} trade row(s) could not be read, and "
            "importing the rest would drop them from your history. Nothing was "
            "changed. Re-export the file from Robinhood. Problems: "
            + "; ".join(problems[:5]) + (" …" if len(problems) > 5 else ""))
    trades["executed_at"] = trades["executed_at"].dt.date.astype(str)
    trades = (trades.assign(_order=trades["side"].eq("sell"))
              .sort_values(["executed_at", "_order"], kind="stable")
              .drop(columns="_order").reset_index(drop=True))
    rows = dates.notna()
    other = codes[rows & ~is_trade & codes.ne("")].value_counts().to_dict()
    covered = dates[rows]
    summary = {
        "trades": len(trades),
        "other_activity": {str(k): int(v) for k, v in other.items()},
        "start": str(covered.min().date()) if len(covered) else None,
        "end": str(covered.max().date()) if len(covered) else None,
    }
    return trades, summary
