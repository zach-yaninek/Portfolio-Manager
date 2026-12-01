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
    """
    frame = pd.read_csv(io.BytesIO(raw), dtype=str, engine="python",
                        on_bad_lines="skip", encoding="utf-8-sig")
    frame.columns = [str(c).strip() for c in frame.columns]
    missing = [m for m in HEADER_MARKERS if m not in frame.columns]
    if missing:
        raise ValueError(f"not a Robinhood activity CSV (missing {missing})")

    dates = pd.to_datetime(frame["Activity Date"].str.strip(), format="%m/%d/%Y",
                           errors="coerce")
    codes = frame["Trans Code"].fillna("").str.strip()
    rows = dates.notna()
    is_trade = rows & codes.isin(TRADE_CODES)
    sub = frame[is_trade]
    trades = pd.DataFrame({
        # Yahoo spells share classes with a dash (BRK-B), Robinhood with a dot
        "symbol": sub["Instrument"].fillna("").str.strip().str.upper()
                  .str.replace(".", "-", regex=False),
        "side": codes[is_trade].map(TRADE_CODES),
        "quantity": sub["Quantity"].map(_number),
        "price": sub["Price"].map(_number),
        "executed_at": dates[is_trade].dt.date.astype(str),
    })
    bad = (trades["symbol"].eq("") | trades["quantity"].isna() | trades["price"].isna()
           | (trades["quantity"] <= 0))
    trades = trades[~bad]
    trades = (trades.assign(_order=trades["side"].eq("sell"))
              .sort_values(["executed_at", "_order"], kind="stable")
              .drop(columns="_order").reset_index(drop=True))
    other = codes[rows & ~is_trade & codes.ne("")].value_counts().to_dict()
    covered = dates[rows]
    summary = {
        "trades": len(trades),
        "unparsed_trade_rows": int(bad.sum()),
        "other_activity": {str(k): int(v) for k, v in other.items()},
        "start": str(covered.min().date()) if len(covered) else None,
        "end": str(covered.max().date()) if len(covered) else None,
    }
    return trades, summary
