"""Execution tactic recommendation (DESIGN.md section 6.3).

At this account size every order is tiny relative to ADV, so the levers are
order type, limit price, and timing — not slicing. Fills should be logged with
arrival mid so tactic performance per spread/time bucket is learnable later.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from core.calendar import REGULAR_CLOSE

TIGHT_SPREAD_BPS = 5.0
WINDOW_OPEN = time(10, 0)
WINDOW_CLOSE = time(15, 30)
CLOSE_MARGIN = timedelta(minutes=30)   # the window ends this long before the close


def window_close(session_close: time = REGULAR_CLOSE) -> time:
    """When a patient rebalance's window ends: 15:30, or half an hour before
    an early close (12:30 on a 1 pm close) — never into the closing minutes."""
    end = (datetime.combine(date(2000, 1, 3), session_close) - CLOSE_MARGIN).time()
    return min(WINDOW_CLOSE, end)


def recommend_tactic(
    spread_bps: float,
    urgent: bool,
    now_et: time,
    vol_spike: bool = False,
    session_close: time | None = REGULAR_CLOSE,
) -> dict:
    """Pick an execution tactic for one order.

    ``session_close`` is when today's session closes (1 pm on early-close
    days); None when the market doesn't open today.

    Returns {'tactic', 'note'} where tactic is one of:
    'marketable_limit'  — cross the spread now (capped at the far touch)
    'limit_mid'         — passive at mid, reprice every few minutes, cross on timeout
    'defer'             — wait for the execution window / calmer tape
    """
    if vol_spike and not urgent:
        return {
            "tactic": "defer",
            "note": "short-term volatility spike — passive orders get run over; wait it out",
        }
    if urgent:
        return {
            "tactic": "marketable_limit",
            "note": "regime-triggered: pay the spread, certainty of fill dominates",
        }
    if session_close is None:
        return {
            "tactic": "defer",
            "note": "the market is closed today — place a patient rebalance in the "
            "next session's window",
        }
    end = window_close(session_close)
    if not (WINDOW_OPEN <= now_et <= end):
        early = ("" if session_close == REGULAR_CLOSE
                 else f" (the market closes at {session_close:%H:%M} today)")
        return {
            "tactic": "defer",
            "note": f"outside the {WINDOW_OPEN:%H:%M}-{end:%H:%M} ET window{early} — "
            "open/close spreads and volatility are not worth it for a patient rebalance",
        }
    if spread_bps < TIGHT_SPREAD_BPS:
        return {
            "tactic": "marketable_limit",
            "note": f"spread {spread_bps:.1f} bps is tight — queue games save nothing",
        }
    return {
        "tactic": "limit_mid",
        "note": f"spread {spread_bps:.1f} bps is wide — passive at mid earns real bps; "
        "reprice periodically and cross on timeout",
    }
