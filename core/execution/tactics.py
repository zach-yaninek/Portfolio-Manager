"""Execution tactic recommendation (DESIGN.md section 6.3).

At this account size every order is tiny relative to ADV, so the levers are
order type, limit price, and timing — not slicing. Fills should be logged with
arrival mid so tactic performance per spread/time bucket is learnable later.
"""

from __future__ import annotations

from datetime import time

TIGHT_SPREAD_BPS = 5.0
WINDOW_OPEN = time(10, 0)
WINDOW_CLOSE = time(15, 30)


def recommend_tactic(
    spread_bps: float,
    urgent: bool,
    now_et: time,
    vol_spike: bool = False,
) -> dict:
    """Pick an execution tactic for one order.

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
    if not (WINDOW_OPEN <= now_et <= WINDOW_CLOSE):
        return {
            "tactic": "defer",
            "note": "outside the 10:00-15:30 ET window — open/close spreads and "
            "volatility are not worth it for a patient rebalance",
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
