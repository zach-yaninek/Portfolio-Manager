"""Idea 2 (DAA §4.2-4.4): breadth-to-cash on the production optimizer.

When 25% or fewer of the long-risk ETFs are forecast bullish (DAA: three or
fewer of twelve), the strategy sleeve moves to cash; the 25% SPY blend
stays. A flip of that state triggers a rebalance, and the move goes through
even when the smart rule (which prices return, not risk) would veto it.
"""

from dataclasses import replace

import pandas as pd

from research.autoresearch import blocks as B

DESCRIPTION = "production + DAA breadth-to-cash (<=25% bullish -> sleeve to cash)"
CUTOFF = 0.25


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)
    low = (B.bullish_share(B.bull_frame(ctx)) <= CUTOFF).astype(float)

    def target(date):
        e = est(date)
        if e is None:
            return None
        if B.at(low, date, 0.0) > 0:
            w = pd.Series({cfg.cash_symbol: 1.0})
        else:
            w = B.max_sharpe(e, cfg, ctx.hurdle)
            if w is None:
                return None
        return B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est, triggers=[B.flip_trigger(low)], bypass=0.25)
