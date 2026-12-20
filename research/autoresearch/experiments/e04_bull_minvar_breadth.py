"""Ideas 1 + 2 (DAA §4.2, the paper's combination): min-variance among the
assets forecast bullish, all to cash when 25% or fewer are bullish.

As e01, plus the breadth rule of e03 applied to the strategy sleeve (the 25%
SPY blend stays), with a rebalance on each flip of the breadth state.
"""

from dataclasses import replace

import pandas as pd

from research.autoresearch import blocks as B

DESCRIPTION = "DAA MinVar among bullish + breadth-to-cash (<=25% bullish)"
CUTOFF = 0.25


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)
    low = (B.bullish_share(B.bull_frame(ctx)) <= CUTOFF).astype(float)

    def target(date):
        e = est(date)
        if e is None:
            return None
        risky = (pd.Series(dtype=float) if B.at(low, date, 0.0) > 0
                 else B.bullish_minvar(e, ctx.rets, date))
        return B.blend(B.with_cash(risky, cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est, triggers=[B.flip_trigger(low)], bypass=0.25)
