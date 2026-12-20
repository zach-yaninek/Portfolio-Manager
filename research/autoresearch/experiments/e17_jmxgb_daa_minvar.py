"""Ideas 1 + 2 + 6 (DAA §3-4): the paper's MinVar(JM-XGB) portfolio.

Min-variance among the long-risk ETFs that JM-XGB forecasts bullish (mu =
10 bp a day if P(bull) >= 0.5, else 0; gamma 10; max 40% a name; 1'w <= 1;
EWM covariance, halflife 252), all to cash when 25% or fewer are bullish.
Kept from production for comparability: the 25% SPY blend, monthly
decisions plus the market-regime and breadth triggers, the smart rule on
the production moments (mixed by the same forecasts) and the 1% band.
"""

from dataclasses import replace

import pandas as pd

from research.autoresearch import blocks as B

DESCRIPTION = "DAA MinVar(JM-XGB) + breadth-to-cash, 25% SPY blend, production cadence"
CUTOFF = 0.25


def build(ctx):
    cfg = replace(ctx.cfg)
    fc = B.jmxgb_forecasts(ctx)
    est = B.estimator(ctx, cfg, forecast=fc)
    low = (B.bullish_share(B.bull_frame(ctx, fc)) <= CUTOFF).astype(float)

    def target(date):
        e = est(date)
        if e is None:
            return None
        risky = (pd.Series(dtype=float) if B.at(low, date, 0.0) > 0
                 else B.bullish_minvar(e, ctx.rets, date))
        return B.blend(B.with_cash(risky, cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est, triggers=[B.flip_trigger(low)], bypass=0.25)
