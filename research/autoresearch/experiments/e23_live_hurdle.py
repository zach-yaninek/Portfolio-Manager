"""Round 2, R1: #27 with the live app's max-Sharpe hurdle.

The live app (app/services.Services.optimal) maximizes Sharpe over the
13-week T-bill yield at the signal close (^IRX). Every backtest so far, this
harness's included, used a fixed 2.5% a year (prepare.RF_DAILY_HURDLE).
The two disagree most when T-bills are far from 2.5%: near zero in 2009-15
and 2020-21, 4-5% in 2023-26. Everything else is #27 (production without
the inverse ETFs).
"""

from research.autoresearch import blocks as B

DESCRIPTION = "#27 with the live hurdle: the T-bill yield at the decision close, not 2.5%"


def build(ctx):
    cfg = ctx.cfg
    est = B.estimator(ctx, cfg)
    hurdle = B.tbill_hurdle(ctx)

    def target(date):
        e = est(date)
        if e is None:
            return None
        allowed = [s for s in e.mu.index if s not in B.INVERSE]
        w = B.max_sharpe(e, cfg, hurdle(date), allowed=allowed)
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
