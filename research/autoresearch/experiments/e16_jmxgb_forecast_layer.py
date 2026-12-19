"""Idea 6 (DAA §3) on production: JM-XGB as the forecast layer.

The production strategy with each asset's regime moments mixed by the
JM-XGB forecast of the next session's regime instead of today's online
probabilities (persistence). Attribution run: it isolates the forecast
layer against the baseline (#1), whatever the reference.
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "production with JM-XGB forecast layer (moment mixing), attribution vs #1"


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg, forecast=B.jmxgb_forecasts(ctx))

    def target(date):
        e = est(date)
        if e is None:
            return None
        w = B.max_sharpe(e, cfg, ctx.hurdle)
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
