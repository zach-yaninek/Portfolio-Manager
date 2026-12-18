"""Universe 1 on production: drop the inverse ETFs (attribution vs #1).

The production strategy with SH and PSQ removed from what the optimizer
may hold. e18 tested this on the reference (#18); this gives the effect
on the strategy that runs today, over all five cells. DESIGN 12.2 measured
it on one window only (2014-2026: 0.80 -> 0.77).
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "production without the inverse ETFs (SH, PSQ), attribution vs #1"


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        allowed = [s for s in e.mu.index if s not in B.INVERSE]
        w = B.max_sharpe(e, cfg, ctx.hurdle, allowed=allowed)
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
