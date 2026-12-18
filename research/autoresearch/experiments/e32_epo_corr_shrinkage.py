"""Round 2, R7: #27 with the correlations shrunk halfway to zero (EPO).

Pedersen, Babu & Levine (2021, "Enhanced Portfolio Optimization", FAJ):
noisy correlations make the optimizer bet on spurious hedges and spreads;
shrinking the correlation matrix toward the identity, with the vols kept,
fixed most of mean-variance's out-of-sample loss. Production already does
this at 10% (corr_shrinkage, applied to each regime's correlation); EPO's
best out-of-sample range was 50-75%. This takes 50%, the low end, because
the long-only 40% cap already blocks the levered bets EPO was fixing.
Everything else is #27.
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "#27 with corr_shrinkage 0.50 instead of 0.10 (EPO)"


def build(ctx):
    cfg = replace(ctx.cfg, corr_shrinkage=0.50)
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        allowed = [s for s in e.mu.index if s not in B.INVERSE]
        w = B.max_sharpe(e, cfg, ctx.hurdle, allowed=allowed)
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
