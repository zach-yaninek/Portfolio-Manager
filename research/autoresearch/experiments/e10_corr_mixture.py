"""Idea 17b (covariance ablation): production, but the correlation matrix is
the bull and bear market-regime correlations mixed by today's market
probabilities, instead of the dominant regime's alone. It moves smoothly
rather than flipping when the market probability crosses 0.5.
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "production, correlation = market-probability mix of bull/bear correlations"


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg, corr="mixture")

    def target(date):
        e = est(date)
        if e is None:
            return None
        w = B.max_sharpe(e, cfg, ctx.hurdle)
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
