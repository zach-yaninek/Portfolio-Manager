"""Round 2, R5: half #27's tangency, half the global minimum-variance portfolio.

Estimation error in the means is what makes a sample tangency portfolio
fragile; the minimum-variance portfolio uses no means at all. Kan & Zhou
(2007) show that a combination of the two dominates the sample tangency
when the means are noisy. The 75% strategy sleeve holds 50% #27's tangency
(cash included, as in production) and 50% the long-only minimum-variance
portfolio of the long-risk assets (production covariance, same 40% cap).
"""

from research.autoresearch import blocks as B

DESCRIPTION = "#27 sleeve = 1/2 tangency + 1/2 minimum variance (Kan-Zhou style)"
MIX = 0.5


def build(ctx):
    cfg = ctx.cfg
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        allowed = [s for s in e.mu.index if s not in B.INVERSE]
        tan = B.max_sharpe(e, cfg, ctx.hurdle, allowed=allowed)
        if tan is None:
            return None
        gmv = B.min_variance(e, cfg, B.long_risk(e.mu.index))
        w = (1 - MIX) * tan.reindex(tan.index.union(gmv.index), fill_value=0.0) \
            + MIX * gmv.reindex(tan.index.union(gmv.index), fill_value=0.0)
        return B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
