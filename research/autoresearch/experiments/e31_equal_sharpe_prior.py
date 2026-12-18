"""Round 2, R7: #27 with the long-risk means shrunk halfway to equal Sharpe.

The cross-sectional ranking of expected returns is the noisiest input of a
tangency portfolio. A Black-Litterman-style prior in which every long-risk
asset has the same Sharpe ratio (today's average estimate) keeps the level
the regime models set and halves the spread between assets. Cash keeps its
estimate, so #27's cash behavior is unchanged. The smart trade rule sees the
same shrunk means.
"""

from research.autoresearch import blocks as B

DESCRIPTION = "#27 with long-risk means shrunk halfway to an equal-Sharpe prior"
WEIGHT = 0.5


def build(ctx):
    cfg = ctx.cfg
    raw = B.estimator(ctx, cfg)

    def est(date):
        e = raw(date)
        return None if e is None else B.equal_sharpe_prior(e, ctx.hurdle, WEIGHT)

    def target(date):
        e = est(date)
        if e is None:
            return None
        allowed = [s for s in e.mu.index if s not in B.INVERSE]
        w = B.max_sharpe(e, cfg, ctx.hurdle, allowed=allowed)
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
