"""Round 2, R3: #27 with the cash sleeve outside the tangency; hurdle: a fixed 2.5% a year (ctx.hurdle).

The cash ETF (BIL, or SHY before BIL) has a near-zero volatility and a mean
estimated from trailing returns. Inside the tangency it gets pinned at the
cap whenever that mean and the hurdle differ, and serves as filler that
loosens the 40% cap otherwise (program.md, R1). Here the tangency runs over
the long-risk assets only; cash enters when nothing clears the hurdle.
"""

from research.autoresearch import blocks as B

DESCRIPTION = "#27, cash outside the tangency, hurdle: a fixed 2.5% a year (ctx.hurdle)"


def build(ctx):
    cfg = ctx.cfg
    est = B.estimator(ctx, cfg)
    hurdle = ctx.hurdle

    def target(date):
        e = est(date)
        if e is None:
            return None
        w = B.max_sharpe(e, cfg, hurdle, allowed=B.ex_cash(e.mu.index))
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
