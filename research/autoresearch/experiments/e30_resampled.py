"""Round 2, R6: #27 with resampled efficiency (Michaud).

The sample tangency portfolio maximizes estimation error as much as Sharpe.
Resampling averages the tangency over many draws of the inputs consistent
with the estimates. Each draw simulates T_OBS daily returns from
N(mu, Sigma), re-estimates both, and solves the production max-Sharpe
(fixed hurdle, 40% cap, cash as in #27); the target is the average weight.
"""

from research.autoresearch import blocks as B

DESCRIPTION = "#27 with resampled efficiency (Michaud): mean tangency over simulated inputs"
N_DRAWS = 200
T_OBS = 252


def build(ctx):
    cfg = ctx.cfg
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        allowed = [s for s in e.mu.index if s not in B.INVERSE]
        w = B.resampled_max_sharpe(e, cfg, ctx.hurdle, allowed, N_DRAWS, T_OBS,
                                   seed=date.toordinal())
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
