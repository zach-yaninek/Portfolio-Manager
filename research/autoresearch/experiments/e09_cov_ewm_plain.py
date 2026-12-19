"""Idea 17a (DAA; covariance ablation): production, but the optimizer's
covariance is a plain EWM covariance (halflife 252), with no regime
conditioning of vols or correlations. The means stay the production mixture.
"""

from dataclasses import replace

import pandas as pd

from core.optimize import max_sharpe_long_only
from research.autoresearch import blocks as B

DESCRIPTION = "production, plain EWM252 covariance in the optimizer (no regime vols/corr)"


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        syms = list(e.corr.index)
        w = max_sharpe_long_only(e.mu.reindex(syms), B.ewm_cov(ctx.rets, date, syms, 252),
                                 ctx.hurdle, cfg.max_weight)
        if w is None:
            w = pd.Series({cfg.cash_symbol: 1.0})
        return B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
