"""Idea 10 (Harvey et al. 2018; Moreira & Muir 2017): volatility target,
de-risk only.

The production portfolio (with its SPY blend) is scaled by
m = min(1, 10% / sigma_hat), sigma_hat its annualized vol under a fast EWM
covariance (halflife 20 days); the rest goes to cash. It binds only in
stress. Moves of 10 points or more in cash go through without the smart
rule's veto.
"""

from dataclasses import replace

import numpy as np

from research.autoresearch import blocks as B

DESCRIPTION = "production + vol-target overlay (10% target, EWM20 cov, de-risk only)"
TARGET_VOL, HALFLIFE = 0.10, 20


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        w = B.max_sharpe(e, cfg, ctx.hurdle)
        if w is None:
            return None
        w = B.blend(w, cfg)
        syms = list(w.index)
        cov = B.ewm_cov(ctx.rets, date, syms, HALFLIFE).to_numpy()
        vol = float(np.sqrt(max(w.to_numpy() @ cov @ w.to_numpy(), 0.0) * 252))
        m = min(1.0, TARGET_VOL / vol) if vol > 0 else 1.0
        return B.scale_risk(w, m, cfg.cash_symbol)

    return B.plan(target, ctx, cfg, est, bypass=0.10)
