"""Idea 6 (DAA §3) on the reference (#18): JM-XGB regime forecasts.

The reference strategy (production + consensus de-risking, bearish share
0.3 -> 0.6), with every asset-level regime probability taken from the
paper-faithful JM-XGB forecasts (research/autoresearch/jmxgb.py) instead of
the online jump-model paths: the weights that mix each asset's regime
moments, and the bearish share that drives the overlay. The regime-
conditional moments themselves, the market regime (correlations, trigger)
and everything else are unchanged.
"""

from dataclasses import replace

import numpy as np

from research.autoresearch import blocks as B

DESCRIPTION = "reference #18 with JM-XGB forecasts (moment mixing + consensus share)"
Q_LO, Q_HI = 0.3, 0.6


def build(ctx):
    cfg = replace(ctx.cfg)
    fc = B.jmxgb_forecasts(ctx)
    est = B.estimator(ctx, cfg, forecast=fc)
    bearish = 1.0 - B.bullish_share(B.bull_frame(ctx, fc))
    m = ((Q_HI - bearish) / (Q_HI - Q_LO)).clip(0.0, 1.0)
    step = np.floor(m * 4) / 4

    def target(date):
        e = est(date)
        if e is None:
            return None
        w = B.max_sharpe(e, cfg, ctx.hurdle)
        if w is None:
            return None
        return B.blend(B.scale_risk(w, B.at(m, date, 1.0), cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est, triggers=[B.flip_trigger(step)], bypass=0.15)
