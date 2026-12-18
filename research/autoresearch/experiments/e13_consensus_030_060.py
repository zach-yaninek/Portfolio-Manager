"""Idea 5, robustness check of row #7: progressive consensus de-risking.

s = share of the long-risk ETFs forecast bearish. The strategy sleeve keeps
m = clip((0.6 - s) / (0.6 - 0.3), 0, 1) of its weight and puts the rest in
cash; the 25% SPY blend stays. A rebalance fires when m crosses a quarter
step, and moves of 15 points or more in cash skip the smart rule's veto.
"""

from dataclasses import replace

import numpy as np

from research.autoresearch import blocks as B

DESCRIPTION = "production + consensus de-risk (0.3 -> 0.6 bearish share), robustness neighbor of #7"
Q_LO, Q_HI = 0.3, 0.6


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)
    bearish = 1.0 - B.bullish_share(B.bull_frame(ctx))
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
