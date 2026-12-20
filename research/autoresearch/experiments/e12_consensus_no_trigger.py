"""Idea 5, robustness check of row #7: progressive consensus de-risking.

s = share of the long-risk ETFs forecast bearish. The strategy sleeve keeps
m = clip((0.7 - s) / (0.7 - 0.4), 0, 1) of its weight and puts the rest in
cash; the 25% SPY blend stays. No extra trigger: the overlay acts only at
the monthly decisions and market-regime triggers (moves of 15 points or more
in cash still skip the smart rule's veto).
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "production + consensus de-risk (0.4 -> 0.7), no overlay trigger (check of #7)"
Q_LO, Q_HI = 0.4, 0.7


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)
    bearish = 1.0 - B.bullish_share(B.bull_frame(ctx))
    m = ((Q_HI - bearish) / (Q_HI - Q_LO)).clip(0.0, 1.0)

    def target(date):
        e = est(date)
        if e is None:
            return None
        w = B.max_sharpe(e, cfg, ctx.hurdle)
        if w is None:
            return None
        return B.blend(B.scale_risk(w, B.at(m, date, 1.0), cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est, bypass=0.15)
