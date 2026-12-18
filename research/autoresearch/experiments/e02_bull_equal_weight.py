"""Idea 1b (DAA §4.4): equal weight across the assets forecast bullish.

Every long-risk ETF with P(bull) >= 0.5 gets the same weight, capped at 40%
(the rest is cash). Production otherwise: 25% SPY blend, monthly +
market-regime trigger, smart rule, 1% band.
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "DAA EW among bullish (cap 0.4, no breadth rule)"


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        return B.blend(B.with_cash(B.bullish_equal_weight(e), cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est)
