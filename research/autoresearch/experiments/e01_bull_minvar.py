"""Idea 1 (DAA §4.2): min-variance among the assets forecast bullish.

Regimes enter the optimizer as a sign only. Every long-risk ETF with
P(bull) >= 0.5 gets mu = 10 bp a day, the rest 0, in
    max w'mu - 10 w'Sigma w,  0 <= w <= 0.4,  1'w <= 1,
with a plain EWM covariance (halflife 252); the unspent budget is cash.
Inverse ETFs and cash sleeves are not candidates. Production otherwise:
25% SPY blend, monthly + market-regime trigger, smart rule, 1% band.
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "DAA MinVar among bullish (mu 10bp, gamma 10, EWM252 cov, no breadth rule)"


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        risky = B.bullish_minvar(e, ctx.rets, date)
        return B.blend(B.with_cash(risky, cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est)
