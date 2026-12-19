"""Universe 2 on the reference (#18): one ETF per asset class.

The 21 ETFs overlap: SPY, QQQ, USMV and three sectors are all US large
caps; SH and PSQ are short the same market; TIP sits between Treasuries
and cash. This keeps one ETF per asset class: US large, small, developed
and emerging equity, REITs, long and intermediate Treasuries, investment-
grade and high-yield credit, gold and commodities, plus the cash sleeves.
The universe changes everywhere: the optimizer holds only these and the
consensus share counts only these. The thresholds stay 0.3 -> 0.6 (not
re-tuned for the smaller count).
"""

from dataclasses import replace

import numpy as np

from research.autoresearch import blocks as B

DESCRIPTION = "reference #18 on an asset-class core universe (11 ETFs + cash)"
CORE = ("SPY", "IWM", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC")
Q_LO, Q_HI = 0.3, 0.6


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)
    bull = B.bull_frame(ctx)
    bearish = 1.0 - B.bullish_share(bull[[s for s in CORE if s in bull]])
    m = ((Q_HI - bearish) / (Q_HI - Q_LO)).clip(0.0, 1.0)
    step = np.floor(m * 4) / 4

    def target(date):
        e = est(date)
        if e is None:
            return None
        allowed = [s for s in e.mu.index if s in CORE or s in B.CASH_LIKE]
        w = B.max_sharpe(e, cfg, ctx.hurdle, allowed=allowed)
        if w is None:
            return None
        return B.blend(B.scale_risk(w, B.at(m, date, 1.0), cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est, triggers=[B.flip_trigger(step)], bypass=0.15)
