"""Universe 1 on the reference (#18): drop the inverse ETFs.

The reference strategy (production + consensus de-risking, bearish share
0.3 -> 0.6) with SH and PSQ removed from what the optimizer may hold. The
consensus share already leaves them out (blocks.long_risk), so only the
holdings change. DESIGN 12.2 tried this on production alone (2014-2026,
one window): 0.80 -> 0.77. With the overlay moving to cash in bear
markets, the hedges may be redundant.
"""

from dataclasses import replace

import numpy as np

from research.autoresearch import blocks as B

DESCRIPTION = "reference #18, universe without the inverse ETFs (SH, PSQ)"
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
        allowed = [s for s in e.mu.index if s not in B.INVERSE]
        w = B.max_sharpe(e, cfg, ctx.hurdle, allowed=allowed)
        if w is None:
            return None
        return B.blend(B.scale_risk(w, B.at(m, date, 1.0), cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est, triggers=[B.flip_trigger(step)], bypass=0.15)
