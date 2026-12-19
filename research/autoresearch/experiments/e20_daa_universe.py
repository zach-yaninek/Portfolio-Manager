"""Universe 3 on the reference (#18): DAA's 12 asset classes (Shu, Yu &
Mulvey 2025), mapped to ETFs (the mapping is ours).

US large, mid and small caps (SPY, MDY, IWM), developed and emerging
equity (EFA, EEM), REITs (VNQ), the aggregate bond index (AGG),
intermediate Treasuries (IEF), high yield and investment-grade credit
(HYG, LQD), commodities and gold (DBC, GLD), plus the cash sleeves. MDY and
AGG are not in the 21 ETFs. Their prices and walk-forward regime paths come
from extend.py, on the same calendar, cut and settings. As in e19, the universe
changes everywhere: holdings and the consensus share. Thresholds are not
re-tuned.
"""

from dataclasses import replace

import numpy as np

from research.autoresearch import blocks as B

DESCRIPTION = "reference #18 on DAA's 12-asset universe (+ MDY, AGG; no QQQ/sectors/TLT/TIP/UUP/inverse)"
EXTRA_ASSETS = ("MDY", "AGG")
DAA = ("SPY", "MDY", "IWM", "EFA", "EEM", "VNQ", "AGG", "IEF", "HYG", "LQD", "DBC", "GLD")
Q_LO, Q_HI = 0.3, 0.6


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)
    bull = B.bull_frame(ctx)
    bearish = 1.0 - B.bullish_share(bull[[s for s in DAA if s in bull]])
    m = ((Q_HI - bearish) / (Q_HI - Q_LO)).clip(0.0, 1.0)
    step = np.floor(m * 4) / 4

    def target(date):
        e = est(date)
        if e is None:
            return None
        allowed = [s for s in e.mu.index if s in DAA or s in B.CASH_LIKE]
        w = B.max_sharpe(e, cfg, ctx.hurdle, allowed=allowed)
        if w is None:
            return None
        return B.blend(B.scale_risk(w, B.at(m, date, 1.0), cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est, triggers=[B.flip_trigger(step)], bypass=0.15)
