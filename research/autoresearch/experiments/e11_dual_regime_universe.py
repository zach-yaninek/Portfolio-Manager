"""Idea 8 (Luo & Mulvey 2026, abstract; rule inferred): dual-regime universes.

The market regime gates which assets the production optimizer may hold: in
a market bear (dominant regime) only the defensive set (Treasuries, TIPS,
gold, the dollar, staples, utilities, health care, min-vol equity, the
inverse ETFs) and the cash sleeves; in a market bull everything but the
inverse ETFs. Production otherwise, including the 25% SPY blend.
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "production, market bear -> defensive universe only, bull -> no inverse ETFs"
DEFENSIVE = ("TLT", "IEF", "TIP", "GLD", "UUP", "XLP", "XLU", "XLV", "USMV", "SH", "PSQ")


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        if e.market.idxmax() == "bear":
            allowed = [s for s in e.mu.index if s in DEFENSIVE or s in B.CASH_LIKE]
        else:
            allowed = [s for s in e.mu.index if s not in B.INVERSE]
        w = B.max_sharpe(e, cfg, ctx.hurdle, allowed=allowed)
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
