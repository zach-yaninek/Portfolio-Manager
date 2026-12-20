"""Idea 9a (Praxis replication of Shu, Yu & Mulvey 2024): gate the SPY blend
with the 200-day moving average.

The 25% SPY sleeve is held while ^GSPC closes at or above its 200-day
average and sits in cash below it; the strategy sleeve is production. A
cross triggers a rebalance, which goes through without the smart rule's veto.
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "production + SPY blend gated by ^GSPC SMA200 (below -> blend in cash)"


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)
    above = B.sma_state(ctx.close["^GSPC"], 200)

    def target(date):
        e = est(date)
        if e is None:
            return None
        w = B.max_sharpe(e, cfg, ctx.hurdle)
        if w is None:
            return None
        if B.at(above, date, 1.0) > 0:
            return B.blend(w, cfg)
        out = w * (1 - cfg.market_blend)
        out.loc[cfg.cash_symbol] = out.get(cfg.cash_symbol, 0.0) + cfg.market_blend
        return out / out.sum()

    return B.plan(target, ctx, cfg, est, triggers=[B.flip_trigger(above)], bypass=0.2)
