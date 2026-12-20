"""Guardrail: 200-day moving-average timing (never adopted): SPY while ^GSPC
closes at or above its 200-day average, the cash sleeve below; acts on the
close after a cross."""

import pandas as pd

from research.autoresearch import blocks as B
from research.autoresearch.prepare import Plan

DESCRIPTION = "GUARDRAIL: SMA200 timing (SPY above, cash below)"


def build(ctx):
    above = B.sma_state(ctx.close["^GSPC"], 200)

    def target(date):
        return pd.Series({"SPY" if B.at(above, date, 1.0) > 0 else ctx.cash: 1.0})

    return Plan(target_fn=target, trigger_fn=B.flip_trigger(above), no_trade_band=0.01)
