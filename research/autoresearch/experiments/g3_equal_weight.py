"""Guardrail: equal weight across the long-risk ETFs trading that day,
rebalanced monthly (never adopted)."""

import pandas as pd

from research.autoresearch import blocks as B
from research.autoresearch.prepare import Plan

DESCRIPTION = "GUARDRAIL: equal weight across long-risk ETFs, monthly"


def build(ctx):
    def target(date):
        live = ctx.rets.loc[date].dropna().index
        syms = B.long_risk(live)
        return pd.Series(1.0 / len(syms), index=syms) if syms else None

    return Plan(target_fn=target, no_trade_band=0.01)
