"""Guardrail: 60/40 SPY/IEF, rebalanced monthly (never adopted)."""

import pandas as pd

from research.autoresearch.prepare import Plan

DESCRIPTION = "GUARDRAIL: 60/40 SPY/IEF monthly"


def build(ctx):
    return Plan(target_fn=lambda date: pd.Series({"SPY": 0.6, "IEF": 0.4}),
                no_trade_band=0.01)
