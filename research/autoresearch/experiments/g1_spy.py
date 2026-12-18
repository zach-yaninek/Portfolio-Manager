"""Guardrail: SPY buy-and-hold (never adopted; puts scores in context)."""

import pandas as pd

from research.autoresearch.prepare import Plan

DESCRIPTION = "GUARDRAIL: SPY buy-and-hold"


def build(ctx):
    return Plan(target_fn=lambda date: pd.Series({"SPY": 1.0}), no_trade_band=0.01)
