"""Smart trading rule (Li, Mulvey & Fabozzi 2026, J. Financial Data Science).

Two-step cost-aware execution: the optimizer produces a *frictionless* target,
then this rule decides WHETHER to trade — rebalance only when the expected
return gain of moving to the target exceeds the transaction cost of the move:

    trade  iff  u'(w* - w_) * horizon  >  tau * ||w* - w_||_1

This is the paper's Eq. (6) decision rule generalized to a weight vector
(cash/BIL inside the vector makes ||.||_1 count both legs of a switch, matching
the paper's 2*tau scalar form) and to a multi-day holding horizon: the paper
decides daily against next-day forecasts (horizon_days=1 reproduces it); a
weekly cadence accrues the gain until the next decision.

u comes from the regime-mixture expected returns in v1. The paper trains a
dedicated return forecaster for the execution layer — a faithful upgrade path.
Decoupling note: this rule never feeds back into the optimizer; it is a pure
execution layer (the paper's central design argument).
"""

from __future__ import annotations

from typing import Callable

import pandas as pd


def smart_trade_decision(
    current: pd.Series,
    target: pd.Series,
    expected_returns: pd.Series,
    cost_bps: float,
    horizon_days: int = 1,
) -> dict:
    """Whether rebalancing from `current` to `target` is worth its cost.

    expected_returns: per-period (daily) expected return per asset; assets
    missing a forecast contribute zero expected gain but full cost — the
    conservative treatment. Returns gain/cost/net as fractions of portfolio
    value (multiply by 1e4 for bps).
    """
    idx = current.index.union(target.index)
    delta = target.reindex(idx).fillna(0.0) - current.reindex(idx).fillna(0.0)
    mu = expected_returns.reindex(idx).fillna(0.0)
    expected_gain = float((mu * delta).sum()) * horizon_days
    cost = cost_bps / 1e4 * float(delta.abs().sum())
    return {
        "trade": expected_gain > cost,
        "expected_gain": expected_gain,
        "cost": cost,
        "net_benefit": expected_gain - cost,
        "horizon_days": horizon_days,
    }


def make_smart_rule_fn(
    estimates_cache: dict,
    cost_bps: float,
    horizon_days: int = 1,
) -> Callable[[pd.Timestamp, pd.Series, pd.Series], bool]:
    """Backtest adapter: a rebalance_filter for core.backtest.run_backtest.

    Reads per-date expected returns from the pipeline's estimates cache
    (populated by target_fn before the filter runs on the same date).
    Dates without estimates default to trading — fail open, since the
    band/engine constraints still apply.
    """
    def rule(date: pd.Timestamp, current: pd.Series, target: pd.Series) -> bool:
        est = estimates_cache.get(date)
        if est is None:
            return True
        mu = pd.Series(est[0])
        return smart_trade_decision(current, target, mu, cost_bps, horizon_days)["trade"]

    return rule
