"""Current-portfolio weights: ledger positions marked to market.

Bridges the ledger to the analytics layer so risk metrics (VaR/CVaR, expected
return/vol/Sharpe) can be computed for the *held* portfolio and compared with
the optimizer's *target* portfolio (DESIGN.md 6.2).
"""

from __future__ import annotations

import pandas as pd


def market_value_weights(
    positions: pd.DataFrame,
    prices: pd.Series,
    cash: float = 0.0,
) -> tuple[pd.Series, float]:
    """(risky-asset weights, cash weight) from positions and latest prices.

    positions: Ledger.positions() frame (symbol, quantity, avg_cost).
    prices: latest close per symbol. Raises if a held symbol has no price —
    silently dropping a position would understate risk.
    """
    if positions.empty:
        return pd.Series(dtype=float, name="weight"), 1.0 if cash > 0 else 0.0

    qty = positions.set_index("symbol")["quantity"]
    missing = qty.index.difference(prices.dropna().index)
    if not missing.empty:
        raise ValueError(f"no price for held positions: {sorted(missing)}")

    value = qty * prices.reindex(qty.index)
    total = float(value.sum()) + cash
    if total <= 0:
        raise ValueError("portfolio has no positive market value")
    weights = (value / total).rename("weight")
    return weights, cash / total
