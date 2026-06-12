"""Long-only maximum-Sharpe optimization and trade suggestion (DESIGN.md section 5).

Max-Sharpe solved via the standard convex reformulation:
    min y' Sigma y   s.t.  (mu - rf)' y = 1,  y >= 0,  y_i <= cap * 1'y
then w = y / 1'y. Requires at least one asset with mu > rf; the caller falls
back to the cash sleeve (BIL) otherwise.

mu, Sigma and rf must share a periodicity (daily throughout core).
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd


def max_sharpe_long_only(
    mu: pd.Series,
    sigma: pd.DataFrame,
    rf: float = 0.0,
    max_weight: float | None = 0.20,
) -> pd.Series | None:
    """Tangency weights, or None when no asset clears rf (fall back to cash)."""
    assets = list(mu.index)
    excess = (mu - rf).to_numpy()
    if (excess <= 0).all():
        return None

    cov = sigma.loc[assets, assets].to_numpy()
    n = len(assets)
    y = cp.Variable(n, nonneg=True)
    constraints = [excess @ y == 1]
    if max_weight is not None:
        if max_weight * n < 1:
            raise ValueError(f"max_weight={max_weight} infeasible for {n} assets")
        constraints.append(y <= max_weight * cp.sum(y))
    problem = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(cov))), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        # no feasible positive-excess portfolio under the constraints (e.g. the
        # only assets clearing rf are pinned by the weight cap) -> cash fallback
        return None
    if y.value is None:
        raise RuntimeError(f"max-Sharpe solve failed: status={problem.status}")

    w = np.maximum(y.value, 0.0)
    w = w / w.sum()
    w[w < 1e-6] = 0.0
    w = w / w.sum()
    return pd.Series(w, index=assets, name="weight")


def max_return_target_vol(
    mu: pd.Series,
    sigma: pd.DataFrame,
    vol_target: float,
    max_weight: float | None = 0.30,
) -> pd.Series:
    """Efficient-frontier point: max expected return s.t. vol <= vol_target.

    The higher-return alternative to the tangency portfolio: pick the risk
    budget, take the most return the frontier offers there. vol_target is per
    period of mu/sigma (daily in core; annual/sqrt(252) at call sites).

    When even the minimum-variance portfolio exceeds the target (stressed
    regimes inflate every vol), returns that min-variance portfolio — the
    best-effort defensive stance. Always returns weights summing to 1.
    """
    assets = list(mu.index)
    n = len(assets)
    cov = sigma.loc[assets, assets].to_numpy()
    w = cp.Variable(n, nonneg=True)
    constraints = [cp.sum(w) == 1]
    if max_weight is not None:
        if max_weight * n < 1:
            raise ValueError(f"max_weight={max_weight} infeasible for {n} assets")
        constraints.append(w <= max_weight)
    risk = cp.quad_form(w, cp.psd_wrap(cov))

    problem = cp.Problem(cp.Maximize(mu.to_numpy() @ w),
                         [*constraints, risk <= vol_target**2])
    problem.solve(solver=cp.CLARABEL)
    if w.value is None:  # target below the min-variance vol -> defensive fallback
        problem = cp.Problem(cp.Minimize(risk), constraints)
        problem.solve(solver=cp.CLARABEL)
        if w.value is None:
            raise RuntimeError(f"min-variance fallback failed: status={problem.status}")

    out = np.maximum(w.value, 0.0)
    out = out / out.sum()
    out[out < 1e-6] = 0.0
    out = out / out.sum()
    return pd.Series(out, index=assets, name="weight")


def apply_market_blend(
    weights: pd.Series, blend: float, symbol: str = "SPY"
) -> pd.Series:
    """Core-satellite mix: w = (1-b)*strategy + b*market.

    The market sleeve is static beta, deliberately exempt from the per-asset
    cap (it's the market, not a bet) and held even when the strategy retreats
    to cash — that constant-mix behavior is what the backtest validated.
    """
    if blend <= 0:
        return weights
    out = weights * (1 - blend)
    out.loc[symbol] = out.get(symbol, 0.0) + blend
    return out / out.sum()


def portfolio_stats(
    weights: pd.Series, mu: pd.Series, sigma: pd.DataFrame, rf: float = 0.0
) -> dict[str, float]:
    w = weights.reindex(mu.index).fillna(0.0).to_numpy()
    mu_p = float(mu.to_numpy() @ w)
    var_p = float(w @ sigma.to_numpy() @ w)
    vol_p = float(np.sqrt(max(var_p, 1e-18)))
    return {"mu": mu_p, "vol": vol_p, "sharpe": (mu_p - rf) / vol_p}


def marginal_sharpe(
    weights: pd.Series, mu: pd.Series, sigma: pd.DataFrame, rf: float = 0.0
) -> pd.Series:
    """dSharpe/dw_i: where an extra dollar most improves (or hurts) the ratio."""
    w = weights.reindex(mu.index).fillna(0.0).to_numpy()
    excess = (mu - rf).to_numpy()
    cov_w = sigma.to_numpy() @ w
    vol_p = float(np.sqrt(max(w @ cov_w, 1e-18)))
    sharpe = (excess @ w) / vol_p
    grad = excess / vol_p - sharpe * cov_w / vol_p**2
    return pd.Series(grad, index=mu.index, name="marginal_sharpe")


def suggest_trades(
    current: pd.Series,
    target: pd.Series,
    portfolio_value: float,
    mu: pd.Series,
    sigma: pd.DataFrame,
    rf: float = 0.0,
    no_trade_band: float = 0.01,
) -> pd.DataFrame:
    """Trades to move current -> target weights, filtered by the no-trade band.

    Ranked by |delta x marginal Sharpe| — improvement per unit of trading —
    which is what keeps live suggestions to a handful per day rather than a
    full rebalance (DESIGN.md section 5).
    """
    idx = mu.index
    cur = current.reindex(idx).fillna(0.0)
    tgt = target.reindex(idx).fillna(0.0)
    delta = tgt - cur
    grad = marginal_sharpe(cur, mu, sigma, rf)

    out = pd.DataFrame({
        "current_weight": cur,
        "target_weight": tgt,
        "delta_weight": delta,
        "dollars": delta * portfolio_value,
        "marginal_sharpe": grad,
        "priority": (delta * grad).abs(),
    })
    out["side"] = np.where(out["delta_weight"] > 0, "buy", "sell")
    out = out[out["delta_weight"].abs() >= no_trade_band]
    return out.sort_values("priority", ascending=False)
