"""Portfolio VaR and CVaR, regime-aware (Analytics page, DESIGN.md 6.2).

Two estimators that should be shown side by side:

- ``mixture_var_cvar`` — parametric. Under K regimes the portfolio's return is
  a Gaussian mixture, which is fat-tailed relative to a single Gaussian: the
  bear component widens the left tail exactly where a plain normal VaR is
  blind. The mixture quantile is solved numerically; CVaR uses the closed-form
  Gaussian partial expectation per component.
- ``historical_var_cvar`` — weighted historical simulation on realized
  portfolio returns, as a model-free cross-check.

Conventions: VaR/CVaR are returned as positive loss fractions per `horizon`
days (var=0.021 means a 2.1% loss); alpha is the tail probability (0.05 for
95% VaR). Multiply by portfolio value at the display layer for dollar terms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm


def mixture_var_cvar(
    regime_mu: pd.Series,
    regime_sigma: pd.Series,
    regime_probs: pd.Series,
    alpha: float = 0.05,
    horizon_days: int = 1,
) -> dict[str, float]:
    """VaR/CVaR of a Gaussian mixture over regimes.

    regime_mu / regime_sigma are the *daily* portfolio mean and vol per regime
    (mu_k = w'mu_k, sigma_k = sqrt(w' Sigma_k w)); regime_probs the forecast
    regime probabilities. Horizon scales mu by h and sigma by sqrt(h).
    """
    regimes = regime_mu.index
    p = regime_probs.reindex(regimes).fillna(0.0).to_numpy(dtype=float)
    if p.sum() <= 0:
        raise ValueError("regime_probs has no mass on the supplied regimes")
    p = p / p.sum()
    mu = regime_mu.to_numpy(dtype=float) * horizon_days
    sig = regime_sigma.to_numpy(dtype=float) * np.sqrt(horizon_days)

    def cdf(x: float) -> float:
        return float(np.sum(p * norm.cdf((x - mu) / sig)))

    lo = float(np.min(mu - 12 * sig))
    hi = float(np.max(mu + 12 * sig))
    quantile = brentq(lambda x: cdf(x) - alpha, lo, hi)

    # E[X | X <= q] via per-component partial expectation
    # E[X 1{X<=q}] for N(m, s) = m*Phi(z) - s*phi(z), z=(q-m)/s
    z = (quantile - mu) / sig
    tail_mass = float(np.sum(p * norm.cdf(z)))  # == alpha by construction
    partial = float(np.sum(p * (mu * norm.cdf(z) - sig * norm.pdf(z))))
    cvar = -partial / tail_mass

    return {"var": -quantile, "cvar": cvar, "alpha": alpha, "horizon_days": horizon_days}


def historical_var_cvar(
    returns: pd.Series,
    alpha: float = 0.05,
    weights: pd.Series | None = None,
    horizon_days: int = 1,
) -> dict[str, float]:
    """Weighted historical-simulation VaR/CVaR on realized portfolio returns.

    Optional weights (e.g. EWMA decay x regime probability) tilt the empirical
    distribution; unweighted equals classic historical simulation. Horizon
    scales by sqrt-time — a display convenience, not a holding-period model.
    """
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("no returns supplied")
    w = (
        weights.reindex(clean.index).fillna(0.0)
        if weights is not None
        else pd.Series(1.0, index=clean.index)
    )
    if w.sum() <= 0:
        raise ValueError("weights have no mass on the return index")

    order = clean.sort_values()
    cum = w.loc[order.index].cumsum() / w.sum()
    in_tail = cum <= alpha
    if not in_tail.any():  # alpha smaller than the first observation's mass
        in_tail.iloc[0] = True
    quantile = float(order[in_tail].iloc[-1])
    tail = order[order <= quantile]
    tail_w = w.loc[tail.index]
    cvar = -float((tail * tail_w).sum() / tail_w.sum())

    scale = np.sqrt(horizon_days)
    return {
        "var": -quantile * scale,
        "cvar": cvar * scale,
        "alpha": alpha,
        "horizon_days": horizon_days,
    }


def portfolio_mixture_var_cvar(
    weights: pd.Series,
    regime_asset_mu: pd.DataFrame,
    regime_cov: dict[str, pd.DataFrame],
    regime_probs: pd.Series,
    alpha: float = 0.05,
    horizon_days: int = 1,
) -> dict[str, float]:
    """Convenience: assemble per-regime portfolio (mu_k, sigma_k) then mix.

    regime_asset_mu: index = regime, columns = assets (daily means).
    regime_cov: regime -> asset covariance matrix (daily).
    """
    regimes = list(regime_asset_mu.index)
    assets = regime_asset_mu.columns
    w = weights.reindex(assets).fillna(0.0).to_numpy()

    mu_k, sigma_k = {}, {}
    for regime in regimes:
        cov = regime_cov[regime].loc[assets, assets].to_numpy()
        mu_k[regime] = float(regime_asset_mu.loc[regime].to_numpy() @ w)
        sigma_k[regime] = float(np.sqrt(max(w @ cov @ w, 1e-18)))
    return mixture_var_cvar(
        pd.Series(mu_k), pd.Series(sigma_k), regime_probs, alpha, horizon_days
    )
