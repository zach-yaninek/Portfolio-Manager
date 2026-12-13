"""Regime-conditional return/covariance estimation (DESIGN.md section 4.3).

Estimation weights = EWMA recency decay x regime membership probability, over
full history — never a short trailing window, so bear estimates always have
sample behind them. Regime means shrink toward the unconditional mean;
correlations (conditioned on the *market* regime) shrink toward identity.

All moments are daily; annualize only at the display layer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def exp_decay_weights(index: pd.Index, halflife_days: int) -> pd.Series:
    """Exponential recency weights (most recent = 1), aligned to index."""
    age = np.arange(len(index))[::-1]
    return pd.Series(0.5 ** (age / halflife_days), index=index)


def _weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * x) / np.sum(w))


def _weighted_var(x: np.ndarray, w: np.ndarray) -> float:
    m = _weighted_mean(x, w)
    return float(np.sum(w * (x - m) ** 2) / np.sum(w))


def regime_conditional_moments(
    returns: pd.Series,
    regime_probs: pd.DataFrame,
    halflife_days: int = 252,
    mean_shrinkage: float = 0.25,
    mean_halflife_days: int | None = None,
    regime_lag_days: int = 0,
) -> pd.DataFrame:
    """Per-regime daily mean and vol for one asset.

    Returns a DataFrame indexed by regime with columns [mu, sigma, weight_sum].
    weight_sum is the effective sample mass behind each estimate — small values
    flag regimes the caller should distrust.

    halflife_days sets the recency decay for volatilities; mean_halflife_days
    (default: same) for means — means need far more history than vols to
    estimate, so a longer mean halflife trades recency for precision.

    regime_lag_days=k weights the return on day t by the regime probability
    from day t-k. With k=0 a day's return is credited to the regime that day's
    own return helped identify (the crash day lands in "bear"), which inflates
    the measured regime spread; k=1 estimates E[r_{t+1} | regime_t] — the
    quantity a one-step-ahead forecast actually needs.
    """
    if regime_lag_days:
        regime_probs = regime_probs.shift(regime_lag_days)
    aligned = pd.concat([returns.rename("ret"), regime_probs], axis=1, join="inner").dropna()
    decay = exp_decay_weights(aligned.index, halflife_days).to_numpy()
    mean_decay = (decay if mean_halflife_days in (None, halflife_days)
                  else exp_decay_weights(aligned.index, mean_halflife_days).to_numpy())
    x = aligned["ret"].to_numpy()
    mu_uncond = _weighted_mean(x, mean_decay)

    rows = {}
    for regime in regime_probs.columns:
        p = aligned[regime].to_numpy()
        w = decay * p
        if w.sum() <= 0:
            rows[regime] = {"mu": mu_uncond, "sigma": np.sqrt(_weighted_var(x, decay)),
                            "weight_sum": 0.0}
            continue
        mu_k = _weighted_mean(x, mean_decay * p)
        mu_k = (1 - mean_shrinkage) * mu_k + mean_shrinkage * mu_uncond
        rows[regime] = {
            "mu": mu_k,
            "sigma": float(np.sqrt(_weighted_var(x, w))),
            "weight_sum": float(w.sum()),
        }
    return pd.DataFrame(rows).T


def mixture_moments(
    conditional: pd.DataFrame, forecast_probs: pd.Series
) -> tuple[float, float]:
    """Forecast-probability mixture of regime moments -> (mu, sigma).

    The mixture variance includes the between-regime mean-dispersion term:
    Var = sum_k p_k (sigma_k^2 + mu_k^2) - mu_mix^2.
    """
    p = forecast_probs.reindex(conditional.index).fillna(0.0)
    p = p / p.sum()
    mu_mix = float((p * conditional["mu"]).sum())
    second_moment = float((p * (conditional["sigma"] ** 2 + conditional["mu"] ** 2)).sum())
    var_mix = max(second_moment - mu_mix**2, 1e-12)
    return mu_mix, float(np.sqrt(var_mix))


def regime_corr_matrix(
    returns: pd.DataFrame,
    market_regime_probs: pd.Series,
    halflife_days: int = 252,
    shrinkage: float = 0.10,
) -> pd.DataFrame:
    """Market-regime-conditional correlation matrix, shrunk toward identity.

    Observations are weighted by EWMA decay x P(market regime). Bear-regime
    correlations are characteristically higher — this is where that enters.
    """
    aligned = returns.dropna(how="any")
    probs = market_regime_probs.reindex(aligned.index).fillna(0.0)
    w = (exp_decay_weights(aligned.index, halflife_days) * probs).to_numpy()
    if w.sum() <= 0:
        w = exp_decay_weights(aligned.index, halflife_days).to_numpy()

    x = aligned.to_numpy()
    wn = w / w.sum()
    mean = wn @ x
    xc = x - mean
    cov = (xc * wn[:, None]).T @ xc
    std = np.sqrt(np.diag(cov))
    std[std == 0] = 1.0
    corr = cov / np.outer(std, std)
    corr = (1 - shrinkage) * corr + shrinkage * np.eye(len(std))
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(corr, index=aligned.columns, columns=aligned.columns)


def regime_covariance(corr: pd.DataFrame, vols: pd.Series) -> pd.DataFrame:
    """Assemble covariance from a correlation matrix and per-asset mixture vols."""
    d = vols.reindex(corr.index).to_numpy()
    cov = corr.to_numpy() * np.outer(d, d)
    return pd.DataFrame(cov, index=corr.index, columns=corr.columns)
