import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from core.estimates import historical_var_cvar, mixture_var_cvar, portfolio_mixture_var_cvar

ALPHA = 0.05


def test_single_regime_matches_gaussian_closed_form():
    mu, sigma = 0.0004, 0.012
    res = mixture_var_cvar(
        pd.Series({"bull": mu}), pd.Series({"bull": sigma}), pd.Series({"bull": 1.0}), ALPHA
    )
    z = norm.ppf(ALPHA)
    assert res["var"] == pytest.approx(-(mu + sigma * z), rel=1e-6)
    assert res["cvar"] == pytest.approx(-(mu - sigma * norm.pdf(z) / ALPHA), rel=1e-6)
    assert res["cvar"] > res["var"]


def test_bear_regime_fattens_tail():
    mu = pd.Series({"bull": 0.0006, "bear": -0.0015})
    sigma = pd.Series({"bull": 0.008, "bear": 0.022})
    calm = mixture_var_cvar(mu, sigma, pd.Series({"bull": 1.0, "bear": 0.0}), ALPHA)
    mixed = mixture_var_cvar(mu, sigma, pd.Series({"bull": 0.7, "bear": 0.3}), ALPHA)
    stressed = mixture_var_cvar(mu, sigma, pd.Series({"bull": 0.0, "bear": 1.0}), ALPHA)
    assert calm["var"] < mixed["var"] < stressed["var"]
    assert calm["cvar"] < mixed["cvar"] < stressed["cvar"]
    # mixture tail is fatter than the probability-weighted single Gaussian
    blend_mu = float((mu * [0.7, 0.3]).sum())
    blend_sigma = float(np.sqrt((sigma**2 * [0.7, 0.3]).sum() + 0.7 * 0.3 * (mu.diff().iloc[-1]) ** 2))
    single = mixture_var_cvar(
        pd.Series({"all": blend_mu}), pd.Series({"all": blend_sigma}), pd.Series({"all": 1.0}), 0.01
    )
    deep_tail = mixture_var_cvar(mu, sigma, pd.Series({"bull": 0.7, "bear": 0.3}), 0.01)
    assert deep_tail["cvar"] > single["cvar"]


def test_horizon_scaling():
    mu = pd.Series({"bull": 0.0})
    sigma = pd.Series({"bull": 0.01})
    p = pd.Series({"bull": 1.0})
    one = mixture_var_cvar(mu, sigma, p, ALPHA, horizon_days=1)
    ten = mixture_var_cvar(mu, sigma, p, ALPHA, horizon_days=10)
    assert ten["var"] == pytest.approx(one["var"] * np.sqrt(10), rel=1e-6)


def test_historical_matches_parametric_on_large_normal_sample():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2010-01-01", periods=60_000)
    rets = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
    hist = historical_var_cvar(rets, ALPHA)
    z = norm.ppf(ALPHA)
    assert hist["var"] == pytest.approx(-0.01 * z, rel=0.05)
    assert hist["cvar"] == pytest.approx(0.01 * norm.pdf(z) / ALPHA, rel=0.05)
    assert hist["cvar"] > hist["var"]


def test_historical_weights_tilt_the_tail():
    idx = pd.bdate_range("2024-01-01", periods=200)
    rets = pd.Series(np.concatenate([np.full(100, 0.001), np.full(100, -0.02)]), index=idx)
    bear_weighted = historical_var_cvar(
        rets, 0.25, weights=pd.Series([0.0] * 100 + [1.0] * 100, index=idx)
    )
    bull_weighted = historical_var_cvar(
        rets, 0.25, weights=pd.Series([1.0] * 100 + [0.0] * 100, index=idx)
    )
    assert bear_weighted["var"] == pytest.approx(0.02)
    assert bull_weighted["var"] == pytest.approx(-0.001)  # no loss in the bull tail


def test_portfolio_wrapper_consistency():
    assets = ["A", "B"]
    w = pd.Series({"A": 0.6, "B": 0.4})
    regime_mu = pd.DataFrame(
        {"A": {"bull": 0.0008, "bear": -0.002}, "B": {"bull": 0.0003, "bear": -0.001}}
    ).loc[["bull", "bear"], assets]
    cov_bull = pd.DataFrame(np.diag([0.01**2, 0.005**2]), index=assets, columns=assets)
    cov_bear = pd.DataFrame(np.diag([0.03**2, 0.015**2]), index=assets, columns=assets)
    probs = pd.Series({"bull": 0.8, "bear": 0.2})

    res = portfolio_mixture_var_cvar(
        w, regime_mu, {"bull": cov_bull, "bear": cov_bear}, probs, ALPHA
    )
    # manual assembly
    mu_k = pd.Series({k: float(regime_mu.loc[k] @ w) for k in ["bull", "bear"]})
    sig_k = pd.Series({
        "bull": float(np.sqrt(w @ cov_bull @ w)),
        "bear": float(np.sqrt(w @ cov_bear @ w)),
    })
    expected = mixture_var_cvar(mu_k, sig_k, probs, ALPHA)
    assert res["var"] == pytest.approx(expected["var"], rel=1e-9)
    assert res["cvar"] == pytest.approx(expected["cvar"], rel=1e-9)
