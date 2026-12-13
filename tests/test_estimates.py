import numpy as np
import pandas as pd
import pytest

from core.estimates import (
    exp_decay_weights,
    mixture_moments,
    regime_conditional_moments,
    regime_corr_matrix,
    regime_covariance,
)


@pytest.fixture
def two_regime_data():
    """Synthetic series: 700-day bull block, 300-day bear block.

    Drifts are several standard errors of the sample mean away from zero so
    the test checks estimation logic, not seed luck.
    """
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2022-01-03", periods=1000)
    ret = np.concatenate([
        rng.normal(0.0020, 0.008, 700),
        rng.normal(-0.0040, 0.020, 300),
    ])
    probs = pd.DataFrame(
        {"bull": [1.0] * 700 + [0.0] * 300, "bear": [0.0] * 700 + [1.0] * 300},
        index=idx,
    )
    return pd.Series(ret, index=idx), probs


def test_exp_decay_weights_monotonic():
    idx = pd.bdate_range("2026-01-01", periods=10)
    w = exp_decay_weights(idx, halflife_days=5)
    assert w.iloc[-1] == pytest.approx(1.0)
    assert w.iloc[0] == pytest.approx(0.5 ** (9 / 5))
    assert w.is_monotonic_increasing


def test_regime_conditional_moments_separate_regimes(two_regime_data):
    ret, probs = two_regime_data
    cond = regime_conditional_moments(ret, probs, halflife_days=10_000, mean_shrinkage=0.0)
    assert cond.loc["bull", "mu"] > 0 > cond.loc["bear", "mu"]
    assert cond.loc["bear", "sigma"] > cond.loc["bull", "sigma"]
    assert cond.loc["bull", "weight_sum"] > cond.loc["bear", "weight_sum"]


def test_mean_shrinkage_pulls_toward_unconditional(two_regime_data):
    ret, probs = two_regime_data
    raw = regime_conditional_moments(ret, probs, 10_000, mean_shrinkage=0.0)
    shrunk = regime_conditional_moments(ret, probs, 10_000, mean_shrinkage=0.5)
    assert shrunk.loc["bear", "mu"] > raw.loc["bear", "mu"]
    assert shrunk.loc["bull", "mu"] < raw.loc["bull", "mu"]


def test_mixture_includes_dispersion_term(two_regime_data):
    ret, probs = two_regime_data
    cond = regime_conditional_moments(ret, probs, 10_000, mean_shrinkage=0.0)
    p = pd.Series({"bull": 0.5, "bear": 0.5})
    mu_mix, sigma_mix = mixture_moments(cond, p)
    avg_sigma = np.sqrt(0.5 * cond.loc["bull", "sigma"] ** 2 + 0.5 * cond.loc["bear", "sigma"] ** 2)
    assert sigma_mix > avg_sigma  # between-regime mean dispersion adds variance
    assert mu_mix == pytest.approx(0.5 * cond["mu"].sum())


def test_corr_matrix_and_covariance_assembly():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2024-01-01", periods=500)
    base = rng.normal(0, 0.01, 500)
    rets = pd.DataFrame({
        "X": base + rng.normal(0, 0.004, 500),
        "Y": base + rng.normal(0, 0.004, 500),
        "Z": rng.normal(0, 0.01, 500),
    }, index=idx)
    probs = pd.Series(1.0, index=idx)

    corr = regime_corr_matrix(rets, probs, halflife_days=10_000, shrinkage=0.0)
    assert np.allclose(np.diag(corr), 1.0)
    assert corr.loc["X", "Y"] > 0.7 > abs(corr.loc["X", "Z"])
    # shrinkage moves off-diagonals toward zero
    shrunk = regime_corr_matrix(rets, probs, 10_000, shrinkage=0.5)
    assert abs(shrunk.loc["X", "Y"]) < abs(corr.loc["X", "Y"])

    vols = pd.Series({"X": 0.01, "Y": 0.02, "Z": 0.03})
    cov = regime_covariance(corr, vols)
    assert cov.loc["X", "X"] == pytest.approx(0.01**2)
    assert cov.loc["X", "Y"] == pytest.approx(corr.loc["X", "Y"] * 0.01 * 0.02)
    assert np.all(np.linalg.eigvalsh(cov.to_numpy()) > -1e-12)


def test_regime_lag_credits_switch_day_to_prior_regime():
    idx = pd.bdate_range("2024-01-01", periods=6)
    ret = pd.Series([0.01, 0.01, -0.05, -0.01, -0.01, -0.01], index=idx)
    bear = pd.Series([0, 0, 1, 1, 1, 1], index=idx, dtype=float)
    probs = pd.DataFrame({"bull": 1 - bear, "bear": bear})
    same = regime_conditional_moments(ret, probs, 10_000, 0.0)
    lag = regime_conditional_moments(ret, probs, 10_000, 0.0, regime_lag_days=1)
    # same-day: the -5% crash day that triggered "bear" counts as bear
    assert same.loc["bear", "mu"] == pytest.approx(-0.02, rel=1e-3)
    # predictive: that day followed a bull close, so it is bull-regime evidence
    assert lag.loc["bull", "mu"] == pytest.approx((0.01 - 0.05) / 2, rel=1e-3)
    assert lag.loc["bear", "mu"] == pytest.approx(-0.01, rel=1e-3)


def test_mean_halflife_separates_mean_from_vol_decay(two_regime_data):
    ret, probs = two_regime_data
    short = regime_conditional_moments(ret, probs, 20, 0.0)
    split = regime_conditional_moments(ret, probs, 20, 0.0, mean_halflife_days=10_000)
    pd.testing.assert_series_equal(short["sigma"], split["sigma"])   # vols untouched
    # the long mean halflife reaches back into the bull block for bull mu
    assert split.loc["bull", "mu"] != pytest.approx(short.loc["bull", "mu"])
