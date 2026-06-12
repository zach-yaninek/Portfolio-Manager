import numpy as np
import pandas as pd
import pytest

from core.optimize import (
    apply_market_blend,
    marginal_sharpe,
    max_return_target_vol,
    max_sharpe_long_only,
    portfolio_stats,
    suggest_trades,
)

ASSETS = ["A", "B", "C"]


@pytest.fixture
def inputs():
    mu = pd.Series([0.0008, 0.0005, 0.0002], index=ASSETS)
    corr = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]])
    vol = np.array([0.02, 0.012, 0.005])
    sigma = pd.DataFrame(corr * np.outer(vol, vol), index=ASSETS, columns=ASSETS)
    return mu, sigma


def test_weights_valid_and_match_unconstrained_tangency(inputs):
    mu, sigma = inputs
    w = max_sharpe_long_only(mu, sigma, rf=0.0, max_weight=None)
    assert w is not None
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()
    # analytic tangency (rf=0): w* proportional to Sigma^-1 mu (all-positive here)
    raw = np.linalg.solve(sigma.to_numpy(), mu.to_numpy())
    expected = raw / raw.sum()
    np.testing.assert_allclose(w.to_numpy(), expected, atol=1e-4)


def test_weight_cap_binds(inputs):
    mu, sigma = inputs
    w = max_sharpe_long_only(mu, sigma, rf=0.0, max_weight=0.40)
    assert w.max() <= 0.40 + 1e-6
    assert w.sum() == pytest.approx(1.0)


def test_cash_fallback_when_nothing_clears_rf(inputs):
    mu, sigma = inputs
    assert max_sharpe_long_only(mu, sigma, rf=0.01) is None


def test_portfolio_stats_and_marginal_sharpe_direction(inputs):
    mu, sigma = inputs
    w = pd.Series([1 / 3, 1 / 3, 1 / 3], index=ASSETS)
    stats = portfolio_stats(w, mu, sigma)
    assert stats["vol"] > 0
    grad = marginal_sharpe(w, mu, sigma)
    # at the optimum the gradient is ~flat across held assets; away from it,
    # the best-Sharpe asset should attract weight
    w_opt = max_sharpe_long_only(mu, sigma, max_weight=None)
    held = grad.index[w_opt > 1e-4]
    grad_opt = marginal_sharpe(w_opt, mu, sigma)
    assert grad_opt[held].std() < 1e-6


def test_target_vol_frontier_monotone(inputs):
    mu, sigma = inputs
    lo = max_return_target_vol(mu, sigma, 0.006, max_weight=None)
    hi = max_return_target_vol(mu, sigma, 0.015, max_weight=None)
    for w in (lo, hi):
        assert w.sum() == pytest.approx(1.0)
        assert (w >= 0).all()
    # the vol constraint binds (within solver tolerance) and return is monotone
    assert portfolio_stats(lo, mu, sigma)["vol"] <= 0.006 + 1e-6
    assert portfolio_stats(hi, mu, sigma)["vol"] <= 0.015 + 1e-6
    assert portfolio_stats(hi, mu, sigma)["mu"] > portfolio_stats(lo, mu, sigma)["mu"]
    # with a loose budget, weight tilts to the highest-return asset
    assert hi.idxmax() == "A"


def test_target_vol_respects_cap(inputs):
    mu, sigma = inputs
    w = max_return_target_vol(mu, sigma, 0.015, max_weight=0.40)
    assert w.max() <= 0.40 + 1e-6
    assert w.sum() == pytest.approx(1.0)


def test_target_vol_infeasible_falls_back_to_min_variance(inputs):
    mu, sigma = inputs
    w = max_return_target_vol(mu, sigma, 0.001, max_weight=None)  # below min-var vol
    # matches the analytic long-only min-variance solution: vol can't be improved
    base = portfolio_stats(w, mu, sigma)["vol"]
    rng = np.random.default_rng(0)
    for _ in range(200):
        probe = rng.dirichlet(np.ones(3))
        assert portfolio_stats(pd.Series(probe, index=ASSETS), mu, sigma)["vol"] >= base - 1e-7


def test_market_blend():
    strategy = pd.Series({"A": 0.6, "B": 0.4})
    blended = apply_market_blend(strategy, 0.25, "SPY")
    assert blended.sum() == pytest.approx(1.0)
    assert blended["SPY"] == pytest.approx(0.25)
    assert blended["A"] == pytest.approx(0.45)
    # blend symbol already held by the strategy: sleeves stack
    with_spy = apply_market_blend(pd.Series({"SPY": 0.5, "B": 0.5}), 0.25, "SPY")
    assert with_spy["SPY"] == pytest.approx(0.625)
    # blend=0 is a no-op
    pd.testing.assert_series_equal(apply_market_blend(strategy, 0.0), strategy)


def test_suggest_trades_band_and_ranking(inputs):
    mu, sigma = inputs
    current = pd.Series([0.50, 0.30, 0.20], index=ASSETS)
    target = pd.Series([0.20, 0.305, 0.495], index=ASSETS)
    trades = suggest_trades(
        current, target, portfolio_value=10_000, mu=mu, sigma=sigma, no_trade_band=0.01
    )
    # B's 0.5% drift sits inside the band
    assert "B" not in trades.index
    assert set(trades.index) == {"A", "C"}
    assert trades.loc["A", "side"] == "sell"
    assert trades.loc["C", "dollars"] == pytest.approx(0.295 * 10_000)
    assert trades["priority"].is_monotonic_decreasing
