import numpy as np
import pandas as pd
import pytest

from core.backtest import make_regime_target_fn, run_backtest, weekly_rebalance_dates
from core.backtest.pipeline import make_regime_trigger_fn
from core.config import StrategyConfig

IDX = pd.bdate_range("2024-01-01", periods=60)


def test_weekly_rebalance_dates_handles_holiday_monday():
    index = pd.bdate_range("2024-01-01", "2024-01-31")
    index = index[index != "2024-01-15"]  # MLK Monday
    dates = weekly_rebalance_dates(index)
    assert pd.Timestamp("2024-01-16") in dates  # falls to Tuesday
    assert all(d in index for d in dates)


def test_engine_buy_and_hold_compounds_exactly():
    rets = pd.DataFrame({"A": [0.01] * 60, "B": [0.0] * 60}, index=IDX)
    target = pd.Series({"A": 0.5, "B": 0.5})
    res = run_backtest(rets, lambda d: target, IDX[:1], cost_bps=0.0, no_trade_band=0.0)
    # weights set at close of day 1, drift afterwards: equity = product over
    # days 2..60 of (1 + w_A,t * 0.01) with w_A drifting upward
    w_a, equity = 0.5, 1.0
    for _ in range(59):
        r = w_a * 0.01
        equity *= 1 + r
        w_a = w_a * 1.01 / (1 + r)
    assert res.equity.iloc[-1] == pytest.approx(equity, rel=1e-10)
    assert res.metrics["n_rebalances"] == 1


def test_costs_reduce_equity():
    rets = pd.DataFrame({"A": [0.0] * 60, "B": [0.0] * 60}, index=IDX)
    target = pd.Series({"A": 1.0})
    free = run_backtest(rets, lambda d: target, IDX[:1], cost_bps=0.0)
    costly = run_backtest(rets, lambda d: target, IDX[:1], cost_bps=50.0)
    assert free.equity.iloc[-1] == pytest.approx(1.0)
    assert costly.equity.iloc[-1] == pytest.approx(1.0 - 1.0 * 50 / 1e4)


def test_no_trade_band_suppresses_small_moves():
    rets = pd.DataFrame({"A": [0.0] * 60, "B": [0.0] * 60}, index=IDX)
    targets = iter([pd.Series({"A": 0.5, "B": 0.5}), pd.Series({"A": 0.505, "B": 0.495})])
    res = run_backtest(rets, lambda d: next(targets), IDX[[0, 10]], no_trade_band=0.01)
    assert res.metrics["n_rebalances"] == 1  # second move is inside the band


def test_engine_drops_untradeable_assets():
    rets = pd.DataFrame({"A": [0.001] * 60, "B": [np.nan] * 60}, index=IDX)
    res = run_backtest(rets, lambda d: pd.Series({"A": 0.5, "B": 0.5}), IDX[:1])
    assert list(res.weights.columns) == ["A"]
    assert res.weights.iloc[0]["A"] == pytest.approx(1.0)


def test_trigger_fires_once_per_sustained_flip():
    idx = pd.bdate_range("2024-01-01", periods=10)
    probs = pd.DataFrame({
        "bull": [0.9, 0.9, 0.2, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        "bear": [0.1, 0.1, 0.8, 0.85, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
    }, index=idx)
    trigger = make_regime_trigger_fn(probs, threshold=0.7, consecutive=2)
    fired = [d for d in idx if trigger(d)]
    assert len(fired) == 1
    assert fired[0] == idx[3]  # second consecutive close above threshold


@pytest.mark.slow
def test_pipeline_end_to_end_on_synthetic_regimes():
    """Two bear blocks: walk-forward refits train through the first, so the
    economic assertion checks behavior in the second (no cold-start excuse)."""
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2014-01-01", periods=2500)
    bear = np.zeros(2500, dtype=bool)
    bear[600:800] = True      # ~2016-04 .. 2017-01, inside training history
    bear[1800:2100] = True    # ~2020-11 .. 2022-01, evaluated out-of-sample
    mkt = np.where(bear, rng.normal(-0.002, 0.02, 2500), rng.normal(0.0006, 0.008, 2500))
    rets = pd.DataFrame({
        "EQ": mkt + rng.normal(0, 0.004, 2500),                    # equity-like
        "HEDGE": np.where(bear, rng.normal(0.0008, 0.008, 2500),   # bear asset
                          rng.normal(0.0001, 0.006, 2500)),
        "CASH": rng.normal(0.0001, 0.003, 2500),                   # bill-like
    }, index=idx)
    cfg = StrategyConfig(cash_symbol="CASH", max_weight=0.8)

    target_fn = make_regime_target_fn(rets, pd.Series(mkt, index=idx), cfg, refit_freq="2YS")
    rebal = weekly_rebalance_dates(idx[1000:])
    res = run_backtest(rets, target_fn, rebal, cost_bps=5.0)

    assert res.equity.iloc[-1] > 0.5  # didn't blow up
    assert res.metrics["n_rebalances"] > 10
    assert ((res.weights.sum(axis=1) - 1).abs() < 1e-6).all()
    assert (res.weights >= -1e-9).all().all()
    # in the second bear (regime the model has seen before), the equity-like
    # asset should carry less weight than in the post-bear bull
    bear2_w = res.weights.loc["2021-01":"2021-12"]
    bull_w = res.weights.loc["2022-07":]
    assert not bear2_w.empty and not bull_w.empty
    assert bear2_w["EQ"].mean() < bull_w["EQ"].mean()


def test_execution_lag_delays_the_fill_by_one_session():
    rets = pd.DataFrame({"A": [0.01] * 10, "B": [0.0] * 10}, index=IDX[:10])
    target = pd.Series({"A": 1.0})
    now = run_backtest(rets, lambda d: target, IDX[:1], cost_bps=0.0, execution_lag_days=0)
    lag = run_backtest(rets, lambda d: target, IDX[:1], cost_bps=0.0, execution_lag_days=1)
    # filled at the signal close: earns days 2..10; one session late: days 3..10
    assert now.equity.iloc[-1] == pytest.approx(1.01 ** 9)
    assert lag.equity.iloc[-1] == pytest.approx(1.01 ** 8)
    row = lag.rebalances.iloc[0]
    assert row["date"] == IDX[1] and row["signal_date"] == IDX[0]
    assert row["n_orders"] == 1


def test_newer_signal_replaces_a_pending_order():
    rets = pd.DataFrame({"A": [0.0] * 10, "B": [0.0] * 10}, index=IDX[:10])
    targets = iter([pd.Series({"A": 1.0}), pd.Series({"B": 1.0})])
    res = run_backtest(rets, lambda d: next(targets), IDX[[0, 1]], cost_bps=0.0,
                       no_trade_band=0.0, execution_lag_days=2)
    # the day-0 order (due day 2) is superseded by the day-1 signal (due day 3)
    assert list(res.rebalances["signal_date"]) == [IDX[1]]
    assert res.weights.iloc[-1].get("B") == pytest.approx(1.0)


def test_excess_sharpe_uses_risk_free():
    rng = np.random.default_rng(0)
    rets = pd.DataFrame({"A": rng.normal(0.0004, 0.01, 60)}, index=IDX)
    target = pd.Series({"A": 1.0})
    plain = run_backtest(rets, lambda d: target, IDX[:1], cost_bps=0.0)
    with_rf = run_backtest(rets, lambda d: target, IDX[:1], cost_bps=0.0, risk_free=0.0002)
    assert with_rf.metrics["sharpe_excess"] < plain.metrics["sharpe_excess"]


def test_monthly_rebalance_dates():
    from core.backtest import monthly_rebalance_dates, rebalance_dates
    index = pd.bdate_range("2026-01-01", "2026-03-31")
    index = index[index != "2026-01-01"]  # New Year's Day
    dates = monthly_rebalance_dates(index)
    assert list(dates) == [pd.Timestamp("2026-01-02"), pd.Timestamp("2026-02-02"),
                           pd.Timestamp("2026-03-02")]
    assert rebalance_dates(index, "monthly").equals(dates)
    with pytest.raises(ValueError):
        rebalance_dates(index, "daily")


def test_excess_sharpe_is_net_of_costs():
    """Review P2: costs used to lower equity but not the reported Sharpe."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2024-01-01", periods=120)
    rets = pd.DataFrame(rng.normal(0.0005, 0.01, (120, 2)), index=idx, columns=["A", "B"])
    flip = iter([pd.Series({"A": 1.0}), pd.Series({"B": 1.0})] * 60)
    free = run_backtest(rets, lambda d: next(flip), idx[::5], cost_bps=0.0, no_trade_band=0.0)
    flip = iter([pd.Series({"A": 1.0}), pd.Series({"B": 1.0})] * 60)
    costly = run_backtest(rets, lambda d: next(flip), idx[::5], cost_bps=150.0,
                          no_trade_band=0.0)
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]
    assert costly.metrics["sharpe_excess"] < free.metrics["sharpe_excess"] - 0.5


def test_first_day_cost_counts_in_returns():
    rets = pd.DataFrame({"A": [0.0] * 10}, index=IDX[:10])
    res = run_backtest(rets, lambda d: pd.Series({"A": 1.0}), IDX[:1], cost_bps=100.0)
    assert res.equity.iloc[0] == pytest.approx(0.99)
    assert res.metrics["ann_return"] < 0
