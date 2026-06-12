import numpy as np
import pandas as pd
import pytest

from core.backtest import run_backtest
from core.execution import make_smart_rule_fn, smart_trade_decision

CURRENT = pd.Series({"A": 0.6, "B": 0.4})
TARGET = pd.Series({"A": 0.4, "B": 0.6})  # ||delta||_1 = 0.4


def test_trades_when_gain_exceeds_cost():
    mu = pd.Series({"A": -0.001, "B": 0.001})  # gain = mu . delta = 0.0004
    res = smart_trade_decision(CURRENT, TARGET, mu, cost_bps=5.0)  # cost = 0.0002
    assert res["trade"]
    assert res["expected_gain"] == pytest.approx(0.0004)
    assert res["cost"] == pytest.approx(0.0002)
    assert res["net_benefit"] == pytest.approx(0.0002)


def test_holds_when_cost_exceeds_gain():
    mu = pd.Series({"A": -0.0001, "B": 0.0001})  # gain = 0.00004 < cost 0.0002
    assert not smart_trade_decision(CURRENT, TARGET, mu, cost_bps=5.0)["trade"]


def test_horizon_scales_gain_not_cost():
    mu = pd.Series({"A": -0.00012, "B": 0.00012})
    daily = smart_trade_decision(CURRENT, TARGET, mu, 5.0, horizon_days=1)
    weekly = smart_trade_decision(CURRENT, TARGET, mu, 5.0, horizon_days=5)
    assert not daily["trade"] and weekly["trade"]  # gain x5, cost unchanged
    assert weekly["cost"] == pytest.approx(daily["cost"])


def test_missing_forecast_is_conservative():
    # asset entering the target without a forecast: zero gain, full cost
    mu = pd.Series({"A": 0.001})  # no forecast for B
    res = smart_trade_decision(pd.Series({"A": 1.0}), pd.Series({"B": 1.0}), mu, 5.0)
    assert res["expected_gain"] == pytest.approx(-0.001)  # only the exit leg counts
    assert not res["trade"]


def test_engine_rebalance_filter_blocks_trades():
    idx = pd.bdate_range("2024-01-01", periods=30)
    rets = pd.DataFrame({"A": [0.001] * 30, "B": [0.0] * 30}, index=idx)
    target = pd.Series({"A": 0.5, "B": 0.5})
    blocked = run_backtest(rets, lambda d: target, idx[:1],
                           rebalance_filter=lambda d, c, t: False)
    allowed = run_backtest(rets, lambda d: target, idx[:1],
                           rebalance_filter=lambda d, c, t: True)
    assert blocked.metrics["n_rebalances"] == 0
    assert allowed.metrics["n_rebalances"] == 1


def test_make_smart_rule_fn_reads_estimates_cache():
    date = pd.Timestamp("2026-06-12")
    cache = {date: ({"A": -0.001, "B": 0.001}, None, None)}
    rule = make_smart_rule_fn(cache, cost_bps=5.0)
    assert rule(date, CURRENT, TARGET)
    rule_pricey = make_smart_rule_fn(cache, cost_bps=50.0)  # cost 0.002 > gain
    assert not rule_pricey(date, CURRENT, TARGET)
    # unknown date fails open
    assert rule(pd.Timestamp("2030-01-01"), CURRENT, TARGET)


def test_smart_rule_reduces_turnover_on_noise():
    """Targets jitter around 50/50 with no return edge: the rule should veto
    most rebalances that a pure band strategy would execute."""
    rng = np.random.default_rng(8)
    idx = pd.bdate_range("2023-01-01", periods=260)
    rets = pd.DataFrame(rng.normal(0.0, 0.01, (260, 2)), index=idx, columns=["A", "B"])
    mu = pd.Series({"A": 0.00005, "B": 0.00005})  # tiny, symmetric edge

    def jitter_target(date):
        w = 0.5 + rng.uniform(-0.05, 0.05)
        return pd.Series({"A": w, "B": 1 - w})

    cache = {d: ({"A": mu["A"], "B": mu["B"]}, None, None) for d in idx}
    band_only = run_backtest(rets, jitter_target, idx, no_trade_band=0.0)
    smart = run_backtest(rets, jitter_target, idx, no_trade_band=0.0,
                         rebalance_filter=make_smart_rule_fn(cache, cost_bps=5.0))
    assert smart.metrics["n_rebalances"] < band_only.metrics["n_rebalances"] * 0.2
    assert smart.metrics["turnover_per_year"] < band_only.metrics["turnover_per_year"] * 0.2
