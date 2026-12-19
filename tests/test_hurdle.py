"""The max-Sharpe optimizer's hurdle: a fixed 2.5% a year live, the rate every
backtest used (DESIGN.md 12.9). The live app used the 13-week T-bill yield
until 2026-12, which scored 0.58 instead of 0.71 over 2007-2022. Displayed
Sharpe ratios stay in excess of the T-bill yield; ``hurdle_rate_annual: null``
restores the T-bill hurdle.
"""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import app.services as svc
from app.services import Services
from core.config import PROJECT_ROOT, StrategyConfig, load_strategy_config

ASSETS = ["SPY", "TLT", "BIL"]


def daily(annual: float) -> float:
    return (1 + annual) ** (1 / 252) - 1


def _module(path: Path):
    """A script or the research harness, loaded by path (neither is a package
    on the test path); registered while it runs, as its dataclasses need."""
    spec = importlib.util.spec_from_file_location(f"_hurdle_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


def test_the_adopted_config_runs_the_fixed_hurdle():
    assert StrategyConfig().hurdle_rate_annual == 0.025
    assert load_strategy_config().hurdle_rate_annual == 0.025


def test_the_live_hurdle_is_the_one_every_backtest_used():
    """Parity: a change to one side alone fails here (DESIGN.md 12.9)."""
    live = daily(load_strategy_config().hurdle_rate_annual)
    research = _module(PROJECT_ROOT / "research" / "autoresearch" / "prepare.py")
    review = _module(PROJECT_ROOT / "scripts" / "strategy_review.py")
    sweeps = _module(PROJECT_ROOT / "scripts" / "backtest_sweeps.py")
    assert live == pytest.approx(research.RF_DAILY_HURDLE, rel=1e-12)
    assert live == pytest.approx(review.RF_DAILY_HURDLE, rel=1e-12)
    assert live == pytest.approx(daily(sweeps.RF_ANNUAL), rel=1e-12)


def _services(monkeypatch, tbill: float, **cfg) -> Services:
    """Real Services (in-memory ledger) over SPY, TLT and BIL, the T-bill yield
    at ``tbill``. BIL's estimated return (4%) is between 2.5% and a 5% T-bill:
    the fixed hurdle sees a near-riskless asset that beats it, the T-bill
    hurdle one that doesn't, so the two targets differ."""
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    s = Services()
    s.cfg = replace(s.cfg, trade_rule="band", no_trade_band=0.0, min_trade_dollars=1.0,
                    max_weight=1.0, market_blend=0.0, **cfg)
    mu = pd.Series({"SPY": daily(0.08), "TLT": daily(0.04), "BIL": daily(0.04)})
    vol = pd.Series({"SPY": 0.010, "TLT": 0.006, "BIL": 0.0002})
    sigma = pd.DataFrame(np.diag(vol.to_numpy() ** 2), index=ASSETS, columns=ASSETS)
    monkeypatch.setattr(s, "estimates", lambda: {"mu": mu, "sigma": sigma})
    monkeypatch.setattr(s, "rf_annual", lambda: tbill)
    monkeypatch.setattr(s, "returns",
                        lambda: pd.DataFrame(index=pd.DatetimeIndex(["2026-12-17"])))
    monkeypatch.setattr(s, "session_prices", lambda: pd.Series(100.0, index=ASSETS))
    return s


def _spy_on(monkeypatch, name: str) -> list[float]:
    """The hurdle (rf argument) each call of app.services.<name> received."""
    seen: list[float] = []
    real = getattr(svc, name)

    def spy(*args):
        seen.append(args[5] if name == "suggest_trades" else args[2])
        return real(*args)
    monkeypatch.setattr(svc, name, spy)
    return seen


def test_the_live_target_is_solved_at_the_fixed_hurdle_not_the_tbill(monkeypatch):
    seen = _spy_on(monkeypatch, "max_sharpe_long_only")
    s = _services(monkeypatch, tbill=0.05)
    weights = s.optimal()["weights"]
    assert seen == [pytest.approx(daily(0.025), rel=1e-12)]
    assert weights["BIL"] > 0.9               # 4% beats 2.5% at almost no risk
    s.ledger.close()


def test_a_null_hurdle_restores_the_tbill(monkeypatch):
    seen = _spy_on(monkeypatch, "max_sharpe_long_only")
    s = _services(monkeypatch, tbill=0.05, hurdle_rate_annual=None)
    weights = s.optimal()["weights"]
    assert seen == [pytest.approx(daily(0.05), rel=1e-12)]
    assert weights["SPY"] == pytest.approx(1.0)   # the control: BIL's 4% misses 5%
    s.ledger.close()


def test_the_displayed_sharpe_stays_in_excess_of_the_tbill(monkeypatch):
    s = _services(monkeypatch, tbill=0.05)
    opt = s.optimal()
    est = s.estimates()
    w = pd.Series(opt["weights"]).reindex(est["mu"].index)
    mu_p = float(est["mu"] @ w)
    vol_p = float(np.sqrt(w @ est["sigma"] @ w))
    expected = (mu_p - daily(0.05)) / vol_p * np.sqrt(252)    # about -3.0
    # rel 1e-4: the weights shown are rounded to 1e-6; at 2.5% it would read +4.6
    assert opt["stats"]["sharpe"] == pytest.approx(expected, rel=1e-4)
    s.ledger.close()


def test_orders_are_ranked_against_the_hurdle_the_target_was_solved_at(monkeypatch):
    """suggest_trades ranks and reports orders by the marginal Sharpe of the
    optimizer's objective: the same hurdle, not the T-bill."""
    seen = _spy_on(monkeypatch, "suggest_trades")
    s = _services(monkeypatch, tbill=0.05)
    s.ledger.set_cash(1000.0)
    res = s.suggestions()
    assert seen == [pytest.approx(daily(0.025), rel=1e-12)]
    assert {t["symbol"] for t in res["trades"]} >= {"BIL"}
    s.ledger.close()
