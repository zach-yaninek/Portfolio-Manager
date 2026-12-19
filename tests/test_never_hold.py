"""Categories the strategy models but never holds (never_hold_categories).

The inverse ETFs stay in the estimates (their regimes and correlations), but
the optimizer gives them zero weight, live and in the backtest, so a position
already held is sold by the strategy rather than stranded outside it the way
exclude_categories would leave it (DESIGN.md 12.8).
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import app.services as svc
from app.services import Services
from core.backtest import make_regime_target_fn
from core.config import StrategyConfig, load_strategy_config, load_universe_seed, never_hold_symbols

ASSETS = ["SPY", "TLT", "SH", "BIL"]


def test_the_adopted_config_never_holds_the_inverse_etfs():
    cfg = load_strategy_config()
    assert StrategyConfig().never_hold_categories == ()
    assert cfg.never_hold_categories == ("inverse",)
    assert never_hold_symbols(cfg, load_universe_seed()) == ["SH", "PSQ"]
    assert "inverse" not in cfg.exclude_categories       # modeled, and sold if held


def _services(monkeypatch, never_hold: tuple[str, ...]) -> Services:
    """Real Services (in-memory ledger, seeded universe) over four assets where
    SH has the best mean and hedges SPY: the free optimizer wants it."""
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    s = Services()
    s.cfg = replace(s.cfg, never_hold_categories=never_hold, trade_rule="band",
                    no_trade_band=0.0, min_trade_dollars=1.0)
    mu = pd.Series({"SPY": 4e-4, "TLT": 2e-4, "SH": 6e-4, "BIL": 1e-4})
    vol = pd.Series({"SPY": 0.010, "TLT": 0.008, "SH": 0.010, "BIL": 0.001})
    corr = pd.DataFrame(np.eye(4), index=ASSETS, columns=ASSETS)
    corr.loc["SPY", "SH"] = corr.loc["SH", "SPY"] = -0.9
    sigma = corr * np.outer(vol, vol)
    monkeypatch.setattr(s, "estimates", lambda: {"mu": mu, "sigma": sigma})
    monkeypatch.setattr(s, "rf_daily", lambda: 0.0)
    monkeypatch.setattr(s, "returns",
                        lambda: pd.DataFrame(index=pd.DatetimeIndex(["2026-12-17"])))
    monkeypatch.setattr(s, "session_prices", lambda: pd.Series(100.0, index=ASSETS))
    return s


def test_live_target_gives_a_never_hold_category_zero_weight(monkeypatch):
    free = _services(monkeypatch, ()).optimal()["weights"]
    assert free["SH"] > 0.05                               # the control: it is wanted
    s = _services(monkeypatch, ("inverse",))
    weights = s.optimal()["weights"]
    assert weights.get("SH", 0.0) == 0.0
    assert sum(weights.values()) == pytest.approx(1.0)
    assert set(weights) == set(ASSETS)                     # still a modeled asset
    s.ledger.close()


def test_a_held_never_hold_position_is_sold_not_left_outside(monkeypatch):
    s = _services(monkeypatch, ("inverse",))
    s.ledger.record_trade("SH", "buy", 10.0, 100.0, "2026-01-02")
    s.ledger.set_cash(1000.0)
    res = s.suggestions()
    assert [u["symbol"] for u in res["unmanaged"]] == []
    sells = [t for t in res["trades"] if t["symbol"] == "SH"]
    assert len(sells) == 1 and sells[0]["side"] == "sell"
    assert sells[0]["target_weight"] == 0.0
    assert sells[0]["dollars"] == pytest.approx(-1000.0)
    s.ledger.close()


def test_backtest_target_never_holds_the_listed_symbols():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.01, len(idx))
    rets = pd.DataFrame({"EQ": 5e-4 + noise,
                         "HEDGE": 8e-4 - 0.8 * noise + rng.normal(0.0, 0.002, len(idx)),
                         "CASH": 1e-4 + rng.normal(0.0, 1e-4, len(idx))}, index=idx)
    probs = pd.DataFrame({"bull": 0.9, "bear": 0.1}, index=idx)
    paths = (probs, {sym: probs for sym in rets.columns})
    cfg = StrategyConfig(cash_symbol="CASH", max_weight=0.8, market_blend=0.0)
    free = make_regime_target_fn(rets, rets["EQ"], cfg, paths=paths)(idx[-1])
    assert free.get("HEDGE", 0.0) > 0.05                   # the control
    held = make_regime_target_fn(rets, rets["EQ"], cfg, paths=paths,
                                 never_hold=["HEDGE"])(idx[-1])
    assert held.get("HEDGE", 0.0) == 0.0
    assert held.sum() == pytest.approx(1.0)
