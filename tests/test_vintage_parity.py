"""Live inference conditions on exactly the regime paths the backtest validated.

Review P2: live relabelled all history with the newest weekly fit, whose
parameters had seen later data; the backtest stitched yearly walk-forward
fits. Both now go through core.regimes.vintages — this pins that the app's
stitched paths (fitted and cached by the refit job, read back by inference)
equal the backtest pipeline's, date for date.
"""

import numpy as np
import pandas as pd
import pytest

import app.services as svc
from app.services import Services
from core.backtest import precompute_regime_paths
from core.data import daily_returns

pytestmark = pytest.mark.slow

ASSETS = ["AAA", "BBB"]


def _panel(seed=3):
    """Closes from 2006 (before train_start) with planted bull/bear stretches."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2006-06-01", "2012-09-28")
    n = len(idx)
    bear = np.zeros(n, dtype=bool)
    for start in (500, 900, 1350):
        bear[start:start + 120] = True
    drift, vol = np.where(bear, -0.0012, 0.0005), np.where(bear, 0.022, 0.009)
    frames = []
    for sym in ["^GSPC", *ASSETS, "BIL", "SPY"]:
        close = 100 * np.cumprod(1 + rng.normal(drift, vol))
        frames.append(pd.DataFrame({"date": idx, "symbol": sym, "close": close}))
    frames.append(pd.DataFrame({"date": idx, "symbol": "^IRX", "close": 2.0}))
    frames.append(pd.DataFrame({"date": idx, "symbol": "^VIX", "close": 15 + 10 * bear}))
    panel = pd.concat(frames, ignore_index=True)
    # downloaded after each close: final rows (core.data.final_mask)
    return panel.assign(fetched_at=(panel["date"] + pd.Timedelta(hours=17))
                        .dt.tz_localize("America/New_York").dt.tz_convert("UTC"))


def test_live_paths_equal_the_backtest_paths(monkeypatch, tmp_path):
    cache = tmp_path / "prices.parquet"
    monkeypatch.setattr(svc, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(svc, "PRICES_PATH", cache)
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    monkeypatch.setattr(svc, "load_universe_seed",
                        lambda: [{"symbol": s, "category": "broad_equity"} for s in ASSETS])
    panel = _panel()
    panel.to_parquet(cache)

    live = Services()
    cfg = live.cfg
    assert cfg.train_start  # the parity claim is about a shared training window
    live.ensure_vintages(n_jobs=1)      # the refit job
    live.invalidate()

    # the backtest's inputs: exchange-calendar returns from the training start
    close = panel.pivot(index="date", columns="symbol", values="close")
    rets = daily_returns(close).loc[cfg.train_start:]
    mkt = rets[cfg.market_symbol].dropna()
    bt_market, bt_assets = precompute_regime_paths(rets[ASSETS], mkt, cfg, "YS")

    pd.testing.assert_frame_equal(live._market_probs(), bt_market, check_freq=False)
    for sym in ASSETS:
        pd.testing.assert_frame_equal(live._asset_probs(sym), bt_assets[sym],
                                      check_freq=False)
    # yearly vintages: one per Jan 1 with 750+ days of history before it
    # (named for the training data they were fitted on: <boundary>.<fingerprint>)
    assert sorted(p.name.split(".")[0] for p in
                  (tmp_path / "models" / "vintages" / "AAA").glob("*.joblib")) \
        == ["2011-01-01", "2012-01-01"]

    # inference never fits: a second process reading the same store gets the
    # same paths from disk, and a missing vintage means "not ready", not a refit
    again = Services()
    pd.testing.assert_frame_equal(again._market_probs(), bt_market, check_freq=False)
    for f in (tmp_path / "models" / "vintages" / "AAA").glob("2012-01-01.*.joblib"):
        f.unlink()
    again.invalidate()
    assert again._asset_probs("AAA") is None
    assert "AAA" not in again.model_symbols()
    # a refit cut short is not "ready": the decision waits for it
    assert not again.models_ready()


def test_a_proxied_member_does_not_drop_the_rest(monkeypatch, tmp_path):
    """Re-verification: with any proxy_symbol in the universe, every other
    row's proxy read as NaN, which is truthy, so their series lookups failed
    and they silently left the strategy."""
    cache = tmp_path / "prices.parquet"
    monkeypatch.setattr(svc, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(svc, "PRICES_PATH", cache)
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    seed = [{"symbol": "AAA", "category": "broad_equity"},
            {"symbol": "WRAP", "category": "broad_equity", "proxy_symbol": "BBB"}]
    monkeypatch.setattr(svc, "load_universe_seed", lambda: seed)
    _panel().to_parquet(cache)
    s = Services()
    assert s._proxy("AAA") is None and s._proxy("WRAP") == "BBB"
    s.ensure_vintages(n_jobs=1)
    s.invalidate()
    assert set(s.model_symbols()) == {"AAA", "WRAP"} and s.models_ready()
