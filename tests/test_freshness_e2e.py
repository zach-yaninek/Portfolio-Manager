"""End-to-end proof that optimal weights and analytics use the latest bar — but
only after the cache is invalidated (what a price refresh does).

Builds a tiny synthetic world with real fitted CJMs so the freshness contract is
exercised against genuine inference, not mocks. Marked slow (fits models).
"""

import numpy as np
import pandas as pd
import pytest

import app.services as svc
from app.services import Services
from core.regimes import AssetRegimeModel

pytestmark = pytest.mark.slow

ASSETS = ["AAA", "BBB", "CCC", "DDD"]  # >= ceil(1/max_weight) so the optimizer is feasible
INDICATORS = ["^GSPC", "^VIX", "^IRX", "BIL", "SPY"]


def _synthetic_panel(periods=800, seed=7):
    """Long-format closes with a planted bull -> bear -> bull regime path."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=periods)
    drift = np.r_[np.full(400, 0.0006), np.full(150, -0.0010), np.full(periods - 550, 0.0006)]
    vol = np.r_[np.full(400, 0.008), np.full(150, 0.020), np.full(periods - 550, 0.008)]

    frames = []
    for sym in ["^GSPC", *ASSETS, "BIL", "SPY"]:
        ret = rng.normal(drift, vol)
        close = 100 * np.cumprod(1 + ret)
        frames.append(pd.DataFrame({"date": idx, "symbol": sym, "close": close}))
    # level series (not return-driven): yield and a vol index
    frames.append(pd.DataFrame({"date": idx, "symbol": "^IRX", "close": 5.0}))
    frames.append(pd.DataFrame({"date": idx, "symbol": "^VIX",
                                "close": 15 + 10 * (vol > 0.01)}))
    return pd.concat(frames, ignore_index=True)


def _append_bar(panel: pd.DataFrame) -> pd.DataFrame:
    """One more trading day, last close nudged, for every symbol."""
    last_date = panel["date"].max()
    new_date = last_date + pd.tseries.offsets.BDay(1)
    last = panel[panel["date"] == last_date].copy()
    last["date"] = new_date
    last["close"] = last["close"] * 1.001
    return pd.concat([panel, last], ignore_index=True)


def test_outputs_reflect_latest_bar_only_after_invalidation(monkeypatch, tmp_path):
    models = tmp_path / "models"
    cache = tmp_path / "prices.parquet"
    monkeypatch.setattr(svc, "MODELS_DIR", models)
    monkeypatch.setattr(svc, "PRICES_PATH", cache)
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    # a category the optimizer trades (config excludes single stocks)
    monkeypatch.setattr(svc, "load_universe_seed",
                        lambda: [{"symbol": s, "category": "broad_equity"} for s in ASSETS])

    _synthetic_panel().to_parquet(cache)
    s = Services()

    # fit a market CJM + one per asset (mirrors the weekly refit job)
    cfg = s.cfg
    AssetRegimeModel(jump_penalty=cfg.jump_penalty, halflives=cfg.feature_halflives) \
        .fit(s.returns()[cfg.market_symbol].dropna()).save(models / "market_cjm.joblib")
    for sym in ASSETS:
        AssetRegimeModel(jump_penalty=cfg.jump_penalty, halflives=cfg.feature_halflives) \
            .fit(s._asset_series(sym)).save(models / f"{sym}_cjm.joblib")
    s.invalidate()  # drop the returns cached during fitting

    # --- 1. baseline: results computed off the original last bar
    opt_before = s.optimal()
    ar_before = s.asset_regimes()
    mr_before = s.market_regime()
    assert opt_before is not None
    last_date = str(pd.read_parquet(cache)["date"].max().date())
    assert opt_before["as_of"] == last_date
    assert any(r["p_bear"] is not None for r in ar_before)

    # --- 2. new bar lands on disk but no refresh/invalidation: results unchanged
    new_panel = _append_bar(pd.read_parquet(cache))
    new_panel.to_parquet(cache)
    new_date = str(new_panel["date"].max().date())
    assert new_date != last_date

    assert s.optimal() is opt_before          # stale read: same cached object
    assert s.asset_regimes() is ar_before
    assert s.market_regime()["as_of"] == last_date

    # --- 3. invalidate (what refresh_prices does) -> recompute uses the new bar
    s.invalidate()
    opt_after = s.optimal()
    assert opt_after is not opt_before
    assert opt_after["as_of"] == new_date
    assert opt_after["computed_at"] >= opt_before["computed_at"]
    assert s.market_regime()["as_of"] == new_date
    assert s.asset_regimes() is not ar_before
