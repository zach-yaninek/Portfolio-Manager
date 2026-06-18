"""Cache-invalidation contract for the Services memoization layer.

Every derived result (optimal, asset_regimes, estimates, risk, ...) is memoized
in Services._memo and only recomputed when the cache is invalidated. These tests
pin that contract down without touching the network or fitting models.
"""

import pandas as pd
import pytest

import app.services as svc
from app.services import Services


@pytest.fixture
def services(monkeypatch):
    """A Services backed by an in-memory ledger and a no-op price refresh."""
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    monkeypatch.setattr(svc, "update_price_cache", lambda *a, **k: None)
    return Services()


def test_refresh_prices_clears_memo(services):
    services._memo["optimal"] = object()
    services.refresh_prices()
    assert services._memo == {}


def test_invalidate_clears_memo(services):
    services._memo["asset_regimes"] = object()
    services.invalidate()
    assert services._memo == {}


def test_cached_recomputes_only_after_invalidation(services):
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return calls["n"]

    assert services._cached("k", compute) == 1
    assert services._cached("k", compute) == 1  # served from cache, no recompute
    assert calls["n"] == 1

    services.invalidate()
    assert services._cached("k", compute) == 2  # recomputed after invalidation
    assert calls["n"] == 2


def test_cache_hit_returns_identical_object(services):
    """A cache hit returns the *same* object — this is why optimal()'s
    computed_at is stable across requests and only advances on a real recompute."""
    first = services._cached("k", lambda: {"computed_at": "2026-06-18T16:35:00-04:00"})
    second = services._cached("k", lambda: {"computed_at": "different"})
    assert first is second


def test_refresh_prices_calls_update_with_universe_symbols(monkeypatch):
    """refresh_prices feeds the universe + indicator symbols into the fetch."""
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    captured = {}

    def fake_update(symbols, path):
        captured["symbols"] = symbols

    monkeypatch.setattr(svc, "update_price_cache", fake_update)
    s = Services()
    s.refresh_prices()
    for indicator in s.indicator_symbols():
        assert indicator in captured["symbols"]
