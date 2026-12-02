"""Which closes gate a decision: the market and everything the orders price —
not positions the strategy never trades (review P1 follow-up)."""

import pandas as pd

import app.services as svc
from app.services import Services
from core.data.prices import MARKET_TZ

MODEL = ["SPY", "TLT"]


def _panel(symbols, days=6, missing=()):
    """Final (stamped after the close) rows for every symbol and day, minus ``missing``."""
    idx = pd.bdate_range("2026-11-02", periods=days)
    rows = [{"date": d, "symbol": s, "close": 100.0} for s in symbols for d in idx
            if (s, d) not in missing]
    frame = pd.DataFrame(rows)
    frame["fetched_at"] = ((frame["date"] + pd.Timedelta(hours=17))
                           .dt.tz_localize(MARKET_TZ).dt.tz_convert("UTC"))
    return frame, idx


def _services(monkeypatch, tmp_path, panel):
    cache = tmp_path / "prices.parquet"
    panel.to_parquet(cache)
    monkeypatch.setattr(svc, "PRICES_PATH", cache)
    monkeypatch.setattr(svc, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(svc, "LEDGER_PATH", ":memory:")
    monkeypatch.setattr(svc, "load_universe_seed",
                        lambda: [{"symbol": s, "category": "broad_equity"} for s in MODEL])
    s = Services()
    monkeypatch.setattr(s, "model_symbols", lambda: list(MODEL))
    return s


def test_a_position_outside_the_strategy_never_holds_back_the_alert(monkeypatch, tmp_path):
    idx = pd.bdate_range("2026-11-02", periods=6)
    panel, _ = _panel(["^GSPC", *MODEL, "NVDA"], missing={("NVDA", idx[-1])})
    s = _services(monkeypatch, tmp_path, panel)
    s.ledger.record_trade("NVDA", "buy", 3, 150.0, "2026-10-01")   # held, not optimized
    assert "NVDA" not in s.decision_symbols()
    assert s.missing_closes(idx[-1]) == []


def test_a_strategy_asset_or_the_market_without_its_close_still_blocks(monkeypatch, tmp_path):
    idx = pd.bdate_range("2026-11-02", periods=6)
    panel, _ = _panel(["^GSPC", *MODEL], missing={("TLT", idx[-1])})
    s = _services(monkeypatch, tmp_path, panel)
    assert s.missing_closes(idx[-1]) == ["TLT"]
