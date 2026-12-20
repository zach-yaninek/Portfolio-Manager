"""Which closes gate a decision: the market and everything the orders price —
not positions the strategy never trades (review P1 follow-up)."""

from dataclasses import replace

import pandas as pd
import pytest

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


def test_a_models_proxy_series_must_have_its_close_too(monkeypatch, tmp_path):
    """Review round 4: IBIT's own close was current while BTC-USD, the series
    its model reads, was a session behind — and nothing noticed."""
    idx = pd.bdate_range("2026-11-02", periods=6)
    panel, _ = _panel(["^GSPC", *MODEL, "IBIT", "BTC-USD"], missing={("BTC-USD", idx[-1])})
    s = _services(monkeypatch, tmp_path, panel)
    monkeypatch.setattr(s, "model_symbols", lambda: [*MODEL, "IBIT"])
    monkeypatch.setattr(s, "_proxy", lambda sym: "BTC-USD" if sym == "IBIT" else None)
    assert "BTC-USD" in s.decision_symbols()
    assert s.missing_closes(idx[-1]) == ["BTC-USD"]


def test_the_risk_free_rate_comes_from_a_final_quote(monkeypatch, tmp_path):
    """Review round 4: the hurdle read the newest raw ^IRX row, so the next
    morning's partial quote changed the previous session's allocation."""
    panel, idx = _panel(["^GSPC", *MODEL])
    irx = panel[panel["symbol"] == "SPY"].assign(symbol="^IRX", close=5.0)
    morning = irx.tail(1).assign(date=idx[-1] + pd.Timedelta(days=3), close=9.0,
                                 fetched_at=pd.Timestamp.now(tz="UTC"))   # partial: today
    s = _services(monkeypatch, tmp_path, pd.concat([panel, irx, morning]))
    assert s.rf_annual() == pytest.approx(0.05)


def test_a_symbol_whose_history_is_refused_keeps_holding_the_decision(monkeypatch, tmp_path):
    """Verification of review round 5: a symbol frozen because its refreshed
    history is refused stopped printing, and after six sessions the "halted"
    rule let decisions go ahead without it. It now holds the decision while
    the provider still has the session's bar, and the problem email can say
    why. A refused symbol the provider stopped printing (delisted) falls back
    to the halted rule instead of holding every decision forever."""
    import json
    idx = pd.bdate_range("2026-11-02", periods=8)
    panel, _ = _panel(["^GSPC", *MODEL], days=8,
                      missing={("TLT", d) for d in idx[1:]})          # quiet for 7 sessions
    s = _services(monkeypatch, tmp_path, panel)
    assert s.missing_closes(idx[-1]) == []                             # looks halted
    memory = tmp_path / "prices.coverage.json"
    entry = {"shape": "x", "since": "2026-11-03T22:00:00+00:00", "grown_from": "2026-11-03",
             "problem": "starts 2010-01-04, after the cached history (2002-07-30)",
             "manual": True, "last": idx[-1].date().isoformat()}
    memory.write_text(json.dumps({"TLT": entry}))
    assert s.missing_closes(idx[-1]) == ["TLT"]                        # held back by us
    assert "starts 2010-01-04" in s.refused_histories()["TLT"]
    assert "delete" in s.stuck_prices()["TLT"]
    memory.write_text(json.dumps({"TLT": {**entry, "last": idx[-2].date().isoformat()}}))
    assert s.missing_closes(idx[-1]) == ["TLT"]       # one short download: still held
    memory.write_text(json.dumps({"TLT": {**entry, "last": "2026-11-03"}}))
    assert s.missing_closes(idx[-1]) == []            # silent all window (delisted): halted


def test_a_refused_symbol_holds_the_decision_even_with_a_cached_close(monkeypatch, tmp_path):
    """Review (P2): the provider corrected BIL's cached $100 close and the full
    refresh came back empty; the refusal was kept, but the decision went ahead
    on the disputed close because the session had a cached value."""
    import json
    idx = pd.bdate_range("2026-11-02", periods=6)
    panel, _ = _panel(["^GSPC", *MODEL])                               # every close cached
    s = _services(monkeypatch, tmp_path, panel)
    assert s.missing_closes(idx[-1]) == []
    (tmp_path / "prices.coverage.json").write_text(json.dumps({"TLT": {
        "problem": "came back empty", "manual": False, "last": idx[-1].date().isoformat()}}))
    assert s.missing_closes(idx[-1]) == ["TLT"]


def _refuse(tmp_path, symbol, session):
    import json
    (tmp_path / "prices.coverage.json").write_text(json.dumps({symbol: {
        "problem": "came back empty", "manual": False, "last": session.date().isoformat()}}))


def test_a_disputed_risk_free_rate_holds_the_decision(monkeypatch, tmp_path):
    """Review (P2): the decision gate covered the decision symbols, but the
    risk-free quote sets the optimizer's hurdle; a refused ^IRX correction
    passed (the target moved from 72% SPY/TLT to 100% BIL). Since 2026-12 the
    hurdle is a fixed rate (DESIGN.md 12.9): this holds with the T-bill
    hurdle (hurdle_rate_annual: null), the next test covers the fixed one."""
    idx = pd.bdate_range("2026-11-02", periods=6)
    panel, _ = _panel(["^GSPC", *MODEL, "^IRX"])
    s = _services(monkeypatch, tmp_path, panel)
    s.cfg = replace(s.cfg, hurdle_rate_annual=None)
    assert s.missing_closes(idx[-1]) == []
    _refuse(tmp_path, "^IRX", idx[-1])
    assert s.missing_closes(idx[-1]) == ["^IRX"]


def test_with_the_fixed_hurdle_a_disputed_tbill_quote_holds_nothing(monkeypatch, tmp_path):
    """The fixed hurdle (DESIGN.md 12.9) leaves the T-bill quote nothing an
    order depends on, only the displayed Sharpe, so a refused ^IRX correction
    mustn't hold back the alert. A disputed decision symbol still does."""
    idx = pd.bdate_range("2026-11-02", periods=6)
    panel, _ = _panel(["^GSPC", *MODEL, "^IRX"])
    s = _services(monkeypatch, tmp_path, panel)
    assert s.cfg.hurdle_rate_annual == 0.025
    _refuse(tmp_path, "^IRX", idx[-1])
    assert s.missing_closes(idx[-1]) == []
    _refuse(tmp_path, "TLT", idx[-1])
    assert s.missing_closes(idx[-1]) == ["TLT"]


def test_with_gbt_forecasts_a_disputed_tbill_quote_still_holds(monkeypatch, tmp_path):
    """Review: the GBT forecaster's term spread (^TNX - ^IRX) feeds the
    estimates (forecast_source: gbt), so with it the T-bill quote feeds the
    orders even at the fixed hurdle: a refused ^IRX correction holds."""
    idx = pd.bdate_range("2026-11-02", periods=6)
    panel, _ = _panel(["^GSPC", *MODEL, "^IRX"])
    s = _services(monkeypatch, tmp_path, panel)
    s.cfg = replace(s.cfg, forecast_source="gbt")
    assert s.cfg.hurdle_rate_annual == 0.025
    _refuse(tmp_path, "^IRX", idx[-1])
    assert s.missing_closes(idx[-1]) == ["^IRX"]


def test_a_stale_proxy_behind_a_live_wrapper_holds_the_decision(monkeypatch, tmp_path):
    """Review (P2): a proxy quiet for the whole window read as halted, so a
    wrapper still trading (IBIT) was sized on a regime from stale BTC-USD."""
    idx = pd.bdate_range("2026-11-02", periods=8)
    panel, _ = _panel(["^GSPC", *MODEL, "IBIT", "BTC-USD"], days=8,
                      missing={("BTC-USD", d) for d in idx[1:]})       # quiet for 7 sessions
    s = _services(monkeypatch, tmp_path, panel)
    monkeypatch.setattr(s, "model_symbols", lambda: [*MODEL, "IBIT"])
    monkeypatch.setattr(s, "_proxy", lambda sym: "BTC-USD" if sym == "IBIT" else None)
    assert s.missing_closes(idx[-1]) == ["BTC-USD"]


def test_a_stale_proxy_shared_by_two_wrappers_holds_while_either_trades(monkeypatch, tmp_path):
    """Check of the review-6 fix: with two wrappers on one proxy only the
    last one counted, so a halted FBTC hid a live IBIT."""
    idx = pd.bdate_range("2026-11-02", periods=8)
    panel, _ = _panel(["^GSPC", *MODEL, "IBIT", "FBTC", "BTC-USD"], days=8,
                      missing={("BTC-USD", d) for d in idx[1:]}
                      | {("FBTC", d) for d in idx[2:]})               # halted for the window
    s = _services(monkeypatch, tmp_path, panel)
    monkeypatch.setattr(s, "model_symbols", lambda: [*MODEL, "IBIT", "FBTC"])
    monkeypatch.setattr(s, "_proxy", lambda sym: "BTC-USD" if sym in ("IBIT", "FBTC") else None)
    assert s.missing_closes(idx[-1]) == ["BTC-USD"]
