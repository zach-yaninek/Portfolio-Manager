"""HTTP surface added for zero-touch use: settings, fills, alerts, dashboard."""

import pandas as pd
import pytest
from asgi import ASGIClient

import app.main as main
import app.state as state_mod
from core.portfolio import Ledger


@pytest.fixture
def client(monkeypatch, tmp_path):
    ledger = Ledger(":memory:")
    monkeypatch.setattr(main.services, "ledger", ledger)
    monkeypatch.setattr(main.services, "_memo", {})
    monkeypatch.setattr(state_mod, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(state_mod, "LOCK_PATH", tmp_path / ".lock")
    # no lifespan events: the scheduler never starts in tests
    yield ASGIClient(main.app)
    ledger.close()


def test_settings_roundtrip(client):
    assert client.get("/api/settings").json()["cash"] == 0.0
    res = client.put("/api/settings", json={"cash": 1234.5, "email_checkin": False})
    body = res.json()
    assert body["cash"] == 1234.5 and body["email_checkin"] is False
    assert body["email_enabled"] is True
    assert client.put("/api/settings", json={"cash": -1}).status_code == 422


def test_record_executed_orders_sells_first_and_moves_cash(client):
    main.services.ledger.record_trade("TLT", "buy", 10, 90.0, "2026-11-02")
    client.put("/api/settings", json={"cash": 100.0})
    res = client.post("/api/trades/executed", json={
        "executed_at": "2026-11-10",
        # buy listed first on purpose: needs the sell's proceeds
        "trades": [{"symbol": "SPY", "side": "buy", "quantity": 1.0, "price": 700.0},
                   {"symbol": "TLT", "side": "sell", "quantity": 10.0, "price": 91.0}],
    })
    assert res.status_code == 200, res.text
    assert res.json() == {"recorded": 2, "cash": pytest.approx(100 + 910 - 700),
                          "cash_owed": 0.0}
    pos = main.services.ledger.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == {"SPY": 1.0}


def test_what_recorded_buys_cost_beyond_the_cash_is_owed_until_settled(client):
    """Cash never goes below $0: what a buy recorded as executed costs
    beyond it is owed — shown with the cash, paid first by the next cash a
    record brings in, and settled by saving your cash (the same amount too)."""
    main.services.ledger.record_trade("TLT", "buy", 10, 90.0, "2026-11-02")
    client.put("/api/settings", json={"cash": 100.0})
    res = client.post("/api/trades/executed", json={
        "executed_at": "2026-11-10",
        "trades": [{"symbol": "SPY", "side": "buy", "quantity": 1.0, "price": 700.0}]})
    assert res.json() == {"recorded": 1, "cash": 0.0, "cash_owed": pytest.approx(600.0)}
    assert client.get("/api/settings").json()["cash_owed"] == pytest.approx(600.0)
    res = client.post("/api/trades/executed", json={
        "executed_at": "2026-11-10",
        "trades": [{"symbol": "TLT", "side": "sell", "quantity": 5.0, "price": 91.0}]})
    assert res.json() == {"recorded": 1, "cash": 0.0, "cash_owed": pytest.approx(145.0)}
    body = client.put("/api/settings", json={"cash": 0.0}).json()
    assert body["cash"] == 0.0 and body["cash_owed"] == 0.0


def test_record_executed_is_all_or_nothing(client):
    """A rejected row (here an oversell) books nothing and moves no cash, so
    the user can fix it and resubmit without double booking the rest."""
    main.services.ledger.record_trade("TLT", "buy", 1, 90.0, "2026-11-02")
    res = client.post("/api/trades/executed", json={
        "trades": [{"symbol": "TLT", "side": "sell", "quantity": 1.0, "price": 91.0},
                   {"symbol": "IEF", "side": "sell", "quantity": 5.0, "price": 95.0}]})
    assert res.status_code == 422 and "nothing was recorded" in res.json()["detail"]
    assert main.services.ledger.positions().set_index("symbol")["quantity"].to_dict() \
        == {"TLT": 1.0}
    assert main.services.cash() == 0.0


def test_alerts_status_shape(client, monkeypatch):
    monkeypatch.setattr(main.notify, "config_summary", lambda: {"configured": False})
    state_mod.save_state({"last_processed_session": "2026-11-27",
                          "last_report": {"session": "2026-11-27", "kind": "hold"}})
    body = client.get("/api/alerts/status").json()
    assert body["email"] == {"configured": False}
    assert body["last_processed_session"] == "2026-11-27"
    assert body["last_report"]["kind"] == "hold"
    assert body["prefs"]["email_enabled"] is True


def test_alert_test_requires_configuration(client, monkeypatch):
    monkeypatch.setattr(main.notify, "configured", lambda: False)
    assert client.post("/api/alerts/test").status_code == 409


def test_dashboard_served_from_same_origin(client):
    res = client.get("/")
    assert res.status_code == 200
    if main.FRONTEND_DIST.exists():
        assert '<div id="root">' in res.text
    else:
        assert "pfm build" in res.text
    # API routes still win over the static mount
    assert client.get("/api/settings").headers["content-type"].startswith("application/json")


def test_sync_holdings_endpoint(client, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(main.services, "latest_prices",
                        lambda: pd.Series({"SPY": 700.0, "BIL": 91.5}))
    res = client.post("/api/holdings/sync", json={"holdings": {"SPY": 2, "BIL": 10},
                                                  "cash": 250})
    assert res.status_code == 200, res.text
    assert {a["symbol"] for a in res.json()["adjustments"]} == {"SPY", "BIL"}
    assert res.json()["cash"] == 250


def test_foreign_origins_and_hosts_are_refused(client):
    # a web page the user happens to visit can't drive the local service
    evil = client.post("/api/jobs/daily", headers={"origin": "https://evil.example"})
    assert evil.status_code == 403
    rebind = client.get("/api/settings", headers={"host": "evil.example:8000"})
    assert rebind.status_code == 403
    # the dashboard itself (same origin) and CLI calls (no Origin) still work
    ok = client.put("/api/settings", json={"cash": 1.0},
                    headers={"origin": "http://localhost:8000"})
    assert ok.status_code == 200
    assert client.put("/api/settings", json={"cash": 2.0}).status_code == 200



def test_saved_signal_reports_recorded_fills_and_email_delivery(client):
    report = {"session": "2026-11-27", "kind": "rebalance", "trades": []}
    meta = {"ledger_version": main.services.ledger.trades_version(), "email": None}
    state_mod.save_state({"last_report": report, "last_report_meta": meta})
    body = client.get("/api/signals/latest").json()
    assert body["recorded"] is False and body["email"] is None      # never emailed
    state_mod.save_state({"last_report": report,
                          "last_report_meta": {**meta, "email": "sent", "id": "r1"},
                          # a later problem email doesn't relabel the signal (this
                          # version's: older code's, without a report id, read as
                          # what its log says — test_older_state.py)
                          "last_email": {"kind": "error", "session": None, "subject": "s"}})
    assert client.get("/api/signals/latest").json()["email"] == "sent"
    # a fill recorded on the alert's own evening (dated that day) counts
    main.services.ledger.record_trade("TLT", "buy", 1, 90.0, "2026-11-27")
    assert client.get("/api/signals/latest").json()["recorded"] is True


def test_the_last_alert_outlives_a_quieter_close(client):
    """Re-verification: Monday's emailed orders vanished from the Execution
    page once Tuesday's quiet close was processed, so they couldn't be
    recorded there Tuesday evening."""
    monday = {"session": "2026-11-09", "kind": "rebalance",
              "trades": [{"symbol": "SPY", "side": "buy", "dollars": 100.0}]}
    tuesday = {"session": "2026-11-10", "kind": "quiet", "trades": []}
    v = main.services.ledger.trades_version()
    state_mod.save_state({"last_report": tuesday,
                          "last_report_meta": {"ledger_version": v, "email": None, "id": "r2"},
                          "last_alert": {"report": monday, "ledger_version": v,
                                         "email": "sent", "id": "r1"}})
    body = client.get("/api/signals/latest").json()
    assert body["kind"] == "quiet"
    assert body["alert"]["session"] == "2026-11-09" and body["alert"]["email"] == "sent"
    assert body["alert"]["recorded"] is False
    main.services.ledger.record_trade("SPY", "buy", 0.1, 700.0, "2026-11-10")
    assert client.get("/api/signals/latest").json()["alert"]["recorded"] is True


def test_settings_say_whether_cash_was_ever_set(client):
    assert client.get("/api/settings").json()["cash_set"] is False
    client.put("/api/settings", json={"cash": 0})                    # an explicit 0
    assert client.get("/api/settings").json()["cash_set"] is True


def test_health_answers_even_when_models_cannot_be_read(client, monkeypatch):
    def broken():
        raise ModuleNotFoundError("oldlib")
    monkeypatch.setattr(main.services, "models_ready", broken)
    res = client.get("/api/health")
    assert res.status_code == 200 and res.json()["models_ready"] is None


def test_negative_cash_override_is_rejected(client):
    for path in ("/api/suggestions", "/api/portfolio", "/api/risk"):
        assert client.get(f"{path}?cash=-1").status_code == 422


def test_concurrent_fill_submissions_never_lose_a_cash_update(client, monkeypatch):
    """Review round 4 (P1): $250 and $400 purchases from $1,000 cash both
    succeeded, but cash ended at $750. A second request now completing inside
    the first one's window still leaves $350."""
    client.put("/api/settings", json={"cash": 1000.0})
    real = main.services.ledger.record_trades
    second = {"done": False}

    def interleaved(*args, **kwargs):
        if not second["done"]:          # the other request lands mid-way
            second["done"] = True
            res = client.post("/api/trades/executed", json={
                "trades": [{"symbol": "QQQ", "side": "buy", "quantity": 1, "price": 400.0}]})
            assert res.status_code == 200
        return real(*args, **kwargs)
    monkeypatch.setattr(main.services.ledger, "record_trades", interleaved)
    res = client.post("/api/trades/executed", json={
        "trades": [{"symbol": "SPY", "side": "buy", "quantity": 1, "price": 250.0}]})
    assert res.status_code == 200
    assert main.services.cash() == pytest.approx(350.0)


def test_a_stale_or_retried_fill_form_books_nothing(client):
    version = client.get("/api/signals/latest").json() and None
    seen = main.services.ledger.trades_version()
    body = {"trades": [{"symbol": "SPY", "side": "buy", "quantity": 1, "price": 400.0}],
            "expected_version": seen}
    assert client.post("/api/trades/executed", json=body).status_code == 200
    again = client.post("/api/trades/executed", json=body)       # a double submit
    assert again.status_code == 409 and "nothing was recorded" in again.json()["detail"]
    assert main.services.ledger.position_quantity("SPY") == 1
    assert version is None


def test_the_alert_carries_the_date_its_fills_belong_to(client):
    """Review round 4: a retained alert recorded days later was dated
    'today', so the broker's import of the real fill didn't replace it."""
    monday = {"session": "2026-11-20", "kind": "rebalance", "trades": []}
    v = main.services.ledger.trades_version()
    state_mod.save_state({"last_report": monday,
                          "last_report_meta": {"ledger_version": v, "email": "sent"},
                          "last_alert": {"report": monday, "ledger_version": v,
                                         "email": "sent"}})
    body = client.get("/api/signals/latest").json()
    assert body["alert"]["execution_date"] == "2026-11-23"           # Friday -> Monday
    assert body["ledger_version"] == v


def test_the_version_handed_to_the_form_predates_its_recorded_status(client, monkeypatch):
    """Review round 5 (P1): a fill recorded between the status read and the
    version read came back as recorded=false with the new version, so the
    same fill could be submitted again successfully."""
    state_mod.save_state({"last_report": {"session": "2026-11-27", "kind": "rebalance",
                                          "trades": []}})
    real = main.services.ledger.has_trades_after

    def a_fill_lands(day):
        main.services.ledger.record_trade("SPY", "buy", 1, 100.0, "2026-11-27")
        monkeypatch.setattr(main.services.ledger, "has_trades_after", real)
        return real(day)
    monkeypatch.setattr(main.services.ledger, "has_trades_after", a_fill_lands)
    body = client.get("/api/signals/latest").json()
    again = client.post("/api/trades/executed", json={
        "trades": [{"symbol": "SPY", "side": "buy", "quantity": 1, "price": 100.0}],
        "expected_version": body["ledger_version"]})
    assert again.status_code == 409
    assert main.services.ledger.position_quantity("SPY") == 1


def test_a_fill_recorded_during_a_sync_keeps_its_cash(client, monkeypatch):
    """Review (P2): the sync set the snapshot's cash in a second write after
    the positions, so a $100 TLT buy recorded in between lost its debit
    ($900 instead of $800)."""
    led = main.services.ledger
    led.set_cash(1000.0)
    monkeypatch.setattr(main.services, "latest_prices",
                        lambda: pd.Series({"SPY": 50.0, "TLT": 100.0}))
    real = led.sync_positions

    def then_a_fill(*a, **k):
        made = real(*a, **k)
        led.record_trades([("TLT", "buy", 1, 100.0, "2026-11-10")], cash_delta=-100.0)
        return made
    monkeypatch.setattr(led, "sync_positions", then_a_fill)
    res = client.post("/api/holdings/sync", json={"holdings": {"SPY": 2}, "cash": 900.0})
    assert res.status_code == 200
    assert led.cash == pytest.approx(800.0) and led.position_quantity("TLT") == 1
