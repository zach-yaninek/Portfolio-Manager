from datetime import time

import pytest

from core.execution import check_sell, pdt_status, recommend_tactic
from core.portfolio import Ledger


@pytest.fixture
def ledger():
    led = Ledger(":memory:")
    yield led
    led.close()


def _burn_day_trades(ledger, n, date="2026-06-08"):
    for i in range(n):
        sym = f"T{i}"
        ledger.record_trade(sym, "buy", 1, 100.0, date)
        ledger.record_trade(sym, "sell", 1, 101.0, date)


def test_pdt_status_counts_and_expirations(ledger):
    _burn_day_trades(ledger, 2)
    status = pdt_status(ledger, as_of="2026-06-10", budget=3)
    assert status.used == 2
    assert status.remaining == 1
    assert not status.at_limit
    assert all(exp > "2026-06-08" for exp in status.expirations.values())


def test_check_sell_paths(ledger):
    # overnight position: never a day trade
    ledger.record_trade("SPY", "buy", 1, 700.0, "2026-06-01")
    res = check_sell(ledger, "SPY", 1, "2026-06-10")
    assert res == {"allowed": True, "is_day_trade": False, "reason": ""}

    # same-day buy: selling it consumes budget -> warn
    ledger.record_trade("QQQ", "buy", 1, 500.0, "2026-06-10")
    res = check_sell(ledger, "QQQ", 1, "2026-06-10")
    assert res["allowed"] and res["is_day_trade"]
    assert "1/3" in res["reason"]

    # budget exhausted -> block
    _burn_day_trades(ledger, 3, "2026-06-10")
    res = check_sell(ledger, "QQQ", 1, "2026-06-10")
    assert not res["allowed"]
    assert "defer" in res["reason"]


def test_tactics_rules():
    midday = time(12, 0)
    assert recommend_tactic(3.0, urgent=True, now_et=time(9, 35))["tactic"] == "marketable_limit"
    assert recommend_tactic(3.0, urgent=False, now_et=midday)["tactic"] == "marketable_limit"
    assert recommend_tactic(20.0, urgent=False, now_et=midday)["tactic"] == "limit_mid"
    assert recommend_tactic(3.0, urgent=False, now_et=time(9, 35))["tactic"] == "defer"
    assert recommend_tactic(3.0, urgent=False, now_et=midday, vol_spike=True)["tactic"] == "defer"
