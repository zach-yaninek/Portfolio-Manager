import pandas as pd
import pytest

from core.portfolio import Ledger


@pytest.fixture
def ledger():
    led = Ledger(":memory:")
    yield led
    led.close()


def test_fifo_realized_pnl(ledger):
    ledger.record_trade("AAPL", "buy", 10, 100.0, "2026-01-05")
    ledger.record_trade("AAPL", "buy", 10, 110.0, "2026-02-02")
    ledger.record_trade("AAPL", "sell", 15, 120.0, "2026-03-02")

    realized = ledger.realized_pnl()
    # FIFO: 10 @ 100 fully closed, 5 @ 110 partially closed
    assert len(realized) == 2
    assert realized.iloc[0]["pnl"] == pytest.approx(10 * 20.0)
    assert realized.iloc[1]["pnl"] == pytest.approx(5 * 10.0)

    pos = ledger.positions()
    assert pos.iloc[0]["quantity"] == pytest.approx(5)
    assert pos.iloc[0]["avg_cost"] == pytest.approx(110.0)


def test_fractional_shares(ledger):
    ledger.record_trade("SPY", "buy", 0.088702, 732.79, "2026-06-01")
    assert ledger.position_quantity("SPY") == pytest.approx(0.088702)


def test_short_vs_long_term(ledger):
    ledger.record_trade("MSFT", "buy", 5, 100.0, "2024-01-02")
    ledger.record_trade("MSFT", "buy", 5, 100.0, "2026-05-01")
    ledger.record_trade("MSFT", "sell", 10, 150.0, "2026-06-01")
    realized = ledger.realized_pnl()
    assert list(realized["term"]) == ["long", "short"]


def test_sell_exceeding_position_rejected(ledger):
    ledger.record_trade("GS", "buy", 1, 1000.0, "2026-06-01")
    with pytest.raises(ValueError, match="exceeds open position"):
        ledger.record_trade("GS", "sell", 2, 1100.0, "2026-06-02")


def test_day_trade_detection(ledger):
    # same-day round trip -> day trade
    ledger.record_trade("NVDA", "buy", 1, 200.0, "2026-06-08")
    ledger.record_trade("NVDA", "sell", 1, 205.0, "2026-06-08")
    # overnight hold -> not a day trade
    ledger.record_trade("TLT", "buy", 1, 90.0, "2026-06-08")
    ledger.record_trade("TLT", "sell", 1, 91.0, "2026-06-09")

    trades = ledger.day_trades()
    assert len(trades) == 1
    assert trades[0].symbol == "NVDA"

    in_window = ledger.day_trades_in_window("2026-06-10", 5)
    assert len(in_window) == 1
    # aged out of a later window
    assert ledger.day_trades_in_window("2026-07-01", 5) == []


def test_sell_overnight_then_rebuy_is_not_day_trade(ledger):
    # FINRA: selling an overnight position, then re-buying same day, is NOT a
    # day trade unless the re-buy is also sold that day.
    ledger.record_trade("XOM", "buy", 10, 100.0, "2026-06-01")
    ledger.record_trade("XOM", "sell", 10, 105.0, "2026-06-08")
    ledger.record_trade("XOM", "buy", 10, 104.0, "2026-06-08")
    assert ledger.day_trades() == []


def test_would_be_day_trade_fifo_aware(ledger):
    ledger.record_trade("AAPL", "buy", 10, 100.0, "2026-06-01")
    ledger.record_trade("AAPL", "buy", 10, 101.0, "2026-06-08")
    # selling 10 only consumes the older lot
    assert not ledger.would_be_day_trade("AAPL", 10, "2026-06-08")
    # selling 15 reaches into today's lot
    assert ledger.would_be_day_trade("AAPL", 15, "2026-06-08")


def test_universe_seed_and_retire_guard(ledger):
    ledger.seed_universe([
        {"symbol": "SPY", "category": "broad_equity"},
        {"symbol": "IBIT", "category": "crypto", "proxy_symbol": "BTC-USD"},
    ])
    uni = ledger.universe()
    assert len(uni) == 2
    assert uni.set_index("symbol").loc["IBIT", "proxy_symbol"] == "BTC-USD"

    ledger.record_trade("SPY", "buy", 1, 700.0, "2026-06-01")
    with pytest.raises(ValueError, match="position is open"):
        ledger.set_asset_status("SPY", "retired")

    ledger.set_asset_status("IBIT", "retired")
    assert ledger.universe(status="retired").iloc[0]["symbol"] == "IBIT"


def test_import_trades_orders_by_execution_time(ledger):
    frame = pd.DataFrame([
        {"symbol": "MS", "side": "sell", "quantity": 1, "price": 210.0,
         "executed_at": "2026-06-02"},
        {"symbol": "MS", "side": "buy", "quantity": 1, "price": 200.0,
         "executed_at": "2026-06-01"},
    ])
    assert ledger.import_trades(frame) == 2
    assert ledger.realized_pnl().iloc[0]["pnl"] == pytest.approx(10.0)


def test_settings_and_cash(tmp_path):
    led = Ledger(tmp_path / "nested" / "ledger.sqlite")   # parent dir created
    assert led.cash == 0.0 and led.get_setting("x", "d") == "d"
    led.set_cash(1500.25)
    led.set_setting("email_enabled", "0")
    led.close()
    again = Ledger(tmp_path / "nested" / "ledger.sqlite")
    assert again.cash == 1500.25 and again.get_setting("email_enabled") == "0"
    with pytest.raises(ValueError):
        again.set_cash(-1)
    assert again.last_trade_date() is None
    again.record_trade("SPY", "buy", 1, 700.0, "2026-11-30")
    assert again.last_trade_date() == "2026-11-30"
    again.close()


def test_sync_positions_matches_brokerage_snapshot():
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 2, 600.0, "2026-01-02")
    led.record_trade("TLT", "buy", 10, 90.0, "2026-01-02")
    prices = {"SPY": 700.0, "TLT": 80.0, "GLD": 300.0}
    made = led.sync_positions({"spy": 3.5, "GLD": 1}, prices, "2026-12-01")
    # TLT omitted -> sold; sells booked first
    assert [m["side"] for m in made][0] == "sell"
    pos = led.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == {"SPY": 3.5, "GLD": 1.0}
    assert set(led.realized_pnl()["symbol"]) == {"TLT"}
    assert led.sync_positions({"SPY": 3.5, "GLD": 1}, prices, "2026-12-01") == []  # idempotent
    with pytest.raises(ValueError, match="no price"):
        led.sync_positions({"SPY": 3.5, "GLD": 1, "XYZ": 1}, prices, "2026-12-01")
    led.close()


def test_rejected_sell_leaves_no_orphan_row():
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 600.0, "2026-01-02")
    with pytest.raises(ValueError, match="exceeds open position"):
        led.record_trade("SPY", "sell", 5, 610.0, "2026-01-05")
    led.set_cash(1.0)  # a later commit must not persist the rejected row
    n = led._conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    assert n == 1
    led.close()


def test_replace_trades_range_and_replay():
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 2, 500.0, "2026-01-02")             # before range: kept
    led.record_trade("SPY", "buy", 1, 600.0, "2026-03-02", "suggestion")  # approximate fill
    led.record_trade("TLT", "buy", 5, 90.0, "2026-03-03", "auto")
    real = pd.DataFrame({
        "symbol": ["SPY", "TLT", "SPY"], "side": ["buy", "buy", "sell"],
        "quantity": [1.02, 5.0, 2.0], "price": [598.7, 89.9, 640.0],
        "executed_at": ["2026-03-02", "2026-03-03", "2026-03-20"]})
    res = led.replace_trades(real, "2026-03-01", "2026-03-31")
    assert res == {"replaced": 2, "added": 3}
    pos = led.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == pytest.approx({"SPY": 1.02, "TLT": 5.0})
    realized = led.realized_pnl()
    assert realized["pnl"].sum() == pytest.approx(2 * (640.0 - 500.0))  # FIFO: Jan lots
    # re-importing the same file is a no-op on positions
    led.replace_trades(real, "2026-03-01", "2026-03-31")
    assert led.positions().set_index("symbol")["quantity"].to_dict() == pytest.approx(pos)
    led.close()


def test_replace_trades_is_atomic_when_history_is_short():
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 500.0, "2026-01-02")
    bad = pd.DataFrame({"symbol": ["SPY"], "side": ["sell"], "quantity": [3.0],
                        "price": [600.0], "executed_at": ["2026-03-02"]})
    with pytest.raises(ValueError, match="exceeds open position"):
        led.replace_trades(bad, "2026-03-01", "2026-03-31")
    assert led.positions().set_index("symbol")["quantity"].to_dict() == {"SPY": 1.0}
    led.close()


def test_replace_is_isolated_from_a_concurrent_writer():
    """Review P1: a settings write landing between delete and replay used to
    commit half of the replacement; the failed replay then couldn't roll back."""
    import threading
    import time

    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 500.0, "2026-01-02")
    in_replay = threading.Event()

    def failing_replay():
        in_replay.set()
        time.sleep(0.3)          # window for the other thread's commit
        raise ValueError("simulated oversell during replay")

    led._replay = failing_replay
    writer = threading.Thread(target=lambda: (in_replay.wait(5), led.set_cash(5.0)))
    writer.start()
    frame = pd.DataFrame({"symbol": ["SPY"], "side": ["sell"], "quantity": [3.0],
                          "price": [600.0], "executed_at": ["2026-03-02"]})
    with pytest.raises(ValueError, match="simulated oversell"):
        led.replace_trades(frame, "2026-01-01", "2026-12-31")
    writer.join(5)
    trades = led._conn.execute("SELECT symbol, side FROM trades").fetchall()
    assert [tuple(t) for t in trades] == [("SPY", "buy")]      # nothing half-applied
    assert led.positions().set_index("symbol")["quantity"].to_dict() == {"SPY": 1.0}
    assert led.cash == 5.0                                      # the writer still ran
    led.close()
