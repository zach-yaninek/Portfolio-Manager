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
