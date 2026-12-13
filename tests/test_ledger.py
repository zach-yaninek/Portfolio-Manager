from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from core.portfolio import Ledger
from core.portfolio.ledger import CashChanged, LedgerChanged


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


def test_cash_and_settings_are_set_together(ledger):
    """Settling a hold by hand sets your brokerage cash and the hold's answer
    in one transaction: both or neither."""
    ledger.set_cash(500.0)
    ledger.set_cash(300.0, settings={"hold_resolved:a": "nothing more to record"})
    assert ledger.cash == 300.0 and ledger.get_setting("hold_resolved:a")

    class Interrupted(dict):
        def items(self):
            yield "hold_resolved:b", "nothing more to record"
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        ledger.set_cash(100.0, settings=Interrupted(placeholder="x"))
    assert ledger.cash == 300.0 and ledger.get_setting("hold_resolved:b") is None
    with pytest.raises(ValueError):
        ledger.set_cash(-1, settings={"hold_resolved:c": "nothing more to record"})
    assert ledger.get_setting("hold_resolved:c") is None


def test_set_cash_writes_nothing_once_what_it_was_checked_against_moved(ledger):
    """Settling a hold is a conditional write (review 6183704961): checked
    inside its transaction against the trades, cash and settings read
    before — a confirmation, fill or cash edit landing meanwhile refuses it,
    writing neither the cash nor the hold's answer."""
    ledger.set_cash(500.0)
    seen = {"version": ledger.trades_version(), "cash": 500.0,
            "settings": {"holdings_confirmations": None, "hold_resolved:a": None}}

    def settle():
        ledger.set_cash(1000.0, settings={"hold_resolved:a": "nothing more to record"},
                        expected_version=seen["version"], expected_cash=seen["cash"],
                        expected_settings=seen["settings"])

    ledger.set_setting("hold_resolved:a", "nothing more to record")     # settled meanwhile
    with pytest.raises(LedgerChanged):
        settle()
    ledger._conn.execute("DELETE FROM settings WHERE key = 'hold_resolved:a'")
    ledger._conn.commit()
    ledger.record_trades([("SPY", "buy", 1, 100.0, "2026-11-10")], cash_delta=-100.0)
    with pytest.raises(LedgerChanged):                                  # a fill meanwhile
        settle()
    seen["version"] = ledger.trades_version()
    with pytest.raises(CashChanged):                                    # ...and its cash
        settle()
    assert ledger.cash == 400.0 and ledger.get_setting("hold_resolved:a") is None
    assert not ledger._conn.in_transaction
    seen["cash"] = 400.0
    settle()
    assert ledger.cash == 1000.0 and ledger.get_setting("hold_resolved:a")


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


def test_a_failed_write_never_leaves_its_transaction_open(tmp_path):
    """Re-verification: a duplicate add_asset raised with its INSERT still
    pending, holding SQLite's write lock and letting the next caller's commit
    persist half of it."""
    import sqlite3
    path = tmp_path / "ledger.sqlite"
    led = Ledger(path)
    led.add_asset("AAA", "broad_equity")
    with pytest.raises(sqlite3.IntegrityError):
        led.add_asset("AAA", "broad_equity")
    assert not led._conn.in_transaction
    other = sqlite3.connect(path, timeout=0.1)          # another process can write
    other.execute("INSERT INTO settings (key, value) VALUES ('x', '1')")
    other.commit()
    other.close()
    led.close()


def test_plain_import_is_all_or_nothing():
    import pandas as pd
    led = Ledger(":memory:")
    frame = pd.DataFrame({"symbol": ["SPY", "TLT", "IEF"], "side": ["buy", "buy", "sell"],
                          "quantity": [1.0, 2.0, 5.0], "price": [600.0, 80.0, 95.0],
                          "executed_at": ["2026-11-10", "2026-11-11", "2026-11-12"]})
    with pytest.raises(ValueError, match="IEF on 2026-11-12 .*Nothing was imported"):
        led.import_trades(frame)
    assert led.positions().empty and led.trades_version() == 0
    led.close()


def test_trades_version_counts_every_trade_change():
    import pandas as pd
    led = Ledger(":memory:")
    assert led.trades_version() == 0
    led.record_trade("SPY", "buy", 1.0, 600.0, "2026-11-10")
    led.set_cash(100.0)                                   # not a trade
    assert led.trades_version() == 1
    led.replace_trades(pd.DataFrame({"symbol": ["SPY"], "side": ["buy"], "quantity": [1.5],
                                     "price": [600.0], "executed_at": ["2026-11-10"]}),
                       "2026-11-01", "2026-11-30")
    assert led.trades_version() == 2
    with pytest.raises(ValueError):
        led.record_trade("TLT", "sell", 1.0, 80.0, "2026-11-12")       # rejected: no change
    assert led.trades_version() == 2
    led.close()


def test_record_trades_is_one_transaction_with_its_cash():
    led = Ledger(":memory:")
    led.record_trade("TLT", "buy", 10, 90.0, "2026-11-02")
    with pytest.raises(ValueError):
        led.record_trades([("TLT", "sell", 10, 91.0, "2026-11-10"),
                           ("IEF", "sell", 5, 95.0, "2026-11-10")], cash_delta=1385.0)
    assert led.position_quantity("TLT") == 10 and led.cash == 0.0
    ids = led.record_trades([("TLT", "sell", 10, 91.0, "2026-11-10"),
                             ("SPY", "buy", 1, 700.0, "2026-11-10")], cash_delta=210.0)
    assert len(ids) == 2 and led.cash == 210.0 and led.position_quantity("SPY") == 1
    led.close()


def test_cash_moves_by_a_delta_applied_inside_the_transaction():
    """Review round 4 (P1): the balance was read before the transaction, so
    two concurrent fills could both start from $1,000 and one update was lost."""
    led = Ledger(":memory:")
    led.set_cash(1000.0)
    led.record_trades([("SPY", "buy", 1, 250.0, "2026-11-10")], cash_delta=-250.0)
    led.record_trades([("QQQ", "buy", 1, 400.0, "2026-11-10")], cash_delta=-400.0)
    assert led.cash == pytest.approx(350.0)
    led.close()


def test_what_a_buy_costs_beyond_the_cash_is_owed_until_cash_comes_in():
    """Check of review 6183704961's fix: cash stopped at $0, so a buy
    recorded before the sale that paid for it lost the difference — $500,
    a $1,190 buy, then the $1,200 sale left $1,200, not $510. What a buy
    costs beyond the cash is now owed: cash still never goes below $0, the
    next cash recorded pays what's owed first, and setting the cash (by
    hand, settling a hold, or a sync with cash) settles it."""
    led = Ledger(":memory:")
    led.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")
    led.set_cash(500.0)
    led.record_trades([("SPY", "buy", 1.7, 700.0, "2026-11-10")], cash_delta=-1190.0)
    assert led.cash == 0.0 and led.cash_owed == pytest.approx(690.0)
    led.record_trades([("TLT", "sell", 5, 80.0, "2026-11-10")], cash_delta=400.0)
    assert led.cash == 0.0 and led.cash_owed == pytest.approx(290.0)      # paid in part
    led.record_trades([("TLT", "sell", 10, 80.0, "2026-11-10")], cash_delta=800.0)
    assert led.cash == pytest.approx(510.0) and led.cash_owed == 0.0
    led.record_trades([("SPY", "buy", 1, 700.0, "2026-11-11")], cash_delta=-700.0)
    assert led.cash == 0.0 and led.cash_owed == pytest.approx(190.0)
    led.record_trades([("SPY", "buy", 0.1, 700.0, "2026-11-11")])         # moves no cash
    assert led.cash_owed == pytest.approx(190.0)
    led.set_cash(300.0)                                                   # your brokerage's
    assert led.cash == 300.0 and led.cash_owed == 0.0
    led.record_trades([("SPY", "buy", 1, 700.0, "2026-11-12")], cash_delta=-700.0)
    assert led.cash_owed == pytest.approx(400.0)
    held = {"TLT": 5, "SPY": 3.8}
    led.sync_positions(held, {"TLT": 80.0, "SPY": 700.0}, "2026-11-12")   # positions only
    assert led.cash_owed == pytest.approx(400.0)
    led.sync_positions(held, {"TLT": 80.0, "SPY": 700.0}, "2026-11-12", cash=250.0)
    assert led.cash == 250.0 and led.cash_owed == 0.0
    with pytest.raises(ValueError):                                       # an oversell:
        led.record_trades([("SPY", "buy", 1, 700.0, "2026-11-13"),        # nothing at all
                           ("TLT", "sell", 50, 80.0, "2026-11-13")], cash_delta=3300.0)
    assert led.cash == 250.0 and led.cash_owed == 0.0
    led.close()


def test_a_shortfall_under_a_dollar_is_rounding_not_a_debt():
    """Check of the fix (P3): a buy that spends all the cash, at an average
    price shown to the cent, comes out a cent over about half the time — and
    that cent was carried as owed, holding new orders until you entered your
    cash. Under $1 beyond the cash is fill-price rounding: cash stops at $0,
    nothing owed. From $1 it is owed, as before."""
    led = Ledger(":memory:")
    led.record_trade("TLT", "buy", 20, 85.0, "2026-10-01")
    led.set_cash(500.0)
    led.record_trades([("SPY", "buy", 0.714300, 700.0, "2026-11-10")], cash_delta=-500.01)
    assert led.cash == 0.0 and led.cash_owed == 0.0
    led.set_cash(500.0)
    led.record_trades([("SPY", "buy", 0.715, 700.0, "2026-11-10")], cash_delta=-500.99)
    assert led.cash == 0.0 and led.cash_owed == 0.0
    led.set_cash(500.0)
    led.record_trades([("SPY", "buy", 0.716, 700.0, "2026-11-10")], cash_delta=-501.0)
    assert led.cash == 0.0 and led.cash_owed == pytest.approx(1.0)
    led.record_trades([("TLT", "sell", 0.0125, 80.0, "2026-11-10")], cash_delta=0.5)
    assert led.cash == 0.0 and led.cash_owed == 0.0          # what's left of it: rounding
    led.close()


def test_a_shortfall_within_the_rounding_a_record_states_isnt_owed():
    """Check of the fix (P3): $1 of rounding covers 200 shares at half a
    cent a share (an average price shown to the cent), so a 216-share buy
    spending all the cash left $1.08 owed. A record says how far its prices
    may put the cash off (``rounding``; Record as executed says it for all
    of the alert's fills so far): a shortfall under the larger of $1 and
    that is rounding, and past it the whole shortfall is owed, as before.
    Nothing is carried to the next record: what it says is what counts."""
    led = Ledger(":memory:")
    led.record_trade("TLT", "buy", 100, 85.0, "2026-10-01")
    day = "2026-11-10"
    # $150,000 and a 15-share sale ($1,200) bought 215.998457 SPY at $700.005,
    # shown as $700.01: $151,201.08 recorded, $1.08 beyond the cash
    sale, buy = ("TLT", "sell", 15, 80.0, day), ("SPY", "buy", 215.998457, 700.01, day)
    cost = 215.998457 * 700.01
    led.set_cash(150_000.0)
    led.record_trades([sale, buy], cash_delta=1_200.0 - cost, rounding=0.005 * 230.998457)
    assert led.cash == 0.0 and led.cash_owed == 0.0
    led.set_cash(150_000.0)
    led.record_trades([sale, buy], cash_delta=1_200.0 - cost, rounding=1.07)
    assert led.cash == 0.0 and led.cash_owed == pytest.approx(cost - 151_200.0)   # all of it
    led.set_cash(150_000.0)                         # the buy first, then its sale
    led.record_trades([buy], cash_delta=-cost, rounding=0.005 * 215.998457)
    assert led.cash_owed == pytest.approx(cost - 150_000.0)
    led.record_trades([sale], cash_delta=1_200.0, rounding=0.005 * 230.998457)
    assert led.cash == 0.0 and led.cash_owed == 0.0
    led.set_cash(150_000.0)                         # ...the sale saying only its own
    led.record_trades([buy], cash_delta=-cost, rounding=0.005 * 215.998457)
    led.record_trades([sale], cash_delta=1_200.0, rounding=0.075)
    assert led.cash == 0.0 and led.cash_owed == pytest.approx(cost - 151_200.0)
    led.set_cash(150_000.0)                         # none said: $1
    led.record_trades([buy], cash_delta=-150_001.08)
    assert led.cash_owed == pytest.approx(1.08)
    led.close()


def test_a_shortfall_within_rounding_is_kept_for_the_records_that_left_it():
    """Review 6210881422 (P2): records that say whose they are (``carry``:
    an alert's) keep a shortfall within their rounding for their next record
    that moves cash, instead of dropping it — not owed meanwhile, and no one
    else's to pay. Past the rounding it is all owed, as before; setting the
    cash (by hand, a sync with cash) settles it; records naming no one drop
    it, as before. A ledger that never kept one gets no new setting."""
    led = Ledger(":memory:")
    led.record_trade("TLT", "buy", 100, 85.0, "2026-10-01")
    led.set_cash(99_960.0)
    buy = ("SPY", "buy", 10_000, 10.0, "2026-11-10")
    sale = ("TLT", "sell", 12.5, 80.0, "2026-11-10")
    led.record_trades([buy], cash_delta=-100_000.0, rounding=50.0, carry="A")
    assert (led.cash, led.cash_owed, led.carried_shortfall("A")) == pytest.approx((0, 0, 40))
    assert led.carried_shortfall("B") == 0.0
    led.record_trades([("TLT", "sell", 1, 80.0, "2026-11-10")], cash_delta=80.0, carry="B")
    assert led.cash == pytest.approx(80.0) and led.carried_shortfall("A") == pytest.approx(40)
    led.record_trades([sale], cash_delta=1_000.0, rounding=50.06, carry="A")
    assert led.cash == pytest.approx(1_040.0) and led.carried_shortfall("A") == 0.0
    # past the rounding, the kept shortfall is owed with the rest
    led.set_cash(99_960.0)
    led.record_trades([buy], cash_delta=-100_000.0, rounding=50.0, carry="C")
    led.record_trades([("SPY", "buy", 4, 10.0, "2026-11-10")], cash_delta=-40.0,
                      rounding=50.02, carry="C")
    assert (led.cash, led.cash_owed, led.carried_shortfall("C")) == pytest.approx((0, 80, 0))
    # setting the cash, or a sync with cash, settles it; a record moving no cash keeps it
    for settle in (lambda: led.set_cash(0.0),
                   lambda: led.sync_positions(
                       led.positions().set_index("symbol")["quantity"].to_dict(),
                       {"TLT": 80.0, "SPY": 10.0}, "2026-11-10", cash=0.0)):
        led.set_cash(99_960.0)
        led.record_trades([buy], cash_delta=-100_000.0, rounding=50.0, carry="D")
        led.record_trades([("SPY", "buy", 1, 10.0, "2026-11-10")], carry="D")   # no cash
        assert led.carried_shortfall("D") == pytest.approx(40)
        settle()
        assert led.carried_shortfall("D") == 0.0 and led.get_setting("cash_carried") == "{}"
    # naming no one, a record drops it, as before
    led.set_cash(99_960.0)
    led.record_trades([buy], cash_delta=-100_000.0, rounding=50.0)
    led.record_trades([sale], cash_delta=1_000.0, rounding=50.06)
    assert led.cash == pytest.approx(1_000.0) and led.get_setting("cash_carried") == "{}"
    led.close()
    fresh = Ledger(":memory:")
    fresh.set_cash(100.0)
    fresh.record_trades([("SPY", "buy", 1, 50.0, "2026-11-10")], cash_delta=-50.0, carry="A")
    assert fresh.get_setting("cash_carried") is None
    fresh.set_setting("cash_carried", "not json")            # unreadable: nothing kept
    assert fresh.carried_shortfall("A") == 0.0
    fresh.close()


def test_a_stale_version_books_nothing():
    from core.portfolio.ledger import LedgerChanged
    led = Ledger(":memory:")
    seen = led.trades_version()
    led.record_trade("SPY", "buy", 1, 400.0, "2026-11-10")      # someone else booked it
    with pytest.raises(LedgerChanged):
        led.record_trades([("SPY", "buy", 1, 400.0, "2026-11-10")], cash_delta=-400.0,
                          expected_version=seen)
    assert led.position_quantity("SPY") == 1 and led.cash == 0.0
    led.close()


def test_a_backdated_fill_is_placed_by_replaying_fifo():
    """Review round 5: a Jan 5 buy recorded after a Jan 6 buy and a Jan 8 sale
    left the sale's gain at $30 against the wrong lot; FIFO in date order
    makes it $50, leaving the $100 lot open."""
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 100.0, "2026-01-06")
    led.record_trade("SPY", "sell", 1, 130.0, "2026-01-08")
    led.record_trades([("SPY", "buy", 1, 80.0, "2026-01-05")])
    assert led.realized_pnl()["pnl"].sum() == pytest.approx(50.0)
    pos = led.positions().set_index("symbol")
    assert pos.loc["SPY", "quantity"] == 1 and pos.loc["SPY", "avg_cost"] == pytest.approx(100.0)
    with pytest.raises(ValueError):                    # a backdated oversell is refused
        led.record_trades([("SPY", "sell", 1, 90.0, "2026-01-04")])
    assert led.realized_pnl()["pnl"].sum() == pytest.approx(50.0)
    led.close()


def test_spreadsheet_dates_are_read_as_dates_and_kept_in_order():
    """Verification of review round 5: a plain CSV dated 2/20/2026 (Excel on a
    US Mac) compared as text, so it was replayed before all history: the Jan 8
    sale closed the Feb 20 lot (-$20, not +$30), and a 1/10/2026 sale of a
    Jan 6 buy was refused as an oversell."""
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 100.0, "2026-01-06")
    led.record_trade("SPY", "sell", 1, 130.0, "2026-01-08")
    led.import_trades(pd.DataFrame([{"symbol": "SPY", "side": "buy", "quantity": 1,
                                     "price": 150.0, "executed_at": "2/20/2026"}]))
    assert led.realized_pnl()["pnl"].tolist() == [pytest.approx(30.0)]
    assert led.positions().set_index("symbol").loc["SPY", "avg_cost"] == pytest.approx(150.0)
    stored = [r[0] for r in led._conn.execute("SELECT executed_at FROM trades ORDER BY id")]
    assert stored == ["2026-01-06", "2026-01-08", "2026-02-20"]
    led.close()
    other = Ledger(":memory:")
    other.record_trade("TLT", "buy", 1, 100.0, "2026-01-06")
    other.import_trades(pd.DataFrame([{"symbol": "TLT", "side": "sell", "quantity": 1,
                                       "price": 120.0, "executed_at": "1/10/2026"}]))
    assert other.realized_pnl()["pnl"].tolist() == [pytest.approx(20.0)]
    other.close()


def test_a_same_day_fill_appends_and_a_failed_replay_names_the_earlier_trade():
    """Verification of review round 5: a fill dated the same day as the latest
    trade replayed the whole history, so one old inconsistent row (a sale
    dated before the buy it sold, which recording used to accept) refused
    every later same-day fill, with an error about that unrelated trade."""
    led = Ledger(":memory:")
    led.record_trade("TLT", "buy", 10, 90.0, "2026-03-10")
    with led._conn:  # an old row, dated before the buy it was sold from
        led._conn.execute("INSERT INTO trades (symbol, side, quantity, price, executed_at,"
                          " source) VALUES ('TLT', 'sell', 10, 95.0, '2026-03-05', 'manual')")
    led.record_trade("SPY", "buy", 1, 600.0, "2026-11-10")
    led.record_trade("SPY", "buy", 1, 601.0, "2026-11-10")          # same day: appended
    assert led.position_quantity("SPY") == 2
    with pytest.raises(ValueError, match="TLT on 2026-03-05.*recorded out of order"):
        led.record_trade("SPY", "buy", 1, 590.0, "2026-11-02")       # backdated: replays
    assert led.position_quantity("SPY") == 2
    led.close()


def test_import_errors_name_the_files_row_and_sides_ignore_case():
    """Verification of review round 5: a bad row's error carried only
    SQLite's CHECK text (no row), and a spreadsheet's "Buy" was refused."""
    led = Ledger(":memory:")
    frame = pd.DataFrame([
        {"symbol": "SPY", "side": "Buy", "quantity": 2, "price": 600.0,
         "executed_at": "2026-11-02"},
        {"symbol": "IEF", "side": "buy", "quantity": -1, "price": 95.0,
         "executed_at": "2026-11-03"},
    ])
    with pytest.raises(ValueError, match=r"row 2 \(IEF buy -1 on 2026-11-03\): quantity"
                                         r".*Nothing was imported"):
        led.import_trades(frame)
    assert led.position_quantity("SPY") == 0
    assert led.import_trades(frame.iloc[:1]) == 1 and led.position_quantity("SPY") == 2
    with pytest.raises(ValueError, match="unreadable date"):
        led.record_trade("SPY", "buy", 1, 600.0, "someday")
    led.close()


def test_a_replay_puts_an_older_spreadsheet_date_on_its_day():
    """A row stored before dates were normalized (2/20/2026; SQLite's date()
    can't read it) was replayed before all history, refusing its sale."""
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 100.0, "2026-01-06")
    with led._conn:
        led._conn.execute("INSERT INTO trades (symbol, side, quantity, price, executed_at,"
                          " source) VALUES ('SPY', 'sell', 1, 130.0, '2/20/2026', 'csv')")
    led.record_trade("SPY", "buy", 1, 90.0, "2026-01-02")    # backdated: replays it all
    assert led.realized_pnl()["pnl"].tolist() == [pytest.approx(40.0)]   # the Jan 2 lot
    assert led.position_quantity("SPY") == 1
    led.close()


def test_a_same_day_fill_before_that_days_timed_trades_is_replayed():
    """Verification of review round 5 (second pass): a date-only buy appended
    to a day whose trades carry times sorts before them as FIFO orders lots,
    so appending booked a different lot than any later replay would."""
    led = Ledger(":memory:")
    led.import_trades(pd.DataFrame([
        {"symbol": "SPY", "side": "buy", "quantity": 5, "price": 100.0,
         "executed_at": "2026-02-20 10:00"},
        {"symbol": "SPY", "side": "sell", "quantity": 5, "price": 110.0,
         "executed_at": "2026-02-20 15:00"}]))
    led.record_trade("SPY", "buy", 5, 105.0, "2026-02-20")
    booked = (led.realized_pnl()["pnl"].sum(), led.positions().iloc[0]["avg_cost"])
    led.rebuild()
    assert (led.realized_pnl()["pnl"].sum(), led.positions().iloc[0]["avg_cost"]) == booked
    led.close()


def test_a_backdated_sale_that_leaves_a_later_one_short_says_so():
    """Verification of review round 5 (second pass): the error blamed the
    later, valid sale as "an earlier trade"."""
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 10, 100.0, "2026-01-05")
    led.record_trade("SPY", "sell", 10, 110.0, "2026-01-10")
    with pytest.raises(ValueError, match="2026-01-10.*uses shares that later sale needed"):
        led.record_trade("SPY", "sell", 5, 105.0, "2026-01-07")
    led.close()


@pytest.mark.parametrize("written, stored", [
    ("2026-02-20", "2026-02-20"), ("2026/02/20", "2026-02-20"), ("2/20/2026", "2026-02-20"),
    ("2/20/26", "2026-02-20"), ("2/20/2026 3:30 PM", "2026-02-20T15:30:00"),
    ("Feb 20, 2026", "2026-02-20"), ("2026-02-20T00:00:00.000Z", "2026-02-20")])
def test_dates_people_write_are_read(written, stored):
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 100.0, written)
    assert [r[0] for r in led._conn.execute("SELECT executed_at FROM trades")] == [stored]
    led.close()


@pytest.mark.parametrize("written", ["20/02/2026", "2/20", "05.02.2026", "Feb 20", "someday",
                                     "Mar 3 10:00 AM", "Feb 20 9am", "Mar 3 0945"])
def test_dates_that_would_be_guesses_are_refused(written):
    """Verification of review round 5 (second pass): a day-first date was read
    month-first or swapped, and a year-less one became year 1 or this year."""
    led = Ledger(":memory:")
    with pytest.raises(ValueError, match="unreadable date"):
        led.record_trade("SPY", "buy", 1, 100.0, written)
    led.close()


@pytest.mark.parametrize("written, stored", [
    ("2/20/2026, 3:30 PM", "2026-02-20T15:30:00"), ("2-20-2026", "2026-02-20"),
    ("Feb 20, 2026 10:00 AM", "2026-02-20T10:00:00"),
    ("20260220", "2026-02-20"), ("20-Feb-26", "2026-02-20"), ("2/20/99", "1999-02-20")])
def test_more_unambiguous_dates_are_read(written, stored):
    """Verification of review round 5 (third pass): a US date with a comma
    before the time, dashes, a compact ISO date and Excel's d-mmm-yy were
    refused; a two-digit 99 meant 2099."""
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 100.0, written)
    assert [r[0] for r in led._conn.execute("SELECT executed_at FROM trades")] == [stored]
    led.close()


def test_a_stored_day_first_date_still_replays_on_its_day():
    """Verification of review round 5 (third pass): a row stored by older code
    as 20/02/2026 became unreadable to the stricter parser and sorted before
    all history, so every replay (a rebuild, a Robinhood import) failed."""
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 100.0, "2026-01-06")
    with led._conn:
        led._conn.execute("INSERT INTO trades (symbol, side, quantity, price, executed_at,"
                          " source) VALUES ('SPY', 'sell', 1, 130.0, '20/02/2026', 'csv')")
    led.rebuild()
    assert led.realized_pnl()["pnl"].tolist() == [pytest.approx(30.0)]
    led.close()


def test_a_fill_next_to_an_older_raw_date_is_replayed_with_iso_lot_dates():
    """Verification of review round 5 (third pass, pre-existing): FIFO orders
    lots by their date text, and a raw 3/5/2026 sorts after 2026-03-05, so a
    fill appended next to such rows came out differently in a later replay."""
    led = Ledger(":memory:")
    with led._conn:
        for side, price in (("buy", 100.0), ("sell", 110.0)):
            led._conn.execute("INSERT INTO trades (symbol, side, quantity, price, executed_at,"
                              " source) VALUES ('SPY', ?, 5, ?, '3/5/2026', 'csv')",
                              (side, price))
    led.rebuild()
    led.record_trade("SPY", "buy", 5, 105.0, "2026-03-05")
    booked = (led.realized_pnl()["pnl"].sum(), led.positions().iloc[0]["avg_cost"])
    led.rebuild()
    assert (led.realized_pnl()["pnl"].sum(), led.positions().iloc[0]["avg_cost"]) == booked
    assert {r[0] for r in led._conn.execute("SELECT opened_at FROM lots")} == {"2026-03-05"}
    led.close()


def test_a_backdated_buy_on_an_out_of_order_history_blames_that_history():
    """Verification of review round 5 (third pass): a sale already recorded
    out of order (a sync dated before the buy it sold) was reported as the
    backdated buy "using shares that later sale needed"."""
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 10, 100.0, "2026-03-10")
    with led._conn:  # a sync, appended without an order check, dated the evening before
        led._conn.execute("INSERT INTO trades (symbol, side, quantity, price, executed_at,"
                          " source) VALUES ('SPY', 'sell', 10, 101.0, '2026-03-09', 'sync')")
    with pytest.raises(ValueError, match="recorded out of order"):
        led.record_trade("SPY", "buy", 2, 99.0, "2026-03-06")
    led.close()


def test_a_replay_orders_timed_fills_by_their_time():
    """Review (P1): a replay ordered a day's fills buys-first even when both
    had times, so a 10 a.m. sale was booked against a lot opened at 11 a.m.,
    and an earlier timed sale entered later moved gains between tax terms."""
    led = Ledger(":memory:")
    led.record_trades([("SPY", "buy", 1, 100.0, "2026-11-10T11:00:00")])
    with pytest.raises(ValueError, match="exceeds open position"):
        led.record_trades([("SPY", "sell", 1, 110.0, "2026-11-10T10:00:00")])
    led.close()
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 100.0, "2024-01-02")              # long-term by now
    led.record_trade("SPY", "buy", 1, 150.0, "2026-11-02")              # short-term
    led.record_trade("SPY", "sell", 1, 200.0, "2026-11-10T15:00:00")
    led.record_trade("SPY", "sell", 1, 180.0, "2026-11-10T10:00:00")    # earlier, entered later
    by_term = led.realized_pnl().groupby("term")["pnl"].sum()
    assert by_term["long"] == pytest.approx(80.0)                       # 10:00 took the 2024 lot
    assert by_term["short"] == pytest.approx(50.0)
    led.close()


def test_a_robinhood_import_replaces_fills_stored_with_old_dates(tmp_path):
    """Review (P1): a fill stored by older code as 11/10/2026 was outside the
    replaced range (SQLite's date() can't read it), so importing the same fill
    doubled the position."""
    import sqlite3
    path = tmp_path / "ledger.sqlite"
    Ledger(path).close()
    raw = sqlite3.connect(path)
    raw.execute("INSERT INTO trades (symbol, side, quantity, price, executed_at, source)"
                " VALUES ('SPY', 'buy', 2, 600.0, '11/10/2026', 'manual')")
    raw.execute("INSERT INTO lots (trade_id, symbol, quantity_open, quantity_remaining, price,"
                " opened_at) VALUES (1, 'SPY', 2, 2, 600.0, '11/10/2026')")
    raw.commit()
    raw.close()
    led = Ledger(path)                                                   # opened by this version
    assert [r[0] for r in led._conn.execute("SELECT executed_at FROM trades")] == ["2026-11-10"]
    assert led.trades_version() == 0                                     # the same trades
    frame = pd.DataFrame([{"symbol": "SPY", "side": "buy", "quantity": 2, "price": 600.0,
                           "executed_at": "2026-11-10"}])
    assert led.replace_trades(frame, "2026-11-10", "2026-11-10")["replaced"] == 1
    assert led.position_quantity("SPY") == 2
    led.close()


def test_an_import_takes_the_write_lock_before_it_plans(tmp_path, monkeypatch):
    """Review (P2): the import read the latest trade before taking the write
    lock, so another process's newer fill could land in between and the
    import would append after a history it never saw."""
    import sqlite3
    path = tmp_path / "ledger.sqlite"
    led = Ledger(path)
    led.record_trade("SPY", "buy", 1, 100.0, "2026-01-05")
    real, blocked = led._latest_slot, []

    def another_process_writes_meanwhile():
        other = sqlite3.connect(path, timeout=0.1)
        try:
            other.execute("INSERT INTO settings (key, value) VALUES ('x', '1')")
            other.commit()
        except sqlite3.OperationalError:
            blocked.append(True)
        finally:
            other.close()
        return real()
    monkeypatch.setattr(led, "_latest_slot", another_process_writes_meanwhile)
    led.import_trades(pd.DataFrame([{"symbol": "SPY", "side": "sell", "quantity": 1,
                                     "price": 120.0, "executed_at": "2026-01-08"}]))
    assert blocked == [True]
    led.close()


def _older_versions_ledger(tmp_path, trades, lots=(), realized=()):
    """A ledger file as the pre-PR code left it: dates stored as given, and
    lots/realized P&L from its raw-text FIFO order."""
    import sqlite3
    path = tmp_path / "ledger.sqlite"
    Ledger(path).close()
    raw = sqlite3.connect(path)
    raw.executemany("INSERT INTO trades (id, symbol, side, quantity, price, executed_at, source)"
                    " VALUES (?, 'SPY', ?, ?, ?, ?, 'csv')", trades)
    raw.executemany("INSERT INTO lots (trade_id, symbol, quantity_open, quantity_remaining,"
                    " price, opened_at) VALUES (?, 'SPY', ?, ?, ?, ?)", lots)
    raw.executemany("INSERT INTO realized (symbol, quantity, open_price, close_price, opened_at,"
                    " closed_at, pnl, term) VALUES ('SPY', ?, ?, ?, ?, ?, ?, ?)", realized)
    raw.commit()
    raw.close()
    return path


def test_re_dating_at_open_also_repairs_fifo_built_by_older_code(tmp_path):
    """Check of the review-4 fix (P1): older code ran FIFO in raw-text order
    (1/5/2026 before 12/15/2025), so the Dec 20 sale took the Jan 5 lot (-$90).
    Before the re-dating, such rows sent the next fill through a replay that
    repaired this; re-dating at open removed that, so it never was."""
    path = _older_versions_ledger(
        tmp_path,
        trades=[(1, "buy", 1, 100.0, "12/15/2025"), (2, "sell", 1, 110.0, "12/20/2025"),
                (3, "buy", 1, 200.0, "1/5/2026")],
        lots=[(3, 1, 0, 200.0, "1/5/2026"), (1, 1, 1, 100.0, "12/15/2025")],
        realized=[(1, 200.0, 110.0, "1/5/2026", "12/20/2025", -90.0, "short")])
    led = Ledger(path)
    assert led.realized_pnl()["pnl"].tolist() == [pytest.approx(10.0)]   # the Dec 15 lot
    led.record_trade("SPY", "buy", 1, 300.0, "2026-11-10")
    assert led.positions().set_index("symbol").loc["SPY", "avg_cost"] == pytest.approx(250.0)
    led.close()


def test_a_re_dated_history_that_cant_replay_keeps_every_fill_on_the_replay_path(tmp_path):
    path = _older_versions_ledger(   # older code took this sale from the later buy
        tmp_path, trades=[(1, "buy", 1, 100.0, "3/10/2026"), (2, "sell", 1, 110.0, "3/5/2026")])
    led = Ledger(path)
    assert led.get_setting("needs_replay") == "1"
    with pytest.raises(ValueError, match="recorded out of order"):
        led.record_trade("SPY", "buy", 1, 120.0, "2026-11-10")
    led.close()


def test_a_timed_sale_after_an_untimed_one_is_placed_as_a_replay_would():
    """Check of the review-4 fix (P2): a replay puts an untimed sale at the end
    of its day, but a timed sale recorded after it was still appended after
    it, so the next replay moved gains between tax terms."""
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 1, 100.0, "2024-01-02")              # long-term
    led.record_trade("SPY", "buy", 1, 150.0, "2026-11-02")              # short-term
    led.record_trade("SPY", "sell", 1, 200.0, "2026-11-10")             # untimed: end of day
    led.record_trade("SPY", "sell", 1, 180.0, "2026-11-10T10:00:00")
    booked = led.realized_pnl().groupby("term")["pnl"].sum().to_dict()
    led.rebuild()
    assert led.realized_pnl().groupby("term")["pnl"].sum().to_dict() == booked
    assert booked == {"long": pytest.approx(80.0), "short": pytest.approx(50.0)}
    led.close()


def test_offset_stamps_from_older_versions_are_canonicalized_too(tmp_path):
    """Review (P1): re-dating only touched dates SQLite couldn't read, so an
    older version's 2026-11-10T19:00:00-05:00 survived; SQLite put it on Nov 11
    (a Robinhood import of the same fill doubled it), and the offset broke the
    holding-period arithmetic of a sale."""
    path = _older_versions_ledger(
        tmp_path, trades=[(1, "buy", 2, 600.0, "2026-11-10T19:00:00-05:00")],
        lots=[(1, 2, 2, 600.0, "2026-11-10T19:00:00-05:00")])
    led = Ledger(path)
    assert [r[0] for r in led._conn.execute("SELECT executed_at FROM trades")] \
        == ["2026-11-10T19:00:00"]
    frame = pd.DataFrame([{"symbol": "SPY", "side": "buy", "quantity": 2, "price": 600.0,
                           "executed_at": "2026-11-10"}])
    assert led.replace_trades(frame, "2026-11-10", "2026-11-10")["replaced"] == 1
    assert led.position_quantity("SPY") == 2
    led.record_trade("SPY", "sell", 1, 650.0, "2026-11-12")
    assert led.realized_pnl()["pnl"].tolist() == [pytest.approx(50.0)]
    led.close()


def test_a_sync_sets_its_cash_in_the_same_transaction():
    led = Ledger(":memory:")
    led.set_cash(1000.0)
    made = led.sync_positions({"SPY": 2}, {"SPY": 50.0}, "2026-11-10", cash=900.0)
    assert made and led.cash == 900.0 and led.position_quantity("SPY") == 2
    assert led.holdings_confirmations() == 1
    led.sync_positions({"SPY": 2}, {"SPY": 50.0}, "2026-11-11")          # no cash: partial
    assert led.holdings_confirmations() == 1
    led.sync_positions({"SPY": 2}, {"SPY": 50.0}, "2026-11-11", cash=900.0)   # complete
    assert led.holdings_confirmations() == 2
    led.close()


def test_a_complete_sync_records_when_it_was_made():
    """What a sync says about an alert's trades depends on when it was made:
    one made before they could be made says nothing about them."""
    led = Ledger(":memory:")
    assert led.holdings_synced_at() is None
    at = datetime(2026, 11, 10, 21, 20, tzinfo=UTC)
    led.sync_positions({"SPY": 2}, {"SPY": 50.0}, "2026-11-10", cash=900.0, at=at)
    assert led.holdings_synced_at() == at
    led.sync_positions({"SPY": 2}, {"SPY": 50.0}, "2026-11-11",
                       at=at + timedelta(days=1))                     # no cash: not complete
    assert led.holdings_synced_at() == at
    before = datetime.now(UTC).replace(microsecond=0)
    led.sync_positions({"SPY": 2}, {"SPY": 50.0}, "2026-11-11", cash=900.0)
    assert led.holdings_synced_at() >= before
    led.close()


def test_a_booking_can_require_settings_unchanged_within_its_transaction():
    from core.portfolio.ledger import LedgerChanged
    led = Ledger(":memory:")
    led.set_setting("holdings_confirmations", "3")
    with pytest.raises(LedgerChanged):
        led.record_trades([("SPY", "buy", 1, 50.0, "2026-11-10")],
                          expected_settings={"holdings_confirmations": "2"})
    assert led.position_quantity("SPY") == 0
    led.record_trades([("SPY", "buy", 1, 50.0, "2026-11-10")],
                      expected_settings={"holdings_confirmations": "3", "absent": None})
    assert led.position_quantity("SPY") == 1
    led.close()
