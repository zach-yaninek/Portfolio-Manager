"""Lightweight stand-ins for app.services.Services in signal/job tests.

Only the surface build_report / run_daily touch is implemented; the market
regime path is a plain DataFrame the test controls, and ``advance()``
simulates a new bar landing on refresh.
"""

from __future__ import annotations

import pandas as pd

from core.config import StrategyConfig


class FakeLedger:
    def __init__(self):
        self.cash = 500.0           # what suggestions() below sized its orders from
        self.cash_owed = 0.0
        self.settings: dict[str, str] = {}
        self.snapshots: list[tuple] = []
        self.last_trade: str | None = None

    def get_setting(self, key, default=None):
        return self.settings.get(key, default)

    def set_setting(self, key, value):
        self.settings[key] = str(value)

    def last_trade_date(self):
        return self.last_trade

    def has_trades_after(self, day):
        return bool(self.last_trade and self.last_trade > day)

    def recorded_after(self, when):
        return False        # no trade is recorded here: last_trade only dates one

    def holdings_confirmations(self):
        return 0

    def holdings_synced_at(self):
        return None

    def trades_version(self):
        return 0

    def cash_version(self):
        return 0

    def cash_set_version(self):
        return 0

    def cash_position(self):
        return self.cash, self.cash_owed

    def record_snapshot(self, date, total_value, cash=0.0):
        self.snapshots.append((date, total_value, cash))


def regime_path(states: list[str], start: str = "2026-11-02", p: float = 0.95) -> pd.DataFrame:
    """Market probability path over business days from a list of 'bull'/'bear'."""
    idx = pd.bdate_range(start, periods=len(states))
    bear = [p if s == "bear" else 1 - p for s in states]
    return pd.DataFrame({"bull": [1 - b for b in bear], "bear": bear}, index=idx)


TRADES = [
    {"symbol": "TLT", "side": "sell", "dollars": -1200.0, "quantity": 13.2, "price": 90.9,
     "current_weight": 0.2, "target_weight": 0.08, "marginal_sharpe": -0.1,
     "actionable": True, "pdt": {"allowed": True, "is_day_trade": False, "reason": ""}},
    {"symbol": "SPY", "side": "buy", "dollars": 1200.0, "quantity": 1.64, "price": 732.9,
     "current_weight": 0.2, "target_weight": 0.32, "marginal_sharpe": 0.2,
     "actionable": True, "pdt": {"allowed": True, "is_day_trade": False, "reason": ""}},
]


class FakeServices:
    def __init__(self, market_probs: pd.DataFrame, upto: int | None = None,
                 action: str = "rebalance", cfg: StrategyConfig | None = None):
        self.cfg = cfg or StrategyConfig(regime_trigger_threshold=0.7,
                                         regime_trigger_consecutive_closes=1)
        self.ledger = FakeLedger()
        self.mp = market_probs
        self.pos = len(market_probs) - 1 if upto is None else upto
        self.action = action
        self.refreshes = 0
        self.refresh_error: Exception | None = None
        self.advance_on_refresh = False
        self.missing: list[str] = []       # symbols without a final close
        self.disputed: list[str] = []      # symbols whose refreshed history is refused
        self.ready = True                  # model vintages fitted
        self.refits = 0

    # data
    def refresh_prices(self):
        self.refreshes += 1
        if self.refresh_error:
            raise self.refresh_error
        if self.advance_on_refresh:
            self.advance()

    def advance(self):
        self.pos = min(self.pos + 1, len(self.mp) - 1)

    def latest_session(self):
        return self.mp.index[self.pos]

    def price_cache_exists(self):
        return True

    def close_prices(self):
        idx = self.mp.index[: self.pos + 1]
        return pd.DataFrame({"TLT": 80.0, "SPY": 700.0}, index=idx)

    def cash(self):
        return self.ledger.cash

    def net_cash(self, cash=None):
        """The cash less what's owed, as Services.net_cash: what orders are
        sized from (the ledger's, real or fake)."""
        if cash is not None:
            return float(cash)
        held, owed = self.ledger.cash_position()
        return held - owed

    def missing_closes(self, session):
        return list(self.missing)

    def disputed_closes(self, symbols, session):
        return sorted(set(symbols) & set(self.disputed))

    def refused_histories(self):
        return {}

    def stuck_prices(self):
        return {}

    def models_ready(self):
        return self.ready

    def eligible_symbols(self):
        return ["SPY", "TLT"]

    def model_symbols(self):
        return ["SPY", "TLT"] if self.ready else ["SPY"]

    def ensure_vintages(self, symbols=None, n_jobs=-1):
        self.refits += 1
        self.ready = True
        return {}

    def universe(self):
        return pd.DataFrame(columns=["symbol", "status"])

    def invalidate(self):
        pass

    def _market_probs(self):
        return self.mp.iloc[: self.pos + 1]

    def market_regime(self):
        cur = self._market_probs().iloc[-1]
        return {"as_of": str(self.latest_session().date()), "regime": str(cur.idxmax()),
                "probabilities": cur.round(4).to_dict()}

    # portfolio
    def suggestions(self, cash=None):
        trades = [dict(t, actionable=self.action == "rebalance") for t in TRADES]
        return {"action": self.action, "trades": trades, "unmanaged": [], "capital": 6000.0,
                "cash": 500.0, "trade_rule": "smart",
                "smart_rule": {"enabled": True, "verdict": self.action,
                               "expected_gain_bps": 12.0, "cost_bps": 2.0,
                               "net_benefit_bps": 10.0, "horizon_days": 5}}

    def optimal(self):
        return {"top10": {"SPY": 0.32, "UUP": 0.12, "TLT": 0.08}}

    def portfolio_summary(self, cash=None):
        return {"holdings": [{"symbol": "TLT"}, {"symbol": "SPY"}], "total_value": 6000.0,
                "cash": 500.0}

    def asset_regimes(self):
        return [{"symbol": "TLT", "p_bear": 0.9, "p_bear_prev": 0.2},
                {"symbol": "SPY", "p_bear": 0.1, "p_bear_prev": 0.1}]


def smtp_classes(log: list, quit_reply=(221, b"2.0.0 Bye"), on_login=None, on_send=None):
    """smtplib's own SMTP and SMTP_SSL, their I/O faked below the commands:
    the session is the real one — how it ends (QUIT, then close) is
    smtplib's. The server takes the login and the message (``on_login()``
    and ``on_send(msg)`` run as it does: the Mac asleep there, a fill
    recorded meanwhile) and answers QUIT ``quit_reply`` — an exception in its
    place is the connection dropping. ``log`` gets each step as it's made."""
    import smtplib

    class Socket:
        def sendall(self, data):                       # the commands not faked below
            log.append(data.decode().strip().upper())

        def close(self):
            log.append("close")

    class Server:
        def connect(self, host="localhost", port=0, source_address=None):
            self.sock = Socket()
            log.append("connect")
            return 220, b"ready"

        def getreply(self):                            # only QUIT's: the rest is faked
            if isinstance(quit_reply, BaseException):
                self.close()
                raise quit_reply
            return quit_reply

        def ehlo(self, name=""):
            log.append("EHLO")
            return 250, b"ok"

        def has_extn(self, opt):
            return True

        def starttls(self, *args, **kw):
            log.append("STARTTLS")
            return 220, b"go ahead"

        def login(self, user, password, **kw):
            log.append("LOGIN")
            if on_login is not None:
                on_login()
            return 235, b"accepted"

        def send_message(self, msg, *args, **kw):
            if on_send is not None:
                on_send(msg)
            log.append("DATA")
            return {}

    class SMTP(Server, smtplib.SMTP):
        pass

    class SMTP_SSL(Server, smtplib.SMTP_SSL):
        pass
    return SMTP, SMTP_SSL
