"""PDT guard (DESIGN.md section 10).

FINRA: 4+ same-symbol same-day round trips in 5 business days flags a margin
account under $25k. The guard exposes the rolling budget and a pre-trade check
for sells; symbol-day order netting upstream means app-generated trades should
never consume the budget — it exists for emergencies and manual trades.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from core.portfolio.ledger import DayTrade, Ledger


@dataclass(frozen=True)
class PdtStatus:
    used: int
    budget: int
    day_trades: list[DayTrade]
    expirations: dict[str, str]  # "SYMBOL@date" -> first day it ages out

    @property
    def remaining(self) -> int:
        return max(self.budget - self.used, 0)

    @property
    def at_limit(self) -> bool:
        return self.used >= self.budget


def pdt_status(
    ledger: Ledger,
    as_of: str,
    budget: int = 3,
    window_business_days: int = 5,
) -> PdtStatus:
    trades = ledger.day_trades_in_window(as_of, window_business_days)
    expirations = {
        f"{dt.symbol}@{dt.date}": (
            pd.bdate_range(start=dt.date, periods=window_business_days + 1)[-1]
            .date()
            .isoformat()
        )
        for dt in trades
    }
    return PdtStatus(used=len(trades), budget=budget, day_trades=trades,
                     expirations=expirations)


def check_sell(
    ledger: Ledger,
    symbol: str,
    quantity: float,
    as_of: str,
    budget: int = 3,
    window_business_days: int = 5,
) -> dict:
    """Pre-trade check: {'allowed': bool, 'is_day_trade': bool, 'reason': str}.

    Blocks only sells that would be a day trade while the budget is exhausted;
    warns (allowed, with reason) when one would consume remaining budget.
    """
    is_day_trade = ledger.would_be_day_trade(symbol, quantity, as_of)
    if not is_day_trade:
        return {"allowed": True, "is_day_trade": False, "reason": ""}

    status = pdt_status(ledger, as_of, budget, window_business_days)
    if status.at_limit:
        return {
            "allowed": False,
            "is_day_trade": True,
            "reason": (
                f"would be day trade #{status.used + 1} in {window_business_days} "
                f"business days — exceeds the {budget}-trade PDT budget; "
                "defer to the next session open"
            ),
        }
    return {
        "allowed": True,
        "is_day_trade": True,
        "reason": (
            f"consumes PDT budget: {status.used + 1}/{budget} used in the rolling window"
        ),
    }
