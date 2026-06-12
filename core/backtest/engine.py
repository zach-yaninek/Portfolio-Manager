"""Walk-forward backtest engine (DESIGN.md section 10: gates any live use).

The engine knows nothing about regimes — it replays any `target_fn` over
history with the live pipeline's frictions: weekly rebalances plus optional
event triggers, the no-trade band, and proportional costs on turnover.

Conventions: signals are computed at the close of a rebalance date using data
up to and including that date; new weights earn returns from the next day —
no same-day look-ahead. Weights drift with returns between rebalances.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series          # portfolio value path, start = 1.0
    weights: pd.DataFrame      # post-trade weights at each rebalance
    rebalances: pd.DataFrame   # date, turnover, cost, triggered flag
    metrics: dict


def weekly_rebalance_dates(index: pd.DatetimeIndex, weekday: int = 0) -> pd.DatetimeIndex:
    """First trading day of each week present in index (default Monday=0).

    Falls back to the week's first available session on holiday Mondays.
    """
    frame = pd.DataFrame(index=index)
    frame["week"] = index.to_period("W")
    firsts = frame.groupby("week").apply(lambda g: g.index.min())
    return pd.DatetimeIndex(firsts.values)


def run_backtest(
    returns: pd.DataFrame,
    target_fn: Callable[[pd.Timestamp], pd.Series | None],
    rebalance_dates: pd.DatetimeIndex,
    trigger_fn: Callable[[pd.Timestamp], bool] | None = None,
    cost_bps: float = 5.0,
    no_trade_band: float = 0.01,
    rebalance_filter: Callable[[pd.Timestamp, pd.Series, pd.Series], bool] | None = None,
) -> BacktestResult:
    """Replay target_fn over returns.

    returns: daily simple returns, NaN before an asset exists (treated as
    untradeable: target weights on NaN assets are dropped and renormalized).
    target_fn: date -> target weights (sum to 1) using data <= date, or None
    to keep current holdings.
    trigger_fn: evaluated on non-rebalance days; True forces a rebalance at
    that close (the event-driven regime trigger).
    rebalance_filter: (date, current, target) -> bool; False skips the whole
    rebalance (the smart trading rule's whether-to-trade decision). Applies
    to triggered rebalances too — urgency doesn't suspend cost-awareness.
    """
    rebalance_set = set(rebalance_dates)
    weights = pd.Series(dtype=float)          # start in cash
    equity = 1.0
    daily_ret: list[float] = []
    equity_path: list[float] = []
    weight_rows: dict[pd.Timestamp, pd.Series] = {}
    rebalance_rows: list[dict] = []

    for date in returns.index:
        day = returns.loc[date]

        # earn the day's return on drifted weights (cash earns 0)
        if not weights.empty:
            held = day.reindex(weights.index).fillna(0.0)
            r_p = float((weights * held).sum())
            weights = weights * (1 + held) / (1 + r_p)
        else:
            r_p = 0.0
        equity *= 1 + r_p
        daily_ret.append(r_p)

        triggered = trigger_fn(date) if (trigger_fn and date not in rebalance_set) else False
        if date in rebalance_set or triggered:
            target = target_fn(date)
            if target is None:
                equity_path.append(equity)
                continue
            tradeable = day.dropna().index
            target = target.reindex(tradeable).dropna()
            target = target[target > 0]
            if target.empty or target.sum() <= 0:
                equity_path.append(equity)
                continue
            target = target / target.sum()

            current = weights.reindex(target.index.union(weights.index)).fillna(0.0)
            desired = target.reindex(current.index).fillna(0.0)
            if rebalance_filter is not None and not rebalance_filter(date, current, desired):
                equity_path.append(equity)
                continue
            delta = desired - current
            move = delta[delta.abs() >= no_trade_band]
            if not move.empty:
                new = current.add(move, fill_value=0.0).clip(lower=0.0)
                new = new / new.sum()
                turnover = float((new - current).abs().sum())
                cost = turnover * cost_bps / 1e4
                equity *= 1 - cost
                weights = new[new > 1e-9]
                weight_rows[date] = weights
                rebalance_rows.append(
                    {"date": date, "turnover": turnover, "cost": cost,
                     "triggered": bool(triggered)}
                )
        equity_path.append(equity)

    equity_ser = pd.Series(equity_path, index=returns.index, name="equity")
    ret_ser = pd.Series(daily_ret, index=returns.index)
    return BacktestResult(
        equity=equity_ser,
        weights=pd.DataFrame(weight_rows).T.fillna(0.0),
        rebalances=pd.DataFrame(rebalance_rows),
        metrics=_metrics(equity_ser, ret_ser, rebalance_rows),
    )


def _metrics(equity: pd.Series, daily_ret: pd.Series, rebalances: list[dict]) -> dict:
    n_years = len(equity) / 252
    ann_ret = float(equity.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    ann_vol = float(daily_ret.std() * np.sqrt(252))
    drawdown = equity / equity.cummax() - 1
    total_turnover = sum(r["turnover"] for r in rebalances)
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol > 0 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "n_rebalances": len(rebalances),
        "turnover_per_year": total_turnover / n_years if n_years > 0 else 0.0,
        "total_cost": float(sum(r["cost"] for r in rebalances)),
    }
