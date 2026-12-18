"""Causal regime-aware target weights for the backtest engine.

Walk-forward discipline: jump models are refit at each refit boundary on data
strictly before it, then run *online* inference until the next boundary — so
every probability at date t uses parameters and data from t or earlier. The
stitched probability paths are precomputed once; the per-rebalance work is
just moment estimation and the max-Sharpe solve.

Forecast layer: by default uses regime persistence (today's online
probabilities as next week's forecast). Fitted GBT forecasters can replace
this via `forecast_fn` once forecasters.ipynb artifacts exist.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from core.config import StrategyConfig
from core.estimates import (
    mixture_moments,
    regime_conditional_moments,
    regime_corr_matrix,
    regime_covariance,
)
from core.optimize import apply_market_blend, max_return_target_vol, max_sharpe_long_only
from core.regimes.vintages import stitched_probs


def stitched_online_probs(
    returns: pd.Series,
    refit_dates: pd.DatetimeIndex,
    cfg: StrategyConfig,
    min_history: int = 750,
) -> pd.DataFrame:
    """Causal regime-probability path under periodic refits.

    One implementation for backtest and live (core.regimes.vintages): live
    inference stitches the same vintages from its on-disk store.
    """
    probs = stitched_probs(returns, refit_dates, cfg, min_history)
    if probs is None:
        raise ValueError("insufficient history before the first refit date")
    return probs


def _stitched_or_none(args):
    returns, refit_dates, cfg, min_history = args
    try:
        return stitched_online_probs(returns, refit_dates, cfg, min_history)
    except ValueError:  # not enough history before any refit date
        return None


def precompute_regime_paths(
    asset_returns: pd.DataFrame,
    market_returns: pd.Series,
    cfg: StrategyConfig,
    refit_freq: str = "YS",
    min_history: int = 750,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """(market_probs, asset_probs) — the expensive part of the pipeline.

    Compute once and share across backtest parameter sweeps: regime paths
    depend only on the jump-model settings, not on optimizer/engine knobs
    (weight cap, no-trade band, trigger threshold, costs).

    n_jobs > 1 fits assets in parallel processes (-1 = all cores); each
    asset's path is independent, so results are identical to n_jobs=1.
    Scripts using it need the usual ``if __name__ == "__main__":`` guard.
    """
    refit_dates = pd.date_range(
        market_returns.index[0], market_returns.index[-1], freq=refit_freq
    )
    market_probs = stitched_online_probs(market_returns, refit_dates, cfg, min_history)
    eligible = [sym for sym in asset_returns.columns
                if asset_returns[sym].dropna().shape[0] >= min_history]
    jobs = [(asset_returns[sym].dropna(), refit_dates, cfg, min_history) for sym in eligible]
    workers = (os.cpu_count() or 1) if n_jobs == -1 else max(n_jobs, 1)
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
            paths = list(pool.map(_stitched_or_none, jobs))
    else:
        paths = [_stitched_or_none(job) for job in jobs]
    asset_probs = {sym: path for sym, path in zip(eligible, paths, strict=True)
                   if path is not None}
    return market_probs, asset_probs


def make_regime_target_fn(
    asset_returns: pd.DataFrame,
    market_returns: pd.Series,
    cfg: StrategyConfig,
    refit_freq: str = "YS",
    min_history: int = 750,
    rf_daily: float = 0.0,
    forecast_fn: Callable[[pd.Timestamp, pd.DataFrame], pd.Series] | None = None,
    paths: tuple[pd.DataFrame, dict[str, pd.DataFrame]] | None = None,
    estimates_cache: dict | None = None,
    never_hold: Iterable[str] = (),
) -> Callable[[pd.Timestamp], pd.Series | None]:
    """Build target_fn for run_backtest.

    forecast_fn(date, asset_probs_path) -> per-asset bear forecast overrides
    the persistence default (plug fitted GBTs in here).
    paths: precomputed regime paths (precompute_regime_paths) to skip refits.
    estimates_cache: share a dict across target_fns to reuse per-date moment
    estimates — valid only while estimation params (halflife, shrinkage,
    forecast_fn) are held fixed; optimizer/engine knobs may vary freely.
    never_hold: symbols kept in the estimates but given zero weight — what
    the live app does for cfg.never_hold_categories (pass
    core.config.never_hold_symbols(cfg, universe) to match it).
    """
    never = set(never_hold)
    if paths is None:
        paths = precompute_regime_paths(asset_returns, market_returns, cfg, refit_freq, min_history)
    market_probs, asset_probs = paths

    cache = estimates_cache if estimates_cache is not None else {}

    def estimates_at(date: pd.Timestamp) -> tuple[dict, dict, pd.DataFrame] | None:
        if date in cache:
            return cache[date]
        mkt_path = market_probs.loc[:date]
        if mkt_path.empty:
            return None
        mu, vol = {}, {}
        for sym, probs in asset_probs.items():
            path = probs.loc[:date]
            if path.empty:
                continue
            ret_path = asset_returns[sym].dropna().loc[:date]
            cond = regime_conditional_moments(
                ret_path, path, cfg.ewma_halflife_days, cfg.mean_shrinkage,
                cfg.mean_halflife_days, cfg.regime_lag_days,
            )
            if forecast_fn is not None:
                p_bear = forecast_fn(date, path)
                p_now = pd.Series({"bull": 1 - p_bear[sym], "bear": p_bear[sym]})
            else:
                p_now = path.iloc[-1]  # persistence forecast
            mu[sym], vol[sym] = mixture_moments(cond, p_now)
        if not mu:
            return None
        symbols = list(mu)
        dominant = mkt_path.iloc[-1].idxmax()
        corr = regime_corr_matrix(
            asset_returns[symbols].loc[:date],
            mkt_path[dominant].shift(cfg.regime_lag_days),
            cfg.ewma_halflife_days,
            cfg.corr_shrinkage,
        )
        cache[date] = (mu, vol, corr)
        return cache[date]

    def target_fn(date: pd.Timestamp) -> pd.Series | None:
        est = estimates_at(date)
        if est is None:
            return None
        mu, vol, corr = est
        symbols = list(mu)
        sigma = regime_covariance(corr, pd.Series(vol))
        mu_ser = pd.Series(mu).reindex(corr.index)
        if never:
            allowed = [s for s in corr.index if s not in never]
            mu_ser, sigma = mu_ser[allowed], sigma.loc[allowed, allowed]
        if cfg.objective == "target_vol":
            weights = max_return_target_vol(
                mu_ser, sigma, cfg.target_vol_annual / np.sqrt(252), cfg.max_weight
            )
        else:
            weights = max_sharpe_long_only(mu_ser, sigma, rf_daily, cfg.max_weight)
            if weights is None:  # nothing clears rf -> cash sleeve
                if cfg.cash_symbol not in symbols:
                    return None
                weights = pd.Series({cfg.cash_symbol: 1.0})
        return apply_market_blend(weights, cfg.market_blend, cfg.market_blend_symbol)

    return target_fn


def make_regime_trigger_fn(
    market_probs: pd.DataFrame,
    threshold: float = 0.7,
    consecutive: int = 2,
) -> Callable[[pd.Timestamp], bool]:
    """Event trigger: market regime flip sustained `consecutive` closes above
    `threshold` — fires only on the close where the condition first becomes true."""
    state = market_probs.idxmax(axis=1)
    confident = market_probs.max(axis=1) > threshold
    prior = state.shift(consecutive)
    sustained = confident & state.ne(prior) & prior.notna()
    for k in range(1, consecutive):
        sustained &= confident.shift(k, fill_value=False) & state.eq(state.shift(k))
    fire = sustained & ~sustained.shift(1, fill_value=False)

    def trigger_fn(date: pd.Timestamp) -> bool:
        return bool(fire.get(date, False))

    return trigger_fn
