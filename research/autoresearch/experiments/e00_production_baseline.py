"""The strategy under research: the only file the autoresearch loop edits.

run.py calls ``build(ctx)`` once per backtest (training window x decision
offset, prepare.Context) and replays the returned prepare.Plan through the
fixed engine: fills one session after the signal, 5 bps costs. Everything
that decides positions lives here: estimates, optimizer, trade rule, cadence.

Baseline: the production strategy, written out (config/strategy.yaml through
core.backtest.make_regime_target_fn): two-state continuous jump models per
asset and for the market, regime-conditional EWMA moments mixed by today's
regime probabilities (persistence forecast), a long-only max-Sharpe portfolio
(max 40% a name) blended 75/25 with SPY, monthly decisions plus a market
regime trigger, and the Li-Mulvey-Fabozzi smart trading rule with a 1% band.

Causality: a value used at decision date t may only use data up to and
including t's close. ctx holds data to the evaluation's end, not to t.

(Row 1 of results.tsv. This was strategy.py until row 18 was adopted; kept
here verbatim so the baseline stays reproducible.)
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from core.backtest import make_regime_trigger_fn
from core.estimates import (
    mixture_moments,
    regime_conditional_moments,
    regime_corr_matrix,
    regime_covariance,
)
from core.execution.smart_rule import smart_trade_decision
from core.optimize import apply_market_blend, max_return_target_vol, max_sharpe_long_only
from research.autoresearch.prepare import Context, Plan

DESCRIPTION = "production baseline (config/strategy.yaml)"

# overrides on top of config/strategy.yaml (core.config.StrategyConfig fields)
CONFIG: dict = {}


def build(ctx: Context) -> Plan:
    cfg = replace(ctx.cfg, **CONFIG)
    market_probs, asset_probs = ctx.paths
    rets = ctx.rets
    cache: dict = {}

    def estimates(date):
        """(mu, vol, corr) at date's close: daily moments per asset."""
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
            cond = regime_conditional_moments(
                rets[sym].dropna().loc[:date], path, cfg.ewma_halflife_days,
                cfg.mean_shrinkage, cfg.mean_halflife_days, cfg.regime_lag_days)
            mu[sym], vol[sym] = mixture_moments(cond, path.iloc[-1])   # persistence
        if not mu:
            return None
        symbols = list(mu)
        dominant = mkt_path.iloc[-1].idxmax()
        corr = regime_corr_matrix(rets[symbols].loc[:date],
                                  mkt_path[dominant].shift(cfg.regime_lag_days),
                                  cfg.ewma_halflife_days, cfg.corr_shrinkage)
        cache[date] = (mu, vol, corr)
        return cache[date]

    def target(date):
        est = estimates(date)
        if est is None:
            return None
        mu, vol, corr = est
        sigma = regime_covariance(corr, pd.Series(vol))
        mu_ser = pd.Series(mu).reindex(corr.index)
        if cfg.objective == "target_vol":
            weights = max_return_target_vol(mu_ser, sigma, cfg.target_vol_annual / 252 ** 0.5,
                                            cfg.max_weight)
        else:
            weights = max_sharpe_long_only(mu_ser, sigma, ctx.hurdle, cfg.max_weight)
            if weights is None:              # nothing clears the hurdle: cash sleeve
                if cfg.cash_symbol not in mu:
                    return None
                weights = pd.Series({cfg.cash_symbol: 1.0})
        return apply_market_blend(weights, cfg.market_blend, cfg.market_blend_symbol)

    def smart(date, current, desired):
        est = cache.get(date)          # filled by target() on the same date
        if est is None:
            return True
        return smart_trade_decision(current, desired, pd.Series(est[0]),
                                    cfg.assumed_cost_bps, cfg.forecast_horizon_days)["trade"]

    trigger = (make_regime_trigger_fn(market_probs, cfg.regime_trigger_threshold,
                                      cfg.regime_trigger_consecutive_closes)
               if cfg.regime_trigger_enabled else None)
    return Plan(target_fn=target, frequency=cfg.rebalance_frequency, trigger_fn=trigger,
                rebalance_filter=smart if "smart" in cfg.trade_rule else None,
                no_trade_band=cfg.no_trade_band if "band" in cfg.trade_rule else 0.0)
