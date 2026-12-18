"""Building blocks the strategy experiments compose (research only).

Append-only while a search runs (program.md, rule 1): never change what an
existing block computes. Add a new block, or a keyword whose default keeps
the old behavior, so every row of results.tsv still reproduces from its file.

Every block is causal: a value for decision date t uses data up to and
including t's close. Daily series (states, exposures) are computed once over
the context's whole history, which is equivalent because each row depends
only on rows at or before it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

from core.backtest import make_regime_trigger_fn
from core.estimates import (
    mixture_moments,
    regime_conditional_moments,
    regime_corr_matrix,
    regime_covariance,
)
from core.estimates.moments import exp_decay_weights
from core.execution.smart_rule import smart_trade_decision
from core.optimize import apply_market_blend, max_sharpe_long_only
from research.autoresearch.prepare import Context, Plan

INVERSE = ("SH", "PSQ")          # inverse equity ETFs: hedges, not long risk
CASH_LIKE = ("BIL", "SHY")       # T-bill and short-Treasury sleeves
NOT_RISK = INVERSE + CASH_LIKE

# ------------------------------------------------------------------ estimates


@dataclass(frozen=True)
class Est:
    """The production estimates at one close (daily units)."""
    mu: pd.Series                # mixture mean per asset (persistence forecast)
    vol: pd.Series               # mixture vol per asset
    corr: pd.DataFrame           # correlation conditioned on the dominant market regime
    p_bull: pd.Series            # each asset's P(bull) at the close
    market: pd.Series            # market regime probabilities at the close

    @property
    def sigma(self) -> pd.DataFrame:
        return regime_covariance(self.corr, self.vol)


def estimator(ctx: Context, cfg, corr: str = "dominant",
              forecast: dict | None = None) -> Callable[[pd.Timestamp], Est | None]:
    """date -> Est, cached: exactly the production target function's estimates.

    corr="dominant" (production) conditions the correlation on the dominant
    market regime; corr="mixture" mixes the bull and bear correlation matrices
    by today's market probabilities, so it moves smoothly instead of flipping
    when the market probability crosses 0.5 (idea 17b).

    forecast={symbol: probability frame}: mix each asset's regime moments by
    that frame's row at the date (a forecast of the next session's regime,
    e.g. JM-XGB) instead of today's online probabilities (persistence), and
    report its P(bull). Assets without a forecast row keep persistence.
    """
    if corr not in ("dominant", "mixture"):
        raise ValueError(f"corr={corr!r}")
    market_probs, asset_probs = ctx.paths
    rets = ctx.rets
    cache: dict = {}

    def est(date: pd.Timestamp) -> Est | None:
        if date in cache:
            return cache[date]
        mkt_path = market_probs.loc[:date]
        if mkt_path.empty:
            return None
        mu, vol, bull = {}, {}, {}
        for sym, probs in asset_probs.items():
            path = probs.loc[:date]
            if path.empty:
                continue
            cond = regime_conditional_moments(
                rets[sym].dropna().loc[:date], path, cfg.ewma_halflife_days,
                cfg.mean_shrinkage, cfg.mean_halflife_days, cfg.regime_lag_days)
            probs_now = path.iloc[-1]                                  # persistence
            if forecast is not None and sym in forecast:
                f = forecast[sym].loc[:date]
                if len(f):
                    probs_now = f.iloc[-1]
            mu[sym], vol[sym] = mixture_moments(cond, probs_now)
            bull[sym] = float(probs_now["bull"])
        if not mu:
            return None
        symbols = list(mu)
        if corr == "dominant":
            dominant = mkt_path.iloc[-1].idxmax()
            c = regime_corr_matrix(rets[symbols].loc[:date],
                                   mkt_path[dominant].shift(cfg.regime_lag_days),
                                   cfg.ewma_halflife_days, cfg.corr_shrinkage)
        else:
            p = mkt_path.iloc[-1]
            c = sum(p[k] * regime_corr_matrix(rets[symbols].loc[:date],
                                              mkt_path[k].shift(cfg.regime_lag_days),
                                              cfg.ewma_halflife_days, cfg.corr_shrinkage)
                    for k in mkt_path.columns if p[k] > 0)
            c = c / float(p[p > 0].sum())
        cache[date] = Est(pd.Series(mu), pd.Series(vol), c, pd.Series(bull),
                          mkt_path.iloc[-1])
        return cache[date]

    return est


def ewm_cov(rets: pd.DataFrame, date: pd.Timestamp, symbols: list[str],
            halflife: int = 252) -> pd.DataFrame:
    """Plain exponentially weighted covariance (daily) over the symbols'
    common history to date's close: no regime conditioning (DAA §4.2)."""
    x = rets[symbols].loc[:date].dropna(how="any")
    w = exp_decay_weights(x.index, halflife).to_numpy()
    w = w / w.sum()
    xc = x.to_numpy() - w @ x.to_numpy()
    cov = (xc * w[:, None]).T @ xc
    return pd.DataFrame(cov, index=symbols, columns=symbols)


def long_risk(symbols: Iterable[str]) -> list[str]:
    """The long-risk assets: everything but the inverse ETFs and cash sleeves."""
    return [s for s in symbols if s not in NOT_RISK]


def bull_frame(ctx: Context, paths: dict | None = None) -> pd.DataFrame:
    """Daily P(bull) per asset (NaN before an asset's first walk-forward fit),
    from the online regime paths or from ``paths`` ({symbol: [bull, bear]})."""
    asset_probs = ctx.paths[1] if paths is None else paths
    return pd.DataFrame({s: p["bull"] for s, p in asset_probs.items()})


def jmxgb_forecasts(ctx: Context) -> dict[str, pd.DataFrame]:
    """The JM-XGB next-session regime forecasts (research.autoresearch.jmxgb)
    for the context's window and universe, cut at the context's last date."""
    from research.autoresearch import jmxgb

    paths = jmxgb.load(ctx.window, end=ctx.close.index[-1])
    return {s: p for s, p in paths.items() if s in ctx.rets.columns}


def bullish_share(bull: pd.DataFrame, theta: float = 0.5) -> pd.Series:
    """Share of the long-risk assets (with a regime model that day) that are bullish."""
    b = bull[long_risk(bull.columns)]
    return (b >= theta).sum(axis=1) / b.notna().sum(axis=1)

# ------------------------------------------------------------------ optimizers


def max_sharpe(est: Est, cfg, hurdle: float,
               allowed: Iterable[str] | None = None) -> pd.Series | None:
    """The production optimizer: long-only max-Sharpe over every asset with
    estimates (or only the ``allowed`` ones; max weight cfg.max_weight),
    else all in the cash sleeve."""
    syms = list(est.corr.index)
    if allowed is not None:
        keep = set(allowed)
        syms = [s for s in syms if s in keep]
    mu = est.mu.reindex(syms)
    feasible = cfg.max_weight is None or len(syms) * cfg.max_weight >= 1
    w = (max_sharpe_long_only(mu, est.sigma.loc[syms, syms], hurdle, cfg.max_weight)
         if feasible else None)
    if w is None:                     # nothing clears the hurdle: cash sleeve
        if cfg.cash_symbol not in est.mu:
            return None
        w = pd.Series({cfg.cash_symbol: 1.0})
    return w


def mean_variance(mu: pd.Series, sigma: pd.DataFrame, gamma: float,
                  max_weight: float | None = 0.40, budget: float = 1.0) -> pd.Series:
    """DAA eq. (2)-(4) without the trade term:
        max w'mu - gamma w'Sigma w   s.t.  0 <= w <= max_weight,  1'w <= budget.
    mu in excess of cash; the unspent budget is cash. Returns the risky
    weights (summing to at most ``budget``). mu and Sigma are scaled to annual
    units for the solver, which leaves the argmax unchanged."""
    assets = list(mu.index)
    m = mu.to_numpy() * 252.0
    cov = sigma.loc[assets, assets].to_numpy() * 252.0
    w = cp.Variable(len(assets), nonneg=True)
    cons = [cp.sum(w) <= budget]
    if max_weight is not None:
        cons.append(w <= max_weight)
    prob = cp.Problem(cp.Maximize(m @ w - gamma * cp.quad_form(w, cp.psd_wrap(cov))), cons)
    prob.solve(solver=cp.CLARABEL)
    if w.value is None:
        raise RuntimeError(f"mean-variance solve failed: status={prob.status}")
    out = np.maximum(w.value, 0.0)
    out[out < 1e-6] = 0.0
    return pd.Series(out, index=assets)


def bullish_minvar(est: Est, rets: pd.DataFrame, date: pd.Timestamp, theta: float = 0.5,
                   mu_bull: float = 0.001, gamma: float = 10.0, max_weight: float = 0.40,
                   halflife: int = 252) -> pd.Series:
    """DAA §4.2, MinVar with regime forecasts: mu = 10 bp a day for every
    long-risk asset forecast bullish, 0 otherwise, in eq. (2) with an EWM
    covariance (halflife 252). Risky weights; the rest is cash."""
    syms = long_risk(est.p_bull.index)
    mu = pd.Series({s: mu_bull if est.p_bull[s] >= theta else 0.0 for s in syms})
    if (mu <= 0).all():
        return pd.Series(dtype=float)
    return mean_variance(mu, ewm_cov(rets, date, syms, halflife), gamma, max_weight)


def bullish_equal_weight(est: Est, theta: float = 0.5,
                         max_weight: float | None = 0.40) -> pd.Series:
    """DAA §4.4, EW with regime forecasts: equal weight across the long-risk
    assets forecast bullish, each capped at max_weight (the rest is cash)."""
    syms = [s for s in long_risk(est.p_bull.index) if est.p_bull[s] >= theta]
    if not syms:
        return pd.Series(dtype=float)
    w = 1.0 / len(syms)
    if max_weight is not None:
        w = min(w, max_weight)
    return pd.Series(w, index=syms)

# ------------------------------------------------------------------ assembly


def with_cash(risky: pd.Series, cash: str) -> pd.Series:
    """Risky weights summing to at most 1, topped up with the cash sleeve."""
    w = risky[risky > 0].astype(float)
    rest = 1.0 - float(w.sum())
    if rest > 1e-9 or w.empty:
        w.loc[cash] = w.get(cash, 0.0) + max(rest, 0.0)
    return w / w.sum()


def scale_risk(weights: pd.Series, m: float, cash: str) -> pd.Series:
    """Hold m of the portfolio as given and 1 - m in the cash sleeve."""
    m = float(np.clip(m, 0.0, 1.0))
    w = weights * m
    w.loc[cash] = w.get(cash, 0.0) + (1.0 - m)
    w = w[w > 0]
    return w / w.sum()


def blend(weights: pd.Series, cfg) -> pd.Series:
    """The production market blend: (1 - b) strategy + b SPY."""
    return apply_market_blend(weights, cfg.market_blend, cfg.market_blend_symbol)

# ------------------------------------------------------------------ trade rule and triggers


def smart_rule(est_fn: Callable, cfg) -> Callable:
    """The production smart trading rule (Li, Mulvey & Fabozzi) on the mixture means."""
    def rule(date, current, desired):
        est = est_fn(date)
        if est is None:
            return True
        return smart_trade_decision(current, desired, est.mu, cfg.assumed_cost_bps,
                                    cfg.forecast_horizon_days)["trade"]
    return rule


def bypass_on_cash_shift(rule: Callable, cash: str, threshold: float) -> Callable:
    """Trade without consulting ``rule`` when the cash weight moves by at least
    ``threshold``: an overlay's risk decision. The smart rule prices expected
    return only, so it would veto most moves into cash made for risk reasons."""
    def f(date, current, desired):
        shift = abs(float(desired.get(cash, 0.0)) - float(current.get(cash, 0.0)))
        return shift >= threshold or rule(date, current, desired)
    return f


def regime_trigger(ctx: Context, cfg) -> Callable | None:
    """The production event trigger: a sustained market-regime flip."""
    if not cfg.regime_trigger_enabled:
        return None
    return make_regime_trigger_fn(ctx.paths[0], cfg.regime_trigger_threshold,
                                  cfg.regime_trigger_consecutive_closes)


def flip_trigger(state: pd.Series) -> Callable:
    """Fires on the close where a daily state series changes value."""
    s = state.dropna()
    fire = s.ne(s.shift(1)) & s.shift(1).notna()

    def f(date):
        return bool(fire.get(date, False))
    return f


def any_trigger(*fns: Callable | None) -> Callable | None:
    fns = tuple(f for f in fns if f is not None)
    if not fns:
        return None

    def f(date):
        return any(g(date) for g in fns)
    return f


def sma_state(close: pd.Series, n: int = 200) -> pd.Series:
    """1.0 when the close is at or above its n-day simple average, else 0.0."""
    c = close.dropna()
    sma = c.rolling(n).mean()
    return (c >= sma).astype(float).where(sma.notna())


def plan(target: Callable, ctx: Context, cfg, est_fn: Callable,
         triggers: Iterable[Callable | None] = (), bypass: float | None = None) -> Plan:
    """The production cadence and trade rule around a target function: monthly
    decisions, the market-regime trigger (plus ``triggers``), the smart rule
    and the 1% band. ``bypass``: see bypass_on_cash_shift."""
    rule = smart_rule(est_fn, cfg) if "smart" in cfg.trade_rule else None
    if rule is not None and bypass is not None:
        rule = bypass_on_cash_shift(rule, cfg.cash_symbol, bypass)
    return Plan(target_fn=target, frequency=cfg.rebalance_frequency,
                trigger_fn=any_trigger(regime_trigger(ctx, cfg), *triggers),
                rebalance_filter=rule,
                no_trade_band=cfg.no_trade_band if "band" in cfg.trade_rule else 0.0)


def at(series: pd.Series, date: pd.Timestamp, default: float = np.nan) -> float:
    """A daily series' last value at or before date (``default`` if none)."""
    s = series.loc[:date].dropna()
    return float(s.iloc[-1]) if len(s) else default

# ------------------------------------------------------------------ round 2


def tbill_hurdle(ctx: Context) -> Callable[[pd.Timestamp], float]:
    """date -> the live app's daily max-Sharpe hurdle: the 13-week T-bill
    yield (^IRX) at the last close on or before date, compounded to a day as
    app.services.Services.rf_daily does (the harness's ctx.hurdle is a fixed
    2.5% a year, like every backtest script)."""
    irx = ctx.close["^IRX"].dropna()

    def f(date: pd.Timestamp) -> float:
        s = irx.loc[:date]
        y = float(s.iloc[-1]) / 100.0 if len(s) else 0.0
        return (1 + y) ** (1 / 252) - 1
    return f


def ex_cash(symbols: Iterable[str]) -> list[str]:
    """The tangency's universe without the cash sleeves (BIL, SHY) or the
    inverse ETFs: cash is the risk-free asset, not a risky one."""
    return [s for s in symbols if s not in INVERSE + CASH_LIKE]


def window_contexts(ctx: Context) -> list[Context]:
    """The run's data as each training window (prepare.WINDOWS) sees it: that
    window's returns and walk-forward regime paths, on ctx's universe and
    cash, cut where ctx is cut. A model-averaging strategy builds one
    production strategy per window and averages their targets; a window whose
    models have not started yet has no estimates and sits out."""
    from dataclasses import replace as _replace

    from research.autoresearch.prepare import WINDOWS, load_close, regime_paths, window_returns
    close = load_close()
    end = ctx.rets.index[-1]
    out = []
    for w in WINDOWS:
        rets, mkt = window_returns(close, w)
        rets = rets[[s for s in ctx.rets.columns if s in rets]].loc[:end]
        market, assets = regime_paths(close, w, compute=False)
        paths = (market.loc[:end],
                 {s: p.loc[:end] for s, p in assets.items() if s in rets.columns})
        out.append(_replace(ctx, window=w, rets=rets, mkt=mkt.loc[:end], paths=paths))
    return out


def min_variance(est: Est, cfg, allowed: Iterable[str]) -> pd.Series:
    """Long-only global minimum variance over ``allowed`` (max weight
    cfg.max_weight) on the production covariance: no means at all."""
    keep = set(allowed)
    syms = [s for s in est.corr.index if s in keep]
    cov = est.sigma.loc[syms, syms].to_numpy()
    w = cp.Variable(len(syms), nonneg=True)
    cons = [cp.sum(w) == 1]
    if cfg.max_weight is not None:
        cons.append(w <= cfg.max_weight)
    cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), cons).solve(solver=cp.CLARABEL)
    x = np.maximum(np.asarray(w.value, dtype=float), 0.0)
    return pd.Series(x / x.sum(), index=syms)


def resampled_max_sharpe(est: Est, cfg, hurdle: float, allowed: Iterable[str],
                         n: int, t_obs: int, seed: int) -> pd.Series | None:
    """Resampled efficiency (Michaud): draw ``t_obs`` daily returns from
    N(mu, Sigma) over ``allowed``, re-estimate the sample mean and covariance,
    solve the production max-Sharpe (cap cfg.max_weight; cash when nothing
    clears the hurdle), repeat ``n`` times and average the weights. ``seed``
    fixes the draws, so a date's target is reproducible."""
    keep = set(allowed)
    syms = [s for s in est.corr.index if s in keep]
    mu = est.mu.reindex(syms).to_numpy()
    cov = est.sigma.loc[syms, syms].to_numpy()
    rng = np.random.default_rng(seed)
    total = pd.Series(dtype=float)
    used = 0
    for _ in range(n):
        x = rng.multivariate_normal(mu, cov, size=t_obs, method="cholesky")
        m = pd.Series(x.mean(axis=0), index=syms)
        c = pd.DataFrame(np.cov(x, rowvar=False), index=syms, columns=syms)
        w = max_sharpe_long_only(m, c, hurdle, cfg.max_weight)
        if w is None:
            if cfg.cash_symbol not in est.mu:
                continue
            w = pd.Series({cfg.cash_symbol: 1.0})
        total = total.add(w, fill_value=0.0)
        used += 1
    return total / used if used else None


def equal_sharpe_prior(est: Est, hurdle: float, weight: float) -> Est:
    """Shrink the long-risk assets' means toward an equal-Sharpe prior:
    mu_i -> (1 - weight) mu_i + weight (hurdle + S vol_i), with S today's
    average estimated Sharpe ratio across the long-risk assets. The prior
    keeps the level of expected excess return (so the regime signal still
    sets how much risk clears the hurdle) and removes the cross-sectional
    spread in Sharpe ratios, the noisiest part of the estimates. At weight 1
    the tangency is the maximum-diversification portfolio. Cash and the
    inverse ETFs keep their estimates."""
    from dataclasses import replace as _replace

    risk = long_risk(est.mu.index)
    sharpe = (est.mu[risk] - hurdle) / est.vol[risk]
    prior = hurdle + float(sharpe.mean()) * est.vol[risk]
    mu = est.mu.copy()
    mu[risk] = (1 - weight) * est.mu[risk] + weight * prior
    return _replace(est, mu=mu)
