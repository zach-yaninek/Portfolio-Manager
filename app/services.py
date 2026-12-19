"""Service layer: loads fitted artifacts and local data, serves analytics.

The app never fits hyperparameters (DESIGN.md section 1): jump models and
forecasters are joblib artifacts written by the notebooks (or the weekly
refit job, with frozen settings). Everything here degrades gracefully when
artifacts are missing — assets without models are reported, not invented.

Results are memoized per price-cache state; refresh_prices() invalidates.

Live/backtest parity: estimates() deliberately mirrors
core.backtest.pipeline — online (causal) regime paths, the same conditioning
and shrinkage knobs, and the persistence forecast unless config says
``forecast_source: gbt``. Anything the backtest didn't validate stays
informational (e.g. GBT forecasts are still shown, not traded on).
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.calendar import (
    ET,
    is_trading_day,
    latest_completed_session,
    next_trading_day,
    session_close,
)
from core.config import (
    LEDGER_PATH,
    MODELS_DIR,
    PRICES_PATH,
    StrategyConfig,
    load_strategy_config,
    load_universe_seed,
    never_hold_symbols,
)
from core.data import (
    daily_returns,
    final_mask,
    load_close_prices,
    refused_histories,
    update_price_cache,
)
from core.estimates import (
    historical_var_cvar,
    mixture_moments,
    portfolio_mixture_var_cvar,
    regime_conditional_moments,
    regime_corr_matrix,
    regime_covariance,
)
from core.execution import (
    check_sell,
    fund_buys,
    pdt_status,
    recommend_tactic,
    smart_trade_decision,
)
from core.forecasting import RegimeForecaster
from core.optimize import (
    apply_market_blend,
    max_return_target_vol,
    max_sharpe_long_only,
    portfolio_stats,
    suggest_trades,
)
from core.portfolio import Ledger, market_value_weights
from core.regimes import VintageStore, refit_boundaries, settings_key, stitched_probs

TRADING_DAYS = 252
VAR_LEVELS = (0.05, 0.01)
VAR_HORIZONS = (1, 10)


def _fit_vintages(args) -> tuple[str, bool | None]:
    """Process-pool worker: fit (and cache) every missing vintage of one
    series. True: ready; False: too little history; None: the fit failed
    (logged) — one bad series must not abort the others."""
    name, series, boundaries, cfg, root, refit_all = args
    store = VintageStore(Path(root), name, settings_key(cfg))
    try:
        if refit_all:
            store.clear()
        return name, stitched_probs(series, boundaries, cfg, store=store,
                                    fit_missing=True) is not None
    except Exception:
        logging.getLogger("pfm.services").exception("fitting %s vintages failed", name)
        return name, None


def _annualize(mu_daily: float, vol_daily: float, rf_daily: float = 0.0) -> dict:
    mu = mu_daily * TRADING_DAYS
    vol = vol_daily * np.sqrt(TRADING_DAYS)
    sharpe = (mu_daily - rf_daily) / vol_daily * np.sqrt(TRADING_DAYS) if vol_daily > 0 else 0.0
    return {"exp_return": mu, "volatility": vol, "sharpe": sharpe}


def _refusal(entry: dict) -> str:
    """A refused price history, said for the report or the problem email."""
    text = (f"its full price history from the provider {entry.get('problem', 'is incomplete')}"
            ", so its cached prices are kept")
    if entry.get("manual"):
        return (f"{text}; if that history really changed, delete {PRICES_PATH} to download "
                "every series afresh")
    if entry.get("shape"):
        return f"{text} until the provider has served it unchanged for a day"
    return f"{text} until a full download comes back complete"


class Services:
    def __init__(self, cfg: StrategyConfig | None = None):
        self.cfg = cfg or load_strategy_config()
        self.ledger = Ledger(LEDGER_PATH)
        if self.ledger.universe().empty:
            self.ledger.seed_universe(load_universe_seed())
        self._memo: dict = {}
        self._memo_lock = threading.Lock()
        self._generation = 0   # bumped by every invalidation

    # ------------------------------------------------------------------ data

    def indicator_symbols(self) -> list[str]:
        return [self.cfg.market_symbol, self.cfg.vix_symbol, self.cfg.risk_free_symbol]

    def universe(self) -> pd.DataFrame:
        return self.ledger.universe()

    def eligible_symbols(self) -> list[str]:
        """Active universe members the optimizer trades.

        Categories in ``cfg.exclude_categories`` (default config: single
        stocks, which added no out-of-sample edge — DESIGN.md section 12) stay
        in the universe for analytics but are not optimized over.
        """
        uni = self.universe()
        return list(uni[(uni["status"] == "active")
                        & ~uni["category"].isin(self.cfg.exclude_categories)]["symbol"])

    def model_symbols(self) -> list[str]:
        """Eligible symbols whose walk-forward vintages are all fitted."""
        return [s for s in self.eligible_symbols() if self._asset_probs(s) is not None]

    def models_ready(self) -> bool:
        """The market and *every* eligible asset have their vintages through
        the newest boundary. A refit cut short (a crash, a restart in
        January) is not ready: the decision waits for the refit to finish
        instead of running on whatever subset got fitted. Assets that can't
        be fitted at all are demoted by the refit, so they don't block."""
        eligible = self.eligible_symbols()
        return (self._market_probs() is not None and bool(eligible)
                and len(self.model_symbols()) == len(eligible))

    def refresh_prices(self, extra: list[str] | None = None) -> None:
        held = set(self.ledger.positions()["symbol"]) | set(extra or [])
        symbols = sorted(set(self.universe()["symbol"]) | set(self.indicator_symbols()) | held)
        proxies = self.universe()["proxy_symbol"].dropna().tolist()
        update_price_cache(sorted(set(symbols + proxies)), PRICES_PATH)
        self.invalidate()

    def price_cache_exists(self) -> bool:
        """The price cache is on disk (deleted, as a refused history's note
        says to, the next refresh downloads every series afresh)."""
        return PRICES_PATH.exists()

    def prices_status(self) -> dict:
        """Cache freshness: latest bar date, last refresh wall-clock, symbol count.

        ``last_refreshed`` is the parquet mtime — update_price_cache always
        rewrites the file, so it marks the last completed refresh. ``data_through``
        is the newest bar and lags refreshes over weekends/holidays.
        """
        if not PRICES_PATH.exists():
            return {"data_through": None, "last_refreshed": None, "symbol_count": 0}
        panel = pd.read_parquet(PRICES_PATH)
        last_refreshed = datetime.fromtimestamp(
            PRICES_PATH.stat().st_mtime, tz=timezone.utc).astimezone()
        through = None
        final = panel[final_mask(panel).to_numpy()] if len(panel) else panel
        if len(final):
            through = min(final["date"].max(), pd.Timestamp(latest_completed_session()))
        return {
            "data_through": str(through.date()) if through is not None else None,
            "last_refreshed": last_refreshed.isoformat(timespec="seconds"),
            "symbol_count": int(panel["symbol"].nunique()),
        }

    def invalidate(self) -> None:
        with self._memo_lock:
            self._generation += 1
            self._memo.clear()

    def _latest_expected_close(self) -> pd.Timestamp:
        """Most recent session whose close should be cached (tz-naive date).

        Calendar-aware (NYSE holidays) and 16:35 ET-cutoff, the same
        definition the alert job and close_prices() use.
        """
        return pd.Timestamp(latest_completed_session())

    def is_stale(self) -> bool:
        """True when the price cache lags the latest expected trading-day close."""
        through = self.prices_status()["data_through"]
        return through is None or pd.Timestamp(through) < self._latest_expected_close()

    def refresh_if_stale(self) -> bool:
        """Refresh only when the cache is behind; returns whether it refreshed."""
        if self.is_stale():
            self.refresh_prices()
            return True
        return False

    def _cached(self, key: str, fn):
        """Memoize per price-cache state. Requests and jobs share this object
        across threads: a value computed while a refresh landed is returned
        to its caller but never stored, so it can't outlive the data it was
        computed from (e.g. feed the daily alert the previous session's
        targets)."""
        with self._memo_lock:
            if key in self._memo:
                return self._memo[key]
            generation = self._generation
        value = fn()
        with self._memo_lock:
            if self._generation == generation:
                self._memo.setdefault(key, value)
        return value

    def close_prices(self) -> pd.DataFrame:
        """Closes through the latest *completed* session only.

        During market hours Yahoo returns today's partial bar; a daily-close
        model fed that bar would flip regimes and targets on intraday noise
        (and the alert job would treat a half-day as a session). Partial
        rows stay in the parquet cache and are overwritten by the next refresh.
        Rows are also restricted to the market symbol's trading days, and only
        final closes are read: a quote cached intraday never becomes "the
        close" just because the clock passed 16:35 (core.data.final_mask).
        """
        def compute():
            close = load_close_prices(PRICES_PATH, final_only=True)
            close = close.loc[: pd.Timestamp(latest_completed_session())]
            # exchange calendar only: a weekend-trading proxy (BTC-USD for IBIT)
            # then gets Friday->Monday returns, exactly like the ETF it stands for
            if self.cfg.market_symbol in close:
                close = close[close[self.cfg.market_symbol].notna()]
            return close
        return self._cached("close", compute)

    def returns(self) -> pd.DataFrame:
        return self._cached("returns", lambda: daily_returns(self.close_prices()))

    def rf_annual(self) -> float:
        """The T-bill yield from a *final* quote on or before the signal
        session — never the next morning's partial row."""
        try:
            series = self.close_prices()[self.cfg.risk_free_symbol].dropna()
        except (KeyError, FileNotFoundError):
            return 0.0
        return float(series.iloc[-1]) / 100.0 if len(series) else 0.0

    def rf_daily(self) -> float:
        return (1 + self.rf_annual()) ** (1 / TRADING_DAYS) - 1

    def hurdle_daily(self) -> float:
        """The max-Sharpe optimizer's daily hurdle: cfg.hurdle_rate_annual, the
        fixed rate every backtest used (DESIGN.md 12.9), or the T-bill yield
        (rf_daily) when that is None. Orders are ranked against it too;
        displayed Sharpe ratios use rf_daily."""
        annual = self.cfg.hurdle_rate_annual
        if annual is None:
            return self.rf_daily()
        return (1 + annual) ** (1 / TRADING_DAYS) - 1

    def cash(self) -> float:
        """Cash balance persisted in the ledger (shared by browser and jobs):
        never below $0 — what buys recorded beyond it cost is owed beside it,
        and the value and the sizing count the two together (net_cash)."""
        return self.ledger.cash

    def cash_position(self, cash: float | None = None) -> tuple[float, float]:
        """(cash, owed) the portfolio is valued and sized from: the ledger's,
        read together — or ``cash`` given (a what-if), your brokerage's, with
        nothing owed, as setting the cash settles what's owed."""
        return (float(cash), 0.0) if cash is not None else self.ledger.cash_position()

    def net_cash(self, cash: float | None = None) -> float:
        """The cash less what's owed — below $0 while buys recorded beyond
        the cash are owed for: what the portfolio's value counts, and what
        orders' buys may spend besides their sells, which pay what's owed
        before they fund a buy."""
        held, owed = self.cash_position(cash)
        return held - owed

    def decision_symbols(self) -> set[str]:
        """Everything a trade decision reads a price for: the market and the
        optimizer's universe (which includes every held position it sizes).
        Holdings outside the strategy are never priced into orders, so a halt
        or missing quote there must not hold back the alert."""
        model = self.model_symbols()
        symbols = set(model) | {self.cfg.market_symbol}
        # the series the models actually read: a proxy (BTC-USD for IBIT) too
        symbols |= {p for p in map(self._proxy, model) if p}
        if self.cfg.market_blend > 0:   # the core sleeve is ordered even off-model
            symbols.add(self.cfg.market_blend_symbol)
        return symbols

    def missing_closes(self, session: pd.Timestamp) -> list[str]:
        """Decision symbols without a final close for ``session``.

        A symbol that printed in the previous few sessions must print this one
        too; one that hasn't traded lately (halted, delisted) can't block the
        alert forever — unless it is only quiet because its refreshed history is
        being refused (the cache is kept as is). Prices are never
        forward-filled into a decision.
        """
        close = self.close_prices()
        recent = close.loc[:session].tail(6)
        symbols = sorted(self.decision_symbols())
        # the T-bill quote feeds the orders as the optimizer's hurdle without
        # a fixed rate (hurdle_rate_annual: null), and through the GBT
        # forecaster's term spread (forecast_source: gbt); otherwise it sets
        # only the displayed Sharpe ratios
        tbill_read = (self.cfg.hurdle_rate_annual is None
                      or self.cfg.forecast_source == "gbt")
        # quiet because of us, not halted (disputed_closes): its cached
        # prices, this session's included, aren't taken
        asked = [*symbols, self.cfg.risk_free_symbol] if tbill_read else symbols
        disputed = set(self.disputed_closes(asked, session))

        # a model's proxy series (BTC-USD for IBIT), with the wrappers it stands for
        wrappers: dict[str, list[str]] = {}
        for w in self.model_symbols():
            if p := self._proxy(w):
                wrappers.setdefault(p, []).append(w)
        missing = []
        for sym in symbols:
            if sym in disputed:
                missing.append(sym)
                continue
            if sym not in recent:
                missing.append(sym)
                continue
            col = recent[sym]
            today = col.get(session)
            if today is None or pd.isna(today):
                # quiet for the whole window reads as halted — but not a proxy
                # a wrapper still trades on: its model would read stale data
                live_wrapper = any(w in recent and recent[w].notna().any()
                                   for w in wrappers.get(sym, []))
                if col.iloc[:-1].notna().any() or live_wrapper:
                    missing.append(sym)
        # ...where it does, a disputed quote is unusable (its session close
        # isn't required: bond holidays)
        if tbill_read and self.cfg.risk_free_symbol in disputed:
            missing.append(self.cfg.risk_free_symbol)
        return missing

    def disputed_closes(self, symbols, session: pd.Timestamp) -> list[str]:
        """Of ``symbols``, those whose cached closes are disputed as of
        ``session``: the provider's refreshed history is refused (the cache
        keeps the symbol's rows as they were — a close it corrected since
        included) while it still prints the symbol, its newest bar within the
        halted rule's window (the six sessions through ``session``). None of
        their cached closes is taken meanwhile: not for a decision
        (missing_closes), nor as a fill price (jobs._fate). One glitchy
        refresh (a short or failed download) doesn't release one; a provider
        silent through that whole window (delisted) disputes nothing."""
        refused = refused_histories(PRICES_PATH)
        asked = {s for s in symbols if s in refused}
        if not asked:
            return []
        recent = self.close_prices().loc[:session].tail(6)
        window = recent.index[0].date().isoformat() if len(recent) else ""
        return sorted(s for s in asked if str(refused[s].get("last", "")) >= window)

    def refused_histories(self) -> dict[str, str]:
        """Why a symbol's refreshed price history is being refused, if it is:
        its cached prices are kept, so it gets no new closes meanwhile."""
        return {sym: _refusal(entry) for sym, entry in refused_histories(PRICES_PATH).items()}

    def stuck_prices(self) -> dict[str, str]:
        """Refused histories only the user can resolve (by rebuilding the
        cache): whatever the symbol, these never resolve on their own."""
        return {sym: _refusal(entry) for sym, entry in refused_histories(PRICES_PATH).items()
                if entry.get("manual")}

    def latest_session(self) -> pd.Timestamp | None:
        """Date of the newest market bar in the cache."""
        rets = self.returns()
        if self.cfg.market_symbol not in rets:
            return None
        series = rets[self.cfg.market_symbol].dropna()
        return series.index[-1] if len(series) else None

    def _asset_series(self, symbol: str) -> pd.Series:
        """The symbol's returns — or its proxy's (e.g. BTC-USD for IBIT)."""
        return self.returns()[self._proxy(symbol) or symbol].dropna()

    # ---------------------------------------------------------------- regimes

    # ------------------------------------------------- walk-forward vintages

    def _vintage_store(self, name: str) -> VintageStore:
        return VintageStore(MODELS_DIR / "vintages", name, settings_key(self.cfg))

    def _training_window(self, series: pd.Series) -> pd.Series:
        """The data the backtest fits and infers on: from cfg.train_start."""
        return series.loc[self.cfg.train_start:] if self.cfg.train_start else series

    def _boundaries(self) -> pd.DatetimeIndex:
        """Yearly refit dates, anchored like the backtest's (market series)."""
        def compute():
            mkt = self._training_window(self.returns()[self.cfg.market_symbol].dropna())
            return refit_boundaries(mkt.index)
        return self._cached("boundaries", compute)

    def _stitched(self, name: str, series: pd.Series, fit_missing: bool = False):
        return stitched_probs(self._training_window(series), self._boundaries(), self.cfg,
                              store=self._vintage_store(name), fit_missing=fit_missing)

    def ensure_vintages(self, symbols: list[str] | None = None, n_jobs: int = -1,
                        refit_all: bool = False) -> dict:
        """Fit any missing vintages (market + universe); the refit job's work.

        Returns {name: True (ready) | False (too little history) | None (the
        fit failed)}; a symbol with no cached prices is absent. Every series
        that can be fitted is, whatever happens to the others — including a
        worker process dying (the pool's survivors are kept, the rest are
        fitted in-process). ``refit_all`` discards existing vintages first
        (``pfm refit``: after a data correction or a model-code change).
        """
        import os
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from concurrent.futures.process import BrokenProcessPool

        if symbols is None:
            uni = self.universe()
            symbols = list(uni[uni["status"] != "retired"]["symbol"])
        jobs = [(self.cfg.market_symbol,
                 self.returns()[self.cfg.market_symbol].dropna())]
        for sym in symbols:
            try:
                jobs.append((sym, self._asset_series(sym)))
            except KeyError:
                logging.getLogger("pfm.services").warning(
                    "no prices cached for %s%s: not fitted", sym,
                    f" (proxy {self._proxy(sym)})" if self._proxy(sym) else "")
        args = [(name, self._training_window(series), self._boundaries(), self.cfg,
                 str(MODELS_DIR / "vintages"), refit_all) for name, series in jobs]
        workers = (os.cpu_count() or 1) if n_jobs == -1 else max(n_jobs, 1)
        done: dict = {}
        if workers > 1 and len(args) > 1:
            try:
                with ProcessPoolExecutor(min(workers, len(args))) as pool:
                    for future in as_completed([pool.submit(_fit_vintages, a) for a in args]):
                        name, ok = future.result()
                        done[name] = ok
            except BrokenProcessPool:
                logging.getLogger("pfm.services").exception(
                    "vintage worker died; fitting the rest in-process")
        for a in args:
            if a[0] not in done:
                # in-process; a refit_all already cleared what the pool reached
                name, ok = _fit_vintages(a[:-1] + (False,) if a[0] in done else a)
                done[name] = ok
        self.invalidate()
        return done

    def _market_probs(self) -> pd.DataFrame | None:
        """Stitched online market regime path (None until vintages exist)."""
        def compute():
            series = self.returns()[self.cfg.market_symbol].dropna()
            return self._stitched(self.cfg.market_symbol, series)
        return self._cached("market_probs", compute)

    def market_regime(self) -> dict | None:
        probs = self._market_probs()
        if probs is None:
            return None
        current = probs.iloc[-1]
        history = probs.tail(252).round(4).copy()
        history.index = history.index.strftime("%Y-%m-%d")
        return {
            "as_of": str(probs.index[-1].date()),
            "regime": str(current.idxmax()),
            "probabilities": current.round(4).to_dict(),
            "history": history.rename_axis("date").reset_index().to_dict(orient="records"),
        }

    def _proxy(self, symbol: str) -> str | None:
        uni = self.universe().set_index("symbol")
        proxy = uni.loc[symbol, "proxy_symbol"] if symbol in uni.index else None
        return proxy if isinstance(proxy, str) and proxy else None

    def _asset_probs(self, symbol: str) -> pd.DataFrame | None:
        """Stitched online regime path for one asset — the same walk-forward
        vintages the backtest conditions on. None until they're fitted."""
        def compute():
            try:
                series = self._asset_series(symbol)
            except KeyError:
                return None
            return self._stitched(symbol, series)
        return self._cached(f"asset_probs:{symbol}", compute)

    def asset_regimes(self) -> list[dict]:
        def compute():
            rows = []
            for _, asset in self.universe().iterrows():
                sym = asset["symbol"]
                row = {"symbol": sym, "category": asset["category"],
                       "status": asset["status"], "p_bear": None, "p_bear_prev": None,
                       "p_bear_forecast": None, "p_bear_gbt": None,
                       "forecast_source": None}
                probs = self._asset_probs(sym) if asset["status"] != "retired" else None
                if probs is not None and len(probs):
                    row["p_bear"] = round(float(probs["bear"].iloc[-1]), 4)
                    if len(probs) > 1:
                        row["p_bear_prev"] = round(float(probs["bear"].iloc[-2]), 4)
                    if (MODELS_DIR / f"{sym}_gbt.joblib").exists():
                        row["p_bear_gbt"] = self._gbt_forecast(
                            sym, self._asset_series(sym), probs)
                    if self.cfg.forecast_source == "gbt" and row["p_bear_gbt"] is not None:
                        row["p_bear_forecast"] = row["p_bear_gbt"]
                        row["forecast_source"] = "gbt"
                    else:
                        row["p_bear_forecast"] = row["p_bear"]
                        row["forecast_source"] = "persistence"
                rows.append(row)
            return rows
        return self._cached("asset_regimes", compute)

    def _gbt_forecast(self, symbol: str, series: pd.Series, probs: pd.DataFrame) -> float | None:
        from core.regimes import compute_features

        try:
            forecaster = RegimeForecaster.load(MODELS_DIR / f"{symbol}_gbt.joblib")
            feats = compute_features(series, self.cfg.feature_halflives).join(probs)
            covariates = self._market_covariates()
            if covariates is not None:
                feats = feats.join(covariates, how="inner")
            latest = feats[forecaster.feature_names].dropna().tail(1)
            if latest.empty:
                return None
            return round(float(forecaster.predict_bear_proba(latest).iloc[0]), 4)
        except (KeyError, ValueError):
            return None

    def _market_covariates(self) -> pd.DataFrame | None:
        def compute():
            mkt_probs = self._market_probs()
            if mkt_probs is None:
                return None
            close, rets = self.close_prices(), self.returns()
            cols = {"mkt_p_bear": mkt_probs["bear"]}
            if self.cfg.vix_symbol in close:
                cols["vix"] = close[self.cfg.vix_symbol]
                cols["vix_chg_5d"] = close[self.cfg.vix_symbol].diff(5)
            if "^TNX" in close and self.cfg.risk_free_symbol in close:
                cols["term_spread"] = close["^TNX"] - close[self.cfg.risk_free_symbol]
            if "HYG" in rets and "LQD" in rets:
                cols["credit_proxy"] = (rets["HYG"].rolling(21).sum()
                                        - rets["LQD"].rolling(21).sum())
            cols["spx_mom_63d"] = rets[self.cfg.market_symbol].rolling(63).sum()
            return pd.DataFrame(cols)
        return self._cached("covariates", compute)

    # -------------------------------------------------------------- estimates

    def estimates(self) -> dict | None:
        """mu/sigma mixtures plus per-regime pieces for risk metrics."""
        def compute():
            symbols = self.model_symbols()
            if not symbols:
                return None
            forecasts = {r["symbol"]: r for r in self.asset_regimes()}
            mu, vol = {}, {}
            regime_mu_rows: dict[str, dict] = {"bull": {}, "bear": {}}
            regime_vol_rows: dict[str, dict] = {"bull": {}, "bear": {}}
            for sym in symbols:
                series = self._asset_series(sym)
                # online path, as in the backtest: a smoothed (hindsight) path
                # puts every crash day in "bear" and overstates the bull/bear
                # mean spread ~7x vs what the backtest validated
                probs = self._asset_probs(sym)
                cond = regime_conditional_moments(
                    series, probs, self.cfg.ewma_halflife_days, self.cfg.mean_shrinkage,
                    self.cfg.mean_halflife_days, self.cfg.regime_lag_days)
                p_bear = forecasts[sym]["p_bear_forecast"]
                if p_bear is None:
                    p_bear = float(probs["bear"].iloc[-1])
                p_now = pd.Series({"bull": 1 - p_bear, "bear": p_bear})
                mu[sym], vol[sym] = mixture_moments(cond, p_now)
                for regime in ("bull", "bear"):
                    regime_mu_rows[regime][sym] = cond.loc[regime, "mu"]
                    regime_vol_rows[regime][sym] = cond.loc[regime, "sigma"]

            mkt_probs = self._market_probs()
            mkt_probs_now = (mkt_probs.iloc[-1] if mkt_probs is not None
                             else pd.Series({"bull": 1.0, "bear": 0.0}))
            rets = self.returns()[symbols]

            regime_corrs, regime_cov = {}, {}
            for regime in ("bull", "bear"):
                cond_probs = (mkt_probs[regime].shift(self.cfg.regime_lag_days)
                              if mkt_probs is not None
                              else pd.Series(1.0, index=rets.index))
                regime_corrs[regime] = regime_corr_matrix(
                    rets, cond_probs, self.cfg.ewma_halflife_days, self.cfg.corr_shrinkage)
                regime_cov[regime] = regime_covariance(
                    regime_corrs[regime], pd.Series(regime_vol_rows[regime]))

            dominant = str(mkt_probs_now.idxmax())
            sigma = regime_covariance(regime_corrs[dominant], pd.Series(vol))
            return {
                "mu": pd.Series(mu),
                "sigma": sigma,
                "regime_asset_mu": pd.DataFrame(regime_mu_rows).T,
                "regime_cov": regime_cov,
                "market_probs_now": mkt_probs_now,
            }
        return self._cached("estimates", compute)

    def never_hold(self) -> list[str]:
        """Modeled symbols the optimizer never holds (cfg.never_hold_categories).

        They stay in the estimates, so a held position counts as part of the
        strategy and its zero target sells it, rather than leaving it outside
        the strategy as exclude_categories would."""
        return never_hold_symbols(self.cfg, self.universe().to_dict("records"))

    def optimal(self) -> dict | None:
        def compute():
            est = self.estimates()
            if est is None:
                return None
            never = set(self.never_hold())
            allowed = [s for s in est["mu"].index if s not in never]
            mu, sigma = est["mu"][allowed], est["sigma"].loc[allowed, allowed]
            if self.cfg.objective == "target_vol":
                weights = max_return_target_vol(
                    mu, sigma, self.cfg.target_vol_annual / np.sqrt(TRADING_DAYS),
                    self.cfg.max_weight)
            else:
                weights = max_sharpe_long_only(mu, sigma, self.hurdle_daily(), self.cfg.max_weight)
            if weights is None:
                weights = pd.Series({self.cfg.cash_symbol: 1.0})
            weights = weights.reindex(est["mu"].index, fill_value=0.0)
            weights = apply_market_blend(
                weights, self.cfg.market_blend, self.cfg.market_blend_symbol)
            stats = portfolio_stats(weights, est["mu"], est["sigma"], self.rf_daily())
            return {
                "as_of": str(self.returns().index[-1].date()),
                "computed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "weights": weights.round(6).to_dict(),
                "top10": weights.sort_values(ascending=False).head(10).round(4).to_dict(),
                "stats": _annualize(stats["mu"], stats["vol"], self.rf_daily()),
            }
        return self._cached("optimal", compute)

    # -------------------------------------------------------------- portfolio

    def latest_prices(self) -> pd.Series:
        """Each symbol's last close (forward-filled): for valuing holdings."""
        return self.close_prices().ffill().iloc[-1]

    def session_prices(self) -> pd.Series:
        """Closes on the newest session only, NaN where a symbol didn't print:
        what orders are priced from — never a forward-filled stale close."""
        close = self.close_prices()
        return close.iloc[-1] if len(close) else pd.Series(dtype=float)

    def current_weights(self, cash: float | None = None) -> tuple[pd.Series, float]:
        """Weights of the holdings marked to market, beside ``cash`` — by
        default the ledger's, less what's owed (net_cash)."""
        cash = self.net_cash() if cash is None else cash
        return market_value_weights(self.ledger.positions(), self.latest_prices(), cash)

    def portfolio_summary(self, cash: float | None = None) -> dict:
        """What the portfolio is worth: the holdings at their latest close
        plus the cash less what's owed (net_cash). ``cash`` is the cash as
        the ledger holds it, ``cash_owed`` beside it."""
        held, owed = self.cash_position(cash)
        cash = held - owed
        positions = self.ledger.positions()
        prices = self.latest_prices()
        holdings = []
        for row in positions.itertuples(index=False):
            price = float(prices.get(row.symbol, float("nan")))
            holdings.append({
                "symbol": row.symbol, "quantity": row.quantity, "avg_cost": row.avg_cost,
                "price": price, "value": price * row.quantity,
                "unrealized_pnl": (price - row.avg_cost) * row.quantity,
            })
        total_value = sum(h["value"] for h in holdings) + cash

        stats = regime_stats = None
        if holdings and total_value > 0:
            weights, _ = self.current_weights(cash)
            est = self.estimates()
            if est is not None and not weights.reindex(est["mu"].index).fillna(0).empty:
                w = weights.reindex(est["mu"].index).fillna(0.0)
                if w.sum() > 0:
                    s = portfolio_stats(w / w.sum(), est["mu"], est["sigma"], self.rf_daily())
                    regime_stats = _annualize(s["mu"], s["vol"], self.rf_daily())
            port_ret = self._portfolio_returns(weights)
            if len(port_ret) > 60:
                two_yr = port_ret.tail(2 * TRADING_DAYS)
                stats = _annualize(two_yr.mean(), two_yr.std(), self.rf_daily())

        realized = self.ledger.realized_pnl()
        return {
            "total_value": total_value,
            "cash": held,
            "cash_owed": owed,
            "holdings": holdings,
            "stats_regime_aware": regime_stats,
            "stats_trailing_2y": stats,
            "realized": {
                "total": float(realized["pnl"].sum()) if len(realized) else 0.0,
                "short_term": float(realized.loc[realized["term"] == "short", "pnl"].sum())
                if len(realized) else 0.0,
                "long_term": float(realized.loc[realized["term"] == "long", "pnl"].sum())
                if len(realized) else 0.0,
                "trades": realized.tail(50).to_dict(orient="records"),
            },
            "snapshots": self.ledger.snapshots().to_dict(orient="records"),
        }

    def _portfolio_returns(self, weights: pd.Series) -> pd.Series:
        rets = self.returns().reindex(columns=weights.index).fillna(0.0)
        return (rets @ weights.to_numpy()).dropna()

    # ------------------------------------------------------------------- risk

    def risk(self, cash: float | None = None) -> dict | None:
        cash = self.net_cash(cash)
        est = self.estimates()
        if est is None:
            return None
        out: dict = {"levels": [], "as_of": str(self.returns().index[-1].date())}

        portfolios: dict[str, pd.Series] = {}
        opt = self.optimal()
        if opt:
            portfolios["optimal"] = pd.Series(opt["weights"])
        try:
            current, _ = self.current_weights(cash)
            if not current.empty:
                portfolios["current"] = current / current.sum()
        except ValueError:
            pass

        for alpha in VAR_LEVELS:
            for horizon in VAR_HORIZONS:
                row = {"alpha": alpha, "confidence": 1 - alpha, "horizon_days": horizon}
                for name, weights in portfolios.items():
                    w = weights.reindex(est["regime_asset_mu"].columns).fillna(0.0)
                    if w.sum() <= 0:
                        continue
                    w = w / w.sum()
                    mix = portfolio_mixture_var_cvar(
                        w, est["regime_asset_mu"], est["regime_cov"],
                        est["market_probs_now"], alpha, horizon)
                    hist = historical_var_cvar(
                        self._portfolio_returns(w), alpha, horizon_days=horizon)
                    row[name] = {
                        "var_mixture": round(mix["var"], 6),
                        "cvar_mixture": round(mix["cvar"], 6),
                        "var_historical": round(hist["var"], 6),
                        "cvar_historical": round(hist["cvar"], 6),
                    }
                out["levels"].append(row)
        return out

    # -------------------------------------------------------------- execution

    def suggestions(self, cash: float | None = None) -> dict:
        """Trades that move the strategy sleeve to target, under the configured
        trade rule — the same whether-to-trade logic the backtest replays.

        The strategy sleeve = cash + holdings in the model universe. Holdings
        outside it (no fitted model) are reported as ``unmanaged`` and never
        traded or used to fund buys. The cash is less what buys recorded
        beyond it are owed for (net_cash; ``cash`` is the cash as the ledger
        holds it, ``cash_owed`` beside it): it comes off the capital, and the
        sells pay it before they fund a buy.
        """
        held, owed = self.cash_position(cash)
        cash = held - owed
        opt = self.optimal()
        est = self.estimates()
        # orders execute in the session after the newest close (tomorrow, for
        # an after-close alert): PDT is judged as of that session
        try:
            last = self.latest_session()
        except (FileNotFoundError, KeyError):   # no price cache yet
            last = None
        as_of = str(next_trading_day(last.date()) if last is not None
                    else pd.Timestamp.today().date())
        status = pdt_status(self.ledger, as_of, self.cfg.pdt_day_trade_budget,
                            self.cfg.pdt_window_business_days)
        result = {
            "pdt": {"used": status.used, "budget": status.budget,
                    "remaining": status.remaining, "expirations": status.expirations},
            "trade_rule": self.cfg.trade_rule,
            "action": "hold",
            "trades": [],
            "unmanaged": [],
            "capital": 0.0,
            "cash": held,
            "cash_owed": owed,
        }
        if opt is None or est is None:
            return result

        prices = self.session_prices()
        qty = self.ledger.positions().set_index("symbol")["quantity"]
        values = qty * prices.reindex(qty.index)
        managed = set(est["mu"].index)
        # a strategy asset that didn't print this session (halted, delisted):
        # no order and no part in the sizing, rather than a stale price
        result["unpriced"] = sorted(s for s in managed if not prices.get(s, 0) > 0)
        for sym, value in values.items():
            if sym not in managed:
                result["unmanaged"].append({
                    "symbol": sym, "quantity": float(qty[sym]),
                    "value": None if pd.isna(value) else round(float(value), 2)})
        sleeve = values[values.index.isin(managed)].dropna()
        capital = float(sleeve.sum()) + cash
        result["capital"] = round(capital, 2)
        if capital <= 0:
            return result

        current = (sleeve / capital).rename("weight")
        target = pd.Series(opt["weights"])
        decision = smart_trade_decision(
            current, target, est["mu"], self.cfg.assumed_cost_bps,
            self.cfg.forecast_horizon_days)
        smart = "smart" in self.cfg.trade_rule
        result["smart_rule"] = {
            "enabled": smart,
            "verdict": "rebalance" if decision["trade"] else "hold",
            "expected_gain_bps": round(decision["expected_gain"] * 1e4, 1),
            "cost_bps": round(decision["cost"] * 1e4, 1),
            "net_benefit_bps": round(decision["net_benefit"] * 1e4, 1),
            "horizon_days": decision["horizon_days"],
        }
        band = self.cfg.no_trade_band if "band" in self.cfg.trade_rule else 0.0
        trades = suggest_trades(current, target, capital, est["mu"], est["sigma"],
                                self.hurdle_daily(), band)
        trades = trades[trades["dollars"].abs() >= self.cfg.min_trade_dollars]

        # sells first: on a cash account the proceeds fund the buys
        trades = trades.assign(_sell=trades["side"] == "sell").sort_values(
            ["_sell", "priority"], ascending=[False, False])
        orders = []
        for sym, row in trades.iterrows():
            price = float(prices.get(sym, float("nan")))
            if not price > 0:
                continue
            qty_trade = abs(row["dollars"]) / price
            check = ({"allowed": True, "is_day_trade": False, "reason": ""}
                     if row["side"] == "buy"
                     else check_sell(self.ledger, sym, qty_trade, as_of,
                                     self.cfg.pdt_day_trade_budget,
                                     self.cfg.pdt_window_business_days))
            orders.append({
                "symbol": sym, "side": row["side"],
                "dollars": round(float(row["dollars"]), 2),
                "quantity": round(float(qty_trade), 6),
                "price": round(price, 4),
                "current_weight": round(float(row["current_weight"]), 4),
                "target_weight": round(float(row["target_weight"]), 4),
                "marginal_sharpe": round(float(row["marginal_sharpe"]), 4),
                "pdt": check,
            })
        # band filtering can keep a buy while dropping the sells that funded it:
        # never suggest spending more than cash + the sells that will execute
        # (the cash less what's owed: the sells cover a deficit before any buy)
        orders, funding = fund_buys(orders, cash, self.cfg.min_trade_dollars)
        result["funding"] = funding
        for o in orders:
            if o["side"] == "buy" and funding["scale"] < 1.0:   # the weight it reaches
                o["target_weight"] = round(o["current_weight"] + o["dollars"] / capital, 4)
        result["wanted_trade"] = bool(decision["trade"] if smart else True)
        # a list of nothing but PDT-blocked sells is not a rebalance
        executable = any(o["side"] == "buy" or o["pdt"]["allowed"] for o in orders)
        rebalance = result["wanted_trade"] and executable
        result["action"] = "rebalance" if rebalance else "hold"
        result["trades"] = [{**o, "actionable": rebalance} for o in orders]
        return result

    def tactic(self, spread_bps: float, urgent: bool, vol_spike: bool = False,
               now: datetime | None = None) -> dict:
        """The tactic for an order placed now: in today's window, which ends
        before today's close (1 pm on early-close days), if the market opens."""
        now = (now or datetime.now(ET)).astimezone(ET)
        today = now.date()
        close = session_close(today) if is_trading_day(today) else None
        return recommend_tactic(spread_bps, urgent, now.time(), vol_spike, session_close=close)
