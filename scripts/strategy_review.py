"""Reproduce the 2026-12 strategy review (DESIGN.md section 12).

Every experiment is a walk-forward backtest through the same engine and
pipeline the sweeps use, with fills one session after the signal (what an
after-close email acted on the next day achieves) and Sharpe in excess of the
T-bill rate (^IRX).

    python scripts/strategy_review.py                 # every group (~10-20 min cold)
    python scripts/strategy_review.py conditioning universe

Groups:
  conditioning  bull-bear mean spread under same-day / lagged / smoothed regimes
  estimation    shrinkage, lagged conditioning, mean halflife (2014-2026)
  universe      ETF additions/removals; single stocks ex-ante vs hindsight
  execution     cadence, trade-rule band, fill delay, trigger
  robustness    regime-model training start; 2007-2026 incl. the GFC
  gbt           walk-forward GBT regime forecasts vs persistence

Writes data/backtests/strategy_review.csv. Regime paths are cached per setup in
data/backtests/review_paths/ (delete to recompute).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd

from core.backtest import (
    make_regime_target_fn,
    make_regime_trigger_fn,
    precompute_regime_paths,
    rebalance_dates,
    run_backtest,
)
from core.config import DATA_DIR, PRICES_PATH, load_strategy_config, load_universe_seed
from core.data import daily_returns, load_close_prices, update_price_cache
from core.estimates import regime_conditional_moments
from core.execution import make_smart_rule_fn
from core.regimes import AssetRegimeModel

DATA_START, BT_START, LAG, COST_BPS = "2008-01-01", "2014-01-01", 1, 5.0
RF_DAILY_HURDLE = (1 + 0.025) ** (1 / 252) - 1
SECTORS = ["XLK", "XLF", "XLE", "XLI", "XLY", "XLB"]
FACTORS = ["MTUM", "QUAL", "VLUE", "SPLV"]
BONDS_X = ["IEI", "SHY", "EMB"]
# the 15 largest US companies by market cap at end-2013 — chosen without
# knowledge of 2014-2026, unlike a list of today's holdings
EXANTE_2013 = ["AAPL", "XOM", "GOOGL", "MSFT", "BRK-B", "GE", "JNJ", "WFC", "WMT", "CVX",
               "JPM", "PG", "IBM", "PFE", "VZ"]
# the configuration the review started from (strategy.yaml now holds its outcome);
# sections 12.2-12.5 vary one thing at a time from here
PRE_REVIEW = {"max_weight": 0.30, "no_trade_band": 0.02, "trade_rule": "smart",
              "forecast_horizon_days": 5, "rebalance_frequency": "weekly"}
OUT = DATA_DIR / "backtests"
ROWS: list[dict] = []


class Data:
    def __init__(self):
        cfg = load_strategy_config()
        seed = load_universe_seed()
        self.final = cfg                       # strategy.yaml: the adopted package
        self.cfg = replace(cfg, **PRE_REVIEW)  # baseline for one-at-a-time tests
        self.etfs = [a["symbol"] for a in seed if a["category"] != "stock"]
        self.live_stocks = [a["symbol"] for a in seed if a["category"] == "stock"]
        needed = set(self.etfs + self.live_stocks + SECTORS + FACTORS + BONDS_X + EXANTE_2013)
        covariates = {cfg.market_symbol, cfg.risk_free_symbol, cfg.vix_symbol, "^TNX"}
        update_price_cache(sorted(needed | covariates), PRICES_PATH)
        self.close = load_close_prices(PRICES_PATH)
        mkt_days = self.close[cfg.market_symbol].dropna().index
        self.close = self.close.loc[mkt_days]   # exchange calendar
        irx = self.close[cfg.risk_free_symbol].ffill()
        self.rf_irx = ((1 + irx / 100) ** (1 / 252) - 1).shift(1).fillna(0.0)
        # sections 12.2-12.5 deduct BIL's realized return, 12.6 the ^IRX yield
        self.rf_bil = self.close["BIL"].pct_change().fillna(0.0)
        self.rf = self.rf_bil

    def returns(self, symbols, start=DATA_START) -> pd.DataFrame:
        syms = [s for s in symbols if s in self.close]
        return daily_returns(self.close[syms]).loc[start:].dropna(how="all")

    def market(self, start=DATA_START) -> pd.Series:
        return daily_returns(self.close[[self.cfg.market_symbol]])[self.cfg.market_symbol] \
            .loc[start:].dropna()

    def paths(self, rets, mkt, cfg):
        key = json.dumps({"s": list(rets.columns), "a": str(rets.index[0].date()),
                          "b": str(rets.index[-1].date()), "l": cfg.jump_penalty,
                          "h": list(cfg.feature_halflives)}, sort_keys=True)
        f = OUT / "review_paths" / f"{hashlib.md5(key.encode()).hexdigest()[:12]}.joblib"
        if f.exists():
            return joblib.load(f)
        paths = precompute_regime_paths(rets, mkt, cfg, "YS", n_jobs=-1)
        f.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(paths, f)
        return paths


def backtest(d: Data, group: str, label: str, rets, mkt, paths, cfg=None, start=BT_START,
             lag=LAG, frequency=None, trigger=None, forecast_fn=None, periods=None):
    cfg = cfg or d.cfg
    cache: dict = {}
    target = make_regime_target_fn(rets, mkt, cfg, rf_daily=RF_DAILY_HURDLE, paths=paths,
                                   estimates_cache=cache, forecast_fn=forecast_fn)
    bt = rets.loc[start:]
    use_trigger = cfg.regime_trigger_enabled if trigger is None else trigger
    trig = (make_regime_trigger_fn(paths[0], cfg.regime_trigger_threshold,
                                   cfg.regime_trigger_consecutive_closes)
            if use_trigger else None)
    filt = (make_smart_rule_fn(cache, cfg.assumed_cost_bps, cfg.forecast_horizon_days)
            if "smart" in cfg.trade_rule else None)
    res = run_backtest(bt, target, rebalance_dates(bt.index, frequency or cfg.rebalance_frequency),
                       trigger_fn=trig, cost_bps=COST_BPS,
                       no_trade_band=cfg.no_trade_band if "band" in cfg.trade_rule else 0.0,
                       rebalance_filter=filt, execution_lag_days=lag, risk_free=d.rf)
    for name, (a, b) in (periods or {"": (start, None)}).items():
        eq = res.equity.loc[a:b]
        eq = eq / eq.iloc[0]
        r = eq.pct_change().dropna()
        ex = r - d.rf.reindex(r.index).fillna(0.0)
        yrs = len(r) / 252
        rb = res.rebalances
        if len(rb):
            mask = rb["date"] >= pd.Timestamp(a)
            if b is not None:
                mask &= rb["date"] <= pd.Timestamp(b)
            rb = rb[mask]
        row = {"group": group, "label": label + (f" [{name}]" if name else ""),
               "cagr": eq.iloc[-1] ** (1 / yrs) - 1, "vol": r.std() * np.sqrt(252),
               "sharpe_excess": ex.mean() / ex.std() * np.sqrt(252),
               "max_dd": (eq / eq.cummax() - 1).min(),
               "turnover_per_year": rb["turnover"].sum() / yrs if len(rb) else 0.0,
               "trade_days_per_year": len(rb) / yrs}
        ROWS.append(row)
        print(f"  {row['label']:<44} cagr={row['cagr']:6.1%} sharpeEx={row['sharpe_excess']:5.2f}"
              f" dd={row['max_dd']:6.1%} turn={row['turnover_per_year']:4.1f}"
              f" trades/yr={row['trade_days_per_year']:4.1f}", flush=True)
    return res


def conditioning(d: Data):
    """Same-day vs lagged vs smoothed regime conditioning of asset means."""
    cfg = d.cfg
    rets, mkt = d.returns(d.etfs), d.market()
    _, asset_probs = d.paths(rets, mkt, cfg)
    spreads = {"same-day (backtest)": [], "previous-day (predictive)": [],
               "smoothed (old live app)": []}
    for sym, path in asset_probs.items():
        r = rets[sym].dropna()
        same = regime_conditional_moments(r, path, 252, 0.0)
        lag = regime_conditional_moments(r, path, 252, 0.0, regime_lag_days=1)
        model = AssetRegimeModel(cfg.jump_penalty, halflives=cfg.feature_halflives).fit(r)
        smooth = regime_conditional_moments(r, model.regime_probabilities(r, online=False),
                                            252, 0.0)
        for name, cond in zip(spreads, (same, lag, smooth), strict=True):
            spreads[name].append((cond.loc["bull", "mu"] - cond.loc["bear", "mu"]) * 252)
    print("  mean bull-minus-bear annualized return spread across ETFs:")
    for name, vals in spreads.items():
        print(f"    {name:<28} {np.mean(vals):+7.1%}")
        ROWS.append({"group": "conditioning", "label": name, "bull_bear_spread": np.mean(vals)})


def estimation(d: Data):
    rets, mkt = d.returns(d.etfs), d.market()
    paths = d.paths(rets, mkt, d.cfg)
    for label, over in [("as configured", {}), ("mean_shrinkage=0.5", {"mean_shrinkage": 0.5}),
                        ("mean_shrinkage=1.0", {"mean_shrinkage": 1.0}),
                        ("regime_lag_days=1", {"regime_lag_days": 1}),
                        ("mean_halflife_days=1260", {"mean_halflife_days": 1260})]:
        backtest(d, "estimation", label, rets, mkt, paths, cfg=replace(d.cfg, **over))


def universe(d: Data):
    cfg, mkt = d.cfg, d.market()
    no_inv = [s for s in d.etfs if s not in ("SH", "PSQ")]
    variants = [("ETFs (current)", d.etfs), ("ETFs - inverse", no_inv),
                ("ETFs + sectors", d.etfs + SECTORS),
                ("ETFs - inverse + sectors + factors", no_inv + SECTORS + FACTORS),
                ("ETFs - inverse + sectors + bonds", no_inv + SECTORS + BONDS_X),
                ("ETFs + 2013 top-15 stocks (ex-ante)", d.etfs + EXANTE_2013),
                ("ETFs + today's holdings (hindsight)", d.etfs + d.live_stocks)]
    for label, syms in variants:
        rets = d.returns(syms)
        backtest(d, "universe", label, rets, mkt, d.paths(rets, mkt, cfg))


def execution(d: Data):
    rets, mkt = d.returns(d.etfs), d.market()
    paths = d.paths(rets, mkt, d.cfg)
    for label, kw in [("weekly", {"frequency": "weekly"}), ("monthly", {"frequency": "monthly"}),
                      ("trigger off", {"trigger": False}), ("trigger on", {"trigger": True}),
                      ("fill at signal close (lag 0)", {"lag": 0}),
                      ("fill 2 sessions late", {"lag": 2})]:
        backtest(d, "execution", label, rets, mkt, paths, **kw)
    for rule, band in [("smart", 0.0), ("smart_band", 0.01), ("band", 0.02)]:
        cfg = replace(d.cfg, trade_rule=rule, no_trade_band=band)
        backtest(d, "execution", f"rule={rule} band={band}", rets, mkt, paths, cfg=cfg)


def robustness(d: Data):
    d.rf = d.rf_irx
    for start in ["2003-01-01", "2005-01-01", "2008-01-01", "2010-01-01"]:
        rets, mkt = d.returns(d.etfs, start), d.market(start)
        paths = d.paths(rets, mkt, d.cfg)
        backtest(d, "robustness", f"pre-review config, trained from {start[:4]}", rets, mkt,
                 paths, cfg=d.cfg)
        backtest(d, "robustness", f"adopted config, trained from {start[:4]}", rets, mkt,
                 paths, cfg=d.final)
    periods = {"2007-2013": ("2007-01-01", "2013-12-31"), "2014-2026": ("2014-01-01", None),
               "2007-2026": ("2007-01-01", None)}
    rets, mkt = d.returns(d.etfs + ["SHY"], "2003-01-01"), d.market("2003-01-01")
    paths = d.paths(rets, mkt, d.cfg)
    for label, cfg in [("pre-review config", d.cfg), ("adopted config", d.final)]:
        backtest(d, "robustness", f"{label}, 2007-2026 incl. GFC", rets, mkt, paths,
                 cfg=replace(cfg, cash_symbol="SHY"),   # BIL launched mid-2007
                 start="2007-01-01", periods=periods)
    bt = rets.loc["2007-01-01":]
    for name, r in [("SPY", bt["SPY"]), ("60/40 SPY/IEF", 0.6 * bt["SPY"] + 0.4 * bt["IEF"])]:
        eq = (1 + r.fillna(0.0)).cumprod()
        for p, (a, b) in periods.items():
            e = eq.loc[a:b] / eq.loc[a:b].iloc[0]
            rr = e.pct_change().dropna()
            ex = rr - d.rf.reindex(rr.index).fillna(0.0)
            print(f"  {name + ' [' + p + ']':<44} cagr={e.iloc[-1] ** (252 / len(rr)) - 1:6.1%}"
                  f" sharpeEx={ex.mean() / ex.std() * np.sqrt(252):5.2f}"
                  f" dd={(e / e.cummax() - 1).min():6.1%}")
    d.rf = d.rf_bil


def gbt(d: Data):
    from core.forecasting import RegimeForecaster, build_forecast_dataset
    from core.regimes import compute_features

    cfg = d.cfg
    rets, mkt = d.returns(d.etfs), d.market()
    paths = d.paths(rets, mkt, cfg)
    c = d.close
    cov = pd.DataFrame({
        "mkt_p_bear": paths[0]["bear"], "vix": c["^VIX"], "vix_chg_5d": c["^VIX"].diff(5),
        "term_spread": c["^TNX"] - c["^IRX"],
        "credit_proxy": rets["HYG"].rolling(21).sum() - rets["LQD"].rolling(21).sum(),
        "spx_mom_63d": mkt.rolling(63).sum(),
    }).dropna()
    preds = {}
    for sym, probs in paths[1].items():
        series = rets[sym].dropna()
        feats = compute_features(series, cfg.feature_halflives)
        X, y = build_forecast_dataset(feats, probs, cfg.forecast_horizon_days, cov)
        Xall = feats.join(probs, how="inner").join(cov, how="inner")
        out = []
        for year in sorted(set(Xall.index.year)):   # years with data (not the clock's)
            if year < int(BT_START[:4]):
                continue
            train = X.index < pd.Timestamp(f"{year}-01-01") - pd.Timedelta(days=10)
            if y[train].nunique() < 2 or train.sum() < 500:
                continue
            model = RegimeForecaster(params={"n_jobs": 1}).fit(X[train], y[train])
            test = Xall[Xall.index.year == year]
            if len(test):
                out.append(model.predict_bear_proba(test))
        if out:
            preds[sym] = pd.concat(out)
    gbt_frame = pd.DataFrame(preds)

    def forecast(date, path):
        row = gbt_frame.loc[:date]
        last = row.iloc[-1] if len(row) else pd.Series(dtype=float)
        out = {}
        for sym, probs in paths[1].items():
            if sym in last and pd.notna(last[sym]):
                out[sym] = float(last[sym])
            else:  # no GBT prediction yet: persistence; assets not yet listed: skip
                hist = probs["bear"].loc[:date]
                if len(hist):
                    out[sym] = float(hist.iloc[-1])
        return pd.Series(out)

    backtest(d, "gbt", "persistence (configured)", rets, mkt, paths)
    backtest(d, "gbt", "walk-forward GBT forecasts", rets, mkt, paths, forecast_fn=forecast)


GROUPS = {"conditioning": conditioning, "estimation": estimation, "universe": universe,
          "execution": execution, "robustness": robustness, "gbt": gbt}


def main() -> None:
    warnings.filterwarnings("ignore")
    wanted = sys.argv[1:] or list(GROUPS)
    unknown = set(wanted) - set(GROUPS)
    if unknown:
        sys.exit(f"unknown group(s) {sorted(unknown)}; choose from {list(GROUPS)}")
    t0 = time.time()
    d = Data()
    for name in wanted:
        print(f"== {name} ==", flush=True)
        GROUPS[name](d)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ROWS).to_csv(OUT / "strategy_review.csv", index=False)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min -> {OUT / 'strategy_review.csv'}")


if __name__ == "__main__":
    main()
