"""Walk-forward parameter sweeps (DESIGN.md sections 10, 12) — CLI twin of backtest.ipynb.

Sweeps decision cadence, trade rule, regime trigger, weight cap, blend, costs and
fill delay over precomputed regime paths (cache shared with the notebook).
Writes data/backtests/sweep_results.csv and prints a decision summary.

Conventions (2026-12 review):
- fills land one session after the signal close (``LAG``) — what an after-close
  email acted on the next day achieves; lag 0 (fill at the signal close) is an
  idealization the live workflow can't reach;
- Sharpe is in excess of the T-bill rate (^IRX); ``sharpe`` (return/vol, no
  risk-free) is kept for comparison with older results;
- the universe is the seed minus ``exclude_categories``, with
  ``never_hold_categories`` modeled but never held; the cadence is
  ``rebalance_frequency`` and models train from ``train_start`` — i.e. exactly
  what the live app trades.

Run: python scripts/backtest_sweeps.py   (a few minutes cold on 4+ cores; regime
paths are cached in data/backtests/ and reused while the model settings match)
"""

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
from core.config import (
    DATA_DIR,
    PRICES_PATH,
    load_strategy_config,
    load_universe_seed,
    never_hold_symbols,
)
from core.data import daily_returns, load_close_prices, update_price_cache
from core.execution import make_smart_rule_fn

BT_START, REFIT = "2014-01-01", "YS"   # data/training start: cfg.train_start
RF_ANNUAL, COST_BPS, LAG = 0.025, 5.0, 1   # RF_ANNUAL: the optimizer's hurdle rate


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    cfg = load_strategy_config()
    DATA_START = cfg.train_start or "2008-01-01"  # the live models' fitting window
    seed = load_universe_seed()
    symbols = [a["symbol"] for a in seed if a["category"] not in cfg.exclude_categories]
    never_hold = never_hold_symbols(cfg, seed)       # modeled, given zero weight
    update_price_cache(sorted(set(symbols) | {cfg.market_symbol, cfg.risk_free_symbol}),
                       PRICES_PATH)
    close = load_close_prices(PRICES_PATH)
    available = [s for s in symbols if s in close.columns]
    # each series on its own calendar (weekend crypto rows can't blank Mondays)
    rets = daily_returns(close[available].dropna(how="all")).loc[DATA_START:].dropna(how="all")
    mkt = daily_returns(close[[cfg.market_symbol]].dropna())[cfg.market_symbol].loc[DATA_START:]
    bt_rets = rets.loc[BT_START:]
    irx = close[cfg.risk_free_symbol].ffill()
    rf_series = ((1 + irx / 100) ** (1 / 252) - 1).shift(1).reindex(bt_rets.index).fillna(0.0)
    print(f"{len(available)} assets from {BT_START}, lambda={cfg.jump_penalty}, "
          f"cadence={cfg.rebalance_frequency}, rule={cfg.trade_rule}, fill lag={LAG}",
          flush=True)

    paths_file = DATA_DIR / "backtests" / "regime_paths.joblib"
    key = {"symbols": available, "lambda": cfg.jump_penalty, "refit": REFIT,
           "halflives": list(cfg.feature_halflives), "start": DATA_START,
           "end": str(rets.index[-1].date())}
    cached = joblib.load(paths_file) if paths_file.exists() else None
    if cached and cached["key"] == key:
        paths = cached["paths"]
        print("regime paths: cache hit", flush=True)
    else:
        paths = precompute_regime_paths(rets, mkt, cfg, REFIT, n_jobs=-1)
        paths_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"key": key, "paths": paths}, paths_file)
        print(f"regime paths computed in {(time.time() - t0) / 60:.1f} min", flush=True)
    market_probs, _ = paths

    rf_daily = (1 + RF_ANNUAL) ** (1 / 252) - 1
    shared: dict = {}   # estimation params are fixed in this script -> one cache
    results: list[dict] = []

    def run(label, max_weight=cfg.max_weight, thr=cfg.regime_trigger_threshold,
            consec=cfg.regime_trigger_consecutive_closes,
            use_trigger=cfg.regime_trigger_enabled, band=cfg.no_trade_band,
            cost=COST_BPS, rule=cfg.trade_rule, blend=cfg.market_blend,
            freq=cfg.rebalance_frequency, lag=LAG):
        t = time.time()
        run_cfg = replace(cfg, max_weight=max_weight, market_blend=blend)
        target = make_regime_target_fn(rets, mkt, run_cfg, REFIT, rf_daily=rf_daily,
                                       paths=paths, estimates_cache=shared,
                                       never_hold=never_hold)
        trig = make_regime_trigger_fn(market_probs, thr, consec) if use_trigger else None
        filt = (make_smart_rule_fn(shared, cfg.assumed_cost_bps, cfg.forecast_horizon_days)
                if "smart" in rule else None)
        res = run_backtest(bt_rets, target, rebalance_dates(bt_rets.index, freq),
                           trigger_fn=trig, cost_bps=cost,
                           no_trade_band=band if "band" in rule else 0.0,
                           rebalance_filter=filt, execution_lag_days=lag,
                           risk_free=rf_series)
        m = res.metrics
        orders = float(res.rebalances["n_orders"].mean()) if len(res.rebalances) else 0.0
        row = {"label": label, **{k: round(v, 4) for k, v in m.items()},
               "orders_per_rebalance": round(orders, 1),
               "triggered": int(res.rebalances["triggered"].sum())
               if len(res.rebalances) else 0}
        results.append(row)
        print(f"  {label:<22} sharpeEx={m['sharpe_excess']:5.2f}  ret={m['ann_return']:6.1%}  "
              f"dd={m['max_drawdown']:6.1%}  turn={m['turnover_per_year']:4.1f}x  "
              f"trades/yr={m['rebalances_per_year']:4.1f}  orders={orders:4.1f}  "
              f"({time.time() - t:.0f}s)", flush=True)
        return res

    print("== baseline (config as is) ==", flush=True)
    run("baseline")
    print("== decision cadence ==", flush=True)
    for freq in ["weekly", "monthly"]:
        run(f"cadence={freq}", freq=freq)
    print("== regime trigger ==", flush=True)
    run("trigger off", use_trigger=False)
    for thr in [0.6, 0.7, 0.8]:
        for n in [1, 2]:
            run(f"trigger thr={thr},n={n}", use_trigger=True, thr=thr, consec=n)
    print("== trade rule / band ==", flush=True)
    for rule, band in [("band", 0.02), ("smart", 0.0), ("smart_band", 0.01),
                       ("smart_band", 0.02)]:
        run(f"rule={rule},band={band}", rule=rule, band=band)
    print("== weight cap ==", flush=True)
    for c in [0.20, 0.30, 0.40, 0.50]:
        run(f"cap={c}", max_weight=c)
    print("== core-satellite blend ==", flush=True)
    for b in [0.0, 0.25, 0.5]:
        run(f"blend={b}", blend=b)
    print("== costs and fill delay ==", flush=True)
    for cb in [2.0, 10.0, 20.0]:
        run(f"cost={cb}bps", cost=cb)
    for lag in [0, 2]:
        run(f"fill lag={lag}", lag=lag)

    out = DATA_DIR / "backtests" / "sweep_results.csv"
    pd.DataFrame(results).to_csv(out, index=False)

    print("== benchmarks (same window) ==", flush=True)

    def bench(name: str, r: pd.Series) -> None:
        eq = (1 + r).cumprod()
        yrs = len(r) / 252
        ex = r - rf_series.reindex(r.index).fillna(0.0)
        print(f"  {name:<8} ret={(eq.iloc[-1] ** (1 / yrs) - 1):6.1%}  "
              f"vol={r.std() * np.sqrt(252):6.1%}  "
              f"sharpeEx={(ex.mean() / ex.std()) * np.sqrt(252):5.2f}  "
              f"dd={(eq / eq.cummax() - 1).min():6.1%}", flush=True)
    bench("SPY", bt_rets["SPY"].fillna(0.0))
    bench("60/40", (0.6 * bt_rets["SPY"] + 0.4 * bt_rets["IEF"]).fillna(0.0))

    print(f"DONE in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
