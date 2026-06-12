"""Walk-forward parameter sweeps (DESIGN.md section 10) — CLI twin of backtest.ipynb.

Sweeps weight cap, regime trigger, no-trade band, and costs over precomputed
regime paths (cache shared with the notebook). Writes
data/backtests/sweep_results.csv and prints a decision summary.

Run: python scripts/backtest_sweeps.py   (~20-30 min cold, minutes when cached)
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
    run_backtest,
    weekly_rebalance_dates,
)
from core.config import DATA_DIR, PRICES_PATH, load_strategy_config, load_universe_seed
from core.data import daily_returns, load_close_prices, update_price_cache
from core.execution import make_smart_rule_fn

DATA_START, BT_START, REFIT = "2008-01-01", "2014-01-01", "YS"
RF_ANNUAL, COST_BPS = 0.025, 5.0


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    cfg = load_strategy_config()
    symbols = [a["symbol"] for a in load_universe_seed() if a["category"] != "stock"]
    update_price_cache(sorted(set(symbols) | {cfg.market_symbol}), PRICES_PATH)
    close = load_close_prices(PRICES_PATH)
    available = [s for s in symbols if s in close.columns]
    rets = daily_returns(close[available]).loc[DATA_START:]
    mkt = daily_returns(close[[cfg.market_symbol]])[cfg.market_symbol].loc[DATA_START:]
    bt_rets = rets.loc[BT_START:]
    rebal = weekly_rebalance_dates(bt_rets.index)
    print(f"{len(available)} assets, {len(rebal)} weekly rebalances from {BT_START}, "
          f"lambda={cfg.jump_penalty}", flush=True)

    paths_file = DATA_DIR / "backtests" / "regime_paths.joblib"
    key = {"symbols": available, "lambda": cfg.jump_penalty, "refit": REFIT,
           "start": DATA_START, "end": str(rets.index[-1].date())}
    cached = joblib.load(paths_file) if paths_file.exists() else None
    if cached and cached["key"] == key:
        paths = cached["paths"]
        print("regime paths: cache hit", flush=True)
    else:
        paths = precompute_regime_paths(rets, mkt, cfg, REFIT)
        paths_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"key": key, "paths": paths}, paths_file)
        print(f"regime paths computed in {(time.time() - t0) / 60:.1f} min", flush=True)
    market_probs, _ = paths

    rf_daily = (1 + RF_ANNUAL) ** (1 / 252) - 1
    shared: dict = {}
    results: list[dict] = []

    def run(label, max_weight=cfg.max_weight, thr=cfg.regime_trigger_threshold,
            consec=cfg.regime_trigger_consecutive_closes, use_trigger=True,
            band=cfg.no_trade_band, cost=COST_BPS,
            objective=cfg.objective, tvol=cfg.target_vol_annual,
            rule=cfg.trade_rule):
        t = time.time()
        run_cfg = replace(cfg, max_weight=max_weight, objective=objective,
                          target_vol_annual=tvol)
        target = make_regime_target_fn(rets, mkt, run_cfg, REFIT, rf_daily=rf_daily,
                                       paths=paths, estimates_cache=shared)
        trig = make_regime_trigger_fn(market_probs, thr, consec) if use_trigger else None
        filt = (make_smart_rule_fn(shared, cfg.assumed_cost_bps, cfg.forecast_horizon_days)
                if "smart" in rule else None)
        res = run_backtest(bt_rets, target, rebal, trigger_fn=trig,
                           cost_bps=cost, no_trade_band=band if "band" in rule else 0.0,
                           rebalance_filter=filt)
        row = {"label": label,
               **{k: round(v, 4) for k, v in res.metrics.items()},
               "triggered": int(res.rebalances["triggered"].sum())
               if len(res.rebalances) else 0}
        results.append(row)
        print(f"  {label:<16} sharpe={row['sharpe']:5.2f}  ret={row['ann_return']:6.1%}  "
              f"dd={row['max_drawdown']:6.1%}  turn={row['turnover_per_year']:4.1f}x  "
              f"trig={row['triggered']:>2}  ({time.time() - t:.0f}s)", flush=True)
        return res

    print("== baseline (cap=0.20, thr=0.7 n=2, band=0.01, 5bps) ==", flush=True)
    run("baseline")
    print("== weight cap ==", flush=True)
    for c in [0.10, 0.15, 0.30, 0.50, None]:
        run(f"cap={c}", max_weight=c)
    print("== regime trigger ==", flush=True)
    run("no_trigger", use_trigger=False)
    for thr in [0.6, 0.7, 0.8, 0.9]:
        for n in [1, 2, 3]:
            if (thr, n) != (0.7, 2):  # baseline already covers it
                run(f"thr={thr},n={n}", thr=thr, consec=n)
    print("== no-trade band ==", flush=True)
    for b in [0.0, 0.005, 0.02, 0.05]:
        run(f"band={b}", band=b)
    print("== cost sensitivity ==", flush=True)
    for cb in [0.0, 2.0, 10.0]:
        run(f"cost={cb}bps", cost=cb)
    print("== objective: target-vol frontier ==", flush=True)
    for tv in [0.08, 0.10, 0.12, 0.15]:
        run(f"tvol={tv:.0%}", objective="target_vol", tvol=tv)
    print("== trade rule ==", flush=True)
    for rule in ["band", "smart", "smart_band"]:
        run(f"rule={rule}", rule=rule)

    out = DATA_DIR / "backtests" / "sweep_results.csv"
    pd.DataFrame(results).to_csv(out, index=False)

    print("== benchmarks (same window) ==", flush=True)
    def bench(name: str, r: pd.Series) -> None:
        eq = (1 + r).cumprod()
        yrs = len(r) / 252
        print(f"  {name:<8} ret={(eq.iloc[-1] ** (1 / yrs) - 1):6.1%}  "
              f"vol={r.std() * np.sqrt(252):6.1%}  "
              f"sharpe={(r.mean() / r.std()) * np.sqrt(252):5.2f}  "
              f"dd={(eq / eq.cummax() - 1).min():6.1%}", flush=True)
    bench("SPY", bt_rets["SPY"])
    bench("60/40", 0.6 * bt_rets["SPY"] + 0.4 * bt_rets["IEF"])

    print(f"DONE in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
