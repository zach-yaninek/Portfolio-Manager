"""Extra ETFs for universe experiments, beside the fixed snapshot.

    python -m research.autoresearch.extend             # download, snapshot, regime paths
    python -m research.autoresearch.extend --offline   # snapshot the extra cache as it is

prepare.py's snapshot stays as it is, so every logged trial still reproduces.
The symbols in EXTRA_UNIVERSE get a snapshot of their own, on the same
calendar and cut at the same last date. Their walk-forward regime paths use
the same settings and refit schedule as the snapshot's assets. Prices go to a
separate cache, so the app's price cache is never touched.

A strategy file opts in with ``EXTRA_ASSETS = ("MDY", "AGG")``. run.py then
adds those assets' returns and regime paths to its context, and the engine
may hold them.

EXTRA_UNIVERSE holds the two asset classes of Shu, Yu & Mulvey's (2025) 12-asset
universe that the 21 ETFs lack: US mid caps (MDY) and the aggregate bond
index (AGG).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings

import joblib
import pandas as pd

from core.backtest.pipeline import stitched_online_probs
from core.config import load_strategy_config
from core.data import daily_returns, load_close_prices, update_price_cache
from research.autoresearch.prepare import ROOT, WINDOWS, load_close, window_returns

EXTRA_UNIVERSE = ["MDY", "AGG"]
SNAPSHOT_EXTRA = ROOT / "close_extra.parquet"
PRICES_EXTRA = ROOT / "prices_extra.parquet"
PATHS_EXTRA = ROOT / "paths_extra"
MIN_HISTORY = 750                     # as core.backtest.precompute_regime_paths


def snapshot(offline: bool) -> pd.DataFrame:
    if not offline:
        update_price_cache(EXTRA_UNIVERSE, PRICES_EXTRA)
    close = load_close_prices(PRICES_EXTRA, EXTRA_UNIVERSE, final_only=True)
    base = load_close()
    close = close.reindex(base.index)          # the snapshot's calendar and last date
    ROOT.mkdir(parents=True, exist_ok=True)
    close.to_parquet(SNAPSHOT_EXTRA)
    return close


def load_extra() -> pd.DataFrame:
    return pd.read_parquet(SNAPSHOT_EXTRA)


def extra_returns(window: str, symbols) -> pd.DataFrame:
    """Daily returns of extra symbols from the window's start (as window_returns)."""
    close = load_extra()[list(symbols)]
    return daily_returns(close).loc[WINDOWS[window]:].dropna(how="all")


def _key(window: str, symbols, cfg) -> str:
    stamp = {"w": window, "end": str(load_close().index[-1].date()), "s": sorted(symbols),
             "l": cfg.jump_penalty, "h": list(cfg.feature_halflives), "n": cfg.n_regimes}
    return hashlib.md5(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:12]


def _one(args):
    returns, refit_dates, cfg = args
    warnings.filterwarnings("ignore")
    if len(returns) < MIN_HISTORY:            # precompute_regime_paths' eligibility rule
        return None
    try:
        return stitched_online_probs(returns, refit_dates, cfg, MIN_HISTORY)
    except ValueError:            # not enough history before any refit date
        return None


def regime_paths_extra(window: str, compute: bool = False) -> dict[str, pd.DataFrame]:
    """{symbol: [bull, bear]} online regime paths of EXTRA_UNIVERSE for a window."""
    cfg = load_strategy_config()
    f = PATHS_EXTRA / f"{window}_{_key(window, EXTRA_UNIVERSE, cfg)}.joblib"
    if f.exists():
        return joblib.load(f)
    if not compute:
        raise FileNotFoundError(f"extra regime paths for window {window} not prepared: {f} "
                                "(python -m research.autoresearch.extend)")
    _, mkt = window_returns(load_close(), window)
    refit_dates = pd.date_range(mkt.index[0], mkt.index[-1], freq="YS")   # as prepare's
    rets = extra_returns(window, EXTRA_UNIVERSE)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(len(EXTRA_UNIVERSE)) as pool:
        paths = list(pool.map(_one, [(rets[s].dropna(), refit_dates, cfg)
                                     for s in EXTRA_UNIVERSE]))
    out = {s: p for s, p in zip(EXTRA_UNIVERSE, paths, strict=True) if p is not None}
    f.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, f)
    return out


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    close = snapshot(args.offline)
    for s in EXTRA_UNIVERSE:
        first = close[s].first_valid_index()
        print(f"{s}: {first.date() if first is not None else 'no data'} .. "
              f"{close[s].last_valid_index().date()}")
    for window in WINDOWS:
        t = time.time()
        paths = regime_paths_extra(window, compute=True)
        starts = {s: str(p.index[0].date()) for s, p in paths.items()}
        print(f"window {window}: {starts} ({time.time() - t:.0f}s)", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
