"""Paper-faithful JM-XGB regime forecasts (Shu, Yu & Mulvey 2025, "DAA", §3).

    python -m research.autoresearch.jmxgb            # compute and cache every window
    python -m research.autoresearch.jmxgb --report   # 0/1 timing Sharpe per asset, dev period

Fixed once written, like prepare.py: experiments read these forecasts and
never change how they are made. For each training window (prepare.WINDOWS)
and asset, at each yearly refit boundary b, on the asset's history from the
window's start to the day before b:

1. **Labels.** A two-state *discrete* jump model on the eight DAA Table 2
   features of the asset's excess return (log EWM downside deviation at
   halflives 5 and 21; EWM mean and EWM Sortino at 5, 10, 21), clipped at
   3 sd and standardized on the training rows. States are sorted by
   cumulative return (0 = bull). These are in-sample (hindsight) labels, as
   in the paper, not the online path production uses.
2. **Classifier.** XGBoost trained on the same rows to predict the label at
   t+1 from the Table 2 features plus the five Table 3 macro features at t.
3. **Forecasts.** From b until the next boundary, the classifier's P(bear at
   t+1) from the features at t's close: causal, a forecast for the next
   session.

The stitched forecasts are smoothed per asset class with DAA's halflives
(footnote 14). Adaptations, fixed before any result was seen:

- **Window and schedule.** Our walk-forward schedule (yearly refits on an
  expanding window from the training window's start, 750 days minimum)
  replaces DAA's 11-year rolling window refit every six months, so the
  cells stay comparable with every other trial.
- **Fixed jump penalty.** lambda = 50 replaces DAA's per-asset
  re-selection by trailing 0/1 Sharpe, which an independent replication
  found harmful.
- **Macro series.** The 13-week bill (^IRX) stands in for the 2-year
  yield, 10-year minus 13-week for the 10y-2y slope, and IEF for the
  aggregate bond index in the stock-bond correlation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

from research.autoresearch.prepare import (
    COST_BPS,
    DEV_END,
    ROOT,
    WINDOWS,
    load_close,
    regime_paths,
    risk_free,
    window_returns,
)

OUT = ROOT / "jmxgb"
VERSION = 1
JUMP_PENALTY = 50.0
MIN_HISTORY = 750
XGB_PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4,
              "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8,
              "tree_method": "hist", "eval_metric": "logloss", "verbosity": 0,
              "random_state": 0, "n_jobs": 1}   # core.forecasting.gbt defaults, seeded
# DAA footnote 14, mapped to our ETFs: 8 for US equity, REITs and Treasuries,
# 4 for commodities and gold, 2 for corporates, 0 for EM, EAFE and high yield
SMOOTH = {**dict.fromkeys(["SPY", "QQQ", "IWM", "VNQ", "XLP", "XLU", "XLV", "USMV", "SH",
                           "PSQ", "TLT", "IEF", "TIP", "SHY", "BIL"], 8),
          **dict.fromkeys(["DBC", "GLD", "UUP"], 4), "LQD": 2,
          **dict.fromkeys(["EEM", "EFA", "HYG"], 0)}


def return_features(excess: pd.Series) -> pd.DataFrame:
    """DAA Table 2: log EWM downside deviation (5, 21), EWM mean and Sortino (5, 10, 21)."""
    down2 = excess.clip(upper=0.0) ** 2
    f = {}
    for hl in (5, 21):
        f[f"logdd_{hl}"] = np.log(np.sqrt(down2.ewm(halflife=hl).mean()))
    for hl in (5, 10, 21):
        mean = excess.ewm(halflife=hl).mean()
        f[f"ret_{hl}"] = mean
        f[f"sortino_{hl}"] = mean / np.sqrt(down2.ewm(halflife=hl).mean())
    return pd.DataFrame(f).replace([np.inf, -np.inf], np.nan).dropna()


def macro_features(close: pd.DataFrame) -> pd.DataFrame:
    """DAA Table 3 from the series the snapshot has (see the module docstring)."""
    short, ten, vix = close["^IRX"].ffill(), close["^TNX"].ffill(), close["^VIX"].ffill()
    slope = ten - short
    stock = close["^GSPC"].pct_change()
    bond = close["IEF"].pct_change()
    return pd.DataFrame({
        "short_rate_chg_21": short.diff().ewm(halflife=21).mean(),
        "slope_10": slope.ewm(halflife=10).mean(),
        "slope_chg_21": slope.diff().ewm(halflife=21).mean(),
        "vix_logchg_63": np.log(vix).diff().ewm(halflife=63).mean(),
        "stock_bond_corr_252": stock.rolling(252).corr(bond),
    })


def _labels(feats: pd.DataFrame, excess: pd.Series) -> pd.Series:
    """In-sample discrete-JM labels on the training rows (0 = bull, 1 = bear)."""
    from jumpmodels.jump import JumpModel
    from jumpmodels.preprocess import DataClipperStd, StandardScalerPD

    x = StandardScalerPD().fit_transform(DataClipperStd(mul=3.0).fit_transform(feats))
    jm = JumpModel(n_components=2, jump_penalty=JUMP_PENALTY, cont=False, random_state=0)
    jm.fit(x, ret_ser=excess.reindex(feats.index), sort_by="cumret")
    return pd.Series(np.asarray(jm.labels_, dtype=int), index=feats.index)


def forecast_path(args) -> tuple[str, pd.Series | None]:
    """(symbol, raw P(bear at t+1)) stitched over the yearly vintages."""
    sym, excess, macro, boundaries = args
    warnings.filterwarnings("ignore")
    from xgboost import XGBClassifier

    excess = excess.dropna()
    feats = return_features(excess)
    x_all = feats.join(macro, how="left")
    ends = [*boundaries[1:], excess.index[-1] + pd.Timedelta(days=1)]
    pieces = []
    for start, end in zip(boundaries, ends, strict=True):
        if len(excess.loc[: start - pd.Timedelta(days=1)]) < MIN_HISTORY:
            continue
        train = feats.loc[: start - pd.Timedelta(days=1)]
        nxt = _labels(train, excess).shift(-1).dropna().astype(int)   # label at t+1
        test = x_all.loc[start: end - pd.Timedelta(days=1)]
        if test.empty:
            continue
        if nxt.nunique() < 2:                 # one regime in the whole window
            p = np.full(len(test), float(nxt.iloc[0]))
        else:
            clf = XGBClassifier(**XGB_PARAMS).fit(x_all.loc[nxt.index], nxt)
            p = clf.predict_proba(test)[:, 1]
        pieces.append(pd.Series(p, index=test.index))
    return sym, (pd.concat(pieces) if pieces else None)


def key(close: pd.DataFrame, window: str) -> str:
    stamp = {"w": window, "end": str(close.index[-1].date()), "l": JUMP_PENALTY,
             "v": VERSION, "s": SMOOTH, "x": XGB_PARAMS}
    return hashlib.md5(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:12]


def compute(close: pd.DataFrame, jobs: int = 4) -> None:
    rf = risk_free(close)
    macro = macro_features(close)
    tasks, where = [], {}
    for window in WINDOWS:
        f = OUT / f"{window}_{key(close, window)}.joblib"
        if f.exists():
            continue
        rets, mkt = window_returns(close, window)
        boundaries = pd.date_range(mkt.index[0], mkt.index[-1], freq="YS")
        for sym in rets.columns:
            excess = rets[sym] - rf.reindex(rets.index).fillna(0.0)
            tasks.append((sym, excess, macro, boundaries))
            where[len(tasks) - 1] = window
    if not tasks:
        print("all windows cached")
        return
    out: dict[str, dict] = {w: {} for w in set(where.values())}
    with ProcessPoolExecutor(jobs) as pool:
        for i, (sym, raw) in enumerate(pool.map(forecast_path, tasks)):
            if raw is None:
                continue
            hl = SMOOTH.get(sym, 0)
            p = raw.ewm(halflife=hl).mean() if hl else raw
            out[where[i]][sym] = pd.DataFrame({"bull": 1.0 - p, "bear": p})
    OUT.mkdir(parents=True, exist_ok=True)
    for window, paths in out.items():
        joblib.dump(paths, OUT / f"{window}_{key(close, window)}.joblib")
        print(f"window {window}: {len(paths)} assets")


def load(window: str, end=None) -> dict[str, pd.DataFrame]:
    """The cached forecasts for a window ({symbol: [bull, bear]}), cut at ``end``."""
    close = load_close()
    f = OUT / f"{window}_{key(close, window)}.joblib"
    if not f.exists():
        raise FileNotFoundError(f"JM-XGB forecasts not computed: {f} "
                                "(python -m research.autoresearch.jmxgb)")
    paths = joblib.load(f)
    return {s: (p.loc[:end] if end is not None else p) for s, p in paths.items()}


def report(close: pd.DataFrame) -> None:
    """0/1 timing per asset over the dev period, 1-session lag, 5 bps a switch:
    buy-and-hold vs the online CJM (production) vs JM-XGB."""
    rf = risk_free(close)
    for window in WINDOWS:
        rets, _ = window_returns(close, window)
        _, online = regime_paths(close, window, compute=False)
        xgb = load(window)
        start = "2007-01-01" if window == "2003" else "2014-01-01"
        rows = {}
        for sym in sorted(xgb):
            if sym not in online:
                continue
            r = rets[sym].loc[start:DEV_END].dropna()
            f = rf.reindex(r.index).fillna(0.0)

            def timed(pbull, r=r, f=f):
                hold = (pbull.reindex(r.index).shift(1) >= 0.5).astype(float)
                cost = hold.diff().abs().fillna(0.0) * COST_BPS / 1e4
                return hold * r + (1 - hold) * f - cost

            def sharpe(x, f=f):
                ex = x - f
                return float(ex.mean() / ex.std() * np.sqrt(252))

            rows[sym] = {"B&H": sharpe(r), "CJM online": sharpe(timed(online[sym]["bull"])),
                         "JM-XGB": sharpe(timed(xgb[sym]["bull"]))}
        table = pd.DataFrame(rows).T
        print(f"\nwindow {window}, {start[:4]}-2022: 0/1 Sharpe per asset")
        print(table.round(2).to_string())
        print("mean  " + "  ".join(f"{c} {table[c].mean():.3f}" for c in table.columns))


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    close = load_close()
    if args.report:
        return report(close)
    t0 = time.time()
    compute(close, args.jobs)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {OUT}")
    return None


if __name__ == "__main__":
    main()
