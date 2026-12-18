"""Evaluate strategy files on the fixed dev cells (prepare.py) and log them.

    python -m research.autoresearch.run                         # strategy.py
    python -m research.autoresearch.run a.py b.py c.py          # several, one process pool
    python -m research.autoresearch.run --adopt 7               # row 7 becomes the reference
    python -m research.autoresearch.run --reference a.py        # a new round's starting point
    python -m research.autoresearch.run --check-causal a.py     # lookahead probe
    python -m research.autoresearch.run --holdout strategy.py   # ONCE, at the very end

Each strategy runs one backtest per training window (prepare.RUNS) and
decision offset (prepare.OFFSETS); a cell's metrics are the mean over the
offsets, and the score is the mean cell Sharpe (prepare.score). Every
evaluation is appended to results.tsv, kept or not — the number of trials is
what the final deflated Sharpe and PBO correct for — and its daily returns
are saved under data/research/runs/ for that analysis.

The keep rule is fixed in advance (program.md): against the reference row
(the last one adopted, else the baseline), the score is at least
KEEP_MARGIN higher, at least KEEP_WINS of the 5 cells' Sharpes are higher,
and the worst cell drawdown is no more than DD_SLACK deeper. run.py writes
the rule's verdict ("pass" / "fail"); adopting a passing row is a separate,
explicit step (--adopt), which also makes its file the new strategy.py.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import importlib.util
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from core.backtest import rebalance_dates, run_backtest
from core.config import load_strategy_config
from research.autoresearch.prepare import (
    COST_BPS,
    DEV_CELLS,
    DEV_END,
    EXTRA,
    HOLDOUT_CELLS,
    LAG,
    OFFSETS,
    ROOT,
    RUNS,
    WINDOWS,
    Context,
    Plan,
    cell_metrics,
    load_close,
    regime_paths,
    risk_free,
    score,
    window_returns,
)

HERE = Path(__file__).resolve().parent
STRATEGY = HERE / "strategy.py"
RESULTS = HERE / "results.tsv"
HOLDOUT_LOG = HERE / "holdout.tsv"
RUNS_DIR = ROOT / "runs"
LOCK = ROOT / ".results.lock"

KEEP_MARGIN = 0.02     # mean cell Sharpe
KEEP_WINS = 4          # of the 5 dev cells
DD_SLACK = 0.015       # worst cell drawdown may be this much deeper

CELLS = list(DEV_CELLS)
METRICS = ["score", "min_sharpe", "mean_dd", "worst_dd", "mean_cagr", "turnover"]
COLUMNS = ["id", "time", "status", *METRICS, *[f"sharpe[{c}]" for c in CELLS],
           "secs", "file", "description"]

# ------------------------------------------------------------------ backtests

_DATA: dict = {}


def _data() -> dict:
    if not _DATA:
        close = load_close()
        _DATA.update(close=close, rf=risk_free(close))
    return _DATA


def context(window: str, start: str, long: bool, end, extra=()) -> Context:
    """The data a strategy is built from for one run, cut at ``end``.

    ``extra``: symbols from extend.EXTRA_UNIVERSE (a strategy's EXTRA_ASSETS)
    added to the universe, with their prices, returns and regime paths."""
    d = _data()
    close = d["close"]
    rets, mkt = window_returns(close, window)
    if not long:                     # the 2014 runs: the 21 ETFs, BIL as cash
        rets = rets.drop(columns=[s for s in EXTRA if s in rets])
    market, assets = regime_paths(close, window, compute=False)
    if extra:
        from research.autoresearch import extend
        unknown = set(extra) - set(extend.EXTRA_UNIVERSE)
        if unknown:
            raise ValueError(f"EXTRA_ASSETS not in extend.EXTRA_UNIVERSE: {sorted(unknown)}")
        extra = list(extra)
        rets = rets.join(extend.extra_returns(window, extra).reindex(rets.index))
        more = extend.regime_paths_extra(window)
        assets = {**assets, **{s: more[s] for s in extra if s in more}}
        close = close.join(extend.load_extra()[extra])

    def cut(x):
        return x.loc[:end] if end is not None else x

    paths = (cut(market), {s: cut(p) for s, p in assets.items() if s in rets.columns})
    cash = "SHY" if long else "BIL"
    cfg = replace(load_strategy_config(), cash_symbol=cash, train_start=WINDOWS[window])
    return Context(window=window, start=start, cash=cash, rets=cut(rets), mkt=cut(mkt),
                   paths=paths, close=cut(close), rf=cut(d["rf"]), cfg=cfg)


def load_strategy(path: str | Path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"strategy_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def decision_dates(plan: Plan, index: pd.DatetimeIndex, offset: int) -> pd.DatetimeIndex:
    """The plan's decision dates, each shifted ``offset`` sessions later."""
    base = plan.dates_fn(index) if plan.dates_fn else rebalance_dates(index, plan.frequency)
    pos = index.get_indexer(pd.DatetimeIndex(base)) + offset
    pos = np.unique(pos[(pos >= 0) & (pos < len(index))])
    return pd.DatetimeIndex(index[pos])


def backtest(path: str, window: str, start: str, long: bool, offset: int, end):
    """One run: (daily net returns, rebalances)."""
    warnings.filterwarnings("ignore")
    mod = load_strategy(path)
    ctx = context(window, start, long, end, getattr(mod, "EXTRA_ASSETS", ()))
    plan = mod.build(ctx)
    bt = ctx.rets.loc[start:]
    res = run_backtest(bt, plan.target_fn, decision_dates(plan, bt.index, offset),
                       trigger_fn=plan.trigger_fn, cost_bps=COST_BPS,
                       no_trade_band=plan.no_trade_band,
                       rebalance_filter=plan.rebalance_filter,
                       execution_lag_days=LAG, risk_free=ctx.rf)
    daily = res.equity.pct_change()
    daily.iloc[0] = res.equity.iloc[0] - 1.0
    return daily, res.rebalances


def evaluate(paths: list[Path], cells: dict, end, jobs: int) -> dict:
    """{path: (cells' metrics, score, daily returns frame)} over one pool."""
    tasks = [(str(p), run, off) for p in paths for run in RUNS for off in OFFSETS]
    out: dict = {}
    with ProcessPoolExecutor(jobs) as pool:
        futures = {pool.submit(backtest, p, run.window, run.start, run.long, off, end):
                   (p, run, off) for p, run, off in tasks}
        for fut in as_completed(futures):
            p, run, off = futures[fut]
            out[(p, run.window, off)] = fut.result()
    rf = _data()["rf"]
    results = {}
    for p in map(str, paths):
        metrics, daily = {}, {}
        for cell, (window, a, b) in cells.items():
            per = []
            for off in OFFSETS:
                ret, rb = out[(p, window, off)]
                per.append(cell_metrics((1 + ret).cumprod(), rb, rf, a, b))
            metrics[cell] = {k: float(np.mean([m[k] for m in per])) for k in per[0]}
        for run in RUNS:
            for off in OFFSETS:
                daily[f"{run.window}:{off}"] = out[(p, run.window, off)][0]
        results[p] = (metrics, score(metrics), pd.DataFrame(daily))
    return results

# ------------------------------------------------------------------ the log


@contextmanager
def locked():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def read_log(path: Path = RESULTS) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_log(rows: list[dict], path: Path = RESULTS, columns=COLUMNS) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, columns, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def reference(rows: list[dict]) -> dict | None:
    """The row experiments are measured against: the last adopted (or a new
    round's reference row, --reference), else the baseline."""
    ref = [r for r in rows if r["status"] in ("baseline", "adopted", "reference")]
    return ref[-1] if ref else None


def verdict(sc: dict, metrics: dict, ref: dict | None) -> tuple[str, str]:
    if ref is None:
        return "baseline", "first row: the reference"
    gain = sc["score"] - float(ref["score"])
    wins = sum(metrics[c]["sharpe"] > float(ref[f"sharpe[{c}]"]) for c in CELLS)
    dd = sc["worst_dd"] - float(ref["worst_dd"])
    ok = gain >= KEEP_MARGIN and wins >= KEEP_WINS and dd >= -DD_SLACK
    why = (f"vs #{ref['id']}: score {gain:+.3f} (need +{KEEP_MARGIN}), "
           f"{wins}/5 cells better (need {KEEP_WINS}), worst dd {dd:+.3f} "
           f"(need >= -{DD_SLACK})")
    return ("pass" if ok else "fail"), why


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def log_results(results: dict, secs: float, as_reference: bool = False) -> None:
    """Append one row per strategy. ``as_reference``: the row starts a new
    round as the reference (a re-run of an existing strategy, not a trial)."""
    with locked():
        rows = read_log()
        ref = reference(rows)
        next_id = max((int(r["id"]) for r in rows), default=0) + 1
        for p, (metrics, sc, daily) in results.items():
            status, why = verdict(sc, metrics, ref)
            if as_reference:
                status, why = "reference", f"the reference from here on ({why})"
            mod = load_strategy(p)
            row = {"id": next_id, "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                   "status": status, **{k: _fmt(sc[k]) for k in METRICS},
                   **{f"sharpe[{c}]": _fmt(metrics[c]["sharpe"]) for c in CELLS},
                   "secs": f"{secs:.0f}", "file": str(Path(p).relative_to(HERE.parent.parent)),
                   "description": getattr(mod, "DESCRIPTION", "")}
            rows.append(row)
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            daily.to_parquet(RUNS_DIR / f"{next_id:04d}.parquet")
            report(row, metrics, why)
            if ref is None or as_reference:   # the reference from now on
                ref = row
                if as_reference:
                    _install(Path(p), rows[:-1])
            next_id += 1
        write_log(rows)


def report(row: dict, metrics: dict, why: str) -> None:
    print(f"\n#{row['id']} [{row['status'].upper()}] {row['description']}  ({row['file']})")
    print(f"  score {row['score']}  min {row['min_sharpe']}  mean dd {row['mean_dd']}  "
          f"worst dd {row['worst_dd']}  cagr {row['mean_cagr']}  turnover {row['turnover']}")
    for c in CELLS:
        m = metrics[c]
        print(f"  {c:<14} sharpe {m['sharpe']:6.3f}  cagr {m['cagr']:6.1%}  "
              f"dd {m['max_dd']:6.1%}  turn {m['turnover']:4.1f}  trades/yr {m['trade_days']:4.1f}")
    print(f"  {why}", flush=True)


def adopt(rid: int) -> None:
    with locked():
        rows = read_log()
        row = next((r for r in rows if int(r["id"]) == rid), None)
        if row is None:
            sys.exit(f"no row #{rid}")
        if row["status"] != "pass":
            sys.exit(f"#{rid} is {row['status']!r}: only a row that passed the keep rule "
                     "is adopted")
        _install(HERE.parent.parent / row["file"], rows, rid)
        row["status"] = "adopted"
        write_log(rows)
    print(f"#{rid} adopted: {row['file']} is now strategy.py and the reference")


def _install(src: Path, rows: list[dict], rid: int | None = None) -> None:
    """Make ``src`` strategy.py. Rows that point at strategy.py keep pointing
    at the code they ran (a copy in experiments/); edits ``rows`` in place."""
    if src.resolve() == STRATEGY:
        return
    here = str(STRATEGY.relative_to(HERE.parent.parent))
    rid = rid if rid is not None else max((int(r["id"]) for r in rows), default=0) + 1
    kept = HERE / "experiments" / f"strategy_before_{rid:04d}.py"
    if any(r["file"] == here for r in rows):
        shutil.copyfile(STRATEGY, kept)
        for r in rows:
            if r["file"] == here:
                r["file"] = str(kept.relative_to(HERE.parent.parent))
    shutil.copyfile(src, STRATEGY)

# ------------------------------------------------------------------ checks


def check_causal(path: Path, window: str = "2008",
                 dates=("2015-06-01", "2018-03-01", "2020-04-01", "2022-06-01")) -> None:
    """Rebuild the strategy on data cut at each date and compare its target
    there with the one built on the full dev data: any difference is a peek
    at the future (or state carried between calls)."""
    warnings.filterwarnings("ignore")
    extra = getattr(load_strategy(path), "EXTRA_ASSETS", ())
    full = context(window, "2014-01-01", False, DEV_END, extra)
    worst = 0.0
    for d in dates:
        t = full.rets.index[full.rets.index.searchsorted(pd.Timestamp(d))]
        a = load_strategy(path).build(full).target_fn(t)
        b = load_strategy(path).build(context(window, "2014-01-01", False, t, extra)).target_fn(t)
        a = pd.Series(dtype=float) if a is None else a
        b = pd.Series(dtype=float) if b is None else b
        diff = float(a.sub(b, fill_value=0.0).abs().max()) if len(a) or len(b) else 0.0
        worst = max(worst, diff)
        print(f"  {t.date()}: max |w_full - w_cut| = {diff:.2e}")
    print("causal: OK" if worst < 1e-9 else f"causal: FAILED (max diff {worst:.2e})")


def holdout(path: Path, jobs: int) -> None:
    """The one-time holdout read (2023-01-03 onward), logged apart."""
    t0 = time.time()
    (metrics, sc, daily), = evaluate([path], HOLDOUT_CELLS, None, jobs).values()
    with locked():
        rows = read_log(HOLDOUT_LOG)
        cols = ["n", "time", *METRICS, *[f"sharpe[{c}]" for c in HOLDOUT_CELLS], "file",
                "description"]
        n = len(rows) + 1
        rows.append({"n": n, "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                     **{k: _fmt(sc[k]) for k in METRICS},
                     **{f"sharpe[{c}]": _fmt(metrics[c]["sharpe"]) for c in HOLDOUT_CELLS},
                     "file": str(path.relative_to(HERE.parent.parent)),
                     "description": getattr(load_strategy(path), "DESCRIPTION", "")})
        write_log(rows, HOLDOUT_LOG, cols)
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        daily.to_parquet(RUNS_DIR / f"holdout_{n:02d}.parquet")
    print(f"HOLDOUT #{n} {path.name}: score {sc['score']:.3f} ({time.time() - t0:.0f}s)")
    for c, m in metrics.items():
        print(f"  {c:<10} sharpe {m['sharpe']:6.3f}  cagr {m['cagr']:6.1%}  dd {m['max_dd']:6.1%}"
              f"  turn {m['turnover']:4.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", type=Path, help="strategy files (default strategy.py)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--adopt", type=int, metavar="ID")
    ap.add_argument("--reference", action="store_true",
                    help="log one strategy as the reference for the rows that follow "
                         "(a new round's starting point, not a new trial)")
    ap.add_argument("--check-causal", action="store_true")
    ap.add_argument("--holdout", action="store_true",
                    help="score the 2023- holdout: once, at the end of the search")
    args = ap.parse_args()
    if args.adopt is not None:
        return adopt(args.adopt)
    files = [f.resolve() for f in args.files] or [STRATEGY]
    if args.check_causal:
        for f in files:
            print(f.name)
            check_causal(f)
        return None
    if args.holdout:
        if len(files) != 1:
            sys.exit("--holdout reads one strategy")
        return holdout(files[0], args.jobs)
    if args.reference and len(files) != 1:
        sys.exit("--reference logs one strategy")
    t0 = time.time()
    results = evaluate(files, DEV_CELLS, DEV_END, args.jobs)
    log_results(results, (time.time() - t0) / len(files), as_reference=args.reference)
    return None


if __name__ == "__main__":
    main()
