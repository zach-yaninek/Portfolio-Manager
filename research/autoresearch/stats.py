"""Selection-bias statistics over every logged trial (program.md, final analysis).

    python -m research.autoresearch.stats              # the best-scoring candidate
    python -m research.autoresearch.stats --pick 7     # a given row

Each trial's daily returns (data/research/runs/NNNN.parquet: one column per
run and decision offset) are pooled into one 2007-2022 excess-return series:
the 2003 run over 2007-2013 (mean of its offsets), then the mean of all
eight runs over 2014-2022. That series feeds:

- the deflated Sharpe ratio (Bailey & López de Prado 2014): the chance the
  pick's true Sharpe beats zero, given that it is the best of N trials whose
  Sharpes spread as observed;
- the probability of backtest overfitting by combinatorially symmetric
  cross-validation (Bailey, Borwein, López de Prado & Zhu 2017): over all
  ways to split 16 yearly blocks in half, how often the in-sample best trial
  lands in the bottom half out of sample;
- a paired stationary bootstrap (Politis & Romano 1994, mean block 21 days)
  of the pick's Sharpe gain over the baseline (row 1);
- year-by-year returns of the pick and the baseline.

Guardrail rows are benchmarks, not candidates, and are left out of N and of
the cross-validation, as are reference rows (a re-run of an earlier trial
that starts a new round: run.py --reference). ``--base`` picks the row the
bootstrap compares with (default: the first baseline, row 1).
"""

from __future__ import annotations

import argparse
from itertools import combinations, pairwise
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from research.autoresearch.prepare import DEV_END, OFFSETS, RUNS, load_close, risk_free
from research.autoresearch.run import RESULTS, RUNS_DIR, read_log

EULER = 0.5772156649015329
LONG = next(r.window for r in RUNS if r.long)


def pooled(rid: int, rf: pd.Series) -> pd.Series:
    """One trial's pooled daily excess returns, 2007-01 .. DEV_END."""
    d = pd.read_parquet(RUNS_DIR / f"{rid:04d}.parquet")
    early = d[[f"{LONG}:{o}" for o in OFFSETS]].loc["2007-01-01":"2013-12-31"].mean(axis=1)
    late = d[[f"{r.window}:{o}" for r in RUNS for o in OFFSETS]].loc["2014-01-01":DEV_END]
    r = pd.concat([early, late.mean(axis=1)])
    return r - rf.reindex(r.index).fillna(0.0)


def sharpe(x) -> np.ndarray:
    """Per-period Sharpe of each column (or of one series)."""
    x = np.asarray(x, dtype=float)
    return x.mean(axis=0) / x.std(axis=0, ddof=1)


def deflated_sharpe(r: pd.Series, trial_sharpes: np.ndarray) -> dict:
    """DSR of a pick with per-period returns r, among trials with per-period
    Sharpes trial_sharpes (Bailey & López de Prado 2014, eqs. 2 and 9)."""
    n = len(trial_sharpes)
    sr = float(sharpe(r))
    v = float(np.var(trial_sharpes, ddof=1)) if n > 1 else 0.0
    sr0 = np.sqrt(v) * ((1 - EULER) * norm.ppf(1 - 1 / n)
                        + EULER * norm.ppf(1 - 1 / (n * np.e))) if n > 1 else 0.0
    g3, g4 = float(skew(r)), float(kurtosis(r, fisher=False))
    t = len(r)
    z = (sr - sr0) * np.sqrt(t - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return {"n_trials": n, "sharpe_ann": sr * np.sqrt(252), "sr0_ann": sr0 * np.sqrt(252),
            "skew": g3, "kurtosis": g4, "days": t, "dsr": float(norm.cdf(z))}


def pbo(m: pd.DataFrame, blocks: int = 16) -> dict:
    """CSCV probability of backtest overfitting over a (days x trials) matrix."""
    x = m.to_numpy()
    edges = np.linspace(0, len(x), blocks + 1).astype(int)
    parts = [x[a:b] for a, b in pairwise(edges)]
    n = x.shape[1]
    logits = []
    for train in combinations(range(blocks), blocks // 2):
        test = [i for i in range(blocks) if i not in train]
        is_sr = sharpe(np.vstack([parts[i] for i in train]))
        oos_sr = sharpe(np.vstack([parts[i] for i in test]))
        best = int(np.argmax(is_sr))
        rank = (oos_sr < oos_sr[best]).sum() + 1          # 1 = worst out of sample
        w = rank / (n + 1)
        logits.append(np.log(w / (1 - w)))
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "splits": comb(blocks, blocks // 2),
            "median_logit": float(np.median(logits))}


def stationary_bootstrap(a: pd.Series, b: pd.Series, n: int = 5000, block: float = 21.0,
                         seed: int = 0) -> dict:
    """Paired stationary bootstrap of the annualized Sharpe difference a - b."""
    rng = np.random.default_rng(seed)
    xa, xb = a.to_numpy(), b.to_numpy()
    t = len(xa)
    pos = np.arange(t)
    diffs = np.empty(n)
    for k in range(n):
        # blocks start where a coin with p = 1/block lands, at random positions,
        # and run on (wrapping) until the next start
        restart = rng.random(t) < 1.0 / block
        restart[0] = True
        group = np.cumsum(restart) - 1
        first = pos[restart]
        idx = (rng.integers(t, size=len(first))[group] + pos - first[group]) % t
        diffs[k] = (sharpe(xa[idx]) - sharpe(xb[idx])) * np.sqrt(252)
    obs = (sharpe(xa) - sharpe(xb)) * np.sqrt(252)
    return {"diff": float(obs), "p_le_0": float((diffs <= 0).mean()),
            "ci90": (float(np.quantile(diffs, 0.05)), float(np.quantile(diffs, 0.95)))}


def yearly(r: pd.Series, rf: pd.Series) -> pd.Series:
    """Calendar-year total return of an excess-return series (rf added back)."""
    total = r + rf.reindex(r.index).fillna(0.0)
    return (1 + total).groupby(total.index.year).prod() - 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pick", type=int, help="row id (default: best-scoring candidate)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--base", type=int, help="row to compare with (default: the baseline)")
    args = ap.parse_args()

    rf = risk_free(load_close())
    rows = [r for r in read_log(RESULTS)
            if not r["description"].startswith("GUARDRAIL") and r["status"] != "reference"]
    ids = [int(r["id"]) for r in rows]
    m = pd.DataFrame({i: pooled(i, rf) for i in ids}).dropna()
    pick = args.pick or int(max(rows, key=lambda r: float(r["score"]))["id"])
    base = args.base or int(next(r for r in rows if r["status"] == "baseline")["id"])
    by_id = {int(r["id"]): r for r in rows}

    print(f"{len(ids)} candidate trials (guardrails excluded), {len(m)} days "
          f"{m.index[0].date()} .. {m.index[-1].date()}")
    print(f"pick #{pick}: {by_id[pick]['description']}  (dev score {by_id[pick]['score']})")
    d = deflated_sharpe(m[pick], sharpe(m))
    print(f"\nDeflated Sharpe: pooled Sharpe {d['sharpe_ann']:.3f}, expected max of "
          f"{d['n_trials']} null trials {d['sr0_ann']:.3f}, skew {d['skew']:.2f}, "
          f"kurtosis {d['kurtosis']:.1f} -> DSR {d['dsr']:.3f}")
    p = pbo(m)
    print(f"PBO (CSCV, 16 blocks, {p['splits']} splits): {p['pbo']:.3f}  "
          f"(median logit {p['median_logit']:.2f})")
    if pick != base:
        b = stationary_bootstrap(m[pick], m[base], n=args.boot)
        print(f"Sharpe gain over the baseline #{base}: {b['diff']:+.3f}  90% CI "
              f"[{b['ci90'][0]:+.3f}, {b['ci90'][1]:+.3f}]  P(gain <= 0) = {b['p_le_0']:.3f}")
    table = pd.DataFrame({f"#{pick}": yearly(m[pick], rf), f"#{base}": yearly(m[base], rf)})
    table["diff"] = table.iloc[:, 0] - table.iloc[:, 1]
    print("\nCalendar-year returns (pooled):")
    print(table.map(lambda v: f"{v:+.1%}").to_string())


if __name__ == "__main__":
    main()
