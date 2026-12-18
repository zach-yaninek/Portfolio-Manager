# Autoresearch report: strategy and universe changes (2026-12-18)

27 trials of ideas mostly from John Mulvey's group: 23 candidates and 4 simple guardrail
baselines. Each was scored on five walk-forward cells (2007-2022), with a keep rule fixed
before the first run. Rules, sources and the idea backlog are in [program.md](program.md); every
trial is a row in [results.tsv](results.tsv).

## Bottom line

1. **Drop the two inverse ETFs (SH, PSQ).** This is the best-supported change, and the one
   adopted (below).
   - Dev data: pooled Sharpe +0.04 over production, better in 4 of 5 cells,
     P(no gain) = 0.10.
   - 2023-2026 holdout: pooled Sharpe +0.16, better in all 4 cells, 90% interval
     [+0.02, +0.29].
   - Return is higher, and drawdowns are a little deeper.
   - The catch: the inverse ETFs enter the backtests in 2010 at the earliest, so a 2008-style
     bear market never tests them as a hedge.
2. **The consensus de-risk overlay (#18) is a drawdown dial, not a Sharpe improvement.** It is
   the one trial that passed the keep rule.
   - Dev data: worst drawdown falls from −21.5% to −12.0%. CAGR falls by 1.4 points a year
     (6.9% to 5.5%), and trade days go from about 7 a year to 19.
   - Its Sharpe gain is not distinguishable from zero on the dev data or on the holdout.
   - Worth it only if a smaller drawdown matters more to you than the return and the extra
     trades.
3. **Nothing else beat production.**
   - DAA's optimizers and breadth rule.
   - Paper-faithful JM-XGB regime forecasts.
   - Volatility targeting and the 200-day gate.
   - Covariance ablations and dual-regime universes.
   - Every smaller or larger universe.

   Several of these lost 0.1-0.25 of Sharpe.

**Adopted 2026-12-18: item 1 only.** `config/strategy.yaml` sets
`never_hold_categories: [inverse]`.
- SH and PSQ stay in the estimates (regimes, moments, correlations) and get zero weight, so the
  next rebalance sells a held position.
- That is what #27 tested. With the setting, the production target function
  (`core.backtest.make_regime_target_fn`) reproduces #27 bit for bit in all eight dev runs.
- The first version of this report suggested `exclude_categories: [stock, inverse]` instead.
  That would also drop them from the estimates, and a held position would sit outside the
  strategy, never sold.
- The overlay (#18) was not adopted.

## How the search worked

- **Yardstick** (`prepare.py`, fixed). Regime models are refit yearly on expanding windows from
  four training starts (2003, 2005, 2008, 2010), with online inference. That gives five cells:
  2007-13 from the 2003 window, and 2014-22 from each window.
  - Fills one session after the signal, 5 bps costs, and Sharpe in excess of T-bills.
  - Each cell is the mean of two decision schedules, 10 sessions apart.
  - Score = mean cell Sharpe. The search saw data to 2022-12-30 only.
- **Keep rule** (fixed in advance). Against the reference, a candidate needs all three:
  - a score at least 0.02 higher;
  - a better Sharpe in at least 4 of the 5 cells;
  - a worst drawdown no more than 1.5 points deeper.

  The reference was the baseline (#1) until #18 was adopted.
- **Discipline.**
  - Every evaluation is logged, failures included.
  - Every strategy file passes a look-ahead probe: rebuilt on data cut at four dates, its
    targets match the full-data targets exactly. The JM-XGB forecasts, recomputed on data cut
    at 2017-08-15, match the cache exactly.
  - The baseline is reproduced bit for bit from its file.
  - The holdout (2023-01-03 to 2026-12-17) was read once, for three strategies. Commit 73b261c
    named them before any read.

## All trials

Score = mean dev-cell Sharpe; "vs #1" and "Cells > #1" compare with production. The verdict
applies the keep rule against the reference at the time. Rows 2-17 were judged against #1 and
rows 19-27 against #18. Rows 21 and 27 are attribution runs: their comparison of interest is
with #1, which the "vs #1" column shows.

| # | Trial | Score | vs #1 | Cells > #1 | Worst DD | CAGR | Turnover | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Production baseline | 0.684 | +0.000 | — | -21.5% | 6.9% | 5.0 | baseline |
| 2 | DAA MinVar among bullish assets | 0.549 | -0.135 | 1/5 | -27.9% | 5.0% | 3.6 | fail |
| 3 | DAA equal weight among bullish assets | 0.440 | -0.244 | 0/5 | -28.7% | 5.2% | 4.0 | fail |
| 4 | Production + breadth-to-cash (≤25% bullish) | 0.649 | -0.035 | 3/5 | -17.3% | 6.1% | 8.5 | fail |
| 5 | DAA MinVar + breadth-to-cash | 0.565 | -0.120 | 2/5 | -18.1% | 4.6% | 7.0 | fail |
| 6 | Mean-variance utility with partial cash (γ=5) | 0.465 | -0.220 | 0/5 | -29.7% | 5.9% | 6.9 | fail |
| 7 | Production + consensus de-risk 0.4→0.7 | 0.705 | +0.020 | 3/5 | -12.3% | 5.8% | 9.2 | fail |
| 8 | Production + SPY blend gated by SMA200 | 0.652 | -0.033 | 1/5 | -14.4% | 5.6% | 10.3 | fail |
| 9 | Production + 10% vol-target overlay | 0.676 | -0.009 | 3/5 | -19.9% | 6.2% | 6.2 | fail |
| 10 | Guardrail: SPY buy-and-hold | 0.548 | -0.136 | 0/5 | -55.2% | 9.6% | 0.1 | guardrail |
| 11 | Guardrail: 60/40 SPY/IEF | 0.615 | -0.070 | 0/5 | -32.3% | 7.0% | 0.3 | guardrail |
| 12 | Guardrail: equal weight | 0.575 | -0.110 | 0/5 | -31.9% | 6.5% | 0.2 | guardrail |
| 13 | Guardrail: SMA200 timing | 0.559 | -0.126 | 1/5 | -20.2% | 6.8% | 13.6 | guardrail |
| 14 | Plain EWM covariance (no regime vol/corr) | 0.615 | -0.070 | 1/5 | -23.1% | 5.8% | 5.1 | fail |
| 15 | Probability-mixed correlation | 0.686 | +0.002 | 4/5 | -21.5% | 6.9% | 5.0 | fail |
| 16 | Dual-regime universes (bear → defensive set) | 0.655 | -0.029 | 1/5 | -20.4% | 6.8% | 5.2 | fail |
| 17 | Consensus 0.4→0.7, no overlay trigger | 0.712 | +0.027 | 3/5 | -13.3% | 6.0% | 6.2 | fail |
| 18 | **Consensus de-risk 0.3→0.6 (adopted)** | 0.708 | +0.023 | 4/5 | -12.0% | 5.5% | 9.8 | adopted |
| 19 | Consensus 0.5→0.8 | 0.662 | -0.023 | 2/5 | -14.1% | 5.8% | 9.0 | fail |
| 20 | #18 with JM-XGB forecasts | 0.637 | -0.047 | 1/5 | -16.7% | 5.3% | 10.0 | fail |
| 21 | Production with JM-XGB forecast layer | 0.597 | -0.087 | 1/5 | -21.1% | 6.6% | 3.7 | fail |
| 22 | DAA MinVar(JM-XGB) + breadth-to-cash | 0.590 | -0.094 | 1/5 | -21.8% | 5.3% | 6.1 | fail |
| 23 | #18 without SH, PSQ | 0.727 | +0.043 | 4/5 | -12.6% | 5.8% | 9.5 | fail |
| 24 | #18 on an 11-ETF asset-class core | 0.564 | -0.121 | 1/5 | -13.3% | 4.8% | 9.5 | fail |
| 25 | #18 on DAA's 12 asset classes (+MDY, AGG) | 0.531 | -0.153 | 1/5 | -14.3% | 4.7% | 9.1 | fail |
| 26 | #18 plus MDY and AGG | 0.665 | -0.020 | 2/5 | -12.3% | 5.2% | 9.8 | fail |
| 27 | **Production without SH, PSQ** | 0.711 | +0.026 | 4/5 | -21.5% | 7.4% | 5.1 | fail |

## What held up

### Dropping the inverse ETFs (#27; #23 on top of #18)

Production holds SH or PSQ more often than one would expect from a crash hedge.
- **How often.** On 41-58% of days across the eight dev runs, at 7-9% of the portfolio when
  held, or about 3.5% on average.
- **When it enters.** After market weakness: SPY's return over the previous three months
  averaged −5% to +2% at entry.
- **What follows.** Markets mostly rise while the hedge is held. SPY's next-month return
  averaged 1.1-1.9% on those days, against 0.8-1.0% on all days.

The optimizer values the hedge for its negative correlation with equities. Its regime model
turns bullish after the market falls and flips back late, so the hedge is mostly paid for in
rising markets.

| | Dev 2007-2022 | Holdout 2023-2026 |
|---|---|---|
| Sharpe gain over production (pooled, paired bootstrap) | +0.041, 90% CI [−0.010, +0.093], P(≤0) = 0.10 | +0.155, 90% CI [+0.015, +0.294], P(≤0) = 0.03 |
| Cells better than production | 4 of 5 (2008 window: 0.803 vs 0.849) | 4 of 4 (0.64/0.89/0.91/0.74 vs 0.60/0.71/0.70/0.58) |
| CAGR | 7.4% vs 6.9% (mean of cells) | 10.6% vs 8.2% (pooled) |
| Drawdown | worst cell unchanged (−21.5%) | pooled max −7.1% vs −5.8%; volatility 7.1% vs 5.5% |

- **Gains by year.** The dev gains come from rebound years: 2010 +5.0%, 2011 +1.4%, 2016 +1.1%,
  2019 +1.7% and 2021 +1.2%. The hedges helped in 2020, where removing them cost −1.5%, and made
  no difference in 2022 (+0.4%).
- **Holdout.** #27 beat production in every holdout year: 2023 +1.3, 2024 +2.5, 2025 +4.4 and
  2026 +1.1 points.
- **On top of #18.** The same change gave #23, the highest dev score of the search (0.727).
  Against #18 it gained +0.0196, just under the +0.02 bar, with 3 of 5 cells better.

**Caveats.**
- The inverse ETFs need three years of history before a regime model is fit, so they enter the
  backtests in 2010 at the earliest. The case where they should pay most, a long 2008-style
  bear market, is not in the evidence.
- The 2023-2026 holdout was mostly a bull market. SPY rose 26%, 25%, 18% and 6% (2026 to
  December 17), with one sharp sell-off of −18.8% in spring 2025.
- DESIGN.md 12.2 found the opposite (0.80 → 0.77). That test ran on the June 2026 operating point
  (weekly decisions, 5-day smart-rule horizon, 30% cap), before the December 2026 package. Its
  21-ETF row is that configuration's 8.4% / 0.80 / −16.3%. It also covered 2023-2026, so this
  holdout read is not pristine.
- Under the current configuration, the sign is positive in every cell and every holdout year
  except the 2008 window's dev cell.

### Consensus de-risking (#7 → #18)

From Li & Mulvey (2026), known only through secondary sources.
- **Signal.** s is the share of the 18 long-risk ETFs whose regime model is bearish.
- **Scaling.** The 75% strategy sleeve keeps clip((0.6 − s) / 0.3, 0, 1) of its weight, and
  the rest goes to cash.
- **When it trades.** A rebalance fires when that exposure crosses a quarter step. A move into
  cash of 15 points or more is exempt from the smart rule's veto, because that rule prices
  return, not risk.

| | Production (#1) | Overlay (#18) |
|---|---|---|
| Dev score / worst drawdown | 0.684 / −21.5% | 0.708 / −12.0% |
| Dev CAGR / turnover / trade days a year | 6.9% / 5.0 / ~7 | 5.5% / 9.8 / ~19 |
| Sharpe gain over production, dev (bootstrap) | | +0.044, 90% CI [−0.128, +0.208], P(≤0) = 0.35 |
| Holdout score / pooled CAGR / pooled max drawdown | 0.648 / 8.2% / −5.8% | 0.744 / 8.2% / −6.2% |
| Sharpe gain over production, holdout | | +0.071, 90% CI [−0.190, +0.380], P(≤0) = 0.34 |

- **Drawdown reduction.** This part is mechanical and robust: worst drawdowns of −10.7% to
  −12.0% in every cell, against −13.5% to −21.5%.
- **Sharpe.** The gain is not robust:
  - It comes mostly from 2009 (+5.9%). It loses in rallies: 2013 −5.2%, 2020 −5.3%, 2021 −3.8%.
  - Its neighbours differ a lot: #17 (no trigger) 0.712, #19 (0.5→0.8) 0.662.
  - #18 itself was chosen as a neighbour of #7, which narrowly failed. That is a forking path.
  - On the holdout it matched production's return with lower volatility; drawdowns were similar.

## What did not work

- **DAA's portfolios** (#2, #3, #5, #6). Min-variance or equal weight among bullish assets,
  plus the mean-variance utility, lost 0.12-0.24 of Sharpe. All but #5 also deepened
  drawdowns. They
  discard production's regime-conditional return and risk estimates, which carry the edge.
- **Breadth-to-cash** (#4), going to cash when 25% or fewer of assets are bullish. It cut
  drawdowns (−17.3%) but cost 0.035. The graded consensus overlay does the same job better.
- **JM-XGB regime forecasts** (#20-22). These are DAA §3, made walk-forward in `jmxgb.py`:
  in-sample jump-model labels, XGBoost on return and macro features, and smoothing by asset
  class. They checked causal exactly.
  - As 0/1 timing signals per asset, they roughly tie production's online jump models. The
    mean Sharpe across the ETFs in the 2003/2005/2008/2010 windows was 0.30/0.21/0.21/0.07,
    against 0.26/0.20/0.20/0.09, with buy-and-hold at 0.27/0.19/0.19/0.19.
  - In portfolios they lose 0.07-0.09 against the strategy each one modifies.
  - The paper's large per-asset gains do not reproduce for our ETFs (2003 window, 2007-2022).
    For example, emerging markets went from 0.20 to 0.85 in the paper, against −0.23 here; high
    yield from 0.67 to 1.88, against 0.10.
  - Our adaptations may explain part of the gap: fixed λ, expanding yearly refits, and proxy
    macro series. Index data with stale pricing, which makes bond indices look timeable, is a
    further unverified explanation.
- **Overlays** (#8, #9). A 200-day gate on the SPY blend and a 10% vol target are both below
  production.
- **Estimation** (#14, #15). A plain EWM covariance loses 0.07, so the regime covariance
  matters. Probability-mixed correlation is neutral (+0.002).
- **Universes** (#16, #24-26).
  - Dual-regime universes, on production: −0.03.
  - The other three are measured against #18, which they modify:
    - an 11-ETF one-per-asset-class core: −0.14;
    - DAA's 12 asset classes: −0.18;
    - adding MDY and AGG to the 21: −0.04.

  Production's holdings explain the losses. It relies on SPY (mostly the 25% blend), QQQ, the
  dollar (UUP), LQD, min-vol and defensive sectors (USMV, XLV, XLP), and Treasuries. It rarely
  holds EFA, EEM, VNQ, IWM or DBC (3% or less each, on average), so a core universe forces it
  into the assets it avoids. #24 did better than #18 in 2007-13 (0.70 vs 0.67). Both smaller
  universes did much worse in every 2014-22 cell. That points to US large-cap and defensive leadership in 2014-22, which may not
  last.

## Overfitting checks (stats.py)

- **Deflated Sharpe.** It is 0.986 for #18 and 0.985 for #27. With 23 candidate trials, the
  expected best null Sharpe is 0.15. This only says the strategy family has a positive Sharpe;
  it does not test improvement over production.
- **Probability of backtest overfitting.** CSCV over 16 yearly blocks and 12,870 splits gives
  0.70. Picking the trial with the best dev score is more likely than not to land below the
  median out of sample, so the dev ranking among the top candidates is noise. Only the paired
  comparisons above carry information.
- **Trial count.** It understates the true search. The December 2026 review (DESIGN.md 12)
  tried many configurations on the same years before this search started.

## Not run

These ideas need recomputing the regime models, about 15 minutes per variant:
- per-asset-class jump penalties;
- DAA's features;
- a rolling 11-year training window;
- a higher λ grid;
- a sparse jump model with macro features for the market.

Also not run: drawdown-controlled risk aversion (it needs a shadow NAV), return-optimal labels
with pooled GBT, Black-Litterman with regime views, and multi-period MPC. DESIGN.md 12.7's
suggestion of a rolling training window remains the most interesting of these.

## Reproduce

```bash
.venv/bin/python -m research.autoresearch.prepare      # snapshot + regime paths
.venv/bin/python -m research.autoresearch.jmxgb        # JM-XGB forecasts
.venv/bin/python -m research.autoresearch.extend       # MDY, AGG
.venv/bin/python -m research.autoresearch.run research/autoresearch/experiments/e22_production_no_inverse.py
.venv/bin/python -m research.autoresearch.stats --pick 27
```

Data stays under `data/research/` (gitignored). Price downloads after 2026-12-17 change the
snapshot dates, and so the cached regime paths. Re-running `prepare` on a new snapshot gives
new numbers, not these.
