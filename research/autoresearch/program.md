# Strategy autoresearch: the program

An autoresearch loop in the style of Karpathy's `autoresearch`, applied to the portfolio
strategy. The evaluation is fixed, the strategy is code, every trial is logged, and a rule
stated in advance decides what is kept. The ideas come mostly from John Mulvey's group at
Princeton (regime models, regime-aware allocation, trading rules) and closely related work.

```
prepare.py     fixed yardstick: data snapshot, walk-forward regime paths, cells, metrics
strategy.py    the reference strategy (starts as the production strategy, written out)
blocks.py      building blocks the experiments compose (append-only, see the rules)
jmxgb.py       fixed once written: paper-faithful JM-XGB regime forecasts (idea 6)
extend.py      extra ETFs (MDY, AGG) beside the snapshot, for universe experiments
experiments/   one file per candidate: DESCRIPTION + build(ctx) -> Plan
run.py         evaluate, log to results.tsv, apply the keep rule, adopt, causal check, holdout
stats.py       deflated Sharpe, PBO, paired bootstrap over every logged trial
results.tsv    every trial, kept or not
holdout.tsv    the one-time holdout reads
REPORT.md      what was tried, what held up, and what it means for production
```

```bash
.venv/bin/python -m research.autoresearch.prepare                 # once: snapshot + regime paths (~15 min)
.venv/bin/python -m research.autoresearch.jmxgb                   # once: JM-XGB forecasts (~7 min)
.venv/bin/python -m research.autoresearch.extend                  # once: MDY, AGG prices + regime paths
.venv/bin/python -m research.autoresearch.run experiments/a.py experiments/b.py
.venv/bin/python -m research.autoresearch.run --check-causal experiments/a.py
.venv/bin/python -m research.autoresearch.run --adopt 7
.venv/bin/python -m research.autoresearch.stats --pick 18
.venv/bin/python -m research.autoresearch.run --holdout research/autoresearch/strategy.py   # at the end only
```

Data lives under `data/research/` (gitignored, like all of `data/`). Daily returns of every
trial go to `data/research/runs/NNNN.parquet` for the final statistics.

## The yardstick (prepare.py, fixed)

- **Cells:** training window x period. The regime models are refit every year on data
  strictly before the refit date, with inference online, from four training-window starts
  (2003, 2005, 2008, 2010). The training start moves the Sharpe by about 0.2 (DESIGN.md 12.6),
  the largest hidden degree of freedom, so every candidate is scored on all of them:

  | cell | window | period | universe, cash |
  |---|---|---|---|
  | 2003:2007-13 | 2003 | 2007-01 .. 2013-12 | 21 ETFs + SHY, cash SHY |
  | 2003:2014-22 | 2003 | 2014-01 .. 2022-12 | 21 ETFs, cash BIL |
  | 2005:2014-22 | 2005 | 2014-01 .. 2022-12 | 21 ETFs, cash BIL |
  | 2008:2014-22 | 2008 | 2014-01 .. 2022-12 | 21 ETFs, cash BIL |
  | 2010:2014-22 | 2010 | 2014-01 .. 2022-12 | 21 ETFs, cash BIL |

  The first two cells come from one backtest that starts in 2007.
- **Execution:** fills at the close one session after the signal, 5 bps per unit of turnover.
- **Timing luck:** each cell is the mean over two decision schedules, shifted 0 and 10
  sessions.
- **Metric:** Sharpe in excess of the 13-week T-bill. **Score** = mean cell Sharpe. Shown
  alongside: min cell Sharpe, mean and worst drawdown, CAGR, turnover.
- **Dev / holdout:** the search sees data up to 2022-12-30 only. The holdout (2023-01-03
  onward) is read once, at the end.

The baseline (row 1) reproduces the published production figures exactly. Offset 0 over
2007-2013 gives Sharpe 0.544, CAGR 5.3%, max drawdown -20.2%, against 0.54 / 5.3% / -20% in
DESIGN.md.

## The keep rule (fixed before the first experiment ran)

Against the reference row (the last adopted, else the baseline), all three must hold:

1. score at least **+0.02** higher;
2. a higher Sharpe in at least **4 of the 5** cells;
3. a worst-cell drawdown no more than **1.5 points** deeper.

`run.py` writes the verdict as `pass` or `fail`. Adopting a passing row is a separate step,
`--adopt`, taken only after `--check-causal` prints OK.

Passing is necessary, not sufficient. The cells share most of their data: four cover the
same 2014-2022 period, and a single-backtest Sharpe difference under about 0.1 is noise
(DESIGN.md 12). What goes to production is decided at the end, by the deflated Sharpe ratio,
the probability of backtest overfitting and the holdout read, never by the dev score alone.

## Rules

1. **Edit only strategy files.** Experiments go in `experiments/`; `prepare.py` and the
   metric code in `run.py` stay fixed. `blocks.py` is append-only: never change what an
   existing block computes. Add a new block, or a keyword whose default keeps the old
   behavior, so every logged row still reproduces from its file.
2. **Causality.** A value used at decision date t may use data up to and including t's
   close, and nothing later. `ctx` holds data to the end of the evaluation, not to t.
   Nothing that changes a target may be carried between calls. `--check-causal` rebuilds the
   strategy on data cut at four dates and must match the full-data targets exactly.
3. **Log everything.** Every evaluation is a row, including failures, guardrails and bug
   runs; a buggy run is fixed in a new file and gets a new row. The trial count is what the
   deflated Sharpe corrects for.
4. **Parameters come from the source** or from a small grid named before the run. No
   fine-tuning a passing idea on the dev cells.
5. **The holdout is read once**, at the end, for the final strategy and the baseline. Nothing
   is changed after it.
6. **Never commit data**, holdings or credentials. `results.tsv` holds metrics only.

## Guardrail baselines

These run alongside the candidates, are never adopted, and put the scores in context.
The independent replication of Shu, Yu & Mulvey (2024) found that honest simple baselines
erased most of the claimed regime-timing edge.

- **SPY buy-and-hold.**
- **60/40 SPY/IEF**, rebalanced monthly.
- **Equal weight** across the long-risk ETFs, rebalanced monthly.
- **200-day moving-average timing:** SPY when ^GSPC closes above its 200-day average,
  otherwise cash.

## Idea backlog

From a scan of the Mulvey-group literature (sources below). The two papers that set the
first batch's parameters, DAA and Nystrup et al., were read in full. The DAA §4
specification was re-checked against the paper before batch 1. "Tested" refers to DESIGN.md
§12.

| # | Idea | Step | Source | Status |
|---|---|---|---|---|
| 1 | Min-variance among regime-bullish assets: mu = 10 bp if bullish else 0, max w'mu - 10 w'Sw, w <= 0.4, 1'w <= 1, EWM cov (halflife 252) | optimizer | DAA §4.2 | row 2: fail |
| 1b | Equal weight among bullish assets | optimizer | DAA §4.4 | row 3: fail |
| 2 | Breadth-to-cash: if 25% or fewer of the assets are bullish, move to cash | overlay | DAA §4.2-4.4 | rows 4, 5 (with 1): fail |
| 3 | Mean-variance utility with partial cash (no full-investment constraint) | optimizer | DAA §4.3 | row 6: fail |
| 4 | Drawdown-controlled risk aversion (cushion) | overlay | Nystrup et al. 2019 | not run (needs a shadow NAV) |
| 5 | Progressive consensus de-risk: sleeve exposure falls as the share of bearish assets rises | overlay | Li & Mulvey 2026 (secondary) | rows 7, 17-19: row 18 passed, adopted as the search's reference (not in production) |
| 6 | Paper-faithful JM-XGB forecasts (in-sample JM labels, XGBoost, probability smoothing) | forecast | DAA §3 | rows 20-22: fail |
| 7 | Return-optimal hindsight labels plus pooled GBT | forecast | Li & Mulvey 2026 (secondary) | not run |
| 8 | Dual-regime universes: defensive set in a market bear, growth set in a bull | constraint | Luo & Mulvey 2026 (abstract) | row 16: fail |
| 9 | 200-day MA: gate the SPY blend, vote with the regime, or filter assets | overlay | replication of Shu, Yu & Mulvey 2024 | row 8 (gate): fail |
| 10 | Volatility-target overlay, de-risk only | overlay | Harvey et al. 2018; Moreira & Muir 2017 | row 9: fail |
| 11 | Black-Litterman posterior with regime views | estimation | Shu & Mulvey 2025 (JPM) | not run |
| 12 | Probability smoothing per asset class | forecast | DAA fn. 14 | partly tested (hl 5 neutral) |
| 13 | Fixed jump penalty per asset class | regime model | DAA; Shu, Yu & Mulvey 2024 | not run (refit) |
| 14 | Excess-return and log-drawdown features | regime model | DAA; Shu, Yu & Mulvey 2024 | not run (refit; JM-XGB uses them) |
| 15 | Rolling 11-year training window, 6-month refits | regime model | DAA | not run (refit) |
| 16 | Higher jump penalty grid | regime model | Aydinhan, Kolm, Mulvey & Shu 2024 | not run (refit) |
| 17 | Covariance ablations: plain EWM, probability-mixed correlation | estimation | DAA; Uysal & Mulvey 2021 | rows 14, 15: fail |
| 18 | Sparse jump model with macro features (market model) | regime model | Shu & Mulvey 2025; Nie, Bosancic & Mulvey 2024 | not run (refit) |
| 19 | Multi-period MPC with regime forecasts | optimizer | Nystrup et al. 2019; Li, Uysal & Mulvey 2022 | not run |

"Refit" ideas change the regime models themselves, which means recomputing the
walk-forward paths (`prepare.py`, about 15 minutes for each variant).

### Universe ideas (added mid-search, at the user's request)

Each changes the universe everywhere: what the optimizer may hold, and what the consensus
share counts. Thresholds and every other setting stay as they are.

| # | Idea | Source | Status |
|---|---|---|---|
| U1 | Drop the inverse ETFs (SH, PSQ) | DESIGN.md 12.2 (one window: 0.80 -> 0.77) | row 23 (on #18): fail; row 27 (on production): attribution. Adopted in production 2026-12-18 (`never_hold_categories`, REPORT.md) |
| U2 | One ETF per asset class: SPY IWM EFA EEM VNQ TLT IEF LQD HYG GLD DBC + cash | | row 24: fail |
| U3 | DAA's 12 asset classes: U2 with MDY and AGG for TLT | DAA | row 25: fail |
| U4 | The 21 ETFs plus MDY and AGG | DAA | row 26: fail |

MDY and AGG are not in the snapshot. `extend.py` adds them on the same calendar and cut, with
regime paths built by the same walk-forward code. A strategy opts in with
`EXTRA_ASSETS = ("MDY", "AGG")`.

### Sources

- **DAA:** Shu, Yu & Mulvey (2025), Dynamic asset allocation with asset-specific regime
  forecasts. *Annals of Operations Research* 346:285-318, doi:10.1007/s10479-024-06266-0,
  arXiv:2406.09578.
- Shu, Yu & Mulvey (2024), Downside risk reduction using regime-switching signals: a
  statistical jump model approach. *Journal of Asset Management* 25(5):493-507,
  arXiv:2402.05272.
- Shu & Mulvey (2025), Dynamic factor allocation leveraging regime-switching signals. *Journal
  of Portfolio Management* 51(3), arXiv:2410.14841.
- Aydinhan, Kolm, Mulvey & Shu (2024), Identifying patterns in financial markets: extending
  the statistical jump model for regime identification. *Annals of Operations Research*,
  doi:10.1007/s10479-024-06035-z.
- Li, Mulvey & Fabozzi (2026), the smart trading rule (already in production,
  `core/execution/smart_rule.py`).
- Li & Mulvey (2026), Return-optimal regime labels and progressive risk overlays, SSRN 7434978.
  Only secondary sources could be read.
- Luo & Mulvey (2026), Regime-aware asset allocation with dual-regime signals, *JFDS* 8(3),
  SSRN 6933278. Abstract only.
- Nystrup, Boyd, Lindström & Madsen (2019), Multi-period portfolio selection with drawdown
  control. *Annals of Operations Research* 282:245-271.
- Harvey et al. (2018), The impact of volatility targeting. *JPM* 45(1):14-33. Moreira & Muir
  (2017), Volatility-managed portfolios. *JF* 72(4).
- Uysal & Mulvey (2021), *JFDS* 3(2); Li, Uysal & Mulvey (2022), *EJOR* 299(3).
- An independent replication of Shu, Yu & Mulvey (2024), Praxis/MarketGraphs (2026), not peer
  reviewed. It is the source of the guardrail list.

## Final analysis (once the search stops)

1. **Deflated Sharpe ratio** (Bailey & López de Prado 2014) of the chosen strategy, given the
   number of trials and the spread of their Sharpes.
2. **Probability of backtest overfitting** by combinatorially symmetric cross-validation
   (Bailey, Borwein, López de Prado & Zhu 2017), over the matrix of trial returns.
3. **Paired block bootstrap** of the chosen strategy's Sharpe difference against the baseline.
4. **One holdout read** (2023-01-03 onward) of the chosen strategy and the baseline.

The 2023+ holdout is not pristine for the production configuration. The 2026-12 review that
chose it had seen those years, so the baseline's holdout figure is optimistic. It is still
out of sample for every change made in this search.

**Amendment, recorded before any holdout read.** The user's universe question gets its own
read, so there are three:
- the final strategy, #18;
- the baseline, #1;
- #27, production without SH and PSQ.

The reads are reported side by side and are not used to choose among them. The #27 read is
not pristine either: DESIGN.md 12.2 measured the same removal over 2014-2026.

## Round 2: Sharpe (2026-12-18, after PR 4)

The user asked for strategies that might raise the Sharpe ratio. The yardstick, the rules
and the keep rule stay as they are. What changes:

- **Reference.** #27, production without SH and PSQ, is what the live app runs since PR 4.
  `run.py --reference` re-runs its file and logs it as a `reference` row. That row must
  reproduce #27 exactly. It is not a new trial: `stats.py` leaves it out of the count.
  Round-2 rows are judged against it, or against a round-2 row adopted later.
- **Trial count.** The deflated Sharpe and the PBO count every candidate of both rounds.
- **Evidence for production.** Passing the keep rule is necessary, not sufficient. A
  recommendation also needs the paired bootstrap against #27 (`stats.py --base 27`) and a
  holdout read.
- **Holdout.** The 2023+ holdout has been read for #1, #18 and #27, and #27 was adopted
  partly on its read, so it is not clean for anything built on #27. At most two round-2
  strategies get one read each, named in a commit before any read. Those reads are a
  second look, reported beside #27's read, not a decision rule.

### Batch A (named before any round-2 run)

| # | Idea | Parameters | Why |
|---|---|---|---|
| R1 | Live hurdle | the tangency's risk-free hurdle is the 13-week T-bill yield at the decision close (^IRX), computed as the live app does, instead of a fixed 2.5% a year | parity: `Services.optimal` uses ^IRX, while every backtest (this harness, `strategy_review.py`, `backtest_sweeps.py`) used 2.5% |

R1 is a parity question as much as an idea. Production should run the research reference:
if R1 is adopted, the backtests should switch to the live hurdle; if not, the live app
should use the fixed hurdle that every validation used.

**R1 result (#29): fail, 0.580 against 0.711, worse in all five cells.** The cause is the
cash ETF inside the tangency, not the hurdle level. BIL's mean is estimated from trailing
returns, roughly the past year's yield, while the hurdle is today's yield. Whenever they
differ, the optimizer sees a nearly riskless asset with a non-zero excess return:
- after rate cuts, BIL's trailing mean exceeds the live hurdle, and BIL goes to the cap. Cash
  averaged 24% in 2009-15 and 32% in 2020-21 under R1, against 6% and 2% under #27;
- with a near-zero excess, BIL still serves as filler that loosens the 40% cap, because its
  variance is tiny.

Under the fixed 2.5% hurdle this was dormant in 2009-2021, when T-bills yielded less than
2.5%. It is active whenever they yield more: 2007-08, and 2023 to today. #27 targets about
30% BIL in every year since 2023, and both hurdles give 30% BIL and 30% UUP on 2026-12-17.

### Batch B1: cash outside the tangency (named before its runs)

Sharpe does not change when cash is mixed in, so the cash ETF has no role in a tangency
portfolio. These keep cash out of it. Cash enters only when no portfolio clears the hurdle,
through the existing fallback.

| # | Idea | Parameters |
|---|---|---|
| R2 | Cash outside the tangency, live hurdle | the tangency excludes BIL and SHY; the hurdle is the T-bill yield at the decision close |
| R3 | Cash outside the tangency, fixed hurdle | the tangency excludes BIL and SHY; the hurdle stays 2.5% a year |

R2 is the textbook tangency. R3 keeps the risk appetite every validation used. The dev data
has few years with T-bills above 2.5%, where the two matter most, so either one is a
candidate for a holdout read.

**B1 results: both fail.**

| # | Score | Cells better than #27 | Worst drawdown |
|---|---|---|---|
| R2 (#30) | 0.620 | 0 of 5 | −25.6% |
| R3 (#31) | 0.679 | 1 of 5 | −28.7% |
| #27 | 0.711 | | −21.5% |

- **R3 loses only in 2007-13** (0.453 against 0.615). Its four 2014-22 cells average 0.736,
  the same as #27's 0.735. With a fixed 2.5% hurdle, BIL inside the tangency mattered
  little while T-bills yielded less than 2.5%. In 2007-08, when they yielded more, its
  excess return was positive. #27 then held about 21% cash, ballast for the 2008 crash that
  R3 did not have.
- **With cash outside the tangency, the fixed hurdle beat the live one in all four
  2014-22 cells** (R3 against R2). The live one won only 2007-13.
- **What this means for #27.** Cash inside the tangency at a fixed 2.5% hurdle acts as a
  rate rule: the strategy holds BIL, up to the cap, whenever BIL's trailing return
  exceeds 2.5%. That paid in 2007-08. The dev runs (2007-2022) have no other stretch
  with T-bills above 2.5%, so the rule rests on one episode. The years 2023 to today are
  the second, and they are in the holdout.

### Batch B2 (named after a literature scan, before its runs)

The scan ranked ten ideas by evidence, fit to this strategy and cost. Four are run, plus
two sensitivity rows:

| # | Idea | Parameters | Source |
|---|---|---|---|
| R4 | Average over training windows | equal-weight average of #27's targets from the four training windows (fits from 2003, 2005, 2008, 2010); a window without estimates yet sits out; the smart rule prices moves with the members' average mean | Pesaran & Pick (2011), forecasts averaged over estimation windows |
| R5 | Tangency plus minimum variance | the 75% strategy sleeve is half #27's tangency and half the long-only minimum-variance portfolio of the long-risk assets (same covariance, 40% cap) | Kan & Zhou (2007); Tu & Zhou (2011) for a 50% weight when it can't be estimated |
| R6 | Resampled efficiency | the average of 500 tangencies, each from 727 simulated daily returns drawn from N(μ, Σ); 727 days is the effective sample of the estimator's 252-day halflife | Michaud (1998); Michaud & Michaud (2008) |
| R7 | Correlation shrinkage (EPO) | `corr_shrinkage` 0.50 instead of 0.10 | Pedersen, Babu & Levine (2021) |
| S1, S2 | Hurdle sensitivity | #27 with a fixed hurdle of 1.5% and of 3.5% a year | not candidates |

- **Reading R4.** Under R4 the four 2014-22 cells are nearly one strategy, so "better in 4
  of 5 cells" mostly asks which single window was luckiest. The keep rule applies
  unchanged. The report also compares R4's 2014-22 Sharpe with the mean of #27's four
  cells (0.735).
- **S1 and S2** measure how much #27 depends on 2.5%, a constant chosen as a simplification
  in 2026-06 and never tuned. They are not candidates, whatever they score. They count as
  trials in the deflated Sharpe and the PBO.
- **Not run:**
  - **Black-Litterman with regime views** (Shu & Mulvey 2025). It has many free
    parameters (view confidence, prior, view caps), and the only evidence is the authors'
    own, on equity factors. DESIGN.md 12.3 found more mean shrinkage worse.
  - **An equal-Sharpe prior on the means.** It was drafted and dropped before any run, for
    the same reason. On regime vols it also raises the means of assets in bear regimes,
    which weakens the signal.
  - **A larger jump penalty** (backlog #16). The continuous model charges λ for a full
    switch and λ/4 for a half one, so 35 is mild. But DESIGN.md 12.4 found 20-75 flat, the
    test needs refits, and the gain is likelier in turnover than in Sharpe.
  - **Rolling 11-year training windows, a risk-parity anchor, multi-period MPC.** Each has
    weak or unreplicated evidence, or needs refits.
- **Holdout reads, named now.** Two at most:
  - **R1.** It shows what the live hurdle would have done in 2023-2026, the one long
    stretch with T-bills above 2.5%.
  - **The best passing candidate.** That is the R4-R7 row with the highest dev score that
    passes the keep rule, if one does.

  No other round-2 row gets a holdout read.

**B2 results: none passes.** Every row passed the look-ahead probe.

| # | Score | Cells better than #27 | Worst drawdown | Pooled Sharpe vs #27 (90% CI) |
|---|---|---|---|---|
| R4 (#32) | 0.699 | 2 of 5 | −22.6% | −0.029 [−0.066, +0.007] |
| R5 (#33) | 0.696 | 2 of 5 | −21.7% | −0.020 [−0.123, +0.086] |
| R6 (#37) | 0.664 | 1 of 5 | −23.7% | |
| R7 (#34) | 0.624 | 1 of 5 | −20.8% | |
| S1 (#35) | 0.668 | 0 of 5 | −21.3% | |
| S2 (#36) | 0.702 | 1 of 5 | −22.9% | |
| #27 | 0.711 | | −21.5% | |

- R4's four 2014-22 cells average 0.734, against 0.735 for #27's.
- **Holdout.** R1 was read as named (holdout #4): 0.857 against #27's 0.795, a pooled
  Sharpe gain of +0.050 [−0.126, +0.210]. On the dev data it lost 0.152 [−0.233, −0.061].
  No B2 candidate passed, so the second read was not used.
- **Statistics, both rounds.** 32 candidates. PBO 0.75. Deflated Sharpe of the best dev
  score (#23) 0.990.
- **Adopted (2026-12-18).** The fixed 2.5% hurdle runs live, the rule named before R1 ran
  (`hurdle_rate_annual`, DESIGN.md 12.9). Nothing else from round 2 was adopted.
