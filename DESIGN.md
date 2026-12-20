# Regime-Aware Portfolio Manager — Design Document

A local web app for quantitative active portfolio management of a Robinhood brokerage
account, built on statistical jump models for regime identification and regime-aware
portfolio optimization.

**Guiding research** (in `research-references/`):

1. Aydınhan, Kolm, Mulvey & Shu (2024), *Identifying patterns in financial markets:
   extending the statistical jump model for regime identification*, Annals of Operations
   Research — the **continuous jump model (CJM)** that produces soft regime probabilities.
2. Shu, Yu & Mulvey (2025), *Dynamic asset allocation with asset-specific regime
   forecasts*, Annals of Operations Research — the end-to-end pipeline: asset-specific
   JM regimes → gradient-boosted regime forecasts → regime-conditional return/covariance
   estimates → portfolio optimization.
3. Li, Mulvey & Fabozzi (2026), *Smart Trading Rule: A Modular Machine Learning
   Framework for Portfolio Optimization with Transaction Costs*, Journal of Financial
   Data Science — the **two-step execution layer**: optimize frictionless, then trade
   only when expected gain beats transaction cost (`core/execution/smart_rule.py`).
4. Reference implementation: [`jumpmodels`](https://github.com/Yizhan-Oliver-Shu/jump-models)
   (Shu's package; sklearn-style `JumpModel` / `ContinuousJumpModel` with built-in
   feature engineering and time-series CV utilities).

---

## 1. System overview

```
┌─────────────────────────────────────────────────────────────────┐
│  Jupyter notebooks (model research & fitting — human-in-the-loop)│
│  market_regime.ipynb · asset_regimes.ipynb · forecasters.ipynb   │
│  cv_tuning.ipynb · backtest.ipynb                                │
└───────────────┬─────────────────────────────────────────────────┘
                │ writes model artifacts (joblib) + fitted params
                ▼
┌─────────────────────┐     ┌──────────────────────────────────┐
│  data/ (local store) │◄────│  core/  (importable Python pkg)  │
│  prices.parquet      │     │  data · regimes · forecasting    │
│  ledger.sqlite       │     │  estimates · optimize ·          │
│  models/*.joblib     │     │  portfolio · execution           │
└─────────────────────┘     └───────────────┬──────────────────┘
                                            │
                              ┌─────────────▼──────────────┐
                              │  app/  FastAPI backend      │
                              │  REST API + scheduled jobs  │
                              └─────────────┬──────────────┘
                                            │ JSON
                              ┌─────────────▼──────────────┐
                              │  frontend/  React + Vite    │
                              │  3 pages, Robinhood-minimal │
                              └────────────────────────────┘
```

**Key principle:** the notebooks are where models get *fitted and validated* (you stay in
the loop, especially for the market-wide model and CV-based jump-penalty tuning). The app
only *loads and applies* fitted artifacts — it never silently refits. Weekly refresh jobs
re-run the fitting code with frozen hyperparameters; full hyperparameter re-tuning stays
a manual notebook task.

## 2. Tech stack

| Layer | Choice | Rationale |
|---|---|---|
| Models | `jumpmodels`, scikit-learn, XGBoost | CJM from the paper's author; XGBoost for the regime forecaster — the implementation the paper itself uses (Chen & Guestrin 2016), with LightGBM as a selectable alternate backend |
| Optimization | `cvxpy` | Long-only max-Sharpe via convex reformulation |
| Data | `yfinance` → parquet cache; SQLite for trade ledger | Local-first, no broker API dependency |
| Backend | FastAPI + APScheduler | Typed REST API; in-process scheduler for daily/weekly jobs |
| Frontend | React + Vite, hand-rolled minimal CSS | Full control over a Robinhood-minimal aesthetic with zero styling deps (Tailwind considered, custom CSS proved the better fit); good GitHub-portfolio signal |
| Notebooks | Jupyter, sharing `core/` | Fitting procedures live here, importable not copy-pasted |

(Alternative considered: Streamlit/Dash single app — faster to v1, but less control over
aesthetics and weaker as a portfolio piece. Decision pending.)

## 3. Asset universe (~36 assets)

Seeded from current holdings + watchlist, plus diversifiers:

- **Broad equity ETFs:** SPY, QQQ, IWM, EFA, EEM
- **Defensive equity:** XLP (staples), XLU (utilities), XLV (healthcare), USMV
  (min-volatility). *These give the optimizer a middle gear in bear regimes — lower-beta
  equity exposure instead of an all-or-nothing flight to bonds/cash/inverses.*
- **Bonds:** TLT (20y+ Treasury), IEF (7–10y), LQD (IG corporate), HYG (high yield),
  TIP (TIPS — covers inflation regimes where stocks *and* nominal bonds fall together,
  à la 2022), **BIL** (1–3 mo T-bills — doubles as the cash/risk-free sleeve the
  optimizer can retreat to in bear regimes)
- **Alternatives:** GLD (gold), VNQ (real estate), DBC (broad commodities), UUP
  (US dollar — reliably uncorrelated-to-negative with equities in risk-off, with no
  structural negative drift)
- **Inverse:** SH (−1× S&P 500), PSQ (−1× Nasdaq-100). *Deliberately no leveraged
  inverse (SDS/SQQQ): daily-rebalanced leverage decay makes them poison for multi-day
  holds. Even SH/PSQ carry negative long-run drift — they should only ever be selected
  by the optimizer in high-probability bear regimes, which is exactly what the
  regime-conditional estimates encode.* Since 2026-12-18 they stay modeled but are never
  held (`never_hold_categories: [inverse]`). In backtests the optimizer held them mostly
  through rebounds, not bear markets (section 12.8).
- **Individual stocks (current holdings):** NVDA, AAPL, COST, PLTR, GS, MS
- **Individual stocks (watchlist):** V, AXP, XOM, BAC
- **Individual stocks (balance the tech/financials tilt):** MSFT, WMT, JNJ, BRK-B
- **Optional:** IBIT (bitcoin) — launched Jan 2024, so its regime model must be fit on
  BTC-USD history as a proxy; include only if the exposure is wanted.

Soft cap around ~35–40 assets: each member costs a CJM + GBT forecaster to maintain,
and with the 20% per-asset weight cap the optimizer holds roughly 8–15 names anyway —
beyond this size, model-maintenance burden and estimation noise grow faster than
opportunity.

The market-wide regime model is fit on the S&P 500 index (`^GSPC` for long history),
plus one asset-specific JM per universe member.

### 3.1 Universe management via the GUI

Universe membership lives in a SQLite `universe` table (a `universe_seed.yaml` ships in
the repo for reproducible bootstrap). Assets can be added/retired from the frontend
(Analytics page) through a guarded pipeline:

1. **Validate** the ticker via yfinance (exists, equity/ETF, USD-quoted).
2. **History check:** hard floor of 3 years of daily data; warn below 10 years (bear-
   regime samples get thin). A `proxy_ticker` field supports new wrappers with long
   underlying histories (e.g., IBIT ← BTC-USD).
3. **Liquidity check:** minimum ADV and a typical-spread sanity bound.
4. **Blocklist:** leveraged / daily-reset products (SDS, SQQQ, TQQQ, UVXY, …) rejected
   with an explanation; pattern + known-ticker list.
5. **Fit immediately** with the frozen default hyperparameters (CJM + GBT), then mark
   the asset **provisional**: it appears in analytics with a badge, but the optimizer
   excludes it (or caps it at a token weight) until the next weekend refit — or a
   notebook review — promotes it to **active**.
6. **Retire = soft-delete:** history and models are kept; retiring is blocked while a
   position is open. Retired assets can be re-activated.

Asset status (`active` / `provisional` / `retired` / `insufficient-history`) is shown
in the universe list with last-fit date and CV score.

## 4. Regime engine

### 4.1 Market-wide and asset-specific CJMs

- One **market CJM** on S&P 500 daily returns (longest available history; at least
  2005→present so multiple bear markets — 2008, 2020, 2022 — are in sample).
- One **asset CJM** per universe member, fit on that asset's return features
  (following Shu–Yu–Mulvey: each asset gets its own bull/bear labeling).
- **Features** (per the papers / `jumpmodels` examples): EWM returns at multiple
  halflives, EWM downside deviation, EWM Sortino-style ratios — standardized with the
  package's `StandardScalerPD` / `DataClipperStd`.
- **States:** K = 2 (bull/bear) to start. K = 3 (adding a "correction/sideways" state)
  is a stretch goal for the market model.
- **Jump penalty λ:** tuned by time-series cross-validation in notebooks (this is the
  human-in-the-loop step). The CJM's continuous state probabilities give the regime
  probability readouts directly.

### 4.2 Regime forecasting (gradient-boosted trees)

Per the Dynamic Asset Allocation paper: an XGBoost classifier per asset predicting the
next-period regime, trained on:

- the asset's own CJM regime probability and feature set,
- market-level covariates: market CJM probability, VIX level/change, term spread
  (10y–3mo), credit spread proxy (HYG–LQD return spread), recent S&P momentum.

Output: P(bear next week) per asset + market. Trained weekly with frozen
hyperparameters; hyperparameter selection via time-series CV in notebooks.

### 4.3 Estimation windows (answering the "2-year estimates" question)

A fixed 2-year trailing window is **too short for regime-conditional estimation**: a
2-year sample may contain *zero* bear observations, making bear-regime estimates
undefined or garbage. Instead:

- Fit JMs and estimate regime-conditional moments on the **full history** (10+ years),
  with **EWMA weighting (halflife ≈ 1 year)** inside each regime so estimates stay
  recency-tilted — this delivers what a 2-year window is trying to achieve without
  starving the bear-regime sample.
- **Shrinkage:** regime-conditional means shrunk toward long-run means; regime
  covariances = regime-conditional correlations × regime-conditional vols, with
  Ledoit-Wolf shrinkage on the correlation matrix.
- The dashboard still shows a plain **trailing 2-year realized** return/vol/Sharpe next
  to the regime-aware figures, as a sanity benchmark.

**Portfolio-level regime-aware metrics** use the regime mixture: with regime
probabilities p_k, μ_p = w′(Σ_k p_k μ_k) and the mixture covariance includes the
between-regime mean-dispersion term, not just the weighted average of Σ_k.

## 5. Optimization

- **Objective** (config-selectable): long-only maximum Sharpe over the universe:
  max (w′μ − r_f) / √(w′Σw), s.t. w ≥ 0, 1′w = 1 — solved via the standard convex
  reformulation (min y′Σy s.t. y′(μ − r_f) = 1, y ≥ 0; w = y / 1′y). The hurdle r_f is a
  fixed 2.5% a year, as in every backtest (`hurdle_rate_annual`, 12.9). Alternative
  `target_vol` objective: max w′μ s.t. √(w′Σw) ≤ σ_target (frontier point at a chosen
  risk budget; falls back to min-variance when the budget is unattainable). *Sweeps
  showed the realized target-vol frontier bends backwards above ~8% vol — extra risk
  budget buys estimation error, not return (classic error-maximization), so the
  tangency objective stays the default.*
- **Core-satellite blend:** final weights = (1−b)·strategy + b·market
  (`market_blend`, default 25% SPY). The regime strategy de-risks in bears and is
  therefore nearly uncorrelated with SPY when it matters; the blend dominated every
  pure target-vol frontier point in backtest (2014–2026: 6.9% ret / Sharpe 0.97 /
  −14.1% maxDD vs pure tangency 4.4% / 0.81 / −9.0%). The sleeve is exempt from the
  per-asset cap (beta, not a bet) and is held even during cash fallbacks.
- μ, Σ are the **regime-aware mixture estimates** using *forecast* regime probabilities
  (predictive, not just current state).
- **Degenerate case:** if no asset clears r_f (deep-bear forecast), fall back to BIL/cash.
- **Practical constraints:** per-asset weight cap (e.g., 20%) to stop corner solutions;
  optional turnover penalty ‖w − w_prev‖₁ in the objective.
- **No-trade bands:** only surface trades where |w_target − w_current| exceeds a
  threshold (e.g., 1% of portfolio), ranked by marginal Sharpe improvement per dollar
  traded. This is what naturally produces ~3–4 suggested trades/day instead of 26
  rebalance orders every Monday.

### Reoptimization & retraining cadence (answering the cadence question)

Separate **inference** (cheap, daily) from **refitting** (weekly) from **re-tuning**
(manual, monthly/quarterly):

| Task | Cadence | Where |
|---|---|---|
| Update regime probabilities & forecasts with latest prices | Daily, after close | App scheduled job |
| Reoptimize weights | **Weekly (weekend run → live Monday)** — monthly since 2026-12 (`rebalance_frequency`, section 12.7) | App scheduled job |
| Event-driven reoptimization | When the market or a held asset's forecast regime flips with smoothed probability > 0.7 for 2 consecutive closes | App scheduled job |
| Fit missing JM vintages (frozen hyperparameters): one new yearly fit per series each January, all of them when model settings change (section 13) | Checked weekly (Sat) and by catch-up before each daily run | App scheduled job |
| Refit GBT forecasters (display only since section 12.4) | With the notebooks | Notebooks (manual) |
| Re-tune λ, GBT hyperparameters via time-series CV | Monthly/quarterly, or after model-health alerts | **Notebooks (manual)** |

The trigger's threshold (0.7) and smoothing window (2 closes) are config parameters
(`config/strategy.yaml`), and the backtester sweeps them — the defaults are priors to
be validated, not constants. Because the trigger evaluates on *closing* data, event
trades execute the next morning, which also keeps them from becoming same-day round
trips (see PDT guard, Section 10).

Your weekly-plus-regime-trigger instinct is right; the only additions are (a) daily
*inference* so the dashboard and trigger are always current, and (b) the 2-day smoothing
on the trigger so one noisy close doesn't churn the whole portfolio.

## 6. Pages

### 6.1 Main — Portfolio
- Regime banner: market bull/bear with probability (CJM soft probability).
- Portfolio expected return, volatility, Sharpe — regime-aware mixture estimates, with
  trailing 2-year realized stats alongside.
- Equity curve & daily P&L.
- Trade entry: CSV / Excel import + manual form (ticker, shares **or** dollars, price,
  date, side). Must support fractional shares (current positions are fractional).
- Realized gains/losses from FIFO lot tracking, tagged short-term vs long-term for taxes.

### 6.2 Analytics — Descriptive & Predictive
- Current regime probability per asset (CJM) — heatmap/list.
- Next-week regime forecast per asset (GBT probability).
- Regime-aware optimal long-only max-Sharpe portfolio: top-10 holdings view,
  full-weights Excel download.
- Regime-aware covariance matrix Excel download.
- **Portfolio VaR / CVaR** at 95% and 99%, 1-day and 10-day horizons, in % and
  dollars — computed for **both the current portfolio** (ledger positions marked to
  market plus cash less what's owed, via `core/portfolio/weights.py`) **and the optimal target
  portfolio**, side by side: the tail risk you are carrying vs. would carry. Two
  estimators each: (a) *regime-mixture parametric* — under K regimes the portfolio
  return is a Gaussian mixture, so the bear component fattens the left tail exactly
  where single-Gaussian VaR is blind; mixture quantile solved numerically, CVaR via
  closed-form per-component partial expectations; (b) *historical simulation* on
  realized portfolio returns (EWMA-weighted) as a model-free cross-check.
  Implemented in `core/estimates/risk.py`.
- Model health: last fit date, CV score history, regime persistence stats.
- Universe management: add/retire assets through the guarded pipeline (Section 3.1),
  with per-asset status badges.

### 6.3 Execution — Prescriptive
- **What to do** comes from the saved signal, the report the daily job made for the
  latest processed close, which is what the alert email carried (and the page says
  whether it went out). Its orders prefill the fill form unless fills were already
  recorded since. The optimizer's current output is shown below only as a
  labelled preview: orders are due on decision days or a regime trigger, not
  whenever today's estimates drift (section 13).
- Suggested trades: ranked by marginal contribution to portfolio Sharpe
  (∂Sharpe/∂w_i per dollar), filtered by no-trade bands, buys funded by cash (less
  what's owed) plus the executing sells; regime-trigger trades flagged urgent.
- Trade queue with per-trade execution tactic recommendation (below).
- **PDT guard widget:** day trades used in the rolling 5-business-day window (X/3),
  with the date each one ages out; queued trades that *would* create a 4th day trade
  are blocked with an explanation (Section 10).
- Fill logging → implementation-shortfall tracking vs arrival price.
- **Mark executed:** each of the alert's orders has a button of its own. It records
  that fill alone — Record as executed for one leg (section 13), at the shares and
  price on its row, moving the cash by it; or, once your cash was set after the
  alert's trading day opened, saved with the cash your brokerage shows now, asked for
  first — and the row then reads ✓ Executed. Which of the alert's legs were recorded
  is written with the fills, in their transaction (`alert_legs:<session>`: symbol,
  side, shares, price, the fills' date, and the ledger versions the record took the
  trades from and to), and `/api/signals/latest` hands the page those recorded after the
  alert was computed (`alert.executed`): orders recomputed for the same session
  after a leg was recorded are another set, none of them executed. An order marked
  executed isn't sent again by its button or ticked; **Add a fill** on its row opens
  it for another fill of its own (the rest of a partly filled order), added to what
  it shows. An older alert's orders stay on the page until every one is marked, and
  your edits to the others stay too. Fills recorded since the alert other than its
  marks (the Portfolio page, an import, a sync, auto-record: the marks' records don't
  cover every ledger version from the alert's to now, `alert.recorded_otherwise` — a
  gap before, between or after them) may include the very
  order a button would book again, so the buttons are disabled then, with the reason;
  ticking the orders still to record and Record as executed remain.
  Marking one says the alert's other orders weren't made, as Record as executed
  always has (its marker, not this list, is what auto-record reads), so auto-record
  leaves all of them to you. Nothing un-marks an order: a fill recorded by mistake is
  put right like any other, by a brokerage sync.

### Whether to trade: the smart trading rule

Above the tactic level sits the **whether-to-trade decision** (Li–Mulvey–Fabozzi 2026):
the optimizer's target is computed *frictionless*, then an independent cost–benefit rule
executes the rebalance only when

    û · (w* − w₋) × horizon  >  τ · ‖w* − w₋‖₁

i.e., expected return gain over the holding horizon beats the proportional cost of the
move. û = regime-mixture expected returns (a dedicated execution-layer return
forecaster is the paper-faithful upgrade); τ = `assumed_cost_bps`; horizon = the
forecast horizon (5 days for the weekly cadence — the paper's literal daily rule,
horizon 1, almost never trades at weekly cadence and tested poorly). The rule is a
pure execution layer: it never feeds back into the optimizer (the paper's modularity
argument), it subsumes the static no-trade band, and it applies to regime-triggered
trades too. Backtest (2014–2026, 25/75 blend): return 6.9%→8.6%, Sharpe 0.97→1.00,
turnover 12.2×→4.8×/yr, and robust to realized costs doubling to 10 bps —
while *over-assuming* costs (τ=10) suppressed good trades and tested worse.

### Execution tactics (answering the "what should these be" question)

At this account size, orders are tiny relative to ADV for everything in the universe, so
classic slicing (TWAP/VWAP/POV) is unnecessary — the real retail execution levers are
**order type, price level, and timing**:

1. **Urgency-based order type.** Regime-triggered trades (urgent): marketable limit
   (cross the spread, capped). Weekly rebalance trades (patient): passive limit at mid,
   reprice every N minutes, cross after a timeout.
2. **Spread-aware routing.** Quote the live spread first: if < ~5 bps (SPY, QQQ, AAPL…),
   just take it — queue-jumping games save nothing. Wide spread (PSQ, DBC on a slow
   day): passive at mid is worth real bps.
3. **Time-of-day rule.** Default execution window 10:00–15:30 ET, ending half an hour
   before the close: 10:00–12:30 on a 1 pm early close (the day after Thanksgiving, July 3,
   Christmas Eve), and the alert names that close. Skip the open auction volatility and
   wide opening spreads; only urgent regime trades trade at the open. Outside the window,
   or on a day the market doesn't open, the Execution page's tactic says to wait — and
   a rebalance alert that couldn't go out before its window ended is never sent
   (section 13).
4. **Volatility pause.** If realized 5-minute vol spikes (e.g., > 3× its trailing
   median), pause passive orders rather than get run over.
5. **Learn from your own fills.** Log every fill's implementation shortfall vs arrival
   mid, bucketed by tactic × spread × time-of-day, and surface which tactic empirically
   wins per bucket. This makes "data-driven execution" literal, and it's a great
   portfolio-project feature.
6. TWAP/VWAP slicing: stub it as a future feature for when order sizes matter — good
   README narrative, zero practical value at current size.

## 7. Data & storage

- **Prices:** yfinance daily OHLCV (auto-adjusted), cached to `data/prices.parquet`;
  incremental daily pulls; `^GSPC`, `^VIX`, `^IRX` (13-week T-bill → risk-free rate)
  alongside the universe. Each downloaded row carries `fetched_at` (UTC), which is
  what tells a final close from an intraday quote (section 13). yfinance
  back-adjusts history for every dividend and split, and occasionally corrects a
  close, so each refresh re-fetches a short window from before each symbol's newest
  *final* close (a missing close is always retried) and, where a final close in it
  changed, downloads that symbol's full history afresh: appending across the
  change lost every dividend and turned splits into crashes, and inferring a
  rescale from the overlap can't tell a corporate action from a correction. Full
  histories are requested from 1900 (yfinance's "max" is a rolling 99-year window,
  which would shave the oldest `^GSPC` days off one at a time). A replacement must
  cover the cached history — start within ten days of it, reach its newest final
  close, and hold every cached final date in between (a few isolated bars the
  provider dropped aside, never a run of sessions) — or the old coherent series is
  kept and the download retried: a short or gappy provider response can't erase
  years. Re-fetched rows are appended only when they overlap a cached final close
  (nothing else can show they are on the cached basis): a response with only newer
  bars is never appended, and never counts as the provider agreeing again.
  Meanwhile — a refusal, or a full download that came back short or empty — the
  symbol gets no new closes, so a decision that needs it waits as long as the
  provider keeps printing it (one short or failed download
  doesn't release it; a symbol the provider stopped printing for the halted rule's
  whole window falls back to that rule), and the problem email says why. Nor is a
  due auto-record batch with a leg in that symbol booked meanwhile: the symbol's
  cached closes are kept as they were, a close the provider corrected since
  included, so none of them is a fill price (the batch waits, then is left to you:
  section 13). A provider whose history
  really changed keeps serving the identical history (same start, same runs of
  missing sessions), extended by each new session: once it has for a day and added
  a session since, it is accepted (logged), if that drops at most 2% of the cached
  sessions and no more than 20. A bad response served unchanged (a weekend), a
  rolling "latest rows" truncation, or a bigger change is never taken
  automatically: every report notes it, whatever the symbol, and it is emailed
  once, saying to delete the price cache to download it afresh: the next catch-up tick
  does (the refit's due-check, which reads the cache, downloads one that's missing,
  unreadable or without market data first; with no provider answering, the refit and
  the daily run report that the cache has no market data after the refresh). A symbol
  still holding rows cached before fetch stamps existed is
  re-downloaded in full, retried until that succeeds. Refreshes run one at a time
  (a lock across threads and processes), the file is replaced atomically, and an
  unreadable cache is moved aside and rebuilt.
- **Ledger:** SQLite — `trades` (immutable rows), `lots` (FIFO state), `fills`
  (execution log), `snapshots` (daily portfolio value for the equity curve: the
  holdings plus the cash less what's owed),
  `universe` (membership, status, proxy ticker, fit metadata — see Section 3.1),
  `settings` (cash and what's owed — one signed balance's two halves — alert
  preferences, the `trades_version` change counter).
- **Model artifacts:** jump-model vintages in `data/models/vintages/<ticker>/`: a
  `settings.txt` marker (λ, halflives, training start, K), one
  `<Jan 1>.<fingerprint>.joblib` per yearly fit (the fingerprint of the returns it
  was trained on), and cached online probabilities for completed years (section 13).
  Notebook-fitted `{ticker}_gbt.joblib` forecasters sit in `data/models/`.
- **Robinhood sync:** the app stays broker-agnostic (no stable public Robinhood API).
  Primary input is CSV/manual entry; the Robinhood MCP (via Claude) can be used to
  spot-check that the local ledger matches actual positions.
- `data/` is gitignored; a `make seed` script rebuilds caches so the GitHub repo works
  for anyone.

## 8. Repository layout

```
portfolio-manager/
├── core/                  # importable package (pip install -e .)
│   ├── data/              # yfinance loaders, parquet cache, returns
│   ├── regimes/           # CJM wrappers, feature engineering
│   ├── forecasting/       # GBT regime forecasters
│   ├── estimates/         # regime-conditional μ, Σ, shrinkage, mixtures
│   ├── optimize/          # max-Sharpe long-only, constraints, no-trade bands
│   ├── portfolio/         # ledger, FIFO lots, realized P&L, snapshots, weights
│   ├── execution/         # trade suggestions, tactics, shortfall analytics
│   └── backtest/          # walk-forward engine + causal regime pipeline
├── notebooks/             # fitting & research (import core, write artifacts)
├── app/                   # FastAPI + APScheduler
├── frontend/              # React + Vite (minimal custom CSS)
├── data/                  # gitignored local store
├── research-references/
└── DESIGN.md
```

## 9. Frontend aesthetic

Robinhood-minimal: near-black/white themes, single accent green (#00C805) / red
(#FF5000), generous whitespace, sparse thin-line charts, no card borders (whitespace
separation), one typeface (Inter or similar), numbers first. Regime states rendered as
subtle full-width banner tint rather than alarm-red UI.

## 10. Risks & caveats

- **Pattern Day Trader rule.** This is a *margin* account under $25k equity, so FINRA's
  PDT rule applies. A **day trade** is opening *and closing a position in the same
  symbol on the same trading day* (buy → sell for longs) — trade *count* per day is
  irrelevant. 4+ day trades in any rolling 5-business-day window flags the account;
  flagged accounts under $25k get restricted (Robinhood: position-closing-only /
  90-day freeze). What does **not** count: buys with no same-day sell; sells of shares
  held overnight; selling an overnight position and re-buying the same symbol later
  that day (the re-buy only becomes a day trade if it's also sold that day).
  Fractional-share trades count the same as whole shares.

  **PDT guard (in `core/execution`):**
  1. *Symbol-day netting:* all signals for a symbol are netted into at most **one order
     per symbol per trading day** — a same-day round trip becomes structurally
     impossible for app-generated trades.
  2. *Close-evaluated triggers:* the regime trigger fires on closing data, so urgent
     trades execute next morning and never reverse a same-morning rebalance fill.
  3. *Rolling counter from the ledger:* day trades detected from `trades` rows; budget
     of 3 per 5 business days, warn at 2, hard-block at 3 (configurable). The budget is
     reserved for genuine emergencies, since 1–2 should never be consumed by design.
  4. *Manual-trade check:* trades entered via the GUI/CSV also update the counter, so
     discretionary trades outside the app's suggestions count against the budget.

  Escape hatches if day-trading ever becomes desirable: Robinhood's *cash* account is
  exempt from PDT entirely (constraint shifts to T+1 settlement — unsettled-funds /
  good-faith-violation tracking instead), and Robinhood offers in-app pattern-day-trade
  protection warnings plus a one-time courtesy PDT flag removal.
- **Short-term capital gains:** active strategy → mostly short-term rates; the realized
  P&L tracker tags ST/LT to keep this visible.
- **Small-sample bears:** even with full history, bear regimes are a minority of
  observations — shrinkage (Section 4.3) is load-bearing, not optional.
- **yfinance fragility:** unofficial API; isolate behind `core/data` with cache-first
  reads so a Yahoo outage degrades to stale data, not a broken app.
- **Backtest before trusting:** a `backtest.ipynb` replaying the weekly pipeline
  walk-forward (fit → forecast → optimize → simulate fills with spread costs) should
  gate any live use, and is itself a centerpiece for the GitHub README.

## 11. Decisions

| Decision | Choice | Date |
|---|---|---|
| Stack | FastAPI + React (Vite; hand-rolled CSS replaced Tailwind during build) | 2026-06-10 |
| Regime count | K = 2 (bull/bear) for market and all assets | 2026-06-10 |
| Backtester | In v1 scope — walk-forward replay gates live use | 2026-06-10 |
| Universe | ~36 assets per Section 3, GUI-managed per Section 3.1 | 2026-06-10 |
| Regime trigger | P > 0.7 for 2 closes as the default; threshold + window are config parameters swept by the backtester | 2026-06-10 |
| Jump penalty λ | 35 (notebook CV); regime-quality diagnostics across all 35 assets healthy at the global value — per-asset λ deferred until an asset is flagged | 2026-06-12 |
| Backtest-validated params | cap 0.30 (sweep peaked at 0.50; held back for single-name estimation risk), band 0.02, trigger 0.7 with n=1 (n=2 smoothing tested worse; trigger ≈ no-trigger in-sample, kept as tail insurance). ETF-universe sweep 2014–2026, persistence forecasts, 5 bps: Sharpe 0.76 / maxDD −9.4% vs SPY 0.82 / −33.7%, 60/40 0.90 / −21%. Turnover ~16×/yr → costs load-bearing (10 bps → Sharpe 0.51) | 2026-06-12 |
| Operating point | **25% SPY core + 75% tangency satellite** (`market_blend: 0.25`), chosen over pure target-vol frontier points (which it dominated: target-vol ≥9% bought estimation error, not return) and over 50/50 (Zach preferred moderate drawdown). Pipeline-validated: 6.9% ret / 7.1% vol / Sharpe 0.97 / −14.1% maxDD / turnover 12.2×yr | 2026-06-12 |
| Trade rule | **Smart trading rule** (Li–Mulvey–Fabozzi 2026) as default execution decision layer (`trade_rule: smart`, τ=5 bps, horizon 5d): 8.6% ret / Sharpe 1.00 / turnover 4.8×/yr vs band's 6.9% / 0.97 / 12.2×; survives 10 bps realized costs (8.3% / 0.97). Static band kept available; horizon-1 literal rule and τ=10 assumption both tested worse | 2026-06-12 |
| Live/backtest parity | Live estimates on online (not smoothed) regime paths, persistence forecasts (GBT lost walk-forward: 0.71 vs 0.80), configured trade rule, completed sessions only, models fit from `train_start: 2008-01-01` like the backtests (section 12.1) | 2026-12-01 |
| Universe | Single stocks excluded from optimization (`exclude_categories: [stock]`): 2013's top-15 added no edge ex-ante (0.80 → 0.80); the hindsight list's 1.00 was selection bias. ETF additions tested worse (section 12.2) | 2026-12-01 |
| Operating point v2 | **Monthly decisions, smart-rule horizon 21d, smart_band 1%, cap 0.40** — beats the 2026-06 configuration in all four training windows (excess Sharpe 0.56→0.74, 0.60→0.69, 0.76→0.81, 0.58→0.65) and over 2007–2026 (0.50→0.62, maxDD −23%→−20% vs 60/40 0.62 / −31%); ~6 trade days/yr (section 12.7) | 2026-12-01 |
| Expectations | Value = drawdown control, not beating 60/40 on return; single-backtest Sharpe gaps <0.1 are noise (section 12.6) | 2026-12-01 |
| Operations | Unattended: login service, after-close email alerts, sleep catch-up, Robinhood CSV import / auto-record for the ledger (section 13) | 2026-12-01 |
| Inverse ETFs | Modeled but never held (`never_hold_categories: [inverse]`): pooled excess Sharpe +0.04 over 2007–2022 (4 of 5 cells) and +0.16 on the 2023–2026 holdout (4 of 4). A 2008-style bear market is untested. The consensus de-risk overlay was not adopted; it is a drawdown dial (section 12.8) | 2026-12-18 |

## 12. Strategy review (2026-12-01)

Walk-forward backtests through the production pipeline, reproducible with
`python scripts/strategy_review.py`, which runs every group including the GBT
comparison in 12.4 (to within ~0.03 Sharpe: the script aligns every series to the
exchange calendar, the exploratory runs used each panel's own dates). Every figure is
computed from the equity path, i.e. net of trading costs. (`BacktestResult.metrics`
used to compute excess Sharpe from pre-cost returns — fixed; that affected
`scripts/backtest_sweeps.py`, not these tables.) Two conventions changed from section 11 and
apply to every number here: **fills land one session after the signal close**
(what an after-close email acted on the next day achieves — lag 0 was an
idealization), and **Sharpe is in excess of T-bills** (section 11's "Sharpe" was
return ÷ vol). 12.2–12.5 deduct BIL's realized return; 12.6 deducts the 13-week
T-bill yield (^IRX), which runs a little higher — the same 2014–2026 run reads 0.80
against BIL and 0.76 against ^IRX, so compare within a table, not across. On those
terms the 2026-06 operating point reads 8.4% / Sharpe 0.80 / maxDD −16.3% over
2014–2026 (SPY 0.72, 60/40 0.73).

### 12.1 The live app was not running the strategy that was backtested — fixed

| | Backtest (validated) | Live app before | Now |
|---|---|---|---|
| Regime path for μ/σ estimation | online (causal) | **smoothed** (hindsight): bull−bear mean spread +48%/yr vs +6%/yr | online |
| Regime-model vintages | one fit per year, on data before its Jan 1 | **the newest weekly refit relabelled all history** (parameters that had seen the later data) | the backtest's yearly vintages, fitted once and cached (section 13) |
| Regime forecast | persistence | GBT, never walk-forward validated | persistence (GBT shown, not traded — 12.4) |
| Universe | 21 ETFs | 35 incl. 14 single stocks | stocks excluded (12.2) |
| Whether to trade | trade rule; smart = all deltas | smart verdict advisory, 2% band always | trade rule as configured |
| Model fitting window | from 2008 | each series' full history (S&P from 1927) | `train_start` shared (12.6) |
| Max-Sharpe hurdle | fixed 2.5% a year | the T-bill yield (until 2026-12-18) | fixed 2.5%, `hurdle_rate_annual` (12.9) |
| Bars | daily closes | intraday partial bar during market hours | final closes only (fetch-time stamps, section 13) |

Also fixed: with a weekend-trading symbol cached (BTC-USD, the documented IBIT
proxy) every Monday return was NaN under pandas 3 (`daily_returns` now works per
series); yfinance's threaded downloader silently dropped symbols on transient
errors (now retried); holdings outside the model universe inflated trade sizing
(now an explicit "outside the strategy" sleeve).

### 12.2 Asset universe — keep the 21 ETFs, stop optimizing single stocks

2014–2026, next-day fills:

| Universe | CAGR | Sharpe | maxDD |
|---|---|---|---|
| **21 ETFs (current)** | 8.4% | **0.80** | −16.3% |
| − inverse (SH, PSQ) | 8.7% | 0.77 | −17.8% |
| + 6 sector ETFs | 8.0% | 0.73 | −16.0% |
| − inverse + sectors + factor ETFs | 9.5% | 0.80 | −18.2% |
| − inverse + sectors + bond ETFs | 8.3% | 0.73 | −16.5% |
| + 2013's 15 largest US stocks (ex-ante) | 8.6% | 0.80 | −15.5% |
| + today's 14 holdings/watchlist (hindsight) | 11.4% | 1.00 | −18.5% |

More ETFs only add estimation noise. Single stocks picked *without* hindsight
add nothing (0.80 → 0.80 at a 25% average stock weight); the hindsight list's
1.00 is selection bias — equal-weighting today's 14 names returned 23.2%/yr over
2014–2026 vs 14.5% for 2013's actual top 15. Decision: `exclude_categories:
[stock]`; held stock positions stay as an outside sleeve that is never auto-sold
(tax lots are yours to time). The "− inverse" row reverses under the December
configuration, and the inverse ETFs are no longer held (12.8).

### 12.3 Estimation & mid/long-term allocation

The regime-conditional mean depends heavily on how a day's return is credited:

| Conditioning | Used by | Bull − bear spread (avg ETF) |
|---|---|---|
| same-day online probability | backtest | +6.4%/yr |
| previous-day probability (predictive) | — | −22.4%/yr |
| smoothed (hindsight) probability | old live app | +48.0%/yr |

Predictively, bear labels are followed by *rebounds* — regimes carry their
information mostly through risk (vol, correlation) and the crash-day crediting of
the same-day estimator, which acts as causal de-risking. Every robustification
tested worse in-sample (2014–2026): shrinkage 0.5/0.75/1.0 → 0.72/0.58/0.64,
lagged conditioning → 0.74, mean halflife 3–10y → 0.67–0.68. Kept as is.

The SPY blend is a risk dial, not an edge (Sharpe 0.80–0.81 for blends of
25–50%); kept at 25%. The per-asset cap is the one allocation parameter that
improved everywhere it was tested — see 12.7.

### 12.4 Regime modeling

- **GBT forecasts lose to persistence, walk-forward.** Retrained each year on data
  available at the time with the `forecasters.ipynb` recipe (online labels at t+5,
  market covariates), they score 7.7% / Sharpe 0.71 / −17.6% vs persistence's
  8.4% / 0.80 / −16.3% (2014–2026). They differ from persistence by >0.25 in P(bear)
  on 15% of days, and the disagreement costs. Their 0.93–0.99 holdout AUCs mostly
  measure regime *persistence* (feature importance is dominated by today's bull/bear
  probability). Decision: `forecast_source: persistence`; GBT stays visible in
  Analytics. The paper-faithful upgrade — labels from in-sample (hindsight) jump-model
  fits at t+1, so the classifier learns to anticipate switches the online filter
  only confirms late — is the right next experiment, not the current recipe.
- **Smoothing P(bear)** with an EWM (halflife 5) cut turnover 35% at equal Sharpe
  (0.81), but halflife 10 fell to 0.68 — too parameter-sensitive to adopt.
- **Jump penalty λ:** the notebook's 35 holds up in the full pipeline (2014–2026:
  λ=20 → 0.76, **35 → 0.80**, 50 → 0.72, 75 → 0.76 — non-monotonic, i.e. noise
  around a flat optimum); unchanged. Adding a 126-day feature halflife to
  5/21/63 tested worse (0.67).
- **Training window:** the largest sensitivity found — see 12.6.

### 12.5 Execution

- **Fill timing barely matters:** fill at the signal close 0.81 / next session 0.80 /
  2 sessions late 0.80 / 3 late 0.76 (2014–2026). An after-close email is fine.
- **Decision cadence:** monthly matches weekly on Sharpe (0.80 vs 0.80) with less
  drawdown (−14.4% vs −16.3%) and less than half the trading days (4.7 vs 8.6/yr);
  over 2007–2026 0.52 vs 0.50.
- **Band:** with weekly decisions a 1% band was noise-level in 2014–2026 (0.83) but
  worse over 2007–2026 (0.45 vs 0.50); with monthly decisions it is neutral (0.52 vs
  0.52) and cuts orders per rebalance from 10.7 to 8.3.
- **Regime trigger:** neutral on Sharpe in every test (no trigger 0.82 vs 0.80);
  kept as tail insurance between monthly decisions.
- **Costs:** robust — 10 bps realized 0.77, 20 bps 0.72.
- Orders are listed sells-first with dollars and shares; dust below
  `min_trade_dollars` is dropped.

### 12.6 Robustness and honest expectations

**Training window — the largest hidden degree of freedom.** Same strategy, same
2014–2026 test; only the jump models' fitting start differs:

| Models trained from | Current config | Final package (12.7) |
|---|---|---|
| 2003 | 0.56 (6.5% / −16.2%) | **0.74** (7.9% / −13.9%) |
| 2005 | 0.60 (7.0% / −18.9%) | **0.69** (7.6% / −13.5%) |
| 2008 | 0.76 (8.4% / −16.3%) | **0.81** (8.7% / −15.2%) |
| 2010 | 0.58 (6.8% / −16.8%) | **0.65** (7.2% / −14.2%) |

(Sharpe in excess of T-bills; CAGR / maxDD.) All earlier research trained from
2008 — the best of these windows — while the live refit used full history, closest
to the weaker early starts. `train_start: 2008-01-01` now pins live to the validated
window (principled reason: the first year nearly every universe ETF exists, with a
full bear market inside), but the spread is a warning: about 0.2 of the 2014–2026
Sharpe is a property of that choice. The final package improves on the current
configuration in **every** window, which is what makes it worth adopting.

**2007–2026, including the GFC** (models trained from 2003; SHY as cash before
BIL existed):

| | 2007–2013 | 2014–2026 | 2007–2026 |
|---|---|---|---|
| Current config | 4.3% / 0.44 / −23% | 6.3% / 0.54 / −15% | 5.5% / 0.50 / −23% |
| Final package | 5.3% / 0.54 / −20% | 7.5% / 0.66 / −20% | **6.7% / 0.62 / −20%** |
| 60/40 SPY/IEF | 7.0% / 0.52 / −31% | 8.9% / 0.70 / −21% | 8.2% / 0.62 / −31% |
| SPY | 6.1% / 0.33 / −55% | 13.2% / 0.70 / −34% | 10.6% / 0.53 / −55% |

**What to expect.** The robust value of this strategy is **drawdown control**: about
a third less than 60/40 and well under half of SPY's, at a risk-adjusted return
roughly level with 60/40 over the long window — not a higher raw return. Path
dependence is large: the same strategy filled one day earlier or later moved
2007–2013 CAGR by ±1%/yr ("rebalance timing luck"), so Sharpe differences under
~0.1 in any single backtest are noise; only changes that win across windows (as in
12.7) deserve adoption.

### 12.7 Decisions

Adopted in `config/strategy.yaml` (tested as a package across all four training
windows and 2007–2026):

| Setting | Before | Now | Why |
|---|---|---|---|
| `exclude_categories` | — (35 incl. stocks) | `[stock]` | no ex-ante edge; selection bias (12.2) |
| `rebalance_frequency` | weekly | **monthly** | equal/better Sharpe, smaller drawdowns, ~half the trade days (12.5) |
| `forecast_horizon_days` | 5 | **21** | smart-rule horizon = holding period; best in every window |
| `max_weight` | 0.30 | **0.40** | better in every window; single-name concern gone |
| `trade_rule` / `no_trade_band` | smart / 0.02 | **smart_band / 0.01** | drops dust orders; neutral at monthly cadence |
| `train_start` | live: full history | **2008-01-01** | live = validated window (12.6) |
| `forecast_source` | GBT if artifacts exist | **persistence** | GBT lost walk-forward (12.4) |
| `regime_trigger_enabled` | (always on) | on | Sharpe-neutral; insurance between monthly decisions |

Unchanged on evidence: λ=35, feature halflives, estimation knobs (12.3), the 25%
SPY blend (a risk dial; Zach's moderate-drawdown preference stands), τ=5 bps.

Not pursued: more ETFs (12.2); probability smoothing (parameter-sensitive);
intraday/pre-close alerts (next-session fills cost ~0.1%/yr, 12.5). Worth trying
next: paper-faithful GBT labels (12.4); a rolling rather than anchored training
window, to see whether the 2008 advantage is about *recency* rather than luck.

### 12.8 Autoresearch follow-up (2026-12-18)

A logged search of 27 trials, mostly Mulvey-group ideas, is in
`research/autoresearch/REPORT.md`. Each trial was scored on all four training windows
plus 2007–2013. One change was adopted: the inverse ETFs are no longer held. The
findings:

- **Paper-faithful JM-XGB forecasts** (DAA §3, the "worth trying next" above) lost
  to persistence again.
- **Inverse ETFs: adopted.** Under the current configuration, dropping SH and PSQ
  *improves* pooled Sharpe: +0.04 on 2007–2022 and +0.16 on the 2023–2026 holdout. This
  reverses 12.2's 0.80 → 0.77, which was measured on the 2026-06 operating point. The
  hedge's value in a 2008-style bear market is untested, since SH and PSQ enter the
  backtests in 2010.
- **Consensus de-risk overlay: not adopted.** It cuts the worst drawdown from −21.5% to
  −12.0%, at about 1.4 points a year of return and twice the trading. It is an option,
  not a default.

How the inverse ETFs were dropped:

- **`never_hold_categories: [inverse]`.** SH and PSQ stay in the estimates: their
  regimes, moments and correlations. The optimizer gives them zero weight, so a held
  position gets a sell order at the next rebalance. This is the change trial 27 tested.
- **Not `exclude_categories`.** That setting removes a category from the model
  universe. A held SH or PSQ would then join the "outside the strategy" sleeve and never
  be sold, and the estimates would differ from what was tested.
- **Backtests.** `make_regime_target_fn(..., never_hold=...)` applies the same rule, and
  `scripts/backtest_sweeps.py` passes the config's list. With it, the production target
  function reproduces trial 27 exactly in all eight dev runs; with the setting cleared,
  it reproduces trial 1. `scripts/strategy_review.py` is unchanged and still holds them,
  so it keeps reproducing 12.1–12.7.

### 12.9 The risk-free hurdle: live and backtests differed — fixed

Round 2 of the autoresearch (`research/autoresearch/REPORT.md`) found one more gap of the
kind 12.1 fixed. Until 2026-12-18 the live app's max-Sharpe hurdle was the 13-week T-bill
yield at the signal close (`Services.rf_daily`). Every backtest used a fixed 2.5% a year: the
research harness, `scripts/strategy_review.py` and `scripts/backtest_sweeps.py`. Every
validated number in this section assumed 2.5%.

- **The size of the gap.** With the live hurdle, the strategy PR 4 adopts scores 0.580
  instead of 0.711 on 2007–2022, worse in all five cells. On the 2023–2026 holdout it does
  better, 0.857 against 0.795. That gain is a pooled Sharpe of +0.05, with a 90% interval
  of −0.13 to +0.21, and comes with more volatility: 9.3% against 7.1%.
- **The cause: BIL inside the tangency.** Its expected return is a trailing estimate, about
  last year's yield. Whenever that differs from the hurdle, the optimizer sees a nearly
  riskless asset with a non-zero excess return and fills it to the 40% cap.
  - With the live hurdle this happens after rate cuts. Cash averaged 24% in 2009–15 and
    32% in 2020–21.
  - With 2.5% it happens whenever BIL's trailing return exceeds 2.5%: 2007–08, and 2023 to
    today, at about 30% of the portfolio. That cash cushioned 2008.
- **The hurdle's level is also a risk dial.** A higher hurdle moves the tangency up the
  frontier. Fixed hurdles of 1.5%, 2.5% and 3.5% score 0.668, 0.711 and 0.702.
- **Decision (2026-12-18): the live app runs the fixed 2.5%,** the rule named before the
  test, so it runs what was validated.
  - `hurdle_rate_annual: 0.025` in `config/strategy.yaml` sets it (`Services.hurdle_daily`).
    Orders are ranked by marginal Sharpe against the same hurdle. `null` restores the
    T-bill hurdle.
  - Displayed Sharpe ratios stay in excess of the T-bill yield.
  - Under the default persistence forecast the T-bill quote then feeds no order, so a
    disputed ^IRX close no longer holds the decision. With `null` it still does, and so
    it does with `forecast_source: gbt`, whose term spread (^TNX − ^IRX) feeds the
    estimates.
  - `tests/test_hurdle.py` fails if the live hurdle and the backtests' drift apart.
- **After hikes the gap reverses.** BIL's trailing return then lags the T-bill yield, so
  the T-bill hurdle held less cash than 2.5% did: about 10% against 16–30% from 2022 to
  2024 (2008-window runs).
- **Still open.** The cleaner fix is to estimate each asset's return in excess of T-bills,
  or at least to value BIL at today's yield. BIL's edge would then be about zero under any
  hurdle, and the level of rates would stop steering the cash weight. It is untested, and
  only 2007–2022 can judge it: the holdout has been read for both hurdles.

## 13. Unattended operation & email alerts

*Added 2026-12-01.* The app was only useful while someone remembered to start two
processes (uvicorn + Vite) and opened a browser. It now runs itself:

```
 login ──► launchd LaunchAgent (KeepAlive) ──► pfm serve ── one process, port 8000
                                                 │  FastAPI API + built React app
                                                 │  APScheduler (America/New_York)
                                                 │    16:35 Mon–Fri  daily job
                                                 │    Sat 08:00      refit (fit missing model vintages)
                                                 │    every 20 min   catch-up: refit if due, then daily
                                                 ▼
   run_daily: refresh ─► due fills booked, holds served ─► final closes + models ready?
              ─► SignalReport ─► email ─► data/state.json
```

- **One process, one URL.** The backend serves `frontend/dist` (built by
  `pfm build`), so the dashboard is http://localhost:8000 whenever the Mac is on.
  Vite stays for frontend development only.
- **Login service.** `pfm service install` writes a LaunchAgent
  (`~/Library/LaunchAgents/com.portfolio-manager.server.plist`): starts at login,
  restarts on crash. `scripts/install.sh` → `pfm install` does venv, deps, model
  bootstrap, dashboard build, email setup, service install and the app below in
  one step.
- **Clickable app.** `pfm app install` generates `~/Applications/Portfolio
  Manager.app` (`app/macapp.py`): its launcher checks `/api/health`, kickstarts the
  login service — or starts `pfm serve` detached if the service isn't installed —
  waits for health, then opens the dashboard (an alert if it can't). The bundle is
  generated rather than committed because it bakes in this checkout's absolute
  paths. Icon: a stock price — TeX's Computer Modern $S_t$ above a geometric Brownian
  motion sample path (`scripts/make_icon.py`: matplotlib mathtext outlines, so no font dependency →
  SVG and 16–1024 px PNGs → `AppIcon.icns` via `build_icns`); the dashboard ships it
  as favicon, apple-touch-icon and web-app manifest, so Safari's *Add to Dock* matches.
- **Final closes only.** Every downloaded price row is stamped with its fetch time,
  and a bar counts as a session's close only if it was fetched at or after 16:15 ET
  on its own date (`core.data.final_mask`). An intraday quote cached at 3 pm never
  becomes "the close" because the clock passed 16:35 or the next refresh failed.
  Rows cached before stamps existed are trusted only where a later row proves they
  were re-downloaded. `Services.close_prices()` reads final rows only, cut at the
  latest *completed* NYSE session (`core/calendar.py`: holidays incl. Good Friday and
  observance rules, 1 pm early closes, 16:35 ET cutoff), so regimes and targets
  can't flicker on intraday noise. A session is processed only when the market and
  every symbol the orders are priced from have a final close for it (a position the
  strategy doesn't manage can't hold an alert back); until then it stays pending and
  is retried hourly, and a close still missing the next morning becomes a problem
  email. Nothing is forward-filled into a decision: orders are priced from the
  session's own closes, so a strategy asset that stopped printing (halted, delisted)
  gets no order and isn't counted in the sizing. The check covers the series the
  models actually read (an asset's proxy, e.g. BTC-USD for IBIT). The T-bill yield
  comes from a final quote on or before the signal session. It sets the displayed
  Sharpe ratios, and holds the decision when disputed only if orders read it: as the
  optimizer's hurdle (`hurdle_rate_annual: null`; 12.9) or through the GBT
  forecaster's term spread (`forecast_source: gbt`). When to
  re-fetch is decided in New York time, whatever the Mac's own time zone. What the
  alerts already sent are owed doesn't wait for a close only new orders need: a due
  batch is booked from its own legs' fill-session closes — each checked as a
  decision's is, final and not disputed by a refused history, whatever else is
  missing or refused — and a hold gets its notice and
  each morning's reminder (they need no prices, even when the refresh fails
  outright), before the run checks what new orders need — and reports an outage as
  ever, on its own clock: `pfm status` and the page keep showing it beside the hold
  until a run outlives it. What they say a batch left waiting waits for is as the
  closes stand now, as `pfm daily --show` decides it: once a refresh since (a page
  load) brought its close, or took the history whose refusal disputed it, they say
  the scheduled run books it — and no longer show the failure the run recorded for
  the wait, which names what it waited for then.
- **Live inference runs the backtest's models.** The regime paths the optimizer
  conditions on are the walk-forward *vintages* the backtest validated: per series,
  one jump model per year, fitted on data before that Jan 1 and labelling its year
  online, with the yearly segments stitched (`core/regimes/vintages.py`, shared by
  `core.backtest.pipeline` and `Services`; `tests/test_vintage_parity.py` pins the
  live and backtest paths equal date for date). Before, live relabelled all history
  with the newest weekly fit, whose parameters had seen the later data. Vintages live
  in `data/models/vintages/<SYMBOL>/`, written atomically, each tied to a fingerprint
  of the returns it was trained on — part of its file name, so a model and its
  fingerprint publish as one (a revised price history refits it, as a backtest on
  that history would); inference only reads them.
  The refit job fits whatever is missing: a new vintage per series each January, all
  of them when model settings or the model code change (`MODEL_FORMAT`), and
  `pfm refit` refits everything from scratch. "Ready" means the market and *every*
  eligible asset have their vintages, so a refit cut short (a crash, a restart in
  January) can't let a decision run on a subset of the universe. An asset that can't
  be fitted (too little history, no prices) leaves the optimizer instead of blocking
  it, a series whose fit fails is reported without stopping the others, and an
  unreadable vintage file is discarded and refitted. The daily job won't process a
  session until the models are ready, so a model-less "hold" can't use up a decision
  period. Catch-up refits first, then decides on the same tick, and a decision still
  waiting on models the next morning becomes a problem email.
- **Decision schedule = backtest schedule.** A report is a *decision* the first time
  a session in a new period (`rebalance_frequency`: ISO week or month) is
  processed — the live twin of `rebalance_dates()`. Missed sessions (Mac asleep)
  don't skip a decision; the next processed session makes it. The market-regime
  trigger is checked over every session since the last processed one, so a flip on
  a day the Mac slept through is still caught. A session processed too late for its
  orders to be placed (its close came in, or the Mac woke, after their deadline,
  below — or its run was held up past it before the alert could be handed over to
  the mail server, while the email was rendered, say: the page gets the orders only
  when the run ends) counts as missed: it is shown (the Execution page says its orders came too
  late, and pre-selects none of them; older code didn't always mark an alert so: one
  it saved reads late if its note says so, else if its email went out after their
  deadline, as the email log says (an email that may have carried them), else if it
  was computed after it — judged once, on the first run after the upgrade, and kept:
  Alert policy below),
  its orders are never sent, and — email or not — it decides nothing; the next close
  decides in its place, the period still due and the trigger looked for since the
  last close that decided. A late "hold" still decides (it orders nothing), and so
  does an alert whose email was tried in time and then expired in the retry queue,
  or was withdrawn there because trades were recorded: its orders were on the page in
  time, and you may have placed them (those trades may be them). One withdrawn before
  its first send (the ledger moved while it was built: Alert policy below) decides
  nothing either: its orders reached neither you nor the page, and its signal says the
  next close decides again (if their deadline has passed by the time the run ends,
  they came too late to place as well, and none is pre-selected) — nor does one
  withdrawn from the retry queue because your cash doesn't fund it (unfunded): its
  orders, as computed, aren't what the cash funds, and the next close decides again,
  sized from the cash then, in the context the alert was decided in (no session was
  processed since: a queued alert doesn't outlive the next session's run). An
  email that can't be rendered (or the holdings snapshot it carries read) leaves the
  session undecided: the run records nothing, reports the failure, and the next try
  decides it. Whether to trade is the
  configured trade rule (smart rule ± band), exactly as `run_backtest` applies it.
- **Idempotent, sleep-proof jobs.** `run_daily` processes each session at most once
  (state file + inter-process `flock`), so the cron fire, the catch-up timer, app
  startup and a manual `pfm daily` can't double-alert. A laptop asleep at 16:35 gets
  the alert within 20 minutes of waking — typically before the next open. The
  dashboard's *Recompute signal now* recomputes a processed session without emailing
  it again (orders it computes after their window read too late to place unless the
  page offered those very orders in it: the signal says so, and none are
  pre-selected, however many recomputes follow. Orders it did offer then, put back by
  a recompute, don't read late, and read as the email that carried them while its
  alert is still on the page — a recompute that finds other orders replaces that
  alert unless its email went out or is still being retried, so once one has,
  orders put back read as not emailed (see Alert policy below). A recompute
  decides nothing new: the signal says the next close decides again only if the run
  it repeats came too late itself);
  if it finds a session nothing has processed yet, it processes it normally, alert
  included. A send-free run (`pfm daily --no-email`) over such a session is only a
  preview: nothing is marked processed, so the scheduled job still sends that
  session's alert. It shows no orders where the run would send none: while an
  alert's trades are on hold, where the run would put them on hold (it says
  so), or before auto-record books a batch the run would book first (a preview books
  nothing and places no hold). It decides each batch with the run's own checks, so a
  batch auto-record would stand down for stops nothing: the run books nothing for it
  either, and sends the orders the preview shows. `pfm daily --show` after a run that
  stopped short of deciding (in back-off, say) says an open hold first, as the run
  would (it needs no prices), and decides a batch that run left waiting
  the same way, on the run's own session (the newest final close in the price cache:
  a close not final yet spends none of auto-record's patience), rather than repeat
  what it said: one whose own records vouch for its cash since (nothing else changed
  the ledger, or a record with your brokerage's cash came after it; nothing owed:
  below), or synced after its close, holds nothing back (it
  prints the latest signal), and any other fill since, or records that can't vouch
  for the cash, means the run will hold orders (it says so). If the price cache
  can't be read or holds no closes (deleted, unreadable until the next refresh
  rebuilds it, or rebuilt while no provider answered), it says what the last run
  left, as do the page and `pfm status`.
- **Alert policy.** Email when trades are due (decision day or regime trigger, and the
  trade rule says the gain beats the cost) with the exact orders (sells first, dollars
  and shares, PDT notes, execution timing); one check-in per period when nothing is
  due (toggle); a note on market regime changes (toggle). **Orders are always
  fundable:** buys never spend more than cash plus the proceeds of the alert's sells
  that will execute (`core/execution/funding.py`) — the cash less what buys recorded
  beyond it are owed for, so those sells pay what's owed before any buy, and the
  capital they're sized from counts it too. The band can drop the small sells
  meant to fund a buy, and a PDT-blocked sell funds nothing, so buys are scaled to fit
  and the email says so. The backtest engine instead funds such a buy by
  renormalising, which trims every position pro rata — sub-band trades live would
  have to place by hand. Replaying the adopted package (2014–2026, excess over BIL as
  in 12.2–12.5) with live's rule, leftover proceeds earning nothing: Sharpe 0.81 vs
  0.83, CAGR 8.6% vs 8.75%, same drawdown and turnover. That is noise-level (12.6), so section 12's tables keep the
  engine's rule. Failures (Yahoo, refit) email at most once a day while
  retrying: the first at once, then by the calendar, from the first run after 6 am
  (a hold's daily reminder, below, keeps its own clock). An email that
  fails to send is retried only while alerts are on, until its deadline: for a
  rebalance's orders, the end of the window its email names (15:30, or 12:30 before
  a 1 pm early close: Execution tactics, section 6) — an email arriving later would
  say to trade in a window that has passed; for an urgent alert's marketable orders
  ("near the open", no window), the close — after which they're stale; two days for
  anything else. Past its deadline a queued trade alert reads expired on the page and
  in `pfm status` at once — its orders no longer pre-selected — though only the next
  run drops it (a trade recorded before then, or a cash change that leaves its buys
  unfunded, withdraws it instead, below). The retry
  slot never lets a problem
  report or note displace a waiting trade alert, nor a failure report a hold's notice or
  reminder (the failure tries again at its next retry); one that is displaced (a
  check-in by a failure report, say) is never sent, and the page says so of its
  signal rather than that it is being retried; a report that goes out drops
  one still queued on the same once-a-day clock; and state is saved on every run, so a
  retry is never sent twice. "In time" is judged on the running job clock, not on a
  time the job sampled earlier: a trade alert's deadline is checked before the SMTP
  session, and again in it once the server has taken the login, right before the
  email is handed over — the job's ledger reads, the email's rendering, the keychain
  lookup of the SMTP password, the connection and login, a Mac asleep mid-job all
  count (the time they took is counted on the true clock, across a DST change too) —
  and auto-record is armed only if SMTP took it by that deadline (the hand-over itself
  is the one step after the check). However the server answers the QUIT that ends
  the session — one that timed the session out while the Mac slept answers 421 — a
  check that stopped the email there still has (smtplib's own session raised that
  answer in its place: a failed send, retried), and an email the server took is
  sent (not retried: never sent twice). What a delivery records is when it went out (the email's time, a
  report's once-a-day clock, a hold's notice), and so is the day a failure
  report or reminder counts for: a job started the evening before that fails after
  midnight reports it as the new day's, and a report or notice found before midnight
  that goes out after it is the new day's too. A report built on waking says it was
  computed then. A trade alert whose orders expired before it
  could be sent — new or queued — is never sent. Nor is one whose orders the ledger
  has moved past: one delivery check, in the same path — right before the deadline
  check, before the SMTP session and again in it, for the first send and every retry
  alike (the retry queue also asks it before its own deadline check, so one found late
  says it was withdrawn, and the page and `pfm status` ask it as they read; a check
  that can't be made, a ledger read failing, is a send that failed: retried — in the
  retry queue, counted as one, the email waiting there to its deadline as the run
  goes on — and on the page or in `pfm status` the read fails, as any ledger read
  there does) — sets
  the alert against the two snapshots it carries. Its holdings snapshot: once you acted on its
  orders — Record as executed for its alert, or any trade
  recorded since they were computed, whatever date it carries (its ledger version
  says: a fill entered or imported, a sync that adjusted shares; for one queued before
  ledger versions, when the trade was recorded says, auto-record's own bookings
  aside, set against when the report it came with was built — the latest, or the
  last alert's (a newer report can replace the latest), while it has the email's
  session, kind and orders (the first email versions' carries no fills: its text
  lists them), noted on it while it is (on one without fills, under a key of this
  version's own: 913c8b1 noted such an email by session and kind alone, so its note
  may be another report's time, and the notes 3fb74c6 and 1379039 took by its orders
  can't be told from it — all are ignored; those two kept that report as the last
  alert, which still says) — or with no such report, when it was queued if it carries its fills
  (older code queued it as it computed them), else when its session closed:
  computed after that, its orders may not cover a trade recorded since, and as
  nothing says it was recorded after them, its withdrawal says just that — trades
  were recorded after its session closed, and the earlier version that queued it
  didn't note when its orders were computed) — it is withdrawn. Its funding
  snapshot, the cash its orders were sized
  from: the cash revision it was computed at (unchanged, so is their funding) and
  the cash less what's owed it was sized from. Once the cash was written since and
  its buys need more than the cash now (less what's owed) plus the proceeds of its
  sells that will execute (the rule that sized them) by more than the smallest order
  the app sends (min_trade_dollars, $10 — sized now they'd differ by less than any
  order it sends — or half a cent an order, rounding, if that's more), it is withdrawn
  as unfunded — a $500 buy sized from $500 cash, the cash then set to $0, would
  otherwise go out though sizing now says hold. A deposit, the same cash typed again,
  what's owed settled, a few dollars' drift (a fee, the fills' true prices: $997.42
  for a $1,000 buy), or a drop its sells still cover withdraws nothing: it goes as
  computed, auto-record books the buys the cash funds — unless the cash was set once
  their trading day opened, which may already include them: it holds them then
  (below) — and the next decision sizes from the cash then. One queued before the funding snapshot (e59ec07 to 3fb74c6
  saved none) is checked against the cash now — less what's owed, though 3fb74c6
  sized from the cash itself (so withdrawn, it says what its buys need, not that your
  cash changed) — and so is one the first email versions queued without fills, by the
  orders its text lists (a sell it marks BLOCKED, a day trade, funds nothing, as a
  blocked sell's proceeds never do). The shortfall is compared in cents: exactly
  $10 short, any amounts, goes. Withdrawn either way it is unsent and never armed,
  paused or not, and the page and `pfm status` say so, and why, at once (for a
  signal older code saved without an email status, the page reads the retry
  queue — but if older code's own Recompute replaced the report that email came
  with by other orders, no signal on the page carries it, and only `pfm status`
  says it was withdrawn, or expired). Withdrawn from the retry queue because trades
  were recorded, its decision stands: its orders were on the page in time, and you may
  have placed them; withdrawn there as unfunded, it decided nothing (above: Decision
  schedule). Withdrawn on its first send — a fill recorded, or the cash changed, while
  the report was built or its email rendered — its orders reached neither you nor
  the page (state is saved as the run ends): like orders built too late it decided
  nothing, its signal says the next close decides again, and that close does, on the
  ledger as it is then; a first send that finds its deadline passed there decides
  nothing the same way, and its orders came too late to place. A trade recorded, or
  a cash change that leaves its buys unfunded, past the orders' deadline, before the
  next run dropped the email as expired, withdraws it too (the run checks that
  first), and the page turns from expired to withdrawn: both unsent, neither booked
  nor checked, nothing waiting for either. The first
  email versions armed auto-record with an alert's orders when they computed it,
  email or not: dropped unsent — expired, or withdrawn as unfunded — the alert
  takes that batch with it, as does the email a later version's `pfm daily
  --force` queued in its place, with fills (from 1fd8331 on, older code armed only
  on delivery); withdrawn because you acted on its orders, only where the email
  log says no alert email for its session went out (below), else the batch stays
  for the close to hold for you to reconcile: one may have gone out, carrying
  orders the trades recorded since are part of. Not if an alert email for its
  session went out before — the last trade alert sent is logged apart from later
  emails: they emailed a recompute too, and armed its orders in place of the
  first's, perhaps the very ones it carried, found again, or others, which are
  booked though no email carried them in time: nothing tells the two apart. But
  older code logged only the last email: once its log moved past that alert
  email (a check-in a forced run emailed for the session, say), nothing says it
  went out, and the batch goes with the later one — 1fd8331's too, armed as its
  email went out in time: you record those orders — or, withdrawn, is held for
  you to reconcile, as is one whose orders no email carried: where the first
  versions emailed a check-in for the session, and a forced run then armed and
  queued the alert, only when the logged email went out differs, and that says
  nothing of when the alert was computed. Where older code's retry dropped the
  email and left the batch — the first versions' own: expired, fcb279c to
  e015f5a; withdrawn (you recorded its orders, or a trade dated after its
  session), 214cc1f to e015f5a; or 1fd8331's in its place, carrying fills:
  expired, fcb279c to 5f877e3; withdrawn, e59ec07 to 5f877e3; unfunded, 1379039
  to 5f877e3 — the first run here decides as this version's retry would, by its
  session's saved signal. The log says no alert email for a session went out
  where it stops before it: it logs no email, or the last it logs went out for
  an earlier session (once an alert for a session goes out, the retry queue
  keeps nothing for an earlier one, and no later run makes one), or, naming no
  session (a problem report), before it closed. Then any email of that session
  that went unsent, or that waits in the queue in the alert's place, says the
  batch goes: a forced run's check-in that took the alert's place in the first
  versions' one slot, sent here or expired over a weekend. Where the log names
  the session, a check-in's says nothing of the alert's: one that expired over a
  weekend leaves the batch to the close. Nothing says so where a Recompute of
  theirs found other orders after that, or a hold, before or after it, with no
  alert of theirs saved; nor where 7f23859 or 4fc071a dropped it after the close
  without a word; nor, once a check-in for the session or a problem report went
  out after it closed, where a forced run's check-in took the alert's place in
  the queue: that batch is booked. Until its email goes out in time the page
  doesn't say auto-record will book them, nor reads orders a recompute finds equal
  to them as emailed — nor, for any batch, beside orders other than the ones it
  holds. Each email is tied to the report it carried by an id (one queued before
  ids, by its session, kind and orders): a later recompute of the same session never
  replaces the orders of an email that went out or is still being retried (once it
  expired or was withdrawn, a recompute's orders take their place), and reads as
  that email only with the very orders it carried (orders equal to the alert's on
  the page, or to the previous report's, are the same delivery: a retry that lands
  later updates both). Older code (bbab40b to 7f23859, and 4fc071a after it, which
  changed only the app's icon: what's said here of 7f23859 holds for it) saved
  neither a last alert nor an email status:
  its latest report counts as the alert, kept as above, while an email in the
  retry queue carries its orders (a recompute here that finds that email's orders
  again is its too, queued), or if the last trade alert the email log says went
  out for its session and kind carried them. This version logs the orders each
  trade alert carried; for one older code sent, a batch it armed for that session
  says — on delivery, with the email's orders, from 7f23859 on (with a ledger
  version: the same orders say sent, other orders recomputed — computed after that
  email, as a recompute here says of its own) — and a batch without a version by
  holding other orders (recomputed), or the same ones if it was armed on delivery:
  the first email versions armed every report's orders, emailed or not, 1fd8331 the
  email's, so one that isn't the latest report's, saved before ledger versions for
  its session, was 1fd8331's (or this version's, from the text of an email older
  code queued). Nothing saying either way, orders whose email went out in the job
  that built them — logged at their build's own second: bbab40b to 7f23859 logged
  the job's start, the time they stamped its report with —
  read as sent (but the first email versions' Recompute retried the queue first, in
  its own job, so orders it found then read as that email's, whatever it carried;
  7f23859's did too, but armed auto-record as it went out: that batch says what it
  carried), and orders whose email is logged at any other time as
  "an alert email for this session went out", not saying with which orders
  (unconfirmed: kept as the alert all the same — auto-record may book them, and the
  page is where they're recorded from — like a sent one through a recompute here
  that finds others, but never pre-selected). So an alert 1fd8331 emailed whose
  orders its Recompute found again reads unconfirmed, and stays on the page beside
  the note that auto-record books them. A "sent" older code marked without a report
  id — by session and kind alone: fcb279c's, 913c8b1's on a report saved without a
  meta, 3fb74c6's and 1379039's last alert taken from such a report; bc245b5's and
  2a3a7fd's last alert too, though they took its "sent" from a batch that said so
  when one did, as nothing tells those apart — is only as sure as that: it reads as
  the log and the batch say, as one saved without a status does (recomputed once
  that email is known to have carried other orders: an alert email went out, not
  with these; unconfirmed if it went out on a later tick than the orders were
  built — so a retried alert of 7f23859's that bc245b5 or 2a3a7fd read as sent
  reads unconfirmed if this version first runs after the close that took its batch,
  booked, or dropped with auto-record off), and as sent only if they say nothing —
  but fcb279c's. It logged when an email went out: its own after the price refresh,
  the build and SMTP; a queued one a tick sent minutes after its Recompute,
  carrying other orders, the same way; and one its Recompute retried at its start,
  in the second it stamped the orders it found with — so nothing it kept says which
  job sent one: an alert it emailed reads sent while the batch it armed on delivery,
  with a ledger version, says so (whether or not its Recompute found those orders
  again), and unconfirmed once that batch is gone (its next session's run booked
  it, or cleared it with auto-record off), whenever the send is logged — or if its
  log, one email long, has moved on to another (a problem report, say): any alert
  email for the session and kind marked an alert's (a check-in it marked carried no
  orders, and reads as sent — one 4af1538 read as an alert's, unconfirmed, and
  kept so, is read again). And from 57a45c1 to 913c8b1, older code
  marked an email queued before report ids "sent" on the records of its session and
  kind, by those alone — so, on a Recompute that retried the queue first, the
  orders its rebuild found, under a report id of their own: a "sent" with a report
  id reads recomputed while the batch that email armed as it went out says it
  carried other orders (those are then the alert on the page: below). Each of these
  readings is made once, on the first run after the upgrade, and kept — and before
  that run (catch-up's refit holding the job lock, say), the page reads what older
  code saved as it will: which orders are the alert, their email, whether they came
  too late, the batches auto-record books (it saves nothing: the run does). Orders
  put back that older code saved as not emailed read as the alert's email, as it
  was judged (so the two still read alike once the batch that said it goes). A
  report older code saved that becomes the alert keeps the status it took as
  the signal's too, so the two read alike once the batch that said it goes — and
  one that doesn't keeps the status it read as well (a recompute's, by the batch
  an email older code sent armed as it went out: that batch may be booked, or go
  below), if it read one: none — no alert email logged for its session — says
  nothing yet, and an email older code queued, sent from here, may.
  Whether orders older code saved came too late to place is judged once, and
  kept with the alert: by when their email
  went out, as its log says (bbab40b to 7f23859 logged the start of the job that
  sent it: one a job begun before the deadline sent after it reads in time) — not
  by the report's time, which older code's
  Recompute stamped anew; for orders it saved as recomputed, only if something says
  that email carried them: they were other orders than the report before them, which
  may have been another recompute's — so they may be the very orders the email
  carried, found again (fcb279c's, or a later version's alert: 57a45c1 to bbd97ee
  read no batch, nor 57a45c1 to 1379039 the retry queue, and every version to
  1a68be1 took the reading of an fcb279c record with the same orders). While the
  email in the retry queue carries them, they read queued, as a recompute here
  reads its own, and that email's outcome lands on them; where the batch armed as
  that email went out holds them, or the log says so, they read sent (judged once,
  and kept: the page had said they weren't emailed) — orders older code flagged too
  late too (7502033 to bbd97ee, reading no batch, saved them as recomputed; 2a3a7fd
  to 9f1861d, reading it, as sent), the flag kept unless the log says that email
  went out in their window (below) — once a run of bc245b5's to 649e375's has
  dropped the batch armed as a late email went out, nothing says that email
  carried those 7502033 to bbd97ee saved as recomputed, and they read so; found
  again by a Recompute after the window,
  nothing saying which, they read too late (nothing pre-selected, but you can
  still tick them) — as orders its Recompute found after the window, which no
  email carried, must. Or — the log having moved on to a later email, or saying (it or a batch) that email
  carried other orders, or having none (alerts paused) — as the page offered them:
  7502033 kept which orders it offered in their window, as this version does, so
  orders its Recompute put back after the window, unflagged, read in time — but on
  a Recompute of a session older code ran, it began that list with the last
  alert's orders, taken as offered then however late they were computed (it
  checked only its own flag, which no version before it set), and begun so after
  the window it took no more; and 1e1362b to 4af1538 added to the list the orders
  of an alert email that went out in their window that they made the alert — one
  older code queued, that they sent, or (5c0a07e on) one older code sent itself
  (below) — set aside from the list for their session (another session's
  orders aren't on it), since the alert says they were offered. A list older code
  left (7502033 to 4af1538; this version marks its own) with one entry, so read,
  says nothing, whatever alert is on the page — unless it holds the latest
  report's orders, computed in their window: those were on the page then (a list
  begun after the window came with a later report), and a list that says holds
  the orders of an email made the alert too (389ec6e and bbe6b44 made them so
  beside a list of one entry without adding them). Whatever a list says, a
  recompute here reads the orders on the page as offered in time too, unless
  they came too late, or their session's run decided nothing (it came too late, or
  its alert's email didn't go: past its deadline or withdrawn on its first send, or
  withdrawn from the retry queue as unfunded), as for older code that kept no list:
  this version's list holds them, but older code's may not — orders an email
  carried in their window that 7502033 to 9f1861d flagged, their Recompute
  finding them again after it (below), aren't on theirs, which may hold nothing
  else; nor, on one 066d733 to bbd97ee began empty after the window, are those
  orders unflagged, found again then by fcb279c's Recompute and stamped anew
  (read as computed after it). Orders a run of
  7502033's to 4af1538's offered in time, then replaced on the page by a
  Recompute of theirs after the window — their email paused or unsent — read
  too late if a recompute here finds them again (nothing pre-selected, but you
  can still tick them). Else by when they were computed. Orders whose
  email went out after the window they name (older code sent and armed until
  the close) read too late to place, and the batch it armed with them goes,
  kept as the alert or not — and so does every batch armed for the session of an
  alert email that went out late, whatever its orders: the one older code armed as
  it went out (they may not be the saved ones: its Recompute's replaced them while
  that email waited — 1fd8331's fills, without a ledger version, beside a later
  version's Recompute among them), or one the first email versions armed with the
  orders they computed last, which no email carried in time: this version arms
  none such. So does one an earlier email armed in time, where older code's
  `pfm daily --force` sent a second alert email for the session late (1fd8331 and
  the first email versions emailed a session they computed again): 1fd8331 armed
  nothing after the close, keeping the first email's batch, but the first versions
  armed what the forced run found — the late orders, or, found the same, the very
  ones the first email carried in time — and nothing tells the two apart. What that
  email carried, where the batch armed as it went out says (older code logged no
  orders), stays in the log once the batch goes: a recompute here that finds those
  orders again reads them sent, too late to place. 1fd8331's batch from the first
  email, beside a forced run's that found other orders, reads as armed as the late
  one went out too, and the log keeps its orders as the late email's, though that
  one carried the forced run's: nothing tells it from fills 1fd8331's tick armed as
  it sent a queued email late, before the close. So the first email's orders, found
  again, read sent, too late to place (they went out, perhaps in time), and the
  forced run's read recomputed; taking a batch's orders only for an email sent by
  the close would read both recomputed, the first email's as never sent. The
  first email versions' batch beside a report
  1fd8331's Recompute saved after theirs (it armed nothing) reads as armed so, like
  1fd8331's fills there: its orders are kept, though that email may not have
  carried them (below). One the
  log says was emailed in time stays armed, whenever a recompute stamped it since:
  only orders older code saved without saying whether they came too late are
  judged so (from 57a45c1 it kept a report id, but said nothing of it before
  7502033, which said so only of orders that did; from 066d733 on, it said either
  way, as this version does) — but 7502033 to 9f1861d also flagged the orders an
  email older code sent in their window carried, their Recompute finding them
  again after it, not on their list (066d733 on noted that they came too late to
  place): an email the log says went out in their window, carrying them (the
  batch armed as it went out holds them, or the log's own orders), says they were
  offered, and they read sent, in time, without that note (a recompute here that
  finds them again after it puts back orders you could place); with that log moved
  on, nothing says when it went out, and they read too late — as when a recompute
  here past the window finds them again, nothing else saying the page offered
  them in it. Orders that read too late, judged or kept, older code's flag or a
  recompute's here, aren't auto-record's to book — the page says so beside them —
  and the batch armed with them goes; a recompute here past the window drops
  nothing else. And
  once an email the first email versions queued goes out from here, a batch of
  theirs for its session holding other orders (their Recompute's, while it waited)
  gives way to the orders the email lists — its text gives each one's dollars,
  shares, price and weights (a sell it lists at "0.0%" exits its position only if
  the shares it names cover the holding: it shows a weight under 0.05% so too):
  auto-record books what reached you. Once any email
  older code queued goes out from here and neither saved signal carries its orders
  (older code's Recompute replaced the report while it waited), those orders —
  its fills', or its text's — are the alert on the page, sent, and offered in their
  window (a recompute here after it that finds them again puts back orders you could
  place, beside any a recompute here offered in it). So are those of an
  email older code sent itself in their window, from 1fd8331 on, after its
  Recompute replaced them (fcb279c's replaced its last alert too: those orders read
  recomputed; 57a45c1 to 913c8b1, sending one from their retry queue after their
  Recompute had saved others as the last alert, marked those sent and kept them,
  and a Recompute of theirs back to the email's orders after it saved them as the
  latest report only, which reads as the alert's — the page had said they weren't
  emailed, offering the others pre-selected, while auto-record booked them; one
  of 066d733's to 913c8b1's after the window noted on it that they came too late
  to place, and that note goes):
  the batch it armed on delivery holds them, and the log, if it has their orders,
  agrees — sent after their window, that batch goes instead (above), and those
  orders, found again by such a Recompute after it and saved as the latest report
  only, read sent, noted too late to place (57a45c1 to c301356 sent such an email:
  the page had said they weren't emailed). But 1fd8331's fills, without a ledger
  version, beside a report a later version's Recompute saved (7f23859 on, with
  one), leave no such trace: nothing tells them from a batch the first email
  versions armed with the orders they computed last, so nothing says which orders
  that email carried. The Recompute's orders stay the alert, recomputed
  (pre-selected if offered in their window), and the email's, found again by such a
  Recompute, read recomputed too (one of 066d733's to 913c8b1's after the window
  noted that they came too late to place) — 7f23859 saved no alert: its
  Recompute's orders show as the latest report, recomputed, and the email's, found
  again in their window, read unconfirmed, beside the note that auto-record books
  them.
  Auto-record books the batch at the close if the email went out in time, which,
  beside the Recompute's orders, the page doesn't say before it does — late, the
  batch goes (above). One the first
  email versions queued, sent by them or by 913c8b1, 3fb74c6 or 1379039, leaves no
  such trace — the first versions armed every report's orders, and the batch left
  is their Recompute's — so nothing says which orders it carried: that batch is
  booked if the email went out in time (late, it goes: either reading says so),
  and the page shows the Recompute's orders as unconfirmed, beside the note that
  auto-record books them. Beside a report 1fd8331's Recompute saved after theirs
  (it armed nothing), that batch reads as 1fd8331's fills, armed as the email went
  out — nothing tells them apart. Sent in their window by a version from 1fd8331 to
  1379039, its orders are the alert, sent, and auto-record books them, though the
  email carried the orders it was queued with; sent late (by 1fd8331; by 7f23859 to
  c301356 before the close, after which they dropped it unsent; from e59ec07 on it
  expired unsent: above), they're kept in the log as what it carried (above). While
  the email still waits in the retry queue, that batch reads as this version's
  queued alert's: not armed. One bc245b5 to 2a3a7fd sent from
  their retry queue left less: they dropped that batch and logged only the email's
  dollars, so its orders are neither on the page nor booked, and the Recompute's
  read recomputed; from 1e1362b on, the version sending it armed auto-record with
  the orders the email carried, and those are booked.
- **Credentials.** SMTP settings live in `data/notify.env` (gitignored, mode 600);
  the password goes to the macOS Keychain (`pfm-smtp`) when available. Port 587 must
  offer STARTTLS before the login or any order is sent (465 is TLS from the start).
  Nothing personal is in the repo — it's public.
- **Closing the loop.** Trade sizes come from the ledger, so keeping it right must
  be cheap. Four paths, from zero effort to exact:
  *auto-record* (opt-in; `auto_record_fills`) books an alert's trades at the next
  session's close as source `auto`, but only for an alert that actually went out
  before its deadline (for a rebalance, the end of its window: it assumes only
  orders that reached you while the advice was to place them; not a send-free
  recompute, paused or unconfigured email, or a failed or withdrawn send: one the
  delivery check withdrew, first send or retry, or the retry queue dropped or let
  expire, is neither booked nor checked. A batch the first
  email versions armed is theirs: they armed every alert when they computed it,
  emailed or not, and it is booked or checked as they would have, unless the retry
  queue drops its alert unsent, its alert went out after the window its orders
  name, or the email they queued goes out from here carrying other orders than the
  batch holds (their Recompute's: the email's take its place) — above). It doesn't book over
  any change made after the alert was computed,
  whatever date that change carries (`Ledger.trades_version`; the version decides,
  not the date — a sync dated today is a day after an alert it released; for a batch
  armed before versions, when the change was recorded, set against when the report
  it came with was built, as for its queued email above — nothing saying when, its
  session's close, and the hold then says that the earlier version that armed it
  didn't note when its orders were computed; the Execution page reads an alert
  saved before versions the same way, so it doesn't say auto-record will book
  orders the run will hold): it stands
  down, and unless the change settles the alert (below), new orders wait for you.
  It books only sells the alert allowed, then buys budgeted against cash (less what's
  owed: those sells pay it first) plus those
  proceeds at fill prices — booked in one transaction that first re-checks the
  ledger, so a fill entered by hand meanwhile makes it stand down instead of
  booking twice, and your brokerage's cash set meanwhile holds it, as one set
  before would (below): the booking's own transaction checks for such a set, so
  one landing while it plans can't slip in. The report says when it trimmed the buys to fit, and what
  was owed — or that it booked none of them: the budget leaving nothing, or too
  little for any, once shared out, to make the smallest order the app sends (it
  stays in cash). It books
  all of an
  alert's legs or none: if a fill-day close is missing it waits for it (up to five
  days) rather than book half a rebalance, and says so on the Execution page and in
  the next email. So it does for one the provider disputes — the leg's refreshed
  history refused while the provider still prints it (section 7), its cached close
  maybe the one since corrected — rather than book at it, saying why (and, for a
  refusal only you can resolve, what resolves it). The next decision waits with it — orders sized on a ledger
  missing fills you made would repeat them — until the batch is booked (still waiting
  the next morning, it is reported as a problem; once nothing waits for it — auto-record
  switched off, or the alert's fills recorded or synced since — the page and `pfm
  status` stop saying so, and the next run decides). If it isn't
  booked (its close never came, or stayed disputed, it couldn't be booked, the ledger changed in a
  way that doesn't say which of its trades were made — an unrelated fill, an
  import, a pre-close sync that adjusted shares — or your brokerage's cash was set
  once they could be made, from the open of the session they were for: typed in, a
  hold settled, or a sync, even one that adjusted no share — the dialog starts from
  the ledger's share counts, so its cash may include trades they don't show, and
  booking them by their net would count them twice; a balance set before that open,
  a deposit or a sync as a check that evening, can't include them, and they're
  booked from it — unless an earlier version set it after the alert, noting no time:
  below), its trades are unknown, so no new
  orders go out until you settle that alert, positions and cash: "Nothing more to
  record" for that hold, with the cash your brokerage shows (set in the same
  transaction), once the ledger shows what you did — the fills you made entered
  (Record as executed for its orders, ticking only those not in the ledger yet,
  or by hand), or none if you didn't trade; a stale page can't settle another
  hold — or a brokerage sync with your cash, a complete snapshot. Settling by hand
  is one conditional transaction: that the hold is still open, and the trades and
  cash the page showed, are checked again inside the write, so a confirmation that
  lands late (a second tab, a double submit, a page loaded before a fill was
  recorded elsewhere) settles nothing (409) if meanwhile the hold was settled or
  trades or cash moved — it never overwrites the cash of what came after it.
  Entering fills
  settles nothing by itself: one leg says nothing of the others, and a fill
  entered on the Portfolio page or imported moves no cash, so Record as executed
  for the rest would leave cash off by its amount. The page never pre-fills that cash
  (nor the sync dialog's): you type what your brokerage shows, the ledger's
  beside it. You are emailed once per hold, again if that email expires
  undelivered, never once it is settled; a daily reminder ("Waiting for you", not a
  failure report: nothing clears a hold by retrying) says so each morning it lasts,
  weekends too (the first run from 6 am), on its own clock — a failure report that
  day doesn't replace it, a notice that went out that day (from the retry queue too)
  is that day's reminder, and none is tried while a notice waits in that queue — and
  one still queued when the hold is settled is dropped (the page and `pfm status` stop
  saying it's being retried at once). `pfm status` says it's
  waiting for you from the start (an error from before the hold gives way to it once
  a run outlives it; an outage still going on stays in view beside it) until you
  settle it, and `pfm daily --show` says what
  settles it even when the run backed off. Auto-record
  stands down without a hold for a sync with cash made after its fill session
  closed (even one that adjusted nothing: it says the trades weren't made; a sync
  made earlier — that evening, or the next morning — can't show trades made later),
  or for the alert's own Record as executed — if that is all that changed the
  ledger since the alert, in one go or several, in any order (each moves cash; the
  alert's marker says which ledger versions its records cover), or whatever else
  did before a record of them with your brokerage's cash, which vouches for it
  (below). Both are checked
  again inside the booking's transaction, so one landing while it plans counts too.
  Cash never goes below $0: what a buy costs beyond it is owed, and the next cash
  recorded pays that first, so a buy recorded before the sale that paid for it
  comes out right. A shortfall under $1, or under half a cent a share of the
  alert's fills recorded as executed so far (its legs, in any order; its marker
  counts them, and nothing carries to the next alert), is rounding in the fill
  prices, not owed: an average price is shown to the cent, and a buy spends all the
  cash. The rounding is said of what the alert's records leave together, not of one
  record's part of it: a shortfall within it is kept for the alert — cash shows $0,
  and nothing is owed, held or sized for it — and the alert's next record that moves
  cash starts from it. So its legs leave the same cash in one go or several, in any
  order ($99,960 of cash, a $100,000 buy and its $1,000 sale leave $960 however
  they're recorded), and a later buy that takes the shortfall past the rounding owes
  all of it; what the alert's last record leaves within it stays rounding. Another
  alert's records neither pay it nor round with its shares. Rounding earlier alerts
  left in the cash isn't: a later buy that spends all your brokerage cash owes it,
  as it would cash the ledger never booked (a dividend). The header says what's
  owed meanwhile (not a shortfall kept within rounding), and setting the cash (by
  hand; settling a hold; or a sync with cash) settles it, and any shortfall kept for
  an alert with it. The header saves the amount it shows again only while something
  is owed, so typing that amount again settles what's owed, but not a shortfall
  kept within rounding (it isn't owed): the alert's next record still starts from
  it. A balance set after the alert's trading day opened may already include its
  other legs, so those are then recorded with the cash your brokerage shows, or as
  shares only (Record as executed, below).
  A shortfall the version before this one dropped as rounding stays dropped: it kept
  nothing to carry. Until then what's owed is cash you don't have — the stored cash and what's owed are one
  signed balance's two halves, which the ledger moves as one: the portfolio's value
  (the page, its snapshots), the capital orders are sized from, and both funding
  paths (the alert's sizing, auto-record's booking) count the cash less what's owed,
  below $0 while anything is, so a sale pays what's owed before it funds a buy. A
  cash passed to the API as a what-if (`?cash=`) is your brokerage's, nothing owed.
  With a fill entered on the Portfolio page or imported before, between or after the
  records, part of the alert recorded by the version before this one and the rest by
  this one (its records say neither what else changed the ledger nor what cash a buy
  recorded beyond it lost), a record without moving cash, or buys still owed for when
  the run checks, its legs may all be in but not their cash, so orders wait for your
  cash as for any hold;
  the hold says which, the first of those that applies (what was owed, as it stood
  then; in a chain the version before this one started, what changed before this
  one's first record can't show, so it says the older version's). An alert only that
  version recorded is taken at its word, as that version took it — in full or in
  part, whatever was entered since (a buy still owed for aside): its marker, the
  fills' date alone, says neither
  which legs it put in nor what else changed the ledger, and any reading of the
  ledger misjudges some record (one of none, legs dated two days, another alert's
  fills that day), holding for nothing or booking legs it said weren't made. Its
  cash stays as that version left it (it stopped at $0 what a buy cost beyond it; a
  sync with your brokerage's cash puts it right). Only auto-record holds, and only
  for an alert it books (emailed in time; the first email versions' batches aside,
  above): with it off, or for an alert whose email never went out in time (alerts
  paused or email not set up when it was built, one withdrawn unsent, first send or
  retry, or one that expired unsent or the retry queue dropped), nothing waits for
  what's owed: the next alert is sized from the ledger as it stands, its cash less what's
  owed (its sells pay that first — if a sale not yet recorded paid for those buys,
  its orders would repeat it, so record the sale before the run); the email's
  capital line and the header show what's owed. For a batch a run left waiting
  for a close, the Execution page then says, until the next run, that auto-record
  can't book them and that run will hold, as `pfm daily --show` does — not that it
  is still waiting, nor (beside its orders) that auto-record will book them. Before
  a run gets to the batch nothing says so ahead of it: the header says what's owed,
  and recording the sale in time pays it. Nor does the page say auto-record will
  book orders a brokerage sync after their session's close already accounts for
  (the run stands down for them): it pre-selects none of them, auto-record on or
  off, saying that fills after the alert are in the ledger if the sync adjusted
  shares, else that the sync shows what you hold — one that adjusted nothing says
  you didn't trade them.
  A newer alert's fills (one already sent) queue behind a waiting
  batch and are booked after it, in the order they were traded. A booking commits
  which alert it booked together with the fills, so a restart after a crash
  recognizes it instead of taking it for a fill entered by hand. Every batch it
  books, skips or stands down for is noted in the next report and listed on the
  Execution page (which doesn't pre-select orders auto-record is set to book), and
  one it leaves to you is emailed, even on a quiet day — kept pending until an email
  carrying it is
  sent (a queued email that is displaced or expires leaves it pending). *Record as
  executed* books the fills the Execution page shows — the last alert's orders, the
  same ones the email carried, editable — all or nothing, dated the session they were
  for (editable), with cash moved inside the same transaction, and refused if the
  ledger changed since the page loaded (a double submit or a stale tab; the page's
  version is read before its "already recorded" status) — its trades or its cash:
  the ledger counts every write of the cash (`cash_version`: an edit, a hold
  settled, a sync with cash, fills recorded with their cash, auto-record's
  bookings), so a form filled against an older revision books nothing, whatever
  the amount. The ledger also keeps which revision last *set* your brokerage's
  balance (`cash_set_version`), and when (`cash_set_at`: on the ledger's clock, a
  sync at its snapshot's time), and each alert keeps the revision it was computed
  at — a recompute that replaces a session's orders (not emailed: alerts paused)
  keeps the revision they were first offered at, as a balance set since, once
  their trading day opened, may hold fills made from them. Once your cash was set after the alert, from the open of the session its
  orders were for (when its fills could first be made: a balance set before then —
  a deposit typed that evening, a sync as a check — can't include them, and takes
  their net), it may already include its fills, so they're never added to that
  balance by their net: the page asks for the cash your brokerage shows now, saved
  with them in the same transaction (it settles what's owed, and any shortfall kept
  for the alert), or records the shares only, the cash as it is; and auto-record
  holds them instead of booking them, saying so beside them (above). A sync made
  then counts, even one that adjusted no share: the dialog starts from the ledger's
  share counts. An alert older code saved carries no revision, and older code
  counted no set of the cash: a balance it saved after the alert (its fills in it)
  can't be told from one saved before, so — a cash booking at stake — any balance
  may have been set after that alert, unless this version noted it was set before
  the alert's fills could be made, and its fills are never added by their net
  either: the page says why, and asks for the cash your brokerage shows, or records
  the shares only. A batch armed with no revision (before 1379039) is booked as the
  code that armed it booked it, from a balance whose set wasn't timed either:
  nothing says the set came after it. One armed with a revision (from 1379039 on,
  this version's included) is held by a set made after it by 1379039 to 1e1362b,
  which counted sets but noted no time (`cash_set_at` from 411d03f on): it may have
  been made once the fills could be, so the hold, the page and a refused record say
  that an earlier version set your cash and didn't note when — not that it was set
  after the open. The page sends the revision of the alert it shows with
  its fills, so a page left open while a newer alert replaced that one records them
  as it would have before; without it (an older page, the API), the same goes for
  an alert the state no longer holds as for one older code saved. A refused record
  says why on the page; if a newer alert's orders replaced the form's meanwhile,
  none is pre-selected, and the page points to the Portfolio page for the fills
  you made — only those the ledger doesn't hold, if fills were recorded since it
  loaded: auto-record books an alert's fills before the next alert is computed,
  or another tab recorded them (the page reloads its Alerts section, which says
  what auto-record booked, and the cash). A record with your brokerage's cash vouches for everything before it in
  the alert's marker: earlier records that moved none, fills entered otherwise
  (the Portfolio page, an import, a sync), and what older code recorded. The marker
  starts over from it (`cash`), so auto-record stands down for the alert; what
  changes the ledger after it still shows. A fill dated before
  trades already recorded is placed by replaying FIFO over the whole history, so
  lots and realized P&L come out as if it had been entered on time (one dated the
  same day as the latest trade simply appends, unless that day's trades carry later
  times). Trade dates are stored in ISO form, whatever a file or form used: ISO,
  YYYYMMDD, a US date (a spreadsheet's 2/20/2026 or 2-20-26 is Feb 20) or one with
  a month name and a year; a day-first, dotted or year-less date (even one with a
  time) is refused rather than guessed. So every date comparison and replay puts them in the right order.
  Dates older versions stored as given are rewritten in ISO once, when the ledger
  opens, and lots and realized P&L are rebuilt in true date order in the same
  transaction (older code paired lots in the raw text's order, 1/5/2026 before
  12/15/2025); a history that can't replay keeps them, and every fill replays until
  it can. So a Robinhood import's replaced range and every date comparison see
  them. A replay orders fills by day and, where it is known,
  by time; a fill without a time is placed at its day's start if a buy and at its
  end if a sale. Every write that plans against the ledger (fills, imports, a
  sync, settling a hold) takes the write lock before it reads.
  Those orders stay on the page after quieter closes until they're recorded or a
  newer alert replaces them; the page says whether their email went out (the outcome
  is stored with the signal: sent, queued, dropped (displaced from the retry
  queue), expired, withdrawn (you acted on its orders: trades recorded since they
  were computed), withdrawn_since_close (for one an earlier version queued without
  a usable note of when its orders were computed: trades recorded after its session
  closed), unfunded (its buys need more than the cash, less what's owed, plus
  its sells), unconfirmed (older code's record: an alert email for its session went
  out, these orders or others), or recomputed
  and not emailed — withdrawn and unfunded on its first send too; a queued trade
  alert reads withdrawn as soon as you act on its orders, unfunded as soon as the
  cash doesn't cover its buys, expired once they're past their deadline, a
  queued check-in never does).
  The optimizer's current output appears below only as a labelled preview. The **Robinhood
  account-activity CSV import** (`core/portfolio/robinhood.py`) books real fills and
  is the record for its date range. `Ledger.replace_trades` deletes every trade dated
  in the range (manual, suggested, auto, sync, earlier imports), inserts the file's
  trades and rebuilds lots and realized P&L by FIFO replay, atomically, so
  provisional rows are superseded and overlapping re-imports never double count. It
  refuses rather than guesses: a file with any unreadable trade row, a dated row
  without a transaction code, or a line of the wrong width is
  rejected before anything is written, and so is one whose history no longer fits
  trades recorded after its range (the error says which date to export through).
  *Sync with brokerage* reconciles positions to typed-in share counts (adjustments
  tagged `sync`). Cash moved server-side (`settings` table) so the background job
  sizes trades with it. The ledger's one SQLite connection is shared by request
  threads and jobs, so every public `Ledger` method runs under one re-entrant lock as
  a complete transaction: a failure rolls back what it started, and no one else's
  commit can land inside an import's delete-and-replay.

Not done, deliberately: a cloud runner (GitHub Actions) would also cover a Mac
that's off for days, but this repo is public — Actions logs and any holdings
needed to size trades would have to live outside it. Revisit with a private repo.
