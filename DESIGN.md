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
  regime-conditional estimates encode.*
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
  reformulation (min y′Σy s.t. y′(μ − r_f) = 1, y ≥ 0; w = y / 1′y). Alternative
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
| Reoptimize weights | **Weekly (weekend run → live Monday)** | App scheduled job |
| Event-driven reoptimization | When the market or a held asset's forecast regime flips with smoothed probability > 0.7 for 2 consecutive closes | App scheduled job |

The trigger's threshold (0.7) and smoothing window (2 closes) are config parameters
(`config/strategy.yaml`), and the backtester sweeps them — the defaults are priors to
be validated, not constants. Because the trigger evaluates on *closing* data, event
trades execute the next morning, which also keeps them from becoming same-day round
trips (see PDT guard, Section 10).
| Refit JMs + GBT forecasters (frozen hyperparameters) | Weekly (weekend) | App scheduled job |
| Re-tune λ, GBT hyperparameters via time-series CV | Monthly/quarterly, or after model-health alerts | **Notebooks (manual)** |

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
  market plus cash, via `core/portfolio/weights.py`) **and the optimal target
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
- Suggested trades: ranked by marginal contribution to portfolio Sharpe
  (∂Sharpe/∂w_i per dollar), filtered by no-trade bands; regime-trigger trades flagged
  urgent.
- Trade queue with per-trade execution tactic recommendation (below).
- **PDT guard widget:** day trades used in the rolling 5-business-day window (X/3),
  with the date each one ages out; queued trades that *would* create a 4th day trade
  are blocked with an explanation (Section 10).
- Fill logging → implementation-shortfall tracking vs arrival price.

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
3. **Time-of-day rule.** Default execution window 10:00–15:30 ET: skip the open auction
   volatility and wide opening spreads; only urgent regime trades trade at the open.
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
  alongside the universe.
- **Ledger:** SQLite — `trades` (immutable rows), `lots` (FIFO state), `fills`
  (execution log), `snapshots` (daily portfolio value for the equity curve),
  `universe` (membership, status, proxy ticker, fit metadata — see Section 3.1).
- **Model artifacts:** `data/models/{ticker}_cjm.joblib`, `{ticker}_gbt.joblib` +
  `fit_metadata.json` (fit date, λ, CV scores, data range).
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
