# Regime-Aware Portfolio Manager

A local web app for quantitative active portfolio management, built on **continuous
statistical jump models** for bull/bear regime identification and **regime-aware
long-only max-Sharpe optimization**, following:

- Aydınhan, Kolm, Mulvey & Shu (2024), *Identifying patterns in financial markets:
  extending the statistical jump model for regime identification*
- Shu, Yu & Mulvey (2025), *Dynamic asset allocation with asset-specific regime forecasts*
- Li, Mulvey & Fabozzi (2026), *Smart Trading Rule: A Modular Machine Learning
  Framework for Portfolio Optimization with Transaction Costs* — the cost-aware
  whether-to-trade execution layer

See [DESIGN.md](DESIGN.md) for the full architecture.

## Daily use — no terminal required

One-time setup on your Mac (from the repo root):

```bash
./scripts/install.sh
```

It creates the Python environment, fits models if none exist, builds the dashboard,
asks for your email settings (Gmail + an [App Password](https://myaccount.google.com/apppasswords)
works best; the password goes into the macOS Keychain), installs a **login service**,
creates a **Portfolio Manager app** in `~/Applications`, and opens
**http://localhost:8000**. Safe to rerun after `git pull`.

After that:

- The app runs in the background whenever you're logged in and restarts itself if it
  crashes. To open the dashboard, click **Portfolio Manager** — drag it from
  `~/Applications` to your Dock, or find it with Spotlight/Launchpad. It starts the
  app if it isn't running, then opens http://localhost:8000. (Moved the repo? Rerun
  `pfm app install`.)
- After each close (4:35 pm ET) it refreshes prices and runs the strategy, once it
  has the *final* closing price for everything it trades (it retries hourly and
  emails you if a close is still missing the next morning). When the strategy says to
  trade — on its decision day or a market-regime trigger, filtered by the smart trading
  rule — you get an **email with the exact orders** (sells first, dollar amounts and
  share counts). The buys never spend more than your cash plus that email's sells — less
  anything still owed for buys recorded beyond your cash, which the sells pay first. Quiet
  periods send one short check-in per decision period (toggle in the dashboard). If the
  Mac was asleep at the close, the alert arrives within ~20 minutes of waking — unless
  its orders' window has passed by the time it would go out (checked once the mail
  server has taken the login, right before the email is handed over, however long the
  run took): then it isn't sent (the
  Execution page shows its orders, none pre-selected), and the next close decides
  again. An email that fails
  to send is retried until its orders go stale (the end of the window it names: 3:30 pm,
  12:30 on an early close; an urgent alert's, the close) — it has then expired. Right
  before an alert goes out, first try or retry, the app checks its orders still fit
  your ledger: trades recorded after they were computed withdraw it, and so does a cash
  change that leaves its buys needing more than your cash plus its sells, by more than
  the smallest order the app sends ($10: a deposit, or a few dollars' drift, doesn't —
  it goes as computed) — even once stale, if the next run hasn't dropped it yet.
  Either way it's never sent, the Execution page still shows its orders, none
  pre-selected, and it and `pfm status` say which at once (for one an earlier version
  of the app queued and then recomputed with other orders, the page shows the
  recompute's orders instead, and only `pfm status` says what became of the email).
  One withdrawn on its first try, or on any try because your cash doesn't fund it,
  decided nothing: the next close decides again, from the cash then (one withdrawn from
  the retry queue because trades were recorded keeps its decision: they may be its
  orders, placed from the Execution page).
- Trade the next session. Trade sizes in alerts come from the holdings the app has on
  record, so keep them current — pick whichever is least effort:
  - **Do nothing (opt-in):** tick *assume I trade each alert* (Execution → Alerts). The
    app books each emailed alert's trades at the next session's close, only for alerts
    that actually reached you in time (one withdrawn or expired unsent it leaves be),
    and stands down if you recorded them yourself (*Record as executed*, with nothing
    else entered since the alert and no buy still owed for — or, whatever was entered
    before it, with the cash your brokerage shows; what an earlier version of
    the app recorded on its own is taken at its word) or synced with your brokerage,
    cash included, after that close. If it can't tell what you traded or what cash
    that left — a close never came (or the price provider's corrected one stayed
    refused), you entered other fills since the alert (on the
    Portfolio page, or imported: they move no cash — unless you then record the
    alert's fills with the cash your brokerage shows), an earlier version of the app
    recorded part of it and this one the rest, a sync before that close changed your
    share counts (you could still trade after it), your cash was set once that day's
    trading opened (typed in, a hold settled, or a sync, even one that changed no share
    count: its cash may include trades, and booking them by their net would count
    them twice), or a buy you recorded cost more than the cash and the sale that pays
    for it isn't recorded yet — no new orders go out until you settle that alert on
    the Execution page: you're emailed once, then reminded each morning, and settling
    asks for the cash your brokerage shows. A balance set before that day's trading
    opens (a deposit, or a sync as a check that evening) holds nothing: the app still
    books the trades, so if you then don't make them, sync again after that close.
    One an earlier version of the app set, before you updated, counts the same way if
    that version noted when it set it; if it didn't, it may have been after the open,
    and one set after the alert holds them all the same — unless the alert itself came
    from a version that didn't note the balance its orders were sized from either:
    those trades are booked as that version would have booked them (the Execution page
    says which, beside them).
  - **One click:** Execution shows the latest alert's orders (the same ones as the
    email); adjust to your actual fills → **Record as executed**, or press **Mark
    executed** on each order's row as you make it, which records that fill alone and
    checks the order off (✓ Executed; nothing un-marks one, so a fill marked by
    mistake is put right by a brokerage sync) — cash updates automatically, in one go
    or leg by leg in any order, with the same result (cash
    stops at $0, and what a buy costs beyond it is owed until its sale is recorded —
    within rounding in the alert's fill prices it isn't owed, but the alert's sale
    still pays it; the header shows what's owed meanwhile, and the portfolio's value
    and new orders count it as cash you don't have). If your cash was set once the
    alert's trading day opened (typed in, a sync with cash, or a hold settled), it may
    already include those fills: the page then asks for the cash your brokerage shows
    now and saves it with them, or records the shares only — it never adds their net
    to that balance, and with *assume I trade each alert* on, it says auto-record
    won't book them either. So it does for the orders an earlier version of the app
    saved, and for a balance an earlier version set, once you update: by when it was
    set, if that version noted it, or else whenever it was set after the alert — it
    may have been after the open; but for an alert from a version that didn't note
    the balance its orders were sized from, with a balance set by a version that
    didn't note when, it says auto-record will book them, as that version would have
    (above). A page
    left open while your cash changed elsewhere records nothing: reload it and check.
    One left open while a newer alert replaced its orders still records them; if it
    can't, it says why, and you enter those fills on the Portfolio page — those the
    ledger doesn't already hold, when the reason is fills recorded since it loaded:
    auto-record may have booked them (the Alerts section says so), or another tab
    recorded them. Record the sale before the
    next run: with *assume I trade each alert* on, that run, checking an alert it books
    (one that reached you in time) and finding a buy still owed for, holds new orders until
    you settle that alert as above (recording the sale after it pays what's owed, but
    doesn't release them); without it, or for an alert whose email never reached you in
    time (alerts paused when it was computed, or one withdrawn or expired unsent:
    auto-record leaves it be), nothing waits: the next alert is sized from the ledger
    as it stands, its cash less what's owed, so its sells pay that first (if the sale
    you didn't record paid for the buy, those orders would repeat it). Orders a sync
    after their session's close already accounts
    for, or that came too late to place, aren't pre-selected. The optimizer's current
    output below it is just a preview.
  - **Exact, in bulk:** Robinhood → Account → Reports and statements → Reports →
    *Account activity* CSV → import it on the Portfolio page. Real fill prices; it becomes
    the record for its date range (replacing app-recorded or auto-booked trades there), so
    re-importing overlapping ranges never double counts. Monthly is plenty. A file the app
    can't fully read is refused with nothing changed, so a bad export can't drop a fill.
    An import doesn't change your cash (nor does a trade entered on the Portfolio page):
    update the cash box at the top of the page, or sync.
  - **Quick fix:** Portfolio → **Sync with brokerage…** → type the share counts and cash
    your Robinhood app shows.
- If something breaks (Yahoo down, a failed refit), you get one email a day about it
  while the app keeps retrying.

Handy commands (all optional): `pfm status` · `pfm email test` · `pfm daily --show`
(print the latest signal) · `pfm daily --no-email --show` (preview a close the app
hasn't processed yet, without using up its alert) · `pfm service logs` ·
`pfm app install` · `pfm service uninstall`. While orders are on hold, the `daily`
commands print what settles the hold instead of orders (and a preview says when the
scheduled run will hold them).

## Status

- [x] `core/` library: data layer (yfinance → parquet), FIFO trade ledger with PDT
      guard, CJM regime models, regime-conditional estimation, regime-mixture
      VaR/CVaR, max-Sharpe optimizer, execution tactics
- [x] Model-fitting notebooks (market + per-asset CJMs, GBT regime forecasters)
- [x] Walk-forward backtest engine (`core/backtest`: causal regime pipeline,
      weekly + event-triggered rebalancing, costs, no-trade bands)
- [x] Backtest notebook (parameter sweeps over precomputed regime paths)
- [x] FastAPI backend (`app/`: portfolio, regimes, optimal weights, VaR/CVaR,
      trade suggestions with PDT guard, GUI-managed universe, Excel downloads,
      daily/weekly scheduled jobs)
- [x] React frontend (`frontend/`: Portfolio, Analytics, Execution pages,
      Robinhood-minimal aesthetic), served by the backend from the same port
- [x] Unattended operation: email alerts on trade signals, NYSE-calendar-aware daily
      job with sleep catch-up, `pfm` CLI, macOS login service (DESIGN.md section 13)
- [x] Strategy review 2026-12 (DESIGN.md section 12): live/backtest parity fixes,
      universe/cadence/cap changes, honest long-window results —
      reproduce with `python scripts/strategy_review.py`
- [x] Autoresearch 2026-12-18 (DESIGN.md section 12.8, `research/autoresearch/`):
      27 logged walk-forward trials, mostly Mulvey-group ideas. Adopted: the inverse
      ETFs (SH, PSQ) stay modeled but are no longer held (`never_hold_categories`).
      Round 2 (DESIGN.md 12.9): the live max-Sharpe hurdle is the backtests' fixed
      2.5% a year (`hurdle_rate_annual`), no longer the T-bill yield

## Development setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,app]"
pytest -m "not slow"        # fast suite; plain `pytest` includes model-fitting tests

# fit the walk-forward model vintages (the refit job does this too; CV lives in notebooks/)
python scripts/fit_models.py

# walk-forward parameter sweeps (CLI twin of notebooks/backtest.ipynb)
python scripts/backtest_sweeps.py
python scripts/strategy_review.py      # every 2026-12 review experiment incl. GBT (DESIGN.md 12)

# one-time: register the venv as a Jupyter kernel for the notebooks
pip install -e ".[notebooks]"
python -m ipykernel install --user --name pfm --display-name "Python (portfolio-manager)"

# app: API + built dashboard + scheduler on one port
pfm build && pfm serve                  # http://localhost:8000  (--no-scheduler: no jobs/alerts)

# frontend hot-reload while developing (proxies /api to :8000)
cd frontend && npm install && npm run dev   # http://localhost:5173
```

## Notebook workflow

All notebooks are pinned to the `pfm` kernel (registered above). **Working
directory does not matter**: every artifact path is anchored to the repo root via
`core.config` (the editable install resolves `core` to this checkout), so prices,
models, and the ledger always read/write the same `data/` regardless of where
Jupyter was launched. What *does* matter is the run order — each notebook consumes
the previous one's artifacts from `data/models/`:

| # | Notebook | Produces | Consumed by |
|---|---|---|---|
| 1 | `market_regime.ipynb` | `market_cjm.joblib` (+ chosen λ → `config/strategy.yaml`) | 2, 3; the app via λ |
| 2 | `asset_regimes.ipynb` | `{SYMBOL}_cjm.joblib` per asset | 3 |
| 3 | `forecasters.ipynb` | `{SYMBOL}_gbt.joblib` per asset | app: shown in Analytics, not traded (`forecast_source: persistence`) |
| 4 | `backtest.ipynb` | chosen cap/band/trigger → `config/strategy.yaml` | app |

Notes:
- If notebook 1 changes λ, re-run 2 and 3 (their models embed it) and delete
  `data/backtests/regime_paths.joblib` so notebook 4 refits its walk-forward paths.
- The app doesn't load notebooks 1–2's `*_cjm.joblib`: it fits the backtest's own
  walk-forward vintages (`data/models/vintages/`, DESIGN.md section 13) from the
  settings in `config/strategy.yaml`, so changing λ there refits them all. The refit
  job fits missing ones (a new one each January) with *frozen* hyperparameters;
  `pfm refit` refits all of them from scratch. Re-tuning stays manual, here.
- `forecasters.ipynb` builds its features from notebook 1's full-history fit; before
  GBT forecasts could be traded again they'd need the stitched vintage paths.

## Quick taste

```python
from core.config import PRICES_PATH
from core.data import update_price_cache, load_close_prices, daily_returns
from core.regimes import AssetRegimeModel

update_price_cache(["^GSPC"], PRICES_PATH)
mkt = daily_returns(load_close_prices(PRICES_PATH, ["^GSPC"]))["^GSPC"].loc["2008":]
model = AssetRegimeModel(jump_penalty=50.0).fit(mkt)
print(model.current_probabilities(mkt))  # today's bull/bear probabilities
```
# Main Dashboard Screenshot
<img width="1469" height="739" alt="Screenshot 2026-06-12 at 11 05 36 AM" src="https://github.com/user-attachments/assets/cf251821-0479-437f-ba5e-b91e857d279d" />

*Not investment advice. Personal research project.*
