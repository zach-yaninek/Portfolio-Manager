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
      Robinhood-minimal aesthetic)

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,app]"
pytest

# fit model artifacts (full CV workflow lives in notebooks/)
python scripts/fit_models.py

# walk-forward parameter sweeps (CLI twin of notebooks/backtest.ipynb)
python scripts/backtest_sweeps.py

# one-time: register the venv as a Jupyter kernel for the notebooks
pip install -e ".[notebooks]"
python -m ipykernel install --user --name pfm --display-name "Python (portfolio-manager)"

# backend
uvicorn app.main:app --reload          # http://localhost:8000  (jobs on by default; PFM_SCHEDULER=0 disables)

# frontend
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
| 1 | `market_regime.ipynb` | `market_cjm.joblib` (+ chosen λ → `config/strategy.yaml`) | 2, 3, app |
| 2 | `asset_regimes.ipynb` | `{SYMBOL}_cjm.joblib` per asset | 3, app |
| 3 | `forecasters.ipynb` | `{SYMBOL}_gbt.joblib` per asset | app (GBT forecasts replace persistence) |
| 4 | `backtest.ipynb` | chosen cap/band/trigger → `config/strategy.yaml` | app |

Notes:
- If notebook 1 changes λ, re-run 2 and 3 (their models embed it) and delete
  `data/backtests/regime_paths.joblib` so notebook 4 refits its walk-forward paths.
- The app picks up new artifacts automatically (`/api/prices/refresh` or restart
  clears its cache); `fit_metadata.json` records provenance for the model-health view.
- The weekly job refits 1–2 with *frozen* hyperparameters; re-tuning is manual,
  in these notebooks, by design.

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
