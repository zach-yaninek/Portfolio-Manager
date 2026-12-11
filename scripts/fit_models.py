"""Fit the walk-forward model vintages the app and the backtests share.

Usage:
    python scripts/fit_models.py                # market + full universe
    python scripts/fit_models.py SPY QQQ NVDA   # market + listed symbols

One jump model per year boundary, fit on data before it with the frozen
hyperparameters in config/strategy.yaml (data/models/vintages/<SYMBOL>/).
The app's refit job does the same automatically; this is for bootstrap.
Hyperparameter CV stays in the notebooks.
"""

import sys
import warnings

from app.services import Services


def main() -> None:
    warnings.filterwarnings("ignore")
    services = Services()
    requested = [s.upper() for s in sys.argv[1:]] or None
    services.refresh_prices(extra=requested)
    for name, ok in services.ensure_vintages(requested).items():
        print(f"{name}: {'vintages ready' if ok else 'skipped (under 3 years of history)'}")


if __name__ == "__main__":
    main()
