"""Fit CJM artifacts with frozen hyperparameters (no CV — that's the notebooks).

Usage:
    python scripts/fit_models.py                # market + full universe
    python scripts/fit_models.py SPY QQQ NVDA   # market + listed symbols

Convenience for bootstrap/demo; the canonical fitting path is the notebooks,
and the weekly job keeps artifacts fresh thereafter.
"""

import sys
import warnings

from core.config import MODELS_DIR, PRICES_PATH, load_strategy_config, load_universe_seed
from core.data import daily_returns, load_close_prices, update_price_cache
from core.regimes import AssetRegimeModel

MIN_HISTORY_DAYS = 750


def main() -> None:
    warnings.filterwarnings("ignore")
    cfg = load_strategy_config()
    universe = load_universe_seed()
    requested = [s.upper() for s in sys.argv[1:]]
    assets = [a for a in universe if not requested or a["symbol"] in requested]

    symbols = sorted(
        {a["symbol"] for a in assets}
        | {a.get("proxy_symbol") for a in assets if a.get("proxy_symbol")}
        | {cfg.market_symbol, cfg.vix_symbol, cfg.risk_free_symbol}
    )
    update_price_cache(symbols, PRICES_PATH)
    rets = daily_returns(load_close_prices(PRICES_PATH))

    market = rets[cfg.market_symbol].dropna()
    AssetRegimeModel(jump_penalty=cfg.jump_penalty, halflives=cfg.feature_halflives) \
        .fit(market, cfg.train_start).save(MODELS_DIR / "market_cjm.joblib")
    print(f"market ({cfg.market_symbol}): fitted on {len(market)} obs")

    for asset in assets:
        sym = asset["symbol"]
        series = rets[asset.get("proxy_symbol", sym)].dropna()
        if len(series) < MIN_HISTORY_DAYS:
            print(f"{sym}: skipped ({len(series)} obs < {MIN_HISTORY_DAYS})")
            continue
        AssetRegimeModel(jump_penalty=cfg.jump_penalty, halflives=cfg.feature_halflives) \
            .fit(series, cfg.train_start).save(MODELS_DIR / f"{sym}_cjm.joblib")
        print(f"{sym}: fitted on {len(series)} obs")


if __name__ == "__main__":
    main()
