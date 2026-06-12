"""Strategy configuration and project paths.

Single source of truth for tunable parameters; values load from
``config/strategy.yaml`` with the dataclass defaults as fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
PRICES_PATH = DATA_DIR / "prices.parquet"
LEDGER_PATH = DATA_DIR / "ledger.sqlite"


@dataclass(frozen=True)
class StrategyConfig:
    market_symbol: str = "^GSPC"
    vix_symbol: str = "^VIX"
    risk_free_symbol: str = "^IRX"

    n_regimes: int = 2
    jump_penalty: float = 50.0
    feature_halflives: tuple[int, ...] = (5, 21, 63)

    ewma_halflife_days: int = 252
    mean_shrinkage: float = 0.25
    corr_shrinkage: float = 0.10

    max_weight: float = 0.20
    no_trade_band: float = 0.01
    cash_symbol: str = "BIL"

    regime_trigger_threshold: float = 0.7
    regime_trigger_consecutive_closes: int = 2

    pdt_day_trade_budget: int = 3
    pdt_window_business_days: int = 5

    forecast_horizon_days: int = 5


def load_strategy_config(path: Path | None = None) -> StrategyConfig:
    path = path or CONFIG_DIR / "strategy.yaml"
    if not path.exists():
        return StrategyConfig()
    raw = yaml.safe_load(path.read_text()) or {}
    known = {f.name for f in fields(StrategyConfig)}
    kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in known}
    return StrategyConfig(**kwargs)


def load_universe_seed(path: Path | None = None) -> list[dict]:
    """Seed asset list: dicts with symbol, category, optional proxy_symbol."""
    path = path or CONFIG_DIR / "universe_seed.yaml"
    raw = yaml.safe_load(path.read_text()) or {}
    return raw.get("assets", [])
