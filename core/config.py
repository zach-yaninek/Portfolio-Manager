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
    # first date of the jump models' fitting window, live and in backtests;
    # None = each series' full history. Results are sensitive to it (DESIGN.md 12.6)
    train_start: str | None = None

    ewma_halflife_days: int = 252
    mean_halflife_days: int | None = None  # None -> ewma_halflife_days
    mean_shrinkage: float = 0.25
    corr_shrinkage: float = 0.10
    regime_lag_days: int = 0       # 1 = predictive conditioning (see moments.py)

    objective: str = "max_sharpe"  # max_sharpe (tangency) | target_vol (frontier point)
    # the max-Sharpe optimizer's hurdle, a year: the fixed rate every backtest
    # used (DESIGN.md 12.9). None = the T-bill yield (risk_free_symbol), the
    # live hurdle before 2026-12. Displayed Sharpe ratios use the T-bill either way.
    hurdle_rate_annual: float | None = 0.025
    target_vol_annual: float = 0.12  # risk budget when objective == target_vol
    market_blend: float = 0.0      # static beta sleeve mixed into target weights
    market_blend_symbol: str = "SPY"
    max_weight: float = 0.30
    no_trade_band: float = 0.02
    trade_rule: str = "band"       # band | smart | smart_band (Li-Mulvey-Fabozzi 2026)
    assumed_cost_bps: float = 5.0  # transaction-cost rate the smart rule charges
    min_trade_dollars: float = 10.0  # live only: drop dust orders below this size
    # universe categories the optimizer ignores (still shown in analytics);
    # held positions in them form an "outside the strategy" sleeve, never auto-sold
    exclude_categories: tuple[str, ...] = ()
    # categories the strategy models but never holds: they stay in the estimates
    # (regimes, moments, correlations) and get zero target weight, so a held
    # position is sold by the strategy (unlike exclude_categories)
    never_hold_categories: tuple[str, ...] = ()
    cash_symbol: str = "BIL"
    forecast_source: str = "persistence"  # persistence | gbt (GBT: walk-forward unvalidated)

    regime_trigger_threshold: float = 0.7
    regime_trigger_consecutive_closes: int = 2
    regime_trigger_enabled: bool = True

    # decision cadence shared by the backtest and the live alert job
    rebalance_frequency: str = "weekly"  # weekly | monthly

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


def never_hold_symbols(cfg: StrategyConfig, universe: list[dict]) -> list[str]:
    """The universe's symbols in ``cfg.never_hold_categories``, in universe
    order: what the optimizer gives zero weight, live and in backtests."""
    return [a["symbol"] for a in universe if a.get("category") in cfg.never_hold_categories]
