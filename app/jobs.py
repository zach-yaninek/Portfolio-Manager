"""Scheduled jobs (DESIGN.md section 5 cadence table).

Daily after close: refresh prices, invalidate caches — regime *inference*
updates lazily on the next request. Weekend: refit jump models with frozen
hyperparameters and promote provisional assets that now have a model.
Hyperparameter re-tuning stays in the notebooks, by design.

On by default; set PFM_SCHEDULER=0 to disable (e.g. dev servers that should
never surprise-fit or hit Yahoo).
"""

from __future__ import annotations

import logging

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from core.config import MODELS_DIR
from core.regimes import AssetRegimeModel

from app.services import Services

log = logging.getLogger("pfm.jobs")
MIN_HISTORY_DAYS = 750


def daily_inference(services: Services) -> None:
    log.info("daily job: refreshing prices")
    services.refresh_prices()
    regime = services.market_regime()
    if regime:
        log.info("market regime %s %s", regime["regime"], regime["probabilities"])


def weekly_refit(services: Services) -> None:
    log.info("weekly job: refitting jump models (frozen hyperparameters)")
    services.refresh_prices()
    cfg = services.cfg

    market_ret = services.returns()[cfg.market_symbol].dropna()
    AssetRegimeModel(jump_penalty=cfg.jump_penalty, halflives=cfg.feature_halflives) \
        .fit(market_ret).save(MODELS_DIR / "market_cjm.joblib")

    for _, asset in services.universe().iterrows():
        if asset["status"] == "retired":
            continue
        sym = asset["symbol"]
        series = services._asset_series(sym)
        if len(series) < MIN_HISTORY_DAYS:
            services.ledger.set_asset_status(sym, "insufficient-history")
            continue
        AssetRegimeModel(jump_penalty=cfg.jump_penalty, halflives=cfg.feature_halflives) \
            .fit(series).save(MODELS_DIR / f"{sym}_cjm.joblib")
        if asset["status"] in ("provisional", "insufficient-history"):
            services.ledger.set_asset_status(sym, "active")
        log.info("refit %s", sym)
    services.invalidate()


def make_scheduler(services: Services) -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone="America/New_York")
    scheduler.add_job(daily_inference, CronTrigger(day_of_week="mon-fri", hour=16, minute=35),
                      args=[services], id="daily_inference")
    scheduler.add_job(weekly_refit, CronTrigger(day_of_week="sat", hour=8),
                      args=[services], id="weekly_refit")
    return scheduler
