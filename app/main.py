"""FastAPI backend. Run: uvicorn app.main:app --reload

The daily/weekly jobs run by default; set PFM_SCHEDULER=0 to disable them
(e.g. dev servers that shouldn't surprise-fit or hit Yahoo).
"""

from __future__ import annotations

import io
import os
import threading
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from core import __version__
from core.config import MODELS_DIR
from core.data import fetch_history
from core.regimes import AssetRegimeModel

from app.jobs import make_scheduler
from app.services import Services

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

# Daily-reset / leveraged products: poison for multi-day holds (DESIGN.md 3.1)
LEVERAGED_BLOCKLIST = {
    "TQQQ", "SQQQ", "QLD", "PSQ3", "SPXL", "SPXU", "SPXS", "UPRO", "SDS", "SSO",
    "UDOW", "SDOW", "TNA", "TZA", "URTY", "SRTY", "TMF", "TMV", "UVXY", "SVXY",
    "VIXY", "VXX", "SOXL", "SOXS", "LABU", "LABD", "FAS", "FAZ", "NUGT", "DUST",
}
MIN_HISTORY_DAYS = 750

services = Services()


@asynccontextmanager
async def lifespan(_: FastAPI):
    scheduler = None
    if os.environ.get("PFM_SCHEDULER", "1") != "0":
        scheduler = make_scheduler(services)
        scheduler.start()
        # The scheduler only fires while the app is running; a missed daily run
        # (4:35pm ET) is never replayed. Pull fresh data on startup when the
        # cache is behind, in the background so a slow Yahoo call can't block
        # readiness. Same PFM_SCHEDULER gate: dev servers shouldn't hit Yahoo.
        threading.Thread(target=services.refresh_if_stale,
                         name="startup-refresh", daemon=True).start()
    yield
    if scheduler:
        scheduler.shutdown(wait=False)


app = FastAPI(title="Regime-Aware Portfolio Manager", version=__version__,
              lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TradeIn(BaseModel):
    symbol: str
    side: str = Field(pattern="^(buy|sell)$")
    quantity: float = Field(gt=0)
    price: float = Field(ge=0)
    executed_at: str


class AssetIn(BaseModel):
    symbol: str
    category: str = "stock"
    proxy_symbol: str | None = None


class StatusIn(BaseModel):
    status: str = Field(pattern="^(active|provisional|retired|insufficient-history)$")


@app.get("/api/health")
def health():
    uni = services.universe()
    return {
        "version": __version__,
        "universe_size": int(len(uni)),
        "fitted_cjms": len(list(MODELS_DIR.glob("*_cjm.joblib"))),
        "fitted_forecasters": len(list(MODELS_DIR.glob("*_gbt.joblib"))),
        "market_model": (MODELS_DIR / "market_cjm.joblib").exists(),
    }


@app.get("/api/prices/status")
def prices_status():
    return services.prices_status()


@app.post("/api/prices/refresh")
def refresh_prices():
    services.refresh_prices()
    return services.prices_status()


# -------------------------------------------------------------- portfolio


@app.get("/api/portfolio")
def portfolio(cash: float = 0.0):
    return services.portfolio_summary(cash)


@app.post("/api/trades")
def record_trade(trade: TradeIn):
    try:
        trade_id = services.ledger.record_trade(
            trade.symbol, trade.side, trade.quantity, trade.price,
            trade.executed_at, source="manual")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"trade_id": trade_id}


@app.post("/api/trades/import")
async def import_trades(file: UploadFile):
    raw = await file.read()
    try:
        frame = (pd.read_csv(io.BytesIO(raw)) if (file.filename or "").endswith(".csv")
                 else pd.read_excel(io.BytesIO(raw)))
        count = services.ledger.import_trades(frame, source="import")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"imported": count}


# --------------------------------------------------------------- analytics


@app.get("/api/regimes")
def regimes():
    return {"market": services.market_regime(), "assets": services.asset_regimes()}


@app.get("/api/optimal")
def optimal():
    result = services.optimal()
    if result is None:
        raise HTTPException(409, "no fitted models — run the notebooks or weekly refit")
    return result


@app.get("/api/risk")
def risk(cash: float = 0.0):
    result = services.risk(cash)
    if result is None:
        raise HTTPException(409, "no fitted models — run the notebooks or weekly refit")
    return result


@app.get("/api/download/weights.xlsx")
def download_weights():
    result = services.optimal()
    if result is None:
        raise HTTPException(409, "no fitted models")
    frame = pd.Series(result["weights"], name="weight").rename_axis("symbol").reset_index()
    buf = io.BytesIO()
    frame.to_excel(buf, index=False, sheet_name="optimal_weights")
    return Response(buf.getvalue(), media_type=XLSX, headers={
        "Content-Disposition": f"attachment; filename=optimal_weights_{result['as_of']}.xlsx"})


@app.get("/api/download/covariance.xlsx")
def download_covariance():
    est = services.estimates()
    if est is None:
        raise HTTPException(409, "no fitted models")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as writer:
        est["sigma"].to_excel(writer, sheet_name="covariance_daily")
        for regime, cov in est["regime_cov"].items():
            cov.to_excel(writer, sheet_name=f"covariance_{regime}")
    return Response(buf.getvalue(), media_type=XLSX, headers={
        "Content-Disposition": "attachment; filename=regime_covariance.xlsx"})


# --------------------------------------------------------------- execution


@app.get("/api/suggestions")
def suggestions(cash: float = 0.0):
    return services.suggestions(cash)


@app.get("/api/tactic")
def tactic(spread_bps: float, urgent: bool = False, vol_spike: bool = False):
    return services.tactic(spread_bps, urgent, vol_spike)


# ---------------------------------------------------------------- universe


@app.get("/api/universe")
def universe():
    return services.universe().to_dict(orient="records")


@app.post("/api/universe")
def add_asset(asset: AssetIn):
    sym = asset.symbol.upper()
    if sym in LEVERAGED_BLOCKLIST:
        raise HTTPException(422, f"{sym} is a leveraged/daily-reset product — "
                                 "decay makes it unsuitable for multi-day holds")
    if sym in set(services.universe()["symbol"]):
        raise HTTPException(409, f"{sym} is already in the universe")

    fit_symbol = asset.proxy_symbol or sym
    history = fetch_history([fit_symbol])
    if history.empty:
        raise HTTPException(422, f"no price data found for {fit_symbol}")
    n_obs = len(history)
    if n_obs < MIN_HISTORY_DAYS:
        services.ledger.add_asset(sym, asset.category, asset.proxy_symbol,
                                  status="insufficient-history",
                                  notes=f"only {n_obs} daily observations")
        return {"symbol": sym, "status": "insufficient-history", "observations": n_obs}

    services.ledger.add_asset(sym, asset.category, asset.proxy_symbol,
                              status="provisional")
    services.refresh_prices()
    series = services._asset_series(sym)
    AssetRegimeModel(jump_penalty=services.cfg.jump_penalty,
                     halflives=services.cfg.feature_halflives) \
        .fit(series).save(MODELS_DIR / f"{sym}_cjm.joblib")
    warn = "under 10y of history — bear-regime estimates will be noisy" \
        if n_obs < 10 * 252 else None
    return {"symbol": sym, "status": "provisional", "observations": n_obs,
            "warning": warn}


@app.post("/api/universe/{symbol}/status")
def set_status(symbol: str, body: StatusIn):
    try:
        services.ledger.set_asset_status(symbol.upper(), body.status)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    services.invalidate()
    return {"symbol": symbol.upper(), "status": body.status}
