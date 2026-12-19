"""FastAPI backend + the built dashboard, in one process.

Run: ``pfm serve`` (or ``uvicorn app.main:app``) and open http://localhost:8000.
When ``frontend/dist`` exists (``pfm build``) the React app is served from
the same origin, so no separate ``npm run dev`` is needed; the Vite dev server
still works for frontend development (it proxies /api here).

The daily/weekly jobs and email alerts run by default; set PFM_SCHEDULER=0 to
disable them (e.g. dev servers that shouldn't surprise-fit or hit Yahoo).
"""

from __future__ import annotations

import io
import os
import threading
from contextlib import asynccontextmanager
from datetime import date
from urllib.parse import urlsplit

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import notify
from app.jobs import (
    UNKNOWN_CASH_VERSION,
    alert_cash_version,
    alert_late,
    alert_prefs,
    armed_alerts,
    armed_with,
    cash_set_after,
    catch_up,
    email_now,
    execution_deadline,
    held_back,
    held_for_cash,
    make_scheduler,
    open_holds,
    read_older_records,
    record_as_executed,
    recorded_legs,
    recorded_otherwise,
    recorded_since_computed,
    resolved_key,
    run_daily,
    run_weekly_refit,
    settling_keys,
    standing,
)
from app.services import Services
from app.state import load_state
from core import __version__
from core.calendar import next_trading_day
from core.config import MODELS_DIR, PROJECT_ROOT
from core.data import fetch_history
from core.portfolio import robinhood
from core.portfolio.ledger import CashReconciled, LedgerChanged

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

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
async def lifespan(app_: FastAPI):
    scheduler = None
    app_.state.scheduler = None
    if os.environ.get("PFM_SCHEDULER", "1") != "0":
        scheduler = make_scheduler(services)
        scheduler.start()
        app_.state.scheduler = scheduler
        # Cron fires are never replayed after the app was closed or the Mac
        # slept, so catch up at startup: refresh + alert for any completed
        # session not yet processed. Background thread so a slow Yahoo call
        # can't block readiness. Same PFM_SCHEDULER gate.
        threading.Thread(target=catch_up, args=(services,),
                         name="startup-catch-up", daemon=True).start()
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

# The service runs permanently in the background, reachable by any web page the
# user visits. Refuse (a) foreign Host headers — DNS-rebinding pages reading
# local data — and (b) state-changing requests from foreign origins (CSRF: a
# page firing POST /api/jobs/daily or /api/holdings/sync). CLI/curl requests
# carry no Origin and pass. PFM_ALLOWED_HOSTS widens (a) for LAN serving.
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"} | {
    h.strip() for h in os.environ.get("PFM_ALLOWED_HOSTS", "").split(",") if h.strip()}


@app.middleware("http")
async def local_only(request, call_next):
    host = urlsplit(f"//{request.headers.get('host', '')}").hostname
    if host and host not in LOCAL_HOSTS:
        return JSONResponse({"detail": f"host {host!r} not allowed"}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).hostname not in LOCAL_HOSTS:
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
    return await call_next(request)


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


class SettingsIn(BaseModel):
    cash: float | None = Field(default=None, ge=0)
    email_enabled: bool | None = None
    email_checkin: bool | None = None
    email_regime_changes: bool | None = None
    auto_record_fills: bool | None = None


class ExecutedTrade(BaseModel):
    symbol: str
    side: str = Field(pattern="^(buy|sell)$")
    quantity: float = Field(gt=0)
    price: float = Field(gt=0)


class ExecutedIn(BaseModel):
    trades: list[ExecutedTrade]
    executed_at: str | None = None
    adjust_cash: bool = True
    # the cash your brokerage shows now, the fills in it: set with them
    # instead of moving the cash by their net (a balance set once the
    # alert's trading day opened may already include them, so moving it is
    # refused then)
    cash: float | None = Field(default=None, ge=0)
    # the ledger version the form was filled against: a stale tab, a double
    # click or a retried request then can't book the same fills twice
    expected_version: int | None = None
    # ...and the cash revision (/api/signals/latest): a form older than a
    # cash edit, a sync or a hold settled elsewhere records nothing
    expected_cash_version: int | None = None
    # the alert whose orders these are: its trades are then settled (the
    # legs recorded were made, the rest weren't) — if nothing else changed
    # the ledger since the alert, moving no cash, or a record of them with
    # your brokerage's cash came after it (jobs._recorded)
    alert_session: str | None = None
    # ...and the cash revision its orders were computed at, as the page
    # loaded it (/api/signals/latest): for an alert the state no longer
    # holds (a newer one replaced it while the page was open)
    alert_cash_version: int | None = None


class ConfirmIn(BaseModel):
    hold_id: str      # the hold the page showed: a stale tab can't settle another
    # the cash your brokerage shows: fills entered on the Portfolio page or
    # imported moved none, so the ledger's may be out of date
    cash: float = Field(ge=0)
    # the ledger the page showed (/api/alerts/status): "nothing more to
    # record" is said of it, so a fill or cash change since settles nothing
    expected_version: int | None = None
    expected_cash: float | None = None


class SyncIn(BaseModel):
    holdings: dict[str, float]          # complete brokerage snapshot: symbol -> shares
    cash: float | None = Field(default=None, ge=0)


@app.get("/api/health")
def health():
    uni = services.universe()
    return {
        "version": __version__,
        "universe_size": int(len(uni)),
        "vintage_series": len([d for d in (MODELS_DIR / "vintages").glob("*") if d.is_dir()])
        if (MODELS_DIR / "vintages").exists() else 0,
        "fitted_forecasters": len(list(MODELS_DIR.glob("*_gbt.joblib"))),
        "models_ready": _models_ready(),
    }


def _models_ready() -> bool | None:
    """Health must answer whatever state the models are in (the app launcher
    and `pfm status` read it to decide whether the server is up)."""
    try:
        return services.models_ready()
    except Exception:  # noqa: BLE001 — health must answer whatever is broken
        return None


@app.get("/api/prices/status")
def prices_status():
    return services.prices_status()


@app.post("/api/prices/refresh")
def refresh_prices():
    services.refresh_prices()
    return services.prices_status()


# -------------------------------------------------------------- portfolio


@app.get("/api/portfolio")
def portfolio(cash: float | None = Query(None, ge=0)):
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
    if robinhood.looks_like_activity_csv(raw):
        # Robinhood's activity export is the record for the dates it covers:
        # app-recorded trades in that range (manual, suggested, auto, sync)
        # are replaced, so overlapping re-imports never double count
        try:
            trades, summary = robinhood.parse_activity(raw)
            if trades.empty:
                raise ValueError("no Buy/Sell rows found in the file")
            res = services.ledger.replace_trades(trades, summary["start"], summary["end"])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        services.invalidate()
        return {"format": "robinhood", "imported": res["added"], "replaced": res["replaced"],
                **summary}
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
def risk(cash: float | None = Query(None, ge=0)):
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
def suggestions(cash: float | None = Query(None, ge=0)):
    return services.suggestions(cash)


_CASH_SET_AFTER = ("nothing was recorded: your cash was set after this alert's trading day "
                   "opened, so it may already include these fills: record them with the cash "
                   "your brokerage shows now, or as shares only (your cash as it is)")
# ...or may have been: an earlier version of the app set it and noted no time
# (Ledger.cash_set_at) — after the alert's revision, or with none kept for the
# alert (jobs.alert_cash_version: an earlier version saved it, or the state no
# longer holds it and the page didn't say)
_CASH_MAYBE_SET_AFTER = ("nothing was recorded: your cash may have been set after this alert's "
                         "trading day opened — an earlier version of the app set it, and "
                         "didn't note when — so it may already include these fills: record "
                         "them with the cash your brokerage shows now, or as shares only "
                         "(your cash as it is)")


@app.post("/api/trades/executed")
def record_executed(body: ExecutedIn):
    """Record fills of suggested trades in one go (sells first so FIFO and the
    open-position check see the right state) and move cash accordingly — or
    set it to the cash your brokerage shows now (``cash``), the fills in it:
    a balance set once the alert's trading day opened (a cash edit, a hold
    settled, a sync with cash) may already include them, so it isn't moved
    by their net then."""
    if body.cash is not None and not body.adjust_cash:
        raise HTTPException(422, "nothing was recorded: record the fills with the cash your "
                                 "brokerage shows, or as shares only, not both")
    when = body.executed_at or str(pd.Timestamp.now(tz="America/New_York").date())
    ordered = sorted(body.trades, key=lambda t: t.side != "sell")
    delta = (sum(t.quantity * t.price * (1 if t.side == "sell" else -1) for t in ordered)
             if body.adjust_cash and body.cash is None else None)
    # the cash revision the alert's orders were computed at: your cash set
    # after it, once they could be made, may already include them — as the
    # state keeps it, else as the page loaded it (a newer alert replaced it)
    alert_cash = (alert_cash_version(load_state(), body.alert_session)
                  if body.alert_session else None)
    if alert_cash == UNKNOWN_CASH_VERSION and body.alert_cash_version is not None:
        alert_cash = body.alert_cash_version
    try:  # all or nothing, cash moved (and the alert marked) in the same transaction
        ids = record_as_executed(
            services.ledger, [(t.symbol, t.side, t.quantity, t.price, when) for t in ordered],
            alert=body.alert_session, cash_delta=delta, cash=body.cash,
            expected_version=body.expected_version,
            expected_cash_version=body.expected_cash_version, alert_cash_version=alert_cash)
    except CashReconciled as exc:     # (set after the open, or no time noted for it)
        raise HTTPException(409, _CASH_SET_AFTER if exc.set_at is not None
                            else _CASH_MAYBE_SET_AFTER) from exc
    except LedgerChanged as exc:      # cash too (CashChanged): it moved as this ran
        raise HTTPException(409, f"nothing was recorded: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(422, f"nothing was recorded: {exc}") from exc
    finally:
        services.invalidate()
    # cash never goes below $0: what buys cost beyond it is owed until a sale
    # recorded with its cash pays it, or you set your cash (the page says so);
    # within the alert's rounding it isn't owed, but kept for the alert's next
    # record (Ledger.carried_shortfall)
    return {"recorded": len(ids), "cash": services.cash(),
            "cash_owed": services.ledger.cash_owed}


@app.post("/api/holdings/sync")
def sync_holdings(body: SyncIn):
    """Make the ledger match a brokerage snapshot (e.g. the Robinhood app):
    records buy/sell adjustments at the latest close and sets cash, in one
    transaction (a fill recorded meanwhile can't be overwritten)."""
    today = str(pd.Timestamp.now(tz="America/New_York").date())
    prices = services.latest_prices()
    wanted = {s.upper() for s in body.holdings}
    missing = sorted(s for s in wanted if pd.isna(prices.get(s)))
    if missing:  # new symbols: pull their prices first
        services.refresh_prices(extra=missing)
        prices = services.latest_prices()
    try:
        made = services.ledger.sync_positions(
            body.holdings, {k: float(v) for k, v in prices.dropna().items()}, today,
            cash=body.cash)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    services.invalidate()
    return {"adjustments": made, "cash": services.cash()}


# ------------------------------------------------------- settings & alerts


def _settings() -> dict:
    prefs = alert_prefs(services)
    return {"cash": services.cash(), "cash_owed": services.ledger.cash_owed, **prefs,
            # an explicit 0 is a value; only a never-set cash invites the
            # browser's one-time migration of its old local value
            "cash_set": services.ledger.get_setting("cash") is not None,
            "auto_record_fills": services.ledger.get_setting("auto_record_fills", "0") == "1"}


@app.get("/api/settings")
def get_settings():
    return _settings()


@app.put("/api/settings")
def put_settings(body: SettingsIn):
    if body.cash is not None:
        services.ledger.set_cash(body.cash)        # an edit: last writer wins
    for key in ("email_enabled", "email_checkin", "email_regime_changes", "auto_record_fills"):
        value = getattr(body, key)
        if value is not None:
            services.ledger.set_setting(key, "1" if value else "0")
    services.invalidate()
    return _settings()


def _next_runs() -> dict:
    scheduler = getattr(app.state, "scheduler", None)
    if scheduler is None:
        return {}
    return {job.id: (job.next_run_time.isoformat(timespec="minutes")
                     if job.next_run_time else None)
            for job in scheduler.get_jobs()}


@app.get("/api/alerts/status")
def alerts_status():
    # the version first: a fill recorded after this read makes the version
    # this response hands "Nothing more to record" stale (409)
    version = services.ledger.trades_version()
    state = load_state()
    report = state.get("last_report") or {}
    # as it stands now, not as the last run left it: a hold settled since is
    # gone, with its queued email, and a wait for auto-record that nothing
    # waits for any more is no error
    now = standing(services, state)
    holds = now["holds"]
    return {
        "email": notify.config_summary(),
        "prefs": alert_prefs(services),
        "scheduler_running": getattr(app.state, "scheduler", None) is not None,
        "next_runs": _next_runs(),
        "last_processed_session": state.get("last_processed_session"),
        "last_email": state.get("last_email"),
        "pending_email": bool(now["pending_email"]),
        # ...and what the email in the retry queue is: retrying, or withdrawn
        # (withdrawn_since_close: one older code queued; unfunded: its buys)
        # or expired (the next run drops it unsent)
        "queued_email": now["queued_email"],
        "last_error": now["last_error"],
        "last_refit_at": state.get("last_refit_at"),
        "auto_record_fills": services.ledger.get_setting("auto_record_fills", "0") == "1",
        "last_auto_record": state.get("last_auto_record"),
        # an alert's trades are unknown: no new orders until you settle it
        "needs_reconciliation": {"holds": holds} if holds else None,
        # what the next run will find holds new orders back (pfm daily --show)
        "held_back": now["held_back"],
        "cash": services.cash(),        # shown beside the cash a hold is settled with
        "ledger_version": version,      # ...and, with it, what settling it is said of
        # every batch the latest auto-record pass settled or kept waiting
        # (not one waiting for fills recorded or synced since)
        "auto_record_log": now["auto_record_log"],
        "last_report": {k: report.get(k) for k in
                        ("session", "kind", "action", "market", "generated_at")}
        if report else None,
    }


_SETTLED_ALREADY = ("that alert's trades are already settled, or it isn't the one on hold: "
                    "reload the page")


@app.post("/api/holdings/confirm")
def confirm_holdings(body: ConfirmIn):
    """Nothing more to record for the alert this hold is for: the ledger
    already shows what you did (you didn't make its trades, or you entered
    the ones you made), and your cash is what your brokerage shows — set in
    the same transaction — so orders may be sized from both again.

    One conditional transaction: that the hold is still open, and the trades
    and cash it is settled against, are checked again inside the write
    (Ledger.set_cash) — the ones the page showed, else the ones read here
    before the hold was checked. A confirmation, sync, fill or cash edit
    landing meanwhile settles nothing (409) rather than being overwritten."""
    version, cash = services.ledger.trades_version(), services.cash()
    watched = {key: services.ledger.get_setting(key) for key in settling_keys(body.hold_id)}
    if body.hold_id not in {h["id"] for h in open_holds(services, load_state())}:
        raise HTTPException(409, _SETTLED_ALREADY)
    try:
        services.ledger.set_cash(
            body.cash, settings={resolved_key(body.hold_id): "nothing more to record"},
            expected_version=version if body.expected_version is None else body.expected_version,
            expected_cash=cash if body.expected_cash is None else body.expected_cash,
            expected_settings=watched)
    except LedgerChanged as exc:      # cash too (CashChanged)
        if body.hold_id not in {h["id"] for h in open_holds(services, load_state())}:
            raise HTTPException(409, _SETTLED_ALREADY) from exc
        raise HTTPException(409, "nothing was settled: trades or cash changed since the page "
                                 "showed them (another tab, a sync or the scheduled job): "
                                 "reload the page, check that the ledger shows what you did, "
                                 "and settle it again") from exc
    finally:
        services.invalidate()
    return {"confirmed": body.hold_id, "cash": services.cash()}


@app.post("/api/alerts/test")
def alerts_test():
    if not notify.configured():
        raise HTTPException(409, "email alerts are not configured — run `pfm email setup`")
    try:
        notify.send_email("[PFM] Test alert",
                          "Email alerts from your portfolio manager are working.")
    except Exception as exc:
        raise HTTPException(502, f"send failed: {exc}") from exc
    return {"sent": True, **notify.config_summary()}


@app.get("/api/signals/latest")
def latest_signal():
    """The saved signal — what the alert said — plus whether fills have been
    recorded since (any trade entered after the signal was computed, or dated
    after its session) or a brokerage sync after the session its orders were
    for closed shows what was traded, and whether its email went out (or is
    queued; a trade alert queued whose orders you acted on since is
    withdrawn, one whose buys the cash no longer covers unfunded, one past
    their deadline expired: the next run drops it, jobs.email_now — or
    withdrawn or unfunded before its first send, jobs._deliver)."""
    # the version first: a fill recorded after this read makes the version this
    # response hands the form stale (409), whatever the status below says —
    # and the cash revision likewise (a cash edit, a sync or a hold settled)
    current = services.ledger.trades_version()
    cash_version = services.ledger.cash_version()
    ledger_cash = services.cash()
    # what older code saved, as the next run will read it (the first run after
    # the upgrade judges it once, and keeps that): read so before it
    state = read_older_records(load_state())
    report = state.get("last_report")
    if not report:
        return report
    meta = state.get("last_report_meta") or {
        "ledger_version": state.get("last_report_ledger_version")}  # older state files
    report = {**report, "email": email_now(services, state, "last_report_meta"),
              "recorded": _recorded_since(state, report["session"], meta.get("ledger_version"),
                                          current, report.get("trades"))}
    alert = state.get("last_alert")
    armed = armed_alerts(state)
    auto_on = services.ledger.get_setting("auto_record_fills", "0") == "1"
    if alert:  # the last emailed orders, until recorded or replaced by a newer alert
        session = alert["report"]["session"]
        # ...not auto-record's to book once the next run will hold instead
        # (held_back: the Execution page says so beside them)
        held = held_back(services, state) if auto_on and session in armed else None
        if (held or {}).get("status") == "would_hold" and held["alert_session"] == session:
            armed.discard(session)
        # a complete brokerage snapshot synced after the session its orders were
        # for closed shows what was traded: the run stands down for them, and
        # they aren't offered to record (nothing looks recorded if it adjusted
        # nothing: you didn't trade)
        synced = services.ledger.holdings_synced_at()
        synced_after = synced is not None and synced >= execution_deadline(session)
        alert_cash = alert_cash_version(state, session)   # the cash revision it was computed at
        # never on the page in their window (built, or put there by a
        # recompute, after it — or the run held up past it before its email
        # could go): too late to place, email or not
        late = alert_late(alert)
        # auto-record will book these at that session's closes (armed with
        # these orders: older code could arm others — and the run drops a
        # batch it armed with orders that came too late) — unless your cash
        # was set once they could be made (held_for_cash)
        auto_record = bool(auto_on and session in armed and not synced_after
                           and armed_with(state, session, alert["report"]["trades"]))
        for_cash = held_for_cash(services.ledger, session, alert_cash)
        report["alert"] = {**alert["report"], "email": email_now(services, state, "last_alert"),
                           "recorded": _recorded_since(state, session,
                                                       alert.get("ledger_version"), current,
                                                       alert["report"]["trades"]),
                           # the session its orders were for: the fills' date
                           "execution_date": next_trading_day(
                               date.fromisoformat(session)).isoformat(),
                           "auto_record": auto_record and not for_cash,
                           # ...or holds them instead: your cash set once they
                           # could be made may already include them (the run
                           # holds new orders until they're settled)
                           "auto_record_held": auto_record and for_cash,
                           # the cash revision they were computed at: the page
                           # sends it back with their fills (record_executed)
                           "cash_version": alert_cash,
                           "synced_after": synced_after,
                           "late": late,
                           # your brokerage's cash set since it was computed,
                           # once its fills could be made, may already include
                           # them: they're recorded with the cash it shows now,
                           # or as shares only — as when an earlier version set
                           # it and noted no time: it may have been
                           # (cash_set_unknown)
                           "cash_set_after": cash_set_after(services.ledger, session,
                                                            alert_cash),
                           "cash_set_unknown": services.ledger.cash_set_at() is None,
                           # its orders recorded as executed so far (the page
                           # marks them done): those recorded after it was
                           # computed — a recompute's are another set
                           "executed": recorded_legs(services.ledger, session,
                                                     alert.get("ledger_version"))}
        # fills recorded since, other than its orders marked executed here
        # (the Portfolio page, an import, a sync, auto-record): the page
        # won't mark an order on one click then, since it may be one of them
        report["alert"]["recorded_otherwise"] = (
            recorded_otherwise(services.ledger, session, alert.get("ledger_version"), current)
            if alert.get("ledger_version") is not None else report["alert"]["recorded"])
    # what a fill form is filled against (Record as executed sends them back),
    # and the cash it shows beside them
    report["ledger_version"] = current
    report["cash_version"] = cash_version
    report["ledger_cash"] = ledger_cash
    return report


def _recorded_since(state: dict, session: str, version: int | None, current: int,
                    trades) -> bool:
    """Anything recorded since the signal was computed (its ledger version
    says; a sync dated today is a day after the session of an alert it
    released). A signal saved before versions: any trade dated after its
    session (auto-record's bookings included), or recorded since its orders
    were computed, as auto-record's run reads it (recorded_since_computed:
    the page mustn't say auto-record books orders the run holds)."""
    if version is not None:
        return current != version
    return bool(services.ledger.has_trades_after(session)) or recorded_since_computed(
        services, state, session, trades or [])


@app.post("/api/jobs/daily")
def job_daily(force: bool = False, send: bool = True):
    return run_daily(services, force=force, send=send)


@app.post("/api/jobs/refit")
def job_refit():
    return run_weekly_refit(services, force=True)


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
    # fit its walk-forward vintages in the background (tens of seconds); it
    # stays provisional — out of the optimizer — until the refit job promotes it
    threading.Thread(target=services.ensure_vintages, kwargs={"symbols": [sym], "n_jobs": 1},
                     name=f"vintages-{sym}", daemon=True).start()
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


# ---------------------------------------------------------------- frontend
# Mounted last so every /api route above takes precedence.

if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:
    @app.get("/", response_class=HTMLResponse)
    def frontend_missing():
        return ("<h3>Dashboard not built yet</h3><p>Run <code>pfm build</code> "
                "(needs Node.js), then reload. The API is up: "
                "<a href='/docs'>/docs</a>.</p>")
