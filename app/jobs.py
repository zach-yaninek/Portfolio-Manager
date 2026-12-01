"""Scheduled jobs (DESIGN.md section 5 cadence table) and email alerts.

Daily after close: refresh prices, build the signal report, email it when it's
actionable (or a period check-in), snapshot portfolio value. Weekend: refit
jump models with frozen hyperparameters and promote provisional assets.
Hyperparameter re-tuning stays in the notebooks, by design.

Unattended-operation rules:

- **Idempotent.** ``run_daily`` processes each session at most once
  (data/state.json); the in-process cron, the catch-up tick, app startup and
  ``pfm daily`` can all call it safely, serialized by a file lock.
- **Sleep-proof.** A laptop asleep at 16:35 ET misses the cron fire, so a
  catch-up job runs every 20 minutes (and once at startup): if a completed
  session hasn't been processed, it is processed now — an alert missed at
  night arrives when the lid opens in the morning.
- **Loud failures, quiet retries.** A failed run records ``last_error`` and
  emails at most once a day; an email that fails to send is kept and retried.

On by default; set PFM_SCHEDULER=0 to disable (e.g. dev servers that should
never surprise-fit or hit Yahoo).
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from app import notify
from app.services import Services
from app.signals import build_report, render_email, should_email
from app.state import job_lock, load_state, save_state
from core.calendar import ET, latest_completed_session, next_trading_day
from core.config import MODELS_DIR
from core.regimes import AssetRegimeModel

log = logging.getLogger("pfm.jobs")
MIN_HISTORY_DAYS = 750
RETRY_MINUTES = 60          # back-off while an expected session's bar is missing
ERROR_EMAIL_INTERVAL = timedelta(hours=20)
CATCH_UP_MINUTES = 20
PENDING_EMAIL_MAX_AGE = timedelta(days=2)


def _now(now: datetime | None = None) -> datetime:
    now = now or datetime.now(ET)
    return now.replace(tzinfo=ET) if now.tzinfo is None else now.astimezone(ET)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def alert_prefs(services: Services) -> dict:
    get = services.ledger.get_setting
    keys = ("email_enabled", "email_checkin", "email_regime_changes")
    return {key: get(key, "1") == "1" for key in keys}


def _send_or_queue(state: dict, subject: str, text: str, html: str | None,
                   now: datetime, kind: str, session: str | None = None) -> str | None:
    """Send now; on SMTP failure keep the message for the catch-up to retry.
    Returns the subject when sent. Unconfigured email is not an error."""
    if not notify.configured():
        return None
    try:
        notify.send_email(subject, text, html)
    except Exception as exc:  # network/SMTP trouble: retry later
        log.warning("alert email failed, will retry: %s", exc)
        state["pending_email"] = {"subject": subject, "text": text, "html": html,
                                  "kind": kind, "session": session,
                                  "queued_at": _iso(now), "error": str(exc)}
        return None
    state["last_email"] = {"at": _iso(now), "subject": subject, "kind": kind,
                           "session": session}
    state.pop("pending_email", None)
    return subject


def _flush_pending_email(state: dict, now: datetime) -> None:
    pending = state.get("pending_email")
    if not pending:
        return
    if now - datetime.fromisoformat(pending["queued_at"]) > PENDING_EMAIL_MAX_AGE:
        log.warning("dropping stale pending email: %s", pending["subject"])
        state.pop("pending_email")
        return
    _send_or_queue(state, pending["subject"], pending["text"], pending.get("html"), now,
                   pending.get("kind", "alert"), pending.get("session"))


def _record_failure(state: dict, what: str, exc: Exception, now: datetime,
                    send: bool) -> None:
    state["last_error"] = {"at": _iso(now), "what": what, "error": f"{type(exc).__name__}: {exc}"}
    last = state.get("last_error_email_at")
    if send and (last is None or now - datetime.fromisoformat(last) > ERROR_EMAIL_INTERVAL):
        text = (f"The portfolio manager's {what} failed at {_iso(now)}:\n\n"
                f"{type(exc).__name__}: {exc}\n\n"
                "It will keep retrying automatically. Logs: data/logs/. "
                "Run `pfm status` for details.")
        if _send_or_queue(state, f"[PFM] Problem: {what} failed", text, None, now, "error"):
            state["last_error_email_at"] = _iso(now)


def _snapshot(services: Services, session: str) -> None:
    try:
        summary = services.portfolio_summary()
        if summary["total_value"] > 0:
            services.ledger.record_snapshot(session, float(summary["total_value"]),
                                            float(summary["cash"]))
    except Exception:  # a snapshot must never break alerting
        log.exception("snapshot failed")


def auto_record_enabled(services: Services) -> bool:
    return services.ledger.get_setting("auto_record_fills", "0") == "1"


def _auto_record_fills(services: Services, state: dict, session: str) -> dict | None:
    """Opt-in: book the last alert's trades as filled at the next session's close.

    For a user who executes nearly every alert, this keeps the ledger current
    with zero effort. It stands down if anything was recorded after the alert
    (Record as executed, an import, a manual trade), and Robinhood imports
    later replace these provisional 'auto' rows with the real fills.
    """
    pending = state.get("pending_fills")
    if not pending or session <= pending["alert_session"]:
        return None
    state.pop("pending_fills")  # consumed either way: never book a stale alert later
    if not auto_record_enabled(services):
        return None
    alert = pending["alert_session"]
    if services.ledger.has_trades_after(alert):
        state["last_auto_record"] = {"alert_session": alert, "count": 0,
                                     "skipped": "fills were recorded by hand"}
        return state["last_auto_record"]
    fill_day = next_trading_day(date.fromisoformat(alert)).isoformat()
    closes = services.close_prices().loc[: pd.Timestamp(fill_day)]
    if closes.empty:
        return None
    px = closes.iloc[-1]
    held = services.ledger.positions().set_index("symbol")["quantity"]
    cash = services.cash()
    booked = 0
    for t in sorted(pending["trades"], key=lambda t: t["side"] != "sell"):
        price = float(px.get(t["symbol"], float("nan")))
        if not price > 0:
            continue
        qty = abs(t["dollars"]) / price
        if t["side"] == "sell":
            have = float(held.get(t["symbol"], 0.0))
            qty = have if t["target_weight"] <= 1e-9 else min(qty, have)  # exits: all of it
        if qty <= 1e-9:
            continue
        try:
            services.ledger.record_trade(t["symbol"], t["side"], qty, price, fill_day, "auto")
        except ValueError:
            continue
        cash += qty * price * (1 if t["side"] == "sell" else -1)
        booked += 1
    services.ledger.set_cash(max(cash, 0.0))
    services.invalidate()
    info = {"alert_session": alert, "fill_session": fill_day, "count": booked}
    state["last_auto_record"] = info
    log.info("auto-recorded %d fills from the %s alert", booked, alert)
    return info


def run_daily(services: Services, *, force: bool = False, send: bool = True,
              now: datetime | None = None) -> dict:
    """Process the newest completed session once: refresh -> report -> email."""
    now = _now(now)
    with job_lock():
        state = load_state()
        _flush_pending_email(state, now)
        expected = latest_completed_session(now).isoformat()
        last = state.get("last_processed_session")
        if not force and last and last >= expected:
            save_state(state)
            return {"status": "up_to_date", "session": last}
        attempt = state.get("last_attempt_at")
        if (not force and attempt and state.get("last_attempt_for") == expected
                and now - datetime.fromisoformat(attempt) < timedelta(minutes=RETRY_MINUTES)):
            return {"status": "backoff", "expected": expected}
        state["last_attempt_at"], state["last_attempt_for"] = _iso(now), expected

        try:
            services.refresh_prices()
            session_ts = services.latest_session()
            if session_ts is None:
                raise RuntimeError("price cache has no market data after refresh")
            session = session_ts.date().isoformat()
            if not force and last and session <= last:
                save_state(state)  # e.g. an unscheduled market closure
                return {"status": "no_new_bar", "expected": expected, "latest": session}
            auto = _auto_record_fills(services, state, session)
            if force and last == session and state.get("last_context"):
                # recomputing a processed session: reuse the context it was first
                # decided in, or a decision day would turn into "quiet"
                prior = state["last_context"]
            else:
                prior = {"last_processed": last,
                         "last_period": state.get("last_decision_period")}
            report = build_report(services, last_processed=prior["last_processed"],
                                  last_period=prior["last_period"], now=now)
            if auto and auto.get("count"):
                report.notes.insert(0, (
                    f"Auto-recorded {auto['count']} trades from the {auto['alert_session']} "
                    f"alert at {auto['fill_session']} closing prices. If you traded "
                    "differently, fix it with Sync with brokerage or a Robinhood import."))
        except Exception as exc:
            log.exception("daily job failed")
            _record_failure(state, "daily update", exc, now, send)
            save_state(state)
            return {"status": "error", "error": str(exc)}

        emailed = None
        prefs = alert_prefs(services)
        if send and prefs["email_enabled"] and should_email(
                report, prefs["email_checkin"], prefs["email_regime_changes"]):
            subject, text, html = render_email(report)
            emailed = _send_or_queue(state, subject, text, html, now, report.kind,
                                     report.session)
        state["last_processed_session"] = report.session
        state["last_context"] = prior
        if report.decision_day:
            state["last_decision_period"] = report.period
        state["last_report"] = report.to_dict()
        if report.actionable:
            state["pending_fills"] = {"alert_session": report.session,
                                      "trades": report.trades}
        state.pop("last_error", None)
        _snapshot(services, report.session)
        save_state(state)
        log.info("processed %s: %s (emailed=%s)", report.session, report.kind, bool(emailed))
        return {"status": "processed", "session": report.session, "kind": report.kind,
                "emailed": emailed}


def weekly_refit(services: Services) -> None:
    """Refit market + asset CJMs with frozen hyperparameters."""
    log.info("weekly job: refitting jump models (frozen hyperparameters)")
    services.refresh_prices()
    cfg = services.cfg

    market_ret = services.returns()[cfg.market_symbol].dropna()
    AssetRegimeModel(jump_penalty=cfg.jump_penalty, halflives=cfg.feature_halflives) \
        .fit(market_ret, cfg.train_start).save(MODELS_DIR / "market_cjm.joblib")

    for _, asset in services.universe().iterrows():
        if asset["status"] == "retired":
            continue
        sym = asset["symbol"]
        series = services._asset_series(sym)
        if len(series) < MIN_HISTORY_DAYS:
            services.ledger.set_asset_status(sym, "insufficient-history")
            continue
        AssetRegimeModel(jump_penalty=cfg.jump_penalty, halflives=cfg.feature_halflives) \
            .fit(series, cfg.train_start).save(MODELS_DIR / f"{sym}_cjm.joblib")
        if asset["status"] in ("provisional", "insufficient-history"):
            services.ledger.set_asset_status(sym, "active")
        log.info("refit %s", sym)
    services.invalidate()


def _last_refit(state: dict) -> datetime | None:
    if state.get("last_refit_at"):
        return datetime.fromisoformat(state["last_refit_at"])
    artifact = MODELS_DIR / "market_cjm.joblib"   # models fitted before state existed
    if artifact.exists():
        return datetime.fromtimestamp(artifact.stat().st_mtime, tz=ET)
    return None


def model_settings_key(cfg) -> str:
    """Settings baked into fitted jump models; a change makes them stale."""
    return f"lambda={cfg.jump_penalty}|halflives={list(cfg.feature_halflives)}|" \
           f"train_start={cfg.train_start}"


def run_weekly_refit(services: Services, *, force: bool = False,
                     now: datetime | None = None, send: bool = True) -> dict:
    """Refit when due: weekly, preferring weekends; overdue after 8 days; and
    immediately when the model settings in config changed since the last fit."""
    now = _now(now)
    with job_lock():
        state = load_state()
        last = _last_refit(state)
        stale_settings = state.get("model_settings") != model_settings_key(services.cfg)
        if not force and last is not None and not stale_settings:
            age = now - last
            if age < timedelta(days=6, hours=12):
                return {"status": "up_to_date", "last_refit_at": _iso(last)}
            if now.weekday() < 5 and age < timedelta(days=8):
                return {"status": "waiting_for_weekend", "last_refit_at": _iso(last)}
        try:
            weekly_refit(services)
        except Exception as exc:
            log.exception("weekly refit failed")
            _record_failure(state, "weekly model refit", exc, now, send)
            save_state(state)
            return {"status": "error", "error": str(exc)}
        state["last_refit_at"] = _iso(now)
        state["model_settings"] = model_settings_key(services.cfg)
        save_state(state)
        return {"status": "refit", "at": state["last_refit_at"]}


def catch_up(services: Services) -> None:
    """Run whatever is due — safe to call any time (startup, timer, wake)."""
    for job in (run_daily, run_weekly_refit):
        try:
            job(services)
        except Exception:  # never let the timer thread die
            log.exception("catch-up %s failed", job.__name__)


# --------------------------------------------------- scheduler entry points


def daily_inference(services: Services) -> None:
    result = run_daily(services)
    log.info("daily job: %s", result)


def weekly_refit_job(services: Services) -> None:
    log.info("weekly job: %s", run_weekly_refit(services))


def make_scheduler(services: Services) -> BackgroundScheduler:
    scheduler = BackgroundScheduler(
        timezone="America/New_York",
        job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 3600},
    )
    scheduler.add_job(daily_inference, CronTrigger(day_of_week="mon-fri", hour=16, minute=35),
                      args=[services], id="daily_inference")
    scheduler.add_job(weekly_refit_job, CronTrigger(day_of_week="sat", hour=8),
                      args=[services], id="weekly_refit")
    scheduler.add_job(catch_up, IntervalTrigger(minutes=CATCH_UP_MINUTES),
                      args=[services], id="catch_up")
    return scheduler
