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
  night arrives when the lid opens in the morning. One whose orders' deadline
  (the end of the window it names; an urgent alert's, the close:
  alert_deadline) has passed by the time it would go out — checked on the
  running job clock immediately before SMTP — is never sent, and decides
  nothing: the next close does. Nor is one the ledger has overtaken by then
  (the delivery check, also immediately before SMTP: trades recorded since
  its orders were computed, or a cash change that leaves their buys
  unfunded).
- **Loud failures, quiet retries.** A failed run records ``last_error`` and
  emails at most once a day; an email that fails to send is kept and retried.

On by default; set PFM_SCHEDULER=0 to disable (e.g. dev servers that should
never surprise-fit or hit Yahoo).
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import UTC, date, datetime, time, timedelta
from time import time as _wall_seconds

import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from app import notify
from app.services import Services
from app.signals import build_report, render_email, should_email
from app.state import job_lock, load_state, save_state
from core.calendar import (
    ET,
    SESSION_OPEN,
    latest_completed_session,
    next_trading_day,
    session_close,
)
from core.execution import fund_buys
from core.execution.tactics import window_close
from core.portfolio.ledger import CashChanged, CashReconciled, LedgerChanged
from core.regimes import settings_key

log = logging.getLogger("pfm.jobs")
RETRY_MINUTES = 60          # back-off while an expected session's close is missing
CATCH_UP_MINUTES = 20
NON_TRADE_EMAIL_TTL = timedelta(days=2)    # check-ins, regime notes, problem reports
STALE_CLOSE_ALERT = timedelta(hours=14)    # close still missing next morning -> tell user
MORNING = time(6, 0)       # STALE_CLOSE_ALERT after a 4 pm close: once-a-day emails
                           # (failure reports, hold reminders) go from then
AUTO_RECORD_PATIENCE = pd.Timedelta(days=5)   # wait this long for a fill session's closes
                                              # (decisions wait with it)


def _now(now: datetime | None = None) -> datetime:
    now = now or datetime.now(ET)
    return now.replace(tzinfo=ET) if now.tzinfo is None else now.astimezone(ET)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _job_clock(now: datetime):
    """``now``, advanced by the real time elapsed since. A job's "now" must
    not freeze at its start: it can wait on the job lock (a refit), and a Mac
    can sleep mid-job — an alert that goes out late must count as late.
    Counted on the instant: New York's wall clock gains or loses an hour at
    a DST change (and repeats one)."""
    start, at = _wall_seconds(), now.astimezone(UTC)
    return lambda: (at + timedelta(seconds=max(_wall_seconds() - start, 0.0))).astimezone(ET)


def alert_prefs(services: Services) -> dict:
    get = services.ledger.get_setting
    keys = ("email_enabled", "email_checkin", "email_regime_changes")
    return {key: get(key, "1") == "1" for key in keys}


def execution_deadline(alert_session: str) -> datetime:
    """When the session an alert's orders are for closes (1 pm on early-close
    days): a brokerage snapshot synced after it can show what they made."""
    nxt = next_trading_day(date.fromisoformat(alert_session))
    return datetime.combine(nxt, session_close(nxt), tzinfo=ET)


def window_end(alert_session: str) -> datetime:
    """The end of the window a rebalance's email advises for the session its
    orders are for (15:30 ET; 12:30 on an early close —
    core.execution.tactics.window_close, as the email says it)."""
    nxt = next_trading_day(date.fromisoformat(alert_session))
    return datetime.combine(nxt, window_close(session_close(nxt)), tzinfo=ET)


def alert_deadline(alert_session: str, kind: str | None) -> datetime:
    """Until when a trade alert is sent, and auto-record armed with its
    orders: the end of the window a rebalance's email advises (window_end) —
    one arriving later would tell you to trade in a window that has passed —
    or, for an urgent alert's marketable orders ("near the open", placed any
    time the market is open), the close (execution_deadline). Checked on the
    running job clock immediately before SMTP (_deliver). An alert built
    after it, or whose first email finds it passed then, decides nothing
    (_run_daily): the next close decides again."""
    return execution_deadline(alert_session) if kind == "urgent" else window_end(alert_session)


def _orders(trades) -> list[tuple]:
    return [(t["symbol"], t["side"], round(float(t["dollars"]), 2)) for t in trades or []]


def _as_kept(trades) -> list[list]:
    """A trade list's orders as the state file keeps them (_orders, in lists)."""
    return [list(o) for o in _orders(trades)]


def _order_set(trades) -> list[tuple]:
    """A trade list's orders unsigned, in a fixed order: as an email lists
    them (_text_orders)."""
    return sorted((symbol, side, abs(dollars)) for symbol, side, dollars in _orders(trades))


# an order line of an email's text, as every version wrote it:
# "  1. SELL TLT       $1,200.00  (~15.0000 sh @ $80.00) ..."
_ORDER_LINE = re.compile(r"^ +\d+\. +(BUY|SELL) +(\S+) +\$([\d,]+\.\d\d)\b", re.MULTILINE)


def _text_orders(text: str | None) -> list[tuple] | None:
    """The orders an email's text lists (_order_set), or None if it lists
    none."""
    return sorted((symbol, side.lower(), float(amount.replace(",", "")))
                  for side, symbol, amount in _ORDER_LINE.findall(text or "")) or None


# ...and the whole line: the shares and price it names, the weights now and
# after, and a PDT block
_ORDER_DETAIL = re.compile(
    r"^ +\d+\. +(BUY|SELL) +(\S+) +\$([\d,]+\.\d\d) +\(~([\d.]+) sh @ \$([\d,]+\.\d\d)\)"
    r" +([\d.]+)% -> ([\d.]+)%(?: +BLOCKED: (.*))?$", re.MULTILINE)


def _text_trades(text: str | None) -> list[dict]:
    """The orders an email's text lists, as a report keeps them (a sell's
    dollars negative; weights to the tenth of a percent the text gives:
    marked so, as "0.0%" reads a target under 0.05% too — _sells_all).
    The first email versions queued theirs without fills: once their
    recompute replaced the report, the text is all that says what the email
    carried."""
    trades = []
    for side, symbol, dollars, shares, price, now, target, blocked in _ORDER_DETAIL.findall(
            text or ""):
        amount = float(dollars.replace(",", ""))
        trades.append({"symbol": symbol, "side": side.lower(),
                       "dollars": -amount if side == "SELL" else amount,
                       "quantity": float(shares), "price": float(price.replace(",", "")),
                       "current_weight": float(now) / 100, "target_weight": float(target) / 100,
                       "weights_from_text": True,
                       "pdt": ({"allowed": False, "is_day_trade": True, "reason": blocked}
                               if blocked else {"allowed": True, "is_day_trade": False,
                                                "reason": ""})})
    return trades


# the shares an email's text names, to the fourth decimal ("~13.2000 sh")
_SHARES_SHOWN = 1e-4


def _sells_all(trade: dict, held: float) -> bool:
    """Whether a sell exits its position: its target weight is zero — but a
    weight an email's text gave (_text_trades) reads "0.0%" under 0.05% too,
    so then only if the shares it names cover the holding."""
    if trade["target_weight"] > 1e-9:
        return False
    return not trade.get("weights_from_text") or (
        float(trade.get("quantity") or 0.0) >= held - _SHARES_SHOWN)


def _carried_orders(message: dict) -> list[tuple] | None:
    """The orders a trade alert's email carries (_order_set): its fills', or
    — the first email versions queued it without them — the ones its text
    lists."""
    fills = message.get("fills")
    return _order_set(fills["trades"]) if fills else _text_orders(message.get("text"))


def _closed(session: str) -> datetime:
    """When ``session`` closed (1 pm on an early close)."""
    day = date.fromisoformat(session)
    return datetime.combine(day, session_close(day), tzinfo=ET)


def alert_late(alert: dict) -> bool:
    """Whether the orders an alert put on the Execution page came too late to
    place (_run_daily judges it, and keeps it with them). Older code kept it
    only if so, or not at all: the first run after the upgrade judges an
    alert it saved — by when the email log says its email went out, and the
    orders 7502033 kept as offered in their window, too — and keeps that
    (_older_records, _older_late; the page reads it so before that run:
    read_older_records).
    Unjudged, it reads late if its own note says its orders came too late
    to place — older code judged that by when the alert was issued, after
    the build, and said so — or if it was computed at or after its deadline
    (kept to the second; one a recompute then put back on the page, offered
    in time before, included — where nothing older code kept says it
    offered them: nothing is pre-selected, but you can still tick them)."""
    if "late" in alert:
        return bool(alert["late"])
    report = alert.get("report") or {}
    if any("came too late to place" in note for note in report.get("notes") or []):
        return True
    built = report.get("generated_at")      # (every saved alert has it)
    return bool(built) and datetime.fromisoformat(built) >= alert_deadline(
        report["session"], report.get("kind"))


def _emailed_late(state: dict, report: dict) -> bool | None:
    """Whether the trade alert email the log has for ``report``'s session
    and kind went out after the deadline of the orders it named, or None if
    the log has none (older code's log kept only the last email: a later
    one took its place). Older code logged the start of the job that sent
    it (bbab40b to 7f23859), or when it went out (fcb279c on) — never later
    than that — and armed auto-record if that was by the close."""
    sent = _last_alert_email(state)
    if not (sent.get("at") and sent.get("session") == report.get("session")
            and sent.get("kind") == report.get("kind")):
        return None
    return datetime.fromisoformat(sent["at"]) > alert_deadline(report["session"],
                                                               report.get("kind"))


def _older_late(state: dict, report: dict, email: str | None = None) -> bool:
    """Whether orders older code saved, without saying whether they came too
    late to place (alert_late), did: their note says so; else whether the
    email the log has for them went out after their deadline (_emailed_late:
    older code's Recompute stamped a report anew, so its time isn't when
    they reached you) — if it may have carried them: one the log or a batch
    says carried others (_email_carried) isn't theirs, nor, if older code
    saved them as recomputed (``email``, as judged: _saved_status), one
    nothing says carried them. Recomputed, they were other orders than the
    report before them — the email's, or another recompute's: then they may
    be the very orders that email carried, found again. Nothing saying
    which, they're judged as orders no email carried: a Recompute after the
    window that found others was pre-selected by an earlier email's time,
    and one that found the email's orders again reads too late (nothing
    pre-selected, but you can still tick them). Else — the log saying
    nothing of them — not if 7502033 kept them as offered on the page in
    their window (_offered_by_7502033), else whether they were computed at
    or after it."""
    if any("came too late to place" in note for note in report.get("notes") or []):
        return True
    carried = _email_carried(state, report)
    late = (_emailed_late(state, report) if carried or (carried is None and email != "recomputed")
            else None)
    if late is not None:
        return late
    return not _offered_by_7502033(state, report) and alert_late({"report": report})


def _offered(state: dict, session: str) -> list[list] | None:
    """The list of the orders the Execution page offered for ``session`` in
    their window (shown_in_time), if it says: this version's ("checked":
    each went on it as it was offered), or older code's (7502033 to
    4af1538) but one of a single entry, once the orders of an alert email
    made the alert are set aside, that aren't the latest report's, computed
    in their window. 7502033 flagged only orders that came too late, so a
    recompute of its after the window, back to orders on its list, put back
    orders you could place, unflagged. But on a Recompute of a session older
    code ran, it began that list with the last alert's orders, taken as
    offered then — it checked only its own flag, which no version before it
    set — however late they were computed: begun so after the window, it
    took no more (every recompute since came later still, and flagged what
    it found too late, the list left as it was). Its runs, and later
    versions' (to 4af1538), saved lists of their own, unmarked; and 1e1362b
    to 4af1538 added to the list for an alert email's session the orders it
    carried in their window, made the alert (_adopt_as_alert: one older code
    queued, that they sent — or, 5c0a07e on, one older code sent itself) —
    the alert says they were offered, so they're set aside. What's left, of
    one entry, may be just 7502033's, whatever alert is on the page now, and
    says nothing: nothing kept says whether a run offered them in time —
    unless they're the latest report's orders, computed in their window:
    those were on the page then (a list begun so after the window came with
    a later report). The cost: orders a run of 7502033's to 4af1538's
    offered in time, then replaced on the page by a Recompute of theirs —
    their email paused or unsent — read too late if a Recompute here finds
    them again (nothing pre-selected, but you can still tick them). A list
    that says holds the orders of an alert email made the alert too: 389ec6e
    and bbe6b44 made them so beside a list of one entry, which said nothing
    then, without adding them (4af1538 added them). None: no list for the
    session says."""
    shown = state.get("shown_in_time") or {}
    if shown.get("session") != session:
        return None
    alert = state.get("last_alert") or {}
    adopted = (_as_kept(alert["report"]["trades"])
               if alert.get("judged") and "id" in alert and alert["id"] is None
               and alert.get("email") == "sent" and alert.get("late") is False
               and alert["report"].get("session") == session else None)
    rest = [o for o in shown["orders"] if o != adopted]
    latest = state.get("last_report") or {}
    if not (shown.get("checked") or len(rest) != 1 or (
            # computed in their window: on the page then
            latest.get("session") == session and latest.get("generated_at")
            and _as_kept(latest.get("trades")) == rest[0]
            and not alert_late({"report": latest}))):
        return None
    # ...and so were the alert's (an email made the alert: on the list, or
    # not — adopted beside a list of one entry that said nothing)
    return (shown["orders"] if adopted is None or adopted in shown["orders"]
            else [*shown["orders"], adopted])


def _offered_by_7502033(state: dict, report: dict) -> bool:
    """Whether 7502033 kept ``report``'s orders as offered on the page in
    their window (_offered)."""
    return _as_kept(report.get("trades")) in (_offered(state, report.get("session")) or [])


def read_older_records(state: dict) -> dict:
    """``state``, just loaded and not to be saved, with what older code
    saved read as the next run will read it (_older_records: once, and kept
    by that run) — for the page, before that run: which orders are the
    alert, their email, whether they came too late, the batches auto-record
    books."""
    _older_records(state, quiet=True)
    return state


def _shown_in_time(state: dict, session: str) -> list[list]:
    """The orders the Execution page offered for ``session`` before their
    deadline (_as_kept): a recompute after it that puts one of them back
    puts back orders you could place. Those on the list of them, where one
    says (_offered), and the orders on the page, taken as offered then
    unless they came too late (alert_late, as judged: _older_records) or
    that session's run decided nothing (undecided: it came too late, or its
    alert's email didn't go — past its deadline or withdrawn on its first
    send, or withdrawn from the retry queue as unfunded) — on that list or
    not. This version's holds them, but code before 7502033 kept none, one
    7502033's to 4af1538's may hold orders it never checked, and one
    7502033's to 9f1861d's, begun after the window, may lack the orders on
    the page though an email offered them in it: they flagged them too late
    — or, 066d733 to bbd97ee, beginning it empty, read them as computed
    after it, fcb279c's Recompute having found them again then and stamped
    them anew. The email log says otherwise."""
    offered = _offered(state, session) or []
    alert = state.get("last_alert") or {}
    if (alert.get("report") or {}).get("session") == session and not (
            alert_late(alert) or state.get("undecided")):
        on_page = _as_kept(alert["report"]["trades"])
        if on_page not in offered:
            return [*offered, on_page]
    return offered


def _too_late_note(session: str, late: bool) -> str:
    """What a report says of orders that came too late to place, and — if
    they decided nothing (``late``) — that the next close decides again."""
    nxt = next_trading_day(date.fromisoformat(session))
    return (f"These orders were for {nxt:%a %b %-d}, and came too late to place"
            + (": the next close decides again." if late else "."))


def _not_sent(state: dict, saved: dict, status: str, prior: dict, decided: str | None,
              late: bool) -> None:
    """A new alert, issued in time, whose first email didn't go: immediately
    before SMTP (_deliver) its deadline had passed ("expired": the email's
    rendering, a ledger read or the Mac asleep since the run issued it), or
    the delivery check withdrew it (WITHDRAWN: the ledger moved while it was
    built). Its orders reached neither you nor, in their window, the page
    (saved as the run ends): like orders built too late, they decided
    nothing — the next close decides in their context (``prior``), the
    period still due (``decided``: the last one decided before this run).
    ``late``: their deadline has passed by now (always so if it expired):
    they came too late to place as well. ``saved`` is its report, as the
    state keeps it."""
    state["undecided"] = prior
    if decided is None:
        state.pop("last_decision_period", None)
    else:
        state["last_decision_period"] = decided
    if status in WITHDRAWN:
        saved["notes"].append(f"These orders were withdrawn before their email went "
                              f"out: {_NOT_SENT[status]}. The next close decides again.")
    else:
        saved["notes"].append(_too_late_note(saved["session"], True))
    if late:
        state["last_alert"]["late"] = True
        state["shown_in_time"] = {"session": saved["session"], "orders": [], "checked": True}


class _Stopped(Exception):
    """A trade alert's last check before it is handed over (_deliver): it
    isn't to be sent — (its status, why): withdrawn (WITHDRAWN), or
    "expired" (its deadline)."""


def _priority(message: dict) -> int:
    """Retry-queue precedence: a trade alert, then a problem report, then a
    check-in or regime note."""
    if message.get("fills") or message.get("kind") in ("rebalance", "urgent"):
        return 3
    return 2 if message.get("kind") in ("error", "reconcile") else 1


def _supersedes(new: dict, queued: dict) -> bool:
    """A delivered report makes a queued, no-more-important report for an
    earlier session moot. Problem reports stand on their own — but one that
    goes out is that day's on its once-a-day clock, so a queued one on the
    same clock is dropped (a failure report's, or a hold reminder's)."""
    if "error" in (new.get("kind"), queued.get("kind")):
        return (new.get("kind") == queued.get("kind") == "error"
                and bool(new.get("waits_for_you")) == bool(queued.get("waits_for_you")))
    return ((queued.get("session") or "") < (new.get("session") or "")
            and _priority(queued) <= _priority(new))


def _waits_on_you(message: dict) -> bool:
    """A hold's notice or daily reminder: only you can end what it says."""
    return message.get("kind") == "reconcile" or bool(message.get("waits_for_you"))


def _takes_slot(message: dict, queued: dict) -> bool:
    """Whether a message that failed to send takes the retry slot from the
    one waiting there: a more important one does, and one as important —
    except that a failure report never displaces a hold's notice or reminder
    (its clock isn't started, so the next failure tries it again)."""
    if _priority(message) != _priority(queued):
        return _priority(message) > _priority(queued)
    return _waits_on_you(message) or not _waits_on_you(queued)


def _deliver(state: dict, message: dict, clock, services: Services | None = None) -> bool:
    """Send a message dict. On failure it is queued for retry with its
    *original* queued_at and deadline, unless a more important message is
    already waiting (one slot: a trade alert is never displaced by a problem
    report or a note, nor a hold's notice or reminder by a failure report);
    one it displaces is never sent, and its signal says so ("dropped").
    On success it is logged and — only for a trade alert delivered by its
    orders' deadline (alert_deadline: for a rebalance, the end of the window
    its email names) — arms auto-record.

    A trade alert is checked last before it is handed over, first send and
    retry alike — before the SMTP session, and again in it once the server
    has taken the login (notify.send_email's last_check): against the ledger
    (``services``: the delivery check, _obsolete) — one whose orders were
    acted on, or whose buys the cash doesn't cover, is withdrawn, never sent,
    queued or armed — and then against its deadline, on ``clock``: the
    running job clock (_job_clock), never a time sampled earlier (the email's
    rendering, a ledger read, the keychain lookup, the connection and login,
    or the Mac asleep since the run sampled the time count). A check that
    can't be made (a ledger read failing) is a send that failed: retried.
    What a delivery records (last_email, the once-a-day clocks, a hold's
    notice, arming) is when it went out."""
    queued = state.get("pending_email")
    deadline = message.get("deadline")

    def last_check() -> None:
        if services is not None and (stale := _obsolete(services, state, message)):
            # the ledger moved since its orders were computed — a fill recorded
            # while the report was built or rendered, or while it waited in the
            # retry queue; a cash change that leaves their buys unfunded
            raise _Stopped(*stale)
        if _priority(message) == 3 and deadline and clock() > datetime.fromisoformat(deadline):
            # e.g. the Mac slept through the refresh, or mid-run: these orders are stale now
            raise _Stopped("expired", deadline)

    try:
        last_check()                    # before connecting at all...
        notify.send_email(message["subject"], message["text"], message.get("html"),
                          last_check=last_check)        # ...and right before handing it over
    except _Stopped as stop:
        status, why = stop.args
        if status in WITHDRAWN:
            _withdraw(state, message, status, why)
            return False
        log.warning("not sending %r: its orders expired at %s", message["subject"], why)
        if queued is message:
            state.pop("pending_email", None)
            _drop_its_batch(state, message)     # as the retry drops one it finds expired
        _mark_email(state, message, "expired")
        return False
    except Exception as exc:  # network/SMTP trouble, a check that couldn't be made: retry later
        log.warning("email failed, will retry: %s", exc)
        message["error"] = str(exc)
        message["attempts"] = int(message.get("attempts", 0)) + 1
        if queued is None or queued is message or _takes_slot(message, queued):
            if queued is not None and queued is not message:
                _mark_email(state, queued, "dropped")
            state["pending_email"] = message
        else:
            log.warning("not queueing %r: %r is waiting to be sent",
                        message["subject"], queued["subject"])
        return False
    now = clock()   # when it actually went out
    alerted = _last_alert_email(state)      # before the log moves on
    state["last_email"] = {"at": _iso(now), "subject": message["subject"],
                           "kind": message.get("kind"), "session": message.get("session")}
    if _priority(message) == 3:             # the last trade alert sent, kept apart —
        # with the orders it carried: older code's records are matched to them
        # (_email_carried)
        state["last_alert_email"] = {**state["last_email"],
                                     "orders": _carried_orders(message)}
    elif alerted:
        state["last_alert_email"] = alerted
    if message.get("kind") == "error":  # the once-a-day clock starts when one goes out
        state[_email_clock(bool(message.get("waits_for_you")))] = _iso(now)
    if queued is not None and (queued is message or _supersedes(message, queued)):
        state.pop("pending_email", None)
    _mark_email(state, message, "sent")
    if message.get("kind") == "reconcile":
        for hold in (state.get("needs_reconciliation") or {}).get("holds", []):
            if hold["id"] in (message.get("holds") or []):
                hold["notified"] = True      # the notice reached you
                hold["notified_at"] = _iso(now)
    flight = state.get("attention_in_flight") or {}
    if message.get("report_id") and flight.get("report_id") == message["report_id"]:
        # the report carrying what needed you has reached you at last
        state["emailed_attention"] = sorted(
            set(state.get("emailed_attention", [])) | set(flight["keys"]))
        _carried(state, flight["keys"])
        state.pop("attention_in_flight")
    fills = message.get("fills")
    if fills and now <= datetime.fromisoformat(message["deadline"]):
        if (fills.get("ledger_version") is None and not fills.get("computed_at")
                and (at := _computed_at(state, message))):
            fills["computed_at"] = _iso(at)    # older code's: its batch keeps the note
        _arm_fills(state, fills)
    elif _priority(message) == 3 and not fills:
        _arm_carried(state, message)
    if _priority(message) == 3 and not message.get("report_id"):
        _email_as_alert(state, message)
    return True


def _batches(state: dict) -> list[dict]:
    """The batches auto-record is armed with, in the order it books them."""
    return [b for b in [state.get("pending_fills"), *state.get("queued_fills", [])] if b]


def _keep_batches(state: dict, batches: list[dict]) -> None:
    """Arm auto-record with these batches only, in this order."""
    state.pop("pending_fills", None)
    state.pop("queued_fills", None)
    if batches:
        state["pending_fills"] = batches[0]
        if batches[1:]:
            state["queued_fills"] = batches[1:]


def _arm_carried(state: dict, message: dict) -> None:
    """A trade alert the first email versions queued without fills went
    out: they armed auto-record with the orders they computed last, email or
    not — so if a send-free recompute of theirs found others while it waited
    (cash added), with orders no email carried. Those go, and the orders the
    email carried take their place (its text lists them: _text_trades):
    auto-record books what reached you. (A text that can't be read whole
    arms nothing.)"""
    listed = _text_orders(message.get("text"))
    session = message.get("session")
    kept = [b for b in _batches(state)
            if not (listed and b["alert_session"] == session
                    and b.get("ledger_version") is None
                    and _order_set(b["trades"]) != listed)]
    if len(kept) == len(_batches(state)):
        return
    _keep_batches(state, kept)
    trades = _text_trades(message.get("text"))
    if _order_set(trades) != listed:
        log.warning("dropping the auto-record batch older code armed for the %s alert: "
                    "its email carried other orders", session)
        return
    log.warning("auto-record was armed for the %s alert with orders its email didn't carry "
                "(an earlier version's recompute): armed with the ones it did", session)
    batch = {"alert_session": session, "trades": trades}
    if at := _computed_at(state, message):
        batch["computed_at"] = _iso(at)
    _arm_fills(state, batch)


def _email_as_alert(state: dict, message: dict) -> None:
    """A trade alert older code queued went out from here (no report id:
    reports had none then), and neither saved signal carries its orders:
    older code's recompute replaced its report while it waited, finding
    others (cash added, say). The orders it carried are the alert on the
    page, "sent" — kept until recorded or replaced by a newer alert, as this
    version keeps its own: its fills' (1fd8331 on), or those its text lists
    (the first email versions queued it without fills: _text_trades). It
    went out in its window: they're offered in it (shown_in_time)."""
    if (message.get("report_id") or _carries(state, "last_alert", message)
            or _carries(state, "last_report_meta", message)):
        return
    session = message.get("session")
    issued = (state.get("last_alert") or {}).get("report") or {}
    if not session or issued.get("session", "") > session:
        return                                   # a newer alert is on the page
    fills = message.get("fills")
    trades = fills["trades"] if fills else _text_trades(message.get("text"))
    if not trades or (not fills and _order_set(trades) != _text_orders(message.get("text"))):
        return
    _adopt_as_alert(state, session, message.get("kind"), trades,
                    (fills or {}).get("ledger_version"), _computed_at(state, message))


def _adopt_as_alert(state: dict, session: str, kind: str | None, trades: list[dict],
                    ledger_version: int | None, at: datetime | None) -> None:
    """Make the orders an alert email carried in its window, though no saved
    signal carries them, the alert on the page: "sent", offered in their
    window (shown_in_time) — kept until recorded or replaced by a newer
    alert, as this version keeps its own. ``at``: when they were computed,
    if anything says."""
    report = {"session": session, "kind": kind, "trades": trades, "notes": []}
    if at is not None:
        report["generated_at"] = _iso(at)
    state["last_alert"] = {"report": report, "ledger_version": ledger_version,
                           "email": "sent", "id": None, "judged": True, "late": False}
    # offered in their window: on the list of the orders that were, where one
    # says (_offered) — else as the alert on the page (_shown_in_time)
    if (_offered(state, session) is not None
            and _as_kept(trades) not in state["shown_in_time"]["orders"]):
        state["shown_in_time"]["orders"].append(_as_kept(trades))


def _last_alert_email(state: dict) -> dict:
    """The last trade alert that went out, as the email log has it: _deliver
    keeps it apart from the emails after it (older code kept only the last
    email, so only if that one was a trade alert)."""
    if "last_alert_email" in state:
        return state["last_alert_email"] or {}
    sent = state.get("last_email") or {}
    return sent if sent.get("kind") in ("rebalance", "urgent") else {}


def _note_key(item: dict) -> str:
    """Where an item's note of when its orders were computed is kept
    (_note_computed): "computed_at" — but on a trade alert the first email
    versions queued without fills, a key of its own. 913c8b1 noted those by
    session and kind alone, so its note can be the time of a report with
    other orders (one their Recompute saved): it is ignored."""
    return "computed_from_text_at" if "subject" in item and not item.get("fills") else (
        "computed_at")


def _computed_at(state: dict, item: dict) -> datetime | None:
    """When the orders of a trade alert queued, or a batch armed, before
    ledger versions were computed, if anything says: its note
    (_note_computed, _note_key), else the latest report, or the last
    alert's (a newer report can replace the latest), while they are its
    orders — its session, the email's kind, and the orders it carries
    (_carried_orders: one listing none is no report's) — else, for an
    email queued with its fills, when it was queued (older code queued it
    as it computed them, and kept that through retries)."""
    if item.get(key := _note_key(item)):
        return datetime.fromisoformat(item[key])
    queued = "subject" in item                     # an email, not a batch
    session = item.get("session") if queued else item.get("alert_session")
    orders = _carried_orders(item) if queued else _order_set(item.get("trades"))
    for report in (state.get("last_report") or {},
                   (state.get("last_alert") or {}).get("report") or {}):
        if (report.get("generated_at") and report.get("session") == session
                and (not queued or report.get("kind") == item.get("kind"))
                and orders is not None and orders == _order_set(report.get("trades"))):
            return datetime.fromisoformat(report["generated_at"])
    if queued and item.get("fills") and item.get("queued_at"):
        return datetime.fromisoformat(item["queued_at"])
    return None


def _note_computed(state: dict) -> None:
    """Note, on a trade alert queued or a batch armed before ledger
    versions, when its orders were computed while the report they came with
    is still the latest (_computed_at): a recompute replaces it."""
    queued = state.get("pending_email")
    items = [b for b in [state.get("pending_fills"), *state.get("queued_fills", [])]
             if b and b.get("ledger_version") is None]
    if (queued and _priority(queued) == 3
            and (queued.get("fills") or {}).get("ledger_version") is None):
        items.append(queued)
    for item in items:
        if not item.get(key := _note_key(item)) and (at := _computed_at(state, item)):
            item[key] = _iso(at)


def _changed_since(services: Services, state: dict, item: dict) -> str | None:
    """Whether trades were recorded since the orders of a queued trade
    alert, or of a batch, were computed — whatever date they carry (a sync
    dated today is a day after an alert it released) — None if not, else
    what says so: "computed", its ledger version, or before versions, when
    the trades were recorded, set against when the orders were computed
    (_computed_at) — auto-record's bookings aside: they're its own (older
    code stamped a report with its job's start, then booked the alert
    before it). "closed": nothing says when they were computed, so their
    session's close bounds it — and a trade was recorded since then, maybe
    between that close and the run that computed them (older code didn't
    note when, and no report it saved carries them now)."""
    fills = item.get("fills") or item
    version = fills.get("ledger_version")
    if version is not None:
        return "computed" if services.ledger.trades_version() != version else None
    if (at := _computed_at(state, item)) is not None:
        return "computed" if services.ledger.recorded_after(at) else None
    closed = _closed(item.get("session") or fills["alert_session"])
    return "closed" if services.ledger.recorded_after(closed) else None


def _acted_on(services: Services, state: dict, message: dict) -> tuple[str, str] | None:
    """Whether a trade alert isn't to be sent (any more), by its holdings
    snapshot — if it isn't, as (the status its signal takes, why): you
    recorded its orders (Record as executed for its alert), or trades were
    recorded since they were computed (_changed_since: its ledger version
    says, as for auto-record, _fate — a fill entered or imported, a sync that
    adjusted shares; one queued before versions, the first email versions'
    without fills too, by when they were recorded): "withdrawn". Or, for one
    older code queued, nothing says when its orders were computed, and a
    trade was recorded after its session closed: "withdrawn_since_close".
    The same orders, placed, could repeat what you did. The Execution page
    still shows them, and says they weren't sent. A cash edit moves no
    trade: whether their buys still fit the cash is _unfunded's to say (an
    alert already sent isn't taken back for either)."""
    fills = message.get("fills")
    if not fills and (_priority(message) != 3 or not message.get("session")):
        return None                        # not a trade alert: a check-in still goes
    alert = fills["alert_session"] if fills else message["session"]
    if services.ledger.get_setting(recorded_key(alert)):
        return "withdrawn", "you recorded its orders"
    since = _changed_since(services, state, message)
    if since == "closed":
        return "withdrawn_since_close", _SINCE_CLOSE
    if since:
        return "withdrawn", "trades were recorded since its orders were computed"
    return None


def _buying_power(services: Services) -> float:
    """The cash orders are sized and funded from, as Services.suggestions
    reads it: the cash less what's owed (Services.net_cash) — what a trade
    alert's funding snapshot records (fills["cash"]) and its delivery check
    reads again (_unfunded)."""
    return float(services.net_cash())


# half a cent an order: each order's dollars are rounded to the cent (fund_buys
# rounds a scaled buy down, a funded one to the nearest), so buys that spend
# all the cash may read a hair over it
_FUNDING_SLACK = 0.005


def _unfunded(services: Services, message: dict) -> str | None:
    """Why a trade alert's buys aren't funded, by its funding snapshot, if
    they aren't: the cash was written since its orders were sized
    (fills["cash_version"], the cash revision they were sized at: unchanged,
    they're funded as computed), isn't the cash they were sized from
    (fills["cash"]: the cash less what's owed), and their buys now need more
    than it plus the proceeds of their sells that will execute — the rule
    that sized them (fund_buys) — by more than the smallest order the app
    sends, to the cent (min_trade_dollars: sized now, they'd differ by less
    than any order it sends; or half a cent an order, rounding, if that's
    more). A deposit, a few dollars' drift (a fee, the fills' true prices),
    or a drop their sells still cover leaves them fundable: they go as
    computed (the next decision sizes from the cash then). One queued before
    the snapshot is checked against the cash now — the first email versions'
    carries no fills: by the orders its text lists (_text_trades: a sell it
    marks BLOCKED won't execute)."""
    fills = message.get("fills")
    if fills:
        trades = fills.get("trades") or []
    elif _priority(message) == 3 and (listed := _text_orders(message.get("text"))):
        trades, fills = _text_trades(message.get("text")), {}     # its sells' BLOCKED marks
        if _order_set(trades) != listed:                          # ...if every line reads so
            trades = [{"symbol": s, "side": side, "dollars": d} for s, side, d in listed]
    else:
        return None
    need = sum(float(t["dollars"]) for t in trades if t["side"] == "buy")
    if need <= 0:
        return None
    revision = fills.get("cash_version")
    if revision is not None and services.ledger.cash_version() == revision:
        return None                           # no write of the cash since
    cash, sized = _buying_power(services), fills.get("cash")
    if sized is not None and abs(cash - float(sized)) <= _FUNDING_SLACK:
        return None                           # the cash they were sized from
    proceeds = sum(abs(float(t["dollars"])) for t in trades if t["side"] == "sell"
                   and (t.get("pdt") or {}).get("allowed", True))
    allowance = max(float(services.cfg.min_trade_dollars), _FUNDING_SLACK * len(trades))
    if round(need - max(cash + proceeds, 0.0), 2) <= allowance:    # in cents: exactly $10
        return None                                                # short is $10 short
    return (f"its buys (${need:,.2f}) need more than the cash, less what's owed (${cash:,.2f})"
            + (f", plus its sells (${proceeds:,.2f})" if proceeds else ""))


# what a trade alert withdrawn unsent reads (_obsolete), by what made its
# orders obsolete: the holdings they were computed on — or, for one older code
# queued without noting when they were computed, a trade recorded after their
# session closed (_acted_on) — or their funding
WITHDRAWN = ("withdrawn", "withdrawn_since_close", "unfunded")
# The email outcomes of a saved signal whose orders an alert email carried,
# carries once a retry goes, or (older code's record: _saved_status) may
# have carried — an alert email for its session went out, these orders or
# others. They're the alert on the page, and a recompute that finds others
# leaves them there.
ISSUED = ("sent", "queued", "unconfirmed")
# ...why, in that case (ASCII: `pfm daily` prints it through json.dumps)
_SINCE_CLOSE = ("trades were recorded after its session closed, and the earlier version of "
                "this app that queued it didn't note when its orders were computed")
# ...and what its signal's notes say of it, withdrawn before its first send
_NOT_SENT = {"withdrawn": "trades were recorded after they were computed, and they could "
                          "repeat them",
             "withdrawn_since_close": "trades were recorded after their session closed, and "
                                      "they could repeat them",
             "unfunded": "their buys need more than the cash, less what's owed, plus their "
                         "sells"}


def _obsolete(services: Services, state: dict, message: dict) -> tuple[str, str] | None:
    """The delivery check: why a trade alert's orders aren't to be emailed
    (any more), if they aren't, as (the status its signal takes, why).
    _deliver asks it last before SMTP, first send and retry alike; the
    retry queue, the page and `pfm status` ask it too. "withdrawn": you
    acted on them, or trades were recorded since they were computed
    (_acted_on: the holdings snapshot, its ledger version) — for one older
    code queued, after their session closed ("withdrawn_since_close");
    "unfunded": their buys need more than the cash, less what's owed, plus
    their sells (_unfunded: the funding snapshot). Anything else isn't a
    trade alert's: it goes."""
    if acted := _acted_on(services, state, message):
        return acted
    if why := _unfunded(services, message):
        return "unfunded", why
    return None


def _withdraw(state: dict, message: dict, status: str, why: str) -> None:
    """Withdraw a trade alert unsent and unarmed (_obsolete says why): out
    of the retry queue if it waits there, its signal marked, and a batch
    older code armed for it dropped with it (_drop_its_batch) — unfunded,
    as the next close decides again; acted on, only where the email log
    stops before its session (_log_stops_before). Else an alert email for
    it may have gone out, carrying orders the trades recorded since may be
    part of: the batch stays, for the close to hold for you to reconcile.
    The message says how (``withdrawn``): its sender decides what follows."""
    log.warning("not sending %r: %s", message["subject"], why)
    message["withdrawn"] = status
    if state.get("pending_email") is message:
        state.pop("pending_email")
    _mark_email(state, message, status)
    if status == "unfunded" or _log_stops_before(state, message["session"]):
        _drop_its_batch(state, message)


def _decided_nothing(state: dict, message: dict) -> None:
    """A trade alert withdrawn from the retry queue as unfunded decided
    nothing, as one withdrawn on its first send (_not_sent): its orders, as
    computed, aren't what your cash funds, and the next close decides again
    — sized from the cash then — in the context the alert was decided in
    (last_context: no session was processed since, as a queued alert
    doesn't outlive the next session's run), the period still due. Its
    signal says so. Withdrawn because trades were recorded, a queued alert's
    decision stands: they may be its orders, placed from the page."""
    context = state.get("last_context")
    if not context or state.get("last_processed_session") != message.get("session"):
        return
    state["undecided"] = context
    if context.get("last_period") is None:
        state.pop("last_decision_period", None)
    else:
        state["last_decision_period"] = context["last_period"]
    note = (f"These orders were withdrawn before their email went out: "
            f"{_NOT_SENT['unfunded']}. The next close decides again.")
    for key, report in (("last_report_meta", state.get("last_report")),
                        ("last_alert", (state.get("last_alert") or {}).get("report"))):
        if report and _carries(state, key, message) and note not in report.get("notes", []):
            report.setdefault("notes", []).append(note)


def _arm_fills(state: dict, fills: dict) -> None:
    """Arm auto-record with a delivered alert's orders. Batches are booked in
    the order they were traded: one still waiting for its fill session's
    closes keeps its place, and a newer alert's fills queue behind it."""
    batches = {b["alert_session"]: b
               for b in [state.get("pending_fills"), *state.get("queued_fills", [])] if b}
    batches[fills["alert_session"]] = fills
    first, *rest = (batches[k] for k in sorted(batches))
    state["pending_fills"] = first
    if rest:
        state["queued_fills"] = rest
    else:
        state.pop("queued_fills", None)


def _carried_by(message: dict, report: dict | None) -> bool:
    """Whether ``message``, an email queued before reports had ids, is
    ``report``'s: its session and kind, and the orders it carries where it
    carries any (_carried_orders: older code's recompute could save other
    orders for the same session)."""
    if not (report and report.get("session") == message.get("session")
            and report.get("kind") == message.get("kind")):
        return False
    orders = _carried_orders(message)
    return orders is None or orders == _order_set(report.get("trades"))


def _carries(state: dict, key: str, message: dict) -> bool:
    """Whether ``message`` is the email of the saved signal at ``key``
    (last_report_meta: the latest report; last_alert: the last alert): its
    report id says — one queued before reports had ids, _carried_by."""
    meta = state.get(key) or {}
    if message.get("report_id"):
        return meta.get("id") == message["report_id"]
    return _carried_by(
        message, state.get("last_report") if key == "last_report_meta" else meta.get("report"))


def _put_back(state: dict) -> bool:
    """Whether the latest report is the last alert's orders put back by a
    recompute that code before 214cc1f saved as not emailed, under an id of
    their own: they read as the alert's email (and the next run gives them
    its status, as judged, and id: _older_records)."""
    meta, alert = state.get("last_report_meta") or {}, state.get("last_alert") or {}
    report, issued = state.get("last_report") or {}, alert.get("report") or {}
    return bool(meta.get("email") == "recomputed" and issued
                and report.get("session") == issued.get("session")
                and report.get("kind") == issued.get("kind")
                and _orders(report.get("trades")) == _orders(issued.get("trades")))


def _email_carried(state: dict, report: dict) -> bool | None:
    """Whether the last trade alert email that went out for ``report``'s
    session carried its orders, where something says: the orders this
    version logs with it (_deliver: for its session and kind), else the
    batch auto-record is armed with for that session — older code armed it
    with the email's orders on delivery (_armed_on_delivery: the same orders
    say yes), or the first email versions with the orders they computed
    last, email or not (only other orders say anything — no). None: nothing
    says."""
    sent = _last_alert_email(state)
    orders = _order_set(report.get("trades"))
    if (sent.get("orders") is not None and sent.get("session") == report.get("session")
            and sent.get("kind") == report.get("kind")):
        return sorted(tuple(o) for o in sent["orders"]) == orders
    armed = [b for b in _batches(state) if b["alert_session"] == report.get("session")]
    if not armed:
        return None
    if _order_set(armed[0]["trades"]) != orders:
        return False
    return True if _armed_on_delivery(state, armed[0]) else None


def _armed_on_delivery(state: dict, batch: dict) -> bool:
    """Whether auto-record was armed with ``batch`` as an alert email went
    out, with the orders it carried: one with a ledger version was (7f23859
    on armed only on delivery, as this version does), and one of 1fd8331's
    fills, without one — but the first email versions armed every actionable
    report they computed, email or not. A batch without a version was armed
    on delivery (1fd8331's fills, by any code; or this version's, from an
    email's text: _arm_carried) if the latest report, saved before ledger
    versions (none with it: by the first email versions or 1fd8331) for its
    session and actionable, carries other orders: theirs would carry the
    batch's (a later version's recompute says nothing of it) — but for
    1fd8331's Recompute after the first email versions' (it armed nothing):
    their batch reads so then too, its orders whatever they computed last,
    and nothing tells the two apart — once that email went out: a batch for
    an alert whose email still waits in the retry queue (_its_batch) isn't
    armed until it goes out in time, as this version's."""
    if batch.get("ledger_version") is not None:
        return True
    pending = state.get("pending_email")
    if pending and _its_batch(state, pending) == batch["alert_session"]:
        return False
    report = state.get("last_report") or {}
    return bool((state.get("last_report_meta") or {}).get("ledger_version") is None
                and state.get("last_report_ledger_version") is None
                and report.get("session") == batch["alert_session"]
                and report.get("kind") in ("rebalance", "urgent") and report.get("trades")
                and _order_set(report["trades"]) != _order_set(batch["trades"]))


def _saved_status(state: dict, key: str) -> str | None:
    """The email status saved with the signal at ``key`` (last_report_meta,
    last_alert) — as older code's records read too. One it saved without
    a status (bbab40b to 7f23859 kept none) is "queued" while an email in the
    retry queue carries its orders (_carries). Else, if the last trade alert
    that went out was for its session and kind: "sent" if it carried its
    orders, "recomputed" if it carried others (_email_carried: these were
    computed after it, as a recompute here says of its own); nothing saying
    which, "sent" if it went out in the job that built them (_by_its_time —
    but the first email versions' Recompute retried the queue first, in its
    own job: orders it found then read so too, whatever that email
    carried), else "unconfirmed" — an alert for the session went out,
    carrying these orders or others. A
    "sent" older code marked without a report id — by session and kind
    alone: fcb279c's, 913c8b1's on a report saved without a meta, 3fb74c6's
    and 1379039's last alert taken from such a report — is only as sure as
    that: what the log and the batch say of it, as of one saved with none,
    or "sent" if they say nothing (no alert email logged for its session
    and kind) — but an alert's fcb279c marked, nothing else saying,
    "unconfirmed" (_kept_by_fcb279c): any alert email for its session and
    kind marked it, and it logged its own after the price refresh, the
    build and SMTP, and the one its Recompute retried from the queue at its
    start in the second it stamped the rebuild with — its log, one email
    long, may have moved on since (a check-in it marked carried no orders:
    "sent"). One with a report id is "sent" unless the batch armed
    as its session's alert email went out says that email carried other
    orders ("recomputed"): 57a45c1 to 913c8b1 marked one queued before
    report ids on the records of its session and kind, by those alone —
    and a rebuild of theirs that found the same orders kept the mark under
    an id of its own. A "recomputed" older code saved (_found_again) — other
    orders than the report before them, which may have been another
    Recompute's — is "queued" while the email in the retry queue carries
    them (_carries), and "sent" where the batch or the log says the email
    carried them (_email_carried): its Recompute found that email's orders
    again after others. Flagged too late or not: 7502033 to bbd97ee, reading
    no batch, flagged so as "recomputed" the orders their Recompute found
    again after the window, and 2a3a7fd to 9f1861d, reading it, as "sent" —
    whether they came too late is the flag's to say, or the log's
    (_older_records). Nothing saying, it stays. This version's own records
    carry a report id (a batch holds the orders their email carried), or
    were judged here (_older_records)."""
    meta = state.get(key) or {}
    report = (state.get("last_report") if key == "last_report_meta" else meta.get("report")) or {}
    if meta.get("email") is not None:
        if _found_again(state, key):
            pending = state.get("pending_email")
            if pending and _carries(state, key, pending):
                return "queued"      # that email still waits in the retry queue
            if _email_carried(state, report):
                return "sent"        # older code's Recompute back to the orders it carried
        if meta["email"] != "sent" or meta.get("judged"):
            return meta["email"]
        carried = _email_carried(state, report)
        if meta.get("id"):
            return "recomputed" if carried is False else "sent"
        if carried is not None:
            return "sent" if carried else "recomputed"
        if report.get("kind") in ("rebalance", "urgent") and _kept_by_fcb279c(state, key):
            return "unconfirmed"
        if not (sent := _alert_logged(state, report)):
            return "sent"
        return _by_its_time(sent, report)
    pending = state.get("pending_email")
    if pending and _carries(state, key, pending):
        return "queued"          # (one a recompute here saved before this read it so)
    if "email" in meta:
        return None              # saved with none: no email went out for it
    if not (sent := _alert_logged(state, report)):
        return None
    if (carried := _email_carried(state, report)) is not None:
        return "sent" if carried else "recomputed"
    return _by_its_time(sent, report)


def _alert_logged(state: dict, report: dict) -> dict | None:
    """The last trade alert email the log has, if it was for ``report``'s
    session and kind (both stamped)."""
    sent = _last_alert_email(state)
    if (report.get("generated_at") and sent.get("at")
            and sent.get("session") == report.get("session")
            and sent.get("kind") == report.get("kind")):
        return sent
    return None


def _kept_by_fcb279c(state: dict, key: str) -> bool:
    """Whether the signal at ``key`` is as fcb279c saved it: the one version
    that kept a last alert without a report id (later versions write the
    key, if only as None), or the latest report's meta it kept beside it,
    {"ledger_version", "email"} (2a3a7fd's, saved so as it took a report
    the first versions left as the alert, is beside a last alert with the
    key)."""
    meta = state.get(key) or {}
    if "id" in meta:
        return False
    return key == "last_alert" or (
        "ledger_version" in meta and "id" not in (state.get("last_alert") or {}))


def _found_again(state: dict, key: str) -> bool:
    """Whether the signal at ``key`` is a "recomputed" older code saved, not
    judged here — other orders than the report before them, which may have
    been another Recompute's: so they may be the very orders their
    session's alert email carried (_saved_status) — fcb279c's
    (_kept_by_fcb279c), or a last alert a later version saved under a report
    id: 57a45c1 to bbd97ee read no batch, nor 57a45c1 to 1379039 the retry
    queue, and every version to 1a68be1 took the reading of an fcb279c
    record with the same orders. The latest report's, if it holds the same
    orders, takes the alert's reading (_put_back). This version's own never
    carry the orders an email in the retry queue, the log or a batch says
    that email carried: a recompute here that finds them takes its status
    (_run_daily)."""
    meta = state.get(key) or {}
    return (meta.get("email") == "recomputed" and not meta.get("judged")
            and (key == "last_alert" or _kept_by_fcb279c(state, key)))


def _by_its_time(sent: dict, report: dict) -> str:
    """Whether an alert email older code logged for a report's session and
    kind, nothing else saying which orders it carried, carried the
    report's: "sent" if it went out in the job that built them — logged at
    their build's own second: bbab40b to 7f23859 logged the job's start,
    the time they stamped its report with — else "unconfirmed". fcb279c
    on logged when the email went out, after the build, and a tick that
    sent a queued email minutes after their Recompute logged it the same
    way: nothing they kept tells which job a send logged later was (nor
    fcb279c's, in that second: _saved_status)."""
    if datetime.fromisoformat(sent["at"]) == datetime.fromisoformat(report["generated_at"]):
        return "sent"
    return "unconfirmed"


def _older_records(state: dict, quiet: bool = False) -> None:
    """Bring what older code saved of the latest alert into this version's
    shape, before a recompute replaces it or the retry queue's outcome lands
    on it (``quiet``: the page's reading, nothing logged — the run logs what
    it changes). A "sent" older code marked without a report id is judged once,
    while the log and the batch say what they do (_saved_status), and kept
    so (judged) — and one with an id, if the batch says its email carried
    others; and a "recomputed" older code saved (_found_again), if they say
    its email carried those orders (its Recompute found them again after
    others): sent — read as queued, unjudged, while the email in the retry
    queue carries them (its outcome lands on it). An
    email older code sent after its Recompute replaced the
    orders it carried (cash added) left them on no saved alert (57a45c1 to
    913c8b1's Recompute back to them after it, on the latest report only):
    the batch it armed on delivery holds them, and if the log says it went
    out in their window, they're the alert, "sent" (_delivered_alert), as
    when this version sends one older code queued. Older code saved no last alert
    (bbab40b to 7f23859): the latest report, if its trade alert went out,
    may have — an alert email for its session went out, carrying it or
    others ("unconfirmed": never pre-selected) — or still waits in the retry
    queue, is that alert — kept as this version keeps its own, so a
    recompute that finds other orders leaves its orders on the page — and
    its signal's status is saved as the alert's: once the batch that said
    it goes, they still read alike; one that isn't keeps the status it reads
    too, if any (none says nothing yet: an email older code queued, sent
    from here, may). Its orders put back by a recompute, saved as not
    emailed by code before 214cc1f, take the alert's email, as judged,
    and id (_put_back). Orders older code's Recompute found again after the
    email that carried them went out, saved as the latest report only,
    beside an alert with others — no alert took them: 57a45c1 to c301356
    sent that email after its window — read sent, judged, where the batch
    or the log says the email carried them, and too late to place (noted
    so) if the log says it went out after their window. And whether orders
    older code saved came too late to place is judged once, while its email
    log says when their email went out (_older_late), and kept with the
    alert — and an alert kept as too late, though the log says the email that
    carried them went out in their window (7502033 to 9f1861d flagged so the
    orders older code emailed in time, found again by their Recompute after
    the window), was offered in time: sent, and the note kept with them
    (066d733 on), that they came too late to place, goes. Orders that read too
    late aren't auto-record's to book — this version arms none such — so the
    batch older code armed with them goes: the last alert's, judged so or kept
    (older code's flag, or this version's: a recompute here past the window
    that found the orders older code emailed again, nothing saying when that
    email went out — its own alerts armed none that came too late), or those
    of the latest report older code saved (no email status) though it isn't
    that alert — and every batch armed for the session of an alert email that
    went out after its window, whatever its orders (_drop_batches), the orders
    that email carried kept in the log where the batch armed as it went out
    says (_armed_on_delivery, _email_carried). This version's own records it
    leaves as they are."""
    _drop_unsent_batches(state, quiet)
    meta = state.get("last_report_meta") or {}
    if (meta.get("email") == "unconfirmed" and meta.get("judged") and not meta.get("id")
            and (state.get("last_report") or {}).get("kind") not in ("rebalance", "urgent")):
        # fcb279c's "sent" on a check-in, judged by 4af1538 as an alert's
        # (_saved_status): as fcb279c saved it, to be judged below
        meta["email"] = "sent"
        del meta["judged"]
    for key in ("last_alert", "last_report_meta"):
        meta = state.get(key)
        if not meta or meta.get("judged"):
            continue
        if meta.get("email") == "sent":
            email = _saved_status(state, key)
            if not meta.get("id") or email != "sent":   # (a report id's: as a batch says)
                meta.update(email=email, judged=True)
        elif meta.get("email") == "recomputed" and _saved_status(state, key) == "sent":
            meta.update(email="sent", judged=True)      # found again: as the batch says
    _delivered_alert(state, quiet)
    report = state.get("last_report")
    if (not state.get("last_alert") and report and report.get("trades")
            and report.get("kind") in ("rebalance", "urgent")
            and (email := _saved_status(state, "last_report_meta")) in ISSUED):
        meta = state.get("last_report_meta") or {
            "ledger_version": state.get("last_report_ledger_version")}
        state["last_alert"] = {"report": report, "ledger_version": meta.get("ledger_version"),
                               "email": email, "id": meta.get("id"), "judged": True}
        state["last_report_meta"] = {**meta, "email": email, "judged": True}
    alert = state.get("last_alert")
    issued = (alert or {}).get("report") or {}
    if (alert and alert.get("id") and alert.get("late") and issued.get("trades")
            and _email_carried(state, issued) and _emailed_late(state, issued) is False):
        # kept as too late — 7502033 to 9f1861d flagged the orders older
        # code emailed in time, found again by their Recompute after the
        # window, not on their list — though the email the log says went out
        # in their window carried them (the batch armed as it went out holds
        # them, or the log's own orders): offered in time, sent. The note
        # they kept with them (066d733 on), that they came too late to
        # place, goes too — and from the latest report, if it's theirs
        alert.update(email="sent", judged=True, late=False)
        for saved in (issued, report or {}):
            if saved.get("notes") and (saved.get("session"), saved.get("kind"),
                                       _orders(saved.get("trades"))) == (
                    issued["session"], issued.get("kind"), _orders(issued["trades"])):
                saved["notes"] = [n for n in saved["notes"] if "came too late to place" not in n]
    if _put_back(state):
        # the alert's email as judged, if it was: read afresh, "sent" could
        # turn unconfirmed once the batch that said so goes
        state["last_report_meta"].update(email=alert.get("email"), id=alert.get("id"),
                                         **({"judged": True} if alert.get("judged") else {}))
    meta = state.get("last_report_meta") or {}
    if (meta.get("email") == "recomputed" and meta.get("id") and not meta.get("judged")
            and report and report.get("trades") and _email_carried(state, report)):
        # older code's Recompute back to the orders its email carried, saved
        # as the latest report only, beside an alert with others: no alert
        # took them (57a45c1 to c301356 sent that email after its window) —
        # sent, and too late to place if the log says it went out so
        meta.update(email="sent", judged=True)
        if _emailed_late(state, report) and not any(
                "came too late to place" in n for n in report.get("notes") or []):
            report.setdefault("notes", []).append(_too_late_note(report["session"], False))
    older = report if report and "email" not in (state.get("last_report_meta") or {}) else None
    if older is not None and (email := _saved_status(state, "last_report_meta")) is not None:
        # its email's status (older code kept none) judged once — while the
        # batch older code armed as an email went out, which may go below
        # (or be booked), says what it does — and kept, as the alert's is.
        # None — no alert email logged for its session — says nothing yet:
        # the email older code queued, sent by this version, may say more
        meta = state.get("last_report_meta") or {
            "ledger_version": state.get("last_report_ledger_version")}
        state["last_report_meta"] = {**meta, "email": email, "judged": True}
    sent = _last_alert_email(state)
    late_email = bool(sent.get("at") and sent.get("session") and datetime.fromisoformat(
        sent["at"]) > alert_deadline(sent["session"], sent.get("kind")))
    armed = [b for b in _batches(state) if b["alert_session"] == sent.get("session")]
    if late_email and sent.get("orders") is None and armed and _armed_on_delivery(
            state, armed[0]):
        # the orders that email carried, which only the batch armed as it went
        # out says (older code logged none): the log keeps them, as this
        # version's own, once that batch goes below (_email_carried — a
        # recompute here that finds them again reads them sent). The first
        # email versions' batch beside 1fd8331's Recompute reads as armed so
        # too (_armed_on_delivery): its orders are kept, though that email
        # may not have carried them
        state["last_alert_email"] = {**sent, "orders": _order_set(armed[0]["trades"])}
    # an alert with a report id that says whether it came too late — this
    # version's, and older code's from 066d733 on — isn't judged again (but
    # by an email the log says carried it in its window: above); one
    # 57a45c1 to e59ec07 saved has an id, and says nothing of it (7502033's,
    # only if they did). Orders that read too late, judged or kept — older
    # code's flag, or this version's (a recompute here past the window that
    # found the orders older code emailed again, nothing saying when that
    # email went out) — aren't auto-record's to book (the page says so
    # beside them): the batch armed with them goes
    for record in (alert, {"report": older} if older else None):
        saved = (record or {}).get("report") or {}
        if not saved.get("trades"):
            continue
        if not (record is alert and alert.get("id") and "late" in alert):
            # (on the last alert: judged once, while the log says)
            record["late"] = (record["late"] if "late" in record
                              else _older_late(state, saved, record.get("email")))
        if record["late"]:
            _drop_batches(state, saved["session"], _order_set(saved["trades"]), quiet)
    if late_email:
        _drop_batches(state, sent["session"], quiet=quiet)


def _drop_batches(state: dict, session: str, orders: list[tuple] | None = None,
                  quiet: bool = False) -> None:
    """Drop the batches armed for ``session`` with these ``orders``
    (_order_set): their orders came too late to place (_older_records). Or,
    none given — its alert email went out after its window — every batch
    armed for it: one armed as that email went out (_armed_on_delivery: with
    a ledger version, or 1fd8331's fills, without — though a later
    version's Recompute beside it says nothing of which), or one the first
    email versions armed with the orders they computed last, email or not —
    or one an earlier email armed in time, where older code's forced run
    (`pfm daily --force`) sent a second one late: 1fd8331 armed nothing
    after the close, but nothing tells its batch from the first versions',
    armed with what the forced run found (the late orders, or, found the
    same, the very ones the first email carried in time). Its orders came
    too late to place, or no email carried them in time — but for that
    last."""
    kept = [b for b in _batches(state)
            if not (b["alert_session"] == session
                    and (orders is None or _order_set(b["trades"]) == orders))]
    if len(kept) < len(_batches(state)):
        if not quiet:
            log.warning("dropping the auto-record batch older code armed for the %s alert: "
                        "its orders came too late to place", session)
        _keep_batches(state, kept)


def _delivered_alert(state: dict, quiet: bool = False) -> None:
    """The orders of the last alert email that went out, in their window (as
    the log says: _emailed_late), are the alert on the page if the last
    alert doesn't carry them, and the batch auto-record was armed with as it
    went out holds them (_armed_on_delivery): older code sent it after its
    Recompute, cash added, replaced the report — and, from fcb279c, the
    last alert — it carried, and kept no record of them but that batch (the
    log's orders, where this version or bc245b5 on logged them, agreeing);
    or 57a45c1 to 913c8b1 sent it from their retry queue after their
    Recompute had saved others as the last alert, marking those sent, and
    their Recompute back to the email's orders after it saved them as the
    latest report only (it reads as the alert's: _put_back). Not over a
    newer alert, nor one issued for the session (ISSUED, as judged): a saved
    signal of older code's, with other orders, is a recompute's. No last
    alert saved (bbab40b to 7f23859), the latest report that carries them
    is made the alert (_older_records). A note older code kept with the
    latest report that carries them, that they came too late to place
    (066d733 to 913c8b1's Recompute back to them after the window), goes:
    their email carried them in it."""
    sent = _last_alert_email(state)
    session, kind = sent.get("session"), sent.get("kind")
    if not (session and sent.get("at")) or datetime.fromisoformat(
            sent["at"]) > alert_deadline(session, kind):
        return
    issued = (state.get("last_alert") or {}).get("report") or {}
    if issued.get("session", "") > session or (
            issued.get("session") == session and _saved_status(state, "last_alert") in ISSUED):
        return
    logged = sent.get("orders")
    shown = issued if state.get("last_alert") else state.get("last_report") or {}
    for batch in _batches(state):
        orders = _order_set(batch["trades"])
        if (batch["alert_session"] != session or not _armed_on_delivery(state, batch)
                or (logged is not None and sorted(tuple(o) for o in logged) != orders)):
            continue
        if not (shown.get("session") == session and _order_set(shown.get("trades")) == orders):
            if not quiet:
                log.warning("the %s alert's email carried orders the saved alert doesn't (an "
                            "earlier version's recompute replaced them): they're the alert",
                            session)
            _adopt_as_alert(state, session, kind, batch["trades"], batch.get("ledger_version"),
                            _computed_at(state, batch))
            # older code's Recompute back to them after the window (066d733
            # to 913c8b1) noted on the latest report that they came too late
            # to place: their email carried them in it — the note goes
            report = state.get("last_report") or {}
            if report.get("notes") and (report.get("session"), report.get("kind"),
                                        _order_set(report.get("trades"))) == (session, kind, orders):
                report["notes"] = [n for n in report["notes"] if "came too late to place" not in n]
        return


def armed_with(state: dict, session: str, trades) -> bool:
    """Whether auto-record is armed for ``session`` with these orders: older
    code could arm it with others than the alert the page shows."""
    return _armed_batch(state, session, trades) is not None


def _armed_batch(state: dict, session: str, trades) -> dict | None:
    """The batch auto-record is armed with for ``session`` with these
    orders, if any."""
    return next((b for b in _batches(state) if b["alert_session"] == session
                 and _order_set(b["trades"]) == _order_set(trades)), None)


def recorded_since_computed(services: Services, state: dict, session: str, trades) -> bool:
    """Whether trades were recorded since the orders of an alert saved
    before ledger versions were computed, as auto-record's run reads it
    (_changed_since): by the batch armed with them (its note says when),
    else by these orders (a report that carries them, or their session's
    close)."""
    batch = _armed_batch(state, session, trades) or {"alert_session": session,
                                                     "trades": trades}
    return _changed_since(services, state, batch) is not None


def _mark_email(state: dict, message: dict, status: str) -> None:
    """Record an email's outcome on the saved signal(s) it belongs to (the
    latest report, the last alert), so the dashboard says what really went
    out — not whatever the newest email in the log happens to be."""
    for key in ("last_report_meta", "last_alert"):
        if _carries(state, key, message):
            meta = state.get(key) or {}
            meta["email"] = status
            state[key] = meta


def _retry_deadline(message: dict) -> datetime:
    """Until when an email waiting in the retry queue is retried: a trade
    alert's orders' deadline, worked out afresh (alert_deadline: one queued
    by older code says the close); anything else's own (queued before
    deadlines were stored: two days from when it was)."""
    if _priority(message) == 3 and message.get("session"):
        return alert_deadline(message["session"], message.get("kind"))
    return datetime.fromisoformat(message.get("deadline") or _iso(
        datetime.fromisoformat(message["queued_at"]) + NON_TRADE_EMAIL_TTL))


def _dropped_why(services: Services, state: dict, message: dict) -> str | None:
    """Why the next run drops a trade alert waiting in the retry queue
    unsent, if it will, as _flush_pending_email decides it: "withdrawn" —
    trades were recorded since it was computed ("withdrawn_since_close":
    since its session closed, for one older code queued without noting
    when its orders were computed) — or "unfunded": the cash no longer
    covers its buys (_obsolete: said first, as the run does, so one past
    its deadline reads withdrawn once you act on it before that run); or
    "expired": its orders' deadline has passed. None is booked nor checked
    by auto-record."""
    if stale := _obsolete(services, state, message):
        return stale[0]
    if _priority(message) == 3 and _now() > _retry_deadline(message):
        return "expired"
    return None


def email_now(services: Services, state: dict, key: str) -> str | None:
    """The email outcome of the saved signal at ``key``, as the page says it
    now: one still queued is withdrawn once you acted on its orders
    (withdrawn_since_close: one older code queued, once trades were
    recorded after its session closed), unfunded once the cash no longer
    covers its buys, or expired once their deadline passed — the next run
    drops it unsent (_dropped_why: a trade alert only); one no longer in
    the retry queue was dropped from it
    (_deliver: older code left it said to be queued). Older
    code's records read as _saved_status says; the last alert's orders put
    back by a recompute, as the alert (_put_back)."""
    if key == "last_report_meta" and _put_back(state):
        key = "last_alert"
    email = _saved_status(state, key)
    pending = state.get("pending_email")
    if email != "queued":
        return email
    if not (pending and _carries(state, key, pending)):
        return "dropped"
    return _dropped_why(services, state, pending) or email


def _send_or_queue(state: dict, subject: str, text: str, html: str | None,
                   clock, kind: str, session: str | None = None,
                   fills: dict | None = None, report_id: str | None = None,
                   holds: list[str] | None = None,
                   waits_for_you: bool = False,
                   services: Services | None = None) -> str | None:
    """Send now or queue for retry. Returns the subject when sent. Unconfigured
    email is not an error (and arms nothing: no alert reached anyone).
    ``clock`` is the running job clock, and a trade alert is checked against
    the ledger (``services``) and its deadline last before SMTP (_deliver)."""
    if not notify.configured():         # (may ask the keychain: _deliver reads the clock after)
        return None
    now = clock()
    deadline = (alert_deadline(session, kind) if fills and session
                else now + NON_TRADE_EMAIL_TTL)
    message = {"subject": subject, "text": text, "html": html, "kind": kind,
               "session": session, "queued_at": _iso(now), "deadline": _iso(deadline),
               "fills": fills, "report_id": report_id, "holds": holds}
    if waits_for_you:     # a hold's reminder: it keeps its own once-a-day clock
        message["waits_for_you"] = True
    return subject if _deliver(state, message, clock, services) else None


def _flush_pending_email(services: Services, state: dict, clock,
                         may_send: bool) -> None:
    """Retry the email waiting in the queue — a trade alert only while its
    orders are still yours to place, and fundable (_obsolete), and until
    their deadline (alert_deadline: one queued by older code says the
    close), on the running job clock: both checked here, and by _deliver
    again immediately before SMTP. A check that can't be made here (a
    ledger read failing) is a send that failed: counted on it, which waits
    in the queue to its deadline, and the run goes on."""
    pending = state.get("pending_email")
    if not pending:
        return
    try:
        stale = _obsolete(services, state, pending)
    except Exception as exc:  # noqa: BLE001 — whatever stops the check, as in _deliver
        log.warning("couldn't check %r before retrying it, will retry: %s",
                    pending["subject"], exc)
        pending["error"] = str(exc)
        pending["attempts"] = int(pending.get("attempts", 0)) + 1
        stale, may_send = None, False
    if stale:
        # you acted on these orders, or their buys don't fit the cash:
        # withdrawn, unsent and unarmed, paused or not — first, so one found
        # late says so (as the page has since), not that it expired. Like
        # any alert that didn't reach you in time, auto-record neither books
        # nor checks it: nothing waits for what you recorded, as with it off
        _withdraw(state, pending, *stale)
    else:
        deadline = _retry_deadline(pending)       # orders: worked out afresh
        if clock() > deadline:
            # still decided: its orders were on the page in time (the run
            # that built it judged that), and you may have placed them
            log.warning("dropping expired pending email: %s", pending["subject"])
            state.pop("pending_email")
            _mark_email(state, pending, "expired")
            _drop_its_batch(state, pending)
            return
        if may_send and notify.configured():  # honour send=False and paused alerts
            pending["deadline"] = _iso(deadline)
            _deliver(state, pending, clock, services)
    if pending.get("withdrawn") == "unfunded":
        # (withdrawn because trades were recorded, its decision stands: its
        # orders were on the page in time, and those may be them)
        _decided_nothing(state, pending)


def _its_batch(state: dict, message: dict) -> str | None:
    """The session of the batch older code armed that a trade alert waiting
    in the retry queue takes with it when it is dropped unsent, if any: one
    without a ledger version, for its session. The first email versions
    armed auto-record with an alert's orders when they computed them, email
    or not — and one of theirs stays beside the email a later version's
    `pfm daily --force` queued in its place, with fills (from 1fd8331 on,
    they armed only on delivery). Not if an alert email for that session
    went out before: they emailed a recompute too, re-arming its orders, and
    the first reached you (1fd8331's batch, armed as it went out, reads the
    same: once older code's log moved past that email, nothing tells the
    batch from theirs, and it goes too — withdrawn, where the log says no
    such email went out: _withdraw)."""
    if _priority(message) != 3:
        return None
    session = message.get("session")
    if _last_alert_email(state).get("session") == session:
        return None
    batches = [state.get("pending_fills"), *state.get("queued_fills", [])]
    return session if any(b and b["alert_session"] == session
                          and b.get("ledger_version") is None for b in batches) else None


def armed_alerts(state: dict) -> set[str]:
    """The sessions of the alerts auto-record is armed with, as the page
    says it: not a batch older code armed for an alert whose email still
    waits in the retry queue (_its_batch) — like one this version queues, it
    is armed only once the email goes out in time, and goes with it
    otherwise."""
    armed = {b["alert_session"]
             for b in [state.get("pending_fills"), *state.get("queued_fills", [])] if b}
    pending = state.get("pending_email")
    if pending and (session := _its_batch(state, pending)):
        armed.discard(session)
    return armed


def _drop_its_batch(state: dict, message: dict) -> None:
    """Drop the batch a trade alert dropped unsent takes with it (_its_batch):
    like one this version queues, it was never to be armed."""
    session = _its_batch(state, message)
    if session is None:
        return
    log.warning(_DROPPING_UNSENT, session)
    _keep_batches(state, [b for b in _batches(state)
                          if not (b["alert_session"] == session
                                  and b.get("ledger_version") is None)])


_DROPPING_UNSENT = ("dropping the auto-record batch older code armed for the %s alert: its "
                    "email went unsent, and the email log names no alert email for it")


def _log_stops_before(state: dict, session: str) -> bool:
    """Whether the email log shows that no alert email for ``session`` went
    out: it logs no email; or the last it logs went out for an earlier
    session — once an alert for a session goes out, the retry queue keeps
    no email for an earlier one (the first email versions and 1fd8331
    emptied their one slot on any send; from 7f23859 on, a trade alert
    takes those with it: _supersedes), and no later run makes one; or,
    naming no session (a problem report, a reconciliation notice), the
    last went out before that session closed."""
    sent = state.get("last_email")
    if not sent:
        return True
    if sent.get("session") is not None:
        return sent["session"] < session
    return datetime.fromisoformat(sent["at"]) < _closed(session)


def _drop_unsent_batches(state: dict, quiet: bool = False) -> None:
    """Drop the batch older code armed for an alert whose email went
    unsent, which older code left (this version's retry takes it with the
    email: _drop_its_batch, _withdraw). A saved signal of its session — the
    last alert's, or the latest report's — says an email for it went
    unsent ("expired", its deadline passed; withdrawn, WITHDRAWN: its
    orders acted on, or their buys unfunded), or one waits in the retry
    queue in the alert's place, and:

    - the email log stops before the session (_log_stops_before): no alert
      email for it went out, whatever email the signal is of — a forced
      run's check-in that took the alert's place in older code's one slot,
      then expired over a weekend, say;
    - or a trade alert's signal says expired or unfunded, and no alert
      email for the session is logged (_last_alert_email): once older
      code's log moved past one that went out in time (a check-in a forced
      run emailed for the session, say), nothing tells the batch from one
      whose orders no email carried, and it goes too.

    Older code left that batch for auto-record to book, or to hold for you
    to reconcile, though no email may have carried its orders: the first
    email versions' own email (expired, fcb279c to e015f5a; withdrawn,
    214cc1f to e015f5a: 913c8b1 on took it with the email), or 1fd8331's in
    its place, with fills (expired, fcb279c to 5f877e3; withdrawn, e59ec07
    to 5f877e3; unfunded, 1379039 to 5f877e3). Withdrawn — trades recorded
    since — where the log names the session, it stays: the close holds it
    for you to reconcile, as an alert email for it may have gone out. A
    check-in's signal where the log names the session says nothing of the
    alert's: one that expired over a weekend leaves the batch to the close.
    (A Recompute of theirs that found other orders after that — or a hold,
    before or after it, with no alert of their own saved — left nothing to
    say so, nor did older code that dropped the email without a mark; nor
    does a check-in of the session's that went out, logged in the alert's
    place: that batch is still booked.)"""
    alert = state.get("last_alert") or {}
    saved = [(record.get("email"), report) for record, report in (
                 (alert, alert.get("report") or {}),
                 (state.get("last_report_meta") or {}, state.get("last_report") or {}))]
    unsent = {report.get("session") for status, report in saved
              if status in ("expired", *WITHDRAWN)}
    pending = state.get("pending_email") or {}
    if _priority(pending) != 3:                  # an email in the alert's place
        unsent.add(pending.get("session"))
    gone = {session for session in unsent - {None} if _log_stops_before(state, session)}
    gone |= {report.get("session") for status, report in saved
             if status in ("expired", "unfunded")
             and report.get("kind") in ("rebalance", "urgent")}
    gone -= {None, _last_alert_email(state).get("session")}
    for session in sorted(gone):
        kept = [b for b in _batches(state)
                if not (b["alert_session"] == session and b.get("ledger_version") is None)]
        if len(kept) == len(_batches(state)):
            continue
        if not quiet:
            log.warning(_DROPPING_UNSENT, session)
        _keep_batches(state, kept)


def _email_clock(waits_for_you: bool) -> str:
    """The state key of an "error" email's once-a-day clock. A hold's daily
    reminder keeps its own: a failure report the same day (a refit failing
    every day, say) doesn't take its place, nor it a failure report's."""
    return "last_hold_reminder_at" if waits_for_you else "last_error_email_at"


def _record_failure(state: dict, what: str, exc: Exception, clock,
                    may_send: bool, holds: list[str] | None = None,
                    waits_for_you: bool = False) -> None:
    """Record what stops the job and email it at most once a day (by the
    calendar, from 6 am; the first failure report at once). ``clock`` is the
    running job clock, not the job's start: the failure counts when it is
    found (now), so a job that ran past midnight (a Mac asleep mid-job, a
    long refit) reports it as the new day's — and its report's once-a-day
    clock starts when the report goes out (_deliver). With ``waits_for_you``
    it is no failure but a stop only you can end (orders on hold): no retry
    clears it, and it says so — on its own daily clock."""
    now = clock()       # when it was found
    if waits_for_you:
        error = str(exc)
        state["last_error"] = {"at": _iso(now), "what": what, "error": error,
                               "waits_for_you": True}
        subject = f"[PFM] Waiting for you: {what}"
        text = (f"{error[:1].upper()}{error[1:]}.\n\n"
                "This doesn't clear by itself: it waits for you, and orders resume with "
                "the next run after you settle it. Run `pfm status` for details.")
    else:
        error = f"{type(exc).__name__}: {exc}"
        state["last_error"] = {"at": _iso(now), "what": what, "error": error}
        subject = f"[PFM] Problem: {what} failed"
        text = (f"The portfolio manager's {what} failed at {_iso(now)}:\n\n{error}\n\n"
                "It will keep retrying automatically. Logs: data/logs/. "
                "Run `pfm status` for details.")
    last = state.get(_email_clock(waits_for_you))
    # once a day by the calendar, from the first run after 6 am: 20 hours
    # apart, each would come earlier than the last — at night, two on one
    # date. The first failure report goes at once ("loud failures")
    due = ((last is None and not waits_for_you)
           or (now.time() >= MORNING and (last is None or _day(last) < now.date())))
    # a report about holds goes with them: settled, it is never sent. Its
    # clock starts when it goes out (_deliver)
    if may_send and due:
        _send_or_queue(state, subject, text, None, clock, "error", holds=holds,
                       waits_for_you=waits_for_you)


def _day(at: str) -> date:
    """The day (in New York) of a stored time."""
    return datetime.fromisoformat(at).astimezone(ET).date()


def _the_next_morning(expected: date, now: datetime) -> bool:
    """The expected session closed the evening before (or earlier): what
    still blocks it is worth an email now."""
    return now - datetime.combine(expected, time(16, 0), tzinfo=ET) > STALE_CLOSE_ALERT


def _closing_data_overdue(state: dict, expected: date, clock, may_send: bool,
                          detail: str, what: str = "closing-price download") -> None:
    """Keep retrying quietly; once the session is still blocked the next
    morning (on the running job clock), record it as a failure (emailed at
    most once a day)."""
    if _the_next_morning(expected, clock()):
        _record_failure(state, what, RuntimeError(detail), clock, may_send)


def _snapshot(services: Services, session: str) -> None:
    """The session's value for the equity curve, and the cash it counted:
    less what's owed (portfolio_summary), below $0 while anything is."""
    try:
        summary = services.portfolio_summary()
        if summary["total_value"] > 0:
            services.ledger.record_snapshot(
                session, float(summary["total_value"]),
                float(summary["cash"]) - float(summary.get("cash_owed") or 0.0))
    except Exception:  # a snapshot must never break alerting
        log.exception("snapshot failed")


def auto_record_enabled(services: Services) -> bool:
    return services.ledger.get_setting("auto_record_fills", "0") == "1"


def _auto_record_fills(services: Services, state: dict, session: str) -> list[dict]:
    """Opt-in: book *delivered* alerts' trades as filled at the next close.

    Armed only when the alert email went out before its deadline
    (alert_deadline: for a rebalance, the end of the window it names; see
    _deliver; never for one withdrawn — first send or retry — or expired
    unsent). Batches are booked oldest first: one waiting for a missing
    fill-session close keeps a newer alert's fills queued behind it — they
    were traded after it, and each is planned against the ledger the
    earlier ones leave. Returns what happened to each batch it settled or
    kept.
    """
    done = []
    while (pending := state.get("pending_fills")) and session > pending["alert_session"]:
        queue = state.get("queued_fills", [])
        if not auto_record_enabled(services):   # off: armed batches are dropped, quietly —
            # but a batch the page still says is waiting gets that line replaced
            waiting = {r["alert_session"] for r in state.get("last_auto_records", [])
                       if r.get("waiting")}
            for b in [pending, *queue]:
                if b["alert_session"] in waiting:
                    _remember(state, done,
                              _outcome(state, b["alert_session"], skipped="auto-record is off"))
            state.pop("pending_fills")
            state.pop("queued_fills", None)
            break
        # the queue stays in state until this batch is settled: an error while
        # booking it (a locked database, say) loses nothing — the run retries
        info = _book_fills(services, state, pending, session, queue)
        _remember(state, done, info)        # at once: a later batch's error can't lose it
        if _holdings_unknown(info):
            _hold_for_reconciliation(services, state, info, pending)
        if info.get("waiting"):             # kept: the missing close may still come
            break
        if queue:                           # settled: the next alert's fills move up
            state["pending_fills"] = queue[0]
            if queue[1:]:
                state["queued_fills"] = queue[1:]
            else:
                state.pop("queued_fills")
        else:
            state.pop("pending_fills")
    return done


def _booked_key(alert: str) -> str:
    """The ledger setting that says auto-record booked this alert's fills —
    written in the booking's own transaction."""
    return f"auto_record_booked:{alert}"


def _carried(state: dict, keys) -> None:
    """Outcomes that needed you, now delivered by email: no longer pending."""
    left = [o for o in state.get("auto_record_unreported", [])
            if f"auto-record:{o['alert_session']}" not in keys]
    if left:
        state["auto_record_unreported"] = left
    else:
        state.pop("auto_record_unreported", None)


def _left_to_you(outcome: dict) -> bool:
    """A batch auto-record didn't book, which you may have to enter yourself."""
    return bool(outcome.get("skipped")) and outcome["skipped"] not in _SETTLED


def recorded_key(alert: str) -> str:
    """The ledger setting Record as executed writes — in the fills' own
    transaction — for the alert whose orders it recorded: whichever legs you
    ticked were made, the rest weren't, so auto-record leaves that alert be
    (if nothing else changed the ledger first, or a record with your
    brokerage's cash came after it: _recorded). It doesn't settle a hold:
    fills entered otherwise moved no cash."""
    return f"alert_recorded:{alert}"


def legs_key(alert: str) -> str:
    """The ledger setting listing the alert's legs recorded as executed —
    each order the Execution page marks done — written with the fills, in
    their transaction: symbol, side, shares, price, the fills' date, and the
    ledger versions its record took the trades from and to (``from``,
    ``through``). It only
    shows which orders were recorded: auto-record reads the marker
    (recorded_key), never this."""
    return f"alert_legs:{alert}"


def _legs(raw: str | None) -> list[dict]:
    """A legs_key list as written (unreadable: none)."""
    try:
        legs = json.loads(raw) if raw else []
    except ValueError:
        return []
    return [leg for leg in legs if isinstance(leg, dict)] if isinstance(legs, list) else []


def recorded_legs(ledger, alert: str, since: int | None = None) -> list[dict]:
    """The alert's legs recorded as executed (legs_key), in the order they
    were booked, without their ledger versions — those recorded after
    version ``since``, the one the alert's orders were computed at: orders
    recomputed for the same session after a leg was recorded are another
    set, none of them executed yet."""
    return [{k: v for k, v in leg.items() if k not in ("from", "through")}
            for leg in _legs(ledger.get_setting(legs_key(alert)))
            if since is None or leg.get("through", 0) > since]


def recorded_otherwise(ledger, alert: str, since: int, current: int) -> bool:
    """Whether fills were recorded since the alert's orders were computed (at
    ledger version ``since``) other than its legs recorded as executed (the
    Portfolio page, an import, a sync, auto-record): the legs' records,
    each from the version it started at to the one it left, must cover every
    version from ``since`` to ``current`` — a gap before, between or after
    them is something else, as is a leg that didn't note where it started."""
    spans = sorted({(leg.get("from"), leg["through"])
                    for leg in _legs(ledger.get_setting(legs_key(alert)))
                    if isinstance(leg.get("through"), int) and leg["through"] > since},
                   key=lambda span: span[1])
    at = since
    for start, through in spans:
        if start != at:
            return True
        at = through
    return at != current


# what a chain of records for an alert can't vouch for the cash on, the most
# telling first (_unknown_why says it): the ledger changed otherwise too since
# the alert; part of it was recorded by older code, whose records say neither
# what else changed the ledger nor what cash they left; a record moved no cash
_GAPS = ("otherwise", "older", "no cash")


def _worse(gap, other):
    """The more telling of two gaps (False: neither)."""
    return min((g for g in (gap, other) if g), key=_GAPS.index, default=False)


def _mark(raw: str | None) -> dict | None:
    """A Record as executed marker (recorded_key), or None: none, or one
    older code wrote (the fills' date alone)."""
    try:
        mark = json.loads(raw) if raw else None
    except ValueError:
        return None
    return mark if isinstance(mark, dict) else None


# an average fill price is shown to the cent: the cash a fill moved is known to
# half a cent a share (a shortfall within that, for an alert's fills, is rounding)
FILL_ROUNDING = 0.005


# the cash revision of an alert that carries none (older code saved it) or the
# state no longer holds: before any (Ledger.cash_set_version is 0 or more)
UNKNOWN_CASH_VERSION = -1


def alert_cash_version(state: dict, alert: str) -> int:
    """The cash revision (Ledger.cash_version) an alert's orders were
    computed at, as the run saved it with them (the last alert, or its armed
    batch). An alert older code saved carries none, and older code counted
    no set of the cash: a balance it saved after that alert (your
    brokerage's, its fills in it) can't be told from one saved before it, so
    the alert reads as computed before any revision (UNKNOWN_CASH_VERSION):
    any balance may have been set after it — the conservative reading, as a
    cash booking is at stake. So does any alert the state no longer holds."""
    issued = state.get("last_alert") or {}
    kept = [issued] if (issued.get("report") or {}).get("session") == alert else []
    kept += [b for b in [state.get("pending_fills"), *state.get("queued_fills", [])]
             if b and b.get("alert_session") == alert]
    return next((k["cash_version"] for k in kept if k.get("cash_version") is not None),
                UNKNOWN_CASH_VERSION)


def fills_from(alert: str) -> datetime:
    """When an alert's orders could first be filled: the open of the
    session its email says to trade in (9:30 ET, the next trading day).
    Your brokerage's cash set before then can't include their fills."""
    day = next_trading_day(date.fromisoformat(alert))
    return datetime.combine(day, SESSION_OPEN, tzinfo=ET)


def cash_set_after(ledger, alert: str, version: int | None) -> bool:
    """Whether your brokerage's cash was set (a cash edit, a hold settled, a
    sync with cash, fills recorded with it) after an alert's orders were
    computed — at cash revision ``version`` (None or UNKNOWN_CASH_VERSION:
    no revision kept, so any set may have been) — at a time it could
    include their fills: from the open of the session they were for
    (fills_from). A balance set before then can't: a deposit typed that
    evening, or a sync as a check. A set whose time isn't known (older
    code's: it noted none) may have been after."""
    if ledger.cash_set_version() <= (UNKNOWN_CASH_VERSION if version is None else version):
        return False
    at = ledger.cash_set_at()
    return at is None or at >= fills_from(alert)


def held_for_cash(ledger, alert: str, version: int | None) -> bool:
    """Whether auto-record holds an alert's batch for your brokerage's cash
    set after it (cash_set_after), rather than book its fills by their net
    on top of a balance that may already include them. A batch older code
    armed (no cash revision: ``version`` None or UNKNOWN_CASH_VERSION),
    with no time noted for the set either, is booked as that code booked
    it: nothing says the set came after it."""
    if version in (None, UNKNOWN_CASH_VERSION) and ledger.cash_set_at() is None:
        return False
    return cash_set_after(ledger, alert, version)


def record_as_executed(ledger, rows, *, alert: str | None = None,
                       cash_delta: float | None = None, cash: float | None = None,
                       expected_version: int | None = None,
                       expected_cash_version: int | None = None,
                       alert_cash_version: int | None = None) -> list[int]:
    """Record as executed: the fills booked, and cash moved, in one
    transaction — refused (LedgerChanged) if the ledger changed since
    ``expected_version``, the version the page's form was filled against,
    or (CashChanged) if the cash was written since ``expected_cash_version``,
    the cash revision it was filled against.
    Cash never goes below $0: what a buy costs beyond it is owed until cash
    comes in (Ledger.cash_owed), so legs recorded in any order come out right
    — past rounding: an alert's fills, at prices shown to the cent, may put
    the cash off by half a cent a share (FILL_ROUNDING), so its marker counts
    the shares its records moved cash for, and the alert's legs in any order
    count. The rounding is said of what the alert's records leave together:
    a shortfall within it isn't owed but is kept for the alert
    (Ledger.carried_shortfall), and its next record that moves cash starts
    from it — so its legs leave the same cash in one go or several, in any
    order (a sale recorded after its buy pays what the buy cost beyond the
    cash; another buy can take it past the rounding, owing all of it).
    Nothing carries to the next alert: its records neither pay this one's
    shortfall nor round with this one's shares.

    Moving the cash by the fills' net is right only for a balance that
    can't include them yet: one your brokerage's cash was set after the
    alert was computed (``alert_cash_version``: a cash edit, a hold settled,
    a sync with cash, an earlier record with your brokerage's cash) may — as
    may any, for an alert with no revision kept (UNKNOWN_CASH_VERSION: older
    code saved it, or the state no longer holds it and the page didn't
    say) — once its fills could be made (cash_set_after: a set before the
    session they were for opened can't include them), so such a record is
    refused (CashReconciled). It takes your brokerage's
    cash now instead (``cash``: set with the fills, settling what's owed and
    any shortfall kept), or moves none (neither given).

    For an alert's orders it adds the legs it recorded to the alert's list
    (legs_key: the Execution page marks those orders executed), and writes
    the marker that settles them for
    auto-record (recorded_key), in the same transaction: the ledger versions
    its records went from and to, chained across records for one alert, so
    whatever else changed the ledger since the alert — before a record,
    between two, or after — shows (_recorded); so does a record that moved
    no cash (neither ``cash_delta`` nor ``cash``; "gap" says the most
    telling, _GAPS) — until a record with your brokerage's cash, which holds
    everything before it (earlier records, whatever moved no cash, older
    code's records): the marker then says so ("cash"), and starts over
    from it. The
    marker says which versions it covers, so a record for an alert sent
    without ``expected_version`` is checked against the version read here (a
    write landing in between refuses it). A record that adds to a marker
    older code wrote (a date) can't vouch for the cash: that code's records
    say neither what else changed the ledger nor what cash they left (a buy
    it recorded beyond the cash lost the difference)."""
    if cash is not None and cash_delta is not None:
        raise ValueError("record the fills with the cash your brokerage shows, or move "
                         "the cash by their net, not both")
    shares = sum(row[2] for row in rows) if cash_delta is not None else 0
    base, settings, expected = expected_version, None, None
    if alert:
        if base is None:
            base = ledger.trades_version()
        key = recorded_key(alert)
        prior = ledger.get_setting(key)
        last = _mark(prior)
        vouched = False
        if last is None:        # a chain of its own, or one older code started
            since, gap = (None, "older") if prior else (base, False)
        else:
            since, gap, vouched = last["since"], last["gap"], bool(last.get("cash"))
            gap = _worse(gap, base != last["through"] and "otherwise")
            shares += last.get("shares", 0)
        if cash is not None:
            # your brokerage's cash, these fills in it, holds everything before
            # it: the chain starts over from this record, vouched for
            since, gap, shares, vouched = base, False, 0, True
        gap = _worse(gap, cash_delta is None and cash is None and "no cash")
        mark = {"at": rows[0][4] if rows else None, "since": since, "gap": gap,
                "through": base + len(rows), "shares": shares}
        if vouched:
            mark["cash"] = True
        # ...and the legs it recorded, added to the alert's list (legs_key)
        lkey = legs_key(alert)
        listed = ledger.get_setting(lkey)
        legs = _legs(listed) + [
            {"symbol": symbol, "side": side, "quantity": quantity, "price": price,
             "at": at, "from": base, "through": base + len(rows)}
            for symbol, side, quantity, price, at, *_ in rows]
        settings = {key: json.dumps(mark), lkey: json.dumps(legs)}
        expected = {key: prior, lkey: listed}
    since_set = alert_cash_version if alert and cash_delta is not None else None
    return ledger.record_trades(rows, source="suggestion", cash_delta=cash_delta, cash=cash,
                                expected_version=base, settings=settings,
                                expected_settings=expected,
                                rounding=FILL_ROUNDING * shares,
                                expected_cash_version=expected_cash_version,
                                cash_not_set_since=since_set,
                                fills_from=fills_from(alert) if since_set is not None else None,
                                carry=alert)


def _recorded(services: Services, batch: dict) -> bool | None:
    """Whether the alert's orders were recorded as executed (None: they
    weren't) in a way that vouches for the ledger's cash: nothing but its
    own records, each moving cash, changed the ledger from when the alert
    was computed until now, and the ledger owes nothing (a buy recorded
    beyond the cash, its sale not recorded to pay for it: this alert's, or
    any). A fill entered on the Portfolio page or imported — before them,
    between them or after — moved none. An alert only the version before
    this one recorded (its marker the fills' date alone: it says neither
    which legs, nor what else changed the ledger, nor what a buy recorded
    beyond the cash lost at $0) is taken at its word, as that version took
    it, in full or in part, whatever else was entered since (a buy still
    owed for aside): read from the ledger, any guess misjudges some record
    (one of none, legs dated two days, another alert's fills that day)."""
    raw = services.ledger.get_setting(recorded_key(batch["alert_session"]))
    if not raw:
        return None
    if services.ledger.cash_owed > 0.005:   # buys still owed for: the cash is off
        return False
    mark, version = _mark(raw), batch.get("ledger_version")
    if mark is None or version is None:     # older code's marker or batch: at its word
        return True
    # (a record with your brokerage's cash vouches for all before it: "cash")
    return ((mark.get("cash") or mark["since"] == version) and not mark["gap"]
            and mark["through"] == services.ledger.trades_version())


# what settles a hold, as the daily reminder and the CLI say it (on_hold)
SETTLE_HOW = ("record the ones you made that aren't in the ledger yet, then enter your "
              "brokerage cash and press Nothing more to record; or sync with your "
              "brokerage, cash included")


def on_hold(alerts: list[str]) -> str:
    """What holds stop and what settles them, as the daily reminder, `pfm
    status` and `pfm daily --show` say it."""
    return (f"no new orders until the {' and '.join(alerts)} alert's trades are settled "
            f"(Execution page): {SETTLE_HOW}")


def resolved_key(hold_id: str) -> str:
    """The ledger setting "Nothing more to record" writes for one hold, in
    the transaction that sets the cash your brokerage shows."""
    return f"hold_resolved:{hold_id}"


# skips that leave nothing unknown: the alert's own fills recorded (alert-
# scoped), a complete brokerage snapshot since, or auto-record switched off
_SETTLED = ("fills were recorded by hand", "your brokerage sync replaced them",
            "auto-record is off")


def _holdings_unknown(info: dict) -> bool:
    """Auto-record didn't book a batch you may or may not have traded: its
    close never came, it couldn't be booked, or the ledger changed in a way
    that doesn't say which of its trades were made (a fill entered or
    imported otherwise, a sync without cash)."""
    return bool(info.get("skipped")) and info["skipped"] not in _SETTLED


def _hold_for_reconciliation(services: Services, state: dict, info: dict,
                             batch: dict) -> None:
    """No new orders until this alert is settled, by you, for this alert:
    "Nothing more to record" for it, with the cash your brokerage shows, once
    the ledger shows what you did (the fills you made entered, by Record as
    executed or otherwise), or a brokerage sync with your cash (a complete
    snapshot) made from now on, after its trades could be made. Nothing else
    says which of its legs were made, and what cash they left: a fill entered
    on the Portfolio page or imported moves no cash."""
    holds = state.setdefault("needs_reconciliation", {"holds": []}).setdefault("holds", [])
    alert = info["alert_session"]
    if not any(h["alert_session"] == alert for h in holds):
        holds.append({"id": uuid.uuid4().hex, "alert_session": alert,
                      "reason": info["skipped"],
                      "legs": [{"symbol": t["symbol"], "side": t["side"]}
                               for t in batch["trades"]],
                      "confirmations": services.ledger.holdings_confirmations(),
                      "notified": False})
    # its notice says it; a report note would repeat it
    left = [o for o in state.get("auto_record_unreported", [])
            if o["alert_session"] != alert]
    if left:
        state["auto_record_unreported"] = left
    else:
        state.pop("auto_record_unreported", None)


def settling_keys(hold_id: str) -> tuple[str, str]:
    """The ledger settings whose change settles a hold (open_holds): a sync
    with cash counted, or "Nothing more to record" for it. Settling one by
    hand checks them inside its write: one settled meanwhile settles
    nothing more (main.confirm_holdings)."""
    return ("holdings_confirmations", resolved_key(hold_id))


def open_holds(services: Services, state: dict) -> list[dict]:
    """The holds not settled yet: by "Nothing more to record" for the hold
    (with your brokerage cash), or by a sync with cash made since the hold
    (after the alert's trades could be made) — settling_keys."""
    synced = services.ledger.holdings_confirmations()
    return [h for h in (state.get("needs_reconciliation") or {}).get("holds", [])
            if not (synced > h["confirmations"]
                    or services.ledger.get_setting(resolved_key(h["id"])))]


def _goes_with_a_settled_hold(state: dict, still: list[dict]) -> bool:
    """Whether the email waiting in the retry queue was for a hold settled
    since (``still`` are the open ones): its notice, or the reminder saying
    no new orders go out until it's settled — it would stop orders that have
    resumed."""
    held = {h["id"] for h in (state.get("needs_reconciliation") or {}).get("holds", [])}
    settled = held - {h["id"] for h in still}
    return bool(settled & set((state.get("pending_email") or {}).get("holds") or []))


def queued_email(services: Services, state: dict, still: list[dict]) -> str | None:
    """What the email waiting in the retry queue is now, as the page and
    `pfm status` say it: "retrying"; "withdrawn" (or "withdrawn_since_close"
    for one older code queued), "unfunded" or "expired" — orders you acted
    on since, whose buys the cash no longer covers, or past their deadline
    (_dropped_why) — which, like one going with a hold settled since
    (``still`` are the open ones: None), the next run drops unsent; or None,
    nothing queued."""
    pending = state.get("pending_email")
    if not pending or _goes_with_a_settled_hold(state, still):
        return None
    return _dropped_why(services, state, pending) or "retrying"


def pending_email(services: Services, state: dict, still: list[dict]) -> dict | None:
    """The email being retried, as the page and `pfm status` say it: not one
    the next run drops unsent (queued_email)."""
    if queued_email(services, state, still) != "retrying":
        return None
    return state["pending_email"]


def _unsettled(services: Services, state: dict) -> list[dict]:
    """The holds still open. Settled ones are dropped, with anything still
    waiting in the retry queue on their behalf (_goes_with_a_settled_hold)."""
    still = open_holds(services, state)
    if _goes_with_a_settled_hold(state, still):
        state.pop("pending_email")
    if still:
        state["needs_reconciliation"] = {"holds": still}
    else:
        state.pop("needs_reconciliation", None)
        if (state.get("last_error") or {}).get("waits_for_you"):
            state.pop("last_error")     # what it said waits for you is settled
    return still


def _tell_to_reconcile(state: dict, clock, may_send: bool) -> None:
    """One email per hold saying why orders stopped and what restarts them,
    until it is delivered: one queued is left to go (a queued one that
    expires or is displaced is sent again by a later run). Each is marked
    notified when it went out, on the running job clock: the one before it
    may have taken a while."""
    if not may_send:
        return
    pending = state.get("pending_email") or {}
    queued = set(pending.get("holds") or []) if pending.get("kind") == "reconcile" else set()
    for h in state["needs_reconciliation"]["holds"]:
        if h.get("notified") or h["id"] in queued:
            continue
        legs = ", ".join(f"{leg['side']} {leg['symbol']}" for leg in h["legs"])
        subject = f"[PFM] Action needed: the {h['alert_session']} alert's trades"
        text = (f"Auto-record didn't book the {h['alert_session']} alert's trades ({legs}): "
                f"{h['reason']}.\n\n"
                "Until you settle them, no new orders are sent: they could repeat trades "
                "you may already have made, or be sized from cash that is out of date. "
                "On the Execution page:\n"
                "1. Record the ones you made that aren't in the ledger yet (Record as "
                "executed, ticking only those).\n"
                "2. Then enter the cash your brokerage shows and press \"Nothing more to "
                "record\" (also if you didn't trade).\n"
                "Or sync with your brokerage, including your cash balance: that does both.")
        if _send_or_queue(state, subject, text, None, clock, "reconcile", holds=[h["id"]]):
            h["notified"] = True


def _waiting_for_you(state: dict, held: list[dict], expected: date, may_send: bool,
                     clock) -> None:
    """Orders on hold wait for you, not for a retry. Each hold's notice says
    so once; `pfm status` says so from the start (an error from before, an
    outage this run may not have outlived yet, keeps its place: the run puts
    the hold there once it outlives it, _hold_in_view); and from the next
    morning a reminder does, each morning — but a notice that went out that
    day for every open hold (from the retry queue too) is that day's
    reminder, and none is tried while a notice waits in the queue: it would
    take the notice's place there."""
    _tell_to_reconcile(state, clock, may_send)
    ids = [h["id"] for h in held]
    pending = state.get("pending_email") or {}
    notice_queued = pending.get("kind") == "reconcile" and bool(
        set(pending.get("holds") or []) & set(ids))
    now = clock()
    told_today = all(h.get("notified_at") and _day(h["notified_at"]) == now.date()
                     for h in held)
    before = state.get("last_error")
    _record_failure(state, "orders on hold",
                    RuntimeError(on_hold([h["alert_session"] for h in held])), clock,
                    may_send and _the_next_morning(expected, now) and not notice_queued
                    and not told_today, holds=ids, waits_for_you=True)
    if before and not before.get("waits_for_you"):
        state["last_error"] = before        # an outage stays in view until outlived


def _hold_in_view(state: dict, alerts: list[str], now: datetime) -> None:
    """A run that got past what new orders need has outlived any error from
    before: `pfm status` and the page say the orders on hold wait for you."""
    state["last_error"] = {"at": _iso(now), "what": "orders on hold",
                           "error": on_hold(alerts), "waits_for_you": True}


def _remember(state: dict, done: list, info: dict) -> None:
    """Keep a batch's outcome where the dashboard and the next report read it:
    the latest pass's list, and the outcomes no report has carried yet (only
    the latest per batch, so a 'waiting' kept from a failed run gives way to
    the booking that follows)."""
    done.append(info)
    state["last_auto_records"] = done
    state["auto_record_unreported"] = [
        o for o in state.get("auto_record_unreported", [])
        if o["alert_session"] != info["alert_session"]] + [info]


def _outcome(state: dict, alert: str, **info) -> dict:
    state["last_auto_record"] = {"alert_session": alert, "count": 0, **info}
    return state["last_auto_record"]


# what auto-record says of a batch the ledger changed under, in a way that
# doesn't say which of its trades were made (an unrelated fill, an import, a
# pre-close sync that adjusted shares)
_UNKNOWN = ("the ledger changed since the alert, so auto-record can't tell which of its "
            "trades were made")
# ...or of one older code armed without noting when its orders were computed,
# a trade recorded after its session closed (_changed_since)
_UNKNOWN_SINCE_CLOSE = ("trades were recorded after the alert's session closed, and the "
                        "earlier version of this app that armed it didn't note when its "
                        "orders were computed, so auto-record can't tell which of its "
                        "trades were made")
# ...and of one recorded as executed whose records don't vouch for the cash:
# the ledger changed otherwise too since the alert, older code recorded part of
# it, a record moved no cash, or buys are still owed for (ASCII: `pfm daily`
# prints these through json.dumps)
_RECORDED_AMID = ("its fills were recorded, but the ledger was changed otherwise too since "
                  "the alert (a fill entered on the Portfolio page or imported moves no "
                  "cash; a brokerage sync before the alert's trading day closed can't show "
                  "trades made after it), so the cash may be off")
_RECORDED_OLDER = ("its fills were recorded partly by an earlier version of this app, whose "
                   "records can't vouch for the cash, so the cash may be off")
_RECORDED_NO_CASH = "its fills were recorded without moving cash, so the cash may be off"
# ...and of one your brokerage's cash was set since, once its trades could be
# made (held_for_cash): booking them by their net could count them twice — or
# set since by an earlier version that noted no time for it: it may have been
_CASH_SET_SINCE = ("your cash was set after its trading day opened (typed in, a hold "
                   "settled or a brokerage sync), so it may already include its trades: "
                   "booking them would add their net to it again")
_CASH_MAYBE_SET_SINCE = ("your cash was set after the alert by an earlier version of this "
                         "app, which didn't note when, so it may already include its "
                         "trades: booking them would add their net to it again")


def _cash_set_since(ledger) -> str:
    """Why auto-record holds a batch for your cash set since it
    (held_for_cash): set after its trading day opened, or by an earlier
    version that noted no time (cash_set_at None)."""
    return _CASH_SET_SINCE if ledger.cash_set_at() is not None else _CASH_MAYBE_SET_SINCE


def _recorded_short(owed: float) -> str:
    """...and of one whose records are all in order but the ledger owes for
    buys recorded beyond its cash: the amount owed when it's said, worded to
    read true both while it's still owed (the page, --show) and in a hold
    that keeps saying it once paid."""
    return (f"its fills were recorded, but buys recorded beyond the ledger's cash left "
            f"${owed:,.2f} owed, so the cash may be off")


def _unknown_why(services: Services, batch: dict, since: str = "computed") -> str:
    """What auto-record says of a batch the ledger changed under (``since``:
    what says so, _changed_since): if the alert's records don't vouch for
    the cash (_recorded), why — the ledger changed otherwise too (before,
    between or after them), else older code recorded part of it, else a
    record that moved no cash, else buys still owed for."""
    if _recorded(services, batch) is not False:
        return _UNKNOWN_SINCE_CLOSE if since == "closed" else _UNKNOWN
    mark = _mark(services.ledger.get_setting(recorded_key(batch["alert_session"])))
    version = batch.get("ledger_version")
    if mark is not None and version is not None:   # else at its word: only what's owed is off
        if (mark["gap"] == "otherwise"
                or not (mark.get("cash") or mark["since"] in (None, version))
                or mark["through"] != services.ledger.trades_version()):
            return _RECORDED_AMID
        if mark["gap"] == "older":
            return _RECORDED_OLDER
        if mark["gap"] == "no cash":
            return _RECORDED_NO_CASH
    return _recorded_short(services.ledger.cash_owed)


def _accounted_for(services: Services, batch: dict) -> str | None:
    """Why a batch's trades are accounted for without booking them, if they
    are: the alert's own fills were recorded (Record as executed for it: the
    legs ticked were made, the rest weren't), or a complete brokerage
    snapshot was synced after its fill session closed — one made before its
    trades could be made says nothing about them, even if it moved no trade."""
    alert = batch["alert_session"]
    if _recorded(services, batch):
        return "fills were recorded by hand"
    synced, at = batch.get("confirmations"), services.ledger.holdings_synced_at()
    if (at is not None and at >= execution_deadline(alert)
            and (synced is None or services.ledger.holdings_confirmations() > synced)):
        # (one armed without the count — by code before 4cd2637, or from an
        # email it queued — was armed before the session closed)
        return "your brokerage sync replaced them"
    return None


def _fate(services: Services, state: dict, batch: dict,
          session: str) -> tuple[str, object]:
    """What a run for ``session`` does with this due batch, read only — the
    run and a preview share it, so a preview can't promise what the run
    won't do:

    - ("accounted", why): its trades are accounted for; auto-record stands
      down, booking nothing
    - ("unknown", why) or ("unpriced", why): it can't book them, and new
      orders are held until you settle the alert
    - ("waiting", why): a fill-session close of a leg it books is missing or
      disputed; it waits (a while)
    - ("book", (day, prices, sells, buys)): it books these legs

    Each leg it books is priced from its own fill-session close, checked as
    a decision's are (Services.missing_closes), whatever new orders need: a
    final close, and not one the provider disputes — a symbol whose
    refreshed history is refused keeps its cached rows as they were, the
    close the provider corrected since included (disputed_closes).
    """
    if (why := _accounted_for(services, batch)) is not None:
        return "accounted", why
    # anything recorded since the alert was computed, whatever its date
    if since := _changed_since(services, state, batch):
        return "unknown", _unknown_why(services, batch, since)
    # your brokerage's cash set once its trades could be made: it may hold them
    if held_for_cash(services.ledger, batch["alert_session"], batch.get("cash_version")):
        return "unknown", _cash_set_since(services.ledger)
    fill_day = pd.Timestamp(next_trading_day(date.fromisoformat(batch["alert_session"])))
    day = fill_day.date().isoformat()
    closes = services.close_prices()
    if closes.empty:   # rebuilt while no provider answered (a run stops before
        # this: no market data); the status view says what the last run left
        raise ValueError("the price cache holds no closes")
    px = closes.loc[fill_day] if fill_day in closes.index else pd.Series(dtype=float)
    held = services.ledger.positions().set_index("symbol")["quantity"]
    sells = [t for t in batch["trades"] if t["side"] == "sell"
             and (t.get("pdt") or {}).get("allowed", True)
             and float(held.get(t["symbol"], 0.0)) > 1e-9]
    buys = [t for t in batch["trades"] if t["side"] == "buy"]
    legs = [t["symbol"] for t in sells + buys]
    # only the legs it books: an unrelated symbol's refusal is new orders' concern
    disputed = set(services.disputed_closes(legs, pd.Timestamp(session)))
    unpriced = sorted(s for s in legs
                      if s in disputed or not float(px.get(s, float("nan"))) > 0)
    if unpriced:
        # a gap in the fill session's closes is usually filled by a later
        # refresh, a dispute ended by one (or by rebuilding the cache, as its
        # note says): keep the batch rather than book half of it, or book at
        # a close the provider has corrected — for a while
        why = _refusal_detail(services, unpriced)
        if pd.Timestamp(session) - fill_day <= AUTO_RECORD_PATIENCE:
            return "waiting", f"no final {day} close yet for {', '.join(unpriced)}{why}"
        return "unpriced", f"no final {day} close for {', '.join(unpriced)}{why}"
    return "book", (day, px, sells, buys)


def _renumber(queue: list[dict], before, after) -> None:
    """The alerts queued behind a booked batch were computed on the ledger the
    booking changed: that change is auto-record's own, not a fill entered by
    hand."""
    for later in queue:
        if later.get("ledger_version") == before:
            later["ledger_version"] = after


def _book_fills(services: Services, state: dict, pending: dict, session: str,
                queue: list[dict]) -> dict:
    """Book one delivered alert's trades at its fill session's closes.

    Stands down when they're already accounted for: the alert's own Record as
    executed (even on its evening, dated that day), or a complete brokerage
    sync made after its fill session closed. Any other change since the alert
    was computed — a fill entered or imported otherwise, a pre-close sync that
    adjusted shares — leaves them unknown, and the caller holds new orders
    until you settle them. Books only sells the alert allowed (a
    PDT-blocked sell was never placed), then buys budgeted against cash plus
    those proceeds at fill prices — the cash less what's owed, which the
    sells pay first (Ledger.cash_position) — never an unfunded buy — and all
    of them or none: a fill-session close missing, or disputed (_fate), makes
    the batch wait (for a while) rather than book half a rebalance, or at a
    close the provider has corrected since. Robinhood imports later replace
    these provisional 'auto' rows.
    """
    alert = pending["alert_session"]
    version = pending.get("ledger_version")

    def outcome(**info) -> dict:
        return _outcome(state, alert, **info)

    mark = services.ledger.get_setting(_booked_key(alert))
    if mark:
        # an earlier run booked it and stopped before saving that it had: its
        # identity was committed with the fills, so that version bump is
        # auto-record's own, not a fill entered by hand
        mark = json.loads(mark)
        _renumber(queue, version, mark["version"])
        state["last_auto_record"] = {"alert_session": alert, "fill_session": mark["day"],
                                     "count": mark["count"]}
        return state["last_auto_record"]

    def known() -> dict | None:
        why = _accounted_for(services, pending)
        return outcome(skipped=why) if why else None

    # what known() reads, before it reads it: a sync or the alert's own record
    # landing while this plans moves no trade (and maybe no cash), so the
    # booking's transaction checks these too
    watched = {key: services.ledger.get_setting(key)
               for key in ("holdings_confirmations", recorded_key(alert))}
    # ...and the cash set: your brokerage's cash set once its trades could be
    # made holds the batch (_fate), and so does one landing while this plans —
    # the transaction refuses to move a balance set since the alert's revision
    # (CashReconciled), or, for a batch older code armed without one, since now
    revision = pending.get("cash_version")
    if revision in (None, UNKNOWN_CASH_VERSION):
        revision = services.ledger.cash_set_version()
    fate, detail = _fate(services, state, pending, session)
    if fate == "waiting":
        return outcome(waiting=detail)
    if fate != "book":          # accounted for, unknown, or a close that never came
        return outcome(skipped=detail)
    day, px, sells, buys = detail
    seen = services.ledger.trades_version() if version is None else version
    for _attempt in range(3):
        # plan against the ledger as it is now...
        held = services.ledger.positions().set_index("symbol")["quantity"]
        cash, owed = services.ledger.cash_position()
        rows, delta = [], 0.0
        for t in sells:
            price = float(px[t["symbol"]])
            have = float(held.get(t["symbol"], 0.0))
            qty = have if _sells_all(t, have) else min(abs(t["dollars"]) / price, have)
            if qty <= 1e-9:
                continue
            rows.append((t["symbol"], "sell", qty, price, day))
            delta += qty * price
        # what's owed comes off the cash: the sells pay it before any buy
        funded, funding = fund_buys([{**b, "price": float(px[b["symbol"]])} for b in buys],
                                    cash - owed + delta, services.cfg.min_trade_dollars)
        for b in funded:
            rows.append((b["symbol"], "buy", b["dollars"] / b["price"], b["price"], day))
            delta -= b["dollars"]
        # ...and book it all in one transaction that first re-checks the ledger:
        # a fill entered by hand meanwhile makes it stand down (not book twice);
        # your cash set meanwhile holds it, as one set before (a new balance
        # re-plans first: the set is checked after the cash); the cash moved
        # otherwise would make it re-plan the buys it can afford
        try:
            services.ledger.record_trades(
                rows, source="auto", cash_delta=delta, expected_version=seen,
                expected_cash=cash, expected_owed=owed, expected_settings=watched,
                cash_not_set_since=revision, fills_from=fills_from(alert),
                settings={_booked_key(alert): json.dumps(
                    {"version": seen + len(rows), "count": len(rows), "day": day})})
            break
        except CashChanged:
            continue
        except CashReconciled:
            return outcome(skipped=_cash_set_since(services.ledger))
        except LedgerChanged:
            # something landed while this planned: what it was decides, as above
            return known() or outcome(skipped=_unknown_why(services, pending))
        except ValueError as exc:
            return outcome(skipped=f"the fills couldn't be booked ({exc})")
    else:
        return outcome(skipped="cash kept changing while booking")
    # the alerts queued behind this one were computed on the ledger it just
    # changed: that change is auto-record's own, not a fill entered by hand.
    # Each recorded trade advances the version by one inside the booking's
    # transaction — read afterwards, a hand entry landing in between would
    # pass for auto-record's own
    _renumber(queue, seen, seen + len(rows))
    services.invalidate()
    info = {"alert_session": alert, "fill_session": day, "count": len(rows)}
    if funding["scale"] < 0.9999:
        info["buys_scaled"] = funding["scale"]
        if not funded:          # none was: the budget left nothing for them...
            info["buys_unbooked"] = True
            if funding["scale"] > 0:    # ...or too little for any, once shared out, to
                info["budget"] = funding["cash"]        # make the smallest order it books
                info["smallest_order"] = float(services.cfg.min_trade_dollars)
        if owed >= 0.005:       # what was owed came off the cash the buys had
            info["owed"] = round(owed, 2)
    state["last_auto_record"] = info
    log.info("auto-recorded %d fills from the %s alert", len(rows), alert)
    return info


def _auto_record_note(info: dict) -> str | None:
    """What the report says about an auto-record batch, if anything."""
    alert = info["alert_session"]
    if info.get("count") or info.get("buys_unbooked"):
        less = f", less the ${info['owed']:,.2f} owed," if info.get("owed") else ""
        # booking none of its buys, the trades it booked are its sells
        funds = (" and the sell proceeds at those prices fund" if info.get("count")
                 else " funds")
        if "buys_scaled" not in info:              # (a scale of 0 is scaled too)
            scaled = ""
        elif info.get("budget"):
            scaled = (f" (its buys not booked: the cash{less}{funds} only "
                      f"${info['budget']:,.2f} of them, under the "
                      f"${info['smallest_order']:,.2f} smallest order for each once shared "
                      "out; it stays in cash)")
        elif info.get("buys_unbooked"):
            scaled = f" (its buys not booked: the cash{less}{funds} none of them)"
        else:
            scaled = (f" (buys trimmed to {info['buys_scaled']:.1%} to fit the cash{less} and "
                      "sell proceeds at those prices)")
        return (f"Auto-recorded {info['count']} trades from the {alert} alert at "
                f"{info['fill_session']} closing prices{scaled}. If you traded differently, "
                "fix it with Sync with brokerage (shares and cash), or with a Robinhood "
                "import and then your cash: an import doesn't change it.")
    if info.get("waiting"):
        return (f"Auto-record is waiting to book the {alert} alert's trades "
                f"({info['waiting']}); until it can, the positions here leave them out.")
    if _left_to_you(info):
        return (f"Auto-record didn't book the {alert} alert's trades ({info['skipped']}). "
                "If you made them and they aren't recorded yet, record them (Record as "
                "executed moves cash; a Portfolio-page entry doesn't) or use Sync with "
                "brokerage (shares and cash).")
    return None


def _refusal_detail(services: Services, symbols) -> str:
    """Why these symbols' closes are stuck, when it's a refused history."""
    refused = services.refused_histories()
    return "".join(f". {sym}: {refused[sym]}" for sym in symbols if sym in refused)


def run_daily(services: Services, *, force: bool = False, send: bool = True,
              now: datetime | None = None) -> dict:
    """Process the newest completed session once: refresh -> report -> email.

    State is saved on every exit, so a queued email that went out during a
    back-off tick is never sent twice.
    """
    clock = _job_clock(_now(now))
    with job_lock():
        state = load_state()
        marks = {k: state.get(k) for k in ("last_attempt_at", "last_attempt_for")}
        last_email = state.get("last_email")
        try:
            result = _run_daily(services, state, force, send, clock)
            if state.get("last_email") != last_email:   # sent now, maybe from the queue
                result["email_sent"] = state["last_email"]["subject"]
            if not send and result.get("status") != "processed":
                # a send-free run (a preview, pfm daily --no-email) leaves the
                # scheduled job's retry timing alone, whatever it found
                for key, value in marks.items():
                    if value is None:
                        state.pop(key, None)
                    else:
                        state[key] = value
            return result
        finally:
            save_state(state)


def _serve_holds(services: Services, state: dict, expected: date, clock,
                 may_send: bool) -> list[dict]:
    """The holds still open, each with its notice (once) and, each morning,
    its reminder (_waiting_for_you): they need no prices."""
    held = _unsettled(services, state)
    if held:
        _waiting_for_you(state, held, expected, may_send, clock)
    return held


def _settle(services: Services, state: dict, session: str, expected: date, clock,
            may_send: bool) -> dict | None:
    """What a run owes the alerts already sent, before anything about new
    orders, on its own inputs: the batches due are booked, each on its fill
    session's closes (_auto_record_fills — one given up is put on hold), and
    the holds get their notice and reminder. Returns what then holds new
    orders back — orders on hold (an alert's trades may or may not have
    been made: orders sized now could repeat them), or a batch still
    waiting for a fill-session close — for the run to say once it has
    checked what new orders need."""
    settled = _auto_record_fills(services, state, session)
    if held := _serve_holds(services, state, expected, clock, may_send):
        return {"status": "awaiting_reconciliation", "session": session,
                "alerts": [h["alert_session"] for h in held]}
    waiting = next((o for o in settled if o.get("waiting")), None)
    if waiting:
        return {"status": "awaiting_fills", "session": session,
                "alert_session": waiting["alert_session"], "waiting": waiting["waiting"]}
    return None


def _no_orders_yet(services: Services, state: dict, session: str) -> dict | None:
    """Why a run for this close would send no orders yet, read only, for a
    preview: it books nothing and places no hold, but it mustn't show orders
    the run would hold, or size them on a ledger missing fills the run books
    first. It walks the due batches as the run does (_fate): one auto-record
    stands down for stops nothing — the run books nothing for it either, and
    sends the orders the preview shows."""
    if held := open_holds(services, state):
        return {"status": "awaiting_reconciliation", "session": session,
                "alerts": [h["alert_session"] for h in held]}
    if not auto_record_enabled(services):
        return None             # the run drops armed batches, booking nothing
    batches = [dict(b) for b in [state.get("pending_fills"), *state.get("queued_fills", [])]
               if b]            # copies: renumbering one mustn't touch the state
    for i, batch in enumerate(batches):
        alert = batch["alert_session"]
        if session <= alert:
            break               # traded after this close: not due yet
        if mark := services.ledger.get_setting(_booked_key(alert)):
            # booked by a run that stopped before saving it: the run takes the
            # booking for its own, and moves on (_book_fills)
            _renumber(batches[i + 1:], batch.get("ledger_version"), json.loads(mark)["version"])
            continue
        fate, detail = _fate(services, state, batch, session)
        if fate == "accounted":
            continue
        if fate == "book":
            return {"status": "awaiting_fills", "session": session, "alert_session": alert,
                    "waiting": "the scheduled run books them, then sizes the orders"}
        if fate == "waiting":
            return {"status": "awaiting_fills", "session": session, "alert_session": alert,
                    "waiting": detail}
        return {"status": "would_hold", "session": session, "alert_session": alert,
                "reason": detail}
    return None


def held_back(services: Services, state: dict, now: datetime | None = None) -> dict | None:
    """What holds new orders back now, read only, as the next run will find
    it — for `pfm daily --show` after a run that stopped short of deciding
    (in back-off, say): alerts on hold, or the batch the last run left
    waiting for auto-record, decided again (_no_orders_yet) — recorded since,
    or synced after its close, it stands down; any other fill since will
    hold orders; with auto-record off, the run drops it. Nothing else is
    decided ahead of the run: on a missing close, the latest signal stands.
    Holds come first, as in the run: they need no prices. A batch is
    decided on the run's own session, the newest final close in the price
    cache — not the calendar's: a close not final yet leaves a batch
    waiting on, its patience not spent. A status view must answer: with no
    closes to decide on (the price cache deleted, unreadable until the next
    refresh rebuilds it, or rebuilt while no provider answered), it says
    what the last run left."""
    pending = (state.get("pending_fills") or {}).get("alert_session")
    waited = next((o for o in state.get("last_auto_records") or []
                   if o.get("waiting") and o["alert_session"] == pending), None)
    if not (waited or (state.get("needs_reconciliation") or {}).get("holds")):
        return None
    session = latest_completed_session(_now(now)).isoformat()
    if held := open_holds(services, state):     # first, as the run: they need no prices
        return {"status": "awaiting_reconciliation", "session": session,
                "alerts": [h["alert_session"] for h in held]}
    try:
        latest = services.latest_session()      # the newest final close: the run's own
        if latest is None:
            raise ValueError("the price cache holds no closes")
        return _no_orders_yet(services, state, latest.date().isoformat())
    except Exception as exc:  # never the run's own path: it fails loudly, and is retried
        # a price cache that's missing, unreadable or empty is expected here:
        # one line (`pfm status` prints it); anything else keeps its traceback
        log.warning("can't decide what holds orders back now (%s: %s): showing what the "
                    "last run left", type(exc).__name__, exc,
                    exc_info=not isinstance(exc, (OSError, ValueError)))
        if waited and auto_record_enabled(services):
            return {"status": "awaiting_fills", "session": session, "alert_session": pending,
                    "waiting": waited["waiting"]}
        return None


def auto_record_log(services: Services, state: dict, held: dict | None) -> list[dict]:
    """What the latest auto-record pass did with each batch, as it stands now
    (read only; ``held`` is held_back): a batch it left waiting whose fills
    were recorded, or synced after their close, since waits no more — the
    next run stands down for it; one auto-record can't book any more (a fill
    entered since, a buy recorded beyond the cash) says the next run holds
    new orders instead (will_hold); one still waiting says what for as the
    closes stand now, as held_back does — a refresh since (a page load) may
    have brought a close, or lifted a refusal: the next run books them."""
    done = state.get("last_auto_records") or (
        [state["last_auto_record"]] if state.get("last_auto_record") else [])
    pending = state.get("pending_fills")
    if not pending:
        return done
    alert = pending["alert_session"]

    def now(outcome: dict) -> dict | None:
        if not (outcome.get("waiting") and outcome["alert_session"] == alert):
            return outcome
        if _accounted_for(services, pending) is not None:
            return None
        if (held or {}).get("alert_session") == alert:
            if held["status"] == "would_hold":
                return {"alert_session": alert, "will_hold": held["reason"]}
            if held["status"] == "awaiting_fills":
                return dict(outcome, waiting=held["waiting"])
        return outcome
    return [o for o in map(now, done) if o is not None]


def _waits_for(alert: str, waiting: str) -> str:
    """Why the run decided nothing: a batch auto-record waits to book."""
    return f"the decision waits for auto-record to book the {alert} alert's fills ({waiting})"


def standing(services: Services, state: dict) -> dict:
    """What the page and `pfm status` show that you can change between runs,
    as it stands now (read only): the holds still open — one you settled is
    gone at once; the email being retried — not one going with a hold you
    settled, nor orders you recorded (pending_email); what holds orders back
    (held_back); the last
    error — not one saying the decision waits for auto-record once nothing
    waits for it (switched off, or the alert's fills recorded or synced
    since): the next run decides; nor once it waits for something else —
    a refresh since (a page load) brought its close, or lifted the refusal
    that disputed it: what it waits for now is held_back's (the scheduled
    run books it, say); and what auto-record did with each batch, or can't
    do now (auto_record_log)."""
    holds = open_holds(services, state)
    held = held_back(services, state)
    error = state.get("last_error")
    if error and error.get("what") == "auto-record" and not (
            (held or {}).get("status") == "awaiting_fills"
            and error["error"].endswith(_waits_for(held["alert_session"], held["waiting"]))):
        error = None
    return {"holds": holds, "pending_email": pending_email(services, state, holds),
            "queued_email": queued_email(services, state, holds),
            "held_back": held, "last_error": error,
            "auto_record_log": auto_record_log(services, state, held)}


def _run_daily(services: Services, state: dict, force: bool, send: bool,
               clock) -> dict:
    now = clock()
    prefs = alert_prefs(services)
    may_send = send and prefs["email_enabled"]
    # a hold settled since the last run takes its queued notice with it,
    # before the queue is retried: "no new orders" mustn't arrive after you
    # settled it (and ahead of the orders that follow)
    if state.get("needs_reconciliation"):
        _unsettled(services, state)
    _note_computed(state)       # before a recompute replaces the report they came with
    _older_records(state)       # ...and before the retry queue's outcome lands on them
    _flush_pending_email(services, state, clock, may_send)
    expected = latest_completed_session(now)
    expected_iso = expected.isoformat()
    last = state.get("last_processed_session")
    if not force and last and last >= expected_iso:
        return {"status": "up_to_date", "session": last}
    attempt = state.get("last_attempt_at")
    if (not force and attempt and state.get("last_attempt_for") == expected_iso
            and now - datetime.fromisoformat(attempt) < timedelta(minutes=RETRY_MINUTES)):
        return {"status": "backoff", "expected": expected_iso}
    state["last_attempt_at"], state["last_attempt_for"] = _iso(now), expected_iso

    serviced = False
    try:
        services.refresh_prices()
        session_ts = services.latest_session()  # newest *final* market close
        if session_ts is None:
            raise RuntimeError("price cache has no market data after refresh")
        session = session_ts.date().isoformat()
        recompute = force and last == session
        # a send-free run over a session no alert has covered yet (pfm daily
        # --no-email) is a preview: it must not use up that session's alert
        preview = not send and not recompute
        # what the alerts already sent are owed comes first, on its own
        # inputs: a due batch needs only its legs' own fill-session closes,
        # checked as a decision's are — final, undisputed (_fate) — a hold
        # only you; neither waits for what new orders need (the newest close,
        # every decision symbol's, the models), which is checked, and
        # reported as ever, below. A preview books nothing and holds nothing
        owed = None if preview else _settle(services, state, session, expected, clock,
                                            may_send)
        serviced = True
        if session < expected_iso and not recompute:
            # the expected close isn't final yet (or the market didn't open):
            # never decide on an older or partial bar — retry later
            _closing_data_overdue(state, expected, clock, may_send,
                                  f"no final {services.cfg.market_symbol} close for "
                                  f"{expected_iso}"
                                  + _refusal_detail(services, [services.cfg.market_symbol]))
            return {"status": "no_new_bar", "expected": expected_iso, "latest": session}
        if not force and last and session <= last:
            return {"status": "no_new_bar", "expected": expected_iso, "latest": session}
        missing = services.missing_closes(session_ts)
        if missing:
            _closing_data_overdue(state, expected, clock, may_send,
                                  f"no final close for {', '.join(missing)} on {session}"
                                  + _refusal_detail(services, missing))
            return {"status": "incomplete_closes", "session": session, "missing": missing}
        if not services.models_ready():
            # don't spend the period's decision on a model-less "hold". No
            # back-off: catch-up refits first, then retries on the same tick
            state.pop("last_attempt_at", None)
            missing_models = [s for s in services.eligible_symbols()
                              if s not in set(services.model_symbols())]
            _closing_data_overdue(
                state, expected, clock, may_send,
                "the decision is on hold until these regime models are fitted: "
                + (", ".join(missing_models) or services.cfg.market_symbol), what="model refit")
            return {"status": "models_not_ready", "session": session,
                    "missing": missing_models}
        if preview and (stop := _no_orders_yet(services, state, session)):
            return stop
        if owed:
            if owed["status"] == "awaiting_reconciliation":
                _hold_in_view(state, owed["alerts"], clock())
            if owed["status"] == "awaiting_fills":
                # orders sized on a ledger missing fills you made would repeat
                # them: the decision waits for auto-record to book them (or to
                # give up and leave them to you)
                _closing_data_overdue(
                    state, expected, clock, may_send,
                    _waits_for(owed["alert_session"], owed["waiting"]), what="auto-record")
            return owed
        attention: list[str] = []
        # what "recorded since this alert" is measured from: read before the
        # report is computed, so a trade entered meanwhile counts as after it
        # — and "your cash written since" (the delivery check, _unfunded; a
        # balance set since, alert_cash_version), likewise
        version = services.ledger.trades_version()
        cash_version = services.ledger.cash_version()
        if recompute and state.get("last_context"):
            # recomputing a processed session: reuse the context it was first
            # decided in, or a decision day would turn into "quiet"
            prior = state["last_context"]
        else:
            # orders that never could be followed decided nothing: this close
            # decides in their context — the period still due, the regime
            # trigger looked for since the last close that did decide
            prior = state.get("undecided") or {
                "last_processed": last, "last_period": state.get("last_decision_period")}
        # computed when it's built: a Mac asleep mid-download builds it on
        # waking (the run still counts for the session it started for)
        report = build_report(services, last_processed=prior["last_processed"],
                              last_period=prior["last_period"], now=clock())
        unreported = None   # what stays unreported once this report is saved
        if not preview:   # every batch settled since the last report, once each
            outcomes = state.get("auto_record_unreported", [])
            if not recompute:   # a recompute is never emailed: the next report carries them
                # this report brings the rest to the dashboard; a batch left
                # to you stays until an email carrying it goes out (below)
                unreported = [o for o in outcomes if _left_to_you(o)]
            report.notes[:0] = list(dict.fromkeys(
                n for n in map(_auto_record_note, outcomes) if n))
            stuck = services.stuck_prices()
            report.notes += [f"{sym}: {why}." for sym, why in sorted(stuck.items())]
            # what you must act on — a batch left to you, prices the cache
            # can't take on its own — is emailed once, even on a quiet day
            attention = sorted({f"auto-record:{o['alert_session']}"
                                for o in outcomes if _left_to_you(o)}
                               | {f"prices:{sym}" for sym in stuck})
    except Exception as exc:
        log.exception("daily job failed")
        if send and not serviced and state.get("needs_reconciliation"):
            # no prices at all: holds still get their notice and reminder
            try:
                _serve_holds(services, state, expected, clock, may_send)
            except Exception:
                log.exception("couldn't serve the holds")
        _record_failure(state, "daily update", exc, clock, may_send)
        return {"status": "error", "error": str(exc)}

    # when its alert is issued: its orders' deadline is judged then — and
    # again by _deliver, on the live clock immediately before SMTP, if it is
    # emailed (below). Built after it — the close came in, or the Mac woke,
    # after their window had passed — they go nowhere and, like a session the
    # Mac slept through, it decided nothing (a recompute decides as the run
    # it repeats did; a preview shows what the run would)
    issued_at = clock()
    expired = report.actionable and issued_at > alert_deadline(report.session, report.kind)
    unissued = expired and not recompute
    late = expired and bool(unissued or state.get("undecided"))  # (or a recompute of that run)
    # the orders the page offered for this session in their window: a new
    # session's run starts with none, each recompute adds what it puts there
    shown = _shown_in_time(state, report.session) if recompute else []
    orders = _as_kept(report.trades)
    too_late = expired and (late or orders not in shown)
    if too_late:
        # too late to place — said with the orders (`pfm daily --show`), and
        # if they decided nothing, that the next close decides (a recompute
        # decides nothing new: so only if the run it repeats came too late)
        report.notes.append(_too_late_note(report.session, late))
    if preview:  # leaves no trace (run_daily also restores the retry timing)
        return {"status": "preview", "session": report.session, "kind": report.kind,
                "emailed": None, "report": report.to_dict()}
    told = [k for k in state.get("emailed_attention", []) if k in attention]
    news = [k for k in attention if k not in told]
    mail = None
    if may_send and not recompute and (news or should_email(
            report, prefs["email_checkin"], prefs["email_regime_changes"])):
        try:
            # rendered, and the holdings snapshot its delivery check reads
            # taken, before the run records anything: failing here, it records
            # nothing — the failure is reported, and the next try decides the
            # session again (a delivery check that fails is a send that
            # failed: _deliver retries it)
            subject, text, html = render_email(report)
            # what its delivery is checked against, last before SMTP
            # (_obsolete): the holdings its orders were computed on (the
            # ledger version), and the cash they were sized from — its
            # revision, and the cash less what's owed (the funding snapshot)
            fills = ({"alert_session": report.session, "trades": report.trades,
                      "ledger_version": version, "cash_version": cash_version,
                      "cash": report.cash - report.cash_owed,
                      "confirmations": services.ledger.holdings_confirmations()}
                     if report.actionable else None)
        except Exception as exc:
            log.exception("couldn't build the email")
            _record_failure(state, "daily update", exc, clock, may_send)
            return {"status": "error", "error": str(exc)}
        mail = subject, text, html, fills
    if unreported is not None:
        if unreported:
            state["auto_record_unreported"] = unreported
        else:
            state.pop("auto_record_unreported", None)
    emailed = withdrawn = None
    saved = report.to_dict()
    issued = state.get("last_alert") or {}
    issued_email = _saved_status(state, "last_alert")
    email, inherited_id = None, None
    if recompute:
        # a recompute of a processed session is for the dashboard: its alert
        # (if any) already went out or is queued, so it never emails again.
        # The same orders as the alert on the page (kept, a recompute in
        # between), or as the report before it: the same delivery, so the
        # same email status, and a retry that lands later updates both. The
        # alert first: it is the email's own record (older code saved its
        # orders put back by a recompute as not emailed). Different ones
        # weren't sent.
        for key, before in (("last_alert", issued.get("report")),
                            ("last_report_meta", state.get("last_report"))):
            if (before and before.get("session") == report.session
                    and before.get("kind") == saved["kind"]
                    and _orders(before.get("trades")) == _orders(saved["trades"])):
                email, inherited_id = _saved_status(state, key), (state.get(key) or {}).get("id")
                break
        else:
            # ...or as the email older code queued, still in the retry queue,
            # carries (no report id: _carried_by) — its record replaced by a
            # recompute of its own that found others — or the orders the last
            # alert email for the session carried, where the log or a batch
            # older code armed on delivery says (_email_carried)
            pending = state.get("pending_email")
            email = ("queued" if report.actionable and pending
                     and not pending.get("report_id") and _carried_by(pending, saved)
                     else "sent" if report.actionable and _email_carried(state, saved)
                     else "recomputed" if report.actionable else None)
    decided = state.get("last_decision_period")     # (put back if its email doesn't go)
    state["last_processed_session"] = report.session
    state["last_context"] = prior
    if unissued:
        state["undecided"] = prior          # the next close decides in it
    elif not recompute:                     # a recompute decides nothing new
        state.pop("undecided", None)
        if report.decision_day:
            state["last_decision_period"] = report.period
    report_id = inherited_id or uuid.uuid4().hex   # what an email's delivery is matched to
    state["last_report"] = saved
    state["last_report_meta"] = {"ledger_version": version, "email": email, "id": report_id}
    state.pop("last_report_ledger_version", None)        # superseded by the meta
    keep_issued = (recompute and (issued.get("report") or {}).get("session") == report.session
                   and issued_email in ISSUED)
    if report.actionable and not keep_issued:
        # the orders stay on the Execution page until recorded or replaced by
        # a newer alert — a quiet report the next evening doesn't erase them,
        # and a recompute never replaces the orders an email already carried.
        # One that replaces the session's (not emailed) keeps the cash
        # revision they were first offered at: a balance set since, once
        # their trading day opened, may hold fills made from them — the
        # session's fills, whichever of its orders (older code's: none kept)
        first = (issued.get("cash_version")
                 if (issued.get("report") or {}).get("session") == report.session
                 else cash_version)
        state["last_alert"] = {"report": saved, "ledger_version": version, "email": email,
                               "id": report_id, "cash_version": first,
                               # too late to place: not offered to record,
                               # email or not (paused) — the page never offered
                               # them in their window, however many recomputes
                               # since; a recompute back to orders it did offer
                               # isn't
                               "late": too_late}
        if not expired and orders not in shown:
            shown = [*shown, orders]
    # (checked: each of them as it went on — one of older code's lists may
    # hold orders it never checked: _offered)
    state["shown_in_time"] = {"session": report.session, "orders": shown, "checked": True}
    if mail is not None:
        subject, text, html, fills = mail
        emailed = _send_or_queue(state, subject, text, html, clock, report.kind,
                                 report.session, fills, report_id, services=services)
        queued = (state.get("pending_email") or {}).get("report_id") == report_id
        if not emailed and queued:
            _mark_email(state, state["pending_email"], "queued")
        status = state["last_alert"].get("email") if report.actionable else None
        if not expired and status in ("expired", *WITHDRAWN):
            # its first email didn't go: immediately before SMTP its deadline
            # had passed (it took a while to render, say), or the ledger had
            # moved since it was built. The page gets its orders only as this
            # run ends: like orders built too late, they decided nothing
            withdrawn = status if status in WITHDRAWN else None
            _not_sent(state, saved, status, prior, decided,
                      late=status == "expired"
                      or clock() > alert_deadline(report.session, report.kind))
        if emailed:
            told = attention
            _carried(state, attention)                  # what needed you went with it
            state.pop("attention_in_flight", None)
        elif queued:
            # what needs you goes when this does (_deliver); displaced or
            # expired instead, it is still pending and the next report sends it
            state["attention_in_flight"] = {"report_id": report_id, "keys": attention}
    if not may_send and not recompute:   # no email to wait for: the dashboard told you
        state.pop("auto_record_unreported", None)
    if told:
        state["emailed_attention"] = told
    else:
        state.pop("emailed_attention", None)
    state.pop("last_error", None)
    _snapshot(services, report.session)
    log.info("processed %s: %s (emailed=%s)", report.session, report.kind, bool(emailed))
    return {"status": "processed", "session": report.session, "kind": report.kind,
            "emailed": emailed,
            # its email withdrawn last before SMTP: why nothing went out
            **({"withdrawn": withdrawn} if withdrawn else {})}


def weekly_refit(services: Services, refit_all: bool = False) -> list[str]:
    """Fit any missing walk-forward vintages (frozen hyperparameters).

    Vintages are the backtest's yearly fits, so most weeks there is nothing
    new; a new one appears each January, and all are refitted when model
    settings change (or on ``refit_all``). Assets gain or lose optimizer
    eligibility here: one that can't be fitted (too little history, or no
    prices at all) leaves the optimizer rather than hold every decision back
    (``models_ready``). Returns the series whose fit *failed*: their status is
    left alone and the caller reports them.
    """
    log.info("refit job: fitting missing walk-forward vintages")
    _refresh_prices(services)
    done = services.ensure_vintages(refit_all=refit_all)
    for _, asset in services.universe().iterrows():
        sym, status = asset["symbol"], asset["status"]
        if status == "retired" or (sym in done and done[sym] is None):
            continue
        fitted = done.get(sym, False)   # absent: no prices cached for it
        if fitted and status in ("provisional", "insufficient-history"):
            services.ledger.set_asset_status(sym, "active")
        elif not fitted and status in ("active", "provisional") and (
                status == "active" or sym in done):
            services.ledger.set_asset_status(sym, "insufficient-history")
    services.invalidate()
    return sorted(name for name, ok in done.items() if ok is None)


def _last_refit(state: dict) -> datetime | None:
    if state.get("last_refit_at"):
        return datetime.fromisoformat(state["last_refit_at"])
    return None


def model_settings_key(cfg) -> str:
    """Settings baked into fitted vintages; a change makes them stale."""
    return settings_key(cfg)


def _refresh_prices(services: Services) -> None:
    """The refit's refresh. With no market data after it (no provider
    answering over a deleted cache, say) it fails saying so, as the daily
    run does — not on a missing column further on ("KeyError: '^GSPC'")."""
    services.refresh_prices()
    if services.latest_session() is None:
        raise RuntimeError("price cache has no market data after refresh")


def _models_ready(services: Services) -> bool:
    """The refit's due-check, on a price cache it can read. One that's
    deleted (a refused history's note says to, to download every series
    afresh), unreadable or without market data is downloaded first — the
    refit's own first step, which a due-check failing on it never reached:
    "model refit failed" every tick, and nothing rebuilt it until the next
    session's run. Deleted while the service holds its closes in memory, it
    is downloaded too, on the next tick. A refit isn't forced by it: the
    weekly schedule stands."""
    try:
        readable = services.price_cache_exists() and services.latest_session() is not None
    except (OSError, ValueError):   # unreadable until a refresh rebuilds it
        readable = False
    if not readable:
        _refresh_prices(services)
    return services.models_ready()


def run_weekly_refit(services: Services, *, force: bool = False,
                     now: datetime | None = None, send: bool = True) -> dict:
    """Refit when due: weekly, preferring weekends; overdue after 8 days; and
    immediately when vintages are missing or model settings changed."""
    now = _now(now)
    clock = _job_clock(now)        # a refit can take an hour, or wait on the lock
    with job_lock():
        state = load_state()
        last = _last_refit(state)
        stale_settings = state.get("model_settings") != model_settings_key(services.cfg)
        try:
            if not force and last is not None and not stale_settings and _models_ready(services):
                age = now - last
                if age < timedelta(days=6, hours=12):
                    return {"status": "up_to_date", "last_refit_at": _iso(last)}
                if now.weekday() < 5 and age < timedelta(days=8):
                    return {"status": "waiting_for_weekend", "last_refit_at": _iso(last)}
            failed = weekly_refit(services, refit_all=force)
            if failed:
                raise RuntimeError(f"could not fit {', '.join(failed)} (see data/logs/)")
        except Exception as exc:
            log.exception("weekly refit failed")
            may_send = send and alert_prefs(services)["email_enabled"]
            _record_failure(state, "model refit", exc, clock, may_send)
            save_state(state)
            return {"status": "error", "error": str(exc)}
        state["last_refit_at"] = _iso(now)
        state["model_settings"] = model_settings_key(services.cfg)
        save_state(state)
        return {"status": "refit", "at": state["last_refit_at"]}


def catch_up(services: Services) -> None:
    """Run whatever is due — safe to call any time (startup, timer, wake).
    Models first: a decision must never be made before they're ready."""
    for job in (run_weekly_refit, run_daily):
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
