"""Daily signal report: what (if anything) to do after a session's close.

Mirrors the backtest's decision schedule so alerts fire exactly when the
validated strategy would have traded:

- **Decision day** — the first processed session of each decision period
  (``rebalance_frequency``: weekly = first session of the ISO week, monthly =
  first session of the month). If the Mac slept through that session, the next
  processed session makes the period's decision instead, so nothing is
  skipped.
- **Regime trigger** — a sustained market-regime flip (``make_regime_trigger_fn``,
  the backtest's own trigger), checked over every session since the last
  processed one. Only acted on when ``regime_trigger_enabled``.
- Either way the configured trade rule (smart rule ± band) decides whether
  trading is worth its cost, via ``Services.suggestions``.

The report is plain data; ``render_email`` turns it into subject/text/HTML.
"""

from __future__ import annotations

import html as _html
from dataclasses import asdict, dataclass, field
from datetime import date, datetime

import pandas as pd

from core.backtest import make_regime_trigger_fn
from core.calendar import REGULAR_CLOSE, next_trading_day, session_close, week_key
from core.execution.tactics import WINDOW_OPEN, window_close

DASHBOARD_URL = "http://localhost:8000"
GREEN, RED, INK, MUTED = "#00C805", "#FF5000", "#1b1b1d", "#6f7377"


def period_key(day: date, frequency: str) -> str:
    """Label of the decision period containing ``day``."""
    if frequency == "monthly":
        return f"{day.year}-{day.month:02d}"
    return week_key(day)


@dataclass
class SignalReport:
    session: str
    generated_at: str
    kind: str                       # rebalance | urgent | hold | quiet
    decision_day: bool
    period: str
    trigger_fired: bool
    market: dict | None
    action: str                     # rebalance | hold
    smart_rule: dict | None
    trades: list[dict] = field(default_factory=list)
    target_top: list[dict] = field(default_factory=list)
    capital: float = 0.0            # the holdings sized, plus the cash less what's owed
    cash: float = 0.0
    unmanaged: list[dict] = field(default_factory=list)
    asset_flips: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    cash_owed: float = 0.0          # buys recorded beyond the cash (none in older reports)

    @property
    def actionable(self) -> bool:
        return self.kind in ("rebalance", "urgent")

    def to_dict(self) -> dict:
        return asdict(self)


def _trigger_fired_since(services, last_processed: str | None, session: pd.Timestamp) -> bool:
    cfg = services.cfg
    probs = services._market_probs()
    if probs is None or len(probs) < 2:
        return False
    trigger = make_regime_trigger_fn(probs, cfg.regime_trigger_threshold,
                                     cfg.regime_trigger_consecutive_closes)
    start = pd.Timestamp(last_processed) if last_processed else probs.index[-2]
    window = probs.index[(probs.index > start) & (probs.index <= session)]
    return any(trigger(d) for d in window)


def _market_change(services, last_processed: str | None) -> dict | None:
    regime = services.market_regime()
    if regime is None:
        return None
    probs = services._market_probs()
    prev = None
    if last_processed is not None:
        before = probs.loc[:pd.Timestamp(last_processed)]
        if len(before):
            prev = str(before.iloc[-1].idxmax())
    elif len(probs) > 1:
        prev = str(probs.iloc[-2].idxmax())
    return {
        "regime": regime["regime"],
        "p_bear": float(regime["probabilities"].get("bear", 0.0)),
        "previous_regime": prev,
        "changed": prev is not None and prev != regime["regime"],
        "as_of": regime["as_of"],
    }


def _held_asset_flips(services, held: set[str]) -> list[dict]:
    flips = []
    for row in services.asset_regimes():
        if row["symbol"] not in held or row["p_bear"] is None or row["p_bear_prev"] is None:
            continue
        now_bear, was_bear = row["p_bear"] > 0.5, row["p_bear_prev"] > 0.5
        if now_bear != was_bear:
            flips.append({"symbol": row["symbol"], "to": "bear" if now_bear else "bull",
                          "p_bear": row["p_bear"]})
    return flips


def build_report(services, last_processed: str | None = None,
                 last_period: str | None = None, now: datetime | None = None) -> SignalReport:
    """Assemble the report for the newest session in the price cache."""
    cfg = services.cfg
    session_ts = services.latest_session()
    if session_ts is None:
        raise RuntimeError("no market data in the price cache")
    session = session_ts.date()
    frequency = getattr(cfg, "rebalance_frequency", "weekly")
    period = period_key(session, frequency)
    decision_day = period != last_period
    fired = _trigger_fired_since(services, last_processed, session_ts)
    trigger_on = getattr(cfg, "regime_trigger_enabled", True)

    sugg = services.suggestions()
    opt = services.optimal()
    held = {h["symbol"] for h in services.portfolio_summary().get("holdings", [])}
    notes: list[str] = []
    # what's owed comes off the cash the orders are sized and funded from
    owed = float(sugg.get("cash_owed") or 0.0)
    less = f", less ${owed:,.2f} owed," if owed >= 0.005 else ""
    if sugg["capital"] <= 0 and less:
        notes.append(f"Buys recorded beyond the ledger's cash left ${owed:,.2f} owed, as much "
                     "as the strategy's holdings and cash are worth, so trades can't be sized: "
                     "record the sale that paid for them, or enter the cash your brokerage "
                     "shows.")
    elif sugg["capital"] <= 0:
        notes.append("No holdings or cash are recorded, so trades can't be sized. "
                     "Enter your cash and positions in the app.")
    last_trade = services.ledger.last_trade_date()
    if last_trade:
        notes.append(f"Trade sizes assume the holdings recorded in the app "
                     f"(last recorded trade: {last_trade}).")
    funding = sugg.get("funding") or {}
    short = funding.get("buys_requested", 0.0) - funding.get("buys_funded", 0.0)
    if sugg.get("unpriced"):
        notes.append(f"No final close on {session.isoformat()} for "
                     f"{', '.join(sugg['unpriced'])}: no order for "
                     f"{'it' if len(sugg['unpriced']) == 1 else 'them'}, and "
                     "not counted in the sizing.")
    if sugg["unmanaged"]:
        names = ", ".join(u["symbol"] for u in sugg["unmanaged"])
        notes.append(f"Held outside the strategy (not optimized, never auto-traded): {names}.")

    urgent = fired and trigger_on and not decision_day
    if (decision_day or urgent) and sugg["action"] == "rebalance":
        kind = "urgent" if urgent else "rebalance"
    elif decision_day:
        kind = "hold"
    else:
        kind = "quiet"

    if short >= 0.01 and (decision_day or urgent):
        budget = max(funding["cash"] + funding["sell_proceeds"], 0.0)
        if kind in ("rebalance", "urgent"):
            notes.append(f"Buys trimmed by ${short:,.2f} to fit your cash{less} plus this "
                         f"alert's sells (${budget:,.2f}): no order spends money you "
                         "don't have.")
        elif sugg.get("wanted_trade"):
            notes.append(f"The target calls for ${funding['buys_requested']:,.2f} of buys, "
                         f"but your cash{less} plus the sells worth placing cover only "
                         f"${budget:,.2f}, so there is nothing to place. Add cash to let "
                         "it rebalance.")

    top = []
    if opt:
        top = [{"symbol": s, "weight": float(w)} for s, w in opt["top10"].items()]
    return SignalReport(
        session=session.isoformat(),
        generated_at=(now or datetime.now().astimezone()).isoformat(timespec="seconds"),
        kind=kind,
        decision_day=decision_day,
        period=period,
        trigger_fired=fired,
        market=_market_change(services, last_processed),
        action=sugg["action"],
        smart_rule=sugg.get("smart_rule"),
        trades=sugg["trades"] if kind in ("rebalance", "urgent") else [],
        target_top=top,
        capital=float(sugg["capital"]),
        cash=float(sugg["cash"]),
        cash_owed=owed,
        unmanaged=sugg["unmanaged"],
        asset_flips=_held_asset_flips(services, held),
        notes=notes,
    )


def should_email(report: SignalReport, checkin: bool = True,
                 regime_changes: bool = True) -> bool:
    if report.actionable:
        return True
    if report.kind == "hold" and checkin:
        return True
    if regime_changes and report.market and report.market["changed"]:
        return True
    return False


# ------------------------------------------------------------------ rendering


def _usd(x: float) -> str:
    return f"${abs(x):,.2f}"


def _capital(report: SignalReport) -> str:
    """The strategy capital and the cash it counts: less what's owed, which
    can take the capital below $0."""
    owed = f", less {_usd(report.cash_owed)} owed" if report.cash_owed >= 0.005 else ""
    sign = "-" if report.capital <= -0.005 else ""
    return f"Strategy capital {sign}{_usd(report.capital)} (cash {_usd(report.cash)}{owed})."


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def _next_session_label(session: str) -> str:
    nxt = next_trading_day(date.fromisoformat(session))
    return nxt.strftime("%a %b %-d")


def _early_close(session: str) -> str:
    """Said beside the timing when the session the orders are for closes
    early: an urgent alert's orders are placed, and its email resent
    unchanged, until that close; a rebalance's window (_window) ends half an
    hour before it, and so do its retries (jobs.alert_deadline)."""
    nxt = next_trading_day(date.fromisoformat(session))
    close = session_close(nxt)
    if close == REGULAR_CLOSE:
        return ""
    return f" ({nxt:%a %b %-d} is an early close: the market closes at {close:%H:%M} ET)"


def _window(session: str) -> str:
    """When to place a patient rebalance's orders: 10:00 to 15:30 ET, or to
    half an hour before an early close (12:30), which is said."""
    nxt = next_trading_day(date.fromisoformat(session))
    return (f"between {WINDOW_OPEN:%H:%M} and {window_close(session_close(nxt)):%H:%M} ET"
            + _early_close(session))


def subject_for(report: SignalReport) -> str:
    m = report.market or {}
    regime = (m.get("regime") or "?").upper()
    n = len(report.trades)
    if report.kind == "urgent":
        return (f"[PFM] URGENT: market regime flipped to {regime} — "
                f"{n} trade{'s' * (n != 1)} for {_next_session_label(report.session)}")
    if report.kind == "rebalance":
        return (f"[PFM] Rebalance: {n} trade{'s' * (n != 1)} for "
                f"{_next_session_label(report.session)} · market {regime}")
    if m.get("changed"):
        return f"[PFM] Market regime changed to {regime} — no trades needed"
    if report.kind == "hold":
        return f"[PFM] Check-in: no trades needed · market {regime}"
    return f"[PFM] Update for {report.session} · market {regime}"


def _why(report: SignalReport) -> str:
    sr = report.smart_rule
    if not sr:
        return ""
    return (f"Smart trading rule: expected gain {sr['expected_gain_bps']:+.1f} bps over "
            f"{sr['horizon_days']} days vs cost {sr['cost_bps']:.1f} bps "
            f"(net {sr['net_benefit_bps']:+.1f} bps).")


def render_text(report: SignalReport) -> str:
    m = report.market or {}
    lines = [subject_for(report).replace("[PFM] ", ""), ""]
    if m:
        lines.append(f"Market regime: {m['regime'].upper()} (P(bear) = {m['p_bear']:.0%})"
                     + (f", changed from {m['previous_regime'].upper()}" if m["changed"] else ""))
    lines.append(f"Data through {report.session}. {_capital(report)}")
    lines.append("")
    if report.trades:
        lines.append("ORDERS (place sells first; their proceeds fund the buys):")
        for i, t in enumerate(report.trades, 1):
            lines.append(f"  {i}. {t['side'].upper():4s} {t['symbol']:6s} {_usd(t['dollars']):>12s}"
                         f"  (~{t['quantity']:.4f} sh @ {_usd(t['price'])})"
                         f"  {_pct(t['current_weight'])} -> {_pct(t['target_weight'])}"
                         + ("" if t["pdt"]["allowed"] else f"  BLOCKED: {t['pdt']['reason']}"))
        lines.append("")
        if report.kind == "urgent":
            lines.append("Timing: regime-triggered — use marketable limit orders near the "
                         f"open{_early_close(report.session)}.")
        else:
            lines.append(f"Timing: {_window(report.session)}. Tight-spread ETFs: marketable "
                         "limit. Wider spreads: limit at the mid, reprice after a few minutes.")
        lines.append(_why(report))
        lines.append(f"After trading, record the fills: {DASHBOARD_URL} -> Execution "
                     "-> 'Record as executed'.")
    elif report.kind == "hold":
        lines.append("No trades needed this period: " + (_why(report) or "within tolerance."))
    if report.asset_flips:
        lines.append("")
        lines.append("Regime changes in your holdings: " + ", ".join(
            f"{f['symbol']} -> {f['to']}" for f in report.asset_flips))
    if report.target_top:
        lines.append("")
        lines.append("Target portfolio: " + ", ".join(
            f"{t['symbol']} {_pct(t['weight'], 0)}" for t in report.target_top))
    if report.notes:
        lines.append("")
        lines.extend(f"Note: {n}" for n in report.notes)
    lines.append("")
    lines.append(f"Dashboard: {DASHBOARD_URL}  ·  Not investment advice.")
    return "\n".join(lines)


def render_html(report: SignalReport) -> str:
    esc = _html.escape
    m = report.market or {}
    bear = m.get("regime") == "bear"
    banner_bg = "#fff1eb" if bear else "#eefbea"
    banner_fg = RED if bear else GREEN
    cell = "padding:6px 10px;border-bottom:1px solid #e9eaec;"
    parts = [
        f'<div style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;color:{INK};'
        f'max-width:640px;font-size:14px;line-height:1.45">',
        f'<div style="background:{banner_bg};padding:12px 16px;border-radius:10px;'
        f'margin-bottom:16px"><strong style="color:{banner_fg}">'
        f'{esc((m.get("regime") or "unknown").upper())} market</strong>'
        f'<span style="color:{MUTED}"> · P(bear) {m.get("p_bear", 0):.0%}'
        + (f' · changed from {esc(m["previous_regime"].upper())}' if m.get("changed") else "")
        + f' · data through {esc(report.session)}</span></div>',
    ]
    if report.trades:
        title = ("Urgent rebalance (regime trigger)" if report.kind == "urgent"
                 else "Rebalance")
        parts.append(f'<h2 style="font-size:18px;margin:0 0 6px">{title} — place sells first</h2>')
        parts.append('<table style="border-collapse:collapse;width:100%;font-size:14px">')
        parts.append(f'<tr style="color:{MUTED};text-align:left">'
                     f'<th style="{cell}">#</th><th style="{cell}">Order</th>'
                     f'<th style="{cell};text-align:right">Amount</th>'
                     f'<th style="{cell};text-align:right">≈ Shares</th>'
                     f'<th style="{cell};text-align:right">Weight</th></tr>')
        for i, t in enumerate(report.trades, 1):
            color = RED if t["side"] == "sell" else GREEN
            blocked = "" if t["pdt"]["allowed"] else (
                f'<div style="color:{RED};font-size:12px">blocked: {esc(t["pdt"]["reason"])}</div>')
            parts.append(
                f'<tr><td style="{cell}">{i}</td>'
                f'<td style="{cell}"><strong style="color:{color}">{t["side"].upper()}</strong> '
                f'<strong>{esc(t["symbol"])}</strong>{blocked}</td>'
                f'<td style="{cell};text-align:right">{_usd(t["dollars"])}</td>'
                f'<td style="{cell};text-align:right">{t["quantity"]:.4f}</td>'
                f'<td style="{cell};text-align:right;color:{MUTED}">'
                f'{_pct(t["current_weight"])} → {_pct(t["target_weight"])}</td></tr>')
        parts.append("</table>")
        timing = (f"Regime-triggered: marketable limit orders near the open"
                  f"{_early_close(report.session)}."
                  if report.kind == "urgent" else
                  f"Trade {_window(report.session)}. Tight-spread ETFs: marketable limit; "
                  "wider spreads: limit at the mid, reprice after a few minutes.")
        parts.append(f'<p style="color:{MUTED};font-size:13px">{esc(timing)}<br>'
                     f'{esc(_why(report))}</p>')
        parts.append(f'<p><a href="{DASHBOARD_URL}" style="color:{INK}">Open the dashboard</a>'
                     " → Execution → <em>Record as executed</em> to log your fills.</p>")
    elif report.kind == "hold":
        parts.append('<h2 style="font-size:18px;margin:0 0 6px">No trades needed</h2>')
        parts.append(f'<p style="color:{MUTED}">{esc(_why(report) or "Within tolerance.")}</p>')
    if report.asset_flips:
        flips = ", ".join(f"{esc(f['symbol'])} → {esc(f['to'])}" for f in report.asset_flips)
        parts.append(f"<p><strong>Regime changes in your holdings:</strong> {flips}</p>")
    if report.target_top:
        rows = "".join(
            f'<tr><td style="padding:3px 10px 3px 0"><strong>{esc(t["symbol"])}</strong></td>'
            f'<td style="padding:3px 0;text-align:right">{_pct(t["weight"], 1)}</td></tr>'
            for t in report.target_top)
        parts.append('<h3 style="font-size:15px;margin:18px 0 4px">Target portfolio</h3>'
                     f'<table style="font-size:13px">{rows}</table>')
    parts.append(f'<p style="color:{MUTED};font-size:12px;margin-top:18px">'
                 f'{esc(_capital(report))}<br>'
                 + "<br>".join(esc(n) for n in report.notes)
                 + "<br>Not investment advice.</p></div>")
    return "".join(parts)


def render_email(report: SignalReport) -> tuple[str, str, str]:
    return subject_for(report), render_text(report), render_html(report)
