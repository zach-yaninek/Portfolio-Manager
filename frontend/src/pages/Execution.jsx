import { useCallback, useEffect, useRef, useState } from "react";
import { fmtDateTime, fmtPct, fmtUsd, get, post, put } from "../api.js";

const RECOMPUTE_MSG = {
  processed: (r) => `Recomputed the ${r.session} signal: ${r.kind}.`,
  no_new_bar: (r) => `The ${r.expected} close isn't final yet, so there is nothing new to ` +
    "compute; it is retried automatically.",
  incomplete_closes: (r) => `Waiting for final closes: ${(r.missing ?? []).join(", ")}.`,
  awaiting_fills: (r) => `Waiting for auto-record to book the ${r.alert_session} alert's ` +
    `fills (${r.waiting}); the signal follows once they're in.`,
  awaiting_reconciliation: (r) => `No new orders until the ${(r.alerts ?? []).join(" and ")} ` +
    "alert's trades are settled (see Alerts).",
  models_not_ready: (r) => "Regime models are still being fitted" +
    (r.missing?.length ? ` (${r.missing.join(", ")})` : "") + "; try again in a few minutes.",
  error: (r) => `Failed: ${r.error}`,
};

function recomputeMessage(r) {
  const base = (RECOMPUTE_MSG[r.status] ?? (() => `Done (${r.status}).`))(r);
  return base + (r.email_sent ? ` Emailed: ${r.email_sent}.` : "");
}

function signed(x) {
  return `${x >= 0 ? "+" : ""}${x}`;
}

// One alert auto-record couldn't book: no new orders until you say the ledger
// shows what you did, with the cash your brokerage shows (fills entered on the
// Portfolio page or imported moved none), or sync with your brokerage.
function HoldLine({ hold, ledgerCash, busy, onSettle }) {
  const [cash, setCash] = useState("");
  const value = cash.trim() === "" ? NaN : Number(cash);
  const valid = Number.isFinite(value) && value >= 0;
  return (
    <div className="sub" style={{ marginTop: 8 }}>
      No new orders until the {hold.alert_session} alert's trades are settled — auto-record
      didn't book them ({hold.reason}). First record the ones you made that aren't in the
      ledger yet (Record as executed for that alert's orders, ticking only those). Then
      enter the cash your brokerage shows and press Nothing more to record — also if you
      didn't trade. A brokerage sync with your cash does both.{" "}
      <input className="cell" type="number" step="0.01" min="0" value={cash}
        placeholder="brokerage cash" aria-label="Cash your brokerage shows"
        style={{ width: 130 }} onChange={(e) => setCash(e.target.value)} />{" "}
      <button className="ghost" disabled={busy || !valid} onClick={() => onSettle(value)}>
        Nothing more to record
      </button>
      {ledgerCash != null && <> (the ledger has {fmtUsd(ledgerCash)})</>}
    </div>
  );
}

function Alerts({ onRecomputed, onCashSaved, refresh }) {
  const [status, setStatus] = useState(null);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    get("/api/alerts/status").then(setStatus).catch(() => setStatus(null));
  }, []);
  // ...and again when the page asks (refresh: a record refused because the
  // ledger changed, e.g. auto-record booked the alert's fills meanwhile)
  useEffect(load, [load, refresh]);

  const act = async (fn, ok) => {
    setBusy(true);
    setMsg("");
    try {
      const res = await fn();
      setMsg(ok(res));
      load();
    } catch (err) {
      setMsg(err.message);
      load();       // e.g. a hold settled elsewhere, or the ledger it showed changed
    } finally {
      setBusy(false);
    }
  };

  const toggle = (key) =>
    act(() => put("/api/settings", { [key]: !status.prefs[key] }), () => "Saved.");

  if (!status) return null;
  const email = status.email;
  const report = status.last_report;

  return (
    <section>
      <h2>Alerts</h2>
      <div className="stat-row">
        <div className="stat">
          <div className="v" style={{ fontSize: 18 }}>
            {email.configured ? "Email on" : "Not set up"}
          </div>
          <div className="k">
            {email.configured ? email.recipients.join(", ") : "run `pfm email setup` once"}
          </div>
        </div>
        <div className="stat">
          <div className="v" style={{ fontSize: 18 }}>{status.last_processed_session ?? "—"}</div>
          <div className="k">last close processed</div>
        </div>
        <div className="stat">
          <div className="v" style={{ fontSize: 18 }}>
            {status.last_email ? fmtDateTime(status.last_email.at) : "—"}
          </div>
          <div className="k">{status.last_email ? status.last_email.subject : "last email"}</div>
        </div>
      </div>
      {report?.kind && (
        <div className="sub" style={{ marginTop: 10 }}>
          latest signal: <strong>{report.kind}</strong> for {report.session}
          {status.next_runs?.daily_inference &&
            ` · next scheduled check ${fmtDateTime(status.next_runs.daily_inference)}`}
        </div>
      )}
      {!status.scheduler_running && (
        <div className="sub" style={{ marginTop: 6 }}>
          Scheduler is off in this process (PFM_SCHEDULER=0) — no automatic alerts.
        </div>
      )}
      {/* a stop only you can end (orders on hold) is the hold line below */}
      {status.last_error && !status.last_error.waits_for_you && (
        <div className="error">
          {status.last_error.what} failed {fmtDateTime(status.last_error.at)}:{" "}
          {status.last_error.error} — retrying automatically.
        </div>
      )}
      {status.pending_email && (
        <div className="sub">An alert email failed to send and will be retried.</div>
      )}
      <div style={{ display: "flex", gap: 10, marginTop: 14, flexWrap: "wrap" }}>
        <button className="ghost" disabled={busy || !email.configured}
          onClick={() => act(() => post("/api/alerts/test", {}), () => "Test email sent.")}>
          Send test email
        </button>
        <button className="ghost" disabled={busy}
          onClick={() => act(() => post("/api/jobs/daily?force=true", {}),
            (r) => { onRecomputed?.(); return recomputeMessage(r); })}>
          Recompute signal now
        </button>
        {[["email_checkin", "check-in email when nothing to do"],
          ["email_regime_changes", "email on market regime changes"]].map(([key, label]) => (
          <label key={key} className="toggle">
            <input type="checkbox" checked={status.prefs[key]} disabled={busy}
              onChange={() => toggle(key)} />
            {label}
          </label>
        ))}
        <label className="toggle">
          <input type="checkbox" checked={status.auto_record_fills} disabled={busy}
            onChange={() => act(() => put("/api/settings",
              { auto_record_fills: !status.auto_record_fills }),
              // the orders' pre-selection depends on it: reload them too
              () => { onRecomputed?.(); return "Saved."; })} />
          assume I trade each alert (auto-record fills at the next close)
        </label>
      </div>
      {(status.needs_reconciliation?.holds ?? []).map((h) => (
        <HoldLine key={h.id} hold={h} ledgerCash={status.cash} busy={busy}
          // said of the ledger shown here: a fill or cash change since settles nothing
          onSettle={(cash) => act(() => post("/api/holdings/confirm", {
            hold_id: h.id, cash,
            expected_version: status.ledger_version ?? null, expected_cash: status.cash }),
            // cash changed: the header shows it, the orders and preview are sized from it
            (res) => {
              onCashSaved?.(res.cash);
              onRecomputed?.();
              return "Noted: orders resume with the next run.";
            })} />
      ))}
      {(status.auto_record_log ?? [])
        // a batch still waiting means nothing once auto-record is switched off
        .filter((r) => status.auto_record_fills || !r.waiting)
        .map((r, i) => (
          <div key={i} className="sub" style={{ marginTop: i ? 2 : 8 }}>
            {autoRecordLine(r)}
          </div>
        ))}
      {msg && <div className="sub" style={{ marginTop: 8 }}>{msg}</div>}
    </section>
  );
}

// shares as entered: no padding zeros (15, 1.7, 0.123456)
const fmtShares = (x) => x.toLocaleString("en-US", { maximumFractionDigits: 6 });

// an order's fills recorded as executed for its alert (alert.executed): its
// shares, and their average price
function executedFill(executed, t) {
  const legs = (executed ?? []).filter((l) => l.symbol === t.symbol && l.side === t.side);
  if (!legs.length) return null;
  const shares = legs.reduce((n, l) => n + l.quantity, 0);
  return { shares, price: legs.reduce((n, l) => n + l.quantity * l.price, 0) / shares };
}

// markBlocked: why an order can't be marked executed on its own right now
// (null: it can) — said on its disabled button. more: orders already
// recorded as executed that take another fill (Add a fill: the rest of a
// partly filled order), onMore opens one
function FillTable({ trades, fills, setFill, executed, onMark, markBlocked, busy,
                     more, onMore }) {
  return (
    <table>
      <thead>
        <tr>
          <th></th><th>Side</th><th>Symbol</th><th className="num">Amount</th>
          <th className="num">Shares filled</th><th className="num">Fill price</th>
          <th className="num">Now → target</th><th>PDT</th><th></th>
        </tr>
      </thead>
      <tbody>
        {trades.map((t) => {
          const recorded = executedFill(executed, t);
          // recorded, and not taking another fill: shown as done
          const done = recorded && !more[t.symbol] ? recorded : null;
          return (
            <tr key={t.symbol} className={done ? "executed" : undefined}
              style={{ opacity: !done && t.pdt?.allowed === false ? 0.5 : 1 }}>
              <td>
                <input type="checkbox" checked={!recorded && !!fills[t.symbol]?.on}
                  disabled={!!recorded} aria-label={`Select ${t.side} ${t.symbol}`}
                  onChange={(e) => setFill(t.symbol, { on: e.target.checked })} />
              </td>
              <td><span className={`pill ${t.side}`}>{t.side}</span></td>
              <td><strong>{t.symbol}</strong></td>
              <td className="num">{fmtUsd(Math.abs(t.dollars))}</td>
              <td className="num">
                {done ? fmtShares(done.shares) : (
                  <input className="cell" type="number" step="any" min="0"
                    value={fills[t.symbol]?.quantity ?? ""}
                    onChange={(e) => setFill(t.symbol, { quantity: e.target.value })} />
                )}
              </td>
              <td className="num">
                {done ? fmtUsd(done.price) : (
                  <input className="cell" type="number" step="any" min="0"
                    value={fills[t.symbol]?.price ?? ""}
                    onChange={(e) => setFill(t.symbol, { price: e.target.value })} />
                )}
              </td>
              <td className="num muted">
                {fmtPct(t.current_weight)} → {fmtPct(t.target_weight)}
              </td>
              <td className="muted" style={{ maxWidth: 200 }}>
                {t.pdt?.is_day_trade ? t.pdt.reason : "—"}
              </td>
              <td>
                {done ? (
                  <>
                    <span className="pill done">✓ Executed</span>{" "}
                    <button className="ghost row" disabled={busy}
                      title={`Record another ${t.symbol} fill for this order (the rest ` +
                        "of a partly filled one)"}
                      onClick={() => onMore(t.symbol)}>
                      Add a fill
                    </button>
                  </>
                ) : (
                  <>
                    {recorded && (
                      <span className="sub">{fmtShares(recorded.shares)} recorded · </span>
                    )}
                    <button className="ghost row" disabled={busy || !!markBlocked}
                      title={markBlocked ?? `Record this ${t.side} as executed, at the ` +
                        "shares and price shown"}
                      onClick={() => onMark(t.symbol)}>
                      Mark executed
                    </button>
                  </>
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function autoRecordLine(r) {
  if (r.skipped) return `Auto-record skipped for the ${r.alert_session} alert: ${r.skipped}.`;
  if (r.will_hold) {
    return `Auto-record can't book the ${r.alert_session} alert's trades: ${r.will_hold}. ` +
      "As things stand, the next run holds new orders until you settle them.";
  }
  if (r.waiting) {
    return `Auto-record is waiting to book the ${r.alert_session} alert's fills: ${r.waiting}.`;
  }
  return `Auto-recorded ${r.count} fills from the ${r.alert_session} alert at ` +
    `${r.fill_session} closes.`;
}

const EMAIL_NOTE = {
  sent: " — the signal your alert email carried.",
  queued: " — its alert email failed to send and is being retried.",
  dropped: " — its email failed to send, and another took its place in the retry queue: " +
    "it won't be sent.",
  expired: " — its alert email couldn't be sent before the orders expired.",
  withdrawn: " — its alert email was withdrawn unsent: trades were recorded since it was " +
    "computed, and the same orders could repeat them.",
  // one an earlier version queued without noting when its orders were computed
  withdrawn_since_close: " — its alert email was withdrawn unsent: trades were recorded " +
    "after its session closed, and the earlier version of the app that queued it didn't " +
    "note when its orders were computed, so the same orders could repeat them.",
  unfunded: " — its alert email was withdrawn unsent: its buys need more than your cash, " +
    "less what's owed, plus its sells.",
  recomputed: " — recomputed after the alert: these orders were not emailed.",
  // an earlier version's email log says an alert for this session went out, not with what
  unconfirmed: " — an alert email for this session went out, but an earlier version of " +
    "the app didn't record which orders it carried.",
  none: " — no alert email went out for it.",
};

const KIND_LABEL = {
  rebalance: "REBALANCE", urgent: "URGENT REBALANCE", hold: "HOLD", quiet: "NO DECISION DUE",
};

export default function Execution({ onCashChange, onCashSaved, onCashLoaded }) {
  const [signal, setSignal] = useState(undefined);   // saved report: what the alert said
  const [preview, setPreview] = useState(null);      // current optimizer output
  const [error, setError] = useState("");
  const [spread, setSpread] = useState(4);
  const [urgent, setUrgent] = useState(false);
  const [tactic, setTactic] = useState(null);
  const [fills, setFills] = useState({});
  // orders recorded as executed that take another fill (Add a fill)
  const [more, setMore] = useState({});
  const [execDate, setExecDate] = useState("");
  const [recording, setRecording] = useState(false);
  const [recorded, setRecorded] = useState("");
  // the cash your brokerage shows now: asked for once your cash was set after
  // the alert (it may already include its fills), never pre-filled
  const [brokerCash, setBrokerCash] = useState("");
  const filledFor = useRef(undefined);   // the alert the fill edits are for
  const [alertsShown, setAlertsShown] = useState(0);   // reloads the Alerts section

  // keep: after a record refused for the cash alone, the edits stay (the
  // fills you made are the same) while the cash and what it says reload.
  // refused: after any refused record — if other orders replaced the ones
  // the form was for (a newer alert, a recompute), none is pre-selected:
  // nothing you reviewed. Resolves to whether they were replaced.
  const load = useCallback((keep = false, refused = false) =>
    get("/api/signals/latest")
      .then((report) => {
        setSignal(report);
        // fill defaults come from the last alert's own orders (they stay here
        // after a quieter close, until recorded or replaced by a newer alert);
        // pre-select only if nothing was recorded since that alert
        const alert = report?.alert;
        // ...for the same alert and orders (a recompute may replace them)
        const key = alert ? JSON.stringify([alert.session, (alert.trades ?? []).map(
          (t) => [t.symbol, t.side, t.quantity, t.price])]) : null;
        const replaced = filledFor.current !== undefined && filledFor.current !== key;
        if (keep === true && !replaced) return false;
        filledFor.current = key;
        const next = {};
        (alert?.trades ?? []).forEach((t) => {
          // an alert whose email expired or was withdrawn unsent (trades since, or
          // buys the cash no longer covers), or too late to place (never on the
          // page in its window; alerts paused: no email),
          // was never yours to execute — nor, as far as anything says, one an
          // earlier version's email may not have carried (unconfirmed),
          // orders auto-record will book are left to it, and a brokerage sync
          // after their session closed already shows what you hold
          next[t.symbol] = { on: !(refused && replaced) && !alert.recorded &&
                                 !alert.synced_after && !alert.late &&
                                 !["expired", "withdrawn", "withdrawn_since_close", "unfunded",
                                   "unconfirmed"].includes(alert.email) &&
                                 !alert.auto_record && t.pdt?.allowed !== false,
                             quantity: t.quantity, price: t.price };
        });
        setFills(next);
        setMore({});
        // fills are dated the session the orders were for (editable): an
        // import of that day's real fills then replaces them, never doubles
        setExecDate(alert?.execution_date ?? "");
        return refused && replaced;
      })
      .catch((e) => { setError(e.message); return false; })
      .finally(() => {
        get("/api/suggestions").then(setPreview).catch(() => setPreview(null));
      }), []);
  useEffect(() => { load(); }, [load]);

  useEffect(() => {
    get(`/api/tactic?spread_bps=${spread}&urgent=${urgent}`).then(setTactic).catch(() => {});
  }, [spread, urgent]);

  const setFill = (sym, patch) => setFills((f) => ({ ...f, [sym]: { ...f[sym], ...patch } }));

  // how: "net" moves your cash by the fills' net; "cash" saves the cash your
  // brokerage shows now with them; "shares" leaves your cash as it is.
  // only: one order's symbol — Mark executed on its row records that fill
  // alone, ticked or not; the page then stays, your edits to the others kept.
  // An order already recorded as executed for the alert is sent again only
  // as another fill of its own (Add a fill, then Mark executed on its row).
  const recordFills = async (how, only = null) => {
    const executed = signal?.alert?.executed;
    const trades = (signal?.alert?.trades ?? [])
      .filter((t) => (only ? t.symbol === only : fills[t.symbol]?.on) &&
                     (!executedFill(executed, t) || (only && more[only])))
      .map((t) => ({ symbol: t.symbol, side: t.side,
                     quantity: Number(fills[t.symbol]?.quantity),
                     price: Number(fills[t.symbol]?.price) }));
    if (!trades.length) return;
    if (trades.some((t) => !(t.quantity > 0) || !(t.price > 0))) {
      setRecorded(only ? `Enter the shares and price of your ${only} fill (above zero) to ` +
                         "mark it executed."
                       : "Every selected fill needs shares and a price above zero.");
      return;
    }
    setRecording(true);
    setRecorded("");
    try {
      const res = await post("/api/trades/executed", {
        trades, executed_at: execDate || null,
        ...(how === "cash" ? { cash: Number(brokerCash) } : { adjust_cash: how !== "shares" }),
        // the ledger this form was filled against: a double submit or a stale
        // tab books nothing (409) instead of the same fills twice
        expected_version: signal?.ledger_version ?? null,
        // ...and the cash: a cash edit, a sync or a hold settled since (another
        // tab) books nothing either
        expected_cash_version: signal?.cash_version ?? null,
        // whose orders these are: that alert's trades are then settled
        alert_session: signal?.alert?.session ?? null,
        // ...and the cash revision they were computed at: a newer alert may
        // replace it on the server while this page is open
        alert_cash_version: signal?.alert?.cash_version ?? null });
      if (only) {
        // one order marked executed: the page stays, your edits to the
        // others too, while the header's cash, the orders as recorded (and
        // the ledger version the next one is checked against) and what the
        // Alerts section says reload. Cash stops at $0, and what buys cost
        // beyond it is owed until a sale recorded here pays it
        onCashLoaded?.(res.cash, res.cash_owed);
        if (how === "cash") setBrokerCash("");   // the next one asks afresh
        await load(true);
        setMore((m) => ({ ...m, [only]: false }));
        setAlertsShown((n) => n + 1);
        const [t] = trades;
        setRecorded(`Recorded: ${t.side === "sell" ? "sold" : "bought"} ${fmtShares(t.quantity)} ` +
                    `${t.symbol} at ${fmtUsd(t.price)}.`);
      } else {
        // remounts the page with the recorded state; cash stops at $0, and
        // what buys cost beyond it is owed until a sale recorded here pays it
        onCashChange?.(res.cash, res.cash_owed);
      }
    } catch (err) {
      // nothing was booked (all or nothing): keep the edits so the row can be fixed
      const was = signal?.alert?.session;
      const stale = err.message.includes("recorded since");
      const changed = err.message.includes("cash was changed since");
      // your cash set after the alert (or maybe: no record says when) may
      // already include these fills: the page asks for your brokerage's
      const setAfter = err.message.includes("set after this alert");
      setRecorded(stale
        ? "Fills were recorded since this page loaded — nothing was booked. " +
          "Check the ledger (reloaded below) before recording again."
        : changed
          ? "Your cash was changed since this page loaded (another tab, a sync or the " +
            "scheduled job) — nothing was booked. Check it, reloaded above, before " +
            "recording again."
          : setAfter
            ? "Nothing was booked: your cash may already include these fills (it was " +
              "set after this alert's trading day opened, or no record says when). " +
              "Enter the cash your brokerage shows now and record them with it, or " +
              "record the shares only."
            : err.message);
      if (stale || changed || setAfter) {
        const replaced = await load(changed || setAfter, true);
        if (replaced && stale) {
          // ...and a newer alert (or a recompute) replaced the orders this
          // form was for: what was recorded since may be those very fills —
          // auto-record books them before the next alert is computed, or
          // another tab recorded them — so they go on the Portfolio page
          // only if the ledger doesn't hold them
          setRecorded("Fills were recorded since this page loaded — nothing was booked — " +
            `and the ${was} alert's orders were replaced here meanwhile, so nothing below ` +
            "is selected. Check the ledger first: auto-record or another tab may already " +
            `have recorded the ${was} alert's fills (the Alerts section, reloaded, says ` +
            "what auto-record booked). Enter on the Portfolio page only fills you made " +
            "for it that aren't there, then set your cash to what your brokerage shows.");
        } else if (replaced) {
          // ...a refusal for the cash alone, nothing recorded since: they
          // can't be recorded here any more, and the new ones aren't
          // pre-selected under "recording again"
          setRecorded(`The ${was} alert's orders were replaced on this page since it ` +
            "loaded — nothing was booked, and nothing below is selected. To record the " +
            `fills you made for the ${was} alert, enter them on the Portfolio page, then ` +
            "set your cash to what your brokerage shows.");
        }
        // the header's box too, without reloading the page (your edits stay):
        // fills recorded since may have moved the cash as well
        get("/api/settings").then((s) => onCashLoaded?.(s.cash, s.cash_owed)).catch(() => {});
        setAlertsShown((n) => n + 1);
      }
    } finally {
      setRecording(false);
    }
  };

  if (error) return <div className="error">{error}</div>;
  if (signal === undefined) return <div className="notice">Loading the latest signal…</div>;

  const pdt = preview?.pdt;
  const actionable = ["rebalance", "urgent"].includes(signal?.kind) &&
    (signal?.trades ?? []).length > 0;
  const alert = signal?.alert;
  const orders = alert?.trades ?? [];
  // its orders recorded as executed so far, each marked done on its row
  const marked = orders.filter((t) => executedFill(alert?.executed, t));
  // the last alert's orders: until fills are recorded (then only while it's
  // still the newest signal, to show what was booked) — or, while you mark
  // them executed one by one, until every one of them is
  const showOrders = orders.length > 0 && (!alert.recorded || alert.session === signal.session ||
    (marked.length > 0 && marked.length < orders.length));
  const selected = orders.filter((t) => fills[t.symbol]?.on &&
                                        !executedFill(alert?.executed, t)).length;
  // your cash set after this alert's trading day opened (or maybe: an earlier
  // version of the app set it and noted no time) may already include its
  // fills: they're recorded with the cash your brokerage shows now, or as
  // shares only
  const reconciled = !!alert?.cash_set_after;
  const brokerValue = brokerCash.trim() === "" ? NaN : Number(brokerCash);
  const brokerValid = Number.isFinite(brokerValue) && brokerValue >= 0;
  // an order marked executed on its own moves your cash by its fill — or,
  // your cash set since the alert, saves the cash your brokerage shows now
  // with it (asked for below first)
  // ...and fills recorded since other than marked here (the Portfolio page,
  // an import, a sync, auto-record) may include this one: no one-click mark
  // then — tick the orders still to record and record them below
  const markBlocked = alert?.recorded_otherwise
    ? "Fills were recorded since this alert other than here (the Portfolio page, an " +
      "import, a sync or auto-record), and this may be one of them: tick the orders " +
      "still to record and use Record as executed below"
    : reconciled && !brokerValid
      ? "Enter the cash your brokerage shows now (below) first: your cash was set after " +
        "this alert's trading day opened, so it may already include this fill"
      : null;

  return (
    <>
      <section>
        <h2>What to do</h2>
        {!signal ? (
          <div className="notice">
            No signal yet — the first one is computed after the next close.
          </div>
        ) : (
          <>
            <span className={`pill ${actionable ? "buy" : "retired"}`} style={{ fontSize: 14 }}>
              {KIND_LABEL[signal.kind] ?? signal.kind.toUpperCase()}
            </span>
            <div className="sub" style={{ marginTop: 8 }}>
              From the {signal.session} close
              {signal.generated_at && ` (computed ${fmtDateTime(signal.generated_at)})`}
              {EMAIL_NOTE[signal.email] ?? (actionable ? EMAIL_NOTE.none : ".")}
              {signal.smart_rule && ` Smart rule: ${signed(signal.smart_rule.expected_gain_bps)} bps ` +
                `expected over ${signal.smart_rule.horizon_days} days vs ` +
                `${signal.smart_rule.cost_bps} bps cost.`}
            </div>
            {(signal.notes ?? []).map((n, i) => <div key={i} className="sub">{n}</div>)}
          </>
        )}
      </section>

      {showOrders && (
        <section>
          <h2>Orders from the {alert.session} alert</h2>
          {/* what became of their email, unless the signal above says it: an
              older session's, one a recompute changed (it keeps these), or
              one a recompute found nothing to do for (its line says no email) */}
          {(alert.session !== signal.session || alert.email !== signal.email ||
            !actionable) && (
            <div className="sub" style={{ marginBottom: 8 }}>
              From the {alert.session} close{EMAIL_NOTE[alert.email] ?? EMAIL_NOTE.none} They
              were for the next session: record what you actually executed.
            </div>
          )}
          {marked.length > 0 ? (
            <div className="sub" style={{ marginBottom: 8 }}>
              {marked.length === orders.length
                ? "Every one of these orders is recorded as executed."
                : <>✓ marks the orders recorded as executed so far. Mark each of the others
                  as you make it
                  {(alert.auto_record || alert.auto_record_held) &&
                    ": auto-record now leaves all of them to you"}.</>}
            </div>
          ) : alert.recorded && (
            <div className="sub" style={{ marginBottom: 8 }}>
              Fills after this alert are already in the ledger — nothing is pre-selected.
            </div>
          )}
          {!alert.recorded && alert.late && (
            <div className="sub" style={{ marginBottom: 8 }}>
              These orders came too late to place — nothing is pre-selected.
            </div>
          )}
          {!alert.recorded && alert.synced_after && (
            <div className="sub" style={{ marginBottom: 8 }}>
              Your brokerage sync after the {alert.execution_date} close already shows what
              you hold — nothing is pre-selected.
            </div>
          )}
          {!alert.recorded && alert.auto_record && (
            <div className="sub" style={{ marginBottom: 8 }}>
              Auto-record will book these at the {alert.execution_date} closes, so nothing
              is pre-selected. Record them here — or mark one executed — only to use your own
              fill prices (auto-record then leaves all of them to you).
            </div>
          )}
          {!alert.recorded && alert.auto_record_held && (
            <div className="sub" style={{ marginBottom: 8 }}>
              Auto-record won't book these:{" "}
              {alert.cash_set_unknown
                ? "an earlier version of the app set your cash after this alert, and didn't " +
                  "note when"
                : `your cash was set after the ${alert.execution_date} open`}, so it may
              already include them, and booking them would add their net to it again. Record
              the ones you made here with the cash your brokerage shows now — recorded as
              shares only, or not at all, the next run holds new orders until you settle them.
            </div>
          )}
          {reconciled && (
            <div className="sub" style={{ marginBottom: 8 }}>
              {alert.cash_set_unknown
                // an earlier version of the app set your cash, and didn't
                // note when: it may have been after the trading day opened
                ? <>Your cash may have been set after this alert's trading day opened
                  ({fmtUsd(signal.ledger_cash)} in the ledger) — an earlier version of the app
                  set it, and didn't note when — so it may already include these fills:
                  recording them won't add their net to it.</>
                : <>Your cash was set after this alert's trading day opened
                  ({fmtUsd(signal.ledger_cash)} in the ledger), so it may already include
                  these fills: recording them won't add their net to it.</>}
              {" "}Enter the cash your brokerage shows now — it's saved with the fills — or
              record the shares only and keep your cash as it is.
            </div>
          )}
          <FillTable trades={orders} fills={fills} setFill={setFill}
            executed={alert.executed} busy={recording} markBlocked={markBlocked}
            more={more} onMore={(symbol) => {
              setMore((m) => ({ ...m, [symbol]: true }));
              setFill(symbol, { quantity: "" });   // the new fill's shares
            }}
            onMark={(symbol) => recordFills(reconciled ? "cash" : "net", symbol)} />
          <div style={{ display: "flex", gap: 12, alignItems: "center", marginTop: 14,
                        flexWrap: "wrap" }}>
            <label className="sub">
              filled on{" "}
              <input type="date" value={execDate} onChange={(e) => setExecDate(e.target.value)} />
            </label>
            {reconciled ? (
              <>
                <label className="sub">
                  cash your brokerage shows now{" "}
                  <input className="cell" type="number" step="0.01" min="0" value={brokerCash}
                    placeholder="brokerage cash" aria-label="Cash your brokerage shows now"
                    style={{ width: 130 }} onChange={(e) => setBrokerCash(e.target.value)} />
                </label>
                <button className="primary" disabled={!selected || recording || !brokerValid}
                  onClick={() => recordFills("cash")}>
                  {recording ? "Recording…" : `Record ${selected} with this cash`}
                </button>
                <button className="ghost" disabled={!selected || recording}
                  onClick={() => recordFills("shares")}>
                  Record {selected}, shares only
                </button>
              </>
            ) : (
              <>
                <button className="primary" disabled={!selected || recording}
                  onClick={() => recordFills("net")}>
                  {recording ? "Recording…" : `Record ${selected} as executed`}
                </button>
                <span className="sub">
                  Mark each order executed as you make it, or tick several and record them
                  together. Sells are listed first — their proceeds fund the buys. Adjust
                  shares and price to your actual fills; cash updates automatically.
                </span>
              </>
            )}
          </div>
          {recorded && <div className="sub" style={{ marginTop: 8 }}>{recorded}</div>}
        </section>
      )}

      {preview && (
        <section>
          <h2>Preview: current optimizer output</h2>
          <div className="sub" style={{ marginBottom: 8 }}>
            Not a scheduled trade. Orders are due only on decision days or a regime trigger,
            when an alert is sent; this shows where today's estimates would point
            ({preview.action}). Strategy capital {fmtUsd(preview.capital)} (cash{" "}
            {fmtUsd(preview.cash)}
            {preview.cash_owed > 0.005 && <>, less {fmtUsd(preview.cash_owed)} owed</>}).
          </div>
          {preview.unmanaged.length > 0 && (
            <div className="sub">
              Outside the strategy: {preview.unmanaged.map((u) => u.symbol).join(", ")} — not
              part of the optimized universe, so excluded from sizing and never auto-traded.
            </div>
          )}
          {preview.trades.length === 0 ? (
            <div className="notice">The portfolio is within tolerance of target.</div>
          ) : (
            <table>
              <thead>
                <tr><th>Side</th><th>Symbol</th><th className="num">Amount</th>
                  <th className="num">Now → target</th></tr>
              </thead>
              <tbody>
                {preview.trades.map((t) => (
                  <tr key={t.symbol}>
                    <td><span className={`pill ${t.side}`}>{t.side}</span></td>
                    <td><strong>{t.symbol}</strong></td>
                    <td className="num">{fmtUsd(Math.abs(t.dollars))}</td>
                    <td className="num muted">
                      {fmtPct(t.current_weight)} → {fmtPct(t.target_weight)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      )}

      <Alerts onRecomputed={load} onCashSaved={onCashSaved} refresh={alertsShown} />

      {pdt && (<section>
        <h2>Pattern day trade budget</h2>
        <div className="stat-row">
          <div className="stat">
            <div className="v" style={{ color: pdt.used >= pdt.budget ? "var(--red)" : "var(--ink)" }}>
              {pdt.used} / {pdt.budget}
            </div>
            <div className="k">day trades, rolling 5 business days</div>
          </div>
          <div className="stat">
            <div className="v">{pdt.remaining}</div>
            <div className="k">remaining before PDT flag</div>
          </div>
        </div>
        {Object.keys(pdt.expirations).length > 0 && (
          <div className="sub" style={{ marginTop: 10 }}>
            {Object.entries(pdt.expirations).map(([k, v]) => (
              <div key={k}>{k.replace("@", " on ")} — ages out {v}</div>
            ))}
          </div>
        )}
      </section>)}

      <section>
        <h2>Execution tactic</h2>
        <form className="inline" onSubmit={(e) => e.preventDefault()}>
          <label>
            quoted spread (bps)
            <input type="number" step="0.5" min="0" value={spread}
              onChange={(e) => setSpread(Number(e.target.value))} />
          </label>
          <label style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
            <input type="checkbox" checked={urgent}
              onChange={(e) => setUrgent(e.target.checked)} />
            regime-triggered (urgent)
          </label>
        </form>
        {tactic && (
          <div style={{ marginTop: 14 }}>
            <span className="pill active" style={{ fontSize: 13 }}>
              {tactic.tactic.replace("_", " ")}
            </span>
            <div className="sub" style={{ marginTop: 6 }}>{tactic.note}</div>
          </div>
        )}
      </section>
    </>
  );
}
