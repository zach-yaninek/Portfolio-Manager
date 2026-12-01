import { useCallback, useEffect, useState } from "react";
import { fmtDateTime, fmtNum, fmtPct, fmtUsd, get, post, put } from "../api.js";

function Alerts() {
  const [status, setStatus] = useState(null);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    get("/api/alerts/status").then(setStatus).catch(() => setStatus(null));
  }, []);
  useEffect(load, [load]);

  const act = async (fn, ok) => {
    setBusy(true);
    setMsg("");
    try {
      const res = await fn();
      setMsg(ok(res));
      load();
    } catch (err) {
      setMsg(err.message);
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
      {status.last_error && (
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
          onClick={() => act(() => post("/api/jobs/daily?force=true&send=false", {}),
            (r) => `Recomputed (${r.status}${r.kind ? `: ${r.kind}` : ""}); no email sent.`)}>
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
              { auto_record_fills: !status.auto_record_fills }), () => "Saved.")} />
          assume I trade each alert (auto-record fills at the next close)
        </label>
      </div>
      {status.last_auto_record && (
        <div className="sub" style={{ marginTop: 8 }}>
          {status.last_auto_record.skipped
            ? `Auto-record skipped for the ${status.last_auto_record.alert_session} alert: ` +
              status.last_auto_record.skipped + "."
            : `Auto-recorded ${status.last_auto_record.count} fills from the ` +
              `${status.last_auto_record.alert_session} alert at ` +
              `${status.last_auto_record.fill_session} closes.`}
        </div>
      )}
      {msg && <div className="sub" style={{ marginTop: 8 }}>{msg}</div>}
    </section>
  );
}

export default function Execution({ onCashChange }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [spread, setSpread] = useState(4);
  const [urgent, setUrgent] = useState(false);
  const [tactic, setTactic] = useState(null);
  const [fills, setFills] = useState({});
  const [recording, setRecording] = useState(false);
  const [recorded, setRecorded] = useState("");

  const load = useCallback(() => {
    get("/api/suggestions")
      .then((d) => {
        setData(d);
        // prefill one editable fill per trade; pre-select when actionable
        const next = {};
        d.trades.forEach((t) => {
          next[t.symbol] = { on: t.actionable && t.pdt.allowed,
                             quantity: t.quantity, price: t.price };
        });
        setFills(next);
      })
      .catch((e) => setError(e.message));
  }, []);
  useEffect(load, [load]);

  useEffect(() => {
    get(`/api/tactic?spread_bps=${spread}&urgent=${urgent}`).then(setTactic).catch(() => {});
  }, [spread, urgent]);

  const setFill = (sym, patch) => setFills((f) => ({ ...f, [sym]: { ...f[sym], ...patch } }));

  const recordFills = async () => {
    const trades = data.trades
      .filter((t) => fills[t.symbol]?.on)
      .map((t) => ({ symbol: t.symbol, side: t.side,
                     quantity: Number(fills[t.symbol].quantity),
                     price: Number(fills[t.symbol].price) }));
    if (!trades.length) return;
    setRecording(true);
    setRecorded("");
    try {
      const res = await post("/api/trades/executed", { trades, adjust_cash: true });
      setRecorded(`Recorded ${res.recorded} fill${res.recorded === 1 ? "" : "s"}; ` +
                  `cash is now ${fmtUsd(res.cash)}.`);
      onCashChange?.(res.cash);
    } catch (err) {
      setRecorded(err.message);
      load();
    } finally {
      setRecording(false);
    }
  };

  if (error) return <div className="error">{error}</div>;
  if (!data) return <div className="notice">Loading suggestions…</div>;

  const pdt = data.pdt;
  const selected = data.trades.filter((t) => fills[t.symbol]?.on).length;
  const rebalance = data.action === "rebalance";

  return (
    <>
      <section>
        <h2>What to do</h2>
        <span className={`pill ${rebalance ? "buy" : "retired"}`} style={{ fontSize: 14 }}>
          {rebalance ? "REBALANCE" : "HOLD"}
        </span>
        {data.smart_rule && (
          <div className="sub" style={{ marginTop: 8 }}>
            Smart trading rule: expected gain {data.smart_rule.expected_gain_bps} bps over{" "}
            {data.smart_rule.horizon_days} days vs cost {data.smart_rule.cost_bps} bps
            {" → net "}{data.smart_rule.net_benefit_bps} bps
            {!data.smart_rule.enabled && " (advisory — trade_rule is band)"}
          </div>
        )}
        <div className="sub">
          Strategy capital {fmtUsd(data.capital)} (cash {fmtUsd(data.cash)}). Alerts follow
          the backtested schedule: trades are only due on decision days or regime triggers.
        </div>
        {data.unmanaged.length > 0 && (
          <div className="sub">
            Outside the strategy: {data.unmanaged.map((u) => u.symbol).join(", ")} — not part
            of the optimized universe, so excluded from sizing and never auto-traded.
          </div>
        )}
      </section>

      <section>
        <h2>Suggested trades</h2>
        {data.trades.length === 0 ? (
          <div className="notice">
            Nothing to trade — the portfolio is within tolerance of target.
          </div>
        ) : (
          <>
            <table>
              <thead>
                <tr>
                  <th></th><th>Side</th><th>Symbol</th><th className="num">Amount</th>
                  <th className="num">Shares filled</th><th className="num">Fill price</th>
                  <th className="num">Now → target</th><th>PDT</th>
                </tr>
              </thead>
              <tbody>
                {data.trades.map((t) => (
                  <tr key={t.symbol} style={{ opacity: t.actionable && t.pdt.allowed ? 1 : 0.5 }}>
                    <td>
                      <input type="checkbox" checked={!!fills[t.symbol]?.on}
                        onChange={(e) => setFill(t.symbol, { on: e.target.checked })} />
                    </td>
                    <td><span className={`pill ${t.side}`}>{t.side}</span></td>
                    <td><strong>{t.symbol}</strong></td>
                    <td className="num">{fmtUsd(Math.abs(t.dollars))}</td>
                    <td className="num">
                      <input className="cell" type="number" step="any" min="0"
                        value={fills[t.symbol]?.quantity ?? ""}
                        onChange={(e) => setFill(t.symbol, { quantity: e.target.value })} />
                    </td>
                    <td className="num">
                      <input className="cell" type="number" step="any" min="0"
                        value={fills[t.symbol]?.price ?? ""}
                        onChange={(e) => setFill(t.symbol, { price: e.target.value })} />
                    </td>
                    <td className="num muted">
                      {fmtPct(t.current_weight)} → {fmtPct(t.target_weight)}
                    </td>
                    <td className="muted" style={{ maxWidth: 200 }}>
                      {t.pdt.is_day_trade ? t.pdt.reason : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div style={{ display: "flex", gap: 12, alignItems: "center", marginTop: 14 }}>
              <button className="primary" disabled={!selected || recording} onClick={recordFills}>
                {recording ? "Recording…" : `Record ${selected} as executed`}
              </button>
              <span className="sub">
                Sells are listed first — their proceeds fund the buys. Adjust shares and price
                to your actual fills; cash updates automatically.
              </span>
            </div>
            {recorded && <div className="sub" style={{ marginTop: 8 }}>{recorded}</div>}
          </>
        )}
      </section>

      <Alerts />

      <section>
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
      </section>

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
