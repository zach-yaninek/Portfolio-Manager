import { useCallback, useEffect, useState } from "react";
import { fmtNum, fmtPct, fmtUsd, get, post, upload } from "../api.js";

const EMPTY_TRADE = { symbol: "", side: "buy", quantity: "", price: "", executed_at: "" };
// what an import or a trade entered here leaves to you: alert orders are sized from cash
const CASH_UNCHANGED = "Your cash wasn't changed: set it to what your brokerage shows " +
  "(the cash box at the top, or Sync with brokerage).";

function SyncHoldings({ holdings, cash, onDone }) {
  const [open, setOpen] = useState(false);
  const [rows, setRows] = useState([]);
  // typed from your brokerage, never pre-filled: the ledger's may be out of
  // date (an import or a Portfolio-page fill moves none), and a sync with cash
  // is taken as a complete snapshot
  const [cashIn, setCashIn] = useState("");
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const start = () => {
    setRows([...holdings.map((h) => ({ symbol: h.symbol, quantity: h.quantity })),
             { symbol: "", quantity: "" }]);
    setCashIn("");
    setMsg("");
    setOpen(true);
  };
  const cashValue = String(cashIn).trim() === "" ? NaN : Number(cashIn);
  const cashOk = Number.isFinite(cashValue) && cashValue >= 0;
  const setRow = (i, patch) =>
    setRows((r) => {
      const next = r.map((row, j) => (j === i ? { ...row, ...patch } : row));
      return next[next.length - 1].symbol ? [...next, { symbol: "", quantity: "" }] : next;
    });

  const apply = async () => {
    const snapshot = {};
    rows.filter((r) => r.symbol).forEach((r) => {
      snapshot[r.symbol.toUpperCase()] = Number(r.quantity) || 0;
    });
    setBusy(true);
    try {
      const res = await post("/api/holdings/sync", { holdings: snapshot, cash: cashValue });
      setMsg(res.adjustments.length
        ? `Recorded ${res.adjustments.length} adjustment(s): ` + res.adjustments
            .map((a) => `${a.side} ${fmtNum(a.quantity, 4)} ${a.symbol}`).join(", ")
        : "Already in sync.");
      setOpen(false);
      onDone?.(res.cash);
    } catch (err) {
      setMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  if (!open) {
    return (
      <div style={{ marginTop: 12 }}>
        <button className="ghost" onClick={start}>Sync with brokerage…</button>
        {msg && <span className="sub" style={{ marginLeft: 10 }}>{msg}</span>}
      </div>
    );
  }
  return (
    <div style={{ marginTop: 14 }}>
      <div className="sub" style={{ marginBottom: 8 }}>
        Enter exactly what your brokerage shows, cash included (the ledger has{" "}
        {fmtUsd(cash)}). Differences are recorded as adjustment trades at the latest close;
        set a share count to 0 (or clear the symbol) to remove it.
      </div>
      <table style={{ maxWidth: 420 }}>
        <thead><tr><th>Symbol</th><th className="num">Shares</th></tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <td>
                <input className="cell" style={{ textAlign: "left" }} value={r.symbol}
                  placeholder="add…"
                  onChange={(e) => setRow(i, { symbol: e.target.value.toUpperCase() })} />
              </td>
              <td className="num">
                <input className="cell" type="number" step="any" min="0" value={r.quantity}
                  onChange={(e) => setRow(i, { quantity: e.target.value })} />
              </td>
            </tr>
          ))}
          <tr>
            <td className="muted">cash $</td>
            <td className="num">
              <input className="cell" type="number" step="0.01" min="0" value={cashIn}
                placeholder="required" onChange={(e) => setCashIn(e.target.value)} />
            </td>
          </tr>
        </tbody>
      </table>
      <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
        <button className="primary" disabled={busy || !cashOk} onClick={apply}>
          {busy ? "Syncing…" : "Apply"}
        </button>
        <button className="ghost" onClick={() => setOpen(false)}>Cancel</button>
      </div>
      {msg && <div className="error">{msg}</div>}
    </div>
  );
}

function Stat({ label, value }) {
  return (
    <div className="stat">
      <div className="v">{value}</div>
      <div className="k">{label}</div>
    </div>
  );
}

export default function Portfolio({ onCashSaved }) {
  const [data, setData] = useState(null);
  const [trade, setTrade] = useState(EMPTY_TRADE);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [imported, setImported] = useState("");

  const load = useCallback(() => {
    get("/api/portfolio").then(setData).catch((e) => setError(e.message));
  }, []);

  useEffect(load, [load]);

  const submitTrade = async (e) => {
    e.preventDefault();
    setError("");
    setImported("");
    setBusy(true);
    try {
      await post("/api/trades", {
        ...trade,
        quantity: Number(trade.quantity),
        price: Number(trade.price),
      });
      setImported(`Recorded: ${trade.side} ${trade.symbol.toUpperCase()}. ${CASH_UNCHANGED}`);
      setTrade(EMPTY_TRADE);
      load();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const importFile = async (file) => {
    if (!file) return;
    setError("");
    setImported("");
    try {
      const res = await upload("/api/trades/import", file);
      if (res.format === "robinhood") {
        const other = Object.entries(res.other_activity || {})
          .map(([code, n]) => `${n} ${code}`).join(", ");
        setImported(`Robinhood ${res.start} → ${res.end}: recorded ${res.imported} fills` +
          (res.replaced ? `, replacing ${res.replaced} app-recorded trades in that range` : "") +
          (other ? ` · not booked: ${other}` : "") + `. ${CASH_UNCHANGED}`);
      } else {
        setImported(`Imported ${res.imported} trades. ${CASH_UNCHANGED}`);
      }
      load();
    } catch (err) {
      setError(err.message);
    }
  };

  if (!data) return <div className="notice">Loading portfolio…</div>;

  const ra = data.stats_regime_aware;
  const tr = data.stats_trailing_2y;

  return (
    <>
      <h1 className="big">{fmtUsd(data.total_value)}</h1>
      <div className="sub">
        total value · {fmtUsd(data.cash)} cash
        {data.cash_owed > 0.005 && <> less {fmtUsd(data.cash_owed)} owed</>}
        {" "}· realized P&L {fmtUsd(data.realized.total)}{" "}
        ({fmtUsd(data.realized.short_term)} short-term / {fmtUsd(data.realized.long_term)} long-term)
      </div>

      <section>
        <h2>Expected performance</h2>
        <div className="stat-row">
          <Stat label="Exp. return (regime-aware)" value={fmtPct(ra?.exp_return)} />
          <Stat label="Volatility (regime-aware)" value={fmtPct(ra?.volatility)} />
          <Stat label="Sharpe (regime-aware)" value={fmtNum(ra?.sharpe)} />
          <Stat label="Return (2y realized)" value={fmtPct(tr?.exp_return)} />
          <Stat label="Vol (2y realized)" value={fmtPct(tr?.volatility)} />
          <Stat label="Sharpe (2y realized)" value={fmtNum(tr?.sharpe)} />
        </div>
      </section>

      <section>
        <h2>Holdings</h2>
        {data.holdings.length === 0 ? (
          <div className="notice">No positions yet — record a trade below.</div>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Symbol</th><th className="num">Shares</th><th className="num">Avg cost</th>
                <th className="num">Price</th><th className="num">Value</th>
                <th className="num">Unrealized P&L</th>
              </tr>
            </thead>
            <tbody>
              {data.holdings.map((h) => (
                <tr key={h.symbol}>
                  <td><strong>{h.symbol}</strong></td>
                  <td className="num">{fmtNum(h.quantity, 6)}</td>
                  <td className="num">{fmtUsd(h.avg_cost)}</td>
                  <td className="num">{fmtUsd(h.price)}</td>
                  <td className="num">{fmtUsd(h.value)}</td>
                  <td className={`num ${h.unrealized_pnl >= 0 ? "pos" : "neg"}`}>
                    {fmtUsd(h.unrealized_pnl)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <SyncHoldings holdings={data.holdings} cash={data.cash}
          // the header takes the synced cash; this page reloads itself, so the
          // dialog's result ("Recorded 1 adjustment(s): …") stays on screen
          onDone={(c) => { onCashSaved?.(c); load(); }} />
      </section>

      <section>
        <h2>Record a trade</h2>
        <form className="inline" onSubmit={submitTrade}>
          <label>
            symbol
            <input required value={trade.symbol} placeholder="SPY"
              onChange={(e) => setTrade({ ...trade, symbol: e.target.value.toUpperCase() })} />
          </label>
          <label>
            side
            <select value={trade.side}
              onChange={(e) => setTrade({ ...trade, side: e.target.value })}>
              <option value="buy">buy</option>
              <option value="sell">sell</option>
            </select>
          </label>
          <label>
            shares (fractional ok)
            <input required type="number" step="any" min="0" value={trade.quantity}
              onChange={(e) => setTrade({ ...trade, quantity: e.target.value })} />
          </label>
          <label>
            price
            <input required type="number" step="any" min="0" value={trade.price}
              onChange={(e) => setTrade({ ...trade, price: e.target.value })} />
          </label>
          <label>
            date
            <input required type="date" value={trade.executed_at}
              onChange={(e) => setTrade({ ...trade, executed_at: e.target.value })} />
          </label>
          <button className="primary" disabled={busy}>Record</button>
          <label>
            or import CSV / Excel
            <input type="file" accept=".csv,.xlsx"
              onChange={(e) => importFile(e.target.files[0])} />
          </label>
        </form>
        <div className="sub" style={{ marginTop: 8 }}>
          Easiest: Robinhood → Account → Reports and statements → Reports → Account activity
          (CSV). Import it here; it becomes the record for its date range (re-importing
          overlapping ranges never double counts).
        </div>
        {imported && <div className="sub" style={{ marginTop: 6 }}>{imported}</div>}
        {error && <div className="error">{error}</div>}
      </section>

      {data.realized.trades.length > 0 && (
        <section>
          <h2>Realized gains &amp; losses</h2>
          <table>
            <thead>
              <tr>
                <th>Symbol</th><th className="num">Qty</th><th className="num">Open</th>
                <th className="num">Close</th><th>Closed</th><th>Term</th>
                <th className="num">P&L</th>
              </tr>
            </thead>
            <tbody>
              {data.realized.trades.slice().reverse().map((r, i) => (
                <tr key={i}>
                  <td><strong>{r.symbol}</strong></td>
                  <td className="num">{fmtNum(r.quantity, 4)}</td>
                  <td className="num">{fmtUsd(r.open_price)}</td>
                  <td className="num">{fmtUsd(r.close_price)}</td>
                  <td className="muted">{String(r.closed_at).slice(0, 10)}</td>
                  <td className="muted">{r.term}</td>
                  <td className={`num ${r.pnl >= 0 ? "pos" : "neg"}`}>{fmtUsd(r.pnl)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </>
  );
}
