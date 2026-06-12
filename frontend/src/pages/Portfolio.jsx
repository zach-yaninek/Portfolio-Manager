import { useCallback, useEffect, useState } from "react";
import { fmtNum, fmtPct, fmtUsd, get, post, upload } from "../api.js";

const EMPTY_TRADE = { symbol: "", side: "buy", quantity: "", price: "", executed_at: "" };

function Stat({ label, value }) {
  return (
    <div className="stat">
      <div className="v">{value}</div>
      <div className="k">{label}</div>
    </div>
  );
}

export default function Portfolio({ cash }) {
  const [data, setData] = useState(null);
  const [trade, setTrade] = useState(EMPTY_TRADE);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    get(`/api/portfolio?cash=${cash || 0}`).then(setData).catch((e) => setError(e.message));
  }, [cash]);

  useEffect(load, [load]);

  const submitTrade = async (e) => {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      await post("/api/trades", {
        ...trade,
        quantity: Number(trade.quantity),
        price: Number(trade.price),
      });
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
    try {
      await upload("/api/trades/import", file);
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
        total value · {fmtUsd(cash)} cash · realized P&L {fmtUsd(data.realized.total)}{" "}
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
