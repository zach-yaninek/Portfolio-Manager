import { useCallback, useEffect, useState } from "react";
import { fmtDateTime, fmtNum, fmtPct, get, post } from "../api.js";

const CONF = (a) => `${((1 - a) * 100).toFixed(0)}%`;

function BearBar({ p }) {
  if (p == null) return <span className="muted">—</span>;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div className="wbar" style={{ flex: 1 }}>
        <div style={{ width: `${p * 100}%`, background: p > 0.5 ? "var(--red)" : "var(--green)" }} />
      </div>
      <span style={{ width: 42, textAlign: "right" }}>{fmtPct(p, 0)}</span>
    </div>
  );
}

export default function Analytics({ regimes }) {
  const [optimal, setOptimal] = useState(null);
  const [risk, setRisk] = useState(null);
  const [universe, setUniverse] = useState([]);
  const [addForm, setAddForm] = useState({ symbol: "", category: "stock" });
  const [msg, setMsg] = useState("");
  const [error, setError] = useState("");

  const load = useCallback(() => {
    get("/api/optimal").then(setOptimal).catch((e) => setError(e.message));
    get("/api/risk").then(setRisk).catch(() => setRisk(null));
    get("/api/universe").then(setUniverse).catch(() => setUniverse([]));
  }, []);

  useEffect(load, [load]);

  const addAsset = async (e) => {
    e.preventDefault();
    setError(""); setMsg("");
    try {
      const res = await post("/api/universe", addForm);
      setMsg(`${res.symbol}: ${res.status}${res.warning ? ` — ${res.warning}` : ""}`);
      setAddForm({ symbol: "", category: "stock" });
      load();
    } catch (err) {
      setError(err.message);
    }
  };

  const assets = regimes?.assets ?? [];

  return (
    <>
      <section>
        <h2>Regime probabilities &amp; forecasts</h2>
        <table>
          <thead>
            <tr>
              <th>Symbol</th><th>Status</th><th>P(bear) now</th>
              <th>P(bear) used by optimizer</th><th>GBT forecast (info)</th>
            </tr>
          </thead>
          <tbody>
            {assets.map((a) => (
              <tr key={a.symbol}>
                <td><strong>{a.symbol}</strong> <span className="muted">{a.category}</span></td>
                <td><span className={`pill ${a.status}`}>{a.status}</span></td>
                <td style={{ width: 180 }}><BearBar p={a.p_bear} /></td>
                <td style={{ width: 180 }}>
                  <BearBar p={a.p_bear_forecast} />
                  <span className="muted" style={{ fontSize: 11 }}>{a.forecast_source ?? ""}</span>
                </td>
                <td style={{ width: 160 }}><BearBar p={a.p_bear_gbt} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <div className="grid2">
        <section>
          <h2>Optimal portfolio (top 10)</h2>
          {optimal ? (
            <>
              <div className="sub" style={{ marginBottom: 12 }}>
                exp. return {fmtPct(optimal.stats.exp_return)} · vol{" "}
                {fmtPct(optimal.stats.volatility)} · Sharpe {fmtNum(optimal.stats.sharpe)} ·
                as of {optimal.as_of}
              </div>
              <div className="sub" style={{ marginBottom: 12 }}>
                computed {optimal.computed_at ? fmtDateTime(optimal.computed_at) : "—"}
              </div>
              <table>
                <tbody>
                  {Object.entries(optimal.top10).map(([sym, w]) => (
                    <tr key={sym}>
                      <td style={{ width: 70 }}><strong>{sym}</strong></td>
                      <td><div className="wbar"><div style={{ width: `${w * 100 * 4}%` }} /></div></td>
                      <td className="num" style={{ width: 60 }}>{fmtPct(w)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div style={{ display: "flex", gap: 10, marginTop: 14 }}>
                <a href="/api/download/weights.xlsx"><button className="ghost">Weights .xlsx</button></a>
                <a href="/api/download/covariance.xlsx"><button className="ghost">Covariance .xlsx</button></a>
              </div>
            </>
          ) : (
            <div className="notice">{error || "Loading…"}</div>
          )}
        </section>

        <section>
          <h2>Value at risk</h2>
          {risk ? (
            <table>
              <thead>
                <tr>
                  <th>Level</th><th className="num">Current VaR</th>
                  <th className="num">Current CVaR</th><th className="num">Optimal VaR</th>
                  <th className="num">Optimal CVaR</th>
                </tr>
              </thead>
              <tbody>
                {risk.levels.map((row, i) => (
                  <tr key={i}>
                    <td>{CONF(row.alpha)} · {row.horizon_days}d</td>
                    <td className="num">{fmtPct(row.current?.var_mixture, 2)}</td>
                    <td className="num">{fmtPct(row.current?.cvar_mixture, 2)}</td>
                    <td className="num">{fmtPct(row.optimal?.var_mixture, 2)}</td>
                    <td className="num">{fmtPct(row.optimal?.cvar_mixture, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="notice">Needs fitted models and positions.</div>
          )}
          <div className="sub" style={{ marginTop: 8 }}>
            Regime-mixture parametric; historical-simulation cross-check in the API response.
          </div>
        </section>
      </div>

      <section>
        <h2>Universe ({universe.length} assets)</h2>
        <form className="inline" onSubmit={addAsset} style={{ marginBottom: 18 }}>
          <label>
            symbol
            <input required value={addForm.symbol} placeholder="VTI"
              onChange={(e) => setAddForm({ ...addForm, symbol: e.target.value.toUpperCase() })} />
          </label>
          <label>
            category
            <select value={addForm.category}
              onChange={(e) => setAddForm({ ...addForm, category: e.target.value })}>
              {["stock", "broad_equity", "defensive_equity", "bonds", "alternatives", "inverse", "crypto"]
                .map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </label>
          <button className="primary">Add asset</button>
        </form>
        {msg && <div className="sub">{msg}</div>}
        {error && <div className="error">{error}</div>}
        <table>
          <thead>
            <tr><th>Symbol</th><th>Category</th><th>Status</th><th>Proxy</th><th></th></tr>
          </thead>
          <tbody>
            {universe.map((u) => (
              <tr key={u.symbol}>
                <td><strong>{u.symbol}</strong></td>
                <td className="muted">{u.category}</td>
                <td><span className={`pill ${u.status}`}>{u.status}</span></td>
                <td className="muted">{u.proxy_symbol ?? "—"}</td>
                <td className="num">
                  {u.status !== "retired" && (
                    <button className="ghost" onClick={() =>
                      post(`/api/universe/${u.symbol}/status`, { status: "retired" })
                        .then(load).catch((e) => setError(e.message))
                    }>retire</button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
