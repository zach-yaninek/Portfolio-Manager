import { useEffect, useState } from "react";
import { fmtNum, fmtPct, fmtUsd, get } from "../api.js";

export default function Execution({ cash }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [spread, setSpread] = useState(4);
  const [urgent, setUrgent] = useState(false);
  const [tactic, setTactic] = useState(null);

  useEffect(() => {
    get(`/api/suggestions?cash=${cash || 0}`).then(setData).catch((e) => setError(e.message));
  }, [cash]);

  useEffect(() => {
    get(`/api/tactic?spread_bps=${spread}&urgent=${urgent}`).then(setTactic).catch(() => {});
  }, [spread, urgent]);

  if (error) return <div className="error">{error}</div>;
  if (!data) return <div className="notice">Loading suggestions…</div>;

  const pdt = data.pdt;

  return (
    <>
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

      {data.smart_rule && (
        <section>
          <h2>Smart trading rule</h2>
          <span
            className={`pill ${data.smart_rule.verdict === "rebalance" ? "buy" : "retired"}`}
            style={{ fontSize: 14 }}
          >
            {data.smart_rule.verdict.toUpperCase()}
          </span>
          <div className="sub" style={{ marginTop: 8 }}>
            expected gain {data.smart_rule.expected_gain_bps} bps over{" "}
            {data.smart_rule.horizon_days} days vs cost {data.smart_rule.cost_bps} bps
            {" → net "}{data.smart_rule.net_benefit_bps} bps
            {!data.smart_rule.enabled && " (advisory — trade_rule is set to band)"}
          </div>
        </section>
      )}

      <section>
        <h2>Suggested trades</h2>
        {data.trades.length === 0 ? (
          <div className="notice">
            Nothing outside the no-trade band — the portfolio is within tolerance of target.
          </div>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Side</th><th>Symbol</th><th className="num">Amount</th>
                <th className="num">Shares</th><th className="num">Now → target</th>
                <th className="num">∂Sharpe/∂w</th><th>PDT</th>
              </tr>
            </thead>
            <tbody>
              {data.trades.map((t) => (
                <tr key={t.symbol} style={{ opacity: t.pdt.allowed ? 1 : 0.45 }}>
                  <td><span className={`pill ${t.side}`}>{t.side}</span></td>
                  <td><strong>{t.symbol}</strong></td>
                  <td className="num">{fmtUsd(Math.abs(t.dollars))}</td>
                  <td className="num">{fmtNum(t.quantity, 4)}</td>
                  <td className="num muted">
                    {fmtPct(t.current_weight)} → {fmtPct(t.target_weight)}
                  </td>
                  <td className="num">{fmtNum(t.marginal_sharpe, 3)}</td>
                  <td className="muted" style={{ maxWidth: 230 }}>
                    {t.pdt.is_day_trade ? t.pdt.reason : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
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
