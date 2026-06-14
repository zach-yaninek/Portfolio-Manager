import { useEffect, useState } from "react";
import { get, post, fmtDateTime } from "./api.js";
import Portfolio from "./pages/Portfolio.jsx";
import Analytics from "./pages/Analytics.jsx";
import Execution from "./pages/Execution.jsx";

const PAGES = { Portfolio, Analytics, Execution };

export default function App() {
  const [page, setPage] = useState("Portfolio");
  const [cash, setCash] = useState(() => Number(localStorage.getItem("pfm.cash")) || 0);
  const [regimes, setRegimes] = useState(null);
  const [status, setStatus] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshError, setRefreshError] = useState("");
  const [dataVersion, setDataVersion] = useState(0);

  const loadRegimes = () => get("/api/regimes").then(setRegimes).catch(() => setRegimes(null));

  useEffect(() => {
    loadRegimes();
    get("/api/prices/status").then(setStatus).catch(() => setStatus(null));
  }, []);

  const refreshPrices = async () => {
    setRefreshing(true);
    setRefreshError("");
    try {
      setStatus(await post("/api/prices/refresh", {}));
      await loadRegimes();
      setDataVersion((v) => v + 1); // remount the page so it re-fetches
    } catch (err) {
      setRefreshError(err.message);
    } finally {
      setRefreshing(false);
    }
  };

  const updateCash = (value) => {
    setCash(value);
    localStorage.setItem("pfm.cash", String(value));
  };

  const market = regimes?.market;
  const Page = PAGES[page];

  return (
    <div className="shell">
      <header className="top">
        <div className="brand">
          portfolio<span className="dot">.</span>manager
        </div>
        <nav>
          {Object.keys(PAGES).map((name) => (
            <button
              key={name}
              className={page === name ? "active" : ""}
              onClick={() => setPage(name)}
            >
              {name}
            </button>
          ))}
        </nav>
        <div className="data-box">
          <div className="data-meta">
            <span>data through {status?.data_through ?? "—"}</span>
            <span className="muted">
              refreshed {status?.last_refreshed ? fmtDateTime(status.last_refreshed) : "—"}
            </span>
          </div>
          <button className="refresh" onClick={refreshPrices} disabled={refreshing}>
            {refreshing ? "Refreshing…" : "↻ Refresh"}
          </button>
        </div>
        <div className="cash-box">
          cash $
          <input
            type="number"
            value={cash}
            min="0"
            step="0.01"
            onChange={(e) => updateCash(Number(e.target.value))}
          />
        </div>
      </header>

      {refreshError && <div className="error">Refresh failed: {refreshError}</div>}

      {market && (
        <div className={`banner ${market.regime}`}>
          <span className="label">
            {market.regime === "bull" ? "Bull market" : "Bear market"}
          </span>
          <span className="sub">
            P({market.regime}) = {(market.probabilities[market.regime] * 100).toFixed(0)}%
            · jump model on S&P 500 · as of {market.as_of}
          </span>
        </div>
      )}

      <Page key={dataVersion} cash={cash} regimes={regimes} />
    </div>
  );
}
