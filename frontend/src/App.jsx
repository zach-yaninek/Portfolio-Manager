import { useEffect, useRef, useState } from "react";
import { get, post, put, fmtDateTime } from "./api.js";
import Portfolio from "./pages/Portfolio.jsx";
import Analytics from "./pages/Analytics.jsx";
import Execution from "./pages/Execution.jsx";

const PAGES = { Portfolio, Analytics, Execution };

export default function App() {
  const [page, setPage] = useState("Portfolio");
  // cash lives server-side so the background alert job sizes trades with it
  const [cash, setCash] = useState(0);
  const savedCash = useRef(null);       // what the server holds, to skip no-op saves
  const [cashError, setCashError] = useState("");
  const [regimes, setRegimes] = useState(null);
  const [status, setStatus] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshError, setRefreshError] = useState("");
  const [dataVersion, setDataVersion] = useState(0);

  const loadRegimes = () => get("/api/regimes").then(setRegimes).catch(() => setRegimes(null));

  useEffect(() => {
    loadRegimes();
    get("/api/prices/status").then(setStatus).catch(() => setStatus(null));
    get("/api/settings")
      .then((s) => {
        setCash(s.cash);
        savedCash.current = s.cash;
        // one-time migration of the old browser-only cash value, only if the
        // server never had one (an explicit 0 counts); forgotten only once
        // the server holds it, so a failed save can't lose it
        const legacy = Number(localStorage.getItem("pfm.cash")) || 0;
        if (s.cash_set || legacy <= 0) {
          localStorage.removeItem("pfm.cash");
          return;
        }
        put("/api/settings", { cash: legacy })
          .then((r) => {
            setCash(r.cash);
            savedCash.current = r.cash;
            localStorage.removeItem("pfm.cash");
          })
          .catch((err) => setCashError(
            "Couldn't move your saved cash (" + legacy + ") to the server (" +
            err.message + "); it will retry on the next load."));
      })
      .catch(() => {});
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

  const updateCash = (value) => setCash(value);
  const saveCash = () => {
    const value = Math.max(Number(cash) || 0, 0);
    if (value === savedCash.current) return;   // a blur without an edit saves nothing
    put("/api/settings", { cash: value })
      .then((r) => {
        setCash(r.cash);
        savedCash.current = r.cash;
        localStorage.removeItem("pfm.cash");
        setCashError("");
        setDataVersion((v) => v + 1);
      })
      .catch((err) => setCashError("Cash not saved: " + err.message));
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
            onChange={(e) => updateCash(e.target.value)}
            onBlur={saveCash}
            onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
          />
        </div>
      </header>

      {refreshError && <div className="error">Refresh failed: {refreshError}</div>}
      {cashError && <div className="error">{cashError}</div>}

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

      <Page key={dataVersion} cash={Number(cash) || 0} regimes={regimes}
        onCashChange={(c) => {
          setCash(c);
          savedCash.current = c;
          setDataVersion((v) => v + 1);
        }}
        // cash set by the page itself, which reloads what depends on it
        onCashSaved={(c) => {
          setCash(c);
          savedCash.current = c;
        }} />
    </div>
  );
}
