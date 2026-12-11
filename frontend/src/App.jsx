import { useEffect, useRef, useState } from "react";
import { get, post, put, fmtDateTime, fmtUsd } from "./api.js";
import Portfolio from "./pages/Portfolio.jsx";
import Analytics from "./pages/Analytics.jsx";
import Execution from "./pages/Execution.jsx";

const PAGES = { Portfolio, Analytics, Execution };

export default function App() {
  const [page, setPage] = useState("Portfolio");
  // cash lives server-side so the background alert job sizes trades with it
  const [cash, setCash] = useState(0);
  const savedCash = useRef(null);       // what the server holds, to skip no-op saves
  const cashEdited = useRef(false);     // typed in since the box was last set
  const cashSets = useRef(0);           // how often the box was set from the server
  const [cashError, setCashError] = useState("");
  // what buys recorded with their cash cost beyond it: cash stops at $0
  const [cashOwed, setCashOwed] = useState(0);
  const [regimes, setRegimes] = useState(null);
  const [status, setStatus] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshError, setRefreshError] = useState("");
  const [dataVersion, setDataVersion] = useState(0);

  const loadRegimes = () => get("/api/regimes").then(setRegimes).catch(() => setRegimes(null));

  // the box shows what the server holds: anything typed and not saved is gone
  const showSavedCash = (c) => {
    setCash(c);
    savedCash.current = c;
    cashEdited.current = false;
    cashSets.current += 1;
  };

  useEffect(() => {
    loadRegimes();
    get("/api/prices/status").then(setStatus).catch(() => setStatus(null));
    get("/api/settings")
      .then((s) => {
        showSavedCash(s.cash);
        setCashOwed(s.cash_owed || 0);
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
            showSavedCash(r.cash);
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

  const saveCash = () => {
    // a blur with nothing typed since the box was set saves nothing
    if (!cashEdited.current) return;
    cashEdited.current = false;
    const value = Math.max(Number(cash) || 0, 0);
    // the same amount typed again is saved only to settle what's owed (it's
    // your brokerage's cash)
    if (value === savedCash.current && !(cashOwed > 0)) return;
    const sets = cashSets.current;
    put("/api/settings", { cash: value })
      .then((r) => {
        showSavedCash(r.cash);
        localStorage.removeItem("pfm.cash");
        setCashError("");
        setCashOwed(r.cash_owed || 0);
        setDataVersion((v) => v + 1);
      })
      .catch((err) => {
        // not saved: the next blur tries again — unless the box was set
        // since, which replaced what you typed
        if (cashSets.current === sets) cashEdited.current = true;
        setCashError("Cash not saved: " + err.message);
      });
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
            onChange={(e) => setCash(e.target.value)}
            // every keystroke, even one that leaves the amount as it was
            // (the same $0 typed again settles what's owed)
            onInput={() => { cashEdited.current = true; }}
            onBlur={saveCash}
            onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
          />
        </div>
      </header>

      {refreshError && <div className="error">Refresh failed: {refreshError}</div>}
      {cashError && <div className="error">{cashError}</div>}
      {cashOwed > 0.005 && (
        <div className="notice">
          Buys you recorded cost {fmtUsd(cashOwed)} more than the cash the ledger had, so
          cash shows $0 and the next sale you record as executed pays that first. Until
          then it comes off your cash: the portfolio's value and new orders count it. If no
          sale paid for them, enter the cash your brokerage shows.
        </div>
      )}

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
        onCashChange={(c, owed) => {
          showSavedCash(c);
          setCashOwed(owed || 0);
          setDataVersion((v) => v + 1);
        }}
        // cash set by the page itself, which reloads what depends on it
        // (your brokerage's: it settles anything owed)
        onCashSaved={(c) => {
          showSavedCash(c);
          setCashOwed(0);
        }}
        // the cash as the server holds it, read again by the page after it
        // changed elsewhere (another tab, a sync): shown, the page kept
        onCashLoaded={(c, owed) => {
          showSavedCash(c);
          setCashOwed(owed || 0);
        }} />
    </div>
  );
}
