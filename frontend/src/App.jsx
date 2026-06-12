import { useEffect, useState } from "react";
import { get } from "./api.js";
import Portfolio from "./pages/Portfolio.jsx";
import Analytics from "./pages/Analytics.jsx";
import Execution from "./pages/Execution.jsx";

const PAGES = { Portfolio, Analytics, Execution };

export default function App() {
  const [page, setPage] = useState("Portfolio");
  const [cash, setCash] = useState(() => Number(localStorage.getItem("pfm.cash")) || 0);
  const [regimes, setRegimes] = useState(null);

  useEffect(() => {
    get("/api/regimes").then(setRegimes).catch(() => setRegimes(null));
  }, []);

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

      <Page cash={cash} regimes={regimes} />
    </div>
  );
}
