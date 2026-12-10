"""Review 6210881422, comment 4816961874 (P2): check each fill's price before
settling its batch.

Since e59ec07 a run settles what the alerts already sent are owed first, on
its own inputs (_settle), before the new-order gate (missing_closes, the
models). That bypassed the gate's refusal check for a leg's own close: TLT's
cached $80 close, with an active refusal of the provider's corrected price,
was booked, the batch consumed, and only then TLT reported among the missing
closes. Each leg auto-record books is now checked as a decision symbol is —
a final close, not one a refused history disputes — on its own: whatever
else new orders need, and nothing else (an unrelated symbol's refusal holds
new orders, not the batch).

The job runs FakeServices (tests/fakes.py) with a real ledger. Where the
price cache matters, the run reads a real one the way the app does
(Services' own reads, over a parquet file and its refusal memory), refreshed
from a fake provider by the real update_price_cache.
"""

import json
import types

import pandas as pd
import pytest
from fakes import TRADES
from test_jobs import _client, _pfm, _real_ledger_services, et

import app.services as services_mod
import app.state as state_mod
from app import jobs, notify
from app.state import load_state
from core.data import prices

TUESDAY = pd.Timestamp("2026-11-10")            # the 2026-11-09 alert's fill session
CLOSES = {"^GSPC": 6000.0, "SPY": 700.0, "TLT": 80.0, "GLD": 300.0}
# what the run reads of the price cache: the app's own reads (Services), in
# place of the fake's stand-ins — final closes, refusals, the gate on them
READS = ("close_prices", "missing_closes", "disputed_closes", "refused_histories",
         "stuck_prices", "decision_symbols", "_proxy")
EMPTY = ("its full price history from the provider came back empty, so its cached prices "
         "are kept until a full download comes back complete")
WAITS = f"no final 2026-11-10 close yet for TLT. TLT: {EMPTY}"


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    """The emails sent (subjects), the state file in a temporary directory."""
    monkeypatch.setattr(state_mod, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(state_mod, "LOCK_PATH", tmp_path / ".lock")
    sent = []
    monkeypatch.setattr(notify, "configured", lambda: True)
    monkeypatch.setattr(notify, "send_email",
                        lambda subject, text, html=None, **kw: sent.append(subject))
    return sent


def _provider(monkeypatch):
    """The price provider (prices.fetch_history): daily closes (CLOSES) from
    June through ``through``. A ``corrected`` symbol's Tuesday close is $1
    more, and its full history comes back empty — or, with ``full_from``,
    starting then — until it is ``complete``: refused meanwhile, the symbol
    is held at its cached rows, its Tuesday close included."""
    provider = {"through": "2026-11-09", "corrected": set(), "complete": False,
                "full_from": None}

    def fetch_history(symbols, start=None):
        rows = []
        for sym in symbols:
            first = start or "2026-06-01"
            if start is None and sym in provider["corrected"] and not provider["complete"]:
                if provider["full_from"] is None:
                    continue                                    # came back empty
                first = provider["full_from"]
            for day in pd.bdate_range(first, provider["through"]):
                close = CLOSES[sym] + (1.0 if sym in provider["corrected"] and day == TUESDAY
                                       else 0.0)
                rows.append({"date": day, "symbol": sym, "open": close, "high": close,
                             "low": close, "close": close, "volume": 1e6})
        return pd.DataFrame(rows, columns=["date", "symbol", *prices.FIELDS])
    monkeypatch.setattr(prices, "fetch_history", fetch_history)
    return provider


def _on_a_price_cache(monkeypatch, tmp_path, symbols=("^GSPC", "SPY", "TLT")):
    """A real ledger (TLT 20 shares, $500 cash, auto-record on) whose run
    refreshes a real price cache from the provider and reads it as the app
    does. The cache holds closes through Mon 2026-11-09."""
    path = tmp_path / "prices.parquet"
    monkeypatch.setattr(services_mod, "PRICES_PATH", path)
    provider = _provider(monkeypatch)
    svc = _real_ledger_services(auto=True, sessions=12)                 # through Tue 11-17
    monkeypatch.setattr(svc, "_cached", lambda key, compute: compute(), raising=False)
    for name in READS:
        if (read := getattr(services_mod.Services, name, None)) is not None:
            monkeypatch.setattr(svc, name, types.MethodType(read, svc), raising=False)
    monkeypatch.setattr(svc, "refresh_prices",
                        lambda: prices.update_price_cache(list(symbols), path))
    svc.refresh_prices()
    return svc, provider


def _corrected_by_the_run(svc, provider, symbol="TLT", **refusal):
    """Monday's alert (sell TLT $1,200, buy SPY $1,200); Tuesday's closes
    cached at 16:20 (a page load refreshed them), TLT's at $80; by the 16:40
    run the provider has corrected ``symbol``'s, and refuses its full
    history (``refusal``: how, _provider)."""
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))                    # the alert, armed
    provider["through"] = "2026-11-10"
    svc.refresh_prices()                                               # 16:20
    assert svc.close_prices().loc[TUESDAY, "TLT"] == 80.0
    provider.update(corrected={symbol}, **refusal)
    svc.pos = 6


def _auto_fills(svc):
    """What auto-record booked: symbol -> (side, price)."""
    return {sym: (side, price) for sym, side, price in svc.ledger._conn.execute(
        "SELECT symbol, side, price FROM trades WHERE source = 'auto'")}


def test_a_fill_isnt_booked_at_a_close_whose_correction_is_refused(outbox, monkeypatch, tmp_path):
    """The reviewer's run: TLT's cached Tuesday close is $80, and the
    provider's corrected price is refused (its full history came back
    empty). The run booked both fills, TLT at the disputed $80, consumed the
    batch, and only then reported TLT among the missing closes. The batch
    waits for TLT's close now, saying why, while the decision waits for TLT
    as before; once the provider's history is taken, the corrected close is
    the one booked."""
    svc, provider = _on_a_price_cache(monkeypatch, tmp_path)
    _corrected_by_the_run(svc, provider)
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert prices.refused_histories(services_mod.PRICES_PATH)["TLT"]["last"] == "2026-11-10"
    assert svc.close_prices().loc[TUESDAY, "TLT"] == 80.0               # held as it was
    assert res == {"status": "incomplete_closes", "session": "2026-11-10", "missing": ["TLT"]}
    assert _auto_fills(svc) == {}                                       # not at the $80
    st = load_state()
    assert st["pending_fills"]["alert_session"] == "2026-11-09"         # nor consumed
    assert [(o["alert_session"], o.get("waiting")) for o in st["last_auto_records"]] == [
        ("2026-11-09", WAITS)]
    provider["complete"] = True                                         # its history comes back
    assert jobs.run_daily(svc, now=et("2026-11-10 17:45"))["status"] == "processed"
    assert _auto_fills(svc) == {"TLT": ("sell", 81.0), "SPY": ("buy", 700.0)}
    st = load_state()
    assert "pending_fills" not in st
    assert st["last_report"]["notes"][0].startswith("Auto-recorded 2 trades")
    svc.ledger.close()


def test_a_leg_no_decision_reads_waits_for_its_own_close(outbox, monkeypatch, tmp_path):
    """...and a leg the new-order gate doesn't read (TLT left the strategy
    after the alert: a refit demoted it) had nothing to stop it at all: its
    disputed close was booked, and new orders were sized on it. The legs are
    checked on their own: the batch waits, the decision with it, and the
    next morning's problem email says why."""
    svc, provider = _on_a_price_cache(monkeypatch, tmp_path)
    _corrected_by_the_run(svc, provider)
    monkeypatch.setattr(svc, "eligible_symbols", lambda: ["SPY"])
    monkeypatch.setattr(svc, "model_symbols", lambda: ["SPY"])
    assert "TLT" not in svc.decision_symbols()
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res == {"status": "awaiting_fills", "session": "2026-11-10",
                   "alert_session": "2026-11-09", "waiting": WAITS}
    assert _auto_fills(svc) == {} and load_state()["last_processed_session"] == "2026-11-09"
    sent = len(outbox)
    assert jobs.run_daily(svc, now=et("2026-11-11 07:00"))["status"] == "awaiting_fills"
    assert outbox[sent:] == ["[PFM] Problem: auto-record failed"]
    assert load_state()["last_error"]["error"] == (
        "RuntimeError: the decision waits for auto-record to book the 2026-11-09 alert's "
        f"fills ({WAITS})")
    svc.ledger.close()


def test_a_close_still_disputed_once_patience_runs_out_is_left_to_you_saying_why(
        outbox, monkeypatch, tmp_path):
    """A refusal only you can resolve (the provider's history drops too much
    to be taken on its own): the batch waits as for a missing close, and
    once auto-record's patience is spent it is left to you — the hold, and
    its notice, say why, and what resolves it."""
    texts = {}

    def send(subject, text, html=None, **kw):
        outbox.append(subject)
        texts.setdefault(subject, text)
    monkeypatch.setattr(notify, "send_email", send)
    svc, provider = _on_a_price_cache(monkeypatch, tmp_path)
    _corrected_by_the_run(svc, provider, full_from="2026-09-01")         # drops June-August
    assert jobs.run_daily(svc, now=et("2026-11-10 16:40"))["status"] == "incomplete_closes"
    assert _auto_fills(svc) == {}
    provider["through"] = "2026-11-16"
    svc.pos = 10                                                        # Monday: patience spent
    jobs.run_daily(svc, now=et("2026-11-16 16:40"))
    refusal = svc.refused_histories()["TLT"]
    assert "starts 2026-09-01" in refusal and "delete" in refusal       # only you can
    (hold,) = load_state()["needs_reconciliation"]["holds"]
    assert (hold["alert_session"], hold["reason"]) == (
        "2026-11-09", f"no final 2026-11-10 close for TLT. TLT: {refusal}")
    assert f"TLT: {refusal}." in texts["[PFM] Action needed: the 2026-11-09 alert's trades"]
    assert _auto_fills(svc) == {}
    svc.ledger.close()


def test_a_preview_doesnt_promise_a_booking_the_run_wont_make(outbox, monkeypatch, tmp_path):
    """A preview decides a due batch with the run's own checks (_fate): with
    TLT's close disputed it said "the scheduled run books them, then sizes
    the orders" (TLT left the strategy, so nothing else stopped it). It
    says what the batch waits for, and books nothing."""
    svc, provider = _on_a_price_cache(monkeypatch, tmp_path)
    _corrected_by_the_run(svc, provider)
    monkeypatch.setattr(svc, "eligible_symbols", lambda: ["SPY"])
    monkeypatch.setattr(svc, "model_symbols", lambda: ["SPY"])
    res = jobs.run_daily(svc, send=False, now=et("2026-11-10 16:40"))   # pfm daily --no-email
    assert res == {"status": "awaiting_fills", "session": "2026-11-10",
                   "alert_session": "2026-11-09", "waiting": WAITS}
    assert _auto_fills(svc) == {} and "last_auto_records" not in load_state()
    svc.ledger.close()


def test_the_page_says_what_the_batch_waits_for_then_that_the_run_will_hold(
        outbox, monkeypatch, capsys, tmp_path):
    """The Execution page and `pfm daily --show` say what the next run does
    with the batch: it waits for TLT's disputed close, and why; once
    auto-record's patience is spent (Monday's close in), that run will hold
    new orders — and the alert's orders aren't said to be auto-record's."""
    svc, provider = _on_a_price_cache(monkeypatch, tmp_path)
    _corrected_by_the_run(svc, provider)
    pfm = _pfm(monkeypatch, capsys, svc)
    assert '"incomplete_closes"' in pfm("2026-11-10 16:40", "daily")
    out = pfm("2026-11-10 17:00", "daily", "--show")                   # in back-off
    assert '"backoff"' in out and "ORDERS" not in out
    assert ("No orders yet: auto-record settles the 2026-11-09 alert's fills first "
            f"({WAITS}).") in out
    client = _client(monkeypatch, svc)

    def shown():
        status = client.get("/api/alerts/status").json()
        alert = client.get("/api/signals/latest").json()["alert"]
        return ([(r["alert_session"], r.get("waiting"), r.get("will_hold"))
                 for r in status["auto_record_log"]],
                (status["held_back"] or {}).get("status"), alert["auto_record"])
    assert shown() == ([("2026-11-09", WAITS, None)], "awaiting_fills", True)
    provider["through"] = "2026-11-16"
    svc.refresh_prices()                                               # a page load, Monday
    svc.pos = 10
    reason = f"no final 2026-11-10 close for TLT. TLT: {EMPTY}"
    assert shown() == ([("2026-11-09", None, reason)], "would_hold", False)
    svc.ledger.close()


@pytest.mark.parametrize("gate", ["reads TLT", "doesn't read TLT"])
def test_what_the_page_says_the_batch_waits_for_is_as_the_closes_stand_now(
        outbox, monkeypatch, tmp_path, gate):
    """Check of 1379039 (closes-docs F2): the run left the batch waiting for
    TLT's disputed close, saying why — its cached prices are kept until a
    full download comes back complete. A page load's refresh then took the
    provider's history: the refusal lifted, TLT's corrected $81 close
    cached. The page said, in one view, that the scheduled run books them
    (held_back) and that the refusal still held (the auto-record line, as
    the run left it), until the next run. The line now says what that run
    will do, as held_back does; then the run books them at $81. Whether or
    not the new-order gate reads TLT (a symbol a refit dropped after the
    alert)."""
    svc, provider = _on_a_price_cache(monkeypatch, tmp_path)
    _corrected_by_the_run(svc, provider)
    if gate == "doesn't read TLT":
        monkeypatch.setattr(svc, "eligible_symbols", lambda: ["SPY"])
        monkeypatch.setattr(svc, "model_symbols", lambda: ["SPY"])
    jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    client = _client(monkeypatch, svc)

    def shown():
        status = client.get("/api/alerts/status").json()
        return ([(r["alert_session"], r.get("waiting"), r.get("will_hold"))
                 for r in status["auto_record_log"]],
                (status["held_back"] or {}).get("waiting"))
    assert shown() == ([("2026-11-09", WAITS, None)], WAITS)
    provider["complete"] = True
    svc.refresh_prices()                                               # a page load
    assert svc.refused_histories() == {}
    assert svc.close_prices().loc[TUESDAY, "TLT"] == 81.0
    books = "the scheduled run books them, then sizes the orders"
    assert shown() == ([("2026-11-09", books, None)], books)
    assert jobs.run_daily(svc, now=et("2026-11-10 17:45"))["status"] == "processed"
    assert _auto_fills(svc) == {"TLT": ("sell", 81.0), "SPY": ("buy", 700.0)}
    svc.ledger.close()


def test_an_unrelated_symbols_refusal_doesnt_hold_up_the_batch(outbox, monkeypatch, tmp_path):
    """Only the legs auto-record books are checked: a refusal for a symbol
    no leg trades (GLD, which new orders need) holds new orders, not the
    batch, booked at its own legs' closes as before."""
    svc, provider = _on_a_price_cache(monkeypatch, tmp_path,
                                      symbols=("^GSPC", "SPY", "TLT", "GLD"))
    monkeypatch.setattr(svc, "model_symbols", lambda: ["SPY", "TLT", "GLD"])
    _corrected_by_the_run(svc, provider, symbol="GLD")
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res == {"status": "incomplete_closes", "session": "2026-11-10", "missing": ["GLD"]}
    assert _auto_fills(svc) == {"TLT": ("sell", 80.0), "SPY": ("buy", 700.0)}
    svc.ledger.close()


def test_a_legs_close_fetched_before_it_was_final_isnt_a_fill_price(
        outbox, monkeypatch, tmp_path):
    """The other half of what a decision's close must be, for the legs too:
    final. TLT's Tuesday row fetched at 3 pm is the live quote, not the
    close: the batch waits for it (the refresh that would fetch it again
    fails)."""
    svc, provider = _on_a_price_cache(monkeypatch, tmp_path)
    jobs.run_daily(svc, now=et("2026-11-09 16:40"))
    provider["through"] = "2026-11-10"
    svc.refresh_prices()
    panel = pd.read_parquet(services_mod.PRICES_PATH)
    tue = (panel["symbol"] == "TLT") & (panel["date"] == TUESDAY)
    panel.loc[tue, "fetched_at"] = pd.Timestamp("2026-11-10 15:00", tz="America/New_York")
    panel.to_parquet(services_mod.PRICES_PATH)
    monkeypatch.setattr(svc, "refresh_prices", lambda: None)
    svc.pos = 6
    res = jobs.run_daily(svc, now=et("2026-11-10 16:40"))
    assert res == {"status": "incomplete_closes", "session": "2026-11-10", "missing": ["TLT"]}
    assert _auto_fills(svc) == {}
    assert load_state()["last_auto_records"][0]["waiting"] == \
        "no final 2026-11-10 close yet for TLT"
    svc.ledger.close()


def _batch(svc, trades=TRADES):
    """A batch as the run arms it: the ledger version, cash revision and
    brokerage snapshots its orders were computed at."""
    return {"alert_session": "2026-11-09", "trades": trades,
            "ledger_version": svc.ledger.trades_version(),
            "cash_version": svc.ledger.cash_version(),
            "confirmations": svc.ledger.holdings_confirmations()}


REFUSED = {"TLT": EMPTY, "GLD": EMPTY}


@pytest.mark.parametrize("disputed, session, trades, fate", [
    (["TLT"], "2026-11-10", TRADES, ("waiting", WAITS)),
    (["TLT"], "2026-11-16", TRADES,                                     # past its patience
     ("unpriced", f"no final 2026-11-10 close for TLT. TLT: {EMPTY}")),
    (["GLD"], "2026-11-10", TRADES, "book"),                            # no leg's
    (["TLT"], "2026-11-10",                                             # a sale never placed
     [dict(TRADES[0], pdt={"allowed": False}), TRADES[1]], "book"),
], ids=["a leg's close", "past auto-record's patience", "an unrelated symbol's",
        "a PDT-blocked sale's"])
def test_what_a_disputed_close_does_to_a_due_batch(monkeypatch, disputed, session, trades,
                                                   fate):
    """_fate, which the run, a preview and the status view share: a leg it
    books whose close is disputed makes the batch wait, then leaves it to
    you, saying why; a disputed close it doesn't book from changes
    nothing."""
    svc = _real_ledger_services(auto=True, sessions=12)
    svc.pos = 10                                    # closes through Mon 11-16, Tuesday's in
    svc.disputed = disputed
    monkeypatch.setattr(svc, "refused_histories", lambda: dict(REFUSED))
    got, detail = jobs._fate(svc, {}, _batch(svc, trades), session)
    assert (got if fate == "book" else (got, detail)) == fate
    svc.ledger.close()


def test_services_says_which_closes_are_disputed_of_the_symbols_asked(monkeypatch, tmp_path):
    """Services.disputed_closes: missing_closes' rule for a decision symbol,
    for any symbols (a batch's legs) — refused while the provider still
    prints it (its newest bar within the six sessions through the session
    asked), whatever else is refused; silent all that window (delisted), or
    with no newest bar on record, it disputes nothing."""
    from test_decision_closes import _panel, _services
    idx = pd.bdate_range("2026-11-02", periods=6)
    panel, _ = _panel(["^GSPC", "SPY", "TLT", "GLD"])
    s = _services(monkeypatch, tmp_path, panel)
    memory = tmp_path / "prices.coverage.json"
    entry = {"problem": "came back empty", "manual": False}
    newest = idx[-1].date().isoformat()
    memory.write_text(json.dumps({"TLT": {**entry, "last": newest},
                                  "GLD": {**entry, "last": newest}}))
    assert s.disputed_closes(["SPY", "TLT"], idx[-1]) == ["TLT"]
    assert s.disputed_closes(["SPY"], idx[-1]) == []
    assert s.missing_closes(idx[-1]) == ["TLT"]                         # the gate: the same rule
    memory.write_text(json.dumps({"TLT": {**entry, "last": "2026-10-30"}}))
    assert s.disputed_closes(["TLT"], idx[-1]) == []                    # silent all window
    memory.write_text(json.dumps({"TLT": entry}))
    assert s.disputed_closes(["TLT"], idx[-1]) == []
    s.ledger.close()


@pytest.mark.parametrize("up", [True, False], ids=["the service up", "in-process"])
def test_the_error_and_pfm_status_say_what_the_batch_waits_for_now(
        outbox, monkeypatch, capsys, tmp_path, up):
    """Check of 9f1861d (docs A): the batch waited for TLT's disputed close
    into the next morning (a leg the new-order gate doesn't read: the wait
    is auto-record's own), so the run recorded it as auto-record's failure.
    A page load's refresh then lifted the refusal: the page's auto-record
    line said the scheduled run books them, while the error line above it —
    and `pfm status`, which printed only that error — still said it waited
    for TLT's close. An error that no longer says what the batch waits for
    is dropped, and `pfm status` says what it waits for now, as the page
    does."""
    svc, provider = _on_a_price_cache(monkeypatch, tmp_path)
    _corrected_by_the_run(svc, provider)
    monkeypatch.setattr(svc, "eligible_symbols", lambda: ["SPY"])
    monkeypatch.setattr(svc, "model_symbols", lambda: ["SPY"])
    pfm = _pfm(monkeypatch, capsys, svc, up=up)
    pfm("2026-11-10 16:40", "daily")
    pfm("2026-11-11 07:00", "daily")                     # the next morning: a failure
    error = ("RuntimeError: the decision waits for auto-record to book the 2026-11-09 "
             f"alert's fills ({WAITS})")
    assert load_state()["last_error"]["error"] == error
    client = _client(monkeypatch, svc)
    assert client.get("/api/alerts/status").json()["last_error"]["error"] == error
    out = pfm("2026-11-11 07:10", "status")
    assert f"auto-record: {error}" in out
    assert f"waiting to book the 2026-11-09 alert's fills: {WAITS}" in out
    provider["complete"] = True
    svc.refresh_prices()                                 # a page load
    books = "the scheduled run books them, then sizes the orders"
    status = client.get("/api/alerts/status").json()
    assert (status["held_back"]["waiting"], status["last_error"]) == (books, None)
    out = pfm("2026-11-11 07:20", "status")
    assert "LAST ERROR" not in out
    assert f"waiting to book the 2026-11-09 alert's fills: {books}" in out
    svc.ledger.close()
