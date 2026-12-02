"""Robinhood activity CSV parsing and the import endpoint's replace semantics."""

import pytest

from core.portfolio import Ledger
from core.portfolio.robinhood import looks_like_activity_csv, parse_activity

# shape of Robinhood's export: newest first, money with $ and (), a multi-line
# quoted description, non-trade activity, an option trade and the disclaimer
# footer row with an extra field
SAMPLE = '''"Activity Date","Process Date","Settle Date","Instrument","Description","Trans Code","Quantity","Price","Amount"
"11/20/2026","11/20/2026","11/21/2026","TLT","iShares 20+ Year Treasury Bond ETF
CUSIP: 464287432","Sell","10","$81.25","$812.50"
"11/20/2026","11/20/2026","11/21/2026","BRK.B","Berkshire Hathaway
CUSIP: 084670702","Buy","0.5","$575.00","($287.50)"
"11/18/2026","11/18/2026","11/18/2026","SPY","Cash Div: R/D 2026-11-14 P/D 2026-11-18 - 4 shares at 1.8","CDIV","","","$7.20"
"11/10/2026","11/10/2026","11/11/2026","SPY","SPDR S&P 500 ETF
CUSIP: 78462F103","Buy","1.25","$1,000.40","($1,250.50)"
"11/03/2026","11/03/2026","11/03/2026","","ACH Deposit","ACH","","","$500.00"
"11/02/2026","11/02/2026","11/03/2026","SPY","SPY 12/18/2026 Put $650.00","BTO","1","$4.10","($410.00)"
"","","","","","","","","","The data provided is for informational purposes only."
'''.encode()


def test_detects_and_parses_activity_csv():
    assert looks_like_activity_csv(SAMPLE)
    assert not looks_like_activity_csv(b"symbol,side,quantity,price,executed_at\n")
    trades, summary = parse_activity(SAMPLE)
    assert list(trades.itertuples(index=False, name=None)) == [
        ("SPY", "buy", 1.25, 1000.40, "2026-11-10"),
        ("BRK-B", "buy", 0.5, 575.0, "2026-11-20"),     # buys before sells within a day
        ("TLT", "sell", 10.0, 81.25, "2026-11-20"),
    ]
    assert summary["start"] == "2026-11-02" and summary["end"] == "2026-11-20"
    assert "unparsed_trade_rows" not in summary
    assert summary["other_activity"] == {"CDIV": 1, "ACH": 1, "BTO": 1}


def test_import_replaces_app_records_in_range():
    led = Ledger(":memory:")
    led.record_trade("TLT", "buy", 10, 90.0, "2026-06-01")                 # history: kept
    led.record_trade("SPY", "buy", 1.2, 1001.0, "2026-11-10", "suggestion")  # approx: replaced
    trades, summary = parse_activity(SAMPLE)
    res = led.replace_trades(trades, summary["start"], summary["end"])
    assert res == {"replaced": 1, "added": 3}
    pos = led.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == pytest.approx({"SPY": 1.25, "BRK-B": 0.5})
    assert led.realized_pnl()["pnl"].sum() == pytest.approx(10 * (81.25 - 90.0))
    led.close()


def test_import_endpoint_reports_robinhood_summary(monkeypatch):
    import app.main as main
    from asgi import ASGIClient

    ledger = Ledger(":memory:")
    ledger.record_trade("TLT", "buy", 10, 90.0, "2026-06-01")
    monkeypatch.setattr(main.services, "ledger", ledger)
    monkeypatch.setattr(main.services, "_memo", {})
    # multipart upload of the sample file
    boundary = "pfmboundary"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"activity.csv\"\r\nContent-Type: text/csv\r\n\r\n").encode() \
        + SAMPLE + f"\r\n--{boundary}--\r\n".encode()
    client = ASGIClient(main.app)
    res = client.request("POST", "/api/trades/import", raw_body=body,
                         headers={"content-type": f"multipart/form-data; boundary={boundary}"})
    assert res.status_code == 200, res.text
    out = res.json()
    assert out["format"] == "robinhood" and out["imported"] == 3
    assert out["other_activity"]["CDIV"] == 1
    ledger.close()


def test_rejects_file_with_an_unreadable_trade_row_before_any_write():
    """Review P1: a blank-price SPY buy must not let the import delete the
    existing SPY fill it covers while importing only the readable TLT row."""
    led = Ledger(":memory:")
    led.record_trade("SPY", "buy", 2, 600.0, "2026-11-10", "suggestion")
    bad = '''"Activity Date","Process Date","Settle Date","Instrument","Description","Trans Code","Quantity","Price","Amount"
"11/12/2026","11/12/2026","11/13/2026","TLT","iShares","Buy","3","$80.00","($240.00)"
"11/10/2026","11/10/2026","11/11/2026","SPY","SPDR","Buy","2","","($1,200.00)"
'''.encode()
    with pytest.raises(ValueError, match="1 trade row"):
        parse_activity(bad)
    pos = led.positions().set_index("symbol")["quantity"].to_dict()
    assert pos == {"SPY": 2.0}  # untouched
    led.close()


def test_rejects_lines_the_csv_reader_cannot_parse_but_tolerates_the_footer():
    broken = SAMPLE.replace(
        b'"11/03/2026","11/03/2026","11/03/2026","","ACH Deposit","ACH","","","$500.00"\n',
        b'"11/03/2026","11/03/2026","11/03/2026","SPY","x","Buy","1","$1.00","($1.00)","extra"\n')
    with pytest.raises(ValueError, match="unparseable line"):
        parse_activity(broken)
    trades, _ = parse_activity(SAMPLE)          # footer row alone is fine
    assert len(trades) == 3


def test_import_endpoint_refuses_incomplete_export(monkeypatch):
    import app.main as main
    from asgi import ASGIClient

    ledger = Ledger(":memory:")
    ledger.record_trade("SPY", "buy", 2, 600.0, "2026-11-10")
    monkeypatch.setattr(main.services, "ledger", ledger)
    monkeypatch.setattr(main.services, "_memo", {})
    bad = ('"Activity Date","Process Date","Settle Date","Instrument","Description",'
           '"Trans Code","Quantity","Price","Amount"\n'
           '"11/12/2026","11/12/2026","11/13/2026","TLT","x","Buy","3","$80.00","($240.00)"\n'
           '"11/10/2026","11/10/2026","11/11/2026","SPY","x","Buy","2","","($1,200.00)"\n'
           ).encode()
    boundary = "pfmboundary"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"activity.csv\"\r\nContent-Type: text/csv\r\n\r\n").encode() \
        + bad + f"\r\n--{boundary}--\r\n".encode()
    res = ASGIClient(main.app).request(
        "POST", "/api/trades/import", raw_body=body,
        headers={"content-type": f"multipart/form-data; boundary={boundary}"})
    assert res.status_code == 422 and "Nothing was changed" in res.json()["detail"]
    assert ledger.positions().set_index("symbol")["quantity"].to_dict() == {"SPY": 2.0}
    ledger.close()
