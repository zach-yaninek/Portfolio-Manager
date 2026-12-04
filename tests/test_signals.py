from dataclasses import replace

import pytest
from fakes import FakeServices, regime_path

from app.signals import build_report, period_key, render_email, should_email

# 2026-11-02 is a Monday; 10 business days of bull
BULL = ["bull"] * 10


def test_first_session_of_period_is_a_decision_day_and_rebalances():
    svc = FakeServices(regime_path(BULL), upto=5)          # Mon 2026-11-09
    report = build_report(svc, last_processed="2026-11-06", last_period="2026-W45")
    assert report.decision_day and report.period == "2026-W46"
    assert report.kind == "rebalance" and report.actionable
    assert [t["symbol"] for t in report.trades] == ["TLT", "SPY"]  # sells first
    assert should_email(report)


def test_same_period_is_quiet_and_sends_nothing():
    svc = FakeServices(regime_path(BULL), upto=6)          # Tue, period already decided
    report = build_report(svc, last_processed="2026-11-09", last_period="2026-W46")
    assert not report.decision_day
    assert report.kind == "quiet" and report.trades == []
    assert not should_email(report)


def test_hold_on_decision_day_is_a_check_in_controlled_by_pref():
    svc = FakeServices(regime_path(BULL), upto=5, action="hold")
    report = build_report(svc, last_processed="2026-11-06", last_period="2026-W45")
    assert report.kind == "hold" and report.trades == []
    assert should_email(report, checkin=True)
    assert not should_email(report, checkin=False)


def test_regime_trigger_between_decision_days_is_urgent():
    path = regime_path(["bull"] * 6 + ["bear"] * 4)        # flips Tue 2026-11-10
    svc = FakeServices(path, upto=6)
    report = build_report(svc, last_processed="2026-11-09", last_period="2026-W46")
    assert report.trigger_fired and report.kind == "urgent"
    assert report.market["changed"] and report.market["regime"] == "bear"
    subject, text, html = render_email(report)
    assert "URGENT" in subject and "BEAR" in subject
    assert "marketable limit" in text


def test_trigger_detected_even_if_flip_day_was_missed():
    # app asleep Tue+Wed: the flip on Tue must still be caught on Thursday
    path = regime_path(["bull"] * 6 + ["bear"] * 4)
    svc = FakeServices(path, upto=8)                        # Thu 2026-11-12
    report = build_report(svc, last_processed="2026-11-09", last_period="2026-W46")
    assert report.trigger_fired and report.kind == "urgent"


def test_trigger_disabled_by_config_waits_for_decision_day():
    path = regime_path(["bull"] * 6 + ["bear"] * 4)
    svc = FakeServices(path, upto=6)
    svc.cfg = replace(svc.cfg, regime_trigger_enabled=False)
    report = build_report(svc, last_processed="2026-11-09", last_period="2026-W46")
    assert report.trigger_fired and report.kind == "quiet"
    # a market regime change still earns an informational email if wanted
    assert should_email(report, regime_changes=True)
    assert not should_email(report, regime_changes=False)


def test_monthly_cadence_period_keys():
    from datetime import date
    assert period_key(date(2026, 11, 30), "monthly") == "2026-11"
    assert period_key(date(2026, 12, 1), "monthly") == "2026-12"
    svc = FakeServices(regime_path(BULL), upto=5)
    svc.cfg = replace(svc.cfg, rebalance_frequency="monthly")
    report = build_report(svc, last_processed="2026-11-06", last_period="2026-11")
    assert not report.decision_day                          # November already decided


def test_report_flags_held_asset_flips_and_notes():
    svc = FakeServices(regime_path(BULL), upto=5)
    svc.ledger.last_trade = "2026-10-01"
    report = build_report(svc, last_processed="2026-11-06", last_period="2026-W45")
    assert report.asset_flips == [{"symbol": "TLT", "to": "bear", "p_bear": 0.9}]
    assert any("2026-10-01" in n for n in report.notes)


def test_html_is_escaped():
    svc = FakeServices(regime_path(BULL), upto=5)
    report = build_report(svc, last_processed="2026-11-06", last_period="2026-W45")
    report.trades[0]["symbol"] = "<b>X</b>"
    _, _, html = render_email(report)
    assert "<b>X</b>" not in html and "&lt;b&gt;X&lt;/b&gt;" in html


def _funding_report(action, wanted, funding, trades=()):
    from fakes import FakeServices, regime_path
    svc = FakeServices(regime_path(["bull"] * 10), upto=5, action=action)
    base = FakeServices.suggestions(svc)
    svc.suggestions = lambda cash=None: {
        **base, "action": action, "wanted_trade": wanted, "funding": funding,
        "trades": [dict(t, actionable=action == "rebalance") for t in trades]}
    from app.signals import build_report
    return build_report(svc, last_processed=None, last_period=None)


def test_unfundable_decision_says_why_nothing_is_placed():
    funding = {"cash": 0.0, "sell_proceeds": 0.0, "buys_requested": 1800.0,
               "buys_funded": 0.0, "scale": 0.0}
    report = _funding_report("hold", True, funding)
    assert report.kind == "hold"
    assert any("calls for $1,800.00 of buys" in n and "Add cash" in n for n in report.notes)


def test_no_funding_note_when_the_smart_rule_said_hold():
    funding = {"cash": 500.0, "sell_proceeds": 0.0, "buys_requested": 2000.0,
               "buys_funded": 500.0, "scale": 0.25}
    report = _funding_report("hold", False, funding)
    assert not any("buys" in n.lower() for n in report.notes)


def test_trimmed_buys_are_reported_in_dollars():
    from fakes import TRADES
    funding = {"cash": 0.0, "sell_proceeds": 1200.0, "buys_requested": 1240.0,
               "buys_funded": 1200.0, "scale": 0.967742}
    report = _funding_report("rebalance", True, funding, TRADES)
    assert any("Buys trimmed by $40.00" in n for n in report.notes)


# ----------------------------- check of the job clock and empty cache (6c2cec8)


@pytest.mark.parametrize("start, upto, day", [
    ("2026-11-16", 7, "Fri Nov 27"),      # Wednesday's alert, for the day after Thanksgiving
    ("2029-06-25", 5, "Tue Jul 3"),       # July's first session (monthly), for July 3
    ("2030-12-16", 5, "Tue Dec 24"),      # Monday's (weekly), for Christmas Eve
])
def test_an_alert_for_an_early_close_ends_its_window_before_the_close(start, upto, day):
    """P2: the alert said to trade "between 10:00 and 15:30 ET" whatever the
    session its orders are for: on a 1 pm early close the job's own deadline
    for them is 13:00, and anyone who followed the email met a closed market.
    The window ends half an hour before the close, and the close is said —
    the email is resent unchanged until 13:00, so a late one still says how
    long is left. In the text and the HTML, and for urgent orders too."""
    svc = FakeServices(regime_path(BULL, start=start), upto=upto)
    report = build_report(svc, last_processed=None, last_period=None)
    assert report.kind == "rebalance"
    close = f"({day} is an early close: the market closes at 13:00 ET)"
    subject, text, html = render_email(report)
    assert subject.startswith(f"[PFM] Rebalance: 2 trades for {day}")
    timing = next(ln for ln in text.splitlines() if ln.startswith("Timing:"))
    assert timing.startswith(f"Timing: between 10:00 and 12:30 ET {close}. Tight-spread")
    assert f"Trade between 10:00 and 12:30 ET {close}. Tight-spread" in html
    assert "15:30" not in text and "15:30" not in html
    _, text, html = render_email(replace(report, kind="urgent"))
    assert f"Timing: regime-triggered — use marketable limit orders near the open {close}." \
        in text
    assert f"Regime-triggered: marketable limit orders near the open {close}." in html


def test_an_alert_for_a_regular_close_keeps_the_usual_window():
    svc = FakeServices(regime_path(BULL, start="2026-11-16"), upto=6)    # Tue 11-24
    _, text, html = render_email(build_report(svc, last_processed=None, last_period=None))
    assert "Timing: between 10:00 and 15:30 ET. Tight-spread" in text      # Wed 11-25
    assert "Trade between 10:00 and 15:30 ET. Tight-spread" in html
    assert "early close" not in text + html
