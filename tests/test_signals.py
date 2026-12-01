from dataclasses import replace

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
