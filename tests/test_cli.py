import plistlib
from pathlib import Path

import pytest

import app.cli as cli


def test_parser_commands():
    parser = cli.build_parser()
    args = parser.parse_args(["daily", "--force", "--no-email"])
    assert args.func is cli.cmd_daily and args.force and args.no_email
    assert parser.parse_args(["service", "install"]).action == "install"
    with pytest.raises(SystemExit):
        parser.parse_args(["service", "explode"])


def test_launchd_plist_runs_serve_from_repo(tmp_path):
    plist = cli.launchd_plist(python="/repo/.venv/bin/python", root=tmp_path)
    assert plist["ProgramArguments"] == ["/repo/.venv/bin/python", "-m", "app.cli", "serve"]
    assert plist["WorkingDirectory"] == str(tmp_path)
    assert plist["RunAtLoad"] and plist["KeepAlive"]
    assert plist["StandardOutPath"].startswith(str(tmp_path / "data" / "logs"))
    assert "/repo/.venv/bin" in plist["EnvironmentVariables"]["PATH"]
    plistlib.dumps(plist)  # serializable as a real plist


def test_protected_location_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    assert cli.protected_location_warning(tmp_path / "Documents" / "pfm") is not None
    assert cli.protected_location_warning(tmp_path / "code" / "pfm") is None


def test_daily_runs_in_process_when_no_service(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_api", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_setup_logging", lambda to_file=True: None)
    monkeypatch.setattr(cli, "_services", lambda: "SERVICES")
    seen = {}

    def fake_run_daily(services, force, send):
        seen.update(services=services, force=force, send=send)
        return {"status": "up_to_date"}

    import app.jobs
    monkeypatch.setattr(app.jobs, "run_daily", fake_run_daily)
    cli.main(["daily", "--no-email"])
    assert seen == {"services": "SERVICES", "force": False, "send": False}
    assert '"up_to_date"' in capsys.readouterr().out


def test_daily_delegates_to_running_service(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "_api", lambda path, method="GET", timeout=0: calls.append(
        (path, method)) or {"status": "processed"})
    cli.main(["daily", "--force"])
    assert calls == [("/api/jobs/daily?force=true&send=true", "POST")]
