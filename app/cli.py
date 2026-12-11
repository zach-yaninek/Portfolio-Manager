"""`pfm` — one command for running, alerting and installing the app.

    pfm install            one-time setup: build dashboard, email alerts, login service
    pfm serve              run the dashboard + API + scheduler (http://localhost:8000)
    pfm open               open the dashboard in the browser
    pfm status             data freshness, regime, last alert, service health
    pfm daily [--force]    run the after-close update now (emails if there's a signal)
    pfm refit              refit the jump models now
    pfm email setup|test   configure / verify email alerts
    pfm service install|uninstall|status|restart|logs   macOS login service (launchd)
    pfm app install|uninstall   clickable ~/Applications/Portfolio Manager.app (macOS)
    pfm build              build the React dashboard (needs Node.js)

``pfm daily``/``refit`` delegate to the running service when there is one, so
the service's caches stay coherent and nothing runs twice.
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from logging.handlers import RotatingFileHandler
from pathlib import Path

from core.config import DATA_DIR, PROJECT_ROOT

HOST, PORT = "127.0.0.1", 8000
URL = f"http://localhost:{PORT}"
LABEL = "com.portfolio-manager.server"
LOG_DIR = DATA_DIR / "logs"
PROTECTED_DIRS = ("Documents", "Desktop", "Downloads", "Library/Mobile Documents")


# ------------------------------------------------------------------ helpers


def _setup_logging(to_file: bool = True) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if to_file:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(LOG_DIR / "pfm.log", maxBytes=1_000_000,
                                            backupCount=5))
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _api(path: str, method: str = "GET", timeout: float = 600.0) -> dict | None:
    """Call the running service; None when it isn't up."""
    req = urllib.request.Request(f"http://{HOST}:{PORT}{path}", method=method,
                                 data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"null")
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return None


def _server_up() -> bool:
    return _api("/api/health", timeout=3) is not None


def _services():
    from app.services import Services
    return Services()


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


# ------------------------------------------------------------------ commands


def cmd_serve(args) -> None:
    import uvicorn

    if args.no_scheduler:
        os.environ["PFM_SCHEDULER"] = "0"
    _setup_logging(to_file=True)
    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="info",
                access_log=args.access_log)


def cmd_open(_args) -> None:
    if not _server_up():
        print("The app isn't running. Start it with `pfm serve`, or install the login "
              "service with `pfm service install`.")
    webbrowser.open(URL)


def cmd_daily(args) -> None:
    query = f"?force={str(args.force).lower()}&send={str(not args.no_email).lower()}"
    result, services = _api(f"/api/jobs/daily{query}", method="POST"), None
    if result is None:  # no service running: do it in-process
        _setup_logging(to_file=True)
        from app.jobs import run_daily
        services = _services()
        result = run_daily(services, force=args.force, send=not args.no_email)
    preview = result.pop("report", None)   # --no-email over an unprocessed session
    _print(result)
    if args.show:
        stop, state = _no_orders_yet(result), None
        if stop is None and preview is None:
            from app.state import load_state
            state = load_state()
            if result.get("status") != "processed":
                # it stopped before it got to what holds orders back (in
                # back-off, say, or on a missing close): as it stands now
                stop = _no_orders_yet(_standing(state, services)["held_back"] or {})
        if stop:   # not the latest signal's orders: you may have traded them already
            print("\n" + stop)
            return
        from app.signals import SignalReport, render_text
        report = preview or state.get("last_report")
        if report:
            print("\n" + render_text(SignalReport(**report)))


def _no_orders_yet(result: dict) -> str | None:
    """What a run (or a preview) that sends no orders yet is waiting for."""
    if result.get("status") == "awaiting_reconciliation":
        from app.jobs import on_hold
        text = on_hold(result["alerts"])
        return f"{text[:1].upper()}{text[1:]}."
    if result.get("status") == "awaiting_fills":
        return (f"No orders yet: auto-record settles the {result['alert_session']} alert's "
                f"fills first ({result['waiting']}).")
    if result.get("status") == "would_hold":     # a preview: no hold is placed yet
        return (f"No new orders: auto-record can't book the {result['alert_session']} alert's "
                f"trades ({result['reason']}), so the scheduled run will hold new orders "
                "until you settle them (Execution page).")
    return None


def _standing(state: dict, services=None) -> dict:
    """jobs.standing — what a run would find now, not what the last one left
    (a hold you settled is gone, with its queued email; a batch the last run
    left waiting is decided again; an error saying the decision waits for
    auto-record is moot once nothing waits for it): the running service's
    view, or worked out here (through ``services``, when the job ran
    in-process)."""
    status = _api("/api/alerts/status", timeout=10) if services is None else None
    if status is None:
        from app.jobs import standing
        return standing(services or _services(), state)
    return {"holds": (status.get("needs_reconciliation") or {}).get("holds") or [],
            "pending_email": state.get("pending_email") if status.get("pending_email") else None,
            "queued_email": status.get("queued_email"),
            "held_back": status.get("held_back"), "last_error": status.get("last_error"),
            "auto_record_log": status.get("auto_record_log") or []}


def cmd_refit(_args) -> None:
    result = _api("/api/jobs/refit", method="POST", timeout=3600)
    if result is None:
        _setup_logging(to_file=True)
        from app.jobs import run_weekly_refit
        result = run_weekly_refit(_services(), force=True)
    _print(result)


# a trade alert in the retry queue the next run drops unsent, as the page says it
_DROPPED = {"withdrawn": "withdrawn unsent: trades were recorded since it was computed",
            # ...one older code queued without noting when its orders were computed
            "withdrawn_since_close": "withdrawn unsent: trades were recorded after its "
                                     "session closed, and the earlier version of this app "
                                     "that queued it didn't note when its orders were "
                                     "computed",
            "unfunded": "withdrawn unsent: its buys need more than the cash, less what's "
                        "owed, plus its sells",
            "expired": "expired unsent: its orders expired before it could go out"}


def cmd_status(_args) -> None:
    from app import notify
    from app.jobs import WITHDRAWN
    from app.state import load_state

    state = load_state()
    svc = service_status() if platform.system() == "Darwin" else None
    up = _server_up()
    print(f"dashboard        {URL} ({'running' if up else 'not running'})")
    if svc is not None:
        print(f"login service    {svc}")
    email = notify.config_summary()
    print("email alerts     " + (f"on -> {', '.join(email['recipients'])}" if email["configured"]
                                 else "not configured (run `pfm email setup`)"))
    print(f"last processed   {state.get('last_processed_session', '—')}")
    last_email = state.get("last_email")
    print("last email       " + (f"{last_email['at']}  {last_email['subject']}"
                                 if last_email else "—"))
    # what you can end between runs, as it stands now — worked out only when
    # the state has any of it (holds, a wait for auto-record, orders waiting
    # to be emailed: recorded since, or their buys no longer funded, they're
    # withdrawn; past their deadline, expired — a trade alert, whether or not
    # older code gave it its fills, as jobs._priority tells): with no service
    # to ask, that reads the ledger and, for a batch auto-record waits on, the
    # price cache
    now = {"holds": [], "pending_email": state.get("pending_email"),
           "last_error": state.get("last_error")}
    waiting = state.get("pending_email") or {}
    if ((state.get("needs_reconciliation") or {}).get("holds")
            or (state.get("last_error") or {}).get("what") == "auto-record"
            or any(o.get("waiting") for o in state.get("last_auto_records") or [])
            or waiting.get("fills") or waiting.get("kind") in ("rebalance", "urgent")):
        now = _standing(state, None if up else _services())
    queued = state.get("pending_email")
    if now["pending_email"]:
        print(f"pending email    {now['pending_email']['subject']} (retrying)")
    elif queued and (why := _DROPPED.get(now.get("queued_email"))):  # the next run drops it
        print(f"pending email    {queued['subject']} ({why})")
    report = state.get("last_report")
    if report and report.get("market"):
        m = report["market"]
        print(f"market regime    {m['regime']} (P(bear)={m['p_bear']:.0%}) as of {m['as_of']}")
        # its email withdrawn unsent (last before SMTP, first send or retry), as
        # the page says it: once out of the retry queue, nothing else does
        gone = (state.get("last_report_meta") or {}).get("email")
        print(f"latest signal    {report['kind']} for {report['session']}"
              + (f" (its email {_DROPPED[gone]})" if gone in WITHDRAWN else ""))
    if now["holds"]:   # no failure: only you can end it
        from app.jobs import on_hold
        print(f"WAITING FOR YOU  {on_hold([h['alert_session'] for h in now['holds']])}")
    held = now.get("held_back") or {}
    if held.get("status") == "awaiting_fills":     # as the closes stand now, as the page says
        print(f"auto-record      waiting to book the {held['alert_session']} alert's fills: "
              f"{held['waiting']}")
    err = now["last_error"]
    if err and not err.get("waits_for_you"):
        print(f"LAST ERROR       {err['at']} {err['what']}: {err['error']}")


def cmd_email(args) -> None:
    from app import notify

    if args.action == "test":
        cfg = notify.load_email_config()
        if cfg is None:
            sys.exit("Email alerts aren't configured yet: run `pfm email setup`.")
        notify.send_email("[PFM] Test alert",
                          "Email alerts from your portfolio manager are working.", cfg=cfg)
        print(f"Sent a test email to {', '.join(cfg.recipients)}.")
        return
    email_setup()


def email_setup() -> bool:
    from app import notify

    print("Email alerts. Gmail works best: create an App Password at\n"
          "https://myaccount.google.com/apppasswords (needs 2-Step Verification),\n"
          "and use it below instead of your normal password.\n")
    current = notify.read_env_file()

    def ask(prompt: str, default: str = "") -> str:
        suffix = f" [{default}]" if default else ""
        return input(f"{prompt}{suffix}: ").strip() or default

    host = ask("SMTP server", current.get("PFM_SMTP_HOST", "smtp.gmail.com"))
    port = int(ask("SMTP port (587 STARTTLS / 465 SSL)", current.get("PFM_SMTP_PORT", "587")))
    user = ask("SMTP username (your email address)", current.get("PFM_SMTP_USER", ""))
    if not user:
        print("No username given; email alerts not configured.")
        return False
    password = getpass.getpass("App password (hidden): ").replace(" ", "")
    to = ask("Send alerts to", current.get("PFM_EMAIL_TO", user))
    where = notify.save_email_config(host, port, user, password, to)
    print(f"Saved to {notify.ENV_FILE} (password stored in the "
          f"{'macOS Keychain' if where == 'keychain' else 'file, mode 600'}).")
    try:
        notify.send_email("[PFM] Test alert", "Email alerts from your portfolio manager "
                                              "are working.")
        print(f"Test email sent to {to}.")
        if _server_up():
            print("The running service picks this up on its next alert.")
        return True
    except Exception as exc:
        print(f"Test email FAILED: {exc}\nRerun `pfm email setup` to fix the settings.")
        return False


def cmd_build(_args) -> None:
    build_frontend(required=True)


def build_frontend(required: bool = False) -> bool:
    npm = shutil.which("npm")
    frontend = PROJECT_ROOT / "frontend"
    if npm is None:
        msg = ("Node.js/npm not found — install it (e.g. `brew install node`) "
               "to build the dashboard.")
        if required:
            sys.exit(msg)
        print(msg)
        return False
    # `npm ci` installs exactly what package-lock.json pins and never rewrites it
    install = ["ci"] if (frontend / "package-lock.json").exists() else ["install"]
    print(f"Building the dashboard (npm {install[0]} && npm run build)…")
    subprocess.run([npm, *install, "--no-audit", "--no-fund"], cwd=frontend, check=True)
    subprocess.run([npm, "run", "build"], cwd=frontend, check=True)
    print(f"Built {frontend / 'dist'}")
    return True


# ------------------------------------------------------------ launchd (macOS)


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def launchd_plist(python: str | None = None, root: Path | None = None) -> dict:
    """The LaunchAgent definition: start at login, restart if it dies."""
    python = python or sys.executable
    root = root or PROJECT_ROOT
    logs = root / "data" / "logs"
    path = os.pathsep.join([str(Path(python).parent), "/opt/homebrew/bin", "/usr/local/bin",
                            "/usr/bin", "/bin", "/usr/sbin", "/sbin"])
    return {
        "Label": LABEL,
        "ProgramArguments": [python, "-m", "app.cli", "serve"],
        "WorkingDirectory": str(root),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "EnvironmentVariables": {"PATH": path, "PYTHONUNBUFFERED": "1", "PFM_SCHEDULER": "1"},
        "StandardOutPath": str(logs / "service.log"),
        "StandardErrorPath": str(logs / "service.log"),
    }


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def protected_location_warning(root: Path | None = None) -> str | None:
    root = (root or PROJECT_ROOT).resolve()
    home = Path.home().resolve()
    for sub in PROTECTED_DIRS:
        if root.is_relative_to(home / sub):
            return (f"This checkout is under ~/{sub}, which macOS privacy protection may hide "
                    "from background services. If the service log shows 'Operation not "
                    "permitted', approve the prompt for Python, or move the repo (e.g. to "
                    "~/code) and rerun `pfm service install`.")
    return None


def service_install() -> None:
    if platform.system() != "Darwin":
        sys.exit("The login service uses macOS launchd. On other systems run `pfm serve` "
                 "under your init system (e.g. a systemd user unit).")
    (DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)
    path = plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _launchctl("bootout", f"{_domain()}/{LABEL}")  # fine if it wasn't loaded
    with open(path, "wb") as handle:
        plistlib.dump(launchd_plist(), handle)
    result = _launchctl("bootstrap", _domain(), str(path))
    if result.returncode != 0:  # older macOS
        result = _launchctl("load", "-w", str(path))
    if result.returncode != 0:
        sys.exit(f"launchctl failed: {result.stderr.strip()}")
    warning = protected_location_warning()
    if warning:
        print("WARNING: " + warning)
    print("Login service installed; waiting for the dashboard to come up…")
    for _ in range(60):
        if _server_up():
            print(f"Running: {URL}  (starts automatically at login)")
            return
        time.sleep(1)
    log = LOG_DIR / "service.log"
    tail = log.read_text(errors="replace")[-4000:] if log.exists() else ""
    if "Operation not permitted" in tail:
        print("The service was blocked by macOS privacy protection (it can't read this "
              "folder in the background). Fix: move the repo out of ~/Documents, ~/Desktop "
              "or ~/Downloads (e.g. `mv` it to ~/code), recreate the venv with "
              "./scripts/install.sh, or grant Full Disk Access to "
              f"{Path(sys.executable).resolve()} in System Settings → Privacy & Security.")
    else:
        print(f"The service didn't answer yet; check `pfm service logs` ({LOG_DIR}).")


def service_uninstall() -> None:
    _launchctl("bootout", f"{_domain()}/{LABEL}")
    if plist_path().exists():
        plist_path().unlink()
    print("Login service removed.")


def service_status() -> str:
    if not plist_path().exists():
        return "not installed (run `pfm service install`)"
    out = _launchctl("print", f"{_domain()}/{LABEL}")
    if out.returncode != 0:
        return "installed but not loaded (run `pfm service install`)"
    state = next((ln.split("=", 1)[1].strip() for ln in out.stdout.splitlines()
                  if ln.strip().startswith("state =")), "unknown")
    return f"installed, {state}"


def cmd_service(args) -> None:
    if args.action == "install":
        service_install()
    elif args.action == "uninstall":
        service_uninstall()
    elif args.action == "restart":
        out = _launchctl("kickstart", "-k", f"{_domain()}/{LABEL}")
        print("restarted" if out.returncode == 0 else out.stderr.strip())
    elif args.action == "logs":
        for name in ("pfm.log", "service.log"):
            log = LOG_DIR / name
            if log.exists():
                print(f"==> {log} <==")
                print("".join(log.read_text(errors="replace").splitlines(True)[-40:]))
    else:
        print(service_status() if platform.system() == "Darwin" else
              "login service is macOS-only; use `pfm serve`")


def cmd_app(args) -> None:
    from app import macapp

    if platform.system() != "Darwin":
        sys.exit("The clickable app is macOS-only; elsewhere bookmark " + URL)
    if args.action == "uninstall":
        print("Removed." if macapp.uninstall_app() else "Not installed.")
        return
    dest = macapp.install_app()
    print(f"Created {dest} — open it from Spotlight or Launchpad, or drag it to the Dock. "
          "It starts the app if needed and opens the dashboard.")


def cmd_install(args) -> None:
    """One-time setup. Safe to rerun (e.g. after `git pull`)."""
    from app import notify

    built = build_frontend(required=False)
    if not built and not (PROJECT_ROOT / "frontend" / "dist").exists():
        print("Continuing without the dashboard build; API and alerts still work.")
    if not args.skip_email and not notify.configured():
        if input("Set up email alerts now? [Y/n] ").strip().lower() in ("", "y", "yes"):
            email_setup()
    if platform.system() == "Darwin" and not args.no_service:
        service_install()
        from app import macapp
        dest = macapp.install_app()
        print(f"App icon: {dest} — drag it to the Dock to open the dashboard in one click.")
        webbrowser.open(URL)
    else:
        print(f"Start the app with `pfm serve`, then open {URL}.")
    print("\nNext: in the dashboard, Portfolio -> 'Sync with brokerage…' — enter the shares "
          "and cash your Robinhood app shows, so alert trade sizes match your account.")


# --------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pfm", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run dashboard + API + scheduler")
    p.add_argument("--host", default=HOST)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--no-scheduler", action="store_true", help="no jobs, no alerts")
    p.add_argument("--access-log", action="store_true")
    p.set_defaults(func=cmd_serve)

    sub.add_parser("open", help="open the dashboard").set_defaults(func=cmd_open)
    sub.add_parser("status", help="show health and the latest signal").set_defaults(
        func=cmd_status)

    p = sub.add_parser("daily", help="run the after-close update now")
    p.add_argument("--force", action="store_true", help="reprocess even if up to date")
    p.add_argument("--no-email", action="store_true",
                   help="preview: send nothing; a new session stays for the scheduled job")
    p.add_argument("--show", action="store_true", help="print the latest report")
    p.set_defaults(func=cmd_daily)

    sub.add_parser("refit", help="refit every model vintage from scratch (after a data "
                   "correction or a model-code change)").set_defaults(func=cmd_refit)

    p = sub.add_parser("email", help="configure or test email alerts")
    p.add_argument("action", choices=["setup", "test"])
    p.set_defaults(func=cmd_email)

    p = sub.add_parser("service", help="macOS login service (launchd)")
    p.add_argument("action", choices=["install", "uninstall", "status", "restart", "logs"])
    p.set_defaults(func=cmd_service)

    p = sub.add_parser("app", help="clickable macOS app in ~/Applications")
    p.add_argument("action", choices=["install", "uninstall"])
    p.set_defaults(func=cmd_app)

    sub.add_parser("build", help="build the React dashboard").set_defaults(func=cmd_build)

    p = sub.add_parser("install", help="one-time setup (build, email, login service)")
    p.add_argument("--skip-email", action="store_true")
    p.add_argument("--no-service", action="store_true")
    p.set_defaults(func=cmd_install)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
