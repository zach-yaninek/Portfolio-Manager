"""Email delivery for trade alerts (stdlib smtplib — no service account needed).

Configuration comes from environment variables, falling back to
``data/notify.env`` (gitignored, written by ``pfm email setup``):

    PFM_SMTP_HOST=smtp.gmail.com
    PFM_SMTP_PORT=587               # 587 = STARTTLS, 465 = implicit TLS
    PFM_SMTP_USER=you@gmail.com
    PFM_EMAIL_TO=you@example.com    # comma-separated for several
    PFM_EMAIL_FROM=                 # optional, defaults to PFM_SMTP_USER
    PFM_SMTP_PASSWORD=...           # optional if stored in the macOS Keychain

The password is looked up in this order: the PFM_SMTP_PASSWORD environment
variable, the macOS Keychain (service ``pfm-smtp``, account = SMTP user), then
the env file. ``pfm email setup`` stores it in the Keychain when available so
it never sits on disk in plain text. For Gmail, use an App Password
(Google Account -> Security -> 2-Step Verification -> App passwords).
"""

from __future__ import annotations

import os
import shutil
import smtplib
import ssl
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path

from core.config import DATA_DIR

ENV_FILE = DATA_DIR / "notify.env"
KEYCHAIN_SERVICE = "pfm-smtp"


@dataclass(frozen=True)
class EmailConfig:
    host: str
    port: int
    user: str
    password: str = field(repr=False)
    recipients: tuple[str, ...]
    sender: str

    def describe(self) -> dict:
        """Safe-to-display summary (never includes the password)."""
        return {"host": self.host, "port": self.port, "user": self.user,
                "recipients": list(self.recipients), "sender": self.sender}


def read_env_file(path: Path | None = None) -> dict[str, str]:
    path = path or ENV_FILE
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _keychain_available() -> bool:
    return shutil.which("security") is not None


def keychain_get(account: str) -> str | None:
    if not _keychain_available():
        return None
    try:
        out = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account, "-w"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def keychain_set(account: str, password: str) -> bool:
    if not _keychain_available():
        return False
    out = subprocess.run(
        ["security", "add-generic-password", "-U", "-s", KEYCHAIN_SERVICE, "-a", account,
         "-w", password],
        capture_output=True, text=True, timeout=10, check=False,
    )
    return out.returncode == 0


def load_email_config(env_file: Path | None = None) -> EmailConfig | None:
    """Resolved config, or None when alerts aren't set up (not an error)."""
    file_values = read_env_file(env_file)

    def get(key: str) -> str:
        return os.environ.get(key) or file_values.get(key, "")

    host, user, to = get("PFM_SMTP_HOST"), get("PFM_SMTP_USER"), get("PFM_EMAIL_TO")
    if not (host and user and to):
        return None
    password = (os.environ.get("PFM_SMTP_PASSWORD") or keychain_get(user)
                or file_values.get("PFM_SMTP_PASSWORD", ""))
    if not password:
        return None
    recipients = tuple(r.strip() for r in to.split(",") if r.strip())
    return EmailConfig(host=host, port=int(get("PFM_SMTP_PORT") or 587), user=user,
                       password=password, recipients=recipients,
                       sender=get("PFM_EMAIL_FROM") or user)


def save_email_config(host: str, port: int, user: str, password: str, to: str,
                      sender: str = "", env_file: Path | None = None,
                      use_keychain: bool = True) -> str:
    """Write the env file (0600); returns where the password ended up."""
    env_file = env_file or ENV_FILE
    env_file.parent.mkdir(parents=True, exist_ok=True)
    stored_in = "keychain" if use_keychain and keychain_set(user, password) else "file"
    lines = [
        "# Portfolio-manager email alerts (gitignored). Edit or rerun `pfm email setup`.",
        f"PFM_SMTP_HOST={host}",
        f"PFM_SMTP_PORT={port}",
        f"PFM_SMTP_USER={user}",
        f"PFM_EMAIL_TO={to}",
    ]
    if sender:
        lines.append(f"PFM_EMAIL_FROM={sender}")
    if stored_in == "file":
        lines.append(f"PFM_SMTP_PASSWORD={password}")
    env_file.write_text("\n".join(lines) + "\n")
    env_file.chmod(0o600)
    return stored_in


def build_message(cfg: EmailConfig, subject: str, text: str, html: str | None = None
                  ) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg.sender
    msg["To"] = ", ".join(cfg.recipients)
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="portfolio-manager.local")
    msg.set_content(text)
    if html:
        msg.add_alternative(html, subtype="html")
    return msg


@contextmanager
def _session(smtp: smtplib.SMTP) -> Iterator[smtplib.SMTP]:
    """An SMTP session, ended as smtplib's own `with` ends one — QUIT, then
    close — save that what the server answers QUIT changes nothing.
    smtplib's raises when it isn't 221, which would replace what the session
    raised (a last check's stop: a server that timed the session out while
    the Mac slept through the login answers 421) or fail a message the
    server already took (its retry would send it again)."""
    try:
        yield smtp
    finally:
        try:
            smtp.quit()
        except OSError:              # smtplib's errors too: the session is over either way
            pass
        finally:
            smtp.close()


def send_email(subject: str, text: str, html: str | None = None,
               cfg: EmailConfig | None = None, timeout: float = 30.0,
               last_check: Callable[[], None] | None = None) -> None:
    """Send one message; raises RuntimeError if alerts aren't configured.
    ``last_check`` runs in the SMTP session once the server has taken the
    login, right before the message is handed over — after the config load
    (a keychain lookup), the connection and the login: raising, it stops the
    message there, unsent, and is what this raises (_session)."""
    cfg = cfg or load_email_config()
    if cfg is None:
        raise RuntimeError("email alerts are not configured — run `pfm email setup`")
    msg = build_message(cfg, subject, text, html)
    context = ssl.create_default_context()
    if cfg.port == 465:
        with _session(smtplib.SMTP_SSL(cfg.host, cfg.port, timeout=timeout,
                                       context=context)) as smtp:
            smtp.login(cfg.user, cfg.password)
            if last_check is not None:
                last_check()
            smtp.send_message(msg)
        return
    with _session(smtplib.SMTP(cfg.host, cfg.port, timeout=timeout)) as smtp:
        smtp.ehlo()
        # never send the password or portfolio orders over a plaintext link: a
        # server (or a man in the middle) that omits STARTTLS gets nothing
        if not smtp.has_extn("starttls"):
            raise RuntimeError(f"{cfg.host}:{cfg.port} does not offer STARTTLS; refusing "
                               "to send credentials unencrypted (use port 465 for TLS)")
        smtp.starttls(context=context)
        smtp.ehlo()
        smtp.login(cfg.user, cfg.password)
        if last_check is not None:
            last_check()
        smtp.send_message(msg)


def configured() -> bool:
    return load_email_config() is not None


def config_summary() -> dict:
    cfg = load_email_config()
    return {"configured": cfg is not None, **(cfg.describe() if cfg else {})}
