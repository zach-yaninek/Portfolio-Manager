"""Email config resolution and SMTP delivery — no network: smtplib is faked."""

import smtplib
import stat

import pytest
from fakes import smtp_classes

import app.notify as notify


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    for key in ("PFM_SMTP_HOST", "PFM_SMTP_PORT", "PFM_SMTP_USER", "PFM_SMTP_PASSWORD",
                "PFM_EMAIL_TO", "PFM_EMAIL_FROM"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(notify, "ENV_FILE", tmp_path / "notify.env")
    monkeypatch.setattr(notify, "keychain_get", lambda account: None)
    monkeypatch.setattr(notify, "keychain_set", lambda account, pw: False)


class FakeSMTP:
    instances: list = []

    def __init__(self, host, port, timeout=None, context=None):
        self.host, self.port, self.sent, self.tls, self.login_args = host, port, [], False, None
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def ehlo(self):
        pass

    def has_extn(self, name):
        return name == "starttls"

    def starttls(self, context=None):
        self.tls = True

    def login(self, user, password):
        self.login_args = (user, password)

    def send_message(self, msg):
        self.sent.append(msg)

    def quit(self):
        pass

    def close(self):
        pass


def test_unconfigured_returns_none():
    assert notify.load_email_config() is None
    assert notify.config_summary() == {"configured": False}
    with pytest.raises(RuntimeError, match="not configured"):
        notify.send_email("s", "t")


def test_save_then_load_roundtrip_file_password(tmp_path):
    where = notify.save_email_config("smtp.example.com", 587, "me@example.com", "s3cret",
                                     "a@example.com, b@example.com")
    assert where == "file"
    mode = stat.S_IMODE(notify.ENV_FILE.stat().st_mode)
    assert mode == 0o600
    cfg = notify.load_email_config()
    assert cfg.recipients == ("a@example.com", "b@example.com")
    assert cfg.password == "s3cret" and cfg.sender == "me@example.com"
    assert "s3cret" not in repr(cfg) and "password" not in cfg.describe()


def test_keychain_password_preferred_and_kept_off_disk(monkeypatch):
    store = {}
    def fake_set(account, password):
        store[account] = password
        return True

    monkeypatch.setattr(notify, "keychain_set", fake_set)
    monkeypatch.setattr(notify, "keychain_get", lambda a: store.get(a))
    where = notify.save_email_config("smtp.example.com", 465, "me@example.com", "s3cret",
                                     "me@example.com")
    assert where == "keychain"
    text = notify.ENV_FILE.read_text()
    assert "PFM_SMTP_PASSWORD" not in text and "s3cret" not in text
    assert notify.load_email_config().password == "s3cret"


def test_env_vars_override_file(monkeypatch):
    notify.save_email_config("smtp.file.com", 587, "me@example.com", "pw", "me@example.com")
    monkeypatch.setenv("PFM_SMTP_HOST", "smtp.env.com")
    assert notify.load_email_config().host == "smtp.env.com"


@pytest.mark.parametrize("port, cls_name", [(587, "SMTP"), (465, "SMTP_SSL")])
def test_send_uses_starttls_or_ssl(monkeypatch, port, cls_name):
    FakeSMTP.instances.clear()
    monkeypatch.setattr(notify.smtplib, cls_name, FakeSMTP)
    notify.save_email_config("smtp.example.com", port, "me@example.com", "pw", "to@example.com")
    notify.send_email("Subject", "plain body", "<p>html body</p>")
    smtp = FakeSMTP.instances[-1]
    assert smtp.login_args == ("me@example.com", "pw")
    assert smtp.tls == (port == 587)
    msg = smtp.sent[0]
    assert msg["Subject"] == "Subject" and msg["To"] == "to@example.com"
    assert msg.is_multipart()  # text + html alternatives
    bodies = [part.get_content() for part in msg.iter_parts()]
    assert "plain body" in bodies[0] and "html body" in bodies[1]


def test_refuses_to_authenticate_without_starttls(monkeypatch):
    """Review P2: credentials and orders must never go over a plaintext link."""
    class NoTLS(FakeSMTP):
        def has_extn(self, name):
            return False

    FakeSMTP.instances.clear()
    monkeypatch.setattr(notify.smtplib, "SMTP", NoTLS)
    notify.save_email_config("smtp.example.com", 587, "me@example.com", "pw", "to@example.com")
    with pytest.raises(RuntimeError, match="STARTTLS"):
        notify.send_email("Subject", "orders")
    smtp = FakeSMTP.instances[-1]
    assert smtp.login_args is None and smtp.sent == []


class _Stop(Exception):
    """What a last check raises: the alert's window passed, or it's withdrawn."""


def _real_session(monkeypatch, port, quit_reply, log):
    smtp, smtp_ssl = smtp_classes(log, quit_reply=quit_reply)
    monkeypatch.setattr(notify.smtplib, "SMTP", smtp)
    monkeypatch.setattr(notify.smtplib, "SMTP_SSL", smtp_ssl)
    return notify.EmailConfig(host="smtp.example.invalid", port=port, user="me@example.invalid",
                              password="pw", recipients=("me@example.invalid",),
                              sender="me@example.invalid")


_QUIT_REPLIES = pytest.mark.parametrize(
    "quit_reply", [(221, b"2.0.0 Bye"), (421, b"4.4.2 timeout exceeded"),
                   smtplib.SMTPServerDisconnected("Connection unexpectedly closed")],
    ids=["QUIT answered 221", "QUIT answered 421", "the connection dropped"])


@_QUIT_REPLIES
@pytest.mark.parametrize("port", [587, 465], ids=["STARTTLS", "TLS"])
def test_a_stop_in_the_session_is_what_send_email_raises_whatever_quit_gets(
        monkeypatch, port, quit_reply):
    """Check of 1e1362b (D46-1): the last check runs in the SMTP session,
    after the login — the session smtplib's `with` ended, sending QUIT, and
    raising when that wasn't answered 221. A server that timed the session
    out while the Mac slept through the login (when the last check stops an
    alert whose window passed) answers QUIT 421: that error replaced the
    stop, and the run took it for a failed send — queued, its decision
    standing. What the server answers QUIT changes nothing: the stop is
    what send_email raises, the message unsent, the session closed."""
    log = []
    cfg = _real_session(monkeypatch, port, quit_reply, log)

    def stop():
        log.append("last check")
        raise _Stop("its window passed")
    with pytest.raises(_Stop):
        notify.send_email("Subject", "orders", cfg=cfg, last_check=stop)
    assert "DATA" not in log
    assert log[log.index("LOGIN") + 1] == "last check"
    assert log[-1] == "close" and log.count("close") == 1


@_QUIT_REPLIES
@pytest.mark.parametrize("port", [587, 465], ids=["STARTTLS", "TLS"])
def test_a_message_the_server_took_is_sent_whatever_quit_gets(monkeypatch, port, quit_reply):
    """...(D46-1): and a message the server took (its 250 to the data) is
    sent: QUIT answered otherwise than 221 failed it — the run queued it,
    and its retry emailed it again."""
    log = []
    cfg = _real_session(monkeypatch, port, quit_reply, log)
    notify.send_email("Subject", "orders", cfg=cfg, last_check=lambda: log.append("last check"))
    assert log[log.index("LOGIN"):log.index("DATA") + 1] == ["LOGIN", "last check", "DATA"]
    assert log[-1] == "close" and log.count("close") == 1
