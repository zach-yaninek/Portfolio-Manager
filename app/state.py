"""Persistent job state (data/state.json) and an inter-process job lock.

The daily job can be started by the in-process scheduler, by the wake-from-
sleep catch-up, or by hand (`pfm daily`). State makes every path idempotent —
a session is processed and alerted at most once — and the lock stops two
processes (say the background service and a terminal run) from racing.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from core.config import DATA_DIR

STATE_PATH = DATA_DIR / "state.json"
LOCK_PATH = DATA_DIR / ".jobs.lock"
_thread_lock = threading.RLock()

try:  # POSIX (macOS/Linux); the app targets a single-user Mac
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback: in-process lock only
    fcntl = None


def load_state(path: Path | None = None) -> dict:
    path = path or STATE_PATH
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state: dict, path: Path | None = None) -> None:
    """Atomic write: a crash mid-write can't leave truncated JSON behind."""
    path = path or STATE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True, default=str))
    os.replace(tmp, path)


@contextmanager
def job_lock(path: Path | None = None) -> Iterator[None]:
    """Serialize job runs across threads and processes (blocking)."""
    path = path or LOCK_PATH
    with _thread_lock:
        if fcntl is None:
            yield
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
