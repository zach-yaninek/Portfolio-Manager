#!/usr/bin/env bash
# One-time setup: Python env + dependencies, then `pfm install`
# (dashboard build, email alerts, macOS login service). Safe to rerun,
# e.g. after `git pull`.
#
#   ./scripts/install.sh                 # everything
#   ./scripts/install.sh --skip-email    # set up alerts later with `pfm email setup`
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  for candidate in python3.12 python3.13 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then PYTHON="$candidate"; break; fi
  done
fi
[[ -n "$PYTHON" ]] || { echo "Python 3.11+ not found (try: brew install python@3.12)"; exit 1; }

if [[ ! -x .venv/bin/python ]]; then
  echo "Creating .venv with $PYTHON"
  "$PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install --quiet --upgrade pip
echo "Installing dependencies (first run takes a few minutes)…"
.venv/bin/python -m pip install --quiet -e ".[app]"

if [[ ! -f data/models/market_cjm.joblib ]]; then
  echo "No fitted models yet — fitting with the frozen defaults (a few minutes)…"
  .venv/bin/python scripts/fit_models.py
fi

exec .venv/bin/pfm install "$@"
