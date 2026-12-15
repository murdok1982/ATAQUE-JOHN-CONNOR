#!/usr/bin/env bash
# Full local verification gate. Every command must succeed for a milestone to be considered done.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

JC_VENV="${JC_VENV:-$HOME/.venvs/john-connor}"
PY="$JC_VENV/bin/python"

if [ ! -x "$PY" ]; then
  echo "[jc] ERROR: environment missing at $JC_VENV. Run ./scripts/bootstrap_offline.sh" >&2
  exit 1
fi

echo "[jc] ruff check"
"$PY" -m ruff check .

echo "[jc] ruff format check"
"$PY" -m ruff format --check .

echo "[jc] mypy (strict)"
"$PY" -m mypy src

echo "[jc] bandit (SAST)"
"$PY" -m bandit -q -c .bandit -r src

echo "[jc] pytest"
"$PY" -m pytest -q

echo "[jc] verification gate passed"
