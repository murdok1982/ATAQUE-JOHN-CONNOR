#!/usr/bin/env bash
# Local security audit.
#
# Default mode is strictly offline:
#   * bandit static analysis over src/
#   * secret scan over tracked source and configuration files
#   * forbidden-dependency check (offline-unavailable / banned packages)
#   * pickle / unsafe-deserialization scan
#
# pip-audit has no offline mode: it queries the advisory service for every package.
# Pass --online to enable it explicitly; the result must be triaged by @redteam-auditor.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${JC_PY:-$ROOT/scripts/py}"
ONLINE=0
[ "${1:-}" = "--online" ] && ONLINE=1

echo "[audit] bandit (SAST, high+ severity threshold)"
"$PY" -m bandit -q -r src -lll -iii

echo "[audit] secret scan"
if grep -RInE "(api[_-]?key|secret|access[_-]?token|password)[[:space:]]*[:=][[:space:]]*['\"][^'\"]{8,}['\"]" \
  --exclude-dir=.git --exclude-dir=.venv --exclude-dir=assets --exclude-dir=tests \
  --exclude="*.lock" --exclude="*.md" --exclude="*.example" .; then
  echo "[audit] ERROR: potential secret material found" >&2
  exit 1
fi
echo "[audit] no secret material detected"

echo "[audit] forbidden dependency scan"
if grep -RInE '"(scikit-learn|matplotlib|plotly|umap-learn|pandas)[<>=]' pyproject.toml requirements*.lock; then
  echo "[audit] ERROR: forbidden dependency present" >&2
  exit 1
fi
echo "[audit] dependency envelope clean"

echo "[audit] unsafe deserialization scan"
if grep -RInE "(^|[^a-zA-Z_])(pickle\\.load|pickle\\.loads|torch\\.load)" src; then
  echo "[audit] ERROR: unsafe deserialization call in src/" >&2
  exit 1
fi
echo "[audit] no unsafe deserialization calls"

if [ "$ONLINE" -eq 1 ]; then
  echo "[audit] pip-audit (ONLINE: requires advisory service access)"
  "$PY" -m pip_audit --local
else
  echo "[audit] pip-audit skipped (no offline mode; run with --online and triage findings)"
fi

echo "[audit] offline audit complete"
