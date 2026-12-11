#!/usr/bin/env bash
# Offline bootstrap for ATAQUE JOHN CONNOR.
#
# Why the virtual environment lives outside the repository:
# this checkout sits on an exFAT volume, which does not support symbolic links. CPython's venv and
# uv's default linking strategy require symlinks, so the environment is created on a POSIX
# filesystem and referenced through JC_VENV. All packages still come exclusively from the local uv
# cache (`--offline`), and the project itself is installed in editable mode.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

JC_VENV="${JC_VENV:-$HOME/.venvs/john-connor}"
export JC_VENV

command -v uv >/dev/null || { echo "[jc] ERROR: uv is required (offline package manager)"; exit 1; }

if [ ! -x "$JC_VENV/bin/python" ]; then
  echo "[jc] creating Python 3.12 virtual environment at $JC_VENV (offline)"
  mkdir -p "$(dirname "$JC_VENV")"
  uv venv --python 3.12 --offline "$JC_VENV"
else
  echo "[jc] reusing existing virtual environment at $JC_VENV"
fi

echo "[jc] syncing hash-pinned dependencies from the local cache (offline)"
uv pip sync --offline --link-mode copy --python "$JC_VENV/bin/python" requirements-dev.lock

echo "[jc] installing project in editable mode (offline, no build isolation)"
uv pip install --offline --link-mode copy --python "$JC_VENV/bin/python" \
  --no-build-isolation --no-deps -e .

echo "[jc] verifying interpretable runtime"
"$JC_VENV/bin/python" - <<'PY'
import sys

import numpy
import pydantic
import scipy
import torch
import transformers

import john_connor

print(f"[jc] python={sys.version.split()[0]}")
print(f"[jc] john_connor={john_connor.__version__}")
print(f"[jc] torch={torch.__version__} cuda={torch.cuda.is_available()}")
print(f"[jc] transformers={transformers.__version__}")
print(f"[jc] numpy={numpy.__version__} scipy={scipy.__version__}")
print(f"[jc] pydantic={pydantic.VERSION}")
PY

echo "[jc] validating factory state"
"$JC_VENV/bin/python" -m pytest -q tests/factory tests/offline

echo "[jc] bootstrap complete (offline). Activate with: source $JC_VENV/bin/activate"
