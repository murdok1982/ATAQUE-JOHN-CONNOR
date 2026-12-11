#!/usr/bin/env bash
# Compatibility entry point. The canonical offline bootstrap lives in bootstrap_offline.sh.
set -euo pipefail
exec "$(dirname "$0")/bootstrap_offline.sh" "$@"
