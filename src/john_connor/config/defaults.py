"""Locked runtime constants.

Everything in this module is an architectural limit taken from ``ARCHITECTURE.md §6.1`` and
``SPEC.md §6.1``, not an operator preference: the values are hard-coded, never read from the
environment, and a settings override may only lower a ceiling, never raise it. Editing a constant
here is an ADR-level decision because the threat model, the API limits and the reproducibility
manifests all quote these numbers.

The module performs no I/O and reads no environment variables, so importing it is side-effect free
and deterministic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------

DEFAULT_API_HOST: Final[str] = "127.0.0.1"
DEFAULT_API_PORT: Final[int] = 8765
API_PORT_MIN: Final[int] = 1
API_PORT_MAX: Final[int] = 65_535

#: Hosts that resolve to the local machine. Binding anywhere else is refused unless the operator
#: explicitly opts in with ``allow_non_loopback``.
LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "::1", "localhost"})

# ---------------------------------------------------------------------------
# Resource ceilings (ARCHITECTURE.md §6.1)
# ---------------------------------------------------------------------------

MAX_TENSOR_BYTES: Final[int] = 64 * 1024 * 1024  # 64 MiB, ~2M float32 elements
MAX_SEQUENCE_LENGTH: Final[int] = 512
MAX_BATCH_SIZE: Final[int] = 8
MAX_ARTIFACT_BYTES: Final[int] = 512 * 1024 * 1024  # 512 MiB per artifact file
RATE_LIMIT_PER_MINUTE: Final[int] = 120

#: Hard upper bounds a settings override can never exceed.
MAX_SEQUENCE_LENGTH_LIMIT: Final[int] = 4_096
MAX_BATCH_SIZE_LIMIT: Final[int] = 64
MAX_RATE_LIMIT_PER_MINUTE: Final[int] = 6_000
MAX_SQLITE_TIMEOUT_SECONDS: Final[float] = 60.0
MAX_TORCH_THREADS: Final[int] = 8

# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

DEFAULT_SQLITE_TIMEOUT: Final[float] = 5.0
DB_FILE_NAME: Final[str] = "jc.db"
KEY_DIR_NAME: Final[str] = "keys"
SCHEMA_VERSION: Final[int] = 1

# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------

#: Application directory name below ``$XDG_DATA_HOME`` / ``~/.local/share``.
APP_DIR_NAME: Final[str] = "john-connor"
ARTIFACT_DIR_NAME: Final[str] = "artifacts"

#: Repository-relative location of the reference configuration file.
CONFIG_DIR_NAME: Final[str] = "config"
CONFIG_FILE_NAME: Final[str] = "jc.toml"

#: Documented local checkpoint root (read-only, external, never downloaded).
DEFAULT_MODEL_ROOT: Final[Path] = Path(
    "/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints"
)

# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------

DEFAULT_TORCH_THREADS: Final[int] = 4
DEFAULT_LOG_LEVEL: Final[str] = "INFO"
