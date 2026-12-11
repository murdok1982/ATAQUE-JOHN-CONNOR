"""Domain primitives shared by every John Connor layer.

This package has no I/O and no optional dependencies: typed errors, a result container, an
injectable UTC clock, UUIDv7 identifiers and deterministic hashing. The names below are the
public surface of the package; importing it performs no side effects.
"""

from __future__ import annotations

from john_connor.core.clock import Clock, FixedClock, SystemClock
from john_connor.core.errors import (
    SEVERITIES,
    ArtifactRejected,
    CompatibilityError,
    ConfigurationError,
    ConflictError,
    IntegrityError,
    JCError,
    NotFoundError,
    PolicyDenied,
    ProtocolError,
    ResourceLimitError,
    SecurityViolation,
    Severity,
    ValidationFailure,
    error_class_for,
    error_from_code,
    is_jc_error,
    known_error_codes,
)
from john_connor.core.hashing import (
    DEFAULT_CHUNK_SIZE,
    canonical_digest,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    sha256_stream,
    sha256_text,
    verify_digest,
)
from john_connor.core.ids import (
    EXPERIMENT_ID_PREFIX,
    MESSAGE_ID_PREFIX,
    SUPPORTED_ID_PREFIXES,
    new_experiment_id,
    new_message_id,
    parse_prefixed_id,
    uuid7,
)
from john_connor.core.result import Result

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "EXPERIMENT_ID_PREFIX",
    "MESSAGE_ID_PREFIX",
    "SEVERITIES",
    "SUPPORTED_ID_PREFIXES",
    "ArtifactRejected",
    "Clock",
    "CompatibilityError",
    "ConfigurationError",
    "ConflictError",
    "FixedClock",
    "IntegrityError",
    "JCError",
    "NotFoundError",
    "PolicyDenied",
    "ProtocolError",
    "ResourceLimitError",
    "Result",
    "SecurityViolation",
    "Severity",
    "SystemClock",
    "ValidationFailure",
    "canonical_digest",
    "canonical_json_bytes",
    "error_class_for",
    "error_from_code",
    "is_jc_error",
    "known_error_codes",
    "new_experiment_id",
    "new_message_id",
    "parse_prefixed_id",
    "sha256_bytes",
    "sha256_file",
    "sha256_stream",
    "sha256_text",
    "uuid7",
    "verify_digest",
]
