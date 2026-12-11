"""Stable machine-readable protocol rejection and decision codes.

These strings cross the protocol boundary: they appear in ``jclp_messages.rejection_code``,
``security_events.category``, API problem documents and audit entries. A code is therefore a public
contract - existing values are never renamed, and a new failure mode adds a member instead of
overloading an old one.

The enum **member names** are the names the defense layer uses in Python, while the **values** are
the wire spellings fixed by ``SPEC.md`` and ``SECURITY_MODEL.md`` (for example
``NONCE_REPLAY = "REPLAY_DETECTED"`` and ``VERSION_UNSUPPORTED =
"UNSUPPORTED_PROTOCOL_VERSION"``). Keeping the two aligned but distinct lets the specification keep
its documented codes without scattering magic strings through the codebase.

HTTP status mapping
-------------------
``rejection_http_status`` is the single source of truth for the status an API boundary returns for a
rejection. It uses only the statuses assigned by the edge-case matrix in ``SPEC.md`` section 5:
``400`` for a malformed path/reference, ``401`` for a missing signature credential, ``403`` for a
signature, policy or trust refusal, ``409`` for a replay/expired/mismatch conflict, ``413`` for a
declared-size overflow, ``422`` for a schema/version error, and ``429`` remains reserved for the
rate-limit middleware (no protocol rejection currently maps to it).
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from john_connor.core.errors import ValidationFailure

__all__ = [
    "REJECTION_HTTP_STATUS",
    "DecisionCode",
    "RejectionCode",
    "rejection_http_status",
]


class RejectionCode(StrEnum):
    """The closed catalogue of stable protocol rejection codes."""

    VERSION_UNSUPPORTED = "UNSUPPORTED_PROTOCOL_VERSION"
    SCHEMA_INVALID = "SCHEMA_INVALID"
    SIZE_LIMIT = "SIZE_LIMIT"
    DTYPE_UNSUPPORTED = "DTYPE_UNSUPPORTED"
    SHAPE_INVALID = "SHAPE_INVALID"
    SIGNATURE_MISSING = "SIGNATURE_MISSING"
    SIGNATURE_INVALID = "SIGNATURE_INVALID"
    DIGEST_MISMATCH = "DIGEST_MISMATCH"
    NONCE_REPLAY = "REPLAY_DETECTED"
    TIMESTAMP_SKEW = "TIMESTAMP_SKEW"
    EXPIRED = "EXPIRED_ENVELOPE"
    CONTEXT_UNKNOWN = "CONTEXT_UNKNOWN"
    MODEL_UNKNOWN = "MODEL_UNKNOWN"
    MODEL_INCOMPATIBLE = "MODEL_INCOMPATIBLE"
    ADAPTER_UNKNOWN = "ADAPTER_UNKNOWN"
    ANOMALY_HIGH = "ANOMALY_HIGH"
    POLICY_DENY = "POLICY_DENY"
    TRUST_QUARANTINED = "SUBJECT_QUARANTINED"
    AUTHORITY_MISSING = "AUTHORITY_MISSING"


class DecisionCode(StrEnum):
    """The three effects a defense decision may declare (deny by default)."""

    ALLOW = "ALLOW"
    DENY = "DENY"
    REVIEW = "REVIEW"


#: ONE rejection code -> ONE HTTP status. Frozen so no caller can rewrite the boundary contract.
REJECTION_HTTP_STATUS: Final[Mapping[RejectionCode, int]] = MappingProxyType(
    {
        RejectionCode.VERSION_UNSUPPORTED: 422,
        RejectionCode.SCHEMA_INVALID: 422,
        RejectionCode.SIZE_LIMIT: 413,
        RejectionCode.DTYPE_UNSUPPORTED: 422,
        RejectionCode.SHAPE_INVALID: 422,
        RejectionCode.SIGNATURE_MISSING: 401,
        RejectionCode.SIGNATURE_INVALID: 403,
        RejectionCode.DIGEST_MISMATCH: 422,
        RejectionCode.NONCE_REPLAY: 409,
        RejectionCode.TIMESTAMP_SKEW: 409,
        RejectionCode.EXPIRED: 409,
        RejectionCode.CONTEXT_UNKNOWN: 409,
        RejectionCode.MODEL_UNKNOWN: 422,
        RejectionCode.MODEL_INCOMPATIBLE: 409,
        RejectionCode.ADAPTER_UNKNOWN: 409,
        RejectionCode.ANOMALY_HIGH: 403,
        RejectionCode.POLICY_DENY: 403,
        RejectionCode.TRUST_QUARANTINED: 403,
        RejectionCode.AUTHORITY_MISSING: 403,
    }
)


def rejection_http_status(code: RejectionCode | str) -> int:
    """Return the HTTP status assigned to a rejection code.

    Args:
        code: A :class:`RejectionCode` member or its wire string.

    Returns:
        The HTTP status from :data:`REJECTION_HTTP_STATUS`.

    Raises:
        ValidationFailure: When ``code`` is not a known rejection code.
    """
    if isinstance(code, RejectionCode):
        resolved = code
    elif isinstance(code, str):
        try:
            resolved = RejectionCode(code)
        except ValueError as exc:
            raise ValidationFailure(
                "unknown rejection code",
                {"field": "code", "allowed": [member.value for member in RejectionCode]},
            ) from exc
    else:
        raise ValidationFailure(
            "rejection code must be a RejectionCode or a string",
            {"field": "code", "value_type": type(code).__name__},
        )
    return REJECTION_HTTP_STATUS[resolved]
