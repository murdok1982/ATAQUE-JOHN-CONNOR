"""Typed repositories over the eleven-table schema (``ARCHITECTURE.md §3``, ``§2.5``).

Every public method is a complete unit of work: reads open a deferred read transaction, writes
open an ``IMMEDIATE`` write transaction, and an exception rolls the whole unit back. Repository
code never holds a connection longer than its own call, because :class:`Database` owns exactly one
engine and one connection per transaction. A caller that needs several writes to commit together
wraps them in :meth:`Repositories.transaction`; repository calls made inside that block join the
outer transaction instead of opening a nested one (SQLite has no nested transactions, and a second
``BEGIN IMMEDIATE`` would deadlock against the outer writer).

Parameterised SQL only
----------------------
Every statement is a module-level literal and every value is a bound parameter
(``sqlalchemy.text()`` plus a parameter mapping). Optional filters use nullable predicates
(``(:status IS NULL OR status = :status)``) rather than string concatenation, so there is no code
path in which caller data reaches the SQL text. Values are validated *before* they are bound: a
column width, enum or digest grammar violation raises a typed :class:`JCError`, never a SQLite
error. ``sqlite3.IntegrityError`` is translated to :class:`~john_connor.core.errors.ConflictError`
(a unique/foreign-key/check violation) and ``SQLITE_BUSY`` to :class:`DatabaseBusyError` with the
stable code ``jc.db.busy``; the repository never retries, because a retry policy belongs to the
caller that knows the request deadline.

Mapping decisions (documented deviations from a pure column projection)
-----------------------------------------------------------------------
* ``models``: the DDL has no column for the architecture details (``num_attention_heads``,
  ``num_key_value_heads``, ``intermediate_size``, ``num_experts``, ``experts_per_tok``,
  ``model_type``) nor for ``file_size_bytes``. Those facts are measurements that must not be
  invented on read, so :meth:`ModelsRepository.add` appends a versioned, compressed *architecture
  context* marker (``#jc-archctx:1:<base64url(zlib(canonical json))>``) to the ``notes`` column and
  :meth:`ModelsRepository.get` decodes it. The human part of ``notes`` is preserved byte-for-byte;
  a row whose projection disagrees with its context is reported as a stored-integrity failure. The
  encoding is an internal storage detail, not a second schema; the column width (2048) still bounds
  the combined text and an overflow is rejected, never truncated.
* ``experiments``: ``tolerance`` has no column, so ``design_json`` stores the deterministic JSON
  envelope ``{"design": {...}, "tolerance": <float>}`` and ``hypothesis_refs`` is the documented
  comma-joined form (``"H1,H3"``).
* ``representations``: ``shape`` and ``stats_json`` are deterministic compact JSON text.
* ``jclp_messages``: the envelope fields with no column (``representation_type``,
  ``semantic_task``, ``context_id``, tensor ``encoding``, ``authorization_scope``,
  ``provenance_chain``, ``metadata``) are preserved in the free-form, sender-declared
  ``latent_stats_json`` column under a versioned key set, so a row rebuilds the exact envelope.
  Like the column's documented contract, that JSON is never trusted for a decision.
* ``artifacts``: ``created_at`` records first registration and is excluded from the idempotency
  comparison; every identity field (``kind``, ``media_type``, ``size_bytes``, ``path``,
  ``producer_run_id``) must match or the re-registration is a conflict.

Hash chains
-----------
``security_events`` rows carry a caller-supplied ``prev_hash``/``entry_hash`` pair.
:func:`compute_event_hash` is the one canonical definition: the SHA-256 of the canonical JSON
object holding ``prev_hash`` plus the ten hashable event fields (no floats, sorted keys). Append
*verifies* the supplied hash and the link to the current tail; it never computes it for the caller.

``audit_chain`` derives its hash inside the write transaction: the sequence number is allocated as
``max(seq) + 1`` under ``BEGIN IMMEDIATE``, ``prev_entry_hash`` is the tail hash (64 zeros for the
genesis entry), and ``entry_hash`` is the SHA-256 of the unit-separator-joined fields
``seq | occurred_at | actor | action | subject | payload_hash | prev_entry_hash``. Inputs may not
contain the unit separator or NUL, which makes the encoding injective.
:meth:`AuditRepository.verify_chain` re-reads every row and recomputes the whole chain; it proves
internal consistency and ordering, **not** authenticity (that requires the signature, which is
verified by the provenance layer).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import zlib
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from pydantic import BaseModel, ValidationError
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.exc import IntegrityError as SqlIntegrityError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.sql import text

from john_connor.core.clock import Clock, SystemClock
from john_connor.core.errors import (
    ConflictError,
    IntegrityError,
    JCError,
    NotFoundError,
    ValidationFailure,
)
from john_connor.core.hashing import canonical_digest, canonical_json_bytes, sha256_text
from john_connor.core.ids import uuid7
from john_connor.experiments.definition import (
    ExperimentDefinition,
    ExperimentStatus,
)
from john_connor.models.entities import (
    ArchitectureSpec,
    ModelRecord,
    ProvenanceStatus,
    require_canonical_uuid,
    require_sha256_hex,
)
from john_connor.protocol.envelope import JCLPEnvelope
from john_connor.representations.entity import RepresentationRecord
from john_connor.storage.artifacts import ArtifactKind, ArtifactRef
from john_connor.storage.db import Database

if TYPE_CHECKING:
    # Imported lazily at runtime: ``john_connor.models`` imports the registry, which imports
    # this module, so a module-level adapters import would close a package-init cycle.
    from john_connor.adapters.entity import AdapterRecord, AdapterStatus

__all__ = [
    "AUDIT_GENESIS_HASH",
    "DATABASE_BUSY_CODE",
    "EVENT_HASH_FIELDS",
    "MESSAGE_STATUS_TRANSITIONS",
    "RUN_STATUS_TRANSITIONS",
    "AdaptersRepository",
    "ArtifactRecord",
    "ArtifactsRepository",
    "AuditEntry",
    "AuditRepository",
    "ChainVerification",
    "DatabaseBusyError",
    "EventSeverity",
    "EventSource",
    "EventsRepository",
    "ExperimentsRepository",
    "MessageRecord",
    "MessageStatus",
    "MessagesRepository",
    "ModelsRepository",
    "PoliciesRepository",
    "PolicyEffect",
    "PolicyRecord",
    "Repositories",
    "RepositoryError",
    "RepresentationsRepository",
    "RunRecord",
    "RunStatus",
    "RunsRepository",
    "SecurityEvent",
    "TrustRecord",
    "TrustRepository",
    "TrustStatus",
    "TrustSubjectKind",
    "compute_event_hash",
    "format_utc_instant",
]

# --------------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------------

#: Genesis ``prev_entry_hash`` for the audit chain: 64 zero characters (``ARCHITECTURE.md §3``).
AUDIT_GENESIS_HASH: Final[str] = "0" * 64

#: Stable error code for a busy/locked database (retryable by the caller, never here).
DATABASE_BUSY_CODE: Final[str] = "jc.db.busy"

#: Fields covered by :func:`compute_event_hash`, in canonical order.
EVENT_HASH_FIELDS: Final[tuple[str, ...]] = (
    "occurred_at",
    "severity",
    "category",
    "source",
    "message_id",
    "policy_id",
    "model_id",
    "actor_role",
    "request_id",
    "detail_json",
)

# Matches the column declarations in ``storage/tables.py``.
_NOTES_MAX_LENGTH: Final[int] = 2048
_ERROR_MAX_LENGTH: Final[int] = 4096
_SUBJECT_MAX_LENGTH: Final[int] = 128
_ACTOR_MAX_LENGTH: Final[int] = 64
_ACTION_MAX_LENGTH: Final[int] = 48
_CATEGORY_MAX_LENGTH: Final[int] = 48
_REJECTION_CODE_MAX_LENGTH: Final[int] = 48
_REASON_MAX_LENGTH: Final[int] = 256
_DETAIL_JSON_MAX_LENGTH: Final[int] = 65_536
_SHAPE_MAX_LENGTH: Final[int] = 32
_HYPOTHESIS_REFS_MAX_LENGTH: Final[int] = 128
_MAX_PAGE_SIZE: Final[int] = 1000
_ASCII_DEL: Final[int] = 127
_PRINTABLE_MIN_CODE_POINT: Final[int] = 32

_MESSAGE_CONTEXT_VERSION: Final[int] = 1
_MESSAGE_CONTEXT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "authorization_scope",
        "context_id",
        "encoding",
        "metadata",
        "provenance_chain",
        "representation_type",
        "semantic_task",
        "version",
    }
)

_ARCH_CONTEXT_PREFIX: Final[str] = "#jc-archctx:1:"
_HASH_SEPARATOR: Final[str] = "\x1f"

_SHA256_HEX: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_SLUG: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_UPPER_CODE: Final[re.Pattern[str]] = re.compile(r"[A-Z][A-Z0-9_]{0,47}")
_ACTOR: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_.:-]{0,63}")
_EXPERIMENT_SLUG: Final[re.Pattern[str]] = re.compile(r"EXP-S[123]-\d{3}")

# --------------------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------------------


class RepositoryError(JCError):
    """The storage layer failed for a reason the caller cannot fix by changing the request."""

    code = "jc.db.failure"
    http_status = 500
    title = "Database Failure"


class DatabaseBusyError(ConflictError):
    """The database was locked beyond ``busy_timeout``.

    The failure is retryable: ``retryable`` is ``True`` and ``code`` is :data:`DATABASE_BUSY_CODE`,
    so a caller that owns a request deadline can retry with backoff. The repository itself never
    retries, because it cannot know when to give up.
    """

    code = DATABASE_BUSY_CODE
    http_status = 409
    title = "Database Busy"

    retryable: Final[bool] = True

    def __init__(self, message: str, details: Mapping[str, Any] | None = None) -> None:
        payload: dict[str, Any] = dict(details or {})
        payload.setdefault("retryable", True)
        super().__init__(message, payload)


# --------------------------------------------------------------------------------------------------
# Enumerations and legal transitions
# --------------------------------------------------------------------------------------------------


class RunStatus(StrEnum):
    """Lifecycle of an experiment run (``runs.status`` CHECK)."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class MessageStatus(StrEnum):
    """Lifecycle of a persisted JCLP message (``jclp_messages.status`` CHECK)."""

    QUEUED = "QUEUED"
    IN_FLIGHT = "IN_FLIGHT"
    DELIVERED = "DELIVERED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class TrustStatus(StrEnum):
    """Trust posture of a subject (``trust_policies.status`` CHECK)."""

    TRUSTED = "trusted"
    PROBATION = "probation"
    QUARANTINED = "quarantined"


class TrustSubjectKind(StrEnum):
    """What a trust row is about (``trust_policies.subject_kind`` CHECK)."""

    SENDER = "sender"
    MODEL = "model"
    ADAPTER = "adapter"


class PolicyEffect(StrEnum):
    """Effect of a policy rule (``policies.effect`` CHECK)."""

    ALLOW = "allow"
    DENY = "deny"


class EventSeverity(StrEnum):
    """Severity of a security event (``security_events.severity`` CHECK)."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class EventSource(StrEnum):
    """Origin subsystem of a security event (``security_events.source`` CHECK)."""

    API = "api"
    PIPELINE = "pipeline"
    LOADER = "loader"
    FORENSICS = "forensics"
    POLICY = "policy"
    TRUST = "trust"


RUN_STATUS_TRANSITIONS: Final[Mapping[RunStatus, frozenset[RunStatus]]] = MappingProxyType(
    {
        RunStatus.QUEUED: frozenset({RunStatus.RUNNING}),
        RunStatus.RUNNING: frozenset({RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}),
        RunStatus.SUCCEEDED: frozenset(),
        RunStatus.FAILED: frozenset(),
        RunStatus.CANCELLED: frozenset(),
    }
)

MESSAGE_STATUS_TRANSITIONS: Final[Mapping[MessageStatus, frozenset[MessageStatus]]] = (
    MappingProxyType(
        {
            MessageStatus.QUEUED: frozenset(
                {MessageStatus.IN_FLIGHT, MessageStatus.REJECTED, MessageStatus.EXPIRED}
            ),
            MessageStatus.IN_FLIGHT: frozenset(
                {MessageStatus.DELIVERED, MessageStatus.REJECTED, MessageStatus.EXPIRED}
            ),
            MessageStatus.DELIVERED: frozenset(),
            MessageStatus.REJECTED: frozenset(),
            MessageStatus.EXPIRED: frozenset(),
        }
    )
)

# --------------------------------------------------------------------------------------------------
# Row value objects for tables without a domain entity yet (promoted in M6)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One ``runs`` row: the reproducibility contract of a single execution."""

    id: str
    experiment_id: str
    seed: int
    config_json: str
    env_json: str
    manifest_hash: str
    status: RunStatus
    error: str | None
    started_at: datetime | None
    finished_at: datetime | None


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """One ``artifacts`` row: content-addressed, write-once registry of stored bytes."""

    hash: str
    kind: ArtifactKind
    media_type: str
    size_bytes: int
    path: str
    producer_run_id: str | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class MessageRecord:
    """One ``jclp_messages`` row plus the projection back to :class:`JCLPEnvelope`."""

    id: str
    message_id: str
    protocol_version: int
    sender_id: str
    recipient_id: str
    sender_model_id: str
    recipient_model_id: str
    adapter_id: str | None
    payload_hash: str
    payload_shape: str
    payload_dtype: str
    latent_stats_json: str
    nonce: str
    issued_at: datetime
    expires_at: datetime
    signed_digest: str
    signature: str
    signer_key_id: str
    status: MessageStatus
    rejection_code: str | None
    created_at: datetime

    def envelope(self) -> JCLPEnvelope:
        """Rebuild the signed envelope this row persists.

        Raises:
            IntegrityError: When the stored context or a column no longer validates, which means
                the row was altered outside the repository.
        """
        context = _decode_message_context(
            self.latent_stats_json,
            message_id=self.message_id,
        )
        payload = {
            "protocol_version": self.protocol_version,
            "message_id": self.message_id,
            "sender_identity": self.sender_id,
            "recipient_identity": self.recipient_id,
            "sender_model_id": self.sender_model_id,
            "recipient_model_id": self.recipient_model_id,
            "adapter_id": self.adapter_id,
            "representation_type": context["representation_type"],
            "tensor_schema": {
                "dtype": self.payload_dtype,
                "shape": _stored_json_array(
                    self.payload_shape,
                    entity="jclp_messages",
                    field="payload_shape",
                ),
                "encoding": context["encoding"],
            },
            "semantic_task": context["semantic_task"],
            "context_id": context["context_id"],
            "timestamp": self.issued_at,
            "expires_at": self.expires_at,
            "nonce": self.nonce,
            "payload_hash": self.payload_hash,
            "signed_digest": self.signed_digest,
            "signature": self.signature,
            "signer_key_id": self.signer_key_id,
            "authorization_scope": context["authorization_scope"],
            "provenance_chain": context["provenance_chain"],
            "metadata": context["metadata"],
        }
        return _entity(JCLPEnvelope, payload, entity="jclp_messages")


@dataclass(frozen=True, slots=True)
class SecurityEvent:
    """One ``security_events`` row (append-only, hash-chained evidence)."""

    id: str
    occurred_at: datetime
    severity: EventSeverity
    category: str
    source: EventSource
    message_id: str | None
    policy_id: str | None
    model_id: str | None
    actor_role: str
    request_id: str
    detail_json: str
    prev_hash: str
    entry_hash: str


@dataclass(frozen=True, slots=True)
class TrustRecord:
    """One ``trust_policies`` row (optimistically versioned)."""

    id: str
    subject_id: str
    subject_kind: TrustSubjectKind
    trust_score: float
    status: TrustStatus
    reason: str
    version: int
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class PolicyRecord:
    """One ``policies`` row: a declarative, inert rule body."""

    id: str
    name: str
    version: int
    priority: int
    effect: PolicyEffect
    match_json: str
    conditions_json: str
    enabled: bool
    created_at: datetime


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """One ``audit_chain`` row."""

    seq: int
    occurred_at: datetime
    actor: str
    action: str
    subject: str
    payload_hash: str
    prev_entry_hash: str
    entry_hash: str
    signature: str | None


@dataclass(frozen=True, slots=True)
class ChainVerification:
    """Result of re-reading and recomputing the audit chain."""

    valid: bool
    entries: int
    first_invalid_seq: int | None


# --------------------------------------------------------------------------------------------------
# Input validation primitives
# --------------------------------------------------------------------------------------------------


def format_utc_instant(value: datetime) -> str:
    """Return the fixed-width UTC ISO-8601 text a timestamp column stores.

    The width is fixed (six fractional digits) so lexicographic order equals chronological order.

    Raises:
        ValidationFailure: When ``value`` is naive or not expressed in UTC.
    """
    return _format_instant(value, field="instant")


def _format_instant(value: object, *, field: str) -> str:
    if not isinstance(value, datetime):
        raise ValidationFailure(f"{field} must be a datetime", {"field": field})
    offset = value.utcoffset()
    if offset is None:
        raise ValidationFailure(
            f"{field} must be timezone-aware; naive datetimes are rejected",
            {"field": field, "instant": value.isoformat()},
        )
    if offset.total_seconds() != 0:
        raise ValidationFailure(
            f"{field} must be expressed in UTC",
            {"field": field, "instant": value.isoformat()},
        )
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _stored_instant(value: object, *, entity: str, field: str) -> datetime:
    if not isinstance(value, str):
        raise IntegrityError(
            "stored timestamp is not text",
            {"entity": entity, "field": field},
        )
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise IntegrityError(
            "stored timestamp is not ISO-8601 text",
            {"entity": entity, "field": field},
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise IntegrityError(
            "stored timestamp is naive",
            {"entity": entity, "field": field},
        )
    return parsed.astimezone(UTC)


def _stored_optional_instant(value: object, *, entity: str, field: str) -> datetime | None:
    if value is None:
        return None
    return _stored_instant(value, entity=entity, field=field)


def _require_text(
    value: object,
    *,
    field: str,
    max_length: int,
    pattern: re.Pattern[str] | None = None,
) -> str:
    if not isinstance(value, str) or not value:
        raise ValidationFailure(f"{field} must be a non-empty string", {"field": field})
    if len(value) > max_length:
        raise ValidationFailure(
            f"{field} exceeds the {max_length}-character column width",
            {"field": field, "length": len(value)},
        )
    for character in value:
        code = ord(character)
        is_control = code in {0, _ASCII_DEL} or (
            code < _PRINTABLE_MIN_CODE_POINT and character not in "\n\t"
        )
        if is_control:
            raise ValidationFailure(
                f"{field} must not contain control characters",
                {"field": field},
            )
    if pattern is not None and pattern.fullmatch(value) is None:
        raise ValidationFailure(
            f"{field} does not match the required format",
            {"field": field, "length": len(value)},
        )
    return value


def _require_uuid(value: object, *, field: str) -> str:
    if not isinstance(value, str):
        raise ValidationFailure(
            f"{field} must be a canonical UUID string",
            {"field": field, "value_type": type(value).__name__},
        )
    return require_canonical_uuid(value, field=field)


def _require_optional_uuid(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    return _require_uuid(value, field=field)


def _require_hash(value: object, *, field: str) -> str:
    if not isinstance(value, str):
        raise ValidationFailure(
            f"{field} must be 64 lowercase hexadecimal characters (SHA-256)",
            {"field": field, "value_type": type(value).__name__},
        )
    return require_sha256_hex(value, field=field)


def _require_int(value: object, *, field: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(f"{field} must be an integer", {"field": field})
    if value < minimum or value > maximum:
        raise ValidationFailure(
            f"{field} must be between {minimum} and {maximum}",
            {"field": field, "value": value},
        )
    return value


def _require_score(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(f"{field} must be a number", {"field": field})
    score = float(value)
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise ValidationFailure(
            f"{field} must be a finite number between 0 and 1",
            {"field": field},
        )
    return score


def _require_bool(value: object, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationFailure(f"{field} must be a boolean", {"field": field})
    return value


def _require_page(limit: object, offset: object) -> tuple[int, int]:
    page_size = _require_int(limit, field="limit", minimum=1, maximum=_MAX_PAGE_SIZE)
    page_offset = _require_int(offset, field="offset", minimum=0, maximum=2**31 - 1)
    return page_size, page_offset


def _parse_enum[EnumT: StrEnum](enum_type: type[EnumT], value: object, *, field: str) -> EnumT:
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        raise ValidationFailure(
            f"{field} must be a string",
            {"field": field, "value_type": type(value).__name__},
        )
    try:
        return enum_type(value)
    except ValueError as exc:
        allowed = [member.value for member in enum_type]
        raise ValidationFailure(
            f"{field} must be one of the documented values",
            {"field": field, "allowed": allowed},
        ) from exc


def _stored_enum[EnumT: StrEnum](
    enum_type: type[EnumT],
    value: object,
    *,
    entity: str,
    field: str,
) -> EnumT:
    try:
        return enum_type(str(value))
    except ValueError as exc:
        raise IntegrityError(
            "stored row carries an unknown enum value",
            {"entity": entity, "field": field},
        ) from exc


# --------------------------------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------------------------------


def _json_text(value: object, *, field: str) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{field} must be JSON-serialisable without non-finite floats",
            {"field": field},
        ) from exc


def _normalised_json_object(value: object, *, field: str) -> str:
    """Return deterministic compact JSON text for a JSON object given as text or mapping."""
    if isinstance(value, str):
        try:
            decoded: object = json.loads(value)
        except ValueError as exc:
            raise ValidationFailure(
                f"{field} must contain valid JSON",
                {"field": field},
            ) from exc
    elif isinstance(value, Mapping):
        decoded = dict(value)
    else:
        raise ValidationFailure(
            f"{field} must be JSON text or a mapping",
            {"field": field, "value_type": type(value).__name__},
        )
    if not isinstance(decoded, dict):
        raise ValidationFailure(f"{field} must encode a JSON object", {"field": field})
    return _json_text(decoded, field=field)


def _stored_json_object(value: object, *, entity: str, field: str) -> dict[str, Any]:
    if not isinstance(value, str):
        raise IntegrityError("stored JSON column is not text", {"entity": entity, "field": field})
    try:
        decoded = json.loads(value)
    except ValueError as exc:
        raise IntegrityError(
            "stored JSON column is not valid JSON",
            {"entity": entity, "field": field},
        ) from exc
    if not isinstance(decoded, dict):
        raise IntegrityError(
            "stored JSON column does not encode an object",
            {"entity": entity, "field": field},
        )
    return decoded


def _stored_json_array(value: object, *, entity: str, field: str) -> list[Any]:
    if not isinstance(value, str):
        raise IntegrityError("stored JSON column is not text", {"entity": entity, "field": field})
    try:
        decoded = json.loads(value)
    except ValueError as exc:
        raise IntegrityError(
            "stored JSON column is not valid JSON",
            {"entity": entity, "field": field},
        ) from exc
    if not isinstance(decoded, list):
        raise IntegrityError(
            "stored JSON column does not encode an array",
            {"entity": entity, "field": field},
        )
    return decoded


def _entity[ModelT: BaseModel](model_type: type[ModelT], payload: object, *, entity: str) -> ModelT:
    """Validate a rebuild payload against its domain entity, mapping pydantic to a typed error."""
    if not isinstance(payload, Mapping):
        raise IntegrityError(
            f"stored {entity} row cannot be rebuilt",
            {"entity": entity},
        )
    try:
        return model_type.model_validate(dict(payload))
    except ValidationError as exc:
        raise IntegrityError(
            f"stored {entity} row violates the domain schema",
            {"entity": entity, "error_count": exc.error_count()},
        ) from exc


# --------------------------------------------------------------------------------------------------
# Database error translation and execution helpers
# --------------------------------------------------------------------------------------------------


def _constraint_conflict(message: str) -> ConflictError:
    kind = "constraint"
    for marker, label in (
        ("UNIQUE", "unique"),
        ("FOREIGN KEY", "foreign_key"),
        ("CHECK", "check"),
        ("NOT NULL", "not_null"),
    ):
        if marker in message:
            kind = label
            break
    target = ""
    if "failed:" in message:
        target = message.split("failed:", 1)[1].strip()[:128]
    return ConflictError(
        "the write violates a database constraint",
        {"constraint": kind, "target": target},
    )


def _is_busy(message: str) -> bool:
    lowered = message.lower()
    return (
        "database is locked" in lowered
        or "database table is locked" in lowered
        or "database schema is locked" in lowered
    )


def _translate_database_error(exc: BaseException) -> JCError:
    origin = getattr(exc, "orig", None)
    message = str(origin) if origin is not None else str(exc)
    if isinstance(exc, SqlIntegrityError) or isinstance(origin, sqlite3.IntegrityError):
        return _constraint_conflict(message)
    if _is_busy(message):
        return DatabaseBusyError(
            "the database was locked and the write was not retried",
            {"retryable": True},
        )
    return RepositoryError(
        "the database rejected the operation",
        {"reason": type(exc).__name__},
    )


def _fetch_all(
    connection: Connection,
    statement: str,
    params: Mapping[str, Any],
) -> list[RowMapping]:
    try:
        result = connection.execute(text(statement), dict(params))
    except (SQLAlchemyError, sqlite3.Error) as exc:
        raise _translate_database_error(exc) from exc
    return list(result.mappings().all())


def _fetch_one(
    connection: Connection,
    statement: str,
    params: Mapping[str, Any],
) -> RowMapping | None:
    try:
        result = connection.execute(text(statement), dict(params))
    except (SQLAlchemyError, sqlite3.Error) as exc:
        raise _translate_database_error(exc) from exc
    return result.mappings().one_or_none()


# --------------------------------------------------------------------------------------------------
# SQL statements (literals only; every value is a bound parameter)
# --------------------------------------------------------------------------------------------------

_MODEL_SELECT: Final[str] = (
    "SELECT id, name, family, architecture, source_path, source_kind, config_digest,"
    " weights_digest, param_count, tensor_count, hidden_size, num_layers, vocab_size, dtype,"
    " provenance_status, provenance_manifest_id, notes, created_at FROM models"
)
_MODEL_BY_ID: Final[str] = (
    "SELECT id, name, family, architecture, source_path, source_kind, config_digest,"
    " weights_digest, param_count, tensor_count, hidden_size, num_layers, vocab_size, dtype,"
    " provenance_status, provenance_manifest_id, notes, created_at FROM models WHERE id = :id"
)
_MODEL_BY_NAME: Final[str] = (
    "SELECT id, name, family, architecture, source_path, source_kind, config_digest,"
    " weights_digest, param_count, tensor_count, hidden_size, num_layers, vocab_size, dtype,"
    " provenance_status, provenance_manifest_id, notes, created_at FROM models WHERE name = :name"
)
_MODEL_BY_WEIGHTS: Final[str] = (
    "SELECT id, name, family, architecture, source_path, source_kind, config_digest,"
    " weights_digest, param_count, tensor_count, hidden_size, num_layers, vocab_size, dtype,"
    " provenance_status, provenance_manifest_id, notes, created_at FROM models"
    " WHERE weights_digest = :weights_digest ORDER BY created_at ASC, id ASC LIMIT 1"
)
_MODEL_PAGE: Final[str] = (
    "SELECT id, name, family, architecture, source_path, source_kind, config_digest,"
    " weights_digest, param_count, tensor_count, hidden_size, num_layers, vocab_size, dtype,"
    " provenance_status, provenance_manifest_id, notes, created_at FROM models"
    " WHERE (:provenance_status IS NULL OR provenance_status = :provenance_status)"
    " ORDER BY created_at DESC, id DESC LIMIT :limit OFFSET :offset"
)
_MODEL_COUNT: Final[str] = (
    "SELECT COUNT(*) AS total FROM models"
    " WHERE (:provenance_status IS NULL OR provenance_status = :provenance_status)"
)

_REPRESENTATION_BY_ID: Final[str] = (
    "SELECT id, model_id, run_id, layer_index, position_strategy, shape, dtype, stats_json,"
    " artifact_hash, created_at FROM representations WHERE id = :id"
)
_REPRESENTATION_FOR_MODEL: Final[str] = (
    "SELECT id, model_id, run_id, layer_index, position_strategy, shape, dtype, stats_json,"
    " artifact_hash, created_at FROM representations"
    " WHERE model_id = :model_id AND (:layer_index IS NULL OR layer_index = :layer_index)"
    " ORDER BY layer_index ASC, created_at ASC, id ASC"
)

_EXPERIMENT_BY_ID: Final[str] = (
    "SELECT id, slug, title, stage, hypothesis_refs, design_json, status, created_at"
    " FROM experiments WHERE id = :id"
)
_EXPERIMENT_BY_SLUG: Final[str] = (
    "SELECT id, slug, title, stage, hypothesis_refs, design_json, status, created_at"
    " FROM experiments WHERE slug = :slug"
)
_EXPERIMENT_PAGE: Final[str] = (
    "SELECT id, slug, title, stage, hypothesis_refs, design_json, status, created_at"
    " FROM experiments WHERE (:status IS NULL OR status = :status)"
    " ORDER BY created_at DESC, id DESC LIMIT :limit OFFSET :offset"
)

_RUN_BY_ID: Final[str] = (
    "SELECT id, experiment_id, seed, config_json, env_json, manifest_hash, status, error,"
    " started_at, finished_at FROM runs WHERE id = :id"
)
_RUN_FOR_EXPERIMENT: Final[str] = (
    "SELECT id, experiment_id, seed, config_json, env_json, manifest_hash, status, error,"
    " started_at, finished_at FROM runs WHERE experiment_id = :experiment_id"
    " ORDER BY id ASC LIMIT :limit OFFSET :offset"
)

_ARTIFACT_BY_HASH: Final[str] = (
    "SELECT hash, kind, media_type, size_bytes, path, producer_run_id, created_at"
    " FROM artifacts WHERE hash = :hash"
)
_ARTIFACT_PAGE: Final[str] = (
    "SELECT hash, kind, media_type, size_bytes, path, producer_run_id, created_at"
    " FROM artifacts WHERE (:kind IS NULL OR kind = :kind)"
    " ORDER BY created_at DESC, hash ASC LIMIT :limit OFFSET :offset"
)

_MESSAGE_BY_MESSAGE_ID: Final[str] = (
    "SELECT id, message_id, protocol_version, sender_id, recipient_id, sender_model_id,"
    " recipient_model_id, adapter_id, payload_hash, payload_shape, payload_dtype,"
    " latent_stats_json, nonce, issued_at, expires_at, signed_digest, signature, signer_key_id,"
    " status, rejection_code, created_at FROM jclp_messages WHERE message_id = :message_id"
)
_MESSAGE_PAGE: Final[str] = (
    "SELECT id, message_id, protocol_version, sender_id, recipient_id, sender_model_id,"
    " recipient_model_id, adapter_id, payload_hash, payload_shape, payload_dtype,"
    " latent_stats_json, nonce, issued_at, expires_at, signed_digest, signature, signer_key_id,"
    " status, rejection_code, created_at FROM jclp_messages"
    " WHERE (:status IS NULL OR status = :status)"
    " ORDER BY created_at DESC, id DESC LIMIT :limit OFFSET :offset"
)
_MESSAGE_COUNT: Final[str] = (
    "SELECT COUNT(*) AS total FROM jclp_messages WHERE (:status IS NULL OR status = :status)"
)

_EVENT_PAGE: Final[str] = (
    "SELECT id, occurred_at, severity, category, source, message_id, policy_id, model_id,"
    " actor_role, request_id, detail_json, prev_hash, entry_hash FROM security_events"
    " WHERE (:severity IS NULL OR severity = :severity)"
    " AND (:category IS NULL OR category = :category)"
    " AND (:since IS NULL OR occurred_at >= :since)"
    " ORDER BY occurred_at DESC, id DESC LIMIT :limit OFFSET :offset"
)
_EVENT_COUNT: Final[str] = (
    "SELECT COUNT(*) AS total FROM security_events"
    " WHERE (:severity IS NULL OR severity = :severity)"
    " AND (:category IS NULL OR category = :category)"
    " AND (:since IS NULL OR occurred_at >= :since)"
)
_EVENT_TAIL: Final[str] = "SELECT entry_hash FROM security_events ORDER BY rowid DESC LIMIT 1"

_TRUST_BY_SUBJECT: Final[str] = (
    "SELECT id, subject_id, subject_kind, trust_score, status, reason, version, updated_at"
    " FROM trust_policies WHERE subject_id = :subject_id"
    " AND subject_kind = :subject_kind"
)
_TRUST_PAGE: Final[str] = (
    "SELECT id, subject_id, subject_kind, trust_score, status, reason, version, updated_at"
    " FROM trust_policies WHERE (:status IS NULL OR status = :status)"
    " ORDER BY updated_at DESC, id DESC LIMIT :limit OFFSET :offset"
)

_POLICY_BY_ID: Final[str] = (
    "SELECT id, name, version, priority, effect, match_json, conditions_json, enabled,"
    " created_at FROM policies WHERE id = :id"
)
_POLICY_ENABLED: Final[str] = (
    "SELECT id, name, version, priority, effect, match_json, conditions_json, enabled,"
    " created_at FROM policies WHERE enabled = 1"
    " ORDER BY priority DESC, name ASC, version DESC"
)

_ADAPTER_BY_ID: Final[str] = (
    "SELECT id, name, adapter_type, src_model_id, dst_model_id, src_dim, dst_dim,"
    " parameter_count, artifact_hash, manifest_hash, train_run_id, r2_score, baseline_delta,"
    " status, created_at FROM adapters WHERE id = :id"
)
_ADAPTER_PAGE: Final[str] = (
    "SELECT id, name, adapter_type, src_model_id, dst_model_id, src_dim, dst_dim,"
    " parameter_count, artifact_hash, manifest_hash, train_run_id, r2_score, baseline_delta,"
    " status, created_at FROM adapters WHERE (:status IS NULL OR status = :status)"
    " ORDER BY created_at DESC, id DESC LIMIT :limit OFFSET :offset"
)

_AUDIT_SELECT: Final[str] = (
    "SELECT seq, occurred_at, actor, action, subject, payload_hash, prev_entry_hash,"
    " entry_hash, signature FROM audit_chain"
)
_AUDIT_PAGE: Final[str] = (
    "SELECT seq, occurred_at, actor, action, subject, payload_hash, prev_entry_hash,"
    " entry_hash, signature FROM audit_chain ORDER BY seq ASC LIMIT :limit OFFSET :offset"
)
_AUDIT_TAIL: Final[str] = "SELECT seq, entry_hash FROM audit_chain ORDER BY seq DESC LIMIT 1"


# --------------------------------------------------------------------------------------------------
# Models notes codec (architecture context; documented in the module docstring)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ModelContext:
    architecture: ArchitectureSpec
    file_size_bytes: int


def _encode_model_notes(record: ModelRecord) -> str:
    payload = {
        "architecture": record.architecture.model_dump(mode="json"),
        "file_size_bytes": record.fingerprint.file_size_bytes,
    }
    compressed = zlib.compress(canonical_json_bytes(payload), 9)
    token = urlsafe_b64encode(compressed).decode("ascii")
    marker = f"{_ARCH_CONTEXT_PREFIX}{token}"
    encoded = marker if record.notes is None else f"{record.notes}\n{marker}"
    if len(encoded) > _NOTES_MAX_LENGTH:
        raise ValidationFailure(
            "notes plus the architecture context exceed the 2048-character column width",
            {"field": "notes", "length": len(encoded), "max_length": _NOTES_MAX_LENGTH},
        )
    return encoded


def _decode_model_notes(stored: object, *, model_id: str) -> tuple[str | None, _ModelContext]:
    if not isinstance(stored, str):
        raise IntegrityError(
            "model row has no architecture context",
            {"model_id": model_id},
        )
    index = stored.rfind(_ARCH_CONTEXT_PREFIX)
    if index < 0:
        raise IntegrityError(
            "model row has no architecture context; the record cannot be rebuilt",
            {"model_id": model_id},
        )
    if index == 0:
        notes: str | None = None
    elif stored[index - 1] == "\n":
        notes = stored[: index - 1]
    else:
        raise IntegrityError(
            "model architecture context marker is malformed",
            {"model_id": model_id},
        )
    token = stored[index + len(_ARCH_CONTEXT_PREFIX) :]
    try:
        raw = zlib.decompress(urlsafe_b64decode(token.encode("ascii")))
        payload = json.loads(raw)
    except (ValueError, zlib.error) as exc:
        raise IntegrityError(
            "model architecture context cannot be decoded",
            {"model_id": model_id},
        ) from exc
    if not isinstance(payload, dict):
        raise IntegrityError(
            "model architecture context is not an object",
            {"model_id": model_id},
        )
    architecture_payload = payload.get("architecture")
    file_size = payload.get("file_size_bytes")
    architecture = _entity(ArchitectureSpec, architecture_payload, entity="models")
    if isinstance(file_size, bool) or not isinstance(file_size, int) or file_size < 1:
        raise IntegrityError(
            "model architecture context carries an invalid file size",
            {"model_id": model_id},
        )
    return notes, _ModelContext(architecture=architecture, file_size_bytes=file_size)


def _model_projection(row: RowMapping) -> dict[str, Any]:
    return {
        "architecture": row["architecture"],
        "family": row["family"],
        "hidden_size": row["hidden_size"],
        "num_layers": row["num_layers"],
        "vocab_size": row["vocab_size"],
        "dtype": row["dtype"],
    }


def _model_from_row(row: RowMapping) -> ModelRecord:
    model_id = str(row["id"])
    notes, context = _decode_model_notes(row["notes"], model_id=model_id)
    architecture = context.architecture
    projection = _model_projection(row)
    expected = {
        "architecture": architecture.architecture,
        "family": architecture.family,
        "hidden_size": architecture.hidden_size,
        "num_layers": architecture.num_layers,
        "vocab_size": architecture.vocab_size,
        "dtype": architecture.dtype.value,
    }
    for field, value in expected.items():
        if projection[field] != value:
            raise IntegrityError(
                "model projection disagrees with its architecture context",
                {"model_id": model_id, "field": field},
            )
    payload = {
        "id": model_id,
        "name": row["name"],
        "architecture": architecture.model_dump(),
        "fingerprint": {
            "weights_digest": row["weights_digest"],
            "config_digest": row["config_digest"],
            "param_count": row["param_count"],
            "tensor_count": row["tensor_count"],
            "file_size_bytes": context.file_size_bytes,
            "architecture": architecture.model_dump(),
        },
        "source_path": row["source_path"],
        "source_kind": row["source_kind"],
        "provenance_status": row["provenance_status"],
        "provenance_manifest_id": row["provenance_manifest_id"],
        "notes": notes,
        "created_at": _stored_instant(row["created_at"], entity="models", field="created_at"),
    }
    return _entity(ModelRecord, payload, entity="models")


def _model_write_params(record: ModelRecord) -> dict[str, Any]:
    encoded_notes = _encode_model_notes(record)
    return {
        "id": _require_uuid(record.id, field="id"),
        "name": record.name,
        "family": record.architecture.family,
        "architecture": record.architecture.architecture,
        "source_path": record.source_path,
        "source_kind": record.source_kind.value,
        "config_digest": record.fingerprint.config_digest,
        "weights_digest": record.fingerprint.weights_digest,
        "param_count": record.fingerprint.param_count,
        "tensor_count": record.fingerprint.tensor_count,
        "hidden_size": record.architecture.hidden_size,
        "num_layers": record.architecture.num_layers,
        "vocab_size": record.architecture.vocab_size,
        "dtype": record.architecture.dtype.value,
        "provenance_status": record.provenance_status.value,
        "provenance_manifest_id": record.provenance_manifest_id,
        "notes": encoded_notes,
        "created_at": _format_instant(record.created_at, field="created_at"),
    }


# --------------------------------------------------------------------------------------------------
# Row mappers
# --------------------------------------------------------------------------------------------------


def _representation_from_row(row: RowMapping) -> RepresentationRecord:
    shape = _stored_json_array(row["shape"], entity="representations", field="shape")
    stats = _stored_json_object(row["stats_json"], entity="representations", field="stats_json")
    payload = {
        "id": row["id"],
        "model_id": row["model_id"],
        "run_id": row["run_id"],
        "layer_index": row["layer_index"],
        "position_strategy": row["position_strategy"],
        "shape": shape,
        "dtype": row["dtype"],
        "stats": stats,
        "artifact_hash": row["artifact_hash"],
        "created_at": _stored_instant(
            row["created_at"],
            entity="representations",
            field="created_at",
        ),
    }
    return _entity(RepresentationRecord, payload, entity="representations")


def _experiment_from_row(row: RowMapping) -> ExperimentDefinition:
    document = _stored_json_object(row["design_json"], entity="experiments", field="design_json")
    if "design" not in document or "tolerance" not in document:
        raise IntegrityError(
            "experiment design document is missing the design/tolerance envelope",
            {"experiment_id": str(row["id"])},
        )
    references = str(row["hypothesis_refs"])
    payload = {
        "id": row["id"],
        "slug": row["slug"],
        "title": row["title"],
        "stage": int(row["stage"]),
        "hypothesis_refs": references.split(",") if references else [],
        "design": document["design"],
        "tolerance": document["tolerance"],
        "status": row["status"],
        "created_at": _stored_instant(
            row["created_at"],
            entity="experiments",
            field="created_at",
        ),
    }
    return _entity(ExperimentDefinition, payload, entity="experiments")


def _experiment_write_params(record: ExperimentDefinition) -> dict[str, Any]:
    references = ",".join(record.hypothesis_refs)
    if len(references) > _HYPOTHESIS_REFS_MAX_LENGTH:
        raise ValidationFailure(
            "hypothesis_refs exceed the 128-character column width",
            {"field": "hypothesis_refs", "length": len(references)},
        )
    document = _json_text(
        {"design": record.design, "tolerance": record.tolerance},
        field="design_json",
    )
    return {
        "id": _require_uuid(record.id, field="id"),
        "slug": record.slug,
        "title": record.title,
        "stage": int(record.stage),
        "hypothesis_refs": references,
        "design_json": document,
        "status": record.status.value,
        "created_at": _format_instant(record.created_at, field="created_at"),
    }


def _run_from_row(row: RowMapping) -> RunRecord:
    return RunRecord(
        id=str(row["id"]),
        experiment_id=str(row["experiment_id"]),
        seed=int(row["seed"]),
        config_json=str(row["config_json"]),
        env_json=str(row["env_json"]),
        manifest_hash=str(row["manifest_hash"]),
        status=_stored_enum(RunStatus, row["status"], entity="runs", field="status"),
        error=None if row["error"] is None else str(row["error"]),
        started_at=_stored_optional_instant(
            row["started_at"],
            entity="runs",
            field="started_at",
        ),
        finished_at=_stored_optional_instant(
            row["finished_at"],
            entity="runs",
            field="finished_at",
        ),
    )


def _artifact_from_row(row: RowMapping) -> ArtifactRecord:
    return ArtifactRecord(
        hash=str(row["hash"]),
        kind=_stored_enum(ArtifactKind, row["kind"], entity="artifacts", field="kind"),
        media_type=str(row["media_type"]),
        size_bytes=int(row["size_bytes"]),
        path=str(row["path"]),
        producer_run_id=None if row["producer_run_id"] is None else str(row["producer_run_id"]),
        created_at=_stored_instant(
            row["created_at"],
            entity="artifacts",
            field="created_at",
        ),
    )


def _message_from_row(row: RowMapping) -> MessageRecord:
    return MessageRecord(
        id=str(row["id"]),
        message_id=str(row["message_id"]),
        protocol_version=int(row["protocol_version"]),
        sender_id=str(row["sender_id"]),
        recipient_id=str(row["recipient_id"]),
        sender_model_id=str(row["sender_model_id"]),
        recipient_model_id=str(row["recipient_model_id"]),
        adapter_id=None if row["adapter_id"] is None else str(row["adapter_id"]),
        payload_hash=str(row["payload_hash"]),
        payload_shape=str(row["payload_shape"]),
        payload_dtype=str(row["payload_dtype"]),
        latent_stats_json=str(row["latent_stats_json"]),
        nonce=str(row["nonce"]),
        issued_at=_stored_instant(row["issued_at"], entity="jclp_messages", field="issued_at"),
        expires_at=_stored_instant(
            row["expires_at"],
            entity="jclp_messages",
            field="expires_at",
        ),
        signed_digest=str(row["signed_digest"]),
        signature=str(row["signature"]),
        signer_key_id=str(row["signer_key_id"]),
        status=_stored_enum(
            MessageStatus,
            row["status"],
            entity="jclp_messages",
            field="status",
        ),
        rejection_code=(None if row["rejection_code"] is None else str(row["rejection_code"])),
        created_at=_stored_instant(
            row["created_at"],
            entity="jclp_messages",
            field="created_at",
        ),
    )


def _event_from_row(row: RowMapping) -> SecurityEvent:
    return SecurityEvent(
        id=str(row["id"]),
        occurred_at=_stored_instant(
            row["occurred_at"],
            entity="security_events",
            field="occurred_at",
        ),
        severity=_stored_enum(
            EventSeverity,
            row["severity"],
            entity="security_events",
            field="severity",
        ),
        category=str(row["category"]),
        source=_stored_enum(
            EventSource,
            row["source"],
            entity="security_events",
            field="source",
        ),
        message_id=None if row["message_id"] is None else str(row["message_id"]),
        policy_id=None if row["policy_id"] is None else str(row["policy_id"]),
        model_id=None if row["model_id"] is None else str(row["model_id"]),
        actor_role=str(row["actor_role"]),
        request_id=str(row["request_id"]),
        detail_json=str(row["detail_json"]),
        prev_hash=str(row["prev_hash"]),
        entry_hash=str(row["entry_hash"]),
    )


def _trust_from_row(row: RowMapping) -> TrustRecord:
    return TrustRecord(
        id=str(row["id"]),
        subject_id=str(row["subject_id"]),
        subject_kind=_stored_enum(
            TrustSubjectKind,
            row["subject_kind"],
            entity="trust_policies",
            field="subject_kind",
        ),
        trust_score=float(row["trust_score"]),
        status=_stored_enum(
            TrustStatus,
            row["status"],
            entity="trust_policies",
            field="status",
        ),
        reason=str(row["reason"]),
        version=int(row["version"]),
        updated_at=_stored_instant(
            row["updated_at"],
            entity="trust_policies",
            field="updated_at",
        ),
    )


def _policy_from_row(row: RowMapping) -> PolicyRecord:
    return PolicyRecord(
        id=str(row["id"]),
        name=str(row["name"]),
        version=int(row["version"]),
        priority=int(row["priority"]),
        effect=_stored_enum(PolicyEffect, row["effect"], entity="policies", field="effect"),
        match_json=str(row["match_json"]),
        conditions_json=str(row["conditions_json"]),
        enabled=bool(row["enabled"]),
        created_at=_stored_instant(
            row["created_at"],
            entity="policies",
            field="created_at",
        ),
    )


def _adapter_from_row(row: RowMapping) -> AdapterRecord:
    from john_connor.adapters.entity import AdapterRecord  # noqa: PLC0415

    payload = {
        "id": row["id"],
        "name": row["name"],
        "adapter_type": row["adapter_type"],
        "src_model_id": row["src_model_id"],
        "dst_model_id": row["dst_model_id"],
        "src_dim": row["src_dim"],
        "dst_dim": row["dst_dim"],
        "parameter_count": row["parameter_count"],
        "artifact_hash": row["artifact_hash"],
        "manifest_hash": row["manifest_hash"],
        "train_run_id": row["train_run_id"],
        "r2_score": row["r2_score"],
        "baseline_delta": row["baseline_delta"],
        "status": row["status"],
        "created_at": _stored_instant(
            row["created_at"],
            entity="adapters",
            field="created_at",
        ),
    }
    return _entity(AdapterRecord, payload, entity="adapters")


def _audit_from_row(row: RowMapping) -> AuditEntry:
    return AuditEntry(
        seq=int(row["seq"]),
        occurred_at=_stored_instant(
            row["occurred_at"],
            entity="audit_chain",
            field="occurred_at",
        ),
        actor=str(row["actor"]),
        action=str(row["action"]),
        subject=str(row["subject"]),
        payload_hash=str(row["payload_hash"]),
        prev_entry_hash=str(row["prev_entry_hash"]),
        entry_hash=str(row["entry_hash"]),
        signature=None if row["signature"] is None else str(row["signature"]),
    )


# --------------------------------------------------------------------------------------------------
# Message envelope context codec
# --------------------------------------------------------------------------------------------------


def _encode_message_context(envelope: JCLPEnvelope) -> str:
    payload = {
        "version": _MESSAGE_CONTEXT_VERSION,
        "context_id": None if envelope.context_id is None else str(envelope.context_id),
        "encoding": envelope.tensor_schema.encoding,
        "metadata": dict(envelope.metadata),
        "provenance_chain": list(envelope.provenance_chain),
        "representation_type": envelope.representation_type,
        "semantic_task": envelope.semantic_task,
        "authorization_scope": {
            "capabilities": list(envelope.authorization_scope.capabilities),
            "max_uses": int(envelope.authorization_scope.max_uses),
            "issued_by": envelope.authorization_scope.issued_by,
        },
    }
    return _json_text(payload, field="latent_stats_json")


def _decode_message_context(stored: object, *, message_id: str) -> dict[str, Any]:
    payload = _stored_json_object(stored, entity="jclp_messages", field="latent_stats_json")
    if payload.get("version") != _MESSAGE_CONTEXT_VERSION:
        raise IntegrityError(
            "message envelope context has an unknown version",
            {"message_id": message_id},
        )
    missing = sorted(_MESSAGE_CONTEXT_KEYS - set(payload))
    if missing:
        raise IntegrityError(
            "message envelope context is missing required keys",
            {"message_id": message_id, "missing": missing},
        )
    return payload


# --------------------------------------------------------------------------------------------------
# Hash definitions
# --------------------------------------------------------------------------------------------------


def compute_event_hash(prev_hash: str, event: Mapping[str, Any]) -> str:
    """Return the canonical ``entry_hash`` for a security event.

    The digest is the SHA-256 of the canonical JSON encoding (sorted keys, no whitespace, no
    floats) of ``{"prev_hash": ..., "occurred_at": ..., ...}`` over :data:`EVENT_HASH_FIELDS`.
    Each hashable field must be a string or ``None``; ``occurred_at`` must already be the stored
    fixed-width instant. Callers (and the repository) compute the hash with this one function, so
    a second implementation can never disagree about the chain.

    Raises:
        ValidationFailure: When ``prev_hash`` is not a SHA-256 digest, a field is missing or
            unexpected, or a field is neither text nor ``None``.
    """
    _require_hash(prev_hash, field="prev_hash")
    missing = [field for field in EVENT_HASH_FIELDS if field not in event]
    if missing:
        raise ValidationFailure(
            "event payload is missing hashable fields",
            {"field": "event", "missing": missing},
        )
    unexpected = sorted(set(event) - set(EVENT_HASH_FIELDS))
    if unexpected:
        raise ValidationFailure(
            "event payload carries fields that are not part of the hash",
            {"field": "event", "unexpected": unexpected},
        )
    payload: dict[str, Any] = {"prev_hash": prev_hash}
    for field in EVENT_HASH_FIELDS:
        value = event[field]
        if value is not None and not isinstance(value, str):
            raise ValidationFailure(
                "event hashable fields must be text or null",
                {"field": field},
            )
        payload[field] = value
    return canonical_digest(payload)


def _audit_entry_hash(
    *,
    seq: int,
    occurred_at: str,
    actor: str,
    action: str,
    subject: str,
    payload_hash: str,
    prev_entry_hash: str,
) -> str:
    material = _HASH_SEPARATOR.join(
        (
            str(seq),
            occurred_at,
            actor,
            action,
            subject,
            payload_hash,
            prev_entry_hash,
        )
    )
    return sha256_text(material)


# --------------------------------------------------------------------------------------------------
# Repository base
# --------------------------------------------------------------------------------------------------


class _Repository:
    """Common wiring for every repository: the owning container and its helpers."""

    __slots__ = ("_repos",)

    def __init__(self, repositories: Repositories) -> None:
        self._repos = repositories

    @property
    def _clock(self) -> Clock:
        return self._repos.clock


class ModelsRepository(_Repository):
    """Registry of registered checkpoints and their provenance state."""

    __slots__ = ()

    def add(self, record: ModelRecord) -> ModelRecord:
        """Insert a validated registry record and return the stored projection.

        Raises:
            ConflictError: When the name is taken, a referenced artifact is missing, or a
                constraint is violated.
            ValidationFailure: When the architecture context does not fit in ``notes``.
        """
        if not isinstance(record, ModelRecord):
            raise ValidationFailure(
                "models.add requires a ModelRecord",
                {"value_type": type(record).__name__},
            )
        params = _model_write_params(record)
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "INSERT INTO models (id, name, family, architecture, source_path, source_kind,"
                " config_digest, weights_digest, param_count, tensor_count, hidden_size,"
                " num_layers, vocab_size, dtype, provenance_status, provenance_manifest_id,"
                " notes, created_at)"
                " VALUES (:id, :name, :family, :architecture, :source_path, :source_kind,"
                " :config_digest, :weights_digest, :param_count, :tensor_count, :hidden_size,"
                " :num_layers, :vocab_size, :dtype, :provenance_status,"
                " :provenance_manifest_id, :notes, :created_at)"
                " RETURNING *",
                params,
            )
        assert row is not None  # RETURNING always yields the inserted row
        return _model_from_row(row)

    def get(self, model_id: str) -> ModelRecord:
        """Return one record.

        Raises:
            NotFoundError: When no row carries ``model_id``.
        """
        identifier = _require_uuid(model_id, field="model_id")
        with self._repos._read() as connection:
            row = _fetch_one(connection, _MODEL_BY_ID, {"id": identifier})
        if row is None:
            raise NotFoundError("model not found", {"model_id": identifier})
        return _model_from_row(row)

    def get_by_name(self, name: str) -> ModelRecord:
        """Return the record registered under ``name``.

        Raises:
            NotFoundError: When the name is not registered.
        """
        normalised = _require_text(name, field="name", max_length=64)
        with self._repos._read() as connection:
            row = _fetch_one(connection, _MODEL_BY_NAME, {"name": normalised})
        if row is None:
            raise NotFoundError("model not found", {"name": normalised})
        return _model_from_row(row)

    def get_by_weights_digest(self, weights_digest: str) -> ModelRecord:
        """Return the oldest record whose weights hash is ``weights_digest``.

        Raises:
            NotFoundError: When no record carries the digest.
        """
        digest = _require_hash(weights_digest, field="weights_digest")
        with self._repos._read() as connection:
            row = _fetch_one(connection, _MODEL_BY_WEIGHTS, {"weights_digest": digest})
        if row is None:
            raise NotFoundError("model not found", {"weights_digest": digest})
        return _model_from_row(row)

    def list(
        self,
        limit: int = 50,
        offset: int = 0,
        provenance: ProvenanceStatus | str | None = None,
    ) -> tuple[list[ModelRecord], int]:
        """Return one page of records plus the total count for the same filter."""
        page_size, page_offset = _require_page(limit, offset)
        status = (
            None
            if provenance is None
            else _parse_enum(ProvenanceStatus, provenance, field="provenance_status").value
        )
        params: dict[str, Any] = {
            "provenance_status": status,
            "limit": page_size,
            "offset": page_offset,
        }
        with self._repos._read() as connection:
            count_row = _fetch_one(connection, _MODEL_COUNT, params)
            rows = _fetch_all(connection, _MODEL_PAGE, params)
        total = 0 if count_row is None else int(count_row["total"])
        return [_model_from_row(row) for row in rows], total

    def update_provenance(
        self,
        model_id: str,
        status: ProvenanceStatus | str,
        manifest_id: str | None,
    ) -> ModelRecord:
        """Replace the provenance state of one record.

        The new state is validated by :meth:`ModelRecord.with_provenance` before it reaches the
        database, so ``VERIFIED`` without a manifest is rejected here.

        Raises:
            NotFoundError: When the model does not exist.
            ConflictError: When ``manifest_id`` is not a registered artifact.
            ValidationFailure: When the state is impossible.
        """
        identifier = _require_uuid(model_id, field="model_id")
        target = _parse_enum(ProvenanceStatus, status, field="provenance_status")
        manifest = None if manifest_id is None else _require_hash(manifest_id, field="manifest_id")
        with self._repos._write() as connection:
            row = _fetch_one(connection, _MODEL_BY_ID, {"id": identifier})
            if row is None:
                raise NotFoundError("model not found", {"model_id": identifier})
            current = _model_from_row(row)
            updated = current.with_provenance(target, manifest)
            stored = _fetch_one(
                connection,
                "UPDATE models SET provenance_status = :provenance_status,"
                " provenance_manifest_id = :provenance_manifest_id"
                " WHERE id = :id RETURNING *",
                {
                    "provenance_status": updated.provenance_status.value,
                    "provenance_manifest_id": updated.provenance_manifest_id,
                    "id": identifier,
                },
            )
        assert stored is not None
        return _model_from_row(stored)

    def delete(self, model_id: str) -> None:
        """Delete one record.

        Raises:
            NotFoundError: When the model does not exist.
            ConflictError: When representations, adapters or messages still reference it.
        """
        identifier = _require_uuid(model_id, field="model_id")
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "DELETE FROM models WHERE id = :id RETURNING id",
                {"id": identifier},
            )
        if row is None:
            raise NotFoundError("model not found", {"model_id": identifier})


class RepresentationsRepository(_Repository):
    """Captured latent representations and their artifact references."""

    __slots__ = ()

    def add(self, record: RepresentationRecord) -> RepresentationRecord:
        """Insert a validated representation row.

        Raises:
            ConflictError: When the model, run or artifact does not exist.
            ValidationFailure: When the shape does not fit its column.
        """
        if not isinstance(record, RepresentationRecord):
            raise ValidationFailure(
                "representations.add requires a RepresentationRecord",
                {"value_type": type(record).__name__},
            )
        shape = _json_text(list(record.shape), field="shape")
        if len(shape) > _SHAPE_MAX_LENGTH:
            raise ValidationFailure(
                "shape exceeds the 32-character column width",
                {"field": "shape", "length": len(shape)},
            )
        params: dict[str, Any] = {
            "id": _require_uuid(record.id, field="id"),
            "model_id": _require_uuid(record.model_id, field="model_id"),
            "run_id": _require_optional_uuid(record.run_id, field="run_id"),
            "layer_index": int(record.layer_index),
            "position_strategy": record.position_strategy.value,
            "shape": shape,
            "dtype": record.dtype,
            "stats_json": _json_text(record.stats.model_dump(), field="stats_json"),
            "artifact_hash": record.artifact_hash,
            "created_at": _format_instant(record.created_at, field="created_at"),
        }
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "INSERT INTO representations (id, model_id, run_id, layer_index,"
                " position_strategy, shape, dtype, stats_json, artifact_hash, created_at)"
                " VALUES (:id, :model_id, :run_id, :layer_index, :position_strategy, :shape,"
                " :dtype, :stats_json, :artifact_hash, :created_at)"
                " RETURNING *",
                params,
            )
        assert row is not None
        return _representation_from_row(row)

    def get(self, representation_id: str) -> RepresentationRecord:
        """Return one representation.

        Raises:
            NotFoundError: When it does not exist.
        """
        identifier = _require_uuid(representation_id, field="representation_id")
        with self._repos._read() as connection:
            row = _fetch_one(connection, _REPRESENTATION_BY_ID, {"id": identifier})
        if row is None:
            raise NotFoundError(
                "representation not found",
                {"representation_id": identifier},
            )
        return _representation_from_row(row)

    def list_for_model(
        self,
        model_id: str,
        layer: int | None = None,
    ) -> list[RepresentationRecord]:
        """Return every representation of ``model_id``, optionally for one layer."""
        identifier = _require_uuid(model_id, field="model_id")
        layer_index = (
            None if layer is None else _require_int(layer, field="layer", minimum=0, maximum=64)
        )
        with self._repos._read() as connection:
            rows = _fetch_all(
                connection,
                _REPRESENTATION_FOR_MODEL,
                {"model_id": identifier, "layer_index": layer_index},
            )
        return [_representation_from_row(row) for row in rows]


class ExperimentsRepository(_Repository):
    """Frozen experiment definitions and their one-way lock."""

    __slots__ = ()

    def add(self, definition: ExperimentDefinition) -> ExperimentDefinition:
        """Insert a validated definition.

        Raises:
            ConflictError: When the slug is already registered.
        """
        if not isinstance(definition, ExperimentDefinition):
            raise ValidationFailure(
                "experiments.add requires an ExperimentDefinition",
                {"value_type": type(definition).__name__},
            )
        params = _experiment_write_params(definition)
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "INSERT INTO experiments (id, slug, title, stage, hypothesis_refs, design_json,"
                " status, created_at)"
                " VALUES (:id, :slug, :title, :stage, :hypothesis_refs, :design_json, :status,"
                " :created_at) RETURNING *",
                params,
            )
        assert row is not None
        return _experiment_from_row(row)

    def get(self, experiment_id: str) -> ExperimentDefinition:
        """Return one definition.

        Raises:
            NotFoundError: When it does not exist.
        """
        identifier = _require_uuid(experiment_id, field="experiment_id")
        with self._repos._read() as connection:
            row = _fetch_one(connection, _EXPERIMENT_BY_ID, {"id": identifier})
        if row is None:
            raise NotFoundError("experiment not found", {"experiment_id": identifier})
        return _experiment_from_row(row)

    def get_by_slug(self, slug: str) -> ExperimentDefinition:
        """Return the definition registered under ``slug``.

        Raises:
            NotFoundError: When the slug is not registered.
        """
        normalised = _require_text(
            slug,
            field="slug",
            max_length=64,
            pattern=_EXPERIMENT_SLUG,
        )
        with self._repos._read() as connection:
            row = _fetch_one(connection, _EXPERIMENT_BY_SLUG, {"slug": normalised})
        if row is None:
            raise NotFoundError("experiment not found", {"slug": normalised})
        return _experiment_from_row(row)

    def lock(self, experiment_id: str) -> ExperimentDefinition:
        """Move a ``DRAFT`` definition to ``LOCKED``.

        Locking is idempotent for an already locked definition and refused for an archived one.

        Raises:
            NotFoundError: When it does not exist.
            ConflictError: When it is already archived.
        """
        identifier = _require_uuid(experiment_id, field="experiment_id")
        with self._repos._write() as connection:
            row = _fetch_one(connection, _EXPERIMENT_BY_ID, {"id": identifier})
            if row is None:
                raise NotFoundError("experiment not found", {"experiment_id": identifier})
            current = _experiment_from_row(row)
            locked = current.lock()
            if current.status is ExperimentStatus.LOCKED:
                return current
            stored = _fetch_one(
                connection,
                "UPDATE experiments SET status = :status WHERE id = :id RETURNING *",
                {"status": locked.status.value, "id": identifier},
            )
        assert stored is not None
        return _experiment_from_row(stored)

    def list(
        self,
        limit: int = 50,
        offset: int = 0,
        status: ExperimentStatus | str | None = None,
    ) -> list[ExperimentDefinition]:
        """Return one page of definitions, newest first."""
        page_size, page_offset = _require_page(limit, offset)
        state = (
            None if status is None else _parse_enum(ExperimentStatus, status, field="status").value
        )
        with self._repos._read() as connection:
            rows = _fetch_all(
                connection,
                _EXPERIMENT_PAGE,
                {"status": state, "limit": page_size, "offset": page_offset},
            )
        return [_experiment_from_row(row) for row in rows]


class RunsRepository(_Repository):
    """Queued and finished executions with an append-only status machine."""

    __slots__ = ()

    def create(
        self,
        experiment_id: str,
        seed: int,
        config_json: str | Mapping[str, Any],
        env_json: str | Mapping[str, Any],
        manifest_hash: str,
    ) -> RunRecord:
        """Queue one run for a locked experiment.

        ``config_json`` and ``env_json`` are normalised to deterministic compact JSON before they
        are stored, so the persisted snapshot is byte-stable.

        Raises:
            NotFoundError: When the experiment does not exist.
            ConflictError: When the experiment is not ``LOCKED`` or the
                ``(experiment_id, seed, manifest_hash)`` triple already exists.
            ValidationFailure: When an input is malformed.
        """
        identifier = _require_uuid(experiment_id, field="experiment_id")
        normalised_seed = _require_int(seed, field="seed", minimum=0, maximum=2**63 - 1)
        config = _normalised_json_object(config_json, field="config_json")
        environment = _normalised_json_object(env_json, field="env_json")
        manifest = _require_hash(manifest_hash, field="manifest_hash")
        run_id = str(uuid7(self._clock))
        with self._repos._write() as connection:
            experiment_row = _fetch_one(connection, _EXPERIMENT_BY_ID, {"id": identifier})
            if experiment_row is None:
                raise NotFoundError("experiment not found", {"experiment_id": identifier})
            _experiment_from_row(experiment_row).ensure_runnable()
            row = _fetch_one(
                connection,
                "INSERT INTO runs (id, experiment_id, seed, config_json, env_json,"
                " manifest_hash, status, error, started_at, finished_at)"
                " VALUES (:id, :experiment_id, :seed, :config_json, :env_json, :manifest_hash,"
                " :status, NULL, NULL, NULL) RETURNING *",
                {
                    "id": run_id,
                    "experiment_id": identifier,
                    "seed": normalised_seed,
                    "config_json": config,
                    "env_json": environment,
                    "manifest_hash": manifest,
                    "status": RunStatus.QUEUED.value,
                },
            )
        assert row is not None
        return _run_from_row(row)

    def start(self, run_id: str) -> RunRecord:
        """Move a ``QUEUED`` run to ``RUNNING`` and stamp ``started_at``.

        Raises:
            NotFoundError: When the run does not exist.
            ConflictError: When the run is not queued.
        """
        identifier = _require_uuid(run_id, field="run_id")
        started_at = _format_instant(self._clock.now(), field="started_at")
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "UPDATE runs SET status = :status, started_at = :started_at"
                " WHERE id = :id AND status = :queued RETURNING *",
                {
                    "status": RunStatus.RUNNING.value,
                    "started_at": started_at,
                    "id": identifier,
                    "queued": RunStatus.QUEUED.value,
                },
            )
            if row is None:
                _raise_run_transition(connection, identifier, RunStatus.RUNNING)
        assert row is not None
        return _run_from_row(row)

    def finish(
        self,
        run_id: str,
        status: RunStatus | str,
        error: str | None = None,
    ) -> RunRecord:
        """Move a ``RUNNING`` run to a terminal state and stamp ``finished_at``.

        ``FAILED`` requires a bounded error text; the other terminal states must not carry one.

        Raises:
            NotFoundError: When the run does not exist.
            ConflictError: When the run is not running.
            ValidationFailure: When the terminal state or the error text is invalid.
        """
        identifier = _require_uuid(run_id, field="run_id")
        target = _parse_enum(RunStatus, status, field="status")
        if target not in RUN_STATUS_TRANSITIONS[RunStatus.RUNNING]:
            raise ValidationFailure(
                "finish accepts only SUCCEEDED, FAILED or CANCELLED",
                {"field": "status", "value": target.value},
            )
        error_text: str | None
        if target is RunStatus.FAILED:
            if error is None:
                raise ValidationFailure(
                    "a FAILED run requires an error description",
                    {"field": "error"},
                )
            error_text = _require_text(error, field="error", max_length=_ERROR_MAX_LENGTH)
        else:
            if error is not None:
                raise ValidationFailure(
                    "only a FAILED run carries an error description",
                    {"field": "error"},
                )
            error_text = None
        finished_at = _format_instant(self._clock.now(), field="finished_at")
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "UPDATE runs SET status = :status, error = :error, finished_at = :finished_at"
                " WHERE id = :id AND status = :running RETURNING *",
                {
                    "status": target.value,
                    "error": error_text,
                    "finished_at": finished_at,
                    "id": identifier,
                    "running": RunStatus.RUNNING.value,
                },
            )
            if row is None:
                _raise_run_transition(connection, identifier, target)
        assert row is not None
        return _run_from_row(row)

    def get(self, run_id: str) -> RunRecord:
        """Return one run.

        Raises:
            NotFoundError: When it does not exist.
        """
        identifier = _require_uuid(run_id, field="run_id")
        with self._repos._read() as connection:
            row = _fetch_one(connection, _RUN_BY_ID, {"id": identifier})
        if row is None:
            raise NotFoundError("run not found", {"run_id": identifier})
        return _run_from_row(row)

    def list_for_experiment(
        self,
        experiment_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[RunRecord]:
        """Return runs of one experiment in creation order."""
        identifier = _require_uuid(experiment_id, field="experiment_id")
        page_size, page_offset = _require_page(limit, offset)
        with self._repos._read() as connection:
            rows = _fetch_all(
                connection,
                _RUN_FOR_EXPERIMENT,
                {
                    "experiment_id": identifier,
                    "limit": page_size,
                    "offset": page_offset,
                },
            )
        return [_run_from_row(row) for row in rows]


def _raise_run_transition(connection: Connection, run_id: str, target: RunStatus) -> None:
    current_row = _fetch_one(connection, _RUN_BY_ID, {"id": run_id})
    if current_row is None:
        raise NotFoundError("run not found", {"run_id": run_id})
    current = _run_from_row(current_row)
    raise ConflictError(
        "illegal run status transition",
        {"run_id": run_id, "from": current.status.value, "to": target.value},
    )


class ArtifactsRepository(_Repository):
    """Content-addressed artifact registry (write-once identity, idempotent registration)."""

    __slots__ = ()

    def register(
        self,
        reference: ArtifactRef,
        producer_run_id: str | None = None,
    ) -> ArtifactRecord:
        """Register a stored artifact, or return the existing row when metadata matches.

        Re-registration is idempotent on the content hash: identical identity metadata returns the
        original row (its ``created_at`` is the first registration instant), while a differing
        ``kind``, ``media_type``, ``size_bytes``, ``path`` or ``producer_run_id`` is a conflict.

        Raises:
            ConflictError: When the hash is registered with different metadata, or the producer
                run does not exist.
            ValidationFailure: When the reference is not an :class:`ArtifactRef`.
        """
        if not isinstance(reference, ArtifactRef):
            raise ValidationFailure(
                "artifacts.register requires an ArtifactRef",
                {"value_type": type(reference).__name__},
            )
        producer = _require_optional_uuid(producer_run_id, field="producer_run_id")
        with self._repos._write() as connection:
            existing_row = _fetch_one(
                connection,
                _ARTIFACT_BY_HASH,
                {"hash": reference.hash},
            )
            if existing_row is not None:
                existing = _artifact_from_row(existing_row)
                mismatched = _artifact_metadata_mismatch(existing, reference, producer)
                if mismatched:
                    raise ConflictError(
                        "artifact is already registered with different metadata",
                        {"hash": reference.hash, "fields": mismatched},
                    )
                return existing
            row = _fetch_one(
                connection,
                "INSERT INTO artifacts (hash, kind, media_type, size_bytes, path,"
                " producer_run_id, created_at)"
                " VALUES (:hash, :kind, :media_type, :size_bytes, :path, :producer_run_id,"
                " :created_at) RETURNING *",
                {
                    "hash": reference.hash,
                    "kind": reference.kind.value,
                    "media_type": reference.media_type,
                    "size_bytes": reference.size_bytes,
                    "path": reference.path,
                    "producer_run_id": producer,
                    "created_at": _format_instant(reference.created_at, field="created_at"),
                },
            )
        assert row is not None
        return _artifact_from_row(row)

    def get(self, artifact_hash: str) -> ArtifactRecord:
        """Return one artifact by content hash.

        Raises:
            NotFoundError: When the hash is not registered.
        """
        digest = _require_hash(artifact_hash, field="hash")
        with self._repos._read() as connection:
            row = _fetch_one(connection, _ARTIFACT_BY_HASH, {"hash": digest})
        if row is None:
            raise NotFoundError("artifact not found", {"hash": digest})
        return _artifact_from_row(row)

    def list(
        self,
        kind: ArtifactKind | str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ArtifactRecord]:
        """Return one page of artifacts, optionally restricted to one kind."""
        page_size, page_offset = _require_page(limit, offset)
        selected = None if kind is None else _parse_enum(ArtifactKind, kind, field="kind").value
        with self._repos._read() as connection:
            rows = _fetch_all(
                connection,
                _ARTIFACT_PAGE,
                {"kind": selected, "limit": page_size, "offset": page_offset},
            )
        return [_artifact_from_row(row) for row in rows]


def _artifact_metadata_mismatch(
    existing: ArtifactRecord,
    reference: ArtifactRef,
    producer_run_id: str | None,
) -> list[str]:
    pairs: dict[str, tuple[object, object]] = {
        "kind": (existing.kind, reference.kind),
        "media_type": (existing.media_type, reference.media_type),
        "size_bytes": (existing.size_bytes, reference.size_bytes),
        "path": (existing.path, reference.path),
        "producer_run_id": (existing.producer_run_id, producer_run_id),
    }
    return sorted(field for field, (stored, supplied) in pairs.items() if stored != supplied)


class MessagesRepository(_Repository):
    """Persisted JCLP envelopes and their delivery state machine."""

    __slots__ = ()

    def add(
        self,
        envelope: JCLPEnvelope,
        status: MessageStatus | str = MessageStatus.QUEUED,
    ) -> MessageRecord:
        """Persist a signed envelope in ``QUEUED`` state.

        Raises:
            ValidationFailure: When the envelope is unsigned, the shape does not fit its column,
                or a status other than ``QUEUED`` is requested.
            ConflictError: When the message id or nonce already exists, or a referenced row
                (model, adapter, payload artifact) is missing.
        """
        if not isinstance(envelope, JCLPEnvelope):
            raise ValidationFailure(
                "messages.add requires a JCLPEnvelope",
                {"value_type": type(envelope).__name__},
            )
        initial = _parse_enum(MessageStatus, status, field="status")
        if initial is not MessageStatus.QUEUED:
            raise ValidationFailure(
                "a new message must be persisted as QUEUED",
                {"field": "status", "value": initial.value},
            )
        if not envelope.is_signed:
            raise ValidationFailure(
                "an unsigned envelope cannot be persisted",
                {"field": "signature"},
            )
        shape = _json_text(list(envelope.tensor_schema.shape), field="payload_shape")
        if len(shape) > _SHAPE_MAX_LENGTH:
            raise ValidationFailure(
                "payload_shape exceeds the 32-character column width",
                {"field": "payload_shape", "length": len(shape)},
            )
        assert envelope.signed_digest is not None
        assert envelope.signature is not None
        assert envelope.signer_key_id is not None
        params: dict[str, Any] = {
            "id": str(uuid7(self._clock)),
            "message_id": str(envelope.message_id),
            "protocol_version": int(envelope.protocol_version),
            "sender_id": envelope.sender_identity,
            "recipient_id": envelope.recipient_identity,
            "sender_model_id": str(envelope.sender_model_id),
            "recipient_model_id": str(envelope.recipient_model_id),
            "adapter_id": None if envelope.adapter_id is None else str(envelope.adapter_id),
            "payload_hash": envelope.payload_hash,
            "payload_shape": shape,
            "payload_dtype": envelope.tensor_schema.dtype,
            "latent_stats_json": _encode_message_context(envelope),
            "nonce": envelope.nonce,
            "issued_at": _format_instant(envelope.timestamp, field="issued_at"),
            "expires_at": _format_instant(envelope.expires_at, field="expires_at"),
            "signed_digest": envelope.signed_digest,
            "signature": envelope.signature,
            "signer_key_id": envelope.signer_key_id,
            "status": initial.value,
            "rejection_code": None,
            "created_at": _format_instant(self._clock.now(), field="created_at"),
        }
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "INSERT INTO jclp_messages (id, message_id, protocol_version, sender_id,"
                " recipient_id, sender_model_id, recipient_model_id, adapter_id, payload_hash,"
                " payload_shape, payload_dtype, latent_stats_json, nonce, issued_at, expires_at,"
                " signed_digest, signature, signer_key_id, status, rejection_code, created_at)"
                " VALUES (:id, :message_id, :protocol_version, :sender_id, :recipient_id,"
                " :sender_model_id, :recipient_model_id, :adapter_id, :payload_hash,"
                " :payload_shape, :payload_dtype, :latent_stats_json, :nonce, :issued_at,"
                " :expires_at, :signed_digest, :signature, :signer_key_id, :status,"
                " :rejection_code, :created_at)"
                " RETURNING *",
                params,
            )
        assert row is not None
        return _message_from_row(row)

    def get_by_message_id(self, message_id: str) -> MessageRecord:
        """Return one message by its envelope id.

        Raises:
            NotFoundError: When it does not exist.
        """
        identifier = _require_uuid(message_id, field="message_id")
        with self._repos._read() as connection:
            row = _fetch_one(connection, _MESSAGE_BY_MESSAGE_ID, {"message_id": identifier})
        if row is None:
            raise NotFoundError("message not found", {"message_id": identifier})
        return _message_from_row(row)

    def set_status(
        self,
        message_id: str,
        status: MessageStatus | str,
        rejection_code: str | None = None,
    ) -> MessageRecord:
        """Apply one legal status transition.

        ``REJECTED`` requires a stable rejection code; every other state forbids one.

        Raises:
            NotFoundError: When the message does not exist.
            ConflictError: When the transition is illegal.
            ValidationFailure: When the rejection code is malformed or out of place.
        """
        identifier = _require_uuid(message_id, field="message_id")
        target = _parse_enum(MessageStatus, status, field="status")
        with self._repos._write() as connection:
            row = _fetch_one(connection, _MESSAGE_BY_MESSAGE_ID, {"message_id": identifier})
            if row is None:
                raise NotFoundError("message not found", {"message_id": identifier})
            current = _message_from_row(row)
            _validate_message_transition(current.status, target, rejection_code)
            stored = _fetch_one(
                connection,
                "UPDATE jclp_messages SET status = :status, rejection_code = :rejection_code"
                " WHERE message_id = :message_id AND status = :current RETURNING *",
                {
                    "status": target.value,
                    "rejection_code": rejection_code,
                    "message_id": identifier,
                    "current": current.status.value,
                },
            )
            if stored is None:
                raise ConflictError(
                    "message status changed concurrently",
                    {"message_id": identifier},
                )
        return _message_from_row(stored)

    def list(
        self,
        status: MessageStatus | str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[MessageRecord], int]:
        """Return one page of messages plus the total count for the same filter."""
        page_size, page_offset = _require_page(limit, offset)
        state = None if status is None else _parse_enum(MessageStatus, status, field="status").value
        params: dict[str, Any] = {
            "status": state,
            "limit": page_size,
            "offset": page_offset,
        }
        with self._repos._read() as connection:
            count_row = _fetch_one(connection, _MESSAGE_COUNT, params)
            rows = _fetch_all(connection, _MESSAGE_PAGE, params)
        total = 0 if count_row is None else int(count_row["total"])
        return [_message_from_row(row) for row in rows], total


def _validate_message_transition(
    current: MessageStatus,
    target: MessageStatus,
    rejection_code: str | None,
) -> None:
    if target not in MESSAGE_STATUS_TRANSITIONS[current]:
        raise ConflictError(
            "illegal message status transition",
            {"from": current.value, "to": target.value},
        )
    if target is MessageStatus.REJECTED:
        if rejection_code is None:
            raise ValidationFailure(
                "a REJECTED message requires a rejection_code",
                {"field": "rejection_code"},
            )
        _require_text(
            rejection_code,
            field="rejection_code",
            max_length=_REJECTION_CODE_MAX_LENGTH,
            pattern=_UPPER_CODE,
        )
        return
    if rejection_code is not None:
        raise ValidationFailure(
            "rejection_code is only valid for a REJECTED message",
            {"field": "rejection_code"},
        )


class EventsRepository(_Repository):
    """Append-only, hash-chained security events."""

    __slots__ = ()

    def append(
        self,
        *,
        occurred_at: datetime,
        severity: EventSeverity | str,
        category: str,
        source: EventSource | str,
        actor_role: str,
        request_id: str,
        detail_json: str | Mapping[str, Any],
        prev_hash: str,
        entry_hash: str,
        message_id: str | None = None,
        policy_id: str | None = None,
        model_id: str | None = None,
    ) -> SecurityEvent:
        """Append one event after verifying its link and its caller-supplied hash.

        The repository does not compute the hash: the caller uses :func:`compute_event_hash` (the
        single canonical definition) and this method verifies both the digest and that
        ``prev_hash`` is the current tail (genesis ``64 * "0"`` for the first event).
        ``detail_json`` is normalised to deterministic compact JSON before hashing, so a caller
        hashing raw, differently formatted text must normalise it the same way (or pass the
        compact document this method stores).

        Raises:
            ValidationFailure: When an input is malformed.
            IntegrityError: When ``entry_hash`` does not match the canonical event hash.
            ConflictError: When ``prev_hash`` is not the tail or ``entry_hash`` already exists.
        """
        severity_value = _parse_enum(EventSeverity, severity, field="severity")
        source_value = _parse_enum(EventSource, source, field="source")
        category_value = _require_text(
            category,
            field="category",
            max_length=_CATEGORY_MAX_LENGTH,
            pattern=_UPPER_CODE,
        )
        actor = _require_text(
            actor_role,
            field="actor_role",
            max_length=_ACTOR_MAX_LENGTH,
            pattern=_ACTOR,
        )
        correlation = _require_uuid(request_id, field="request_id")
        detail = _normalised_json_object(detail_json, field="detail_json")
        if len(detail) > _DETAIL_JSON_MAX_LENGTH:
            raise ValidationFailure(
                "detail_json exceeds the evidence detail budget",
                {"field": "detail_json", "length": len(detail)},
            )
        previous = _require_hash(prev_hash, field="prev_hash")
        supplied_hash = _require_hash(entry_hash, field="entry_hash")
        occurred = _format_instant(occurred_at, field="occurred_at")
        event_fields: dict[str, Any] = {
            "occurred_at": occurred,
            "severity": severity_value.value,
            "category": category_value,
            "source": source_value.value,
            "message_id": _require_optional_uuid(message_id, field="message_id"),
            "policy_id": _require_optional_uuid(policy_id, field="policy_id"),
            "model_id": _require_optional_uuid(model_id, field="model_id"),
            "actor_role": actor,
            "request_id": correlation,
            "detail_json": detail,
        }
        expected_hash = compute_event_hash(previous, event_fields)
        if expected_hash != supplied_hash:
            raise IntegrityError(
                "security event entry_hash does not match its canonical payload",
                {"entry_hash": supplied_hash, "expected_entry_hash": expected_hash},
            )
        event_id = str(uuid7(self._clock))
        with self._repos._write() as connection:
            tail_row = _fetch_one(connection, _EVENT_TAIL, {})
            tail = AUDIT_GENESIS_HASH if tail_row is None else str(tail_row["entry_hash"])
            if previous != tail:
                raise ConflictError(
                    "security event prev_hash is not the current chain tail",
                    {"message": "chain link mismatch", "tail": tail},
                )
            duplicate = _fetch_one(
                connection,
                "SELECT entry_hash FROM security_events WHERE entry_hash = :entry_hash",
                {"entry_hash": supplied_hash},
            )
            if duplicate is not None:
                raise ConflictError(
                    "security event entry_hash is already recorded",
                    {"entry_hash": supplied_hash},
                )
            row = _fetch_one(
                connection,
                "INSERT INTO security_events (id, occurred_at, severity, category, source,"
                " message_id, policy_id, model_id, actor_role, request_id, detail_json,"
                " prev_hash, entry_hash)"
                " VALUES (:id, :occurred_at, :severity, :category, :source, :message_id,"
                " :policy_id, :model_id, :actor_role, :request_id, :detail_json, :prev_hash,"
                " :entry_hash) RETURNING *",
                {
                    "id": event_id,
                    **event_fields,
                    "prev_hash": previous,
                    "entry_hash": supplied_hash,
                },
            )
        assert row is not None
        return _event_from_row(row)

    def list(
        self,
        severity: EventSeverity | str | None = None,
        category: str | None = None,
        since: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[SecurityEvent], int]:
        """Return one page of events, newest first, plus the total for the same filter."""
        page_size, page_offset = _require_page(limit, offset)
        severity_value = (
            None
            if severity is None
            else _parse_enum(EventSeverity, severity, field="severity").value
        )
        category_value = (
            None
            if category is None
            else _require_text(
                category,
                field="category",
                max_length=_CATEGORY_MAX_LENGTH,
                pattern=_UPPER_CODE,
            )
        )
        since_value = None if since is None else _format_instant(since, field="since")
        params: dict[str, Any] = {
            "severity": severity_value,
            "category": category_value,
            "since": since_value,
            "limit": page_size,
            "offset": page_offset,
        }
        with self._repos._read() as connection:
            count_row = _fetch_one(connection, _EVENT_COUNT, params)
            rows = _fetch_all(connection, _EVENT_PAGE, params)
        total = 0 if count_row is None else int(count_row["total"])
        return [_event_from_row(row) for row in rows], total


class TrustRepository(_Repository):
    """Optimistically versioned trust postures."""

    __slots__ = ()

    def upsert(
        self,
        subject_id: str,
        subject_kind: TrustSubjectKind | str,
        score: float,
        status: TrustStatus | str,
        reason: str,
        *,
        expected_version: int | None = None,
    ) -> TrustRecord:
        """Insert a new trust state or replace an existing one under version control.

        A new subject is inserted at version 1. An existing subject requires
        ``expected_version`` to equal its current version; the replacement increments the version,
        so a stale writer gets :class:`ConflictError` instead of overwriting a newer decision.

        Raises:
            ValidationFailure: When an input is malformed or the current version is omitted.
            ConflictError: When the current version differs or a brand-new subject is upserted at
                a non-zero expected version.
        """
        subject = _require_text(subject_id, field="subject_id", max_length=64)
        kind = _parse_enum(TrustSubjectKind, subject_kind, field="subject_kind")
        normalised_score = _require_score(score, field="trust_score")
        state = _parse_enum(TrustStatus, status, field="status")
        reason_text = _require_text(reason, field="reason", max_length=_REASON_MAX_LENGTH)
        version = (
            None
            if expected_version is None
            else _require_int(
                expected_version,
                field="expected_version",
                minimum=0,
                maximum=2**31 - 1,
            )
        )
        now = _format_instant(self._clock.now(), field="updated_at")
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                _TRUST_BY_SUBJECT,
                {"subject_id": subject, "subject_kind": kind.value},
            )
            if row is None:
                if version not in (None, 0):
                    raise ConflictError(
                        "trust state does not exist at the expected version",
                        {"subject_id": subject, "expected_version": version},
                    )
                stored = _fetch_one(
                    connection,
                    "INSERT INTO trust_policies (id, subject_id, subject_kind, trust_score,"
                    " status, reason, version, updated_at)"
                    " VALUES (:id, :subject_id, :subject_kind, :trust_score, :status, :reason,"
                    " 1, :updated_at) RETURNING *",
                    {
                        "id": str(uuid7(self._clock)),
                        "subject_id": subject,
                        "subject_kind": kind.value,
                        "trust_score": normalised_score,
                        "status": state.value,
                        "reason": reason_text,
                        "updated_at": now,
                    },
                )
            else:
                current = _trust_from_row(row)
                if version is None:
                    raise ValidationFailure(
                        "expected_version is required to update an existing trust state",
                        {"field": "expected_version", "version": current.version},
                    )
                if version != current.version:
                    raise ConflictError(
                        "trust state version does not match the expected version",
                        {
                            "subject_id": subject,
                            "expected_version": version,
                            "actual_version": current.version,
                        },
                    )
                stored = _fetch_one(
                    connection,
                    "UPDATE trust_policies SET trust_score = :trust_score, status = :status,"
                    " reason = :reason, version = version + 1, updated_at = :updated_at"
                    " WHERE subject_id = :subject_id AND subject_kind = :subject_kind"
                    " AND version = :expected_version RETURNING *",
                    {
                        "trust_score": normalised_score,
                        "status": state.value,
                        "reason": reason_text,
                        "updated_at": now,
                        "subject_id": subject,
                        "subject_kind": kind.value,
                        "expected_version": version,
                    },
                )
                if stored is None:
                    raise ConflictError(
                        "trust state changed concurrently",
                        {"subject_id": subject, "expected_version": version},
                    )
        assert stored is not None
        return _trust_from_row(stored)

    def get(
        self,
        subject_id: str,
        subject_kind: TrustSubjectKind | str,
    ) -> TrustRecord:
        """Return the trust state of one subject.

        Raises:
            NotFoundError: When the subject has no trust row.
        """
        subject = _require_text(subject_id, field="subject_id", max_length=64)
        kind = _parse_enum(TrustSubjectKind, subject_kind, field="subject_kind")
        with self._repos._read() as connection:
            row = _fetch_one(
                connection,
                _TRUST_BY_SUBJECT,
                {"subject_id": subject, "subject_kind": kind.value},
            )
        if row is None:
            raise NotFoundError(
                "trust state not found",
                {"subject_id": subject, "subject_kind": kind.value},
            )
        return _trust_from_row(row)

    def list(
        self,
        status: TrustStatus | str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrustRecord]:
        """Return one page of trust states, most recently updated first."""
        page_size, page_offset = _require_page(limit, offset)
        state = None if status is None else _parse_enum(TrustStatus, status, field="status").value
        with self._repos._read() as connection:
            rows = _fetch_all(
                connection,
                _TRUST_PAGE,
                {"status": state, "limit": page_size, "offset": page_offset},
            )
        return [_trust_from_row(row) for row in rows]


class PoliciesRepository(_Repository):
    """Declarative policy rules (rule bodies are data, never executable code)."""

    __slots__ = ()

    def create(
        self,
        *,
        name: str,
        version: int,
        priority: int,
        effect: PolicyEffect | str,
        match: Mapping[str, Any],
        conditions: Mapping[str, Any] | None = None,
        enabled: bool = True,
    ) -> PolicyRecord:
        """Insert one policy rule.

        Raises:
            ValidationFailure: When an input is malformed or not JSON-serialisable.
            ConflictError: When ``(name, version)`` already exists.
        """
        normalised_name = _require_text(
            name,
            field="name",
            max_length=64,
            pattern=_SLUG,
        )
        rule_version = _require_int(version, field="version", minimum=1, maximum=2**31 - 1)
        rule_priority = _require_int(
            priority,
            field="priority",
            minimum=-(2**31),
            maximum=2**31 - 1,
        )
        rule_effect = _parse_enum(PolicyEffect, effect, field="effect")
        match_document = _normalised_json_object(match, field="match_json")
        conditions_document = _normalised_json_object(
            {} if conditions is None else conditions,
            field="conditions_json",
        )
        is_enabled = _require_bool(enabled, field="enabled")
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "INSERT INTO policies (id, name, version, priority, effect, match_json,"
                " conditions_json, enabled, created_at)"
                " VALUES (:id, :name, :version, :priority, :effect, :match_json,"
                " :conditions_json, :enabled, :created_at) RETURNING *",
                {
                    "id": str(uuid7(self._clock)),
                    "name": normalised_name,
                    "version": rule_version,
                    "priority": rule_priority,
                    "effect": rule_effect.value,
                    "match_json": match_document,
                    "conditions_json": conditions_document,
                    "enabled": 1 if is_enabled else 0,
                    "created_at": _format_instant(self._clock.now(), field="created_at"),
                },
            )
        assert row is not None
        return _policy_from_row(row)

    def get(self, policy_id: str) -> PolicyRecord:
        """Return one rule.

        Raises:
            NotFoundError: When it does not exist.
        """
        identifier = _require_uuid(policy_id, field="policy_id")
        with self._repos._read() as connection:
            row = _fetch_one(connection, _POLICY_BY_ID, {"id": identifier})
        if row is None:
            raise NotFoundError("policy not found", {"policy_id": identifier})
        return _policy_from_row(row)

    def list_enabled(self) -> list[PolicyRecord]:
        """Return every enabled rule, highest priority first."""
        with self._repos._read() as connection:
            rows = _fetch_all(connection, _POLICY_ENABLED, {})
        return [_policy_from_row(row) for row in rows]

    def list_all(self, limit: int = 500, offset: int = 0) -> list[PolicyRecord]:
        """Return one bounded page of all rules (enabled and disabled), highest priority first."""
        page_size, page_offset = _require_page(limit, offset)
        with self._repos._read() as connection:
            rows = _fetch_all(
                connection,
                "SELECT * FROM policies ORDER BY priority DESC, created_at DESC, id DESC"
                " LIMIT :limit OFFSET :offset",
                {"limit": page_size, "offset": page_offset},
            )
        return [_policy_from_row(row) for row in rows]

    def set_enabled(self, policy_id: str, enabled: bool) -> PolicyRecord:
        """Enable or disable one rule, returning the updated row.

        Raises:
            NotFoundError: When it does not exist.
            ValidationFailure: When ``enabled`` is not a boolean.
        """
        identifier = _require_uuid(policy_id, field="policy_id")
        is_enabled = _require_bool(enabled, field="enabled")
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "UPDATE policies SET enabled = :enabled WHERE id = :id RETURNING *",
                {"enabled": 1 if is_enabled else 0, "id": identifier},
            )
        if row is None:
            raise NotFoundError("policy not found", {"policy_id": identifier})
        return _policy_from_row(row)


def _require_adapter_record(record: object) -> AdapterRecord:
    """Return ``record`` when it is an :class:`AdapterRecord`, importing the entity lazily."""
    from john_connor.adapters.entity import (  # noqa: PLC0415 - breaks the package-init cycle
        AdapterRecord,
    )

    if not isinstance(record, AdapterRecord):
        raise ValidationFailure(
            "adapters.add requires an AdapterRecord",
            {"value_type": type(record).__name__},
        )
    return record


def _parse_adapter_status(value: object) -> AdapterStatus:
    """Validate an adapter status, importing the enum lazily (see the module import block)."""
    from john_connor.adapters.entity import (  # noqa: PLC0415 - breaks the package-init cycle
        AdapterStatus,
    )

    return _parse_enum(AdapterStatus, value, field="status")


class AdaptersRepository(_Repository):
    """Declarative cross-model adapters and their one-way activation."""

    __slots__ = ()

    def add(self, record: AdapterRecord) -> AdapterRecord:
        """Insert a validated adapter row.

        Raises:
            ConflictError: When the name is taken or a referenced row is missing.
        """
        adapter = _require_adapter_record(record)
        params: dict[str, Any] = {
            "id": _require_uuid(adapter.id, field="id"),
            "name": adapter.name,
            "adapter_type": adapter.adapter_type.value,
            "src_model_id": adapter.src_model_id,
            "dst_model_id": adapter.dst_model_id,
            "src_dim": adapter.src_dim,
            "dst_dim": adapter.dst_dim,
            "parameter_count": adapter.parameter_count,
            "artifact_hash": adapter.artifact_hash,
            "manifest_hash": adapter.manifest_hash,
            "train_run_id": adapter.train_run_id,
            "r2_score": adapter.r2_score,
            "baseline_delta": adapter.baseline_delta,
            "status": adapter.status.value,
            "created_at": _format_instant(adapter.created_at, field="created_at"),
        }
        with self._repos._write() as connection:
            row = _fetch_one(
                connection,
                "INSERT INTO adapters (id, name, adapter_type, src_model_id, dst_model_id,"
                " src_dim, dst_dim, parameter_count, artifact_hash, manifest_hash,"
                " train_run_id, r2_score, baseline_delta, status, created_at)"
                " VALUES (:id, :name, :adapter_type, :src_model_id, :dst_model_id, :src_dim,"
                " :dst_dim, :parameter_count, :artifact_hash, :manifest_hash, :train_run_id,"
                " :r2_score, :baseline_delta, :status, :created_at) RETURNING *",
                params,
            )
        assert row is not None
        return _adapter_from_row(row)

    def get(self, adapter_id: str) -> AdapterRecord:
        """Return one adapter.

        Raises:
            NotFoundError: When it does not exist.
        """
        identifier = _require_uuid(adapter_id, field="adapter_id")
        with self._repos._read() as connection:
            row = _fetch_one(connection, _ADAPTER_BY_ID, {"id": identifier})
        if row is None:
            raise NotFoundError("adapter not found", {"adapter_id": identifier})
        return _adapter_from_row(row)

    def list(
        self,
        status: AdapterStatus | str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AdapterRecord]:
        """Return one page of adapters, newest first."""
        page_size, page_offset = _require_page(limit, offset)
        state = None if status is None else _parse_adapter_status(status).value
        with self._repos._read() as connection:
            rows = _fetch_all(
                connection,
                _ADAPTER_PAGE,
                {"status": state, "limit": page_size, "offset": page_offset},
            )
        return [_adapter_from_row(row) for row in rows]

    def activate(self, adapter_id: str) -> AdapterRecord:
        """Promote a ``FITTED`` or ``NO_GAIN`` adapter to ``ACTIVE``.

        Activation is idempotent for an already active adapter. It requires held-out evidence
        (``r2_score`` and a positive ``baseline_delta``), which the entity also enforces.

        Raises:
            NotFoundError: When it does not exist.
            ConflictError: When the adapter is not activatable or lacks the evidence.
        """
        identifier = _require_uuid(adapter_id, field="adapter_id")
        with self._repos._write() as connection:
            row = _fetch_one(connection, _ADAPTER_BY_ID, {"id": identifier})
            if row is None:
                raise NotFoundError("adapter not found", {"adapter_id": identifier})
            current = _adapter_from_row(row)
            target = _parse_adapter_status("ACTIVE")
            activatable = {
                _parse_adapter_status("FITTED"),
                _parse_adapter_status("NO_GAIN"),
            }
            if current.status is target:
                return current
            if current.status not in activatable:
                raise ConflictError(
                    "an adapter can only be activated from FITTED or NO_GAIN",
                    {"adapter_id": identifier, "status": current.status.value},
                )
            if (
                current.r2_score is None
                or current.baseline_delta is None
                or current.baseline_delta <= 0.0
            ):
                raise ConflictError(
                    "activation requires held-out evidence that beats the identity baseline",
                    {"adapter_id": identifier},
                )
            stored = _fetch_one(
                connection,
                "UPDATE adapters SET status = :status WHERE id = :id AND status = :current"
                " RETURNING *",
                {
                    "status": target.value,
                    "id": identifier,
                    "current": current.status.value,
                },
            )
            if stored is None:
                raise ConflictError(
                    "adapter status changed concurrently",
                    {"adapter_id": identifier},
                )
        return _adapter_from_row(stored)


class AuditRepository(_Repository):
    """Append-only audit chain and its verification."""

    __slots__ = ()

    def append(
        self,
        actor: str,
        action: str,
        subject: str,
        payload_hash: str,
        occurred_at: datetime,
    ) -> AuditEntry:
        """Append one entry, allocating its sequence and linking the chain.

        The sequence number and the previous link are read and the new row is written inside the
        same ``IMMEDIATE`` transaction, so two appenders can never allocate the same sequence.

        Raises:
            ValidationFailure: When an input is malformed or contains the hash separator.
            ConflictError: When the computed ``entry_hash`` already exists.
        """
        actor_text = _require_text(
            actor,
            field="actor",
            max_length=_ACTOR_MAX_LENGTH,
            pattern=_ACTOR,
        )
        action_text = _require_text(
            action,
            field="action",
            max_length=_ACTION_MAX_LENGTH,
            pattern=_UPPER_CODE,
        )
        subject_text = _require_text(
            subject,
            field="subject",
            max_length=_SUBJECT_MAX_LENGTH,
        )
        if _HASH_SEPARATOR in subject_text:
            raise ValidationFailure(
                "subject must not contain the audit hash separator",
                {"field": "subject"},
            )
        digest = _require_hash(payload_hash, field="payload_hash")
        occurred = _format_instant(occurred_at, field="occurred_at")
        with self._repos._write() as connection:
            tail_row = _fetch_one(connection, _AUDIT_TAIL, {})
            if tail_row is None:
                seq = 1
                previous = AUDIT_GENESIS_HASH
            else:
                seq = int(tail_row["seq"]) + 1
                previous = str(tail_row["entry_hash"])
            entry_hash = _audit_entry_hash(
                seq=seq,
                occurred_at=occurred,
                actor=actor_text,
                action=action_text,
                subject=subject_text,
                payload_hash=digest,
                prev_entry_hash=previous,
            )
            row = _fetch_one(
                connection,
                "INSERT INTO audit_chain (seq, occurred_at, actor, action, subject,"
                " payload_hash, prev_entry_hash, entry_hash, signature)"
                " VALUES (:seq, :occurred_at, :actor, :action, :subject, :payload_hash,"
                " :prev_entry_hash, :entry_hash, NULL) RETURNING *",
                {
                    "seq": seq,
                    "occurred_at": occurred,
                    "actor": actor_text,
                    "action": action_text,
                    "subject": subject_text,
                    "payload_hash": digest,
                    "prev_entry_hash": previous,
                    "entry_hash": entry_hash,
                },
            )
        assert row is not None
        return _audit_from_row(row)

    def verify_chain(self) -> ChainVerification:
        """Re-read every entry and recompute the chain.

        A sequence gap, a broken ``prev_entry_hash`` link, or a recomputed hash that differs from
        the stored one sets ``first_invalid_seq`` and stops at the first failure. Verification is
        internal consistency only: an entry's optional signature is checked by the provenance
        layer, which owns the public keys.
        """
        with self._repos._read() as connection:
            rows = _fetch_all(connection, _AUDIT_SELECT, {})
        expected_prev = AUDIT_GENESIS_HASH
        expected_seq = 1
        for row in rows:
            entry = _audit_from_row(row)
            if entry.seq != expected_seq:
                return ChainVerification(
                    valid=False,
                    entries=len(rows),
                    first_invalid_seq=entry.seq,
                )
            if entry.prev_entry_hash != expected_prev:
                return ChainVerification(
                    valid=False,
                    entries=len(rows),
                    first_invalid_seq=entry.seq,
                )
            recomputed = _audit_entry_hash(
                seq=entry.seq,
                occurred_at=_format_instant(entry.occurred_at, field="occurred_at"),
                actor=entry.actor,
                action=entry.action,
                subject=entry.subject,
                payload_hash=entry.payload_hash,
                prev_entry_hash=entry.prev_entry_hash,
            )
            if recomputed != entry.entry_hash:
                return ChainVerification(
                    valid=False,
                    entries=len(rows),
                    first_invalid_seq=entry.seq,
                )
            expected_prev = entry.entry_hash
            expected_seq += 1
        return ChainVerification(valid=True, entries=len(rows), first_invalid_seq=None)

    def list_entries(self, limit: int = 100, offset: int = 0) -> list[AuditEntry]:
        """Return one page of entries in sequence order."""
        page_size, page_offset = _require_page(limit, offset)
        with self._repos._read() as connection:
            rows = _fetch_all(
                connection,
                _AUDIT_PAGE,
                {"limit": page_size, "offset": page_offset},
            )
        return [_audit_from_row(row) for row in rows]


# --------------------------------------------------------------------------------------------------
# Container
# --------------------------------------------------------------------------------------------------


class Repositories:
    """Typed repositories sharing one :class:`Database` and one injectable :class:`Clock`.

    Args:
        database: The migrated database that owns the engine.
        clock: Clock used for generated identifiers and timestamps. Defaults to
            :class:`SystemClock`; tests inject :class:`FixedClock`.
    """

    __slots__ = (
        "_clock",
        "_current",
        "_database",
        "adapters",
        "artifacts",
        "audit",
        "events",
        "experiments",
        "messages",
        "models",
        "policies",
        "representations",
        "runs",
        "trust",
    )

    _clock: Clock
    _current: ContextVar[Connection | None]
    _database: Database
    adapters: AdaptersRepository
    artifacts: ArtifactsRepository
    audit: AuditRepository
    events: EventsRepository
    experiments: ExperimentsRepository
    messages: MessagesRepository
    models: ModelsRepository
    policies: PoliciesRepository
    representations: RepresentationsRepository
    runs: RunsRepository
    trust: TrustRepository

    def __init__(self, database: Database, *, clock: Clock | None = None) -> None:
        self._database = database
        self._clock = SystemClock() if clock is None else clock
        self._current = ContextVar(
            f"john_connor.repositories.{id(self)}",
            default=None,
        )
        self.models = ModelsRepository(self)
        self.representations = RepresentationsRepository(self)
        self.experiments = ExperimentsRepository(self)
        self.runs = RunsRepository(self)
        self.artifacts = ArtifactsRepository(self)
        self.messages = MessagesRepository(self)
        self.events = EventsRepository(self)
        self.trust = TrustRepository(self)
        self.policies = PoliciesRepository(self)
        self.adapters = AdaptersRepository(self)
        self.audit = AuditRepository(self)

    @property
    def database(self) -> Database:
        """The database this container is bound to."""
        return self._database

    @property
    def clock(self) -> Clock:
        """The injected clock used by every repository."""
        return self._clock

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[Connection]:
        """Run several repository calls inside one transaction.

        A nested call (including every repository method invoked inside the block) joins this
        transaction. Nesting is tracked per container: a second :class:`Repositories` instance
        over the same database waits on the writer lock like any other connection, because it
        cannot know that the lock is held by its own process. Exceptions propagate and roll the
        whole unit back; nothing is committed until the block exits normally.

        Args:
            write: Take the write lock up front (default). Pass ``False`` for a read-only unit.
        """
        with self._write() if write else self._read() as connection:
            yield connection

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[Connection]:
        try:
            with self._database.transaction(write=write) as connection:
                token = self._current.set(connection)
                try:
                    yield connection
                finally:
                    self._current.reset(token)
        except (SQLAlchemyError, sqlite3.Error) as exc:
            raise _translate_database_error(exc) from exc

    @contextmanager
    def _read(self) -> Iterator[Connection]:
        current = self._current.get()
        if current is not None:
            yield current
            return
        with self._transaction(write=False) as connection:
            yield connection

    @contextmanager
    def _write(self) -> Iterator[Connection]:
        current = self._current.get()
        if current is not None:
            yield current
            return
        with self._transaction(write=True) as connection:
            yield connection

    def __repr__(self) -> str:
        return f"Repositories(url={self._database.url!r})"
