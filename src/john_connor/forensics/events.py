"""Normalised security events and the append-only event-chain writer.

A security event is *evidence*: it is written once, it is linked to the previous event by a
SHA-256 chain, and it can never be updated or deleted (``security_events`` carries ``BEFORE UPDATE``
and ``BEFORE DELETE`` triggers in ``storage/tables.py``). This module owns the two operations that
make that possible without ever inventing a second hash definition:

* :class:`SecurityEventDraft` - a frozen, bounded, redaction-aware description of an event. It holds
  no payload bytes, no tensor contents and no secret; :func:`normalise_detail` enforces that at the
  boundary by truncating strings, capping keys/items/depth, redacting secret-looking names and
  replacing opaque objects with their type name.
* :func:`append_event` - appends exactly one row inside an explicit write transaction. It reads the
  current chain tail, computes ``entry_hash`` with the canonical
  :func:`john_connor.storage.repositories.compute_event_hash` definition, and delegates the atomic
  link check to :meth:`EventsRepository.append`. If a concurrent writer moves the tail between the
  read and the write, the conflict is retried a bounded number of times instead of silently
  producing a broken chain.
* :func:`classify_exception` - maps a typed domain failure to a draft, so a rejection can never be
  swallowed without evidence.

Layering
--------
The canonical event-hash definition lives in the storage layer (one definition, used by both the
writer and the verifier). It is imported lazily inside :func:`_default_event_hash` so that importing
this module - which the defense package does at import time - does not pull SQLAlchemy into the
defense import graph. The hash itself is never re-implemented here: a second implementation would be
the fastest way to make two chains disagree.

Genesis
-------
The first event's ``prev_hash`` is 64 zero characters, exactly the audit chain's genesis value. The
constant is restated as :data:`EVENT_GENESIS_HASH` (importing the storage constant at module scope
would create the layering edge described above) and a unit test asserts both values stay equal.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Final, Literal, Protocol, runtime_checkable

from john_connor.core.clock import Clock
from john_connor.core.errors import (
    SEVERITIES,
    ConflictError,
    IntegrityError,
    JCError,
    NotFoundError,
    ProtocolError,
    ResourceLimitError,
    SecurityViolation,
    Severity,
    ValidationFailure,
)
from john_connor.core.ids import uuid7
from john_connor.models.entities import require_canonical_uuid, require_utc_datetime
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.nonce import (
    EnvelopeExpired,
    InvalidWindow,
    LifetimeTooLong,
    ReplayDetected,
    TimestampSkew,
    UnsupportedProtocolVersion,
)

__all__ = [
    "DEFAULT_ACTOR_ROLE",
    "EVENT_GENESIS_HASH",
    "EVENT_SOURCES",
    "MAX_DETAIL_CHARS",
    "MAX_DETAIL_DEPTH",
    "MAX_DETAIL_ITEMS",
    "MAX_DETAIL_KEYS",
    "MAX_DETAIL_STRING",
    "EventRepositories",
    "EventSourceName",
    "SecurityEventDraft",
    "SecurityEventRecord",
    "append_event",
    "classify_exception",
    "normalise_detail",
]

#: ``prev_hash`` of the first event: 64 zero characters (mirrors ``AUDIT_GENESIS_HASH``).
EVENT_GENESIS_HASH: Final[str] = "0" * 64

#: The origin subsystems admitted by ``security_events.source``.
EventSourceName = Literal["api", "pipeline", "loader", "forensics", "policy", "trust"]

#: Every legal ``source`` value, in the order documented by ``ARCHITECTURE.md §3``.
EVENT_SOURCES: Final[tuple[EventSourceName, ...]] = (
    "api",
    "pipeline",
    "loader",
    "forensics",
    "policy",
    "trust",
)

#: Default attribution for evidence emitted by the defense layer.
DEFAULT_ACTOR_ROLE: Final[str] = "system:verifier"

#: Hard ceiling on the serialised ``detail_json`` payload (bytes are characters here: UTF-8 JSON).
MAX_DETAIL_CHARS: Final[int] = 4096

#: Maximum number of top-level detail keys retained.
MAX_DETAIL_KEYS: Final[int] = 24

#: Maximum number of items retained from one sequence value.
MAX_DETAIL_ITEMS: Final[int] = 16

#: Maximum length of one retained string value.
MAX_DETAIL_STRING: Final[int] = 256

#: Maximum nesting depth retained; deeper containers are replaced by a placeholder.
MAX_DETAIL_DEPTH: Final[int] = 3

#: Maximum attempts to append when a concurrent writer moves the chain tail.
_TAIL_ATTEMPTS: Final[int] = 3

_REDACTED: Final[str] = "[redacted]"
_UPPER_CODE: Final[re.Pattern[str]] = re.compile(r"[A-Z][A-Z0-9_]{0,47}")
_ACTOR: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_.:-]{0,63}")
_SENSITIVE_KEY: Final[re.Pattern[str]] = re.compile(
    r"(secret|token|password|passwd|credential|private|api_?key)",
)
_CONTROL_CHARS: Final[dict[int, int]] = {
    code: 0x20 for code in range(0x20) if chr(code) not in "\n\t"
}
_DELETE_CONTROL_CHARS: Final[dict[int, None]] = dict.fromkeys([0x7F], None)


@runtime_checkable
class SecurityEventRecord(Protocol):
    """The persisted shape of one ``security_events`` row (read-only structural view)."""

    @property
    def id(self) -> str:
        """Row id (UUIDv7)."""
        ...

    @property
    def occurred_at(self) -> datetime:
        """UTC instant the event was recorded."""
        ...

    @property
    def severity(self) -> str:
        """One of ``LOW``/``MEDIUM``/``HIGH``/``CRITICAL``."""
        ...

    @property
    def category(self) -> str:
        """Stable machine category (a rejection code or a documented event category)."""
        ...

    @property
    def source(self) -> str:
        """Origin subsystem."""
        ...

    @property
    def message_id(self) -> str | None:
        """Referenced ``jclp_messages.id``, when known."""
        ...

    @property
    def policy_id(self) -> str | None:
        """Referenced ``policies.id``, when known."""
        ...

    @property
    def model_id(self) -> str | None:
        """Referenced ``models.id``, when known."""
        ...

    @property
    def actor_role(self) -> str:
        """Attribution of the emitting subsystem."""
        ...

    @property
    def request_id(self) -> str:
        """Correlation id shared with structured logs."""
        ...

    @property
    def detail_json(self) -> str:
        """Bounded, redacted JSON detail document."""
        ...

    @property
    def prev_hash(self) -> str:
        """Previous event's ``entry_hash`` (64 zeros for the first event)."""
        ...

    @property
    def entry_hash(self) -> str:
        """This event's chain hash."""
        ...


class EventsRepositoryLike(Protocol):
    """The append-only event repository surface used by :func:`append_event`."""

    def append(
        self,
        *,
        occurred_at: datetime,
        severity: str,
        category: str,
        source: str,
        actor_role: str,
        request_id: str,
        detail_json: str,
        prev_hash: str,
        entry_hash: str,
        message_id: str | None = None,
        policy_id: str | None = None,
        model_id: str | None = None,
    ) -> SecurityEventRecord:
        """Append one event after verifying its link and its caller-supplied hash."""
        ...

    def list(
        self,
        severity: str | None = None,
        category: str | None = None,
        since: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[Sequence[SecurityEventRecord], int]:
        """Return one page of events, newest first, plus the total for the same filter."""
        ...


class EventRepositories(Protocol):
    """The repository container surface required to append evidence."""

    @property
    def events(self) -> EventsRepositoryLike:
        """Append-only, hash-chained security events."""
        ...

    def transaction(self, *, write: bool = True) -> AbstractContextManager[Any]:
        """Open one explicit transaction; nested repository calls join it."""
        ...


#: Canonical event-hash function: ``(prev_hash, hashable event fields) -> entry_hash``.
type EventHashComputer = Callable[[str, Mapping[str, Any]], str]


@dataclass(frozen=True, slots=True)
class SecurityEventDraft:
    """A frozen description of one security event, before it is linked into the chain.

    Args:
        severity: One of the four documented severities.
        category: Stable machine category, an uppercase code of at most 48 characters.
        detail: Bounded, redacted structured context. Never tensor contents or secrets.
        source: Origin subsystem (default ``pipeline``).
        actor_role: Attributed emitter, ``role[:subject]`` (default ``system:verifier``).
        request_id: Optional correlation id; a UUIDv7 is minted when omitted.
        message_id: Optional canonical UUID of a persisted ``jclp_messages`` row.
        policy_id: Optional canonical UUID of a matched policy row.
        model_id: Optional canonical UUID of a referenced model row.

    Raises:
        ValidationFailure: When a field is malformed or outside its documented domain.
    """

    severity: Severity
    category: str
    detail: Mapping[str, object] = field(default_factory=dict)
    source: EventSourceName = "pipeline"
    actor_role: str = DEFAULT_ACTOR_ROLE
    request_id: str | None = None
    message_id: str | None = None
    policy_id: str | None = None
    model_id: str | None = None

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValidationFailure(
                "event severity must be one of LOW, MEDIUM, HIGH, CRITICAL",
                {"field": "severity", "value": str(self.severity)},
            )
        if _UPPER_CODE.fullmatch(self.category) is None:
            raise ValidationFailure(
                "event category must be an uppercase code of at most 48 characters",
                {"field": "category", "length": len(self.category)},
            )
        if self.source not in EVENT_SOURCES:
            raise ValidationFailure(
                "event source must be a documented subsystem",
                {"field": "source", "allowed": list(EVENT_SOURCES)},
            )
        if _ACTOR.fullmatch(self.actor_role) is None:
            raise ValidationFailure(
                "event actor_role must match [a-z][a-z0-9_.:-]{0,63}",
                {"field": "actor_role"},
            )
        if not isinstance(self.detail, Mapping):
            raise ValidationFailure(
                "event detail must be a mapping",
                {"field": "detail", "value_type": type(self.detail).__name__},
            )
        if self.request_id is not None:
            require_canonical_uuid(self.request_id, field="request_id")
        for name in ("message_id", "policy_id", "model_id"):
            value = getattr(self, name)
            if value is not None:
                require_canonical_uuid(value, field=name)
        object.__setattr__(self, "detail", dict(self.detail))


def normalise_detail(detail: Mapping[str, object]) -> str:
    """Return the bounded, redacted, deterministic JSON text stored in ``detail_json``.

    The document is encoded exactly as the repository re-encodes it (sorted keys, no whitespace,
    UTF-8, no NaN/infinity), so the text hashed here is the text persisted. Strings are truncated
    to :data:`MAX_DETAIL_STRING` characters, at most :data:`MAX_DETAIL_KEYS` keys and
    :data:`MAX_DETAIL_ITEMS` items are retained per container, nesting stops at
    :data:`MAX_DETAIL_DEPTH`, secret-looking keys are replaced by ``"[redacted]"``, and an opaque
    object is rendered as ``"<type>"`` rather than ``repr()`` (whose output can leak contents). A
    document that still exceeds :data:`MAX_DETAIL_CHARS` is replaced by a small truncation marker.

    Raises:
        ValidationFailure: When ``detail`` is not a mapping.
    """
    if not isinstance(detail, Mapping):
        raise ValidationFailure(
            "event detail must be a mapping",
            {"field": "detail", "value_type": type(detail).__name__},
        )
    cleaned = _clean_value(detail, depth=0)
    try:
        text = _dumps(cleaned)
    except (TypeError, ValueError):
        text = _dumps({"detail_unavailable": True})
    if len(text) > MAX_DETAIL_CHARS:
        text = _dumps({"detail_truncated": True, "detail_bytes": len(text)})
    return text


def append_event(
    repositories: EventRepositories,
    draft: SecurityEventDraft,
    clock: Clock,
    *,
    compute_hash: EventHashComputer | None = None,
) -> SecurityEventRecord:
    """Append exactly one security event, linked to the current chain tail.

    The tail read, the ``entry_hash`` computation and the insert happen inside one write
    transaction, so the row cannot interleave with another appender in this process. The repository
    still re-verifies the hash and the link: this function never weakens that check, it only spares
    the caller from duplicating the canonical definition. If the tail moves between the read and the
    insert (another process won the writer lock), the append is retried up to
    :data:`_TAIL_ATTEMPTS` times; any other conflict propagates unchanged.

    Args:
        repositories: Repository container exposing ``events`` and ``transaction``.
        draft: The validated event description.
        clock: Injected UTC clock; supplies ``occurred_at`` and the fallback request id.
        compute_hash: Optional canonical event-hash function. Defaults to the storage layer's
            :func:`compute_event_hash` (imported lazily), which is the single source of truth.

    Returns:
        The persisted :class:`SecurityEventRecord`.

    Raises:
        ValidationFailure: When a draft field or the clock output is malformed.
        ConflictError: When an unrelated constraint conflicts, or the tail keeps moving.
        IntegrityError: When the repository recomputes a different hash (never expected).
    """
    if not isinstance(draft, SecurityEventDraft):
        raise ValidationFailure(
            "append_event requires a SecurityEventDraft",
            {"field": "draft", "value_type": type(draft).__name__},
        )
    if not isinstance(clock, Clock):
        raise ValidationFailure(
            "append_event requires a Clock",
            {"field": "clock", "value_type": type(clock).__name__},
        )
    occurred_at = require_utc_datetime(clock.now(), field="occurred_at")
    request_id = str(uuid7(clock)) if draft.request_id is None else draft.request_id
    detail_json = normalise_detail(draft.detail)
    event_fields: dict[str, Any] = {
        "occurred_at": _format_instant(occurred_at),
        "severity": draft.severity,
        "category": draft.category,
        "source": draft.source,
        "message_id": draft.message_id,
        "policy_id": draft.policy_id,
        "model_id": draft.model_id,
        "actor_role": draft.actor_role,
        "request_id": request_id,
        "detail_json": detail_json,
    }
    hasher = _default_event_hash if compute_hash is None else compute_hash
    for attempt in range(1, _TAIL_ATTEMPTS + 1):
        try:
            with repositories.transaction():
                prev_hash = _tail_hash(repositories)
                entry_hash = hasher(prev_hash, event_fields)
                return repositories.events.append(
                    occurred_at=occurred_at,
                    severity=draft.severity,
                    category=draft.category,
                    source=draft.source,
                    actor_role=draft.actor_role,
                    request_id=request_id,
                    detail_json=detail_json,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                    message_id=draft.message_id,
                    policy_id=draft.policy_id,
                    model_id=draft.model_id,
                )
        except ConflictError as exc:
            if attempt == _TAIL_ATTEMPTS or not _is_tail_conflict(exc):
                raise
    raise AssertionError("unreachable: the append loop returns or raises")  # pragma: no cover


def classify_exception(exc: BaseException) -> SecurityEventDraft:
    """Return the evidence draft for a typed domain failure.

    Replay and signature/tamper failures are graded by impact (``MEDIUM`` for a replay attempt,
    ``HIGH`` for signature and integrity failures) because the severity is part of the operator's
    triage contract (``SECURITY_MODEL.md §5``). An unclassified typed failure is recorded at
    ``MEDIUM`` under ``INTERNAL_ERROR``; a non-domain exception is recorded at ``HIGH`` so an
    unexpected crash in a verification path still leaves evidence.

    Args:
        exc: The exception to classify.

    Returns:
        A :class:`SecurityEventDraft` describing the failure. Never includes a traceback, a path, a
        payload or a secret.

    Raises:
        ValidationFailure: When ``exc`` is not an exception instance.
    """
    if not isinstance(exc, BaseException):
        raise ValidationFailure(
            "classify_exception requires an exception instance",
            {"field": "exc", "value_type": type(exc).__name__},
        )
    detail = _error_detail(exc)
    if isinstance(exc, ReplayDetected):
        return SecurityEventDraft(
            severity="MEDIUM",
            category=RejectionCode.NONCE_REPLAY.value,
            detail=detail,
            source="forensics",
        )
    if isinstance(exc, SecurityViolation):
        return SecurityEventDraft(
            severity=exc.severity,
            category=_security_violation_category(exc),
            detail=detail,
            source="forensics",
        )
    for error_type, severity, category in _CLASSIFICATION_TABLE:
        if isinstance(exc, error_type):
            return SecurityEventDraft(
                severity=severity,
                category=category,
                detail=detail,
                source="forensics",
            )
    return SecurityEventDraft(
        severity="HIGH",
        category="INTERNAL_ERROR",
        detail=detail,
        source="forensics",
    )


# --------------------------------------------------------------------------------------------------
# Classification tables
# --------------------------------------------------------------------------------------------------

_CLASSIFICATION_TABLE: Final[tuple[tuple[type[BaseException], Severity, str], ...]] = (
    (
        UnsupportedProtocolVersion,
        "LOW",
        RejectionCode.VERSION_UNSUPPORTED.value,
    ),
    (LifetimeTooLong, "LOW", RejectionCode.SCHEMA_INVALID.value),
    (InvalidWindow, "LOW", RejectionCode.SCHEMA_INVALID.value),
    (EnvelopeExpired, "MEDIUM", RejectionCode.EXPIRED.value),
    (TimestampSkew, "MEDIUM", RejectionCode.TIMESTAMP_SKEW.value),
    (IntegrityError, "HIGH", "ARTIFACT_CORRUPTION"),
    (ResourceLimitError, "LOW", RejectionCode.SIZE_LIMIT.value),
    (ValidationFailure, "LOW", RejectionCode.SCHEMA_INVALID.value),
    (NotFoundError, "MEDIUM", RejectionCode.CONTEXT_UNKNOWN.value),
    (ProtocolError, "MEDIUM", RejectionCode.SCHEMA_INVALID.value),
    (ConflictError, "MEDIUM", RejectionCode.SCHEMA_INVALID.value),
    (JCError, "MEDIUM", "INTERNAL_ERROR"),
)


def _security_violation_category(exc: SecurityViolation) -> str:
    """Return the rejection category of a security violation, or a generic deny category."""
    candidate = getattr(exc, "rejection_code", None)
    if isinstance(candidate, RejectionCode):
        return candidate.value
    if isinstance(candidate, str) and _UPPER_CODE.fullmatch(candidate) is not None:
        return candidate
    return RejectionCode.POLICY_DENY.value


def _error_detail(exc: BaseException) -> dict[str, object]:
    """Return bounded, path-free context for a caught exception.

    ``JCError.details`` is deliberately not copied: it can carry a file path or a rejected field
    value, and evidence must not become a disclosure channel.
    """
    detail: dict[str, object] = {"error_type": type(exc).__name__}
    code = getattr(exc, "code", None)
    if isinstance(code, str):
        detail["error_code"] = code
    message = getattr(exc, "message", None)
    if isinstance(message, str):
        detail["message"] = message
    return detail


# --------------------------------------------------------------------------------------------------
# Chain helpers
# --------------------------------------------------------------------------------------------------


def _tail_hash(repositories: EventRepositories) -> str:
    """Return the current chain tail, or the genesis hash for an empty chain.

    ``EventsRepository.list`` orders by ``(occurred_at DESC, id DESC)``. Every event written through
    :func:`append_event` uses the injected clock, so the newest row is also the chain tail in
    practice; the repository re-checks the link and :func:`append_event` retries on a mismatch, so a
    clock that went backwards cannot corrupt the chain - it can only cost a retry.
    """
    events, _total = repositories.events.list(limit=1, offset=0)
    for event in events:
        return event.entry_hash
    return EVENT_GENESIS_HASH


def _is_tail_conflict(exc: ConflictError) -> bool:
    """Return whether ``exc`` is the repository's chain-link conflict."""
    return exc.details.get("message") == "chain link mismatch"


def _default_event_hash(prev_hash: str, event: Mapping[str, Any]) -> str:
    """Compute ``entry_hash`` with the storage layer's canonical definition (imported lazily)."""
    from john_connor.storage.repositories import (  # noqa: PLC0415 - keeps SQLAlchemy out of import
        compute_event_hash,
    )

    return compute_event_hash(prev_hash, event)


# --------------------------------------------------------------------------------------------------
# Detail redaction and encoding
# --------------------------------------------------------------------------------------------------


def _clean_mapping(value: Mapping[object, object], *, depth: int) -> dict[str, object]:
    """Return a bounded, redacted copy of one mapping."""
    cleaned: dict[str, object] = {}
    for key, item in value.items():
        if len(cleaned) >= MAX_DETAIL_KEYS:
            break
        name = key if isinstance(key, str) else f"<{type(key).__name__}>"
        name = _clean_text(name)[:64]
        if _SENSITIVE_KEY.search(name.lower()) is not None:
            cleaned[name] = _REDACTED
            continue
        cleaned[name] = _clean_value(item, depth=depth + 1)
    return cleaned


def _clean_value(value: object, *, depth: int) -> object:
    """Return a JSON-safe, bounded rendering of one detail value."""
    if value is None or isinstance(value, (bool, int)):
        cleaned: object = value
    elif isinstance(value, str):
        cleaned = _clean_text(value)
    elif isinstance(value, float):
        cleaned = value if math.isfinite(value) else "<non-finite float>"
    elif isinstance(value, Mapping):
        cleaned = (
            "<mapping omitted>" if depth >= MAX_DETAIL_DEPTH else _clean_mapping(value, depth=depth)
        )
    elif isinstance(value, (list, tuple, set, frozenset)):
        cleaned = (
            "<sequence omitted>"
            if depth >= MAX_DETAIL_DEPTH
            else [_clean_value(item, depth=depth + 1) for item in list(value)[:MAX_DETAIL_ITEMS]]
        )
    elif isinstance(value, (bytes, bytearray, memoryview)):
        cleaned = f"<{len(bytes(value))} bytes>"
    else:
        cleaned = f"<{type(value).__name__}>"
    return cleaned


def _clean_text(value: str) -> str:
    """Return ``value`` truncated to the detail string budget and stripped of control characters."""
    sanitised = value.translate(_CONTROL_CHARS).translate(_DELETE_CONTROL_CHARS)
    if len(sanitised) <= MAX_DETAIL_STRING:
        return sanitised
    return f"{sanitised[:MAX_DETAIL_STRING]}..."


def _dumps(value: object) -> str:
    """Encode ``value`` exactly as the repository re-encodes a detail document."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _format_instant(value: datetime) -> str:
    """Return the fixed-width UTC instant text the repository hashes."""
    return value.astimezone(UTC).isoformat(timespec="microseconds")
