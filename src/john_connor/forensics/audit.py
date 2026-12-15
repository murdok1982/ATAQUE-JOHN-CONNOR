"""Audit-chain service: append decisions, verify the chain, export evidence slices.

The audit chain is the platform's tamper-evident decision log. It is append-only at three levels:

1. the database rejects ``UPDATE`` and ``DELETE`` on ``audit_chain`` with ``BEFORE`` triggers
   (``storage/tables.py``);
2. :meth:`AuditRepository.append` allocates ``seq``, reads the previous head and writes the new row
   inside one ``IMMEDIATE`` transaction, so two appenders cannot fork the chain;
3. :meth:`AuditService.verify` re-reads every row and recomputes the whole chain, reporting the
   first ``seq`` whose link or hash no longer matches. That is detection, not prevention: an
   operator with filesystem write access can drop a trigger (``SECURITY_MODEL.md §10``, AC-8), and
   the verifier is what makes the edit evident.

This module adds no I/O of its own. It is the thin application seam over the repository: it supplies
the injected clock, validates the instants it is given, and renders exported entries as plain
dictionaries (hashes included) so a future bundle writer can serialise them without importing the
storage value objects. Writing bundle files is deliberately out of scope here.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Final, Protocol, runtime_checkable

from john_connor.core.clock import Clock
from john_connor.core.errors import ValidationFailure
from john_connor.models.entities import require_utc_datetime

__all__ = [
    "EXPORT_FIELDS",
    "AuditEntryRecord",
    "AuditRepositories",
    "AuditService",
    "ChainVerificationRecord",
]

#: Keys present in every exported audit entry, in stable order.
EXPORT_FIELDS: Final[tuple[str, ...]] = (
    "seq",
    "occurred_at",
    "actor",
    "action",
    "subject",
    "payload_hash",
    "prev_entry_hash",
    "entry_hash",
    "signature",
)

#: Page size used while walking the chain; the repository caps a page at 1000 rows.
_EXPORT_PAGE_SIZE: Final[int] = 500


@runtime_checkable
class AuditEntryRecord(Protocol):
    """The persisted shape of one ``audit_chain`` row (read-only structural view)."""

    @property
    def seq(self) -> int:
        """Monotonic sequence number starting at 1."""
        ...

    @property
    def occurred_at(self) -> datetime:
        """UTC instant the entry was recorded."""
        ...

    @property
    def actor(self) -> str:
        """``role:subject`` attribution."""
        ...

    @property
    def action(self) -> str:
        """Stable action code."""
        ...

    @property
    def subject(self) -> str:
        """Target entity id."""
        ...

    @property
    def payload_hash(self) -> str:
        """SHA-256 of the audited payload or decision."""
        ...

    @property
    def prev_entry_hash(self) -> str:
        """Previous entry's hash (64 zeros for the genesis entry)."""
        ...

    @property
    def entry_hash(self) -> str:
        """This entry's hash."""
        ...

    @property
    def signature(self) -> str | None:
        """Optional Ed25519 signature over ``entry_hash``."""
        ...


@runtime_checkable
class ChainVerificationRecord(Protocol):
    """The outcome of recomputing the whole audit chain."""

    @property
    def valid(self) -> bool:
        """Whether every link and hash recomputed correctly."""
        ...

    @property
    def entries(self) -> int:
        """Number of rows examined."""
        ...

    @property
    def first_invalid_seq(self) -> int | None:
        """First sequence number that failed verification, or ``None`` when valid."""
        ...


@runtime_checkable
class AuditRepositoryLike(Protocol):
    """The audit repository surface used by :class:`AuditService`."""

    def append(
        self,
        actor: str,
        action: str,
        subject: str,
        payload_hash: str,
        occurred_at: datetime,
    ) -> AuditEntryRecord:
        """Append one entry, allocating its sequence and linking the chain."""
        ...

    def verify_chain(self) -> ChainVerificationRecord:
        """Re-read every entry and recompute the chain."""
        ...

    def list_entries(self, limit: int = 100, offset: int = 0) -> list[AuditEntryRecord]:
        """Return one page of entries in sequence order."""
        ...


class AuditRepositories(Protocol):
    """The repository container surface required by :class:`AuditService`."""

    @property
    def audit(self) -> AuditRepositoryLike:
        """Append-only audit chain."""
        ...


class AuditService:
    """Application seam over the append-only audit chain.

    Args:
        repositories: Repository container exposing ``audit``.
        clock: Injected UTC clock; every entry timestamp derives from it.

    Raises:
        ValidationFailure: When an argument does not satisfy its documented contract.
    """

    __slots__ = ("_clock", "_repositories")

    def __init__(self, repositories: AuditRepositories, clock: Clock) -> None:
        if not isinstance(clock, Clock):
            raise ValidationFailure(
                "AuditService requires a Clock",
                {"field": "clock", "value_type": type(clock).__name__},
            )
        if not isinstance(getattr(repositories, "audit", None), AuditRepositoryLike):
            raise ValidationFailure(
                "AuditService requires a repository container exposing the audit chain",
                {"field": "repositories", "value_type": type(repositories).__name__},
            )
        self._repositories = repositories
        self._clock = clock

    def record(
        self,
        actor: str,
        action: str,
        subject: str,
        payload_hash: str,
    ) -> AuditEntryRecord:
        """Append one audit entry and return the persisted row.

        Validation of ``actor``, ``action``, ``subject`` and ``payload_hash`` is owned by the
        repository, which knows the column widths and the hash separator rule; this method only
        supplies the injected clock so the timestamp is reproducible in tests and in the manifest.

        Raises:
            ValidationFailure: When an argument violates the repository contract.
            ConflictError: When the computed ``entry_hash`` already exists.
        """
        occurred_at = require_utc_datetime(self._clock.now(), field="occurred_at")
        return self._repositories.audit.append(actor, action, subject, payload_hash, occurred_at)

    def verify(self) -> ChainVerificationRecord:
        """Recompute the whole chain and return the first invalid ``seq`` when it is broken."""
        return self._repositories.audit.verify_chain()

    def export_entries(
        self,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Return the audited entries inside ``[since, until]`` as plain dictionaries.

        Entries are returned in sequence order, each carrying both hashes, so a consumer can
        re-verify the chain without reading the database. The bounds are inclusive and may be
        omitted; an inverted window is a validation failure rather than an empty result.

        Raises:
            ValidationFailure: When a bound is naive, not UTC, or ``until < since``.
        """
        lower = None if since is None else require_utc_datetime(since, field="since")
        upper = None if until is None else require_utc_datetime(until, field="until")
        if lower is not None and upper is not None and upper < lower:
            raise ValidationFailure(
                "until must not precede since",
                {
                    "field": "until",
                    "since": lower.isoformat(),
                    "until": upper.isoformat(),
                },
            )
        exported: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = self._repositories.audit.list_entries(
                limit=_EXPORT_PAGE_SIZE,
                offset=offset,
            )
            for entry in page:
                instant = entry.occurred_at.astimezone(UTC)
                if lower is not None and instant < lower:
                    continue
                if upper is not None and instant > upper:
                    continue
                exported.append(_entry_document(entry, instant))
            offset += len(page)
            if len(page) < _EXPORT_PAGE_SIZE:
                return exported


def _entry_document(entry: AuditEntryRecord, instant: datetime) -> dict[str, Any]:
    """Return one exported entry as an ordered, JSON-ready document."""
    return {
        "seq": int(entry.seq),
        "occurred_at": instant.isoformat(timespec="microseconds"),
        "actor": entry.actor,
        "action": entry.action,
        "subject": entry.subject,
        "payload_hash": entry.payload_hash,
        "prev_entry_hash": entry.prev_entry_hash,
        "entry_hash": entry.entry_hash,
        "signature": entry.signature,
    }
