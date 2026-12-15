"""Append-only hash-chained audit log and verifiable evidence bundles."""

from __future__ import annotations

from john_connor.forensics.audit import (
    EXPORT_FIELDS,
    AuditEntryRecord,
    AuditRepositories,
    AuditService,
    ChainVerificationRecord,
)
from john_connor.forensics.events import (
    DEFAULT_ACTOR_ROLE,
    EVENT_GENESIS_HASH,
    EVENT_SOURCES,
    MAX_DETAIL_CHARS,
    EventRepositories,
    EventSourceName,
    SecurityEventDraft,
    SecurityEventRecord,
    append_event,
    classify_exception,
    normalise_detail,
)

__all__ = [
    "DEFAULT_ACTOR_ROLE",
    "EVENT_GENESIS_HASH",
    "EVENT_SOURCES",
    "EXPORT_FIELDS",
    "MAX_DETAIL_CHARS",
    "AuditEntryRecord",
    "AuditRepositories",
    "AuditService",
    "ChainVerificationRecord",
    "EventRepositories",
    "EventSourceName",
    "SecurityEventDraft",
    "SecurityEventRecord",
    "append_event",
    "classify_exception",
    "normalise_detail",
]
