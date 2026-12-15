"""Self-contained forensic evidence bundles and offline verification (REQ-37, AC-31/35).

An exported bundle is a directory containing exactly two files:

``payload.json``
    Canonical, sorted-key JSON with the audit-chain entries in scope, the complete hash-chained
    security-event log, the policy table snapshot and the trust-posture snapshot.
``manifest.json``
    Bundle metadata, scope bounds, counts, the SHA-256 of ``payload.json`` and the manifest digest.

The offline verifier never touches SQLite, keys or the network. It re-hashes the payload bytes,
recomputes every audit entry hash and chain link, recomputes every event-chain hash from the
genesis row, and reports the first invalid sequence number. Hash chains detect accidental or
out-of-band edits and truncation *inside* the exported window; they are not signatures. An
adversary who can rewrite both the bundle and its manifest can forge a self-consistent bundle, so
independent checkpoints (the manifest digest kept by an external auditor) are required when
non-repudiation matters. That limitation is stated in every export and in the documentation.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from john_connor.core.clock import Clock
from john_connor.core.errors import IntegrityError, ValidationFailure
from john_connor.core.hashing import canonical_digest, sha256_bytes, sha256_text
from john_connor.core.ids import uuid7
from john_connor.forensics.audit import AuditService
from john_connor.models.entities import require_utc_datetime

__all__ = [
    "BUNDLE_LIMITATION",
    "BUNDLE_VERSION",
    "EVENT_CHAIN_GENESIS",
    "MAX_BUNDLE_BYTES",
    "BundleExport",
    "BundleVerification",
    "event_hash_material",
    "export_bundle",
    "verify_bundle",
]

BUNDLE_VERSION: Final[str] = "1"
EVENT_CHAIN_GENESIS: Final[str] = "0" * 64
MAX_BUNDLE_BYTES: Final[int] = 32 * 1024 * 1024
_MANIFEST_MAX_BYTES: Final[int] = 1 * 1024 * 1024
_EXPORT_PAGE: Final[int] = 500
_HASH_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_AUDIT_HASH_SEPARATOR: Final[str] = "\x1f"
_EVENT_HASH_FIELDS: Final[tuple[str, ...]] = (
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

BUNDLE_LIMITATION: Final[str] = (
    "Hash chains prove internal consistency of the exported window; they are not signatures. "
    "An adversary who can rewrite both payload.json and manifest.json can forge a consistent "
    "bundle. Retain manifest_hash in an independent checkpoint for tamper evidence beyond the "
    "host."
)


@dataclass(frozen=True, slots=True)
class BundleExport:
    """Result of writing one evidence bundle to disk and the artifact store."""

    bundle_id: str
    directory: Path
    manifest_hash: str
    payload_hash: str
    artifact_hash: str
    audit_count: int
    event_count: int
    created_at: datetime


@dataclass(frozen=True, slots=True)
class BundleVerification:
    """Result of verifying one bundle without any database access."""

    valid: bool
    first_invalid_seq: int | None
    reason: str
    audit_count: int
    event_count: int
    manifest_hash: str | None
    payload_hash: str | None


def _instant(value: datetime) -> str:
    checked = require_utc_datetime(value, field="instant").astimezone(UTC)
    return checked.isoformat(timespec="microseconds")


def _audit_hash(entry: Mapping[str, Any]) -> str:
    material = _AUDIT_HASH_SEPARATOR.join(
        (
            str(entry["seq"]),
            str(entry["occurred_at"]),
            str(entry["actor"]),
            str(entry["action"]),
            str(entry["subject"]),
            str(entry["payload_hash"]),
            str(entry["prev_entry_hash"]),
        )
    )
    return sha256_text(material)


def event_hash_material(prev_hash: str, event: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical mapping whose JSON digest is the event ``entry_hash``."""
    body: dict[str, Any] = {"prev_hash": prev_hash}
    for field in _EVENT_HASH_FIELDS:
        value = event.get(field)
        if value is not None and not isinstance(value, str):
            raise IntegrityError("event chain field is not text", {"field": field})
        body[field] = value
    return body


def _event_hash(prev_hash: str, event: Mapping[str, Any]) -> str:
    return canonical_digest(event_hash_material(prev_hash, event))


def _event_document(event: Any) -> dict[str, Any]:
    return {
        "id": str(event.id),
        "occurred_at": _instant(event.occurred_at),
        "severity": str(event.severity),
        "category": str(event.category),
        "source": str(event.source),
        "message_id": None if event.message_id is None else str(event.message_id),
        "policy_id": None if event.policy_id is None else str(event.policy_id),
        "model_id": None if event.model_id is None else str(event.model_id),
        "actor_role": str(event.actor_role),
        "request_id": str(event.request_id),
        "detail_json": str(event.detail_json),
        "prev_hash": str(event.prev_hash),
        "entry_hash": str(event.entry_hash),
    }


def _policy_document(row: Any) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "name": str(row.name),
        "version": int(row.version),
        "priority": int(row.priority),
        "effect": str(row.effect),
        "match_json": str(row.match_json),
        "conditions_json": str(row.conditions_json),
        "enabled": bool(row.enabled),
        "created_at": _instant(row.created_at),
    }


def _trust_document(row: Any) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "subject_id": str(row.subject_id),
        "subject_kind": str(row.subject_kind),
        "trust_score": float(row.trust_score),
        "status": str(row.status),
        "reason": str(row.reason),
        "version": int(row.version),
        "updated_at": _instant(row.updated_at),
    }


def _read_all_events(repositories: Any) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    offset = 0
    while True:
        page, _total = repositories.events.list(limit=_EXPORT_PAGE, offset=offset)
        documents.extend(_event_document(item) for item in page)
        if len(page) < _EXPORT_PAGE:
            break
        offset += len(page)
    documents.reverse()
    return documents


def _read_all_trust(repositories: Any) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = repositories.trust.list(limit=_EXPORT_PAGE, offset=offset)
        documents.extend(_trust_document(row) for row in page)
        if len(page) < _EXPORT_PAGE:
            break
        offset += len(page)
    return documents


def _read_all_policies(repositories: Any) -> list[dict[str, Any]]:
    return [_policy_document(row) for row in repositories.policies.list_enabled()]


def export_bundle(
    *,
    repositories: Any,
    clock: Clock,
    root: Path | str,
    artifacts: Any | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    exported_by: str = "operator",
) -> BundleExport:
    """Export a self-contained evidence bundle under ``root/<bundle_id>/``.

    ``root`` must already exist (or its parent must exist); the bundle directory is created
    exclusively so an existing bundle is never overwritten. When ``artifacts`` is supplied the
    canonical manifest bytes are also committed and registered as a ``bundle`` artifact.
    """
    if not isinstance(clock, Clock):
        raise ValidationFailure("export_bundle requires a Clock")
    created_at = require_utc_datetime(clock.now(), field="created_at")
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    audit_entries = AuditService(repositories, clock).export_entries(since=since, until=until)
    events = _read_all_events(repositories)
    payload = {
        "bundle_version": BUNDLE_VERSION,
        "audit_chain": audit_entries,
        "security_events": events,
        "policies": _read_all_policies(repositories),
        "trust_policies": _read_all_trust(repositories),
    }
    payload_bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    if len(payload_bytes) > MAX_BUNDLE_BYTES:
        raise IntegrityError(
            "evidence bundle exceeds the size ceiling",
            {"payload_bytes": len(payload_bytes), "max_bytes": MAX_BUNDLE_BYTES},
        )
    payload_hash = sha256_bytes(payload_bytes)
    first_entry = audit_entries[0] if audit_entries else None
    first_seq = None if first_entry is None else int(first_entry["seq"])
    anchor_prev = (
        EVENT_CHAIN_GENESIS if first_entry is None else str(first_entry["prev_entry_hash"])
    )
    identity = {
        "bundle_version": BUNDLE_VERSION,
        "created_at": _instant(created_at),
        "exported_by": exported_by,
        "scope": {
            "since": None if since is None else _instant(since),
            "until": None if until is None else _instant(until),
        },
        "payload_hash": payload_hash,
        "audit_count": len(audit_entries),
        "event_count": len(events),
        "audit_first_seq": first_seq,
        "audit_prev_hash": anchor_prev,
        "limitation": BUNDLE_LIMITATION,
    }
    manifest_hash = canonical_digest(identity)
    manifest = {**identity, "manifest_hash": manifest_hash}
    manifest_bytes = json.dumps(
        manifest,
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    bundle_id = str(uuid7(clock))
    directory = base / bundle_id
    directory.mkdir(parents=False, exist_ok=False)
    try:
        _write_exclusive(directory / "payload.json", payload_bytes)
        _write_exclusive(directory / "manifest.json", manifest_bytes)
    except BaseException:
        # Only files created by this call live in this brand-new directory; remove the partial
        # bundle rather than leaving forged/incomplete evidence behind.
        for name in ("manifest.json", "payload.json"):
            target = directory / name
            if target.exists() and not target.is_symlink():
                target.unlink()
        if directory.exists():
            directory.rmdir()
        raise

    artifact_hash = payload_hash
    if artifacts is not None:
        reference = artifacts.put_bytes(
            manifest_bytes,
            kind="bundle",
            media_type="application/json",
        )
        artifact_hash = reference.hash
        with repositories.transaction():
            repositories.artifacts.register(reference)
        # payload artifact too, so the bundle payload is recoverable from the store
        payload_ref = artifacts.put_bytes(
            payload_bytes,
            kind="bundle",
            media_type="application/json",
        )
        with repositories.transaction():
            repositories.artifacts.register(payload_ref)

    return BundleExport(
        bundle_id=bundle_id,
        directory=directory,
        manifest_hash=manifest_hash,
        payload_hash=payload_hash,
        artifact_hash=artifact_hash,
        audit_count=len(audit_entries),
        event_count=len(events),
        created_at=created_at,
    )


def _write_exclusive(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def verify_bundle(path: Path | str) -> BundleVerification:  # noqa: PLR0911 - ordered checks
    """Verify an exported bundle offline and report the first invalid sequence number.

    The function performs no writes and never imports or calls the database layer.
    """
    candidate = Path(path)
    directory = candidate.parent if candidate.is_file() else candidate
    manifest_path = directory / "manifest.json"
    payload_path = directory / "payload.json"
    try:
        manifest_raw = manifest_path.read_bytes()
        payload_raw = payload_path.read_bytes()
    except OSError:
        return _invalid("BUNDLE_UNREADABLE", 0, 0)
    if len(manifest_raw) > _MANIFEST_MAX_BYTES or len(payload_raw) > MAX_BUNDLE_BYTES:
        return _invalid("BUNDLE_TOO_LARGE", 0, 0)
    try:
        manifest = json.loads(manifest_raw.decode("utf-8"))
        payload = json.loads(payload_raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return _invalid("BUNDLE_MALFORMED", 0, 0)
    if not isinstance(manifest, dict) or not isinstance(payload, dict):
        return _invalid("BUNDLE_MALFORMED", 0, 0)
    identity = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    try:
        expected_manifest_hash = canonical_digest(identity)
    except ValidationFailure:
        return _invalid("MANIFEST_INVALID", 0, 0)
    stored_manifest_hash = manifest.get("manifest_hash")
    if stored_manifest_hash != expected_manifest_hash:
        return _invalid("MANIFEST_HASH_MISMATCH", 0, 0)
    payload_hash = sha256_bytes(payload_raw)
    if manifest.get("payload_hash") != payload_hash:
        return _invalid("PAYLOAD_HASH_MISMATCH", 0, 0)
    entries = payload.get("audit_chain")
    events = payload.get("security_events")
    if not isinstance(entries, list) or not isinstance(events, list):
        return _invalid("BUNDLE_MALFORMED", 0, 0, stored_manifest_hash, payload_hash)
    audit_result = _verify_audit_entries(entries, manifest)
    if audit_result is not None:
        return BundleVerification(
            valid=False,
            first_invalid_seq=audit_result[0],
            reason=audit_result[1],
            audit_count=len(entries),
            event_count=len(events),
            manifest_hash=str(stored_manifest_hash),
            payload_hash=payload_hash,
        )
    event_reason = _verify_event_entries(events)
    if event_reason is not None:
        return BundleVerification(
            valid=False,
            first_invalid_seq=None,
            reason=event_reason,
            audit_count=len(entries),
            event_count=len(events),
            manifest_hash=str(stored_manifest_hash),
            payload_hash=payload_hash,
        )
    return BundleVerification(
        valid=True,
        first_invalid_seq=None,
        reason="OK",
        audit_count=len(entries),
        event_count=len(events),
        manifest_hash=str(stored_manifest_hash),
        payload_hash=payload_hash,
    )


def _verify_audit_entries(  # noqa: PLR0911 - one return per failure mode
    entries: list[Any],
    manifest: Mapping[str, Any],
) -> tuple[int | None, str] | None:
    expected_prev = manifest.get("audit_prev_hash")
    if not isinstance(expected_prev, str) or _HASH_RE.fullmatch(expected_prev) is None:
        return (None, "MANIFEST_INVALID")
    expected_first = manifest.get("audit_first_seq")
    if len(entries) == 0:
        return None if expected_first is None else (expected_first, "AUDIT_COUNT_MISMATCH")
    if len(entries) != manifest.get("audit_count"):
        first = entries[0].get("seq") if isinstance(entries[0], dict) else None
        return (first if isinstance(first, int) else None, "AUDIT_COUNT_MISMATCH")
    expected_seq = expected_first
    if not isinstance(expected_seq, int):
        return (None, "MANIFEST_INVALID")
    for raw in entries:
        if not isinstance(raw, dict):
            return (expected_seq, "AUDIT_CHAIN_BROKEN")
        seq = raw.get("seq")
        if seq != expected_seq:
            return (seq if isinstance(seq, int) else expected_seq, "AUDIT_CHAIN_BROKEN")
        required = (
            "occurred_at",
            "actor",
            "action",
            "subject",
            "payload_hash",
            "prev_entry_hash",
            "entry_hash",
        )
        if any(not isinstance(raw.get(key), str) for key in required):
            return (seq, "AUDIT_CHAIN_BROKEN")
        if raw["prev_entry_hash"] != expected_prev:
            return (seq, "AUDIT_CHAIN_BROKEN")
        if _audit_hash(raw) != raw["entry_hash"]:
            return (seq, "AUDIT_CHAIN_BROKEN")
        expected_prev = raw["entry_hash"]
        expected_seq += 1
    return None


def _verify_event_entries(entries: list[Any]) -> str | None:  # noqa: PLR0911
    expected_prev = EVENT_CHAIN_GENESIS
    if len(entries) != 0:
        first = entries[0]
        if not isinstance(first, dict) or first.get("prev_hash") != expected_prev:
            return "EVENT_CHAIN_BROKEN"
    for raw in entries:
        if not isinstance(raw, dict):
            return "EVENT_CHAIN_BROKEN"
        if raw.get("prev_hash") != expected_prev:
            return "EVENT_CHAIN_BROKEN"
        try:
            recomputed = _event_hash(expected_prev, raw)
        except (IntegrityError, ValidationFailure):
            return "EVENT_CHAIN_BROKEN"
        if recomputed != raw.get("entry_hash"):
            return "EVENT_CHAIN_BROKEN"
        entry_hash = raw.get("entry_hash")
        if not isinstance(entry_hash, str) or _HASH_RE.fullmatch(entry_hash) is None:
            return "EVENT_CHAIN_BROKEN"
        expected_prev = entry_hash
    return None


def _invalid(
    reason: str,
    audit_count: int,
    event_count: int,
    manifest_hash: str | None = None,
    payload_hash: str | None = None,
) -> BundleVerification:
    return BundleVerification(
        valid=False,
        first_invalid_seq=None,
        reason=reason,
        audit_count=audit_count,
        event_count=event_count,
        manifest_hash=manifest_hash,
        payload_hash=payload_hash,
    )
