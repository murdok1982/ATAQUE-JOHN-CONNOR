"""Adversarial coverage for security-critical error branches (JC-102).

These tests exercise rejection, tamper-detection and validation paths that are easy to leave
untested while the happy path is green: event redaction/classification, forensic bundle tamper
variants, and private-key material handling.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

import john_connor.experiments  # noqa: F401 - import order guard
from john_connor.core.clock import FixedClock
from john_connor.core.errors import (
    ConfigurationError,
    ConflictError,
    IntegrityError,
    JCError,
    NotFoundError,
    ProtocolError,
    ResourceLimitError,
    SecurityViolation,
    ValidationFailure,
)
from john_connor.core.hashing import canonical_digest, sha256_bytes
from john_connor.forensics.audit import AuditService
from john_connor.forensics.events import (
    EVENT_GENESIS_HASH,
    SecurityEventDraft,
    append_event,
    classify_exception,
    normalise_detail,
)
from john_connor.forensics.export import export_bundle, verify_bundle
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.nonce import (
    EnvelopeExpired,
    InvalidWindow,
    LifetimeTooLong,
    ReplayDetected,
    TimestampSkew,
    UnsupportedProtocolVersion,
)
from john_connor.provenance.keys import (
    KeyManager,
    validate_key_name,
)
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories

pytestmark = pytest.mark.security

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)


def test_normalise_detail_bounds_redacts_and_survives_opaque_values() -> None:
    huge = {f"k{index}": index for index in range(40)}
    detail = {
        "api_key": "super-secret-value",
        "nested": {"a": {"b": {"c": {"d": 1}}}},
        "items": list(range(30)),
        "long": "x" * 5000,
        "huge": huge,
        "opaque": object(),
    }
    text = normalise_detail(detail)
    assert "super-secret-value" not in text
    assert "[redacted]" in text
    assert len(text) <= 4096
    # A document that still exceeds the budget becomes an explicit truncation marker.
    massive = {f"key{index}": "y" * 250 for index in range(24)}
    marker = normalise_detail(massive)
    assert "detail_truncated" in marker or len(marker) <= 4096
    with pytest.raises(ValidationFailure):
        normalise_detail("not-a-mapping")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("exc", "severity", "category"),
    [
        (ValidationFailure("bad"), "LOW", RejectionCode.SCHEMA_INVALID.value),
        (IntegrityError("bad"), "HIGH", "ARTIFACT_CORRUPTION"),
        (NotFoundError("missing"), "MEDIUM", RejectionCode.CONTEXT_UNKNOWN.value),
        (ConflictError("conflict"), "MEDIUM", RejectionCode.SCHEMA_INVALID.value),
        (ResourceLimitError("big"), "LOW", RejectionCode.SIZE_LIMIT.value),
        (ProtocolError("proto"), "MEDIUM", RejectionCode.SCHEMA_INVALID.value),
        (ReplayDetected("replay"), "MEDIUM", RejectionCode.NONCE_REPLAY.value),
        (EnvelopeExpired("expired"), "MEDIUM", RejectionCode.EXPIRED.value),
        (TimestampSkew("skew"), "MEDIUM", RejectionCode.TIMESTAMP_SKEW.value),
        (UnsupportedProtocolVersion("version"), "LOW", RejectionCode.VERSION_UNSUPPORTED.value),
        (LifetimeTooLong("ttl"), "LOW", RejectionCode.SCHEMA_INVALID.value),
        (InvalidWindow("window"), "LOW", RejectionCode.SCHEMA_INVALID.value),
    ],
)
def test_classify_exception_maps_to_documented_severity_and_category(
    exc: BaseException, severity: str, category: str
) -> None:
    draft = classify_exception(exc)
    assert draft.severity == severity
    assert draft.category == category
    assert draft.source == "forensics"


def test_classify_exception_edge_cases() -> None:
    generic = JCError("generic")
    assert classify_exception(generic).severity == "MEDIUM"
    assert classify_exception(RuntimeError("boom")).severity == "HIGH"
    security = SecurityViolation("denied", severity="HIGH")
    assert classify_exception(security).category == RejectionCode.POLICY_DENY.value
    with pytest.raises(ValidationFailure):
        classify_exception("not-an-exception")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        SecurityEventDraft(severity="HIGH", category="bad-category")
    with pytest.raises(ValidationFailure):
        SecurityEventDraft(severity="HIGH", category="VALID", source="nope")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        SecurityEventDraft(severity="HIGH", category="VALID", actor_role="BAD ROLE")
    with pytest.raises(ValidationFailure):
        SecurityEventDraft(severity="BOGUS", category="VALID")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        SecurityEventDraft(severity="HIGH", category="VALID", detail=[])  # type: ignore[arg-type]


class _Stack:
    def __init__(self, tmp_path: Path) -> None:
        self.database = Database(tmp_path / "jc.db")
        MigrationRunner(self.database).migrate()
        self.clock = FixedClock(NOW)
        self.repositories = Repositories(self.database, clock=self.clock)
        self.audit = AuditService(self.repositories, self.clock)

    def close(self) -> None:
        self.database.dispose()


def _built_bundle(tmp_path: Path) -> tuple[Path, Path]:
    stack = _Stack(tmp_path)
    try:
        stack.audit.record("operator", "POLICY_CREATED", "p1", "a" * 64)
        stack.clock.tick(1)
        stack.audit.record("operator", "POLICY_UPDATED", "p1", "b" * 64)
        append_event(
            stack.repositories,
            SecurityEventDraft(
                severity="MEDIUM", category="POLICY_DENY", detail={"x": 1}, request_id=None
            ),
            stack.clock,
        )
        exported = export_bundle(
            repositories=stack.repositories,
            clock=stack.clock,
            root=tmp_path / "bundles",
            artifacts=None,
        )
        return exported.directory, tmp_path / "bundles" / exported.bundle_id
    finally:
        stack.close()


def _rewrite(directory: Path, payload: dict, mutate_manifest=None) -> None:
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (directory / "payload.json").write_bytes(payload_bytes)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["payload_hash"] = sha256_bytes(payload_bytes)
    if mutate_manifest is not None:
        mutate_manifest(manifest)
    identity = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    manifest["manifest_hash"] = canonical_digest(identity)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_forensics_verify_failure_modes(tmp_path: Path) -> None:  # noqa: PLR0915
    base, _ = _built_bundle(tmp_path)
    assert verify_bundle(base).valid

    missing = tmp_path / "does-not-exist"
    assert verify_bundle(missing).reason == "BUNDLE_UNREADABLE"

    for case_name, mutate in (
        ("manifest_non_json", lambda d: (d / "manifest.json").write_bytes(b"{not-json")),
        ("manifest_too_big", lambda d: (d / "manifest.json").write_bytes(b"x" * 1_100_000)),
        ("payload_non_json", lambda d: (d / "payload.json").write_bytes(b"{not-json")),
    ):
        directory = tmp_path / case_name
        shutil.copytree(base, directory)
        mutate(directory)
        result = verify_bundle(directory)
        assert not result.valid, case_name

    # Manifest hash mismatch.
    directory = tmp_path / "manifest-hash"
    shutil.copytree(base, directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    manifest["exported_by"] = "tampered"
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert verify_bundle(directory).reason == "MANIFEST_HASH_MISMATCH"

    # Payload hash mismatch (append whitespace).
    directory = tmp_path / "payload-hash"
    shutil.copytree(base, directory)
    with (directory / "payload.json").open("ab") as handle:
        handle.write(b" ")
    assert verify_bundle(directory).reason == "PAYLOAD_HASH_MISMATCH"

    # Audit chain broken at first seq when the manifest and payload digests are consistent.
    directory = tmp_path / "audit-broken"
    shutil.copytree(base, directory)
    payload = json.loads((directory / "payload.json").read_text(encoding="utf-8"))
    payload["audit_chain"][0]["action"] = "TAMPERED"
    _rewrite(directory, payload)
    broken = verify_bundle(directory)
    assert broken.valid is False
    assert broken.reason == "AUDIT_CHAIN_BROKEN"
    assert broken.first_invalid_seq == 1

    # Sequence gap.
    directory = tmp_path / "audit-gap"
    shutil.copytree(base, directory)
    payload = json.loads((directory / "payload.json").read_text(encoding="utf-8"))
    payload["audit_chain"][1]["seq"] = 99
    _rewrite(directory, payload)
    gap = verify_bundle(directory)
    assert gap.reason == "AUDIT_CHAIN_BROKEN"
    assert gap.first_invalid_seq == 99

    # Previous-hash link mismatch.
    directory = tmp_path / "audit-link"
    shutil.copytree(base, directory)
    payload = json.loads((directory / "payload.json").read_text(encoding="utf-8"))
    payload["audit_chain"][1]["prev_entry_hash"] = "f" * 64
    _rewrite(directory, payload)
    assert verify_bundle(directory).reason == "AUDIT_CHAIN_BROKEN"

    # Audit count mismatch and invalid manifest anchor.
    directory = tmp_path / "audit-count"
    shutil.copytree(base, directory)
    payload = json.loads((directory / "payload.json").read_text(encoding="utf-8"))
    payload["audit_chain"] = payload["audit_chain"][:1]
    _rewrite(directory, payload)
    assert verify_bundle(directory).reason == "AUDIT_COUNT_MISMATCH"

    directory = tmp_path / "audit-anchor"
    shutil.copytree(base, directory)
    payload = json.loads((directory / "payload.json").read_text(encoding="utf-8"))
    _rewrite(directory, payload, lambda m: m.update({"audit_prev_hash": "not-a-hash"}))
    assert verify_bundle(directory).reason == "MANIFEST_INVALID"

    directory = tmp_path / "audit-first-seq"
    shutil.copytree(base, directory)
    payload = json.loads((directory / "payload.json").read_text(encoding="utf-8"))
    payload["audit_chain"] = []
    _rewrite(directory, payload, lambda m: m.update({"audit_count": 0, "audit_first_seq": 1}))
    assert verify_bundle(directory).reason == "AUDIT_COUNT_MISMATCH"

    # Event chain tamper.
    directory = tmp_path / "event-broken"
    shutil.copytree(base, directory)
    payload = json.loads((directory / "payload.json").read_text(encoding="utf-8"))
    payload["security_events"][0]["category"] = "TAMPERED"
    _rewrite(directory, payload)
    assert verify_bundle(directory).reason == "EVENT_CHAIN_BROKEN"

    # Manifest with non-canonical float in identity.
    directory = tmp_path / "manifest-float"
    shutil.copytree(base, directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    manifest["suspicious"] = 1.5
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert verify_bundle(directory).reason == "MANIFEST_INVALID"


def test_key_manager_rejects_hostile_names_conflicts_and_corruption(tmp_path: Path) -> None:
    with pytest.raises(ValidationFailure):
        validate_key_name(123)  # type: ignore[arg-type]
    for hostile in ("../escape", "UPPER", "", "a/b", "a.b", "x" * 100, "bad name"):
        with pytest.raises(ValidationFailure):
            validate_key_name(hostile)

    manager = KeyManager(tmp_path / "keys", FixedClock(NOW))
    metadata = manager.init("protocol-key")
    assert metadata.name == "protocol-key"
    assert len(manager.load_private("protocol-key")) == 32
    assert len(manager.load_public("protocol-key")) == 32
    with pytest.raises(ConflictError):
        manager.init("protocol-key")
    with pytest.raises(NotFoundError):
        manager.load_private("missing")

    # Non-key files and malformed names are ignored by list(); a bad PEM is an integrity failure.
    directory = manager.directory
    (directory / "ignored.txt").write_text("x", encoding="utf-8")
    (directory / "Bad.Name.pub.pem").write_text("x", encoding="utf-8")
    corrupt_name = directory / "corrupt.pub.pem"
    corrupt_name.write_text("not-a-pem", encoding="utf-8")
    with pytest.raises(IntegrityError):
        manager.list()
    corrupt_name.unlink()

    private_path = directory / "protocol-key.key.pem"
    original = private_path.read_bytes()
    if os.name == "posix":
        os.chmod(private_path, 0o644)
        with pytest.raises(SecurityViolation):
            manager.load_private("protocol-key")
        os.chmod(private_path, 0o600)
    private_path.write_text("not-a-key", encoding="utf-8")
    if os.name == "posix":
        os.chmod(private_path, 0o600)
    with pytest.raises(IntegrityError):
        manager.load_private("protocol-key")
    private_path.write_bytes(original)
    if os.name == "posix":
        os.chmod(private_path, 0o600)

    # Non-directory path in place of key root is refused on init.
    bogus = tmp_path / "file-not-dir"
    bogus.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        KeyManager(bogus, FixedClock(NOW)).init("key")


def test_append_event_rejects_invalid_inputs(tmp_path: Path) -> None:
    stack = _Stack(tmp_path)
    try:
        with pytest.raises(ValidationFailure):
            append_event(stack.repositories, "not-a-draft", stack.clock)  # type: ignore[arg-type]
        draft = SecurityEventDraft(severity="LOW", category="SCHEMA_INVALID", request_id=None)
        first = append_event(stack.repositories, draft, stack.clock)
        assert first.prev_hash == EVENT_GENESIS_HASH
    finally:
        stack.close()
