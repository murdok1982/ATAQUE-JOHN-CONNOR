"""Artifact substitution and signature-forgery adversarial tests (T-02, AC-28)."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import john_connor.experiments  # noqa: F401 - import-order guard
from john_connor.core.clock import FixedClock
from john_connor.defense.verifier import IntegrityVerifier
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.envelope import AuthorizationScope, JCLPEnvelope, TensorSchema
from john_connor.protocol.nonce import NonceCache, new_nonce
from john_connor.protocol.signing import InMemoryKeyRegistry, sign_envelope
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories

pytestmark = pytest.mark.security

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
SENDER = "sender_model"
PRIVATE_KEY = hashlib.sha256(b"jc-forgery-key").digest()
PUBLIC_KEY = Ed25519PrivateKey.from_private_bytes(PRIVATE_KEY).public_key().public_bytes_raw()
OTHER_KEY = hashlib.sha256(b"jc-forgery-other-key").digest()


def _envelope(payload: bytes) -> JCLPEnvelope:
    envelope = JCLPEnvelope(
        protocol_version=1,
        message_id=uuid.uuid4(),
        sender_identity=SENDER,
        recipient_identity="recipient_model",
        sender_model_id=uuid.UUID("00000000-0000-7000-8000-000000000001"),
        recipient_model_id=uuid.UUID("00000000-0000-7000-8000-000000000002"),
        representation_type="hidden_state",
        tensor_schema=TensorSchema(dtype="float32", shape=(4, 8), encoding="safetensors"),
        semantic_task="latent-transfer",
        timestamp=NOW,
        expires_at=NOW + timedelta(seconds=300),
        nonce=new_nonce(),
        payload_hash=hashlib.sha256(payload).hexdigest(),
        authorization_scope=AuthorizationScope(
            capabilities=("latent.deliver",),
            max_uses=1,
            issued_by=SENDER,
        ),
    )
    return sign_envelope(envelope, PRIVATE_KEY)


def _verifier(tmp_path: Path) -> tuple[Database, IntegrityVerifier, Repositories]:
    database = Database(tmp_path / "jc.db")
    MigrationRunner(database).migrate()
    clock = FixedClock(NOW)
    repositories = Repositories(database, clock=clock)
    keys = InMemoryKeyRegistry()
    keys.register(SENDER, PUBLIC_KEY)
    verifier = IntegrityVerifier(
        repositories=repositories,
        keys=keys,
        nonce_cache=NonceCache(),
        clock=clock,
    )
    return database, verifier, repositories


@pytest.mark.security
def test_payload_substitution_detected(tmp_path: Path) -> None:
    """AC-28: swapped payload is rejected, HIGH event recorded, original artifact untouched."""
    database, verifier, repositories = _verifier(tmp_path)
    try:
        original = b"original-artifact-bytes"
        substituted = b"substituted-artifact-bytes"
        envelope = _envelope(original)
        original_digest = hashlib.sha256(original).hexdigest()
        substituted_digest = hashlib.sha256(substituted).hexdigest()

        result = verifier.verify(envelope, substituted)

        assert not result.allowed
        assert result.rejection_code is RejectionCode.DIGEST_MISMATCH
        assert result.decision.reason_code.value == "PAYLOAD_HASH_MISMATCH"
        assert result.event is not None
        assert str(result.event.severity) == "HIGH"
        assert result.event.category == "DIGEST_MISMATCH"
        assert original_digest == envelope.payload_hash
        assert substituted_digest != envelope.payload_hash
        events, total = repositories.events.list()
        assert total == 1
        assert events[0].severity.value == "HIGH"
        assert repositories.audit.list_entries() == []
    finally:
        database.dispose()


@pytest.mark.security
def test_signature_from_wrong_key_is_rejected(tmp_path: Path) -> None:
    database, verifier, repositories = _verifier(tmp_path)
    try:
        payload = b"authentic-payload"
        envelope = _envelope(payload)
        forged = sign_envelope(envelope, OTHER_KEY)

        result = verifier.verify(forged, payload)

        assert not result.allowed
        assert result.rejection_code in {
            RejectionCode.SIGNATURE_INVALID,
            RejectionCode.DIGEST_MISMATCH,
        }
        assert result.event is not None
        assert result.event.severity.value == "HIGH"
        assert len(repositories.audit.list_entries()) == 0
    finally:
        database.dispose()
