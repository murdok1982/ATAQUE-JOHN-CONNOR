"""Contract tests for :class:`john_connor.protocol.transport.LocalTransport`.

These are the executable invariants of the transport seam (``ARCHITECTURE.md §2.3``):

* an envelope prepared by the transport round-trips: ``send`` reaches ``DELIVERED`` and
  ``receive`` returns the exact artifact bytes;
* a tampered payload, a tampered signature and a tampered canonical digest are rejected **before**
  any accepted-state row exists; the only row a structurally persistable rejection leaves is one
  ``REJECTED`` row that carries the stable rejection code (plus its audit evidence);
* the payload ceiling and the 900-second lifetime ceiling are enforced;
* replaying an accepted envelope with the same nonce is rejected and does not create a second row;
* an unsupported protocol version is rejected and leaves **no** row, because the schema refuses to
  store a non-v1 version.

The suite uses a real migrated SQLite database, the real content-addressed artifact store and a
real Ed25519 key. No network, no model load and no pickle format is involved.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from john_connor.core.clock import FixedClock
from john_connor.core.errors import (
    NotFoundError,
    ValidationFailure,
)
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)
from john_connor.protocol.envelope import JCLPEnvelope
from john_connor.protocol.nonce import ReplayDetected, UnsupportedProtocolVersion
from john_connor.protocol.signing import generate_keypair
from john_connor.protocol.transport import (
    ACTION_MESSAGE_DECIDED,
    ACTOR_TRANSPORT,
    DigestMismatchError,
    LocalTransport,
    MessageNotDeliveredError,
    PayloadTooLargeError,
    ProtocolTransport,
    SignatureInvalidError,
    SignatureMissingError,
    SigningKey,
)
from john_connor.storage.artifacts import ArtifactKind, ArtifactStore
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import (
    AUDIT_GENESIS_HASH,
    MessageRecord,
    MessageStatus,
    Repositories,
)

pytestmark = pytest.mark.contract

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
MODEL_A = "00000000-0000-7000-8000-000000000001"
MODEL_B = "00000000-0000-7000-8000-000000000002"
HIDDEN = 8
SEQUENCE = 3


@dataclass(frozen=True, slots=True)
class TransportStack:
    """The real stack shared by one contract test."""

    repositories: Repositories
    artifacts: ArtifactStore
    clock: FixedClock
    signing_key: SigningKey
    transport: LocalTransport


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _model_record(model_id: str, name: str) -> ModelRecord:
    architecture = ArchitectureSpec(
        architecture="Qwen2MoeForCausalLM",
        family="qwen2_moe",
        hidden_size=HIDDEN,
        num_layers=2,
        vocab_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=16,
        dtype=DType.FLOAT32,
        num_experts=2,
        experts_per_tok=1,
        model_type="qwen2_moe",
    )
    fingerprint = ModelFingerprint(
        weights_digest=_digest(f"weights:{name}"),
        config_digest=_digest(f"config:{name}"),
        param_count=1_024,
        tensor_count=8,
        file_size_bytes=4_096,
        architecture=architecture,
    )
    return ModelRecord(
        id=model_id,
        name=name,
        architecture=architecture,
        fingerprint=fingerprint,
        source_path=f"/tmp/jc-test/{name}",
        source_kind=SourceKind.LOCAL_DIR,
        provenance_status=ProvenanceStatus.EXPERIMENTAL,
        notes=None,
        created_at=NOW,
    )


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[TransportStack]:
    """Migrated database, artifact store and transport with two registered models."""
    database = Database(tmp_path / "jc.db")
    MigrationRunner(database).migrate()
    clock = FixedClock(NOW)
    repositories = Repositories(database, clock=clock)
    artifacts = ArtifactStore(tmp_path / "artifacts", clock=clock)
    repositories.models.add(_model_record(MODEL_A, "sender_model"))
    repositories.models.add(_model_record(MODEL_B, "recipient_model"))
    key = SigningKey.from_private_bytes(generate_keypair().private_raw)
    transport = LocalTransport(
        repositories=repositories,
        artifacts=artifacts,
        signing_key=key,
        now_clock=clock,
    )
    try:
        yield TransportStack(
            repositories=repositories,
            artifacts=artifacts,
            clock=clock,
            signing_key=key,
            transport=transport,
        )
    finally:
        database.dispose()


def _values() -> np.ndarray:
    """Deterministic finite float32 payload with the registry width."""
    grid = np.arange(SEQUENCE * HIDDEN, dtype=np.float32)
    return grid.reshape(SEQUENCE, HIDDEN) / np.float32(10.0)


def _prepare(transport: LocalTransport, *, ttl_seconds: int = 300) -> JCLPEnvelope:
    return transport.prepare(
        MODEL_A,
        _values(),
        recipient_model_id=MODEL_B,
        semantic_task="latent-transfer",
        context_id=None,
        ttl_seconds=ttl_seconds,
    )


def _payload(stack: TransportStack, envelope: JCLPEnvelope) -> bytes:
    return stack.artifacts.read_bytes(envelope.payload_hash, verify=True)


def _messages(stack: TransportStack) -> tuple[list[MessageRecord], int]:
    return stack.repositories.messages.list(limit=100, offset=0)


def test_envelope_send_receive_roundtrip(stack: TransportStack) -> None:
    """A prepared envelope is delivered, readable and linked to one audit entry."""
    assert isinstance(stack.transport, ProtocolTransport)
    envelope = _prepare(stack.transport)
    payload = _payload(stack, envelope)

    receipt = stack.transport.send(envelope, payload)

    assert receipt.message_id == str(envelope.message_id)
    assert receipt.status == "DELIVERED"
    assert receipt.payload_hash == envelope.payload_hash
    assert stack.transport.receive(str(envelope.message_id)) == payload

    record = stack.repositories.messages.get_by_message_id(str(envelope.message_id))
    assert record.status is MessageStatus.DELIVERED
    assert record.payload_hash == envelope.payload_hash
    assert record.nonce == envelope.nonce
    assert record.adapter_id is None

    artifact = stack.repositories.artifacts.get(envelope.payload_hash)
    assert artifact.kind is ArtifactKind.TENSOR

    chain = stack.repositories.audit.verify_chain()
    assert chain.valid is True
    assert chain.entries == 1
    entries = stack.repositories.audit.list_entries()
    assert len(entries) == 1
    entry = entries[0]
    assert entry.actor == ACTOR_TRANSPORT
    assert entry.action == ACTION_MESSAGE_DECIDED
    assert entry.subject == str(envelope.message_id)
    assert entry.payload_hash == envelope.payload_hash
    assert entry.prev_entry_hash == AUDIT_GENESIS_HASH


def test_tampered_payload_is_rejected_with_evidence(stack: TransportStack) -> None:
    """A mutated payload leaves exactly one REJECTED row and never a DELIVERED row."""
    envelope = _prepare(stack.transport)
    payload = bytearray(_payload(stack, envelope))
    payload[-1] ^= 0xFF

    with pytest.raises(DigestMismatchError) as excinfo:
        stack.transport.send(envelope, bytes(payload))

    assert "payload digest" in excinfo.value.message
    records, total = _messages(stack)
    # Count is unchanged from the accepted path (zero); the refusal adds exactly one evidence row.
    assert total == 1
    record = stack.repositories.messages.get_by_message_id(str(envelope.message_id))
    assert record.status is MessageStatus.REJECTED
    assert record.rejection_code == "DIGEST_MISMATCH"
    assert records[0].message_id == str(envelope.message_id)
    assert len(stack.repositories.audit.list_entries()) == 1
    assert stack.repositories.audit.verify_chain().valid is True
    with pytest.raises(MessageNotDeliveredError):
        stack.transport.receive(str(envelope.message_id))


def test_tampered_signature_is_rejected_with_evidence(stack: TransportStack) -> None:
    """Replacing the signature with zeros is a HIGH-class signature rejection."""
    envelope = _prepare(stack.transport)
    payload = _payload(stack, envelope)
    tampered = envelope.model_copy(update={"signature": "0" * 128})

    with pytest.raises(SignatureInvalidError) as excinfo:
        stack.transport.send(tampered, payload)

    assert excinfo.value.severity == "HIGH"
    record = stack.repositories.messages.get_by_message_id(str(envelope.message_id))
    assert record.status is MessageStatus.REJECTED
    assert record.rejection_code == "SIGNATURE_INVALID"
    assert len(stack.repositories.audit.list_entries()) == 1


def test_tampered_canonical_digest_is_rejected_with_evidence(stack: TransportStack) -> None:
    """Changing the signed digest invalidates the canonical-claims check."""
    envelope = _prepare(stack.transport)
    payload = _payload(stack, envelope)
    tampered = envelope.model_copy(update={"signed_digest": "0" * 64})

    with pytest.raises(DigestMismatchError):
        stack.transport.send(tampered, payload)

    record = stack.repositories.messages.get_by_message_id(str(envelope.message_id))
    assert record.status is MessageStatus.REJECTED
    assert record.rejection_code == "DIGEST_MISMATCH"


def test_unsigned_envelope_is_rejected_without_a_row(stack: TransportStack) -> None:
    """An envelope with no signature cannot be stored by the schema, so no evidence is invented."""
    envelope = _prepare(stack.transport)
    payload = _payload(stack, envelope)
    unsigned = envelope.model_copy(
        update={"signature": None, "signed_digest": None, "signer_key_id": None},
    )

    with pytest.raises(SignatureMissingError):
        stack.transport.send(unsigned, payload)

    _records, total = _messages(stack)
    assert total == 0
    assert stack.repositories.audit.list_entries() == []


def test_payload_ceiling_is_enforced_on_prepare(stack: TransportStack) -> None:
    """A serialized payload above the configured ceiling is refused before persistence."""
    small = LocalTransport(
        repositories=stack.repositories,
        artifacts=stack.artifacts,
        signing_key=stack.signing_key,
        now_clock=stack.clock,
        max_payload_bytes=16,
    )
    with pytest.raises(PayloadTooLargeError):
        _prepare(small)

    _records, total = _messages(stack)
    assert total == 0


def test_payload_ceiling_is_enforced_on_send(stack: TransportStack) -> None:
    """An oversized payload bytes blob is refused and recorded as SIZE_LIMIT."""
    envelope = _prepare(stack.transport)
    small = LocalTransport(
        repositories=stack.repositories,
        artifacts=stack.artifacts,
        signing_key=stack.signing_key,
        now_clock=stack.clock,
        max_payload_bytes=16,
    )
    with pytest.raises(PayloadTooLargeError):
        small.send(envelope, b"x" * 17)

    record = stack.repositories.messages.get_by_message_id(str(envelope.message_id))
    assert record.status is MessageStatus.REJECTED
    assert record.rejection_code == "SIZE_LIMIT"


def test_ttl_above_nine_hundred_seconds_is_rejected(stack: TransportStack) -> None:
    """The 900-second schema ceiling is enforced before any serialization or write."""
    with pytest.raises(ValidationFailure):
        _prepare(stack.transport, ttl_seconds=901)

    with pytest.raises(ValidationFailure):
        _prepare(stack.transport, ttl_seconds=0)

    assert stack.repositories.artifacts.list(limit=100) == []
    _records, total = _messages(stack)
    assert total == 0


def test_replayed_nonce_is_rejected_without_a_second_row(stack: TransportStack) -> None:
    """The same accepted envelope cannot be delivered twice."""
    envelope = _prepare(stack.transport)
    payload = _payload(stack, envelope)
    stack.transport.send(envelope, payload)

    with pytest.raises(ReplayDetected):
        stack.transport.send(envelope, payload)

    records, total = _messages(stack)
    assert total == 1
    assert records[0].message_id == str(envelope.message_id)
    assert stack.repositories.messages.get_by_message_id(str(envelope.message_id)).status is (
        MessageStatus.DELIVERED
    )
    assert len(stack.repositories.audit.list_entries()) == 1


def test_unknown_protocol_version_is_rejected_without_a_row(stack: TransportStack) -> None:
    """A non-v1 envelope cannot be stored, so the rejection leaves zero message rows."""
    envelope = _prepare(stack.transport)
    payload = _payload(stack, envelope)
    future = envelope.model_copy(update={"protocol_version": 2})

    with pytest.raises(UnsupportedProtocolVersion):
        stack.transport.send(future, payload)

    _records, total = _messages(stack)
    assert total == 0
    with pytest.raises(NotFoundError):
        stack.transport.receive(str(envelope.message_id))
