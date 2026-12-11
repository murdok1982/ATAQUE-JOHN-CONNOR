"""End-to-end JCLP pipeline: model A prepares, transport delivers to model B, audit links.

This suite is the executable evidence for ``SPEC.md`` AC-25: two registered models and a fitted
adapter, a full A -> B message whose payload is persisted content-addressed, a ``jclp_messages`` row
that reaches ``DELIVERED``, and an ``audit_chain`` entry whose ``prev_entry_hash`` links to the
previous head. A second send proves the link is a chain, not a single row.

Everything is real except the model weights: the two registry rows are deterministic records built
from the domain entities (no checkpoint load), and the adapter is a zero-parameter identity adapter
whose artifact and manifest bytes are committed to the shipped artifact store. No network, no
pickle, no external model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from john_connor.adapters.entity import AdapterRecord, AdapterStatus, AdapterType
from john_connor.core.clock import FixedClock
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)
from john_connor.protocol.envelope import JCLPEnvelope
from john_connor.protocol.signing import generate_keypair
from john_connor.protocol.transport import (
    ACTION_MESSAGE_DECIDED,
    ACTOR_TRANSPORT,
    LocalTransport,
    SigningKey,
)
from john_connor.storage.artifacts import ArtifactKind, ArtifactStore
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import (
    AUDIT_GENESIS_HASH,
    ChainVerification,
    MessageStatus,
    Repositories,
)

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
MODEL_A = "00000000-0000-7000-8000-000000000001"
MODEL_B = "00000000-0000-7000-8000-000000000002"
ADAPTER_ID = "00000000-0000-7000-8000-000000000030"
HIDDEN = 8
SEQUENCE = 4


@dataclass(frozen=True, slots=True)
class Pipeline:
    """The real stack used by the end-to-end tests."""

    repositories: Repositories
    artifacts: ArtifactStore
    transport: LocalTransport
    adapter: AdapterRecord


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
        param_count=2_048,
        tensor_count=8,
        file_size_bytes=8_192,
        architecture=architecture,
    )
    return ModelRecord(
        id=model_id,
        name=name,
        architecture=architecture,
        fingerprint=fingerprint,
        source_path=f"/tmp/jc-pipeline/{name}",
        source_kind=SourceKind.LOCAL_DIR,
        provenance_status=ProvenanceStatus.EXPERIMENTAL,
        notes=None,
        created_at=NOW,
    )


def _register_identity_adapter(
    repositories: Repositories,
    artifacts: ArtifactStore,
) -> AdapterRecord:
    """Commit a zero-parameter identity adapter plus its manifest and return the registry row."""
    adapter_reference = artifacts.put_bytes(
        b"identity-adapter-parameters",
        kind=ArtifactKind.ADAPTER,
        media_type="application/x-safetensors",
    )
    manifest_reference = artifacts.put_bytes(
        b'{"adapter":"identity-a-b","version":1}',
        kind=ArtifactKind.MANIFEST,
        media_type="application/json",
    )
    record = AdapterRecord(
        id=ADAPTER_ID,
        name="identity_a_b",
        adapter_type=AdapterType.IDENTITY,
        src_model_id=MODEL_A,
        dst_model_id=MODEL_B,
        src_dim=HIDDEN,
        dst_dim=HIDDEN,
        parameter_count=0,
        artifact_hash=adapter_reference.hash,
        manifest_hash=manifest_reference.hash,
        train_run_id=None,
        r2_score=None,
        baseline_delta=None,
        status=AdapterStatus.FITTED,
        created_at=NOW,
    )
    with repositories.transaction():
        repositories.artifacts.register(adapter_reference)
        repositories.artifacts.register(manifest_reference)
        stored = repositories.adapters.add(record)
    return stored


@pytest.fixture
def pipeline(tmp_path: Path) -> Iterator[Pipeline]:
    """Migrated database, artifact store, transport and two models plus one fitted adapter."""
    database = Database(tmp_path / "jc.db")
    MigrationRunner(database).migrate()
    clock = FixedClock(NOW)
    repositories = Repositories(database, clock=clock)
    artifacts = ArtifactStore(tmp_path / "artifacts", clock=clock)
    repositories.models.add(_model_record(MODEL_A, "sender_model"))
    repositories.models.add(_model_record(MODEL_B, "recipient_model"))
    adapter = _register_identity_adapter(repositories, artifacts)
    transport = LocalTransport(
        repositories=repositories,
        artifacts=artifacts,
        signing_key=SigningKey.from_private_bytes(generate_keypair().private_raw),
        now_clock=clock,
    )
    try:
        yield Pipeline(
            repositories=repositories,
            artifacts=artifacts,
            transport=transport,
            adapter=adapter,
        )
    finally:
        database.dispose()


def _values(offset: float) -> np.ndarray:
    grid = np.arange(SEQUENCE * HIDDEN, dtype=np.float32) + np.float32(offset)
    return (grid.reshape(SEQUENCE, HIDDEN) / np.float32(100.0)).astype(np.float32, copy=False)


def _prepare(pipeline: Pipeline, offset: float) -> JCLPEnvelope:
    return pipeline.transport.prepare(
        MODEL_A,
        _values(offset),
        recipient_model_id=MODEL_B,
        adapter=pipeline.adapter,
        semantic_task="latent-transfer",
        context_id=None,
        ttl_seconds=300,
    )


def test_end_to_end_message_links_audit_chain(pipeline: Pipeline) -> None:
    """AC-25: payload artifact, DELIVERED row and a linked, verifiable audit chain."""
    envelope = _prepare(pipeline, 0.0)
    payload = pipeline.artifacts.read_bytes(envelope.payload_hash, verify=True)

    receipt = pipeline.transport.send(envelope, payload)

    assert receipt.status == "DELIVERED"
    assert receipt.payload_hash == envelope.payload_hash
    assert envelope.adapter_id is not None
    assert str(envelope.adapter_id) == ADAPTER_ID

    artifact = pipeline.repositories.artifacts.get(envelope.payload_hash)
    assert artifact.kind is ArtifactKind.TENSOR
    assert artifact.hash == envelope.payload_hash

    record = pipeline.repositories.messages.get_by_message_id(str(envelope.message_id))
    assert record.status is MessageStatus.DELIVERED
    assert record.payload_hash == envelope.payload_hash
    assert record.adapter_id == ADAPTER_ID
    assert record.sender_id == "sender_model"
    assert record.recipient_id == "recipient_model"

    assert pipeline.transport.receive(str(envelope.message_id)) == payload

    chain = pipeline.repositories.audit.verify_chain()
    assert chain.valid is True
    assert chain.entries == 1
    entries = pipeline.repositories.audit.list_entries()
    assert len(entries) == 1
    first = entries[0]
    assert first.action == ACTION_MESSAGE_DECIDED
    assert first.actor == ACTOR_TRANSPORT
    assert first.subject == str(envelope.message_id)
    assert first.payload_hash == envelope.payload_hash
    assert first.prev_entry_hash == AUDIT_GENESIS_HASH

    events, event_total = pipeline.repositories.events.list(limit=100, offset=0)
    assert events == []
    assert event_total == 0


def test_second_message_links_to_the_previous_head(pipeline: Pipeline) -> None:
    """Exactly one audit entry per send, and the second entry links to the first."""
    first_envelope = _prepare(pipeline, 0.0)
    second_envelope = _prepare(pipeline, 1.0)
    assert first_envelope.nonce != second_envelope.nonce

    first_payload = pipeline.artifacts.read_bytes(first_envelope.payload_hash, verify=True)
    second_payload = pipeline.artifacts.read_bytes(second_envelope.payload_hash, verify=True)
    pipeline.transport.send(first_envelope, first_payload)
    pipeline.transport.send(second_envelope, second_payload)

    entries = pipeline.repositories.audit.list_entries()
    assert len(entries) == 2
    assert len({entry.entry_hash for entry in entries}) == 2

    first, second = entries
    assert first.subject == str(first_envelope.message_id)
    assert second.subject == str(second_envelope.message_id)
    assert first.prev_entry_hash == AUDIT_GENESIS_HASH
    assert second.prev_entry_hash == first.entry_hash
    assert pipeline.repositories.audit.verify_chain() == ChainVerification(
        valid=True,
        entries=2,
        first_invalid_seq=None,
    )

    records, total = pipeline.repositories.messages.list(limit=100, offset=0)
    assert total == 2
    assert {record.status for record in records} == {MessageStatus.DELIVERED}
    assert pipeline.transport.receive(str(second_envelope.message_id)) == second_payload
    assert pipeline.artifacts.read_bytes(first_envelope.payload_hash, verify=True) == first_payload
