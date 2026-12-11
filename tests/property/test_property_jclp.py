"""Hypothesis properties for the JCLP wire format and nonce uniqueness.

Two invariants are load-bearing for the protocol:

* **Canonical bytes are order-invariant.** RFC 8785-style canonicalisation must produce the same
  bytes (and therefore the same SHA-256 digest) for two objects whose keys were inserted in a
  different order. If this were false, two semantically identical envelopes could carry different
  signatures.
* **Accepted envelopes never share a nonce.** Replay protection is only as strong as the nonce
  source. Fifty envelopes prepared and accepted by the real transport must yield fifty distinct
  nonces and fifty delivered rows.

The nonce test uses a real migrated database and the real artifact store; no network and no model
load are involved.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from john_connor.core.clock import FixedClock
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)
from john_connor.protocol.canonical import canonical_digest, canonical_json_bytes
from john_connor.protocol.signing import generate_keypair
from john_connor.protocol.transport import LocalTransport, SigningKey
from john_connor.storage.artifacts import ArtifactStore
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import MessageStatus, Repositories

pytestmark = pytest.mark.property

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
MODEL_A = "00000000-0000-7000-8000-000000000001"
MODEL_B = "00000000-0000-7000-8000-000000000002"
HIDDEN: Final[int] = 4
ENVELOPE_COUNT: Final[int] = 50

#: Key grammar accepted by the canonicalizer (printable, UTF-8 safe, no surrogates).
_CANONICAL_KEYS = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-",
    min_size=1,
    max_size=16,
)
_CANONICAL_VALUES = st.integers(
    min_value=-(2**53) + 1,
    max_value=(2**53) - 1,
)


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _model_record(model_id: str, name: str) -> ModelRecord:
    architecture = ArchitectureSpec(
        architecture="Qwen2MoeForCausalLM",
        family="qwen2_moe",
        hidden_size=HIDDEN,
        num_layers=2,
        vocab_size=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=8,
        dtype=DType.FLOAT32,
        num_experts=2,
        experts_per_tok=1,
        model_type="qwen2_moe",
    )
    fingerprint = ModelFingerprint(
        weights_digest=_digest(f"weights:{name}"),
        config_digest=_digest(f"config:{name}"),
        param_count=128,
        tensor_count=4,
        file_size_bytes=1_024,
        architecture=architecture,
    )
    return ModelRecord(
        id=model_id,
        name=name,
        architecture=architecture,
        fingerprint=fingerprint,
        source_path=f"/tmp/jc-property/{name}",
        source_kind=SourceKind.LOCAL_DIR,
        provenance_status=ProvenanceStatus.EXPERIMENTAL,
        notes=None,
        created_at=NOW,
    )


@settings(max_examples=50, deadline=None)
@given(st.dictionaries(keys=_CANONICAL_KEYS, values=_CANONICAL_VALUES, max_size=8))
def test_canonical_bytes_are_key_order_invariant(payload: dict[str, int]) -> None:
    """Key insertion order never changes the canonical bytes or their digest."""
    forward = dict(payload.items())
    backward = dict(reversed(list(payload.items())))

    assert canonical_json_bytes(forward) == canonical_json_bytes(backward)
    assert canonical_digest(forward) == canonical_digest(backward)


@pytest.fixture
def transport_stack(tmp_path: Path) -> Iterator[tuple[Repositories, ArtifactStore, LocalTransport]]:
    """Real database, artifact store and transport with two registered models."""
    database = Database(tmp_path / "jc.db")
    MigrationRunner(database).migrate()
    clock = FixedClock(NOW)
    repositories = Repositories(database, clock=clock)
    artifacts = ArtifactStore(tmp_path / "artifacts", clock=clock)
    repositories.models.add(_model_record(MODEL_A, "property_sender"))
    repositories.models.add(_model_record(MODEL_B, "property_recipient"))
    transport = LocalTransport(
        repositories=repositories,
        artifacts=artifacts,
        signing_key=SigningKey.from_private_bytes(generate_keypair().private_raw),
        now_clock=clock,
    )
    try:
        yield repositories, artifacts, transport
    finally:
        database.dispose()


def test_fifty_accepted_envelopes_have_unique_nonces(
    transport_stack: tuple[Repositories, ArtifactStore, LocalTransport],
) -> None:
    """Fifty prepared and delivered envelopes never reuse a nonce."""
    repositories, artifacts, transport = transport_stack
    nonces: list[str] = []
    message_ids: list[str] = []

    for index in range(ENVELOPE_COUNT):
        values = np.arange(HIDDEN, dtype=np.float32) + np.float32(index)
        envelope = transport.prepare(
            MODEL_A,
            values.reshape(1, HIDDEN),
            recipient_model_id=MODEL_B,
            semantic_task="latent-transfer",
            context_id=None,
            ttl_seconds=300,
        )
        payload = artifacts.read_bytes(envelope.payload_hash, verify=True)
        receipt = transport.send(envelope, payload)
        assert receipt.message_id == str(envelope.message_id)
        nonces.append(envelope.nonce)
        message_ids.append(str(envelope.message_id))

    assert len(nonces) == ENVELOPE_COUNT
    assert len(set(nonces)) == ENVELOPE_COUNT
    assert len(set(message_ids)) == ENVELOPE_COUNT

    records, total = repositories.messages.list(limit=ENVELOPE_COUNT + 10, offset=0)
    assert total == ENVELOPE_COUNT
    assert {record.nonce for record in records} == set(nonces)
    assert all(record.status is MessageStatus.DELIVERED for record in records)
    assert repositories.audit.verify_chain().valid is True
    assert len(repositories.audit.list_entries()) == ENVELOPE_COUNT
