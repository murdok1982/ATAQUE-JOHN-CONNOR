"""Integration tests for the inbound defense pipeline and forensic bundles (JC-075).

Everything is real: migrated SQLite, append-only event/audit chains, Ed25519 signatures, a fitted
reference distribution and safetensors payloads. No network, no model load, no pickle.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import safetensors.numpy as st
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import john_connor.experiments  # noqa: F401 - import-order guard for storage package cycle
from john_connor.anomaly_detection.reference import ReferenceDistribution
from john_connor.core.clock import FixedClock
from john_connor.defense.pipeline import DefensePipeline
from john_connor.defense.verifier import IntegrityVerifier
from john_connor.forensics.export import export_bundle, verify_bundle
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)
from john_connor.policy.defaults import allow_rule, deny_rule
from john_connor.protocol.envelope import AuthorizationScope, JCLPEnvelope, TensorSchema
from john_connor.protocol.nonce import NonceCache, new_nonce
from john_connor.protocol.signing import InMemoryKeyRegistry, sign_envelope
from john_connor.storage.artifacts import ArtifactStore
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
SENDER = "sender_model"
RECIPIENT = "recipient_model"
SENDER_MODEL = "00000000-0000-7000-8000-000000000001"
RECIPIENT_MODEL = "00000000-0000-7000-8000-000000000002"
HIDDEN = 8
PRIVATE_KEY = hashlib.sha256(b"jc-pipeline-key").digest()
PUBLIC_KEY = Ed25519PrivateKey.from_private_bytes(PRIVATE_KEY).public_key().public_bytes_raw()


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _model(model_id: str, name: str) -> ModelRecord:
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
        param_count=2048,
        tensor_count=8,
        file_size_bytes=8192,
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


@dataclass(frozen=True, slots=True)
class Stack:
    repositories: Repositories
    artifacts: ArtifactStore
    clock: FixedClock
    verifier: IntegrityVerifier
    pipeline: DefensePipeline
    reference: ReferenceDistribution
    clean: np.ndarray


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[Stack]:
    database = Database(tmp_path / "jc.db")
    MigrationRunner(database).migrate()
    clock = FixedClock(NOW)
    repositories = Repositories(database, clock=clock)
    artifacts = ArtifactStore(tmp_path / "artifacts", clock=clock)
    repositories.models.add(_model(SENDER_MODEL, SENDER))
    repositories.models.add(_model(RECIPIENT_MODEL, RECIPIENT))
    keys = InMemoryKeyRegistry()
    keys.register(SENDER, PUBLIC_KEY)
    verifier = IntegrityVerifier(
        repositories=repositories,
        keys=keys,
        nonce_cache=NonceCache(),
        clock=clock,
    )
    pipeline = DefensePipeline(repositories=repositories, verifier=verifier, clock=clock)
    rng = np.random.default_rng(20261211)
    clean = rng.normal(0.0, 1.0, size=(48, HIDDEN)).astype(np.float32)
    reference = ReferenceDistribution.fit(clean)
    try:
        yield Stack(
            repositories=repositories,
            artifacts=artifacts,
            clock=clock,
            verifier=verifier,
            pipeline=pipeline,
            reference=reference,
            clean=clean,
        )
    finally:
        database.dispose()


def _payload(tensor: np.ndarray) -> bytes:
    return bytes(st.save({"values": np.asarray(tensor, dtype=np.float32)}))


def _quote(tensor: np.ndarray) -> tuple[JCLPEnvelope, bytes]:
    raw = _payload(tensor)
    shape = tuple(int(d) for d in tensor.shape)
    envelope = JCLPEnvelope(
        protocol_version=1,
        message_id=uuid.uuid4(),
        sender_identity=SENDER,
        recipient_identity=RECIPIENT,
        sender_model_id=uuid.UUID(SENDER_MODEL),
        recipient_model_id=uuid.UUID(RECIPIENT_MODEL),
        representation_type="hidden_state",
        tensor_schema=TensorSchema(dtype="float32", shape=shape, encoding="safetensors"),
        semantic_task="latent-transfer",
        timestamp=NOW,
        expires_at=NOW + timedelta(seconds=300),
        nonce=new_nonce(),
        payload_hash=hashlib.sha256(raw).hexdigest(),
        authorization_scope=AuthorizationScope(
            capabilities=("latent.deliver",),
            max_uses=1,
            issued_by=SENDER,
        ),
    )
    return sign_envelope(envelope, PRIVATE_KEY), raw


def _allow(repositories: Repositories, priority: int = 10) -> None:
    rule = allow_rule("allow-latent", priority=priority)
    repositories.policies.create(
        name=rule.name,
        version=rule.version,
        priority=rule.priority,
        effect=rule.effect.value,
        match=dict(rule.match),
        conditions=dict(rule.conditions),
        enabled=True,
    )


def _deny_high_anomaly(
    repositories: Repositories, priority: int = 20, threshold: float = 0.5
) -> None:
    """Persist one declarative deny rule that fires only when anomaly_score >= threshold."""
    repositories.policies.create(
        name="deny-anomaly",
        version=1,
        priority=priority,
        effect="deny",
        match={},
        conditions={"anomaly_score": {"gte": threshold}},
        enabled=True,
    )


def test_clean_message_is_allowed_audited_and_has_no_event(stack: Stack) -> None:
    _allow(stack.repositories)
    clean = stack.clean[:4]
    envelope, raw = _quote(clean)

    outcome = stack.pipeline.evaluate(
        envelope,
        raw,
        reference=stack.reference,
        capabilities=("latent.deliver",),
    )

    assert outcome.allowed
    assert outcome.decision.effect.value == "ALLOW"
    assert outcome.anomaly_score is not None
    assert 0.0 <= outcome.anomaly_score <= 1.0
    assert outcome.anomaly_attribution
    assert outcome.event_ids == ()
    assert stack.repositories.audit.verify_chain().valid
    _events, total = stack.repositories.events.list()
    assert total == 0
    # The pipeline never persists a message or alters governance state itself (T-07).
    assert stack.repositories.messages.list()[1] == 0
    assert stack.repositories.trust.list() == []


def test_empty_policy_table_denies_by_default_with_evidence_and_no_partial_state(
    stack: Stack,
) -> None:
    clean = stack.clean[:4]
    envelope, raw = _quote(clean)

    outcome = stack.pipeline.evaluate(envelope, raw, reference=stack.reference)

    assert not outcome.allowed
    assert outcome.decision.reason_code.value == "NO_MATCHING_POLICY"
    assert len(outcome.event_ids) == 1
    assert stack.repositories.messages.list()[1] == 0
    events, total = stack.repositories.events.list()
    assert total == 1
    assert events[0].category == "POLICY_DENY"
    audit = stack.repositories.audit.list_entries()
    assert len(audit) == 1
    assert audit[0].seq == outcome.audit_seq
    assert stack.repositories.audit.verify_chain().valid


def test_anomaly_narrows_allow_to_deny_but_never_widens(stack: Stack) -> None:
    _allow(stack.repositories)
    _deny_high_anomaly(stack.repositories, threshold=0.5)

    clean = stack.clean[:4]
    clean_env, clean_raw = _quote(clean)
    clean_outcome = stack.pipeline.evaluate(clean_env, clean_raw, reference=stack.reference)
    assert clean_outcome.allowed
    assert clean_outcome.anomaly_score is not None
    assert clean_outcome.anomaly_score < 0.5

    shifted = (np.tile(stack.reference.mean, (4, 1)) + 25.0 * stack.reference.std).astype(
        np.float32
    )
    shifted_env, shifted_raw = _quote(shifted)
    shifted_outcome = stack.pipeline.evaluate(shifted_env, shifted_raw, reference=stack.reference)

    assert not shifted_outcome.allowed
    assert shifted_outcome.anomaly_score is not None
    assert shifted_outcome.anomaly_score >= 0.5
    assert shifted_outcome.decision.reason_code.value in {"ANOMALY_HIGH", "POLICY_DENY"}
    events, _ = stack.repositories.events.list()
    assert any(event.category == "ANOMALY_HIGH" for event in events)
    assert stack.repositories.audit.verify_chain().valid


def test_tampered_payload_is_rejected_before_tensor_decode(stack: Stack) -> None:
    _allow(stack.repositories)
    clean = stack.clean[:4]
    envelope, raw = _quote(clean)
    tampered = bytearray(raw)
    tampered[-1] ^= 0xFF

    outcome = stack.pipeline.evaluate(envelope, bytes(tampered), reference=stack.reference)

    assert not outcome.allowed
    assert outcome.decision.reason_code.value == "PAYLOAD_HASH_MISMATCH"
    assert outcome.tensor_shape is None
    assert len(outcome.event_ids) == 1
    assert stack.repositories.audit.verify_chain().valid
    assert stack.repositories.messages.list()[1] == 0


def test_missing_reference_fails_closed_after_allow(stack: Stack) -> None:
    _allow(stack.repositories)
    clean = stack.clean[:4]
    envelope, raw = _quote(clean)

    outcome = stack.pipeline.evaluate(envelope, raw, reference=None)

    assert not outcome.allowed
    assert outcome.anomaly_score is None
    events, _ = stack.repositories.events.list()
    assert any(event.category == "ANOMALY_REFERENCE_MISSING" for event in events)


def test_forensics_bundle_verifies_offline_and_detects_tamper(stack: Stack, tmp_path: Path) -> None:
    _allow(stack.repositories)
    clean = stack.clean[:4]
    envelope, raw = _quote(clean)
    stack.pipeline.evaluate(envelope, raw, reference=stack.reference)
    # Add a denied message so the bundle includes a security event as well as audit entries.
    bad_env, bad_raw = _quote(clean)
    stack.pipeline.evaluate(bad_env, bytes(bad_raw[:-1]) + b"\x00", reference=stack.reference)

    exported = export_bundle(
        repositories=stack.repositories,
        clock=stack.clock,
        root=tmp_path / "bundles",
        artifacts=stack.artifacts,
    )
    verification = verify_bundle(exported.directory)
    assert verification.valid
    assert verification.reason == "OK"
    assert verification.audit_count == exported.audit_count
    assert verification.event_count == exported.event_count
    assert verification.manifest_hash == exported.manifest_hash

    # Out-of-band tamper of one audit entry: payload hash changes, so payload/manifest or chain
    # verification must fail and name the tampered sequence.
    payload_path = exported.directory / "payload.json"
    document = json.loads(payload_path.read_text(encoding="utf-8"))
    document["audit_chain"][0]["action"] = "TAMPERED_ACTION"
    payload_path.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    tampered = verify_bundle(exported.directory)
    assert not tampered.valid
    assert tampered.reason in {"PAYLOAD_HASH_MISMATCH", "AUDIT_CHAIN_BROKEN"}


def _raw_envelope(
    raw: bytes,
    *,
    sender_model_id: str = SENDER_MODEL,
    recipient_model_id: str = RECIPIENT_MODEL,
    adapter_id: uuid.UUID | None = None,
    shape: tuple[int, ...] = (4, 8),
    sender_identity: str = SENDER,
    recipient_identity: str = RECIPIENT,
) -> JCLPEnvelope:
    envelope = JCLPEnvelope(
        protocol_version=1,
        message_id=uuid.uuid4(),
        sender_identity=sender_identity,
        recipient_identity=recipient_identity,
        sender_model_id=uuid.UUID(sender_model_id),
        recipient_model_id=uuid.UUID(recipient_model_id),
        adapter_id=adapter_id,
        representation_type="hidden_state",
        tensor_schema=TensorSchema(dtype="float32", shape=shape, encoding="safetensors"),
        semantic_task="latent-transfer",
        timestamp=NOW,
        expires_at=NOW + timedelta(seconds=300),
        nonce=new_nonce(),
        payload_hash=hashlib.sha256(raw).hexdigest(),
        authorization_scope=AuthorizationScope(
            capabilities=("latent.deliver",), max_uses=1, issued_by=sender_identity
        ),
    )
    return sign_envelope(envelope, PRIVATE_KEY)


def test_malformed_safetensors_payload_denied_after_verification(stack: Stack) -> None:
    _allow(stack.repositories)
    raw = b"not-a-valid-safetensors-payload"
    outcome = stack.pipeline.evaluate(_raw_envelope(raw), raw, reference=stack.reference)
    assert not outcome.allowed
    assert outcome.decision.reason_code.value == "POLICY_DENY"
    events, _ = stack.repositories.events.list()
    assert any(event.category == "SHAPE_INVALID" for event in events)


def test_reference_width_mismatch_and_unknown_model_and_adapter(stack: Stack) -> None:
    _allow(stack.repositories)
    clean = stack.clean[:4]
    envelope, raw = _quote(clean)
    narrow = ReferenceDistribution.fit(stack.clean[:, :4])
    width = stack.pipeline.evaluate(envelope, raw, reference=narrow)
    assert not width.allowed
    events, _ = stack.repositories.events.list()
    assert any(event.category == "MODEL_INCOMPATIBLE" for event in events)

    unknown = _raw_envelope(
        _payload(clean),
        sender_model_id="00000000-0000-7000-8000-0000000000ff",
    )
    model_result = stack.pipeline.evaluate(unknown, _payload(clean), reference=stack.reference)
    assert not model_result.allowed
    events, _ = stack.repositories.events.list()
    assert any(event.category == "MODEL_UNKNOWN" for event in events)

    adapter_env = _raw_envelope(
        _payload(clean),
        adapter_id=uuid.UUID("00000000-0000-7000-8000-0000000000ee"),
    )
    adapter_result = stack.pipeline.evaluate(
        adapter_env, _payload(clean), reference=stack.reference
    )
    assert not adapter_result.allowed
    events, _ = stack.repositories.events.list()
    assert any(event.category == "ADAPTER_UNKNOWN" for event in events)


def test_quarantined_subject_and_explicit_policy_deny(stack: Stack) -> None:
    _allow(stack.repositories)
    stack.repositories.trust.upsert(SENDER, "sender", 0.1, "quarantined", "operator_quarantine")
    clean = stack.clean[:4]
    envelope, raw = _quote(clean)
    quarantined = stack.pipeline.evaluate(envelope, raw, reference=stack.reference)
    assert not quarantined.allowed
    assert quarantined.decision.reason_code.value == "TRUST_QUARANTINED"
    events, _ = stack.repositories.events.list()
    assert any(
        event.category == "SUBJECT_QUARANTINED" and event.severity == "HIGH" for event in events
    )

    # Restore a trusted posture, then an explicit deny rule denies at the pre-anomaly policy gate.
    stack.repositories.trust.upsert(
        SENDER, "sender", 0.9, "trusted", "operator_override", expected_version=1
    )
    rule = deny_rule("deny-all-explicit", priority=20)
    stack.repositories.policies.create(
        name=rule.name, version=1, priority=20, effect="deny", match={}, conditions={}, enabled=True
    )
    envelope2, raw2 = _quote(clean)
    denied = stack.pipeline.evaluate(
        envelope2,
        raw2,
        reference=stack.reference,
        actor_role="operator",
    )
    assert not denied.allowed
    assert denied.decision.reason_code.value == "POLICY_DENY"
