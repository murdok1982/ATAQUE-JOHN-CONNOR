"""Executable proof of the fixed, fail-closed verification order.

``ARCHITECTURE.md §2.4`` (steps 12-17) and ``SECURITY_MODEL.md §5`` fix the order
``structure -> freshness -> integrity -> signature`` and forbid touching a payload before every
pre-tensor gate has passed. This suite observes that order instead of trusting the docstring:

* every gate is called, in order, on the happy path;
* a structure failure never reaches the payload object (the probe explodes if it is touched);
* a freshness failure happens before any digest is computed;
* an integrity failure happens before Ed25519 is invoked;
* each failure returns the documented code/severity and appends exactly one security event;
* a success appends none;
* a replay is rejected at the freshness gate before the payload is hashed again.

Everything is real: a migrated SQLite database, the append-only event chain, a real Ed25519 key and
the real protocol value objects. No network, no model load, no pickle.
"""

from __future__ import annotations

import dataclasses
import hashlib
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

# Importing ``john_connor.storage.repositories`` first trips a pre-existing package-init cycle:
# ``storage.repositories`` imports ``experiments.definition``, whose package ``__init__`` imports
# ``experiments.runner``, which imports ``storage.repositories`` again. The composition root imports
# ``experiments`` first, so this suite mirrors that order; the cycle itself is outside this task.
import john_connor.experiments  # noqa: F401  (import-order guard, see note above)
from john_connor.core.clock import FixedClock
from john_connor.core.errors import ValidationFailure
from john_connor.defense.decision import Decision, DecisionEffect, ReasonCode
from john_connor.defense.verifier import (
    MAX_LATENT_PAYLOAD_BYTES,
    IntegrityVerifier,
    RejectionMeta,
    VerificationResult,
    VerificationStage,
    rejection_meta,
)
from john_connor.forensics.events import EVENT_GENESIS_HASH, MAX_DETAIL_CHARS
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.envelope import (
    PROTOCOL_VERSION,
    AuthorizationScope,
    JCLPEnvelope,
    TensorSchema,
)
from john_connor.protocol.nonce import NonceCache, new_nonce
from john_connor.protocol.signing import InMemoryKeyRegistry, sign_envelope
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import (
    AUDIT_GENESIS_HASH,
    EventSeverity,
    Repositories,
    SecurityEvent,
)

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
SENDER = "sender_model"
RECIPIENT = "recipient_model"
SENDER_MODEL = "00000000-0000-7000-8000-000000000001"
RECIPIENT_MODEL = "00000000-0000-7000-8000-000000000002"
MESSAGE_ID = "00000000-0000-7000-8000-0000000000aa"
PAYLOAD = b"latent-payload-bytes-that-must-never-be-deserialized"

#: Fixed seed (never time-derived, ``SECURITY_MODEL.md §8``).
PRIVATE_KEY = hashlib.sha256(b"jc-verifier-order-key").digest()
PUBLIC_KEY = Ed25519PrivateKey.from_private_bytes(PRIVATE_KEY).public_key().public_bytes_raw()


class ExplodingPayload:
    """A payload probe that fails the test if the verifier looks at it at all."""

    def __bytes__(self) -> bytes:
        raise AssertionError("payload must not be converted to bytes before the integrity gate")

    def __len__(self) -> int:
        raise AssertionError("payload must not be sized before the integrity gate")

    def __iter__(self) -> Iterator[bytes]:
        raise AssertionError("payload must not be iterated: no deserialization is permitted")

    def __getitem__(self, index: int) -> bytes:
        raise AssertionError("payload must not be indexed")


@dataclass(frozen=True, slots=True)
class VerifierStack:
    """The real verifier wired to a migrated database, one key and a replay cache."""

    repositories: Repositories
    registry: InMemoryKeyRegistry
    clock: FixedClock
    verifier: IntegrityVerifier


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[VerifierStack]:
    database = Database(tmp_path / "jc.db")
    MigrationRunner(database).migrate()
    clock = FixedClock(NOW)
    repositories = Repositories(database, clock=clock)
    registry = InMemoryKeyRegistry()
    registry.register(SENDER, PUBLIC_KEY)
    verifier = IntegrityVerifier(
        repositories=repositories,
        keys=registry,
        nonce_cache=NonceCache(),
        clock=clock,
    )
    try:
        yield VerifierStack(
            repositories=repositories,
            registry=registry,
            clock=clock,
            verifier=verifier,
        )
    finally:
        database.dispose()


def _envelope(
    *,
    model_copy: dict[str, object] | None = None,
    plaintimestamp: datetime | None = None,
    ttl_seconds: int = 300,
    payload: bytes = PAYLOAD,
) -> JCLPEnvelope:
    """Build and sign a deterministic envelope, optionally replaced by a tampered copy."""
    timestamp = NOW if plaintimestamp is None else plaintimestamp
    envelope = JCLPEnvelope(
        protocol_version=1,
        message_id=uuid.UUID(MESSAGE_ID),
        sender_identity=SENDER,
        recipient_identity=RECIPIENT,
        sender_model_id=uuid.UUID(SENDER_MODEL),
        recipient_model_id=uuid.UUID(RECIPIENT_MODEL),
        representation_type="hidden_state",
        tensor_schema=TensorSchema(dtype="float32", shape=(4, 8), encoding="raw_le"),
        semantic_task="latent-transfer",
        timestamp=timestamp,
        expires_at=timestamp + timedelta(seconds=ttl_seconds),
        nonce=new_nonce(),
        payload_hash=hashlib.sha256(payload).hexdigest(),
        authorization_scope=AuthorizationScope(
            capabilities=("latent.deliver",),
            max_uses=1,
            issued_by=SENDER,
        ),
    )
    signed = sign_envelope(envelope, PRIVATE_KEY)
    if model_copy is not None:
        return signed.model_copy(update=model_copy)
    return signed


def _events(stack: VerifierStack) -> list[SecurityEvent]:
    events, _total = stack.repositories.events.list(limit=100, offset=0)
    return events


def test_verification_order_is_observable_and_complete(
    stack: VerifierStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every gate runs exactly once, in the documented order, on the happy path."""
    order: list[str] = []
    originals = {
        name: getattr(IntegrityVerifier, f"_check_{name}")
        for name in ("structure", "freshness", "integrity", "signature")
    }

    def recorder(name: str) -> object:
        def wrapper(self: IntegrityVerifier, *args: object, **kwargs: object) -> object:
            order.append(name)
            return originals[name](self, *args, **kwargs)

        return wrapper

    for name in originals:
        monkeypatch.setattr(IntegrityVerifier, f"_check_{name}", recorder(name))

    result = stack.verifier.verify(_envelope(), PAYLOAD)

    assert result.allowed is True
    assert result.stage is VerificationStage.COMPLETE
    assert order == ["structure", "freshness", "integrity", "signature"]
    assert stack.verifier.verification_order == (
        VerificationStage.STRUCTURE,
        VerificationStage.FRESHNESS,
        VerificationStage.INTEGRITY,
        VerificationStage.SIGNATURE,
    )
    assert _events(stack) == []


def test_structure_failure_never_touches_the_payload(stack: VerifierStack) -> None:
    """A malformed envelope is rejected without reading, sizing or iterating the payload."""
    probe = ExplodingPayload()

    result = stack.verifier.verify(b'{"protocol_version": 1,', probe)  # type: ignore[arg-type]

    assert result.allowed is False
    assert result.stage is VerificationStage.STRUCTURE
    assert result.rejection_code is RejectionCode.SCHEMA_INVALID
    assert result.envelope is None
    assert result.payload_hash is None
    events = _events(stack)
    assert len(events) == 1
    assert events[0].severity is EventSeverity.LOW
    assert events[0].category == RejectionCode.SCHEMA_INVALID.value
    assert events[0].prev_hash == EVENT_GENESIS_HASH


def test_freshness_failure_happens_before_any_digest(
    stack: VerifierStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An expired envelope is refused before the integrity gate computes a digest."""
    digest_calls: list[bytes] = []

    def exploding_digest(data: bytes) -> str:
        digest_calls.append(data)
        raise AssertionError("digest must not be computed for a stale envelope")

    monkeypatch.setattr("john_connor.defense.verifier.sha256_bytes", exploding_digest)
    expired = _envelope(plaintimestamp=NOW - timedelta(seconds=3600))

    result = stack.verifier.verify(expired, ExplodingPayload())  # type: ignore[arg-type]

    assert digest_calls == []
    assert result.allowed is False
    assert result.stage is VerificationStage.FRESHNESS
    assert result.rejection_code is RejectionCode.EXPIRED
    events = _events(stack)
    assert len(events) == 1
    assert events[0].severity is EventSeverity.MEDIUM


def test_integrity_failure_happens_before_the_signature(
    stack: VerifierStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A substituted payload is refused at the integrity gate; Ed25519 is never invoked."""
    signature_calls: list[bytes] = []

    def exploding_verify(public_raw: bytes, signature_hex: object, message: bytes) -> bool:
        signature_calls.append(public_raw)
        raise AssertionError("the signature gate must not run after an integrity failure")

    monkeypatch.setattr("john_connor.defense.verifier.verify_bytes", exploding_verify)
    envelope = _envelope()
    tampered = bytearray(PAYLOAD)
    tampered[-1] ^= 0xFF

    result = stack.verifier.verify(envelope, bytes(tampered))

    assert signature_calls == []
    assert result.allowed is False
    assert result.stage is VerificationStage.INTEGRITY
    assert result.rejection_code is RejectionCode.DIGEST_MISMATCH
    assert result.decision.effect is DecisionEffect.DENY
    assert result.decision.reason_code is ReasonCode.PAYLOAD_HASH_MISMATCH
    events = _events(stack)
    assert len(events) == 1
    assert events[0].severity is EventSeverity.HIGH
    assert events[0].category == RejectionCode.DIGEST_MISMATCH.value


def test_replay_is_rejected_before_the_payload_is_hashed(stack: VerifierStack) -> None:
    """The second presentation of an accepted envelope fails at freshness, payload untouched."""
    envelope = _envelope()
    assert stack.verifier.verify(envelope, PAYLOAD).allowed is True

    result = stack.verifier.verify(envelope, ExplodingPayload())  # type: ignore[arg-type]

    assert result.allowed is False
    assert result.stage is VerificationStage.FRESHNESS
    assert result.rejection_code is RejectionCode.NONCE_REPLAY
    events = _events(stack)
    assert len(events) == 1
    assert events[0].severity is EventSeverity.MEDIUM
    assert events[0].category == RejectionCode.NONCE_REPLAY.value


@pytest.mark.parametrize(
    ("case", "expected_code", "expected_severity", "expected_stage"),
    [
        ("unknown_version", RejectionCode.VERSION_UNSUPPORTED, EventSeverity.LOW, "structure"),
        ("boolean_version", RejectionCode.VERSION_UNSUPPORTED, EventSeverity.LOW, "structure"),
        ("string_version", RejectionCode.VERSION_UNSUPPORTED, EventSeverity.LOW, "structure"),
        ("not_an_envelope", RejectionCode.SCHEMA_INVALID, EventSeverity.LOW, "structure"),
        ("lifetime_too_long", RejectionCode.SCHEMA_INVALID, EventSeverity.LOW, "freshness"),
        ("timestamp_skew", RejectionCode.TIMESTAMP_SKEW, EventSeverity.MEDIUM, "freshness"),
        ("payload_too_large", RejectionCode.SIZE_LIMIT, EventSeverity.LOW, "integrity"),
        (
            "missing_payload_and_digest",
            RejectionCode.SCHEMA_INVALID,
            EventSeverity.LOW,
            "integrity",
        ),
        ("tampered_payload", RejectionCode.DIGEST_MISMATCH, EventSeverity.HIGH, "integrity"),
        ("tampered_digest", RejectionCode.DIGEST_MISMATCH, EventSeverity.HIGH, "signature"),
        ("missing_signature", RejectionCode.SIGNATURE_MISSING, EventSeverity.HIGH, "signature"),
        ("tampered_signature", RejectionCode.SIGNATURE_INVALID, EventSeverity.HIGH, "signature"),
    ],
)
def test_each_failure_returns_its_code_and_appends_exactly_one_event(
    stack: VerifierStack,
    case: str,
    expected_code: RejectionCode,
    expected_severity: EventSeverity,
    expected_stage: str,
) -> None:
    """Each failure family maps to one stable code, one severity and one event."""
    payload: object = PAYLOAD
    envelope: object
    if case == "unknown_version":
        envelope = _envelope(model_copy={"protocol_version": 2})
    elif case == "boolean_version":
        envelope = _envelope(model_copy={"protocol_version": True})
    elif case == "string_version":
        envelope = _envelope(model_copy={"protocol_version": "1"})
    elif case == "not_an_envelope":
        envelope = 12345
    elif case == "lifetime_too_long":
        envelope = _envelope(
            model_copy={"expires_at": NOW + timedelta(seconds=901)},
        )
    elif case == "timestamp_skew":
        envelope = _envelope(plaintimestamp=NOW - timedelta(seconds=400), ttl_seconds=900)
    elif case == "payload_too_large":
        envelope = _envelope()
        payload = b"\x00" * (MAX_LATENT_PAYLOAD_BYTES + 1)
    elif case == "missing_payload_and_digest":
        envelope = _envelope()
        payload = None
    elif case == "tampered_payload":
        envelope = _envelope()
        payload = PAYLOAD + b"!"
    elif case == "tampered_digest":
        envelope = _envelope(model_copy={"signed_digest": "0" * 64})
    elif case == "missing_signature":
        envelope = _envelope(
            model_copy={"signature": None, "signed_digest": None, "signer_key_id": None},
        )
    else:
        envelope = _envelope(model_copy={"signature": "0" * 128})

    result = stack.verifier.verify(envelope, payload)  # type: ignore[arg-type]

    assert result.allowed is False
    assert result.decision.effect is DecisionEffect.DENY
    assert result.rejection_code is expected_code
    assert result.stage.value == expected_stage
    events = _events(stack)
    assert len(events) == 1
    assert events[0].severity is expected_severity
    assert events[0].category == expected_code.value
    assert events[0].detail_json != ""
    assert len(events[0].detail_json) <= MAX_DETAIL_CHARS
    assert result.event is not None
    assert result.event.entry_hash == events[0].entry_hash


def test_allow_path_emits_no_events_and_reports_the_verified_digest(
    stack: VerifierStack,
) -> None:
    """A fully verified envelope is allowed, with no evidence row and the observed digest."""
    envelope = _envelope()

    result = stack.verifier.verify(envelope, PAYLOAD, expected_payload_hash=envelope.payload_hash)

    assert result.allowed is True
    assert result.rejection_code is None
    assert result.decision.reason_code is ReasonCode.SIGNATURE_VALID
    assert result.payload_hash == hashlib.sha256(PAYLOAD).hexdigest()
    assert result.event is None
    assert result.envelope is not None
    assert result.envelope.message_id == envelope.message_id
    assert _events(stack) == []


def test_two_failures_chain_their_events(stack: VerifierStack) -> None:
    """The second event links to the first: evidence is a chain, not a bag of rows."""
    first = stack.verifier.verify(b"{}", None)
    second = stack.verifier.verify(b"[]", None)

    assert first.rejection_code is RejectionCode.SCHEMA_INVALID
    assert second.rejection_code is RejectionCode.SCHEMA_INVALID
    events = _events(stack)
    assert len(events) == 2
    newest, oldest = events
    assert oldest.prev_hash == EVENT_GENESIS_HASH
    assert newest.prev_hash == oldest.entry_hash
    assert len({event.entry_hash for event in events}) == 2
    assert len({event.request_id for event in events}) == 2


def test_event_detail_carries_no_payload_and_stays_bounded(stack: VerifierStack) -> None:
    """The evidence detail is identifiers, digests and bounds - never payload contents."""
    oversized = b"JC-PAYLOAD-MARKER" * ((MAX_LATENT_PAYLOAD_BYTES // 17) + 1)

    result = stack.verifier.verify(_envelope(payload=oversized), oversized)

    assert result.rejection_code is RejectionCode.SIZE_LIMIT
    events = _events(stack)
    assert len(events) == 1
    detail = events[0].detail_json
    assert "JC-PAYLOAD-MARKER" not in detail
    assert "payload_bytes" in detail
    assert len(detail) <= MAX_DETAIL_CHARS


def test_every_rejection_code_has_metadata() -> None:
    """The severity table covers the whole closed rejection catalogue."""
    for code in RejectionCode:
        meta = rejection_meta(code)
        assert isinstance(meta, RejectionMeta)
        assert meta.severity in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert meta.explanation
    with pytest.raises(ValidationFailure):
        rejection_meta("NOT_A_CODE")  # type: ignore[arg-type]


def test_verification_result_is_a_frozen_value_object() -> None:
    """The result cannot be mutated after a decision has been taken."""
    assert dataclasses.is_dataclass(VerificationResult)
    assert VerificationResult.__dataclass_params__.frozen is True
    assert "__slots__" in VerificationResult.__dict__


def test_rejection_result_cannot_be_forged_as_allowed() -> None:
    """The result type refuses an ALLOW decision without the complete stage or with an event."""
    allow = Decision.allow(explanation="forged", decided_at=NOW)
    with pytest.raises(ValidationFailure):
        VerificationResult(
            decision=allow,
            stage=VerificationStage.SIGNATURE,
            rejection_code=None,
            envelope=None,
            payload_hash=None,
            request_id=MESSAGE_ID,
            event=None,
        )


def test_verifier_rejects_malformed_collaborators(tmp_path: Path) -> None:
    """Wiring errors fail fast at construction instead of at the first message."""
    database = Database(tmp_path / "jc.db")
    MigrationRunner(database).migrate()
    try:
        repositories = Repositories(database, clock=FixedClock(NOW))
        with pytest.raises(ValidationFailure):
            IntegrityVerifier(
                repositories=repositories,
                keys="not-a-registry",  # type: ignore[arg-type]
                nonce_cache=NonceCache(),
                clock=FixedClock(NOW),
            )
        with pytest.raises(ValidationFailure):
            IntegrityVerifier(
                repositories=repositories,
                keys=InMemoryKeyRegistry(),
                nonce_cache=object(),  # type: ignore[arg-type]
                clock=FixedClock(NOW),
            )
        with pytest.raises(ValidationFailure):
            IntegrityVerifier(
                repositories=repositories,
                keys=InMemoryKeyRegistry(),
                nonce_cache=NonceCache(),
                clock="not-a-clock",  # type: ignore[arg-type]
            )
    finally:
        database.dispose()


def test_event_genesis_matches_the_repository_genesis() -> None:
    """The verifier's chain genesis is the repository's genesis (no silent divergence)."""
    assert EVENT_GENESIS_HASH == AUDIT_GENESIS_HASH
    assert PROTOCOL_VERSION == 1
