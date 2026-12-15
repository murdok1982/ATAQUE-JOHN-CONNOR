"""Contract tests for :class:`john_connor.defense.verifier.IntegrityVerifier`.

These are the executable invariants of the verifier seam (``ARCHITECTURE.md §2.3``):

* the public surface is typed: the constructor takes keyword-only collaborators, ``verify`` returns
  :class:`VerificationResult`` and every rejection carries a stable
  :class:`~john_connor.protocol.codes.RejectionCode`;
* a valid envelope signed by the key bound to its sender is allowed and produces **no** event;
* a tampered payload, a tampered signature, a tampered canonical digest, an independently resolved
  digest that disagrees with the envelope, an expired envelope, a replayed nonce and an unsupported
  protocol version are all rejected with the documented code/severity and exactly one event;
* the payload is never deserialised: only the digest is streamed, and a foreign object is rejected
  without ever invoking ``__bytes__``/``__iter__``;
* integrity may be skipped **only** when the caller supplies the digest it already verified.

The stack is real: a migrated SQLite database, the append-only event chain, a key fixed by a seed
(never time-derived) and real Ed25519 signatures. No network, no model, no pickle.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import get_args, get_type_hints

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

# Importing ``john_connor.storage.repositories`` first trips a pre-existing package-init cycle:
# ``storage.repositories`` imports ``experiments.definition``, whose package ``__init__`` imports
# ``experiments.runner``, which imports ``storage.repositories`` again. The composition root imports
# ``experiments`` first, so this suite mirrors that order; the cycle itself is outside this task.
import john_connor.experiments  # noqa: F401  (import-order guard, see note above)
from john_connor.core.clock import FixedClock
from john_connor.core.errors import ValidationFailure
from john_connor.defense.decision import DecisionEffect, ReasonCode
from john_connor.defense.verifier import (
    IntegrityVerifier,
    KeyResolver,
    NonceCacheLike,
    VerificationResult,
    VerificationStage,
    rejection_meta,
)
from john_connor.protocol.canonical import canonical_json_bytes
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.envelope import (
    PROTOCOL_VERSION,
    AuthorizationScope,
    JCLPEnvelope,
    TensorSchema,
)
from john_connor.protocol.nonce import NonceCache, new_nonce
from john_connor.protocol.signing import (
    InMemoryKeyRegistry,
    derive_key_id,
    generate_keypair,
    sign_envelope,
)
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import EventSeverity, Repositories, SecurityEvent

pytestmark = pytest.mark.contract

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
SENDER = "sender_model"
RECIPIENT = "recipient_model"
SENDER_MODEL = "00000000-0000-7000-8000-000000000001"
RECIPIENT_MODEL = "00000000-0000-7000-8000-000000000002"
MESSAGE_ID = "00000000-0000-7000-8000-0000000000aa"
PAYLOAD = b"latent-payload-bytes-for-the-contract-suite"

#: Fixed seed (``SECURITY_MODEL.md §8``: never derived from time or an experiment seed).
PRIVATE_KEY = hashlib.sha256(b"jc-verifier-contract-key").digest()
PUBLIC_KEY = Ed25519PrivateKey.from_private_bytes(PRIVATE_KEY).public_key().public_bytes_raw()


class PayloadProbe:
    """A probe that records any attempt to convert, size or iterate it."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __bytes__(self) -> bytes:
        self.calls.append("__bytes__")
        raise AssertionError("the verifier must never convert a foreign payload object")

    def __len__(self) -> int:
        self.calls.append("__len__")
        raise AssertionError("the verifier must never size a foreign payload object")

    def __iter__(self) -> Iterator[bytes]:
        self.calls.append("__iter__")
        raise AssertionError("the verifier must never iterate a payload (no deserialization)")

    def __getitem__(self, index: int) -> bytes:
        self.calls.append("__getitem__")
        raise AssertionError("the verifier must never index a payload")


@dataclass(frozen=True, slots=True)
class Stack:
    """The real verifier wired to a migrated database and one bound sender key."""

    repositories: Repositories
    registry: InMemoryKeyRegistry
    clock: FixedClock
    verifier: IntegrityVerifier


def _build_envelope(
    *,
    timestamp: datetime = NOW,
    ttl_seconds: int = 300,
    payload: bytes = PAYLOAD,
    nonce: str | None = None,
) -> JCLPEnvelope:
    """Return a signed v1 envelope for the fixed sender/recipient pair."""
    import uuid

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
        nonce=new_nonce() if nonce is None else nonce,
        payload_hash=hashlib.sha256(payload).hexdigest(),
        authorization_scope=AuthorizationScope(
            capabilities=("latent.deliver",),
            max_uses=1,
            issued_by=SENDER,
        ),
    )
    return sign_envelope(envelope, PRIVATE_KEY)


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[Stack]:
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
        yield Stack(
            repositories=repositories,
            registry=registry,
            clock=clock,
            verifier=verifier,
        )
    finally:
        database.dispose()


def _events(stack: Stack) -> list[SecurityEvent]:
    events, _total = stack.repositories.events.list(limit=100, offset=0)
    return events


def _assert_rejection(
    stack: Stack,
    result: VerificationResult,
    code: RejectionCode,
    severity: EventSeverity,
) -> None:
    assert result.allowed is False
    assert result.decision.effect is DecisionEffect.DENY
    assert result.rejection_code is code
    events = _events(stack)
    assert len(events) == 1
    assert events[0].category == code.value
    assert events[0].severity is severity
    assert result.event is not None
    assert result.event.entry_hash == events[0].entry_hash


# --------------------------------------------------------------------------------------------------
# Typed public surface
# --------------------------------------------------------------------------------------------------


def test_verify_is_typed_and_keyword_only_where_it_matters() -> None:
    """The verifier's boundary is explicit: keywords for credentials, a typed result."""
    signature = inspect.signature(IntegrityVerifier.verify)
    parameters = signature.parameters
    assert list(parameters) == [
        "self",
        "envelope",
        "payload",
        "public_key",
        "expected_payload_hash",
    ]
    assert parameters["payload"].default is None
    assert parameters["public_key"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["expected_payload_hash"].kind is inspect.Parameter.KEYWORD_ONLY

    hints = get_type_hints(IntegrityVerifier.verify)
    assert hints["return"] is VerificationResult
    assert JCLPEnvelope in get_args(hints["envelope"])
    assert set(get_args(hints["payload"])) >= {bytes, bytearray, memoryview}

    constructor = inspect.signature(IntegrityVerifier.__init__).parameters
    assert list(constructor) == ["self", "repositories", "keys", "nonce_cache", "clock"]
    for name in ("repositories", "keys", "nonce_cache", "clock"):
        assert constructor[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_result_is_a_frozen_slots_dataclass_with_the_documented_fields() -> None:
    """The result is an immutable value object, not a mutable bag of checks."""
    fields = VerificationResult.__dataclass_fields__
    assert list(fields) == [
        "decision",
        "stage",
        "rejection_code",
        "envelope",
        "payload_hash",
        "request_id",
        "event",
    ]
    assert VerificationResult.__dataclass_params__.frozen is True
    assert "__slots__" in VerificationResult.__dict__


def test_collaborator_protocols_accept_the_real_implementations() -> None:
    """Structural typing is checked at runtime, so a wrong collaborator cannot slip through."""
    registry = InMemoryKeyRegistry()
    assert isinstance(registry, KeyResolver)
    assert isinstance(NonceCache(), NonceCacheLike)
    assert not isinstance(object(), KeyResolver)


# --------------------------------------------------------------------------------------------------
# Accepted path
# --------------------------------------------------------------------------------------------------


def test_valid_envelope_is_allowed_without_evidence(stack: Stack) -> None:
    """A correctly signed, fresh envelope passes every gate and writes no event."""
    envelope = _build_envelope()

    result = stack.verifier.verify(envelope, PAYLOAD)

    assert result.allowed is True
    assert result.stage is VerificationStage.COMPLETE
    assert result.rejection_code is None
    assert result.event is None
    assert result.payload_hash == envelope.payload_hash
    assert result.decision.reason_code is ReasonCode.SIGNATURE_VALID
    assert result.request_id == str(uuid.UUID(result.request_id))
    assert _events(stack) == []


def test_json_envelope_bytes_round_trip_through_the_structure_gate(stack: Stack) -> None:
    """A serialized envelope is parsed and validated, then verified like the object form."""
    envelope = _build_envelope()
    raw = json.dumps(envelope.model_dump(mode="json")).encode("utf-8")

    result = stack.verifier.verify(raw, PAYLOAD)

    assert result.allowed is True
    assert result.envelope is not None
    assert result.envelope.message_id == envelope.message_id
    assert _events(stack) == []


def test_canonical_claims_bytes_are_recognised_as_unsigned(stack: Stack) -> None:
    """Canonical claims carry no signature, so the signature gate must refuse them."""
    envelope = _build_envelope()
    unsigned_bytes = canonical_json_bytes(envelope.canonical_claims())

    result = stack.verifier.verify(unsigned_bytes, PAYLOAD)

    assert result.rejection_code is RejectionCode.SIGNATURE_MISSING
    assert result.stage is VerificationStage.SIGNATURE


def test_payload_bytes_are_never_deserialized(stack: Stack) -> None:
    """Only the digest is streamed: the exact bytes are neither parsed nor mutated."""
    envelope = _build_envelope()
    payload = bytearray(PAYLOAD)

    result = stack.verifier.verify(envelope, payload)

    assert result.allowed is True
    assert bytes(payload) == PAYLOAD


def test_foreign_payload_object_is_rejected_without_touching_it(stack: Stack) -> None:
    """A non-bytes payload is refused at the integrity gate; its protocol hooks never run."""
    probe = PayloadProbe()

    result = stack.verifier.verify(_build_envelope(), probe)  # type: ignore[arg-type]

    assert probe.calls == []
    assert result.rejection_code is RejectionCode.SCHEMA_INVALID
    assert result.stage is VerificationStage.INTEGRITY
    assert result.rejection_code is RejectionCode.SCHEMA_INVALID
    assert result.event is not None
    assert result.event.severity is EventSeverity.LOW


# --------------------------------------------------------------------------------------------------
# Rejections
# --------------------------------------------------------------------------------------------------


def test_tampered_payload_is_rejected_with_a_high_event(stack: Stack) -> None:
    """One flipped payload byte invalidates the digest, before the signature gate."""
    envelope = _build_envelope()
    tampered = bytearray(PAYLOAD)
    tampered[0] ^= 0xFF

    result = stack.verifier.verify(envelope, bytes(tampered))

    _assert_rejection(stack, result, RejectionCode.DIGEST_MISMATCH, EventSeverity.HIGH)
    assert result.stage is VerificationStage.INTEGRITY
    assert result.decision.reason_code is ReasonCode.PAYLOAD_HASH_MISMATCH


def test_tampered_signature_is_rejected_with_a_high_event(stack: Stack) -> None:
    """A zeroed signature fails Ed25519 while every other field stays intact."""
    envelope = _build_envelope().model_copy(update={"signature": "0" * 128})

    result = stack.verifier.verify(envelope, PAYLOAD)

    _assert_rejection(stack, result, RejectionCode.SIGNATURE_INVALID, EventSeverity.HIGH)
    assert result.stage is VerificationStage.SIGNATURE


def test_tampered_canonical_digest_is_rejected_with_a_high_event(stack: Stack) -> None:
    """Changing signed_digest breaks the digest-before-signature check."""
    envelope = _build_envelope().model_copy(update={"signed_digest": "f" * 64})

    result = stack.verifier.verify(envelope, PAYLOAD)

    _assert_rejection(stack, result, RejectionCode.DIGEST_MISMATCH, EventSeverity.HIGH)
    assert result.stage is VerificationStage.SIGNATURE


def test_expired_envelope_is_rejected_with_a_medium_event(stack: Stack) -> None:
    """An envelope whose window closed is refused before any payload work."""
    envelope = _build_envelope(timestamp=NOW - timedelta(seconds=3600))
    probe = PayloadProbe()

    result = stack.verifier.verify(envelope, probe)  # type: ignore[arg-type]

    assert probe.calls == []
    _assert_rejection(stack, result, RejectionCode.EXPIRED, EventSeverity.MEDIUM)
    assert result.stage is VerificationStage.FRESHNESS


def test_replayed_envelope_is_rejected_with_one_event(stack: Stack) -> None:
    """The nonce is the replay oracle: the second presentation is refused, not re-audited twice."""
    envelope = _build_envelope()
    assert stack.verifier.verify(envelope, PAYLOAD).allowed is True

    result = stack.verifier.verify(envelope, PAYLOAD)

    _assert_rejection(stack, result, RejectionCode.NONCE_REPLAY, EventSeverity.MEDIUM)
    assert result.stage is VerificationStage.FRESHNESS


def test_unknown_protocol_version_is_rejected_before_freshness(stack: Stack) -> None:
    """A v2 envelope is refused pre-payload and without a window check."""
    envelope = _build_envelope().model_copy(update={"protocol_version": 2})
    probe = PayloadProbe()

    result = stack.verifier.verify(envelope, probe)  # type: ignore[arg-type]

    assert probe.calls == []
    _assert_rejection(
        stack,
        result,
        RejectionCode.VERSION_UNSUPPORTED,
        EventSeverity.LOW,
    )
    assert result.stage is VerificationStage.STRUCTURE
    assert result.envelope is None


def test_unknown_protocol_version_in_json_bytes_is_rejected(stack: Stack) -> None:
    """The raw-bytes path rejects a future version before the model is even built."""
    envelope = _build_envelope()
    document = envelope.model_dump(mode="json")
    document["protocol_version"] = 2
    raw = json.dumps(document).encode("utf-8")

    result = stack.verifier.verify(raw, PAYLOAD)

    assert result.rejection_code is RejectionCode.VERSION_UNSUPPORTED
    assert result.stage is VerificationStage.STRUCTURE


def test_json_envelope_violating_the_schema_is_a_typed_rejection(stack: Stack) -> None:
    """A parseable but invalid envelope is denied, not raised: the schema gate is total."""
    document = json.loads(_build_envelope().model_dump_json())
    document["sender_identity"] = "NOT-A-VALID-IDENTITY"

    result = stack.verifier.verify(json.dumps(document).encode("utf-8"), PAYLOAD)

    _assert_rejection(stack, result, RejectionCode.SCHEMA_INVALID, EventSeverity.LOW)
    assert result.stage is VerificationStage.STRUCTURE
    assert result.envelope is None


def test_substituted_artifact_digest_is_rejected(stack: Stack) -> None:
    """AC-28: a resolved digest that differs from the signed one is a substitution."""
    envelope = _build_envelope()
    other_hash = hashlib.sha256(b"a-different-artifact").hexdigest()

    result = stack.verifier.verify(
        envelope,
        PAYLOAD,
        expected_payload_hash=other_hash,
    )

    _assert_rejection(stack, result, RejectionCode.DIGEST_MISMATCH, EventSeverity.HIGH)
    assert result.stage is VerificationStage.INTEGRITY


def test_missing_payload_without_a_verified_digest_is_rejected(stack: Stack) -> None:
    """``None`` payload plus no digest means unverifiable, which is not verifiable-and-fine."""
    result = stack.verifier.verify(_build_envelope(), None)

    _assert_rejection(stack, result, RejectionCode.SCHEMA_INVALID, EventSeverity.LOW)
    assert result.stage is VerificationStage.INTEGRITY


def test_missing_payload_with_the_verified_digest_skips_integrity(stack: Stack) -> None:
    """The documented skip: the caller already verified the digest it passes in."""
    envelope = _build_envelope()

    result = stack.verifier.verify(
        envelope,
        None,
        expected_payload_hash=envelope.payload_hash,
    )

    assert result.allowed is True
    assert result.payload_hash is None
    assert _events(stack) == []


def test_unbound_signer_is_rejected(stack: Stack) -> None:
    """A key id registered to no sender identity cannot authenticate that sender."""
    envelope = _build_envelope()
    unbound = InMemoryKeyRegistry()
    unbound.register("some_other_subject", PUBLIC_KEY)
    verifier = IntegrityVerifier(
        repositories=stack.repositories,
        keys=unbound,
        nonce_cache=NonceCache(),
        clock=stack.clock,
    )

    result = verifier.verify(envelope, PAYLOAD)

    _assert_rejection(stack, result, RejectionCode.SIGNATURE_INVALID, EventSeverity.HIGH)
    assert result.stage is VerificationStage.SIGNATURE


def test_explicit_public_key_must_derive_the_signer_key_id(stack: Stack) -> None:
    """A caller-supplied key cannot impersonate another key id."""
    envelope = _build_envelope()
    wrong_key = generate_keypair().public_raw

    result = stack.verifier.verify(envelope, PAYLOAD, public_key=wrong_key)

    _assert_rejection(stack, result, RejectionCode.SIGNATURE_INVALID, EventSeverity.HIGH)
    assert derive_key_id(wrong_key) != envelope.signer_key_id


def test_explicit_public_key_supports_historical_verification(stack: Stack) -> None:
    """A trusted caller may verify a rotated key that the registry no longer binds to the sender."""
    rotated = InMemoryKeyRegistry()
    rotated.register(SENDER, generate_keypair().public_raw)
    rotated.register("archived_subject", PUBLIC_KEY)
    verifier = IntegrityVerifier(
        repositories=stack.repositories,
        keys=rotated,
        nonce_cache=NonceCache(),
        clock=stack.clock,
    )

    rejected = verifier.verify(_build_envelope(), PAYLOAD)
    assert rejected.rejection_code is RejectionCode.SIGNATURE_INVALID

    # A fresh envelope: the nonce of the rejected attempt was consumed at the freshness gate, so
    # retrying the same envelope would (correctly) be refused as a replay.
    accepted = verifier.verify(_build_envelope(), PAYLOAD, public_key=PUBLIC_KEY)

    assert accepted.allowed is True
    assert accepted.payload_hash is not None


def test_unknown_rejection_metadata_is_a_validation_failure() -> None:
    """Only documented codes can reach the severity table."""
    with pytest.raises(ValidationFailure):
        rejection_meta("NOT_A_CODE")  # type: ignore[arg-type]
    assert PROTOCOL_VERSION == 1
