"""Unit tests for the JCLP v1 envelope contract (JC-061, AC-22/AC-24).

The envelope is the signed value object every inbound message must satisfy before a payload is
touched. These tests pin each documented validation rule, the canonical claim set (which excludes
the signature envelope and never contains a float), JSON round-tripping, the fixed version, and the
tamper path where a changed claim invalidates both the digest and the signature.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from john_connor.core.clock import FixedClock
from john_connor.core.errors import ValidationFailure
from john_connor.core.hashing import canonical_json_bytes as core_canonical_json_bytes
from john_connor.protocol.canonical import canonical_json_bytes
from john_connor.protocol.codes import RejectionCode, rejection_http_status
from john_connor.protocol.envelope import (
    MAX_ENVELOPE_TENSOR_ELEMENTS,
    MAX_ENVELOPE_TTL_SECONDS,
    MAX_METADATA_ENTRIES,
    MAX_PROVENANCE_CHAIN_LENGTH,
    AuthorizationScope,
    JCLPEnvelope,
    TensorSchema,
)
from john_connor.protocol.nonce import FreshnessPolicy, UnsupportedProtocolVersion
from john_connor.protocol.signing import generate_keypair, sign_envelope, verify_envelope

pytestmark = pytest.mark.unit

INSTANT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
NONCE = "ab" * 16
PAYLOAD_HASH = "cd" * 32
SIGNATURE = "a" * 128
MESSAGE_ID = uuid.UUID(int=1)
SENDER_MODEL = uuid.UUID(int=2)
RECIPIENT_MODEL = uuid.UUID(int=3)
ADAPTER_ID = uuid.UUID(int=4)
CONTEXT_ID = uuid.UUID(int=5)


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "protocol_version": 1,
        "message_id": MESSAGE_ID,
        "sender_identity": "sender:alpha",
        "recipient_identity": "recipient:beta",
        "sender_model_id": SENDER_MODEL,
        "recipient_model_id": RECIPIENT_MODEL,
        "adapter_id": None,
        "representation_type": "embedding",
        "tensor_schema": {"dtype": "float32", "shape": [2, 3], "encoding": "raw_le"},
        "semantic_task": "semantic-echo",
        "context_id": None,
        "timestamp": INSTANT,
        "expires_at": INSTANT + timedelta(seconds=300),
        "nonce": NONCE,
        "payload_hash": PAYLOAD_HASH,
        "signed_digest": None,
        "signature": None,
        "signer_key_id": None,
        "authorization_scope": {
            "capabilities": ["latent.read"],
            "max_uses": 1,
            "issued_by": "sender:alpha",
        },
        "provenance_chain": [PAYLOAD_HASH],
        "metadata": {"trace": "t-0001"},
    }
    payload.update(overrides)
    return payload


def envelope(**overrides: Any) -> JCLPEnvelope:
    return JCLPEnvelope.model_validate(_payload(**overrides))


def _assert_float_free(value: object, path: str = "$") -> None:
    assert not isinstance(value, float), f"float at {path}"
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_float_free(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_float_free(item, f"{path}[{index}]")


# --------------------------------------------------------------------------------------------------
# Happy path and canonical claims
# --------------------------------------------------------------------------------------------------


def test_envelope_accepts_a_minimal_v1_message() -> None:
    message = envelope()

    assert message.protocol_version == 1
    assert message.message_id == MESSAGE_ID
    assert message.is_signed is False
    assert message.ttl_seconds == 300
    assert message.issued_at == message.timestamp
    assert message.payload_dtype == "float32"
    assert message.payload_shape == (2, 3)


def test_envelope_json_round_trip_preserves_every_field() -> None:
    message = envelope(adapter_id=ADAPTER_ID, context_id=CONTEXT_ID)
    encoded = message.model_dump(mode="json")

    restored = JCLPEnvelope.model_validate(encoded)

    assert restored == message
    assert restored.canonical_claims() == message.canonical_claims()


def test_canonical_claims_exclude_the_signature_envelope_and_are_float_free() -> None:
    message = envelope(
        signature=SIGNATURE,
        signed_digest=PAYLOAD_HASH,
        signer_key_id="key:alpha",
    )

    claims = message.canonical_claims()

    assert "signature" not in claims
    assert "signed_digest" not in claims
    assert "signer_key_id" not in claims
    assert claims["timestamp"] == "2026-12-11T12:00:00.000000Z"
    assert claims["tensor_schema"] == {
        "dtype": "float32",
        "shape": [2, 3],
        "encoding": "raw_le",
    }
    _assert_float_free(claims)


def test_canonical_claims_match_the_domain_canonical_encoder() -> None:
    # Every key in the claim document is ASCII and every value is a str/int/bool/None/list/dict,
    # so the protocol encoder and the domain encoder must agree byte for byte. A divergence here
    # would mean two components sign different bytes for the same envelope.
    claims = envelope(metadata={"trace": "t-0001", "anomaly": "low"}).canonical_claims()

    assert canonical_json_bytes(claims) == core_canonical_json_bytes(claims)


# --------------------------------------------------------------------------------------------------
# Field validation
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        ({"nonce": "0" * 31}, ValidationFailure, "nonce"),
        ({"nonce": NONCE.upper()}, ValidationFailure, "nonce"),
        ({"payload_hash": PAYLOAD_HASH.upper()}, ValidationFailure, "payload_hash"),
        ({"sender_identity": "Sender:Alpha"}, ValidationFailure, "sender_identity"),
        ({"recipient_identity": "recipient beta"}, ValidationFailure, "recipient_identity"),
        ({"semantic_task": "Semantic Echo"}, ValidationFailure, "semantic_task"),
        ({"signed_digest": "xyz"}, ValidationFailure, "signed_digest"),
        (
            {"signature": "a" * 127, "signed_digest": PAYLOAD_HASH, "signer_key_id": "key:a"},
            ValidationFailure,
            "signature",
        ),
        ({"signature": SIGNATURE}, ValidationFailure, "signed_digest"),
        (
            {"signature": SIGNATURE, "signed_digest": PAYLOAD_HASH},
            ValidationFailure,
            "signer_key_id",
        ),
        ({"signer_key_id": "Key:Alpha"}, ValidationFailure, "signer_key_id"),
        ({"provenance_chain": [PAYLOAD_HASH, PAYLOAD_HASH]}, ValidationFailure, "unique"),
        ({"provenance_chain": ["not-a-digest"]}, ValidationFailure, "provenance_chain"),
        ({"metadata": {"Bad Key": "value"}}, ValidationFailure, "metadata"),
        ({"metadata": {"trace": "line\nbreak"}}, ValidationFailure, "control characters"),
        ({"metadata": {"trace": "x" * 513}}, ValidationFailure, "512"),
        (
            {
                "authorization_scope": {
                    "capabilities": [],
                    "max_uses": 1,
                    "issued_by": "sender:alpha",
                }
            },
            ValidationError,
            None,
        ),
        (
            {
                "authorization_scope": {
                    "capabilities": ["latent.read", "latent.read"],
                    "max_uses": 1,
                    "issued_by": "sender:alpha",
                }
            },
            ValidationFailure,
            "unique",
        ),
        (
            {
                "authorization_scope": {
                    "capabilities": ["Latent.Read"],
                    "max_uses": 1,
                    "issued_by": "sender:alpha",
                }
            },
            ValidationFailure,
            "capability",
        ),
        (
            {
                "authorization_scope": {
                    "capabilities": ["latent.read"],
                    "max_uses": 0,
                    "issued_by": "sender:alpha",
                }
            },
            ValidationError,
            None,
        ),
        (
            {
                "authorization_scope": {
                    "capabilities": ["latent.read"],
                    "max_uses": 1,
                    "issued_by": "Sender",
                }
            },
            ValidationFailure,
            "issued_by",
        ),
        (
            {"tensor_schema": {"dtype": "float64", "shape": [2], "encoding": "raw_le"}},
            ValidationError,
            None,
        ),
        (
            {"tensor_schema": {"dtype": "float32", "shape": [2], "encoding": "pickle"}},
            ValidationError,
            None,
        ),
        (
            {"tensor_schema": {"dtype": "float32", "shape": [], "encoding": "raw_le"}},
            ValidationError,
            None,
        ),
        (
            {"tensor_schema": {"dtype": "float32", "shape": [1, 1, 1, 1, 1], "encoding": "raw_le"}},
            ValidationError,
            None,
        ),
        (
            {"tensor_schema": {"dtype": "float32", "shape": [0, 2], "encoding": "raw_le"}},
            ValidationFailure,
            "positive",
        ),
        (
            {"tensor_schema": {"dtype": "float32", "shape": [2000, 1001], "encoding": "raw_le"}},
            ValidationFailure,
            "element bound",
        ),
        ({"representation_type": "logits"}, ValidationError, None),
        (
            {"timestamp": datetime.fromisoformat("2026-12-11T12:00:00")},
            ValidationFailure,
            "timestamp",
        ),
        (
            {"expires_at": datetime.fromisoformat("2026-12-11T13:00:00")},
            ValidationFailure,
            "expires_at",
        ),
        ({"unexpected": 1}, ValidationError, None),
    ],
)
def test_documented_field_validation(
    overrides: dict[str, Any],
    error: type[Exception],
    match: str | None,
) -> None:
    with pytest.raises(error, match=match):
        JCLPEnvelope.model_validate(_payload(**overrides))


def test_envelope_rejects_lifetime_above_the_schema_ceiling() -> None:
    with pytest.raises(ValidationFailure, match=str(MAX_ENVELOPE_TTL_SECONDS)):
        envelope(expires_at=INSTANT + timedelta(seconds=MAX_ENVELOPE_TTL_SECONDS + 1))


def test_envelope_accepts_lifetime_at_the_schema_ceiling() -> None:
    message = envelope(expires_at=INSTANT + timedelta(seconds=MAX_ENVELOPE_TTL_SECONDS))

    assert message.ttl_seconds == MAX_ENVELOPE_TTL_SECONDS


@pytest.mark.parametrize(
    "expires_at",
    [INSTANT, INSTANT - timedelta(seconds=1), INSTANT - timedelta(days=1)],
)
def test_envelope_rejects_non_positive_or_backwards_window(expires_at: datetime) -> None:
    with pytest.raises(ValidationFailure, match="expires_at"):
        envelope(expires_at=expires_at)


def test_envelope_rejects_too_many_metadata_entries() -> None:
    metadata = {f"key{index}": "value" for index in range(MAX_METADATA_ENTRIES + 1)}

    with pytest.raises(ValidationFailure, match=str(MAX_METADATA_ENTRIES)):
        envelope(metadata=metadata)


def test_envelope_rejects_too_long_provenance_chain() -> None:
    chain = [f"{index:064x}" for index in range(MAX_PROVENANCE_CHAIN_LENGTH + 1)]

    with pytest.raises(ValidationError):
        envelope(provenance_chain=chain)


def test_tensor_schema_element_ceiling_matches_the_spec() -> None:
    assert MAX_ENVELOPE_TENSOR_ELEMENTS == 2_000_000
    with pytest.raises(ValidationFailure):
        TensorSchema(dtype="float32", shape=(1_000_000, 3), encoding="raw_le")


def test_authorization_scope_is_a_claim_not_a_grant() -> None:
    scope = AuthorizationScope(capabilities=("latent.read",), max_uses=1, issued_by="sender:alpha")

    assert scope.capabilities == ("latent.read",)
    assert scope.max_uses == 1


# --------------------------------------------------------------------------------------------------
# Version and signature-envelope interaction
# --------------------------------------------------------------------------------------------------


def test_unknown_version_rejected_pre_deserialization() -> None:
    """AC-24: v2 fails structure, and the pre-tensor freshness gate reports the stable code."""
    payload = _payload(protocol_version=2)
    with pytest.raises(ValidationError):
        JCLPEnvelope.model_validate(payload)

    noble = envelope()
    tampered = noble.model_copy(update={"protocol_version": 2})
    policy = FreshnessPolicy(FixedClock(INSTANT))

    with pytest.raises(UnsupportedProtocolVersion) as excinfo:
        policy.validate_window(tampered)

    assert excinfo.value.rejection_code is RejectionCode.VERSION_UNSUPPORTED
    assert excinfo.value.details["rejection_code"] == "UNSUPPORTED_PROTOCOL_VERSION"
    assert rejection_http_status(RejectionCode.VERSION_UNSUPPORTED) == 422


def test_tampered_payload_fails_signature() -> None:
    """AC-22: changing one claim breaks the digest and the signature, with typed reasons."""
    keypair = generate_keypair()
    signed = sign_envelope(envelope(), keypair.private_raw)

    valid = verify_envelope(signed, keypair.public_raw)
    assert valid.valid is True
    assert valid.reasons == ()

    tampered = signed.model_copy(update={"payload_hash": "ef" * 32})
    result = verify_envelope(tampered, keypair.public_raw)

    assert result.valid is False
    assert result.digest_valid is False
    assert result.signature_valid is False
    assert result.reasons[0] == RejectionCode.DIGEST_MISMATCH.value
    assert RejectionCode.SIGNATURE_INVALID.value in result.reasons


def test_signing_never_mutates_the_unsigned_envelope() -> None:
    keypair = generate_keypair()
    original = envelope()

    signed = sign_envelope(original, keypair.private_raw)

    assert original.is_signed is False
    assert signed.is_signed is True
    assert signed.signed_digest is not None
    assert signed.signature is not None
    assert signed.signer_key_id == keypair.key_id
