"""Unit tests for the freshness window and the replay rejection path (JC-063, AC-23, T-03).

These tests pin the immutable inbound order (structure -> freshness -> integrity -> signature), the
inclusive +/-300 s skew boundary, the 900 s TTL ceiling, expiry handling, and the fact that a replay
is rejected before any payload could be loaded.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from john_connor.core.clock import FixedClock
from john_connor.core.errors import ValidationFailure
from john_connor.protocol.codes import RejectionCode, rejection_http_status
from john_connor.protocol.envelope import JCLPEnvelope
from john_connor.protocol.nonce import (
    VERIFICATION_ORDER,
    EnvelopeExpired,
    FreshnessPolicy,
    InvalidWindow,
    LifetimeTooLong,
    NonceCache,
    ReplayDetected,
    TimestampSkew,
    UnsupportedProtocolVersion,
)
from john_connor.protocol.signing import generate_keypair, sign_envelope

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
NONCE = "ab" * 16


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "protocol_version": 1,
        "message_id": uuid.UUID(int=1),
        "sender_identity": "sender:alpha",
        "recipient_identity": "recipient:beta",
        "sender_model_id": uuid.UUID(int=2),
        "recipient_model_id": uuid.UUID(int=3),
        "adapter_id": None,
        "representation_type": "embedding",
        "tensor_schema": {"dtype": "float32", "shape": [2, 3], "encoding": "raw_le"},
        "semantic_task": "semantic-echo",
        "context_id": None,
        "timestamp": NOW,
        "expires_at": NOW + timedelta(seconds=300),
        "nonce": NONCE,
        "payload_hash": "cd" * 32,
        "signed_digest": None,
        "signature": None,
        "signer_key_id": None,
        "authorization_scope": {
            "capabilities": ["latent.read"],
            "max_uses": 1,
            "issued_by": "sender:alpha",
        },
        "provenance_chain": (),
        "metadata": {},
    }
    payload.update(overrides)
    return payload


def _envelope(*, timestamp: datetime = NOW, ttl: int = 300) -> JCLPEnvelope:
    return JCLPEnvelope.model_validate(
        _payload(timestamp=timestamp, expires_at=timestamp + timedelta(seconds=ttl))
    )


# --------------------------------------------------------------------------------------------------
# Ordering and pre-load guarantees
# --------------------------------------------------------------------------------------------------


def test_verification_order_is_structure_freshness_integrity_signature() -> None:
    assert VERIFICATION_ORDER == ("structure", "freshness", "integrity", "signature")
    assert VERIFICATION_ORDER.index("freshness") < VERIFICATION_ORDER.index("signature")


def test_every_rejection_code_has_a_documented_http_status() -> None:
    from john_connor.protocol.codes import REJECTION_HTTP_STATUS

    assert set(REJECTION_HTTP_STATUS) == set(RejectionCode)
    assert {int(status) for status in REJECTION_HTTP_STATUS.values()} <= {
        400,
        401,
        403,
        409,
        413,
        422,
        429,
    }
    with pytest.raises(ValidationFailure, match="unknown rejection code"):
        rejection_http_status("NOT_A_CODE")
    with pytest.raises(ValidationFailure, match="RejectionCode or a string"):
        rejection_http_status(1)  # type: ignore[arg-type]


def test_structure_failure_is_a_pydantic_rejection_before_any_window_logic() -> None:
    with pytest.raises(ValidationError):
        JCLPEnvelope.model_validate(_payload(representation_type="logits"))


def test_nonce_replay_rejected_pre_load() -> None:
    """AC-23: the second identical envelope is rejected before any payload access."""
    policy = FreshnessPolicy(FixedClock(NOW))
    cache = NonceCache()
    message = _envelope()
    policy.validate_window(message)

    first = cache.check_and_reserve(
        message.nonce,
        issued_at=message.timestamp,
        expires_at=message.expires_at,
        now=NOW,
    )
    assert first.nonce == message.nonce

    with pytest.raises(ReplayDetected) as excinfo:
        cache.check_and_reserve(
            message.nonce,
            issued_at=message.timestamp,
            expires_at=message.expires_at,
            now=NOW,
        )

    assert (
        excinfo.value.details["rejection_code"]
        == RejectionCode.NONCE_REPLAY.value
        == ("REPLAY_DETECTED")
    )
    assert rejection_http_status(RejectionCode.NONCE_REPLAY) == 409


def test_expiry_is_checked_before_replay() -> None:
    cache = NonceCache()
    issued = NOW - timedelta(seconds=120)
    expires = NOW - timedelta(seconds=60)
    cache.check_and_reserve(
        NONCE,
        issued_at=issued,
        expires_at=NOW + timedelta(seconds=60),
        now=NOW,
    )

    with pytest.raises(EnvelopeExpired):
        cache.check_and_reserve(NONCE, issued_at=issued, expires_at=expires, now=NOW)


# --------------------------------------------------------------------------------------------------
# Freshness window
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("offset_seconds", [-300, 0, 300])
def test_skew_boundary_is_inclusive(offset_seconds: int) -> None:
    policy = FreshnessPolicy(FixedClock(NOW))
    timestamp = NOW + timedelta(seconds=offset_seconds)
    ttl = 600 if offset_seconds < 0 else 300

    policy.validate_window(_envelope(timestamp=timestamp, ttl=ttl))


@pytest.mark.parametrize("offset_seconds", [-301, 301])
def test_skew_boundary_is_rejected_by_one_second(offset_seconds: int) -> None:
    policy = FreshnessPolicy(FixedClock(NOW))
    timestamp = NOW + timedelta(seconds=offset_seconds)
    ttl = 600 if offset_seconds < 0 else 300

    with pytest.raises(TimestampSkew) as excinfo:
        policy.validate_window(_envelope(timestamp=timestamp, ttl=ttl))

    assert excinfo.value.rejection_code is RejectionCode.TIMESTAMP_SKEW
    assert excinfo.value.details["max_skew_seconds"] == 300


def test_expired_envelope_is_rejected() -> None:
    policy = FreshnessPolicy(FixedClock(NOW))

    with pytest.raises(EnvelopeExpired) as excinfo:
        policy.validate_window(_envelope(timestamp=NOW - timedelta(seconds=10), ttl=10))

    assert excinfo.value.rejection_code is RejectionCode.EXPIRED
    assert rejection_http_status(RejectionCode.EXPIRED) == 409


def test_ttl_ceiling_is_enforced_at_the_policy_level() -> None:
    policy = FreshnessPolicy(FixedClock(NOW), max_ttl_seconds=600)

    with pytest.raises(LifetimeTooLong) as excinfo:
        policy.validate_window(_envelope(ttl=601))

    assert excinfo.value.rejection_code is RejectionCode.SCHEMA_INVALID


def test_unsupported_version_wins_over_freshness() -> None:
    policy = FreshnessPolicy(FixedClock(NOW))
    expired = _envelope(timestamp=NOW - timedelta(seconds=500), ttl=60)
    tampered = expired.model_copy(update={"protocol_version": 2})

    with pytest.raises(UnsupportedProtocolVersion) as excinfo:
        policy.validate_window(tampered)

    assert excinfo.value.rejection_code is RejectionCode.VERSION_UNSUPPORTED
    assert excinfo.value.details["supported"] == 1


def test_freshness_does_not_verify_the_signature() -> None:
    # Freshness is a separate stage: an envelope with a broken signature but a valid window passes
    # freshness, and the later signature stage is the one that rejects it (AC-22).
    keypair = generate_keypair()
    signed = sign_envelope(_envelope(), keypair.private_raw)
    assert signed.signature is not None
    broken = signed.model_copy(
        update={"signature": ("0" if signed.signature[0] != "0" else "1") + signed.signature[1:]}
    )
    policy = FreshnessPolicy(FixedClock(NOW))

    policy.validate_window(broken)


def test_policy_rejects_non_envelope_inputs_and_bad_configuration() -> None:
    policy = FreshnessPolicy(FixedClock(NOW))
    assert policy.max_skew_seconds == 300
    assert policy.max_ttl_seconds == 900

    with pytest.raises(ValidationFailure, match="JCLPEnvelope"):
        policy.validate_window("not-an-envelope")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure, match="max_skew_seconds"):
        FreshnessPolicy(FixedClock(NOW), max_skew_seconds=-1)
    with pytest.raises(ValidationFailure, match="max_skew_seconds"):
        FreshnessPolicy(FixedClock(NOW), max_skew_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure, match="max_ttl_seconds"):
        FreshnessPolicy(FixedClock(NOW), max_ttl_seconds=901)
    with pytest.raises(ValidationFailure, match="max_ttl_seconds"):
        FreshnessPolicy(FixedClock(NOW), max_ttl_seconds=0)


def test_impossible_window_is_rejected_by_the_policy() -> None:
    policy = FreshnessPolicy(FixedClock(NOW))
    valid = _envelope()
    broken = valid.model_copy(update={"expires_at": valid.timestamp})

    with pytest.raises(InvalidWindow) as excinfo:
        policy.validate_window(broken)

    assert excinfo.value.rejection_code is RejectionCode.SCHEMA_INVALID
