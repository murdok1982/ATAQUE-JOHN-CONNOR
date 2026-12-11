"""Unit tests for Ed25519 signing, envelope verification and key registries (JC-062, AC-22).

The tests cover the whole cryptographic surface without any network or external key material:
key-pair generation and stable ids, sign/verify round-trips, fail-closed behavior for every
tamper path, PEM/hex parsing, the in-memory registry, and the artifact-backed registry persisted in
a real migrated SQLite database plus the content-addressed artifact store.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from john_connor.core.clock import FixedClock
from john_connor.core.errors import (
    ConflictError,
    IntegrityError,
    NotFoundError,
    ValidationFailure,
)
from john_connor.core.hashing import sha256_bytes
from john_connor.protocol.canonical import canonical_json_bytes
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.envelope import JCLPEnvelope
from john_connor.protocol.signing import (
    ArtifactKeyRegistry,
    InMemoryKeyRegistry,
    Keypair,
    SignatureVerification,
    derive_key_id,
    fingerprint,
    generate_keypair,
    parse_public_key,
    public_key_pem,
    sign_bytes,
    sign_envelope,
    verify_bytes,
    verify_envelope,
)
from john_connor.storage.artifacts import ArtifactStore
from john_connor.storage.db import Database
from john_connor.storage.migrations.runner import MigrationRunner
from john_connor.storage.repositories import Repositories

pytestmark = pytest.mark.unit

INSTANT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
MESSAGE = b"john connor protocol message"


# --------------------------------------------------------------------------------------------------
# Envelope fixture
# --------------------------------------------------------------------------------------------------


def _envelope(**overrides: Any) -> JCLPEnvelope:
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
        "timestamp": INSTANT,
        "expires_at": INSTANT + timedelta(seconds=300),
        "nonce": "ab" * 16,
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
        "metadata": {"trace": "t-0001"},
    }
    payload.update(overrides)
    return JCLPEnvelope.model_validate(payload)


# --------------------------------------------------------------------------------------------------
# Raw signing primitives
# --------------------------------------------------------------------------------------------------


def test_sign_verify_round_trip() -> None:
    keypair = generate_keypair()

    signature = sign_bytes(keypair.private_raw, MESSAGE)

    assert len(signature) == 128
    assert verify_bytes(keypair.public_raw, signature, MESSAGE) is True
    assert verify_bytes(keypair.public_raw, signature.upper(), MESSAGE) is True


def test_tampered_message_fails_verification() -> None:
    keypair = generate_keypair()
    signature = sign_bytes(keypair.private_raw, MESSAGE)

    assert verify_bytes(keypair.public_raw, signature, MESSAGE + b"!") is False


def test_tampered_signature_fails_verification() -> None:
    keypair = generate_keypair()
    signature = sign_bytes(keypair.private_raw, MESSAGE)
    tampered = ("0" if signature[0] != "0" else "1") + signature[1:]

    assert verify_bytes(keypair.public_raw, tampered, MESSAGE) is False
    assert verify_bytes(keypair.public_raw, "zz" * 64, MESSAGE) is False
    assert verify_bytes(keypair.public_raw, "aa", MESSAGE) is False


def test_wrong_key_fails_verification() -> None:
    signer = generate_keypair()
    other = generate_keypair()
    signature = sign_bytes(signer.private_raw, MESSAGE)

    assert verify_bytes(other.public_raw, signature, MESSAGE) is False


@pytest.mark.parametrize("public_raw", [b"", b"a" * 31, b"a" * 33])
def test_verify_bytes_is_fail_closed_for_malformed_keys(public_raw: bytes) -> None:
    keypair = generate_keypair()
    signature = sign_bytes(keypair.private_raw, MESSAGE)

    assert verify_bytes(public_raw, signature, MESSAGE) is False


def test_verify_bytes_is_fail_closed_for_non_bytes_message() -> None:
    keypair = generate_keypair()
    signature = sign_bytes(keypair.private_raw, MESSAGE)

    assert verify_bytes(keypair.public_raw, signature, "not bytes") is False  # type: ignore[arg-type]


def test_key_id_is_the_first_32_hex_of_the_public_key_digest() -> None:
    keypair = generate_keypair()

    assert keypair.key_id == sha256_bytes(keypair.public_raw)[:32]
    assert keypair.key_id == derive_key_id(keypair.public_raw)
    assert keypair.key_id == fingerprint(keypair.public_raw)
    assert len(keypair.key_id) == 32


def test_keypair_rejects_inconsistent_key_id() -> None:
    keypair = generate_keypair()

    with pytest.raises(ValidationFailure, match="key_id"):
        Keypair(
            private_raw=keypair.private_raw,
            public_raw=keypair.public_raw,
            key_id="0" * 32,
        )
    with pytest.raises(ValidationFailure, match="private_raw"):
        Keypair(private_raw=b"short", public_raw=keypair.public_raw, key_id=keypair.key_id)


def test_public_key_parsing_round_trips_hex_pem_and_raw() -> None:
    keypair = generate_keypair()
    hex_key = keypair.public_raw.hex()
    pem_key = public_key_pem(keypair.public_raw)

    assert pem_key.startswith("-----BEGIN PUBLIC KEY-----")
    assert parse_public_key(hex_key) == keypair.public_raw
    assert parse_public_key(hex_key.upper()) == keypair.public_raw
    assert parse_public_key(pem_key) == keypair.public_raw
    assert parse_public_key(pem_key.encode()) == keypair.public_raw
    assert parse_public_key(keypair.public_raw) == keypair.public_raw


@pytest.mark.parametrize("value", ["not-a-key", "a" * 63, b"\x00" * 31, 42])
def test_public_key_parsing_rejects_malformed_values(value: object) -> None:
    with pytest.raises(ValidationFailure, match=r"public key|PEM"):
        parse_public_key(value)  # type: ignore[arg-type]


def test_public_key_parsing_rejects_broken_and_non_ed25519_pem() -> None:
    with pytest.raises(ValidationFailure, match="could not be parsed"):
        parse_public_key("-----BEGIN PUBLIC KEY-----\nnot-base64\n-----END PUBLIC KEY-----\n")

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    ecdsa_pem = (
        ec.generate_private_key(ec.SECP256R1())
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    with pytest.raises(ValidationFailure, match="not an Ed25519 key"):
        parse_public_key(ecdsa_pem)


def test_public_key_pem_rejects_malformed_raw_keys() -> None:
    with pytest.raises(ValidationFailure, match="public_raw"):
        public_key_pem(b"short")


def test_derive_key_id_rejects_non_bytes() -> None:
    with pytest.raises(ValidationFailure, match="raw bytes"):
        derive_key_id("not-bytes")  # type: ignore[arg-type]


def test_signing_rejects_malformed_private_keys() -> None:
    with pytest.raises(ValidationFailure, match="private_raw"):
        sign_bytes(b"short", MESSAGE)
    with pytest.raises(ValidationFailure, match="message must be bytes"):
        sign_bytes(generate_keypair().private_raw, "text")  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------
# Envelope signatures
# --------------------------------------------------------------------------------------------------


def test_signed_envelope_verifies() -> None:
    keypair = generate_keypair()
    signed = sign_envelope(_envelope(), keypair.private_raw)

    result = verify_envelope(signed, keypair.public_raw)

    assert signed.is_signed is True
    assert signed.signer_key_id == keypair.key_id
    assert result == SignatureVerification(
        valid=True,
        digest_valid=True,
        signature_valid=True,
        reasons=(),
    )


def test_tampered_signed_digest_is_rejected_as_a_digest_mismatch() -> None:
    keypair = generate_keypair()
    signed = sign_envelope(_envelope(), keypair.private_raw)
    tampered = signed.model_copy(update={"signed_digest": "ef" * 32})

    result = verify_envelope(tampered, keypair.public_raw)

    assert result.valid is False
    assert result.digest_valid is False
    assert result.signature_valid is True
    assert result.reasons == (RejectionCode.DIGEST_MISMATCH.value,)


def test_tampered_signature_is_rejected_as_invalid() -> None:
    keypair = generate_keypair()
    signed = sign_envelope(_envelope(), keypair.private_raw)
    signature = signed.signature
    assert signature is not None
    flipped = ("0" if signature[0] != "0" else "1") + signature[1:]
    tampered = signed.model_copy(update={"signature": flipped})

    result = verify_envelope(tampered, keypair.public_raw)

    assert result.digest_valid is True
    assert result.signature_valid is False
    assert result.reasons == (RejectionCode.SIGNATURE_INVALID.value,)


def test_signature_verification_fails_for_wrong_key_and_wrong_key_id() -> None:
    keypair = generate_keypair()
    other = generate_keypair()
    signed = sign_envelope(_envelope(), keypair.private_raw)

    wrong_key = verify_envelope(signed, other.public_raw)
    assert wrong_key.valid is False
    assert wrong_key.signature_valid is False

    wrong_id = verify_envelope(
        signed.model_copy(update={"signer_key_id": other.key_id}),
        keypair.public_raw,
    )
    assert wrong_id.valid is False
    assert wrong_id.signature_valid is False


def test_unsigned_envelope_reports_signature_missing() -> None:
    keypair = generate_keypair()

    result = verify_envelope(_envelope(), keypair.public_raw)

    assert result.valid is False
    assert result.digest_valid is False
    assert result.signature_valid is False
    assert result.reasons == (RejectionCode.SIGNATURE_MISSING.value,)


def test_verify_envelope_raises_only_for_malformed_inputs() -> None:
    keypair = generate_keypair()

    with pytest.raises(ValidationFailure, match="JCLPEnvelope"):
        verify_envelope("not-an-envelope", keypair.public_raw)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure, match="public_raw"):
        verify_envelope(_envelope(), b"short")
    with pytest.raises(ValidationFailure, match="JCLPEnvelope"):
        sign_envelope("not-an-envelope", keypair.private_raw)  # type: ignore[arg-type]


def test_verify_envelope_fails_closed_when_claims_cannot_be_canonicalized() -> None:
    keypair = generate_keypair()
    signed = sign_envelope(_envelope(), keypair.private_raw)
    # ``model_copy`` bypasses validation, so this simulates a hostile in-memory tamper that puts a
    # float back into an identity-bearing position.
    hostile = signed.model_copy(update={"metadata": {"trace": 1.5}})

    result = verify_envelope(hostile, keypair.public_raw)

    assert result.valid is False
    assert result.digest_valid is False
    assert result.signature_valid is False
    assert result.reasons == (
        RejectionCode.DIGEST_MISMATCH.value,
        RejectionCode.SIGNATURE_INVALID.value,
    )


def test_signature_verification_result_enforces_its_invariant() -> None:
    with pytest.raises(ValidationFailure, match="valid verification"):
        SignatureVerification(valid=True, digest_valid=False, signature_valid=True)
    with pytest.raises(ValidationFailure, match="booleans"):
        SignatureVerification(valid=1, digest_valid=True, signature_valid=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure, match="tuple of strings"):
        SignatureVerification(
            valid=False,
            digest_valid=False,
            signature_valid=False,
            reasons=["SIGNATURE_INVALID"],  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------------------------------
# In-memory registry
# --------------------------------------------------------------------------------------------------


def test_in_memory_registry_round_trip_and_rotation() -> None:
    registry = InMemoryKeyRegistry()
    first = generate_keypair()
    second = generate_keypair()

    first_id = registry.register("sender:alpha", first.public_raw)
    assert registry.register("sender:alpha", first.public_raw) == first_id
    assert registry.resolve(first_id) == first.public_raw
    assert registry.resolve_subject("sender:alpha") == first.public_raw

    second_id = registry.register("sender:alpha", second.public_raw)
    assert second_id == second.key_id
    assert registry.resolve_subject("sender:alpha") == second.public_raw
    assert registry.resolve(first_id) == first.public_raw


def test_in_memory_registry_binds_a_key_to_one_subject() -> None:
    registry = InMemoryKeyRegistry()
    keypair = generate_keypair()
    registry.register("sender:alpha", keypair.public_raw)

    with pytest.raises(ConflictError, match="different subject"):
        registry.register("sender:beta", keypair.public_raw)


def test_in_memory_registry_rejects_unknown_lookups() -> None:
    registry = InMemoryKeyRegistry()

    with pytest.raises(NotFoundError, match="not registered"):
        registry.resolve("0" * 32)
    with pytest.raises(NotFoundError, match="no registered public key"):
        registry.resolve_subject("sender:missing")
    with pytest.raises(ValidationFailure, match="subject_id"):
        registry.resolve_subject("Sender")


# --------------------------------------------------------------------------------------------------
# Artifact-backed registry
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def repository_stack(tmp_path: Path) -> Iterator[tuple[ArtifactStore, Repositories]]:
    database = Database(tmp_path / "jc.db")
    try:
        MigrationRunner(database).migrate()
        clock = FixedClock(INSTANT)
        repositories = Repositories(database, clock=clock)
        artifacts = ArtifactStore(tmp_path / "artifacts", clock=clock)
        yield artifacts, repositories
    finally:
        database.dispose()


def test_artifact_registry_binding_round_trip_and_persistence(
    repository_stack: tuple[ArtifactStore, Repositories],
) -> None:
    artifacts, repositories = repository_stack
    keypair = generate_keypair()
    registry = ArtifactKeyRegistry(artifacts, repositories)

    key_id = registry.register("sender:alpha", keypair.public_raw)

    assert key_id == keypair.key_id
    assert registry.register("sender:alpha", keypair.public_raw) == key_id
    assert registry.resolve(key_id) == keypair.public_raw
    assert registry.resolve_subject("sender:alpha") == keypair.public_raw

    # A fresh process rehydrates the binding from the database, not from this object's memory.
    reloaded = ArtifactKeyRegistry(artifacts, repositories)
    assert reloaded.resolve(key_id) == keypair.public_raw
    assert reloaded.resolve_subject("sender:alpha") == keypair.public_raw

    records = repositories.artifacts.list(kind="public_key")
    assert [record.hash for record in records] == [sha256_bytes(keypair.public_raw)]


def test_artifact_registry_rejects_a_key_bound_to_another_subject(
    repository_stack: tuple[ArtifactStore, Repositories],
) -> None:
    artifacts, repositories = repository_stack
    keypair = generate_keypair()
    registry = ArtifactKeyRegistry(artifacts, repositories)
    registry.register("sender:alpha", keypair.public_raw)

    with pytest.raises(ConflictError, match="different subject"):
        registry.register("sender:beta", keypair.public_raw)


def test_artifact_registry_reports_unknown_keys(
    repository_stack: tuple[ArtifactStore, Repositories],
) -> None:
    artifacts, repositories = repository_stack
    registry = ArtifactKeyRegistry(artifacts, repositories)

    with pytest.raises(NotFoundError, match="not registered"):
        registry.resolve("0" * 32)
    with pytest.raises(NotFoundError, match="no registered public key"):
        registry.resolve_subject("sender:missing")
    with pytest.raises(ValidationFailure, match="key_id"):
        registry.resolve(123)  # type: ignore[arg-type]


def test_artifact_registry_rotation_keeps_old_keys_resolvable(
    repository_stack: tuple[ArtifactStore, Repositories],
) -> None:
    artifacts, repositories = repository_stack
    first = generate_keypair()
    second = generate_keypair()
    registry = ArtifactKeyRegistry(artifacts, repositories)
    first_id = registry.register("sender:alpha", first.public_raw)
    later_store = ArtifactStore(
        artifacts.root,
        clock=FixedClock(INSTANT + timedelta(seconds=1)),
    )

    second_id = ArtifactKeyRegistry(later_store, repositories).register(
        "sender:alpha",
        second.public_raw,
    )

    fresh = ArtifactKeyRegistry(artifacts, repositories)
    assert second_id == second.key_id
    assert fresh.resolve_subject("sender:alpha") == second.public_raw
    assert fresh.resolve(first_id) == first.public_raw
    assert fresh.resolve(second_id) == second.public_raw


def test_artifact_registry_ignores_unrelated_manifest_artifacts(
    repository_stack: tuple[ArtifactStore, Repositories],
) -> None:
    artifacts, repositories = repository_stack
    unrelated = artifacts.put_bytes(
        b'{"manifest":"provenance"}',
        kind="manifest",
        media_type="application/json",
    )
    repositories.artifacts.register(unrelated)
    keypair = generate_keypair()

    registry = ArtifactKeyRegistry(artifacts, repositories)
    key_id = registry.register("sender:alpha", keypair.public_raw)

    assert registry.resolve(key_id) == keypair.public_raw


@pytest.mark.parametrize(
    ("document", "expected_message"),
    [
        (b"not-json", "unreadable"),
        ({"binding": "other"}, "not a public-key binding"),
        ({"binding": "public_key.v1"}, "fields must be strings"),
        (
            {
                "binding": "public_key.v1",
                "subject_id": "UPPER",
                "key_id": "0" * 32,
                "artifact_hash": "0" * 64,
            },
            "malformed subject",
        ),
        (
            {
                "binding": "public_key.v1",
                "subject_id": "sender:alpha",
                "key_id": "zz",
                "artifact_hash": "0" * 64,
            },
            "malformed key id",
        ),
        (
            {
                "binding": "public_key.v1",
                "subject_id": "sender:alpha",
                "key_id": "0" * 32,
                "artifact_hash": "zz",
            },
            "malformed artifact hash",
        ),
    ],
)
def test_artifact_registry_fails_closed_on_malformed_bindings(
    repository_stack: tuple[ArtifactStore, Repositories],
    document: dict[str, str] | bytes,
    expected_message: str,
) -> None:
    artifacts, repositories = repository_stack
    raw = document if isinstance(document, bytes) else canonical_json_bytes(document)
    reference = artifacts.put_bytes(
        raw,
        kind="manifest",
        media_type="application/vnd.john-connor.key-binding+json",
    )
    repositories.artifacts.register(reference)
    registry = ArtifactKeyRegistry(artifacts, repositories)

    with pytest.raises(IntegrityError, match=expected_message):
        registry.resolve("0" * 32)


def test_artifact_registry_detects_a_binding_that_points_at_wrong_bytes(
    repository_stack: tuple[ArtifactStore, Repositories],
) -> None:
    artifacts, repositories = repository_stack
    keypair = generate_keypair()
    other = generate_keypair()
    registry = ArtifactKeyRegistry(artifacts, repositories)
    key_id = registry.register("sender:alpha", keypair.public_raw)
    registry.register("sender:gamma", other.public_raw)

    # Replace the key binding with one whose key id does not match the stored artifact digest.
    raw_binding = {
        "binding": "public_key.v1",
        "subject_id": "sender:alpha",
        "key_id": key_id,
        "artifact_hash": sha256_bytes(other.public_raw),
    }

    later_store = ArtifactStore(
        artifacts.root,
        clock=FixedClock(INSTANT + timedelta(seconds=1)),
    )
    binding_ref = later_store.put_bytes(
        canonical_json_bytes(raw_binding),
        kind="manifest",
        media_type="application/vnd.john-connor.key-binding+json",
    )
    repositories.artifacts.register(binding_ref)

    fresh = ArtifactKeyRegistry(artifacts, repositories)
    with pytest.raises(IntegrityError, match=r"does not match|binding"):
        fresh.resolve(key_id)
