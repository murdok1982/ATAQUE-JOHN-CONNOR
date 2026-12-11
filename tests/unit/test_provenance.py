"""Unit tests for provenance manifests, derived status and manifest verification (JC-016).

Threat ``T-04`` ("trusted because it says so") is the reason this suite exists. The tests pin the
three properties that make the derivation trustworthy:

1. Claim canonicalisation is order-independent and excludes the signature, so a manifest re-encoded
   by another tool still verifies and its digest is a stable identity.
2. Any single changed claim invalidates the Ed25519 signature; malformed keys and signatures fail
   closed instead of raising.
3. ``VERIFIED`` is unreachable without a valid signature *and* a complete artifact digest match,
   no matter what ``declared_status`` says. An expired manifest drops the verified tier.

Keys are derived from fixed byte seeds, so the whole suite is deterministic and touches no file.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import ValidationError

from john_connor.core.errors import ValidationFailure
from john_connor.core.hashing import canonical_json_bytes, sha256_bytes
from john_connor.models.entities import ProvenanceStatus
from john_connor.provenance.manifest import (
    MAX_ARTIFACTS,
    MAX_METADATA_ENTRIES,
    ProvenanceManifest,
    manifest_digest,
    sign_manifest,
    verify_manifest_signature,
)
from john_connor.provenance.status import (
    DECLARED_STATUS_VALUES,
    ProvenanceEvidence,
    derive_status,
    normalize_declared_status,
    transition_allowed,
)
from john_connor.provenance.verify import (
    ALL_REASON_CODES,
    REASON_ARTIFACT_DIGEST_MISMATCH,
    REASON_ARTIFACT_MISSING,
    REASON_DECLARED_STATUS_INVALID,
    REASON_EXPIRED,
    REASON_INVALID_SIGNATURE,
    REASON_MISSING_SIGNATURE,
    REASON_UNKNOWN_SUBJECT,
    ProvenanceVerification,
    verify_artifacts,
    verify_manifest,
)

pytestmark = pytest.mark.unit

CREATED_AT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
EXPIRES_AT = CREATED_AT + timedelta(hours=1)
WEIGHTS_DIGEST = "abae5528c4467d53a1183fe2a37c75e7b6f1ff7af954b38fc4d1023ad0f4dbba"
CONFIG_DIGEST = "c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2"
UNRELATED_DIGEST = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
PRIVATE_SEED = bytes(range(32))
OTHER_PRIVATE_SEED = bytes(range(32, 64))
ARTIFACT_HASHES = {"model.safetensors": WEIGHTS_DIGEST, "config.json": CONFIG_DIGEST}


def _public_key(seed: bytes) -> bytes:
    private_key = Ed25519PrivateKey.from_private_bytes(seed)
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


PUBLIC_KEY = _public_key(PRIVATE_SEED)
OTHER_PUBLIC_KEY = _public_key(OTHER_PRIVATE_SEED)
SIGNER_KEY_ID = sha256_bytes(PUBLIC_KEY)[:32]


def _flipped_hex(value: str) -> str:
    """Return ``value`` with its last character changed to a different hex digit."""
    tail = "1" if value[-1] != "1" else "0"
    return value[:-1] + tail


def manifest_payload() -> dict[str, Any]:
    return {
        "subject_kind": "model",
        "subject_id": "moe_v7",
        "subject_digest": WEIGHTS_DIGEST,
        "artifacts": dict(ARTIFACT_HASHES),
        "declared_status": "DECLARED",
        "created_at": CREATED_AT,
        "signer_key_id": SIGNER_KEY_ID,
        "metadata": {"origin": "local", "curriculum": "unknown"},
    }


def manifest(**overrides: Any) -> ProvenanceManifest:
    payload = manifest_payload()
    payload.update(overrides)
    return ProvenanceManifest.model_validate(payload)


def signed_manifest(**overrides: Any) -> ProvenanceManifest:
    return sign_manifest(manifest(**overrides), PRIVATE_SEED)


def _contains_float(value: Any) -> bool:
    if isinstance(value, float):
        return True
    if isinstance(value, dict):
        return any(_contains_float(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_float(item) for item in value)
    return False


# --------------------------------------------------------------------------------------
# Manifest schema
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("declared", DECLARED_STATUS_VALUES)
def test_manifest_accepts_every_declarable_status(declared: str) -> None:
    assert manifest(declared_status=declared).declared_status == declared


def test_manifest_rejects_unknown_declared_status() -> None:
    with pytest.raises(ValidationError, match="declared_status"):
        manifest(declared_status="TRUSTED")


def test_manifest_rejects_unknown_version() -> None:
    with pytest.raises(ValidationError, match="version"):
        manifest(version=2)


def test_manifest_rejects_unknown_fields() -> None:
    payload = manifest_payload()
    payload["trust_me"] = True
    with pytest.raises(ValidationError, match="trust_me"):
        ProvenanceManifest.model_validate(payload)


@pytest.mark.parametrize("subject_id", ["", "moe v7", "moe/v7", "a" * 65, "moe\nv7"])
def test_manifest_rejects_malformed_subject_id(subject_id: str) -> None:
    with pytest.raises(ValidationFailure, match="subject_id"):
        manifest(subject_id=subject_id)


@pytest.mark.parametrize(
    "subject_digest",
    [WEIGHTS_DIGEST.upper(), WEIGHTS_DIGEST[:-1], "z" * 64, ""],
)
def test_manifest_rejects_malformed_subject_digest(subject_digest: str) -> None:
    with pytest.raises(ValidationFailure, match="subject_digest"):
        manifest(subject_digest=subject_digest)


def test_manifest_rejects_empty_artifact_map() -> None:
    with pytest.raises(ValidationError, match="artifacts"):
        manifest(artifacts={})


def test_manifest_rejects_too_many_artifacts() -> None:
    artifacts = {f"blob_{index}.bin": WEIGHTS_DIGEST for index in range(MAX_ARTIFACTS + 1)}
    with pytest.raises(ValidationError, match="artifacts"):
        manifest(artifacts=artifacts)


@pytest.mark.parametrize(
    "path",
    [
        "/absolute/model.safetensors",
        "../escape.bin",
        "nested/../../escape.bin",
        "nested//model.bin",
        "nested\\model.bin",
        "C:model.bin",
        "trailing/",
        "./model.bin",
        "..",
        "",
        "a" * 513,
        "model\x01safetensors",
    ],
)
def test_manifest_rejects_unsafe_artifact_paths(path: str) -> None:
    with pytest.raises(ValidationFailure, match="artifacts"):
        manifest(artifacts={path: WEIGHTS_DIGEST})


def test_manifest_rejects_case_colliding_artifact_paths() -> None:
    with pytest.raises(ValidationFailure, match="ignoring case"):
        manifest(artifacts={"config.json": CONFIG_DIGEST, "Config.json": WEIGHTS_DIGEST})


def test_manifest_accepts_nested_relative_artifact_paths() -> None:
    nested = {"layers/layer_0.safetensors": WEIGHTS_DIGEST, "config.json": CONFIG_DIGEST}
    assert manifest(artifacts=nested).artifacts == nested


@pytest.mark.parametrize("digest", ["not-a-digest", WEIGHTS_DIGEST.upper(), WEIGHTS_DIGEST[:-1]])
def test_manifest_rejects_malformed_artifact_digests(digest: str) -> None:
    with pytest.raises(ValidationFailure, match="artifacts"):
        manifest(artifacts={"model.safetensors": digest})


def test_manifest_rejects_naive_created_at() -> None:
    with pytest.raises(ValidationFailure, match="created_at"):
        manifest(created_at=datetime.fromisoformat("2026-12-11T12:00:00"))


def test_manifest_rejects_non_utc_created_at() -> None:
    shifted = datetime(2026, 12, 11, 14, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    with pytest.raises(ValidationFailure, match="created_at"):
        manifest(created_at=shifted)


def test_manifest_rejects_expiry_not_after_creation() -> None:
    with pytest.raises(ValidationFailure, match="expires_at"):
        manifest(expires_at=CREATED_AT)


def test_manifest_accepts_expiry_after_creation() -> None:
    assert manifest(expires_at=EXPIRES_AT).expires_at == EXPIRES_AT


def test_manifest_rejects_oversized_metadata() -> None:
    metadata = {f"key_{index}": "value" for index in range(MAX_METADATA_ENTRIES + 1)}
    with pytest.raises(ValidationFailure, match="metadata"):
        manifest(metadata=metadata)


@pytest.mark.parametrize(
    "metadata",
    [
        {"UPPER": "value"},
        {"note": "line\nbreak"},
        {"note": "x" * 513},
    ],
)
def test_manifest_rejects_malformed_metadata(metadata: dict[str, str]) -> None:
    with pytest.raises(ValidationFailure, match="metadata"):
        manifest(metadata=metadata)


def test_manifest_exposes_signature_grammar() -> None:
    assert manifest().is_signed is False
    assert manifest(signature=None).signature is None
    assert signed_manifest().is_signed is True
    with pytest.raises(ValidationFailure, match="signature"):
        manifest(signature="0" * 127)


def test_manifest_is_frozen() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        manifest().signature = "0" * 128


# --------------------------------------------------------------------------------------
# Canonical claims and signing
# --------------------------------------------------------------------------------------


def test_canonical_claims_exclude_the_signature() -> None:
    unsigned = manifest()
    signed = sign_manifest(unsigned, PRIVATE_SEED)
    assert "signature" not in signed.canonical_claims()
    assert signed.canonical_claims() == unsigned.canonical_claims()


def test_manifest_digest_is_stable_across_key_and_claim_order() -> None:
    first = manifest()
    reordered = manifest(
        artifacts={"config.json": CONFIG_DIGEST, "model.safetensors": WEIGHTS_DIGEST},
        metadata={"curriculum": "unknown", "origin": "local"},
    )
    assert manifest_digest(first) == manifest_digest(reordered)
    assert manifest_digest(first) == manifest_digest(sign_manifest(first, PRIVATE_SEED))


def test_canonical_claims_contain_no_floats() -> None:
    assert _contains_float(manifest(expires_at=EXPIRES_AT).canonical_claims()) is False


def test_canonical_claims_are_encoded_with_sorted_keys() -> None:
    claims = manifest(expires_at=EXPIRES_AT).canonical_claims()
    encoded = canonical_json_bytes(claims)
    decoded = json.loads(encoded)
    assert list(decoded) == sorted(decoded)
    assert list(decoded["artifacts"]) == sorted(decoded["artifacts"])
    assert list(decoded["metadata"]) == sorted(decoded["metadata"])
    assert decoded["expires_at"] == "2026-12-11T13:00:00.000000Z"


def test_sign_manifest_returns_a_signed_copy_and_leaves_the_original_unsigned() -> None:
    unsigned = manifest()
    signed = sign_manifest(unsigned, PRIVATE_SEED)
    assert signed.signature is not None
    assert len(signed.signature) == 128
    assert unsigned.signature is None
    assert signed != unsigned
    assert manifest_digest(signed) == manifest_digest(unsigned)


@pytest.mark.parametrize("seed", [b"", b"\x00" * 31, b"\x00" * 33])
def test_sign_manifest_rejects_malformed_private_key(seed: bytes) -> None:
    with pytest.raises(ValidationFailure, match="Ed25519"):
        sign_manifest(manifest(), seed)


def test_sign_manifest_rejects_non_bytes_private_key() -> None:
    with pytest.raises(ValidationFailure, match="raw bytes"):
        sign_manifest(manifest(), "not-a-key")  # type: ignore[arg-type]


def test_verify_manifest_signature_accepts_a_roundtrip() -> None:
    assert verify_manifest_signature(signed_manifest(), PUBLIC_KEY) is True


def test_verify_manifest_signature_rejects_an_unsigned_manifest() -> None:
    assert verify_manifest_signature(manifest(), PUBLIC_KEY) is False


def test_verify_manifest_signature_rejects_another_key() -> None:
    assert verify_manifest_signature(signed_manifest(), OTHER_PUBLIC_KEY) is False


def test_verify_manifest_signature_rejects_a_tampered_metadata_value() -> None:
    signed = signed_manifest()
    payload = signed.model_dump()
    payload["metadata"] = {**signed.metadata, "origin": "remote"}
    tampered = ProvenanceManifest.model_validate(payload)
    assert verify_manifest_signature(tampered, PUBLIC_KEY) is False


def test_verify_manifest_signature_rejects_a_tampered_artifact_digest() -> None:
    signed = signed_manifest()
    payload = signed.model_dump()
    payload["artifacts"] = {"model.safetensors": CONFIG_DIGEST, "config.json": CONFIG_DIGEST}
    tampered = ProvenanceManifest.model_validate(payload)
    assert verify_manifest_signature(tampered, PUBLIC_KEY) is False


@pytest.mark.parametrize(
    ("field", "tampered_value"),
    [
        ("subject_digest", _flipped_hex(WEIGHTS_DIGEST)),
        ("declared_status", "VERIFIED"),
        ("created_at", CREATED_AT + timedelta(seconds=1)),
        ("signer_key_id", "0" * 32),
    ],
)
def test_verify_manifest_signature_rejects_a_tampered_claim(
    field: str,
    tampered_value: object,
) -> None:
    payload = signed_manifest().model_dump()
    payload[field] = tampered_value
    tampered = ProvenanceManifest.model_validate(payload)
    assert verify_manifest_signature(tampered, PUBLIC_KEY) is False


@pytest.mark.parametrize("public_key", [b"", b"\x01" * 31, b"\x02" * 33])
def test_verify_manifest_signature_rejects_malformed_public_keys(public_key: bytes) -> None:
    assert verify_manifest_signature(signed_manifest(), public_key) is False


def test_verify_manifest_signature_rejects_a_forged_signature() -> None:
    assert verify_manifest_signature(manifest(signature="0" * 128), PUBLIC_KEY) is False


# --------------------------------------------------------------------------------------
# Status derivation
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("signed", "valid", "matched", "expected"),
    [
        (True, True, True, ProvenanceStatus.VERIFIED),
        (True, True, False, ProvenanceStatus.DECLARED),
        (True, False, True, ProvenanceStatus.UNKNOWN),
        (True, False, False, ProvenanceStatus.UNKNOWN),
        (False, False, True, ProvenanceStatus.EXPERIMENTAL),
        (False, True, True, ProvenanceStatus.EXPERIMENTAL),
        (False, False, False, ProvenanceStatus.UNKNOWN),
        (False, True, False, ProvenanceStatus.UNKNOWN),
    ],
)
def test_derive_status_truth_table(
    signed: bool,
    valid: bool,
    matched: bool,
    expected: ProvenanceStatus,
) -> None:
    status = derive_status(
        signed_manifest=signed,
        manifest_valid=valid,
        declared_status=None,
        artifacts_matched=matched,
    )
    assert status is expected


@pytest.mark.parametrize("signed_manifest", [False, True])
@pytest.mark.parametrize("manifest_valid", [False, True])
@pytest.mark.parametrize("artifacts_matched", [False, True])
def test_derive_status_never_trusts_a_declared_verified(
    signed_manifest: bool,
    manifest_valid: bool,
    artifacts_matched: bool,
) -> None:
    status = derive_status(
        signed_manifest=signed_manifest,
        manifest_valid=manifest_valid,
        declared_status="VERIFIED",
        artifacts_matched=artifacts_matched,
    )
    if signed_manifest and manifest_valid and artifacts_matched:
        assert status is ProvenanceStatus.VERIFIED
    else:
        assert status is not ProvenanceStatus.VERIFIED


def test_derive_status_keeps_a_declared_experimental_subject_experimental() -> None:
    status = derive_status(
        signed_manifest=False,
        manifest_valid=False,
        declared_status="EXPERIMENTAL",
        artifacts_matched=True,
    )
    assert status is ProvenanceStatus.EXPERIMENTAL


def test_derive_status_treats_hashed_local_bytes_as_experimental() -> None:
    status = derive_status(
        signed_manifest=False,
        manifest_valid=False,
        declared_status=None,
        artifacts_matched=True,
    )
    assert status is ProvenanceStatus.EXPERIMENTAL


def test_derive_status_without_any_evidence_is_unknown() -> None:
    status = derive_status(signed_manifest=False, manifest_valid=False, declared_status=None)
    assert status is ProvenanceStatus.UNKNOWN


@pytest.mark.parametrize("declared", [None, "", "TRUSTED", "unknown", "verified"])
def test_derive_status_treats_malformed_declarations_as_absent(declared: str | None) -> None:
    status = derive_status(
        signed_manifest=False,
        manifest_valid=False,
        declared_status=declared,
    )
    assert status is ProvenanceStatus.UNKNOWN


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("UNKNOWN", None),
        ("BOGUS", None),
        ("EXPERIMENTAL", ProvenanceStatus.EXPERIMENTAL),
        ("DECLARED", ProvenanceStatus.DECLARED),
        ("VERIFIED", ProvenanceStatus.VERIFIED),
    ],
)
def test_normalize_declared_status(value: str | None, expected: ProvenanceStatus | None) -> None:
    assert normalize_declared_status(value) is expected


@pytest.mark.parametrize(
    ("current", "target", "allowed"),
    [
        (ProvenanceStatus.UNKNOWN, ProvenanceStatus.UNKNOWN, True),
        (ProvenanceStatus.UNKNOWN, ProvenanceStatus.EXPERIMENTAL, True),
        (ProvenanceStatus.UNKNOWN, ProvenanceStatus.DECLARED, True),
        (ProvenanceStatus.UNKNOWN, ProvenanceStatus.VERIFIED, False),
        (ProvenanceStatus.EXPERIMENTAL, ProvenanceStatus.UNKNOWN, True),
        (ProvenanceStatus.EXPERIMENTAL, ProvenanceStatus.DECLARED, True),
        (ProvenanceStatus.EXPERIMENTAL, ProvenanceStatus.VERIFIED, False),
        (ProvenanceStatus.DECLARED, ProvenanceStatus.VERIFIED, True),
        (ProvenanceStatus.DECLARED, ProvenanceStatus.EXPERIMENTAL, True),
        (ProvenanceStatus.VERIFIED, ProvenanceStatus.VERIFIED, True),
        (ProvenanceStatus.VERIFIED, ProvenanceStatus.DECLARED, True),
        (ProvenanceStatus.VERIFIED, ProvenanceStatus.UNKNOWN, True),
    ],
)
def test_transition_allowed_table(
    current: ProvenanceStatus,
    target: ProvenanceStatus,
    allowed: bool,
) -> None:
    assert transition_allowed(current, target) is allowed


def test_transition_allowed_accepts_string_forms() -> None:
    assert transition_allowed("DECLARED", "VERIFIED") is True
    assert transition_allowed("UNKNOWN", "VERIFIED") is False


def test_transition_allowed_rejects_unknown_states() -> None:
    with pytest.raises(ValidationFailure, match="current"):
        transition_allowed("TRUSTED", ProvenanceStatus.DECLARED)
    with pytest.raises(ValidationFailure, match="target"):
        transition_allowed(ProvenanceStatus.DECLARED, "TRUSTED")


def test_provenance_evidence_derives_the_same_status() -> None:
    evidence = ProvenanceEvidence(
        signed_manifest=True,
        manifest_valid=True,
        artifacts_matched=True,
        declared_status="DECLARED",
        reasons=(REASON_ARTIFACT_MISSING,),
    )
    assert evidence.status() is ProvenanceStatus.VERIFIED
    assert evidence.reasons == (REASON_ARTIFACT_MISSING,)


def test_provenance_evidence_with_an_invalid_signature_is_unknown() -> None:
    evidence = ProvenanceEvidence(
        signed_manifest=True,
        manifest_valid=False,
        artifacts_matched=True,
    )
    assert evidence.status() is ProvenanceStatus.UNKNOWN


# --------------------------------------------------------------------------------------
# Manifest verification
# --------------------------------------------------------------------------------------


def test_verify_manifest_accepts_a_complete_chain() -> None:
    verification = verify_manifest(signed_manifest(), PUBLIC_KEY, ARTIFACT_HASHES, CREATED_AT)
    assert isinstance(verification, ProvenanceVerification)
    assert verification.valid is True
    assert verification.signature_valid is True
    assert verification.digests_matched is True
    assert verification.expired is False
    assert verification.status is ProvenanceStatus.VERIFIED
    assert verification.reasons == ()


def test_verify_manifest_missing_signature_cannot_exceed_declared() -> None:
    verification = verify_manifest(manifest(), PUBLIC_KEY, ARTIFACT_HASHES, CREATED_AT)
    assert verification.valid is False
    assert verification.signature_valid is False
    assert verification.status is ProvenanceStatus.DECLARED
    assert verification.reasons == (REASON_MISSING_SIGNATURE,)


def test_verify_manifest_invalid_signature_is_unknown() -> None:
    verification = verify_manifest(
        signed_manifest(declared_status="VERIFIED"),
        OTHER_PUBLIC_KEY,
        ARTIFACT_HASHES,
        CREATED_AT,
    )
    assert verification.status is ProvenanceStatus.UNKNOWN
    assert verification.reasons == (REASON_INVALID_SIGNATURE, REASON_DECLARED_STATUS_INVALID)


def test_verify_manifest_without_public_key_reports_invalid_signature() -> None:
    verification = verify_manifest(signed_manifest(), None, ARTIFACT_HASHES, CREATED_AT)
    assert verification.signature_valid is False
    assert verification.status is ProvenanceStatus.UNKNOWN
    assert verification.reasons == (REASON_INVALID_SIGNATURE,)


def test_verify_manifest_missing_artifact_caps_at_declared() -> None:
    observed = {"model.safetensors": WEIGHTS_DIGEST}
    verification = verify_manifest(signed_manifest(), PUBLIC_KEY, observed, CREATED_AT)
    assert verification.digests_matched is False
    assert verification.valid is False
    assert verification.status is ProvenanceStatus.DECLARED
    assert verification.reasons == (REASON_ARTIFACT_MISSING,)


def test_verify_manifest_artifact_digest_mismatch_is_reported() -> None:
    observed = {"model.safetensors": CONFIG_DIGEST, "config.json": CONFIG_DIGEST}
    verification = verify_manifest(signed_manifest(), PUBLIC_KEY, observed, CREATED_AT)
    assert verification.digests_matched is False
    assert verification.status is ProvenanceStatus.DECLARED
    assert verification.reasons == (REASON_ARTIFACT_DIGEST_MISMATCH,)


@pytest.mark.parametrize("observed_digest", [123, "ñ" * 64, b"a" * 64])
def test_verify_manifest_treats_unusable_observed_digests_as_mismatch(
    observed_digest: object,
) -> None:
    observed = {"model.safetensors": observed_digest, "config.json": CONFIG_DIGEST}
    verification = verify_manifest(signed_manifest(), PUBLIC_KEY, observed, CREATED_AT)
    assert verification.digests_matched is False
    assert REASON_ARTIFACT_DIGEST_MISMATCH in verification.reasons


def test_verify_manifest_rejects_an_unvalidated_declared_status() -> None:
    unvalidated = ProvenanceManifest.model_construct(
        subject_kind="model",
        subject_id="moe_v7",
        subject_digest=WEIGHTS_DIGEST,
        artifacts=dict(ARTIFACT_HASHES),
        declared_status="TRUSTED",
        created_at=CREATED_AT,
        signer_key_id=SIGNER_KEY_ID,
    )
    verification = verify_manifest(unvalidated, PUBLIC_KEY, ARTIFACT_HASHES, CREATED_AT)
    assert REASON_DECLARED_STATUS_INVALID in verification.reasons
    assert verification.status is ProvenanceStatus.EXPERIMENTAL


def test_verify_manifest_unknown_subject_when_nothing_matches() -> None:
    observed = {"unrelated.bin": UNRELATED_DIGEST}
    verification = verify_manifest(signed_manifest(), PUBLIC_KEY, observed, CREATED_AT)
    assert verification.status is ProvenanceStatus.DECLARED
    assert verification.reasons == (REASON_ARTIFACT_MISSING, REASON_UNKNOWN_SUBJECT)


def test_verify_manifest_unchecked_artifacts_never_verify() -> None:
    verification = verify_manifest(
        signed_manifest(declared_status="VERIFIED"),
        PUBLIC_KEY,
        None,
        CREATED_AT,
    )
    assert verification.digests_matched is False
    assert verification.valid is False
    assert verification.status is ProvenanceStatus.DECLARED
    assert verification.reasons == ()


def test_verify_manifest_expired_caps_at_declared() -> None:
    verification = verify_manifest(
        signed_manifest(expires_at=EXPIRES_AT),
        PUBLIC_KEY,
        ARTIFACT_HASHES,
        EXPIRES_AT,
    )
    assert verification.expired is True
    assert verification.valid is False
    assert verification.status is ProvenanceStatus.DECLARED
    assert verification.reasons == (REASON_EXPIRED,)


def test_verify_manifest_is_valid_one_instant_before_expiry() -> None:
    verification = verify_manifest(
        signed_manifest(expires_at=EXPIRES_AT),
        PUBLIC_KEY,
        ARTIFACT_HASHES,
        EXPIRES_AT - timedelta(seconds=1),
    )
    assert verification.expired is False
    assert verification.status is ProvenanceStatus.VERIFIED


def test_verify_manifest_expired_verified_claim_is_invalid() -> None:
    verification = verify_manifest(
        signed_manifest(declared_status="VERIFIED", expires_at=EXPIRES_AT),
        PUBLIC_KEY,
        ARTIFACT_HASHES,
        EXPIRES_AT + timedelta(seconds=1),
    )
    assert verification.status is ProvenanceStatus.DECLARED
    assert verification.reasons == (REASON_EXPIRED, REASON_DECLARED_STATUS_INVALID)


def test_verify_manifest_supported_verified_claim_has_no_extra_reason() -> None:
    verification = verify_manifest(
        signed_manifest(declared_status="VERIFIED"),
        PUBLIC_KEY,
        ARTIFACT_HASHES,
        CREATED_AT,
    )
    assert verification.reasons == ()
    assert verification.status is ProvenanceStatus.VERIFIED


def test_verify_manifest_reports_reasons_in_canonical_order() -> None:
    observed = {"unrelated.bin": UNRELATED_DIGEST}
    verification = verify_manifest(
        manifest(declared_status="VERIFIED", expires_at=EXPIRES_AT),
        PUBLIC_KEY,
        observed,
        EXPIRES_AT + timedelta(seconds=1),
    )
    seen = set(verification.reasons)
    assert verification.reasons == tuple(code for code in ALL_REASON_CODES if code in seen)
    assert seen == {
        REASON_MISSING_SIGNATURE,
        REASON_ARTIFACT_MISSING,
        REASON_UNKNOWN_SUBJECT,
        REASON_EXPIRED,
        REASON_DECLARED_STATUS_INVALID,
    }


def test_verify_manifest_rejects_a_naive_verification_instant() -> None:
    expired_manifest = signed_manifest(expires_at=EXPIRES_AT)
    with pytest.raises(ValidationFailure, match="now"):
        verify_manifest(
            expired_manifest,
            PUBLIC_KEY,
            ARTIFACT_HASHES,
            datetime.fromisoformat("2026-12-11T12:30:00"),
        )


class _FakeStore:
    """Minimal content-addressed store exposing only ``verify(digest)``."""

    def __init__(self, present: set[str]) -> None:
        self.present = present
        self.calls: list[str] = []

    def verify(self, digest: str) -> bool:
        self.calls.append(digest)
        return digest in self.present


def test_verify_artifacts_all_blobs_present() -> None:
    store = _FakeStore({WEIGHTS_DIGEST, CONFIG_DIGEST})
    matched, reasons = verify_artifacts(store, signed_manifest())
    assert matched is True
    assert reasons == ()
    assert sorted(store.calls) == sorted([WEIGHTS_DIGEST, CONFIG_DIGEST])


def test_verify_artifacts_reports_a_missing_blob() -> None:
    store = _FakeStore({WEIGHTS_DIGEST})
    matched, reasons = verify_artifacts(store, signed_manifest())
    assert matched is False
    assert reasons == (REASON_ARTIFACT_MISSING,)


def test_verify_artifacts_without_any_blob_reports_unknown_subject() -> None:
    store = _FakeStore(set())
    matched, reasons = verify_artifacts(store, signed_manifest())
    assert matched is False
    assert reasons == (REASON_ARTIFACT_MISSING, REASON_UNKNOWN_SUBJECT)
