"""Signed provenance manifests for models, adapters and datasets (threat ``T-04``).

A manifest is a signed claim about a subject: which relative artifacts belong to it, what each one
hashes to, and what provenance tier the signer asserts. It is the only document in the platform
that a third party can hand us, so it is treated as hostile input:

* The schema is closed (``extra="forbid"``) and frozen; every scalar has an explicit bound.
* Artifact paths are relative, lexically normalised, free of ``..``/backslashes/drive letters, and
  unique case-insensitively - the project volume is exFAT, where ``A.bin`` and ``a.bin`` are the
  same file, so two such entries would let a manifest describe one blob twice.
* The signed byte string is the canonical JSON of :meth:`ProvenanceManifest.canonical_claims`
  (sorted keys, UTF-8, no insignificant whitespace, **no floats**). ``metadata`` and ``artifacts``
  are sorted by key before encoding, so a manifest re-serialised by another tool still verifies.
* The signature is Ed25519 over exactly those bytes (``SECURITY_MODEL.md`` section 8). Nothing here
  touches the network or the filesystem: signing and verification are pure functions of bytes.

Why the manifest cannot promote itself
-------------------------------------
``declared_status`` is recorded verbatim so an auditor can see what was claimed, but it is never
trusted. :mod:`john_connor.provenance.status` derives the tier from the signature and the artifact
digests; :mod:`john_connor.provenance.verify` reports both the claim and the derivation, plus a
``DECLARED_STATUS_INVALID`` reason when the claim overreaches the evidence.
"""

from __future__ import annotations

import posixpath
import re
from datetime import UTC, datetime
from typing import Any, ClassVar, Final, Literal, Self

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from john_connor.core.errors import ValidationFailure
from john_connor.core.hashing import canonical_digest, canonical_json_bytes
from john_connor.models.entities import require_sha256_hex, require_utc_datetime

__all__ = [
    "MANIFEST_VERSION",
    "MAX_ARTIFACTS",
    "MAX_ARTIFACT_PATH_LENGTH",
    "MAX_METADATA_ENTRIES",
    "MAX_METADATA_KEY_LENGTH",
    "MAX_METADATA_VALUE_LENGTH",
    "MAX_SUBJECT_ID_LENGTH",
    "ProvenanceManifest",
    "manifest_digest",
    "sign_manifest",
    "verify_manifest_signature",
]

#: The only manifest schema version this runtime produces or accepts.
MANIFEST_VERSION: Final[int] = 1

#: Upper bound on the artifacts one manifest may describe (mirrors the ``artifacts`` table width).
MAX_ARTIFACTS: Final[int] = 64

#: The ``artifacts.path`` column is ``TEXT(512)``; a longer relative path cannot be stored.
MAX_ARTIFACT_PATH_LENGTH: Final[int] = 512

MAX_METADATA_ENTRIES: Final[int] = 32
MAX_METADATA_KEY_LENGTH: Final[int] = 64
MAX_METADATA_VALUE_LENGTH: Final[int] = 512

#: ``trust_policies.subject_id`` and ``models.name`` are 64 characters wide.
MAX_SUBJECT_ID_LENGTH: Final[int] = 64

_ED25519_KEY_BYTES: Final[int] = 32
_SIGNATURE_HEX_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{128}")
_SUBJECT_ID_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
_METADATA_KEY_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_PRINTABLE_MIN_CODE_POINT: Final[int] = 32
_MAX_PREVIEW_CHARS: Final[int] = 128


class _ManifestModel(BaseModel):
    """Frozen, closed-schema base for provenance value objects."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=False,
    )


class ProvenanceManifest(_ManifestModel):
    """Version-1 signed provenance manifest.

    The object is immutable and self-contained: it names its subject, the artifacts that constitute
    it, and optionally the instant after which it must no longer be treated as evidence. Creating
    it is not the same as trusting it - call
    :func:`john_connor.provenance.verify.verify_manifest` before the status is used anywhere.
    """

    version: Literal[1] = 1
    subject_kind: Literal["model", "adapter", "dataset"]
    subject_id: str
    subject_digest: str
    artifacts: dict[str, str] = Field(min_length=1, max_length=MAX_ARTIFACTS)
    declared_status: Literal["EXPERIMENTAL", "DECLARED", "VERIFIED"]
    created_at: datetime
    expires_at: datetime | None = None
    signer_key_id: str
    signature: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("subject_id")
    @classmethod
    def _check_subject_id(cls, value: str) -> str:
        return _require_identifier(value, field="subject_id")

    @field_validator("subject_digest")
    @classmethod
    def _check_subject_digest(cls, value: str) -> str:
        return require_sha256_hex(value, field="subject_digest")

    @field_validator("signer_key_id")
    @classmethod
    def _check_signer_key_id(cls, value: str) -> str:
        return _require_identifier(value, field="signer_key_id")

    @field_validator("artifacts")
    @classmethod
    def _check_artifacts(cls, value: dict[str, str]) -> dict[str, str]:
        seen_casefold: set[str] = set()
        for path, digest in value.items():
            _require_artifact_path(path, field="artifacts")
            require_sha256_hex(digest, field="artifacts")
            folded = path.casefold()
            if folded in seen_casefold:
                raise ValidationFailure(
                    "artifact paths must be unique ignoring case (the volume is case-insensitive)",
                    {"field": "artifacts", "path": path[:_MAX_PREVIEW_CHARS]},
                )
            seen_casefold.add(folded)
        return dict(value)

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="created_at")

    @field_validator("expires_at")
    @classmethod
    def _check_expires_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return require_utc_datetime(value, field="expires_at")

    @field_validator("signature")
    @classmethod
    def _check_signature(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _SIGNATURE_HEX_RE.fullmatch(value) is None:
            raise ValidationFailure(
                "signature must be 128 lowercase hexadecimal characters (Ed25519)",
                {"field": "signature"},
            )
        return value

    @field_validator("metadata")
    @classmethod
    def _check_metadata(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > MAX_METADATA_ENTRIES:
            raise ValidationFailure(
                f"metadata is limited to {MAX_METADATA_ENTRIES} entries",
                {"field": "metadata", "entries": len(value)},
            )
        for key, item in value.items():
            if len(key) > MAX_METADATA_KEY_LENGTH or _METADATA_KEY_RE.fullmatch(key) is None:
                raise ValidationFailure(
                    "metadata keys must be lowercase slugs of at most 64 characters",
                    {"field": "metadata", "key": key[:_MAX_PREVIEW_CHARS]},
                )
            if len(item) > MAX_METADATA_VALUE_LENGTH:
                raise ValidationFailure(
                    f"metadata values are limited to {MAX_METADATA_VALUE_LENGTH} characters",
                    {"field": "metadata", "key": key, "length": len(item)},
                )
            if any(ord(character) < _PRINTABLE_MIN_CODE_POINT for character in item):
                raise ValidationFailure(
                    "metadata values must not contain control characters",
                    {"field": "metadata", "key": key},
                )
        return dict(value)

    @model_validator(mode="after")
    def _check_expiry_window(self) -> Self:
        if self.expires_at is not None and self.expires_at <= self.created_at:
            raise ValidationFailure(
                "expires_at must be strictly after created_at",
                {
                    "field": "expires_at",
                    "created_at": self.created_at.isoformat(),
                    "expires_at": self.expires_at.isoformat(),
                },
            )
        return self

    @property
    def is_signed(self) -> bool:
        """Return whether the manifest carries a signature."""
        return self.signature is not None

    def canonical_claims(self) -> dict[str, Any]:
        """Return the exact, float-free field set the signature covers.

        ``signature`` is excluded because a signature cannot cover itself. Artifact and metadata
        mappings are sorted by key so the encoded bytes do not depend on the order in which a
        caller happened to build the dictionaries.

        Returns:
            A mapping of JSON primitives (``str``/``int``/``None``/``dict``) only.
        """
        return {
            "version": int(self.version),
            "subject_kind": self.subject_kind,
            "subject_id": self.subject_id,
            "subject_digest": self.subject_digest,
            "artifacts": dict(sorted(self.artifacts.items())),
            "declared_status": self.declared_status,
            "created_at": _canonical_instant(self.created_at),
            "expires_at": None if self.expires_at is None else _canonical_instant(self.expires_at),
            "signer_key_id": self.signer_key_id,
            "metadata": dict(sorted(self.metadata.items())),
        }


def manifest_digest(manifest: ProvenanceManifest) -> str:
    """Return the SHA-256 hex digest of the manifest's canonical claims.

    The digest is stable across processes, hosts and serialisation orders, and it ignores the
    signature, so a signed and an unsigned copy of the same claims share a digest. That makes it a
    usable identity for the manifest (``models.provenance_manifest_id``) rather than a digest of
    whichever bytes happened to be written to disk.
    """
    return canonical_digest(manifest.canonical_claims())


def sign_manifest(manifest: ProvenanceManifest, private_key_bytes: bytes) -> ProvenanceManifest:
    """Return a revalidated copy of ``manifest`` carrying an Ed25519 signature.

    Args:
        manifest: The claims to sign. Its existing ``signature`` (if any) is replaced.
        private_key_bytes: The 32-byte Ed25519 seed of the signing key.

    Returns:
        A new :class:`ProvenanceManifest` with ``signature`` set; the input is untouched.

    Raises:
        ValidationFailure: When the key is not exactly 32 raw bytes, or the signed copy fails
            revalidation.
    """
    private_key = _load_private_key(private_key_bytes)
    signature = private_key.sign(canonical_json_bytes(manifest.canonical_claims()))
    payload = manifest.model_dump()
    payload["signature"] = signature.hex()
    return type(manifest).model_validate(payload)


def verify_manifest_signature(manifest: ProvenanceManifest, public_key_bytes: bytes) -> bool:
    """Return whether ``manifest.signature`` is a valid Ed25519 signature by the given key.

    Verification delegates to the Ed25519 implementation, whose comparison is constant-time; the
    only pre-checks are structural (the signature must exist, be 64 bytes, and the public key must
    be 32 bytes). Malformed input is a failed verification, never an exception, so a verifier can
    never be crashed or tricked into treating an unparsable key as valid.

    Args:
        manifest: The manifest whose canonical claims and signature are checked.
        public_key_bytes: The 32-byte raw Ed25519 public key of the expected signer.

    Returns:
        ``True`` only when the signature verifies over the canonical claims.
    """
    signature = manifest.signature
    if signature is None or not isinstance(public_key_bytes, (bytes, bytearray, memoryview)):
        return False
    raw_key = bytes(public_key_bytes)
    if len(raw_key) != _ED25519_KEY_BYTES:
        return False
    try:
        signature_bytes = bytes.fromhex(signature)
        public_key = Ed25519PublicKey.from_public_bytes(raw_key)
        public_key.verify(signature_bytes, canonical_json_bytes(manifest.canonical_claims()))
    except (InvalidSignature, ValueError):
        return False
    return True


def _load_private_key(private_key_bytes: bytes) -> Ed25519PrivateKey:
    """Return an Ed25519 private key from exactly 32 raw seed bytes.

    Raises:
        ValidationFailure: When the input is not raw bytes of the required length.
    """
    if not isinstance(private_key_bytes, (bytes, bytearray, memoryview)):
        raise ValidationFailure(
            "private key must be raw bytes",
            {"field": "private_key_bytes", "value_type": type(private_key_bytes).__name__},
        )
    raw_key = bytes(private_key_bytes)
    if len(raw_key) != _ED25519_KEY_BYTES:
        raise ValidationFailure(
            "an Ed25519 private key is exactly 32 raw bytes",
            {
                "field": "private_key_bytes",
                "length": len(raw_key),
                "expected_length": _ED25519_KEY_BYTES,
            },
        )
    return Ed25519PrivateKey.from_private_bytes(raw_key)


def _require_artifact_path(value: str, *, field: str) -> str:
    """Return ``value`` if it is a safe relative artifact path.

    A manifest describes artifacts that live under the store root, so the path must be relative,
    normalised (no ``.``, ``..`` or duplicate separators), POSIX-spelled and printable. ``:`` is
    rejected as well: it is a drive/alternate-stream separator on other platforms and serves no
    purpose for a content-addressed blob name.

    Raises:
        ValidationFailure: When the path is absent, too long, absolute, or not normalised.
    """
    if not isinstance(value, str) or not value:
        raise ValidationFailure(
            f"{field} keys must be non-empty relative paths",
            {"field": field, "value": repr(value)[:_MAX_PREVIEW_CHARS]},
        )
    if len(value) > MAX_ARTIFACT_PATH_LENGTH:
        raise ValidationFailure(
            f"{field} keys are limited to {MAX_ARTIFACT_PATH_LENGTH} characters",
            {"field": field, "length": len(value)},
        )
    if any(ord(character) < _PRINTABLE_MIN_CODE_POINT for character in value):
        raise ValidationFailure(
            f"{field} keys must not contain control characters",
            {"field": field, "value": repr(value)[:_MAX_PREVIEW_CHARS]},
        )
    if value.startswith("/"):
        raise ValidationFailure(
            f"{field} keys must be relative to the artifact store root",
            {"field": field, "value": value[:_MAX_PREVIEW_CHARS]},
        )
    if "\\" in value or ":" in value:
        raise ValidationFailure(
            f"{field} keys must use POSIX separators and contain no drive or stream prefix",
            {"field": field, "value": value[:_MAX_PREVIEW_CHARS]},
        )
    if posixpath.normpath(value) != value:
        raise ValidationFailure(
            f"{field} keys must be lexically normalised",
            {"field": field, "value": value[:_MAX_PREVIEW_CHARS]},
        )
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValidationFailure(
            f"{field} keys must not escape the store root",
            {"field": field, "value": value[:_MAX_PREVIEW_CHARS]},
        )
    return value


def _require_identifier(value: str, *, field: str) -> str:
    """Return ``value`` if it is a registry-style identifier of at most 64 characters.

    The grammar is deliberately wider than a slug: a subject may be a UUID, a model name
    (``moe_v7``), a dataset id (``SPS-1``) or a key id (32 lowercase hex). It rejects whitespace,
    path separators and control characters so the value is safe to log and to place in a filename.

    Raises:
        ValidationFailure: When the identifier is absent, too long or malformed.
    """
    if (
        not isinstance(value, str)
        or not value
        or len(value) > MAX_SUBJECT_ID_LENGTH
        or _SUBJECT_ID_RE.fullmatch(value) is None
    ):
        raise ValidationFailure(
            f"{field} must match [A-Za-z0-9][A-Za-z0-9_.:-]{{0,63}}",
            {"field": field, "value": repr(value)[:_MAX_PREVIEW_CHARS]},
        )
    return value


def _canonical_instant(value: datetime) -> str:
    """Return a fixed-width UTC instant string used in canonical claims."""
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
