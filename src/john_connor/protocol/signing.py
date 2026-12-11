"""Ed25519 signing, envelope signatures and the public-key registry.

The cryptographic profile is fixed by ``SECURITY_MODEL.md`` section 8 and ``ADR-006``: Ed25519
(RFC 8032) through :mod:`cryptography`, 32-byte raw keys, 64-byte signatures, SHA-256 over the
canonical envelope bytes, and a key id equal to the first 32 hexadecimal characters (16 bytes) of
``sha256(public_key)``. The id is non-secret, stable and self-verifying: a holder of any public key
can recompute it and check that a registry entry binds the key it claims to.

What the signature covers
-------------------------
:meth:`JCLPEnvelope.canonical_claims` returns every identity-bearing field except ``signature``,
``signed_digest`` and ``signer_key_id`` (a signature cannot cover itself). ``signed_digest`` is the
SHA-256 of the RFC 8785 canonical bytes of those claims; ``signature`` is Ed25519 over the **raw
digest bytes**. Verification recomputes the digest from the claims and verifies the signature over
that recomputed digest, so changing any claim invalidates both checks.

Fail-closed verification
------------------------
:func:`verify_envelope` returns a typed :class:`SignatureVerification` for every bad signature. It
raises only when its *inputs* are malformed (a non-envelope object, or a public key that is not 32
raw bytes / valid PEM / 64 hex characters). :func:`verify_bytes` is even more defensive and returns
``False`` for every malformed signature or key rather than raising.

Key registry
------------
``artifacts`` is the content-addressed blob store and ``repositories`` the typed database gateway.
A public key is stored as an artifact of kind ``public_key``; because the eleven-table schema has
no ``subject_id`` column on ``artifacts``, the subject binding is itself a small canonical-JSON
artifact of kind ``manifest`` with media type
``application/vnd.john-connor.key-binding+json``. Bindings are append-only: rotating a subject's key
adds a new binding while the old key artifact and binding stay
resolvable for historical messages (``ADR-006`` rotation rule).
"""

from __future__ import annotations

import hmac
import json
import logging
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol, runtime_checkable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from john_connor.core.errors import (
    ConflictError,
    IntegrityError,
    NotFoundError,
    ValidationFailure,
)
from john_connor.core.hashing import sha256_bytes
from john_connor.protocol.canonical import (
    canonical_digest,
    canonical_json_bytes,
)
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.envelope import JCLPEnvelope

__all__ = [
    "PRIVATE_KEY_BYTES",
    "PUBLIC_KEY_BYTES",
    "SIGNATURE_BYTES",
    "ArtifactKeyRegistry",
    "InMemoryKeyRegistry",
    "KeyId",
    "KeyRegistry",
    "Keypair",
    "SignatureVerification",
    "derive_key_id",
    "fingerprint",
    "generate_keypair",
    "parse_public_key",
    "public_key_pem",
    "sign_bytes",
    "sign_envelope",
    "verify_bytes",
    "verify_envelope",
]

_LOGGER = logging.getLogger(__name__)

#: A raw Ed25519 private key is a 32-byte seed.
PRIVATE_KEY_BYTES: Final[int] = 32

#: A raw Ed25519 public key is 32 bytes.
PUBLIC_KEY_BYTES: Final[int] = 32

#: An Ed25519 signature is 64 bytes / 128 hexadecimal characters.
SIGNATURE_BYTES: Final[int] = 64

#: Key ids are the first 16 bytes of ``sha256(public_key)`` rendered as hex.
KEY_ID_HEX_LENGTH: Final[int] = 32

_KEY_ID_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{32}")
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_IDENTITY_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9:_.-]{0,63}")
_PEM_PREFIX: Final[str] = "-----BEGIN"
_PUBLIC_KEY_MEDIA_TYPE: Final[str] = "application/x-ed25519-public-key"
_BINDING_MEDIA_TYPE: Final[str] = "application/vnd.john-connor.key-binding+json"
_BINDING_VERSION: Final[str] = "public_key.v1"
_ARTIFACT_SCAN_PAGE: Final[int] = 500

#: A key id: first 32 lowercase hex characters of ``sha256(public_raw)``.
type KeyId = str


@dataclass(frozen=True, slots=True)
class Keypair:
    """A freshly generated Ed25519 key pair and its derived, non-secret key id."""

    private_raw: bytes
    public_raw: bytes
    key_id: KeyId

    def __post_init__(self) -> None:
        private = _require_raw_key(self.private_raw, field="private_raw")
        public = _require_raw_key(self.public_raw, field="public_raw")
        expected = derive_key_id(public)
        if self.key_id != expected:
            raise ValidationFailure(
                "keypair key_id does not match sha256(public_raw)",
                {"field": "key_id", "expected": expected, "received": self.key_id},
            )
        object.__setattr__(self, "private_raw", private)
        object.__setattr__(self, "public_raw", public)


@dataclass(frozen=True, slots=True)
class SignatureVerification:
    """The outcome of verifying an envelope digest and signature.

    ``valid`` is true only when both checks pass. ``reasons`` holds stable
    :class:`RejectionCode` wire strings, in a deterministic order, for the checks that failed.
    """

    valid: bool
    digest_valid: bool
    signature_valid: bool
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("valid", "digest_valid", "signature_valid"):
            if not isinstance(getattr(self, field), bool):
                raise ValidationFailure(
                    "signature verification fields must be booleans",
                    {"field": field},
                )
        if not isinstance(self.reasons, tuple) or not all(
            isinstance(reason, str) for reason in self.reasons
        ):
            raise ValidationFailure(
                "signature verification reasons must be a tuple of strings",
                {"field": "reasons"},
            )
        if self.valid != (self.digest_valid and self.signature_valid):
            raise ValidationFailure(
                "a valid verification requires both digest and signature to be valid",
                {"field": "valid"},
            )


@runtime_checkable
class KeyRegistry(Protocol):
    """Binds a subject identity to registered public keys."""

    def register(self, subject_id: str, public_raw: bytes) -> KeyId:
        """Register ``public_raw`` for ``subject_id`` and return its key id."""
        ...

    def resolve(self, key_id: KeyId) -> bytes:
        """Return the raw public key registered under ``key_id``."""
        ...

    def resolve_subject(self, subject_id: str) -> bytes:
        """Return the newest registered public key for ``subject_id``."""
        ...


class _ArtifactReferenceLike(Protocol):
    """The identity fields an artifact store reference exposes."""

    @property
    def hash(self) -> str:
        """Lowercase SHA-256 digest of the stored bytes."""
        ...


class ArtifactStoreLike(Protocol):
    """The subset of :class:`~john_connor.storage.artifacts.ArtifactStore` used here."""

    def put_bytes(
        self,
        data: bytes,
        *,
        kind: str,
        media_type: str,
        expected_hash: str | None = None,
    ) -> _ArtifactReferenceLike:
        """Store bytes and return their content reference."""
        ...

    def read_bytes(self, ref_or_hash: str, *, verify: bool = True) -> bytes:
        """Read a stored artifact, re-verifying its digest by default."""
        ...


class _ArtifactRecordLike(Protocol):
    """The metadata of one registered artifact row."""

    @property
    def hash(self) -> str:
        """Artifact content digest."""
        ...

    @property
    def media_type(self) -> str:
        """Registered media type."""
        ...


class ArtifactsRepositoryLike(Protocol):
    """The subset of :class:`~john_connor.storage.repositories.ArtifactsRepository` used here."""

    def register(self, reference: Any, producer_run_id: str | None = None) -> Any:
        """Register a stored artifact (idempotent on its content hash)."""
        ...

    def list(
        self,
        kind: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[_ArtifactRecordLike]:
        """Return one page of artifacts, newest first."""
        ...


class RepositoriesLike(Protocol):
    """The repository container surface required by :class:`ArtifactKeyRegistry`."""

    @property
    def artifacts(self) -> ArtifactsRepositoryLike:
        """The artifact registry."""
        ...


@dataclass(frozen=True, slots=True)
class _KeyBinding:
    """One persisted subject -> key binding."""

    subject_id: str
    key_id: KeyId
    artifact_hash: str


def generate_keypair() -> Keypair:
    """Generate a new Ed25519 key pair using the operating system's CSPRNG."""
    private_key = Ed25519PrivateKey.generate()
    private_raw = private_key.private_bytes_raw()
    public_raw = private_key.public_key().public_bytes_raw()
    return Keypair(
        private_raw=private_raw,
        public_raw=public_raw,
        key_id=derive_key_id(public_raw),
    )


def derive_key_id(public_raw: bytes) -> KeyId:
    """Return the key id of a raw public key (first 32 hex of ``sha256(public_raw)``).

    Raises:
        ValidationFailure: When ``public_raw`` is not exactly 32 bytes.
    """
    raw = _require_raw_key(public_raw, field="public_raw")
    return sha256_bytes(raw)[:KEY_ID_HEX_LENGTH]


def fingerprint(public_raw: bytes) -> KeyId:
    """Alias of :func:`derive_key_id` for callers that speak of a key fingerprint."""
    return derive_key_id(public_raw)


def sign_bytes(private_raw: bytes, message: bytes) -> str:
    """Sign ``message`` with a raw Ed25519 private seed and return the lowercase hex signature.

    Raises:
        ValidationFailure: When the key is not 32 raw bytes or ``message`` is not bytes-like.
    """
    private_key = _load_private_key(private_raw)
    payload = _require_bytes(message, field="message")
    return private_key.sign(payload).hex()


def _parse_signature_hex(value: object) -> bytes | None:
    """Return the 64 signature bytes for a 128-character hex string, or ``None``."""
    if not isinstance(value, str) or len(value) != SIGNATURE_BYTES * 2:
        return None
    try:
        signature = bytes.fromhex(value)
    except ValueError:
        return None
    return signature


def verify_bytes(public_raw: bytes, signature_hex: object, message: bytes) -> bool:
    """Return whether ``signature_hex`` is a valid Ed25519 signature of ``message``.

    The function fails closed: any malformed key, signature or message returns ``False`` instead of
    raising, so a verifier cannot be crashed or tricked into treating an unparsable input as valid.
    ``signature_hex`` is typed ``object`` because this is a verification boundary: the runtime check
    below, not the annotation, is what makes the fail-closed guarantee true for untyped callers.
    """
    try:
        raw_public = _require_raw_key(public_raw, field="public_raw")
        raw_message = _require_bytes(message, field="message")
    except ValidationFailure:
        return False
    signature = _parse_signature_hex(signature_hex)
    if signature is None:
        return False
    try:
        public_key = Ed25519PublicKey.from_public_bytes(raw_public)
        public_key.verify(signature, raw_message)
    except (InvalidSignature, ValueError):
        return False
    return True


def parse_public_key(hex_or_pem: str | bytes) -> bytes:
    """Parse a raw hex or PEM Ed25519 public key and return its 32 raw bytes.

    Raises:
        ValidationFailure: When the input is neither 64 hexadecimal characters, 32 raw bytes, nor a
            PEM-encoded Ed25519 public key.
    """
    if isinstance(hex_or_pem, (bytes, bytearray, memoryview)):
        candidate = bytes(hex_or_pem)
    elif isinstance(hex_or_pem, str):
        candidate = hex_or_pem.strip().encode("utf-8")
    else:
        raise ValidationFailure(
            "public key must be a hex string, PEM string or raw bytes",
            {"field": "public_key", "value_type": type(hex_or_pem).__name__},
        )
    if len(candidate) == PUBLIC_KEY_BYTES:
        return candidate
    text = candidate.decode("utf-8", errors="replace").strip()
    if text.startswith(_PEM_PREFIX):
        try:
            loaded = serialization.load_pem_public_key(candidate)
        except (TypeError, ValueError) as exc:
            raise ValidationFailure(
                "PEM public key could not be parsed",
                {"field": "public_key"},
            ) from exc
        if not isinstance(loaded, Ed25519PublicKey):
            raise ValidationFailure(
                "PEM public key is not an Ed25519 key",
                {"field": "public_key", "key_type": type(loaded).__name__},
            )
        return loaded.public_bytes_raw()
    if len(text) == PUBLIC_KEY_BYTES * 2 and _SHA256_HEX_RE.fullmatch(text.lower()) is not None:
        return bytes.fromhex(text)
    raise ValidationFailure(
        "public key must be 32 raw bytes, 64 hexadecimal characters or an Ed25519 PEM block",
        {"field": "public_key", "length": len(candidate)},
    )


def public_key_pem(public_raw: bytes) -> str:
    """Return the SubjectPublicKeyInfo PEM encoding of a raw Ed25519 public key.

    Raises:
        ValidationFailure: When the key is not exactly 32 raw bytes.
    """
    raw = _require_raw_key(public_raw, field="public_raw")
    public_key = Ed25519PublicKey.from_public_bytes(raw)
    encoded = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return encoded.decode("ascii")


def sign_envelope(envelope: JCLPEnvelope, private_raw: bytes) -> JCLPEnvelope:
    """Return a revalidated copy of ``envelope`` carrying a digest, signature and signer key id.

    The signature covers the raw SHA-256 digest of the RFC 8785 canonical claims. An existing
    signature is replaced; the input envelope is never mutated (it is frozen anyway).

    Raises:
        ValidationFailure: When ``envelope`` is not a :class:`JCLPEnvelope`, the private key is not
            a 32-byte raw seed, or the signed copy fails envelope validation.
    """
    if not isinstance(envelope, JCLPEnvelope):
        raise ValidationFailure(
            "sign_envelope requires a JCLPEnvelope",
            {"field": "envelope", "value_type": type(envelope).__name__},
        )
    private_key = _load_private_key(private_raw)
    digest = canonical_digest(envelope.canonical_claims())
    signature = private_key.sign(bytes.fromhex(digest)).hex()
    signer_key_id = derive_key_id(private_key.public_key().public_bytes_raw())
    payload = envelope.model_dump()
    payload["signed_digest"] = digest
    payload["signature"] = signature
    payload["signer_key_id"] = signer_key_id
    return JCLPEnvelope.model_validate(payload)


def verify_envelope(envelope: JCLPEnvelope, public_raw: bytes) -> SignatureVerification:
    """Verify an envelope's digest and Ed25519 signature against ``public_raw``.

    Verification order for the checks owned here is digest first, then signature, both over the
    recomputed canonical claims. No payload or tensor is touched.

    Args:
        envelope: The signed envelope to verify.
        public_raw: The 32 raw public key bytes of the declared signer.

    Returns:
        A :class:`SignatureVerification`; ``valid`` is true only when both checks pass.

    Raises:
        ValidationFailure: When ``envelope`` is not a :class:`JCLPEnvelope` or ``public_raw`` is not
            a valid 32-byte raw public key. Bad signatures/digests never raise.
    """
    if not isinstance(envelope, JCLPEnvelope):
        raise ValidationFailure(
            "verify_envelope requires a JCLPEnvelope",
            {"field": "envelope", "value_type": type(envelope).__name__},
        )
    raw_public = _require_raw_key(public_raw, field="public_raw")
    if not envelope.is_signed:
        return SignatureVerification(
            valid=False,
            digest_valid=False,
            signature_valid=False,
            reasons=(RejectionCode.SIGNATURE_MISSING.value,),
        )
    declared_digest = envelope.signed_digest
    declared_signature = envelope.signature
    assert declared_digest is not None
    assert declared_signature is not None
    try:
        recomputed_digest = canonical_digest(envelope.canonical_claims())
    except ValidationFailure:
        _LOGGER.warning("envelope claims are not canonically encodable")
        return SignatureVerification(
            valid=False,
            digest_valid=False,
            signature_valid=False,
            reasons=(
                RejectionCode.DIGEST_MISMATCH.value,
                RejectionCode.SIGNATURE_INVALID.value,
            ),
        )
    digest_valid = bool(
        _SHA256_HEX_RE.fullmatch(declared_digest)
        and hmac.compare_digest(recomputed_digest, declared_digest)
    )
    key_id_valid = envelope.signer_key_id is not None and hmac.compare_digest(
        envelope.signer_key_id.encode("utf-8"),
        derive_key_id(raw_public).encode("utf-8"),
    )
    signature_valid = (
        verify_bytes(
            raw_public,
            declared_signature,
            bytes.fromhex(recomputed_digest),
        )
        and key_id_valid
    )
    reasons: list[str] = []
    if not digest_valid:
        reasons.append(RejectionCode.DIGEST_MISMATCH.value)
    if not signature_valid:
        reasons.append(RejectionCode.SIGNATURE_INVALID.value)
    return SignatureVerification(
        valid=digest_valid and signature_valid,
        digest_valid=digest_valid,
        signature_valid=signature_valid,
        reasons=tuple(reasons),
    )


class InMemoryKeyRegistry:
    """Thread-safe, process-local key registry for tests and single-process runtimes."""

    __slots__ = ("_by_id", "_by_subject", "_keys", "_lock")

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._keys: dict[KeyId, bytes] = {}
        self._by_id: dict[KeyId, str] = {}
        self._by_subject: dict[str, KeyId] = {}

    def register(self, subject_id: str, public_raw: bytes) -> KeyId:
        """Register ``public_raw`` for ``subject_id``; a new key rotates the subject binding.

        Registering the same key twice is idempotent. A key already bound to another subject is a
        conflict: identity binding is exclusive, so one key cannot authenticate two subjects.

        Raises:
            ValidationFailure: When the subject or key is malformed.
            ConflictError: When the key belongs to a different subject.
        """
        subject = _require_identity(subject_id, field="subject_id")
        raw = _require_raw_key(public_raw, field="public_raw")
        key_id = derive_key_id(raw)
        with self._lock:
            owner = self._by_id.get(key_id)
            if owner is not None and owner != subject:
                raise ConflictError(
                    "public key is already bound to a different subject",
                    {"key_id": key_id, "subject_id": subject, "owner": owner},
                )
            self._keys[key_id] = raw
            self._by_id[key_id] = subject
            self._by_subject[subject] = key_id
        return key_id

    def resolve(self, key_id: KeyId) -> bytes:
        """Return the raw public key registered under ``key_id``.

        Raises:
            ValidationFailure: When ``key_id`` is not 32 lowercase hex characters.
            NotFoundError: When no key is registered.
        """
        identifier = _require_key_id(key_id)
        with self._lock:
            raw = self._keys.get(identifier)
        if raw is None:
            raise NotFoundError("public key is not registered", {"key_id": identifier})
        return raw

    def resolve_subject(self, subject_id: str) -> bytes:
        """Return the newest public key registered for ``subject_id``.

        Raises:
            ValidationFailure: When ``subject_id`` is malformed.
            NotFoundError: When the subject has no registered key.
        """
        subject = _require_identity(subject_id, field="subject_id")
        with self._lock:
            key_id = self._by_subject.get(subject)
            if key_id is None:
                raise NotFoundError("subject has no registered public key", {"subject_id": subject})
            raw = self._keys[key_id]
        return raw


class ArtifactKeyRegistry:
    """Key registry persisted in the artifact table plus append-only binding manifests.

    Args:
        artifacts: The content-addressed blob store.
        repositories: The repository container; only ``repositories.artifacts`` is used.

    The binding cache hydrates lazily on first use from the database, so a new process verifies
    historical messages without any in-process state. Bindings are content-addressed and immutable;
    rotating a subject's key appends a new binding and leaves the old one resolvable by key id.
    """

    __slots__ = (
        "_artifacts",
        "_by_key",
        "_by_subject",
        "_loaded",
        "_lock",
        "_repositories",
    )

    def __init__(self, artifacts: ArtifactStoreLike, repositories: RepositoriesLike) -> None:
        self._artifacts = artifacts
        self._repositories = repositories
        self._lock = threading.RLock()
        self._loaded = False
        self._by_key: dict[KeyId, _KeyBinding] = {}
        self._by_subject: dict[str, _KeyBinding] = {}

    def register(self, subject_id: str, public_raw: bytes) -> KeyId:
        """Store ``public_raw`` as a ``public_key`` artifact and bind it to ``subject_id``.

        Raises:
            ValidationFailure: When the subject or key is malformed.
            ConflictError: When the key is already bound to a different subject, or the artifact
                hash is registered with different metadata.
            IntegrityError: When an existing binding artifact is unreadable or malformed.
        """
        subject = _require_identity(subject_id, field="subject_id")
        raw = _require_raw_key(public_raw, field="public_raw")
        key_id = derive_key_id(raw)
        with self._lock:
            self._ensure_loaded()
            owner = self._by_key.get(key_id)
            if owner is not None and owner.subject_id != subject:
                raise ConflictError(
                    "public key is already bound to a different subject",
                    {"key_id": key_id, "subject_id": subject, "owner": owner.subject_id},
                )
            current = self._by_subject.get(subject)
            if current is not None and current.key_id == key_id:
                return key_id
            artifact_hash = sha256_bytes(raw)
            reference = self._artifacts.put_bytes(
                raw,
                kind="public_key",
                media_type=_PUBLIC_KEY_MEDIA_TYPE,
                expected_hash=artifact_hash,
            )
            self._repositories.artifacts.register(reference)
            binding_document = {
                "binding": _BINDING_VERSION,
                "subject_id": subject,
                "key_id": key_id,
                "artifact_hash": artifact_hash,
            }
            binding_reference = self._artifacts.put_bytes(
                canonical_json_bytes(binding_document),
                kind="manifest",
                media_type=_BINDING_MEDIA_TYPE,
            )
            self._repositories.artifacts.register(binding_reference)
            binding = _KeyBinding(
                subject_id=subject,
                key_id=key_id,
                artifact_hash=artifact_hash,
            )
            self._by_key[key_id] = binding
            self._by_subject[subject] = binding
            return key_id

    def resolve(self, key_id: KeyId) -> bytes:
        """Return the raw public key registered under ``key_id``.

        Raises:
            ValidationFailure: When ``key_id`` is malformed.
            NotFoundError: When no binding exists for the key id.
            IntegrityError: When the stored key bytes do not match the binding digest.
        """
        identifier = _require_key_id(key_id)
        with self._lock:
            self._ensure_loaded()
            binding = self._by_key.get(identifier)
        if binding is None:
            raise NotFoundError("public key is not registered", {"key_id": identifier})
        raw = self._artifacts.read_bytes(binding.artifact_hash, verify=True)
        if sha256_bytes(raw) != binding.artifact_hash or derive_key_id(raw) != binding.key_id:
            raise IntegrityError(
                "stored public key does not match its binding",
                {"key_id": identifier},
            )
        return raw

    def resolve_subject(self, subject_id: str) -> bytes:
        """Return the newest public key bound to ``subject_id``.

        Raises:
            ValidationFailure: When ``subject_id`` is malformed.
            NotFoundError: When the subject has no binding.
        """
        subject = _require_identity(subject_id, field="subject_id")
        with self._lock:
            self._ensure_loaded()
            binding = self._by_subject.get(subject)
        if binding is None:
            raise NotFoundError("subject has no registered public key", {"subject_id": subject})
        return self.resolve(binding.key_id)

    def _ensure_loaded(self) -> None:
        """Hydrate the binding cache from the artifact table once (caller holds the lock).

        The loaded flag is set only after a complete scan. A repository or binding-validation
        failure propagates and leaves the cache unhydrated, so a later call retries instead of
        operating on a partial view (which could let a key be rebound to a second subject).
        """
        if self._loaded:
            return
        offset = 0
        while True:
            records = self._repositories.artifacts.list(
                kind="manifest",
                limit=_ARTIFACT_SCAN_PAGE,
                offset=offset,
            )
            if not records:
                self._loaded = True
                return
            for record in records:
                if record.media_type != _BINDING_MEDIA_TYPE:
                    continue
                binding = self._read_binding(record.hash)
                self._by_key.setdefault(binding.key_id, binding)
                # The repository lists newest first; a rotated subject keeps its newest binding.
                self._by_subject.setdefault(binding.subject_id, binding)
            offset += len(records)
            if len(records) < _ARTIFACT_SCAN_PAGE:
                self._loaded = True
                return

    def _read_binding(self, artifact_hash: str) -> _KeyBinding:
        """Read and validate one binding artifact.

        Raises:
            IntegrityError: When the artifact is unreadable, not canonical JSON, or carries values
                that violate the binding contract.
        """
        try:
            raw = self._artifacts.read_bytes(artifact_hash, verify=True)
            document = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValidationFailure) as exc:
            raise IntegrityError(
                "key binding artifact is unreadable",
                {"artifact_hash": artifact_hash},
            ) from exc
        if not isinstance(document, dict) or document.get("binding") != _BINDING_VERSION:
            raise IntegrityError(
                "artifact is not a public-key binding",
                {"artifact_hash": artifact_hash},
            )
        subject = document.get("subject_id")
        key_id = document.get("key_id")
        key_hash = document.get("artifact_hash")
        if (
            not isinstance(subject, str)
            or not isinstance(key_id, str)
            or not isinstance(key_hash, str)
        ):
            raise IntegrityError(
                "key binding fields must be strings",
                {"artifact_hash": artifact_hash},
            )
        if _IDENTITY_RE.fullmatch(subject) is None:
            raise IntegrityError(
                "key binding carries a malformed subject id",
                {"artifact_hash": artifact_hash},
            )
        if _KEY_ID_RE.fullmatch(key_id) is None:
            raise IntegrityError(
                "key binding carries a malformed key id",
                {"artifact_hash": artifact_hash},
            )
        if _SHA256_HEX_RE.fullmatch(key_hash) is None:
            raise IntegrityError(
                "key binding carries a malformed artifact hash",
                {"artifact_hash": artifact_hash},
            )
        digest = sha256_bytes(raw)
        if digest != artifact_hash:
            raise IntegrityError(
                "key binding artifact digest changed under its content address",
                {"artifact_hash": artifact_hash, "observed": digest},
            )
        return _KeyBinding(subject_id=subject, key_id=key_id, artifact_hash=key_hash)


def _load_private_key(private_raw: bytes) -> Ed25519PrivateKey:
    """Return an Ed25519 private key from exactly 32 raw seed bytes.

    Raises:
        ValidationFailure: When the input is not 32 raw bytes.
    """
    raw = _require_raw_key(private_raw, field="private_raw")
    return Ed25519PrivateKey.from_private_bytes(raw)


def _require_raw_key(value: object, *, field: str) -> bytes:
    """Return exactly 32 raw key bytes.

    Raises:
        ValidationFailure: When ``value`` is not bytes-like of the required length.
    """
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise ValidationFailure(
            f"{field} must be raw bytes",
            {"field": field, "value_type": type(value).__name__},
        )
    raw = bytes(value)
    if len(raw) != PUBLIC_KEY_BYTES:
        raise ValidationFailure(
            f"{field} must be exactly {PUBLIC_KEY_BYTES} raw bytes",
            {"field": field, "length": len(raw), "expected_length": PUBLIC_KEY_BYTES},
        )
    return raw


def _require_bytes(value: object, *, field: str) -> bytes:
    """Return bytes-like ``value`` as immutable bytes.

    Raises:
        ValidationFailure: When ``value`` is not bytes-like.
    """
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise ValidationFailure(
            f"{field} must be bytes",
            {"field": field, "value_type": type(value).__name__},
        )
    return bytes(value)


def _require_identity(value: object, *, field: str) -> str:
    """Return ``value`` if it matches the JCLP identity grammar.

    Raises:
        ValidationFailure: When the value is not a lowercase JCLP identity.
    """
    if not isinstance(value, str) or _IDENTITY_RE.fullmatch(value) is None:
        raise ValidationFailure(
            f"{field} must match [a-z0-9][a-z0-9:_.-]{{0,63}}",
            {"field": field},
        )
    return value


def _require_key_id(value: object) -> KeyId:
    """Return ``value`` if it is 32 lowercase hexadecimal characters.

    Raises:
        ValidationFailure: When the value is not a canonical key id.
    """
    if not isinstance(value, str) or _KEY_ID_RE.fullmatch(value) is None:
        raise ValidationFailure(
            "key_id must be 32 lowercase hexadecimal characters",
            {"field": "key_id"},
        )
    return value
