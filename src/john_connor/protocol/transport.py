"""Inbound/outbound JCLP transport for the local, offline runtime.

The transport is deliberately **local**: :class:`LocalTransport` never opens a socket, never
resolves a hostname and never downloads anything. ``send`` persists a signed envelope, its
content-addressed payload and the delivery state; ``receive`` reads the payload back only after the
stored artifact digest has been re-verified. Inbound "delivery" is therefore a database state
transition (``QUEUED -> IN_FLIGHT -> DELIVERED``), not a network operation, which is exactly the
offline invariant of the programme.

Ordering is the security property
---------------------------------
``send`` performs every verification **before** it accepts a message, in the order fixed by
``ARCHITECTURE.md §2.4`` for the claims a sender-side transport can check:

1. **structure** - the value is a :class:`~john_connor.protocol.envelope.JCLPEnvelope` and carries a
   digest, signature and signer key id;
2. **freshness** - protocol version, bounded lifetime, expiry and clock skew
   (:class:`~john_connor.protocol.nonce.FreshnessPolicy`), no payload touched;
3. **integrity** - ``sha256(payload)`` equals ``envelope.payload_hash``;
4. **signature** - Ed25519 over the recomputed canonical claims, and the signer key id matches the
   local signing key;
5. **replay** - the nonce is reserved (:class:`~john_connor.protocol.nonce.NonceCache`) before any
   row is written.

Only then is a message row inserted. A rejected envelope that is structurally persistable leaves
exactly one ``REJECTED`` row (with its stable rejection code) plus one ``MESSAGE_DECIDED`` audit
entry, so a refusal is evidence rather than a log line. An unsigned envelope, or one declaring a
protocol version the schema cannot store, leaves **no** message row: the eleven-table schema
(``ARCHITECTURE.md §3``) forbids persisting it, so no fabricated evidence is invented. A nonce
replay leaves the original row untouched (the ``UNIQUE(nonce)`` constraint is the authority).

Layering
--------
The constructor accepts *structural* protocols for the repository container and the artifact store
(defined below) instead of importing the storage package, mirroring the pattern already used by
:mod:`john_connor.protocol.signing`. The protocol package therefore keeps its documented dependency
direction while the composition root injects the concrete objects.
"""

from __future__ import annotations

import hmac
import logging
import re
import uuid
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, ClassVar, Final, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
import safetensors.numpy as safetensors_numpy
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from john_connor.core.clock import Clock
from john_connor.core.errors import (
    ConflictError,
    IntegrityError,
    JCError,
    NotFoundError,
    ResourceLimitError,
    SecurityViolation,
    ValidationFailure,
)
from john_connor.core.hashing import sha256_bytes
from john_connor.core.ids import uuid7
from john_connor.models.entities import (
    require_canonical_uuid,
    require_sha256_hex,
    require_slug,
    require_utc_datetime,
)
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.envelope import (
    MAX_ENVELOPE_TENSOR_ELEMENTS,
    MAX_ENVELOPE_TTL_SECONDS,
    PROTOCOL_VERSION,
    AuthorizationScope,
    JCLPEnvelope,
    TensorSchema,
)
from john_connor.protocol.nonce import (
    FreshnessPolicy,
    FreshnessViolation,
    MessageNonceSource,
    NonceCache,
    ReplayDetected,
    new_nonce,
)
from john_connor.protocol.signing import (
    PUBLIC_KEY_BYTES,
    derive_key_id,
    sign_envelope,
    verify_envelope,
)

__all__ = [
    "ACTION_MESSAGE_DECIDED",
    "ACTOR_TRANSPORT",
    "MAX_TRANSPORT_PAYLOAD_BYTES",
    "PAYLOAD_MEDIA_TYPE",
    "DigestMismatchError",
    "EnvelopeShapeError",
    "LocalTransport",
    "MessageNotDeliveredError",
    "PayloadTooLargeError",
    "ProtocolTransport",
    "SignatureInvalidError",
    "SignatureMissingError",
    "SigningKey",
    "TransportReceipt",
]

_LOGGER = logging.getLogger(__name__)

#: Hard ceiling on a transport payload (64 MiB). A transport may be configured lower, never higher.
MAX_TRANSPORT_PAYLOAD_BYTES: Final[int] = 64 * 1024 * 1024

#: Media type recorded for a safetensors payload artifact.
PAYLOAD_MEDIA_TYPE: Final[str] = "application/x-safetensors"

#: The single tensor name a prepared payload stores.
_PAYLOAD_TENSOR_NAME: Final[str] = "values"

#: Audit trail vocabulary for an accepted or rejected message decision.
ACTOR_TRANSPORT: Final[str] = "system:transport"
ACTION_MESSAGE_DECIDED: Final[str] = "MESSAGE_DECIDED"

#: Default lifetime used by :meth:`LocalTransport.prepare` when the caller does not specify one.
_DEFAULT_TTL_SECONDS: Final[int] = 300

#: The only accepted status a receipt may report.
_DELIVERED: Final[str] = "DELIVERED"

#: Highest admissible rank of a representation payload tensor.
_MAX_REPRESENTATION_RANK: Final[int] = 4

_KEY_ID_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{32}")

# --------------------------------------------------------------------------------------------------
# Protocol errors (stable codes; rejection codes feed ``jclp_messages.rejection_code``)
# --------------------------------------------------------------------------------------------------


class EnvelopeShapeError(ValidationFailure):
    """The submitted value is not a JCLP envelope."""

    code = "jc.protocol.envelope_invalid"
    http_status = 422
    title = "Invalid Envelope"
    rejection_code: ClassVar[RejectionCode] = RejectionCode.SCHEMA_INVALID


class PayloadTooLargeError(ResourceLimitError):
    """The serialized payload exceeds the configured transport ceiling."""

    code = "jc.protocol.payload_too_large"
    http_status = 413
    title = "Payload Too Large"
    rejection_code: ClassVar[RejectionCode] = RejectionCode.SIZE_LIMIT


class SignatureMissingError(SecurityViolation):
    """The envelope carries no digest/signature and cannot be accepted."""

    code = "jc.protocol.signature_missing"
    http_status = 401
    title = "Signature Missing"
    rejection_code: ClassVar[RejectionCode] = RejectionCode.SIGNATURE_MISSING


class SignatureInvalidError(SecurityViolation):
    """The Ed25519 signature does not cover the presented canonical claims."""

    code = "jc.protocol.signature_invalid"
    http_status = 403
    title = "Signature Invalid"
    rejection_code: ClassVar[RejectionCode] = RejectionCode.SIGNATURE_INVALID

    def __init__(self, message: str, details: dict[str, object] | None = None) -> None:
        super().__init__(message, details, severity="HIGH")


class DigestMismatchError(IntegrityError):
    """The payload or the canonical claims do not hash to the declared digest."""

    code = "jc.protocol.digest_mismatch"
    http_status = 422
    title = "Digest Mismatch"
    rejection_code: ClassVar[RejectionCode] = RejectionCode.DIGEST_MISMATCH


class MessageNotDeliveredError(ConflictError):
    """The message exists but has not reached ``DELIVERED``; no payload is exposed."""

    code = "jc.protocol.message_not_delivered"
    http_status = 409
    title = "Message Not Delivered"
    rejection_code: ClassVar[RejectionCode] = RejectionCode.SCHEMA_INVALID


# --------------------------------------------------------------------------------------------------
# Signing key value object
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SigningKey:
    """A complete Ed25519 key pair with the key id derived from the public half.

    Attributes:
        key_id: First 32 lowercase hex characters of ``sha256(public_raw)``.
        private_raw: Exactly 32 raw seed bytes. Never logged or serialized by this module.
        public_raw: Exactly 32 raw public key bytes.

    Raises:
        ValidationFailure: When a length, the key-id grammar or the derived id is wrong.
    """

    key_id: str
    private_raw: bytes
    public_raw: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.key_id, str) or _KEY_ID_RE.fullmatch(self.key_id) is None:
            raise ValidationFailure(
                "key_id must be 32 lowercase hexadecimal characters",
                {"field": "key_id"},
            )
        private = _require_raw_key(self.private_raw, field="private_raw")
        public = _require_raw_key(self.public_raw, field="public_raw")
        derived = derive_key_id(public)
        if not hmac.compare_digest(derived, self.key_id):
            raise ValidationFailure(
                "key_id does not match sha256(public_raw)",
                {"field": "key_id", "expected": derived},
            )
        object.__setattr__(self, "private_raw", private)
        object.__setattr__(self, "public_raw", public)

    @classmethod
    def from_private_bytes(cls, private_raw: bytes) -> SigningKey:
        """Derive the public half and key id from ``private_raw``.

        Raises:
            ValidationFailure: When ``private_raw`` is not exactly 32 raw bytes.
        """
        raw = _require_raw_key(private_raw, field="private_raw")
        private_key = Ed25519PrivateKey.from_private_bytes(raw)
        public_raw = private_key.public_key().public_bytes_raw()
        return cls(
            key_id=derive_key_id(public_raw),
            private_raw=raw,
            public_raw=public_raw,
        )


# --------------------------------------------------------------------------------------------------
# Receipt and abstract transport
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TransportReceipt:
    """The result of a successful :meth:`LocalTransport.send`.

    Attributes:
        message_id: Canonical UUID string of the persisted envelope.
        status: Always ``DELIVERED`` for a receipt; a rejection raises instead.
        payload_hash: SHA-256 of the persisted payload artifact.
        delivered_at: UTC instant at which the transition completed.
    """

    message_id: str
    status: str
    payload_hash: str
    delivered_at: datetime

    def __post_init__(self) -> None:
        canonical = require_canonical_uuid(self.message_id, field="message_id")
        if self.status != _DELIVERED:
            raise ValidationFailure(
                "a transport receipt can only report a delivered message",
                {"field": "status", "status": self.status},
            )
        digest = require_sha256_hex(self.payload_hash, field="payload_hash")
        instant = require_utc_datetime(self.delivered_at, field="delivered_at")
        object.__setattr__(self, "message_id", canonical)
        object.__setattr__(self, "payload_hash", digest)
        object.__setattr__(self, "delivered_at", instant)


@runtime_checkable
class ProtocolTransport(Protocol):
    """The outbound/inbound JCLP transport contract.

    ``send`` accepts a signed envelope plus the exact payload it references and returns a receipt
    only after the message reaches ``DELIVERED``. ``receive`` returns the stored payload bytes only
    for a delivered message whose artifact digest still matches. Implementations are local and
    offline: neither method performs I/O outside the injected stores.
    """

    def send(self, envelope: JCLPEnvelope, payload: bytes) -> TransportReceipt:
        """Verify, reserve and persist one message; raise a typed rejection on failure."""
        ...

    def receive(self, message_id: str) -> bytes:
        """Return the verified payload of a delivered message."""
        ...


# --------------------------------------------------------------------------------------------------
# Structural seams for the repositories and the artifact store
# --------------------------------------------------------------------------------------------------


class _MessageRowLike(Protocol):
    """The persisted-message fields the transport reads back."""

    @property
    def id(self) -> str:
        """Internal row id (``jclp_messages.id``)."""
        ...

    @property
    def message_id(self) -> str:
        """Envelope id (``jclp_messages.message_id``)."""
        ...

    @property
    def status(self) -> str:
        """Delivery status value."""
        ...

    @property
    def payload_hash(self) -> str:
        """SHA-256 of the referenced payload artifact."""
        ...


class _MessagesRepositoryLike(MessageNonceSource, Protocol):
    """The message repository surface used by the transport."""

    def add(
        self,
        envelope: JCLPEnvelope,
        status: str = "QUEUED",
    ) -> _MessageRowLike:
        """Persist a signed envelope in ``QUEUED`` state."""
        ...

    def set_status(
        self,
        message_id: str,
        status: str,
        rejection_code: str | None = None,
    ) -> _MessageRowLike:
        """Apply one legal status transition."""
        ...

    def get_by_message_id(self, message_id: str) -> _MessageRowLike:
        """Return one message by its envelope id."""
        ...


class _ModelFingerprintLike(Protocol):
    """The digest the envelope binds into its metadata."""

    @property
    def weights_digest(self) -> str:
        """SHA-256 of the checkpoint weights."""
        ...


class _ModelRecordLike(Protocol):
    """The registry fields :meth:`LocalTransport.prepare` needs."""

    @property
    def id(self) -> str:
        """Canonical model UUID."""
        ...

    @property
    def name(self) -> str:
        """Registry slug used as the JCLP identity."""
        ...

    @property
    def fingerprint(self) -> _ModelFingerprintLike:
        """Measured fingerprint of the checkpoint."""
        ...


class _ModelsRepositoryLike(Protocol):
    """The model repository surface used by the transport."""

    def get(self, model_id: str) -> _ModelRecordLike:
        """Return one registered model."""
        ...


class _ArtifactRefLike(Protocol):
    """The content identity of a stored blob."""

    @property
    def hash(self) -> str:
        """Lowercase SHA-256 digest of the stored bytes."""
        ...


class _ArtifactsRepositoryLike(Protocol):
    """The artifact registry surface used by the transport."""

    def get(self, artifact_hash: str) -> object:
        """Return one registered artifact row."""
        ...

    def register(
        self,
        reference: Any,
        producer_run_id: str | None = None,
    ) -> object:
        """Register a stored artifact (idempotent on content)."""
        ...


class _AuditRepositoryLike(Protocol):
    """The append-only audit surface used by the transport."""

    def append(
        self,
        actor: str,
        action: str,
        subject: str,
        payload_hash: str,
        occurred_at: datetime,
    ) -> object:
        """Append one linked audit entry."""
        ...


class _RepositoriesLike(Protocol):
    """The repository container surface used by the transport."""

    @property
    def models(self) -> _ModelsRepositoryLike:
        """Registry records."""
        ...

    @property
    def messages(self) -> _MessagesRepositoryLike:
        """Persisted JCLP messages."""
        ...

    @property
    def artifacts(self) -> _ArtifactsRepositoryLike:
        """Content-addressed artifact registry."""
        ...

    @property
    def audit(self) -> _AuditRepositoryLike:
        """Append-only audit chain."""
        ...

    def transaction(self, *, write: bool = True) -> AbstractContextManager[Any]:
        """Open one explicit transaction; nested repository calls join it."""
        ...


class _ArtifactStoreLike(Protocol):
    """The content-addressed blob store surface used by the transport."""

    def put_bytes(
        self,
        data: bytes,
        *,
        kind: str,
        media_type: str,
        expected_hash: str | None = None,
    ) -> _ArtifactRefLike:
        """Store bytes and return their content reference."""
        ...

    def read_bytes(self, ref_or_hash: str, *, verify: bool = True) -> bytes:
        """Read a stored artifact, re-verifying its digest by default."""
        ...

    def verify(self, digest: str) -> bool:
        """Return whether the stored bytes still hash to ``digest``."""
        ...


class _AdapterBindingLike(Protocol):
    """The adapter fields the envelope binds into its signed metadata."""

    @property
    def id(self) -> str:
        """Canonical adapter UUID."""
        ...

    @property
    def manifest_hash(self) -> str:
        """SHA-256 of the signed adapter manifest."""
        ...


# --------------------------------------------------------------------------------------------------
# Internal value objects
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _AdapterBinding:
    """A validated adapter reference."""

    adapter_id: uuid.UUID
    manifest_hash: str


# --------------------------------------------------------------------------------------------------
# Local transport
# --------------------------------------------------------------------------------------------------


class LocalTransport:
    """Offline transport that persists signed envelopes and their payload artifacts.

    Args:
        repositories: Repository container; ``models``, ``messages``, ``artifacts``, ``audit`` and
            ``transaction`` are used.
        artifacts: Content-addressed blob store.
        signing_key: The local Ed25519 key used to verify the sender's signature and to sign
            envelopes built by :meth:`prepare`.
        now_clock: Injected UTC clock. Every timestamp and UUIDv7 derives from it.
        max_payload_bytes: Payload ceiling in ``[1, MAX_TRANSPORT_PAYLOAD_BYTES]``.

    Raises:
        ValidationFailure: When an argument is malformed or ``max_payload_bytes`` is out of range.
    """

    __slots__ = (
        "_artifacts",
        "_clock",
        "_freshness",
        "_max_payload_bytes",
        "_nonces",
        "_repositories",
        "_signing_key",
    )

    def __init__(
        self,
        *,
        repositories: _RepositoriesLike,
        artifacts: _ArtifactStoreLike,
        signing_key: SigningKey,
        now_clock: Clock,
        max_payload_bytes: int = MAX_TRANSPORT_PAYLOAD_BYTES,
    ) -> None:
        if not isinstance(signing_key, SigningKey):
            raise ValidationFailure(
                "signing_key must be a SigningKey",
                {"field": "signing_key", "value_type": type(signing_key).__name__},
            )
        if not isinstance(now_clock, Clock):
            raise ValidationFailure(
                "now_clock must implement the Clock protocol",
                {"field": "now_clock", "value_type": type(now_clock).__name__},
            )
        limit = _require_payload_limit(max_payload_bytes)
        self._repositories = repositories
        self._artifacts = artifacts
        self._signing_key = signing_key
        self._clock = now_clock
        self._max_payload_bytes = limit
        self._freshness = FreshnessPolicy(
            self._clock,
            max_ttl_seconds=MAX_ENVELOPE_TTL_SECONDS,
        )
        self._nonces = NonceCache(messages=repositories.messages)

    @property
    def max_payload_bytes(self) -> int:
        """Effective payload ceiling in bytes."""
        return self._max_payload_bytes

    @property
    def signing_key_id(self) -> str:
        """The local signer key id."""
        return self._signing_key.key_id

    # ------------------------------------------------------------------------------------- prepare
    def prepare(
        self,
        model_id: str,
        representation_values: npt.NDArray[np.float32],
        *,
        recipient_model_id: str,
        adapter: _AdapterBindingLike | None = None,
        semantic_task: str,
        context_id: str | uuid.UUID | None = None,
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
    ) -> JCLPEnvelope:
        """Serialize a latent payload and return its signed JCLP envelope.

        The payload is serialized to safetensors bytes in memory, hashed, bound into a v1 envelope
        together with the registry facts of both models, signed, freshness-checked, and only then
        committed to the artifact store. A failure at any earlier step therefore leaves no
        persisted artifact.

        Args:
            model_id: Canonical UUID of the sending model.
            representation_values: Finite float array with rank ``1..4`` and at most
                ``MAX_ENVELOPE_TENSOR_ELEMENTS`` elements.
            recipient_model_id: Canonical UUID of the receiving model.
            adapter: Optional adapter record whose id and manifest digest are bound.
            semantic_task: Lowercase slug naming the task the payload serves.
            context_id: Optional canonical UUID correlating related captures.
            ttl_seconds: Lifetime in ``[1, 900]`` seconds.

        Returns:
            The signed :class:`JCLPEnvelope`.

        Raises:
            ValidationFailure: Invalid values, ttl, task, context, adapter or object type.
            NotFoundError: Either model is not registered.
            PayloadTooLargeError: The serialized payload exceeds the transport ceiling.
            ResourceLimitError: The artifact store rejects the payload size.
            IntegrityError: Safetensors serialization did not produce bytes.
        """
        ttl = _require_ttl(ttl_seconds)
        task = require_slug(semantic_task, field="semantic_task")
        context = _require_context_id(context_id)
        binding = _require_adapter_binding(adapter)
        sender = self._repositories.models.get(model_id)
        recipient = self._repositories.models.get(recipient_model_id)
        payload, payload_hash, shape = self._serialize(representation_values)
        now = require_utc_datetime(self._clock.now(), field="now")
        metadata = {
            "sender_weights_digest": sender.fingerprint.weights_digest,
            "recipient_weights_digest": recipient.fingerprint.weights_digest,
        }
        if binding is not None:
            metadata["adapter_manifest_hash"] = binding.manifest_hash
        envelope = JCLPEnvelope(
            protocol_version=1,
            message_id=uuid7(self._clock),
            sender_identity=require_slug(sender.name, field="sender_identity"),
            recipient_identity=require_slug(recipient.name, field="recipient_identity"),
            sender_model_id=_require_uuid(sender.id, field="sender_model_id"),
            recipient_model_id=_require_uuid(recipient.id, field="recipient_model_id"),
            adapter_id=None if binding is None else binding.adapter_id,
            representation_type="projected" if binding is not None else "hidden_state",
            tensor_schema=TensorSchema(
                dtype="float32",
                shape=shape,
                encoding="safetensors",
            ),
            semantic_task=task,
            context_id=context,
            timestamp=now,
            expires_at=now + timedelta(seconds=ttl),
            nonce=new_nonce(),
            payload_hash=payload_hash,
            authorization_scope=AuthorizationScope(
                capabilities=("latent.deliver",),
                max_uses=1,
                issued_by=require_slug(sender.name, field="authorization_scope.issued_by"),
            ),
            provenance_chain=(),
            metadata=metadata,
        )
        signed = sign_envelope(envelope, self._signing_key.private_raw)
        self._freshness.validate_window(signed)
        reference = self._artifacts.put_bytes(
            payload,
            kind="tensor",
            media_type=PAYLOAD_MEDIA_TYPE,
            expected_hash=payload_hash,
        )
        with self._repositories.transaction():
            self._repositories.artifacts.register(reference)
        return signed

    # ---------------------------------------------------------------------------------------- send
    def send(self, envelope: JCLPEnvelope, payload: bytes) -> TransportReceipt:
        """Verify, reserve and deliver one envelope, or raise a typed rejection.

        Verification runs before any accepted-state write. A rejection that the schema can persist
        is recorded as exactly one ``REJECTED`` row plus one ``MESSAGE_DECIDED`` audit entry; an
        unsigned envelope or a non-v1 envelope cannot be stored and therefore leaves no row.

        Args:
            envelope: The signed envelope to deliver.
            payload: The exact payload bytes the envelope hashes.

        Returns:
            A :class:`TransportReceipt` with status ``DELIVERED``.

        Raises:
            EnvelopeShapeError: The value is not a JCLP envelope.
            SignatureMissingError: The envelope carries no signature.
            PayloadTooLargeError: The payload exceeds the transport ceiling.
            UnsupportedProtocolVersion: The version is not 1.
            EnvelopeExpired: ``now >= expires_at``.
            TimestampSkew: ``timestamp`` lies outside the accepted skew window.
            DigestMismatchError: Payload or canonical-claims digest mismatch.
            SignatureInvalidError: The Ed25519 signature or signer key id is invalid.
            ReplayDetected: The nonce was already consumed.
            ConflictError: The message id conflicts with a different message.
            NotFoundError: A referenced model or artifact row is missing.
        """
        if not isinstance(envelope, JCLPEnvelope):
            raise EnvelopeShapeError(
                "transport requires a JCLPEnvelope",
                {"field": "envelope", "value_type": type(envelope).__name__},
            )
        now = require_utc_datetime(self._clock.now(), field="now")
        try:
            raw = _require_payload(payload, limit=self._max_payload_bytes)
            self._verify_signed(envelope)
            self._freshness.validate_window(envelope)
            self._verify_payload_digest(envelope, raw)
            self._verify_signature(envelope)
        except JCError as exc:
            self._record_rejection(envelope, _rejection_code_for(exc), now)
            raise
        self._nonces.check_and_reserve(
            envelope.nonce,
            issued_at=envelope.timestamp,
            expires_at=envelope.expires_at,
            now=now,
        )
        self._ensure_artifact(envelope.payload_hash, raw)
        delivered_at = self._persist_delivery(envelope, now)
        return TransportReceipt(
            message_id=str(envelope.message_id),
            status=_DELIVERED,
            payload_hash=envelope.payload_hash,
            delivered_at=delivered_at,
        )

    # ------------------------------------------------------------------------------------- receive
    def receive(self, message_id: str) -> bytes:
        """Return the verified payload bytes of a delivered message.

        Args:
            message_id: Canonical UUID of the envelope.

        Returns:
            The artifact bytes after the stored digest has been re-verified.

        Raises:
            ValidationFailure: ``message_id`` is not a canonical UUID.
            NotFoundError: No such message.
            MessageNotDeliveredError: The message is not in ``DELIVERED`` state.
            DigestMismatchError: The stored bytes no longer match ``payload_hash``.
            ArtifactIntegrityError: The artifact store detected a digest mismatch.
        """
        identifier = require_canonical_uuid(message_id, field="message_id")
        record = self._repositories.messages.get_by_message_id(identifier)
        if str(record.status) != _DELIVERED:
            raise MessageNotDeliveredError(
                "payload is only readable for a delivered message",
                {"message_id": identifier, "status": str(record.status)},
            )
        raw = self._artifacts.read_bytes(record.payload_hash, verify=True)
        if not hmac.compare_digest(sha256_bytes(raw), record.payload_hash):
            raise DigestMismatchError(
                "stored payload no longer matches its envelope digest",
                {"message_id": identifier, "payload_hash": record.payload_hash},
            )
        return raw

    # ----------------------------------------------------------------------------------- internals
    def _serialize(
        self,
        representation_values: npt.NDArray[np.float32],
    ) -> tuple[bytes, str, tuple[int, ...]]:
        """Serialize finite float32 values to safetensors bytes and hash them."""
        array = _require_representation_values(representation_values)
        payload = safetensors_numpy.save({_PAYLOAD_TENSOR_NAME: array})
        if not isinstance(payload, bytes):
            raise IntegrityError(
                "safetensors serializer did not return bytes",
                {"value_type": type(payload).__name__},
            )
        if len(payload) > self._max_payload_bytes:
            raise PayloadTooLargeError(
                "serialized payload exceeds the transport ceiling",
                {
                    "payload_bytes": len(payload),
                    "max_payload_bytes": self._max_payload_bytes,
                },
            )
        shape = tuple(int(dimension) for dimension in array.shape)
        return payload, sha256_bytes(payload), shape

    def _verify_signed(self, envelope: JCLPEnvelope) -> None:
        """Reject an envelope that cannot carry a verifiable signature."""
        if not envelope.is_signed:
            raise SignatureMissingError(
                "an unsigned envelope cannot be transported",
                {"message_id": str(envelope.message_id)},
            )

    def _verify_payload_digest(self, envelope: JCLPEnvelope, payload: bytes) -> None:
        """Require ``sha256(payload)`` to equal the signed payload hash."""
        observed = sha256_bytes(payload)
        if not hmac.compare_digest(observed, envelope.payload_hash):
            raise DigestMismatchError(
                "payload digest does not match the envelope",
                {
                    "message_id": str(envelope.message_id),
                    "declared_payload_hash": envelope.payload_hash,
                    "observed_payload_hash": observed,
                },
            )

    def _verify_signature(self, envelope: JCLPEnvelope) -> None:
        """Require a valid claims digest and Ed25519 signature for the local signer."""
        result = verify_envelope(envelope, self._signing_key.public_raw)
        if result.valid:
            return
        if not result.digest_valid:
            raise DigestMismatchError(
                "envelope canonical digest does not match its signed digest",
                {"message_id": str(envelope.message_id)},
            )
        raise SignatureInvalidError(
            "envelope signature is not valid for the declared signer",
            {
                "message_id": str(envelope.message_id),
                "reasons": list(result.reasons),
            },
        )

    def _ensure_artifact(self, payload_hash: str, payload: bytes) -> None:
        """Ensure a verified payload is registered and its stored bytes still match."""
        try:
            self._repositories.artifacts.get(payload_hash)
        except NotFoundError:
            reference = self._artifacts.put_bytes(
                payload,
                kind="tensor",
                media_type=PAYLOAD_MEDIA_TYPE,
                expected_hash=payload_hash,
            )
            with self._repositories.transaction():
                self._repositories.artifacts.register(reference)
            return
        if not self._artifacts.verify(payload_hash):
            raise DigestMismatchError(
                "stored artifact bytes do not match the envelope payload hash",
                {"payload_hash": payload_hash},
            )

    def _persist_delivery(self, envelope: JCLPEnvelope, now: datetime) -> datetime:
        """Insert the message, walk it to ``DELIVERED`` and append the audit entry atomically."""
        identifier = str(envelope.message_id)
        try:
            with self._repositories.transaction():
                self._repositories.messages.add(envelope, "QUEUED")
                self._repositories.messages.set_status(identifier, "IN_FLIGHT")
                self._repositories.messages.set_status(identifier, "DELIVERED")
                self._repositories.audit.append(
                    ACTOR_TRANSPORT,
                    ACTION_MESSAGE_DECIDED,
                    identifier,
                    envelope.payload_hash,
                    now,
                )
        except ConflictError as exc:
            if self._message_exists(identifier):
                raise ReplayDetected(
                    "message id or nonce was already persisted",
                    {"message_id": identifier, "nonce": envelope.nonce},
                ) from exc
            raise
        return now

    def _message_exists(self, message_id: str) -> bool:
        """Return whether a message row already carries ``message_id``."""
        try:
            self._repositories.messages.get_by_message_id(message_id)
        except NotFoundError:
            return False
        return True

    def _record_rejection(
        self,
        envelope: JCLPEnvelope,
        code: RejectionCode,
        now: datetime,
    ) -> None:
        """Persist exactly one ``REJECTED`` row and its audit entry when the schema allows it.

        An unsigned envelope, or one outside protocol version 1, is not storable: the schema
        forbids it, so no evidence row is fabricated. A failure to write the rejection evidence is
        logged and never masks the original rejection.
        """
        if not envelope.is_signed or envelope.protocol_version != PROTOCOL_VERSION:
            return
        identifier = str(envelope.message_id)
        try:
            with self._repositories.transaction():
                self._repositories.messages.add(envelope, "QUEUED")
                self._repositories.messages.set_status(identifier, "REJECTED", code.value)
                self._repositories.audit.append(
                    ACTOR_TRANSPORT,
                    ACTION_MESSAGE_DECIDED,
                    identifier,
                    envelope.payload_hash,
                    now,
                )
        except JCError as exc:
            _LOGGER.warning(
                "rejection evidence for message %s was not persisted: %s",
                identifier,
                exc,
            )


# --------------------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------------------


def _require_raw_key(value: object, *, field: str) -> bytes:
    """Return exactly 32 raw key bytes.

    Raises:
        ValidationFailure: When the value is not bytes-like of the required length.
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
            {"field": field, "length": len(raw)},
        )
    return raw


def _require_payload_limit(value: object) -> int:
    """Return a payload ceiling in ``[1, MAX_TRANSPORT_PAYLOAD_BYTES]``.

    Raises:
        ValidationFailure: When the value is not an integer in range.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            "max_payload_bytes must be an integer",
            {"field": "max_payload_bytes", "value_type": type(value).__name__},
        )
    if value < 1 or value > MAX_TRANSPORT_PAYLOAD_BYTES:
        raise ValidationFailure(
            "max_payload_bytes must be positive and may only lower the hard limit",
            {
                "field": "max_payload_bytes",
                "max_payload_bytes": value,
                "hard_limit_bytes": MAX_TRANSPORT_PAYLOAD_BYTES,
            },
        )
    return value


def _require_payload(value: object, *, limit: int) -> bytes:
    """Return payload bytes after the transport ceiling check.

    Raises:
        ValidationFailure: When the value is not bytes-like.
        PayloadTooLargeError: When the payload exceeds ``limit``.
    """
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise ValidationFailure(
            "payload must be bytes",
            {"field": "payload", "value_type": type(value).__name__},
        )
    raw = bytes(value)
    if len(raw) > limit:
        raise PayloadTooLargeError(
            "payload exceeds the transport ceiling",
            {"payload_bytes": len(raw), "max_payload_bytes": limit},
        )
    return raw


def _require_ttl(value: object) -> int:
    """Return a lifetime in ``[1, MAX_ENVELOPE_TTL_SECONDS]`` seconds.

    Raises:
        ValidationFailure: When the value is outside the schema ceiling.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            "ttl_seconds must be an integer",
            {"field": "ttl_seconds", "value_type": type(value).__name__},
        )
    if value < 1 or value > MAX_ENVELOPE_TTL_SECONDS:
        raise ValidationFailure(
            f"ttl_seconds must lie in [1, {MAX_ENVELOPE_TTL_SECONDS}]",
            {"field": "ttl_seconds", "ttl_seconds": value},
        )
    return value


def _require_context_id(value: object) -> uuid.UUID | None:
    """Return a canonical UUID parsed from ``value``, or ``None``.

    Raises:
        ValidationFailure: When the value is not ``None``, a UUID or a canonical UUID string.
    """
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        text = str(value)
    elif isinstance(value, str):
        text = value
    else:
        raise ValidationFailure(
            "context_id must be a canonical UUID or None",
            {"field": "context_id", "value_type": type(value).__name__},
        )
    return uuid.UUID(require_canonical_uuid(text, field="context_id"))


def _require_uuid(value: object, *, field: str) -> uuid.UUID:
    """Return ``value`` parsed as a canonical UUID.

    Raises:
        ValidationFailure: When the value is not a canonical UUID string.
    """
    if not isinstance(value, str):
        raise ValidationFailure(
            f"{field} must be a canonical UUID string",
            {"field": field, "value_type": type(value).__name__},
        )
    return uuid.UUID(require_canonical_uuid(value, field=field))


def _require_adapter_binding(value: _AdapterBindingLike | None) -> _AdapterBinding | None:
    """Validate an optional adapter reference.

    Raises:
        ValidationFailure: When the id is not a canonical UUID or the manifest is not a digest.
    """
    if value is None:
        return None
    adapter_id = _require_uuid(value.id, field="adapter.id")
    manifest_hash = require_sha256_hex(value.manifest_hash, field="adapter.manifest_hash")
    return _AdapterBinding(adapter_id=adapter_id, manifest_hash=manifest_hash)


def _require_representation_values(
    values: object,
) -> npt.NDArray[np.float32]:
    """Return a contiguous finite float32 array with a protocol-admissible rank and size.

    Raises:
        ValidationFailure: When the value is not an array, has an unsupported rank, is empty,
            exceeds the element ceiling, or contains a non-finite value.
    """
    if not isinstance(values, np.ndarray):
        raise ValidationFailure(
            "representation_values must be a numpy array",
            {"field": "representation_values", "value_type": type(values).__name__},
        )
    if values.ndim < 1 or values.ndim > _MAX_REPRESENTATION_RANK:
        raise ValidationFailure(
            "representation_values must have rank 1..4",
            {"field": "representation_values", "ndim": int(values.ndim)},
        )
    if values.size < 1:
        raise ValidationFailure(
            "representation_values must not be empty",
            {"field": "representation_values", "shape": [int(d) for d in values.shape]},
        )
    if values.size > MAX_ENVELOPE_TENSOR_ELEMENTS:
        raise ValidationFailure(
            "representation_values exceed the tensor element ceiling",
            {
                "field": "representation_values",
                "elements": int(values.size),
                "max_elements": MAX_ENVELOPE_TENSOR_ELEMENTS,
            },
        )
    array = np.ascontiguousarray(values, dtype=np.float32)
    non_finite = int(np.count_nonzero(~np.isfinite(array)))
    if non_finite:
        raise ValidationFailure(
            "representation_values must contain only finite numbers",
            {"field": "representation_values", "non_finite": non_finite},
        )
    return array


def _rejection_code_for(exc: JCError) -> RejectionCode:
    """Return the stable rejection code for a verification failure."""
    if isinstance(exc, FreshnessViolation):
        return exc.rejection_code
    candidate = getattr(exc, "rejection_code", None)
    if isinstance(candidate, RejectionCode):
        return candidate
    return RejectionCode.SCHEMA_INVALID
