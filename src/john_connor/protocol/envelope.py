"""JCLP v1 envelope: the signed value object that carries a latent payload reference.

The envelope is pure data. It names the sender and recipient identities and model ids, describes
the tensor schema and the payload digest, declares an authorization scope, and carries an optional
Ed25519 signature. It holds no payload bytes: the payload lives in the content-addressed artifact
store and is referenced by ``payload_hash``. Verification order (structure, freshness, integrity,
signature) is enforced by the defense layer, never by this object.

Canonical claims
----------------
:meth:`JCLPEnvelope.canonical_claims` returns exactly the fields that are signed, with digests
turned into lowercase strings, uuid values into canonical strings and instants into fixed-width UTC
strings. ``signed_digest`` and ``signature`` are deliberately excluded, because a signature cannot
cover itself; the digest is computed over the canonical encoding of these claims (RFC 8785-style,
sorted keys, no floats).

Freshness
---------
``expires_at`` must be strictly after ``timestamp`` and the TTL is bounded by
:data:`MAX_ENVELOPE_TTL_SECONDS`. That bound is the envelope's hard schema ceiling; the defense
layer applies the stricter operator configuration (default 900 s per SPEC section 3.7) during
freshness verification.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from john_connor.core.errors import ValidationFailure
from john_connor.core.hashing import canonical_json_bytes
from john_connor.models.entities import (
    require_sha256_hex,
    require_slug,
    require_utc_datetime,
)

__all__ = [
    "MAX_ENVELOPE_BYTES",
    "MAX_ENVELOPE_TENSOR_ELEMENTS",
    "MAX_ENVELOPE_TTL_SECONDS",
    "MAX_METADATA_ENTRIES",
    "MAX_PROVENANCE_CHAIN_LENGTH",
    "PROTOCOL_VERSION",
    "AuthorizationScope",
    "JCLPEnvelope",
    "TensorSchema",
]

#: The only protocol version this runtime implements (REQ-27, AC-24).
PROTOCOL_VERSION: Final[int] = 1

#: Hard schema ceiling on an envelope's lifetime, in seconds.
MAX_ENVELOPE_TTL_SECONDS: Final[int] = 900

#: The shortest envelope lifetime that is still meaningful, in seconds.
MIN_ENVELOPE_TTL_SECONDS: Final[int] = 1

#: SPEC section 6.5: elements per payload tensor.
MAX_ENVELOPE_TENSOR_ELEMENTS: Final[int] = 2_000_000

#: SPEC section 6.5: a serialised JCLP envelope may not exceed 256 KiB.
MAX_ENVELOPE_BYTES: Final[int] = 256 * 1024

MAX_PROVENANCE_CHAIN_LENGTH: Final[int] = 32
MAX_METADATA_ENTRIES: Final[int] = 32
MAX_METADATA_KEY_LENGTH: Final[int] = 64
MAX_METADATA_VALUE_LENGTH: Final[int] = 512
MIN_CAPABILITIES: Final[int] = 1
MAX_CAPABILITIES: Final[int] = 32
MAX_MAX_USES: Final[int] = 1_000_000

_NONCE_HEX_LENGTH: Final[int] = 32
_SIGNATURE_HEX_LENGTH: Final[int] = 128
_SIGNATURE_HEX_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{128}")
_IDENTITY_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9:_.-]{0,63}")
_CAPABILITY_RE: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_.:-]{0,63}")
_METADATA_KEY_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_PRINTABLE_MIN_CODE_POINT: Final[int] = 32


class _EnvelopeModel(BaseModel):
    """Frozen, closed-schema base for protocol value objects."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=False,
    )


class TensorSchema(_EnvelopeModel):
    """Declared shape, dtype and byte encoding of the referenced payload tensor."""

    dtype: Literal["float32", "float16", "bfloat16", "int8", "uint8"]
    shape: tuple[int, ...] = Field(min_length=1, max_length=4)
    encoding: Literal["safetensors", "raw_le"]

    @field_validator("shape")
    @classmethod
    def _check_shape(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        elements = 1
        for dimension in value:
            if dimension <= 0:
                raise ValidationFailure(
                    "every shape dimension must be positive",
                    {"field": "tensor_schema.shape", "shape": list(value)},
                )
            elements *= dimension
        if elements > MAX_ENVELOPE_TENSOR_ELEMENTS:
            raise ValidationFailure(
                "declared payload shape exceeds the element bound",
                {
                    "field": "tensor_schema.shape",
                    "shape": list(value),
                    "elements": elements,
                    "max_elements": MAX_ENVELOPE_TENSOR_ELEMENTS,
                },
            )
        return value


class AuthorizationScope(_EnvelopeModel):
    """The capabilities a sender claims for this message.

    A scope is a *claim*, not a grant. The policy engine decides whether the claimed capabilities
    are sufficient and permitted; nothing inside the envelope can widen its own authority.
    """

    capabilities: tuple[str, ...] = Field(
        min_length=MIN_CAPABILITIES,
        max_length=MAX_CAPABILITIES,
    )
    max_uses: int = Field(ge=1, le=MAX_MAX_USES)
    issued_by: str

    @field_validator("capabilities")
    @classmethod
    def _check_capabilities(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        for capability in value:
            if _CAPABILITY_RE.fullmatch(capability) is None:
                raise ValidationFailure(
                    "capability must match [a-z][a-z0-9_.:-]{0,63}",
                    {"field": "authorization_scope.capabilities", "capability": capability},
                )
            if capability in seen:
                raise ValidationFailure(
                    "capabilities must be unique",
                    {"field": "authorization_scope.capabilities", "capability": capability},
                )
            seen.add(capability)
        return value

    @field_validator("issued_by")
    @classmethod
    def _check_issued_by(cls, value: str) -> str:
        return _require_identity(value, field="authorization_scope.issued_by")


class JCLPEnvelope(_EnvelopeModel):
    """Immutable JCLP protocol-version-1 envelope."""

    protocol_version: Literal[1] = 1
    message_id: uuid.UUID
    sender_identity: str
    recipient_identity: str
    sender_model_id: uuid.UUID
    recipient_model_id: uuid.UUID
    adapter_id: uuid.UUID | None = None
    representation_type: Literal["embedding", "hidden_state", "pooled", "projected"]
    tensor_schema: TensorSchema
    semantic_task: str
    context_id: uuid.UUID | None = None
    timestamp: datetime
    expires_at: datetime
    nonce: str
    payload_hash: str
    signed_digest: str | None = None
    signature: str | None = None
    signer_key_id: str | None = None
    authorization_scope: AuthorizationScope
    provenance_chain: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=MAX_PROVENANCE_CHAIN_LENGTH,
    )
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("sender_identity")
    @classmethod
    def _check_sender_identity(cls, value: str) -> str:
        return _require_identity(value, field="sender_identity")

    @field_validator("recipient_identity")
    @classmethod
    def _check_recipient_identity(cls, value: str) -> str:
        return _require_identity(value, field="recipient_identity")

    @field_validator("semantic_task")
    @classmethod
    def _check_semantic_task(cls, value: str) -> str:
        return require_slug(value, field="semantic_task")

    @field_validator("nonce")
    @classmethod
    def _check_nonce(cls, value: str) -> str:
        if len(value) != _NONCE_HEX_LENGTH or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValidationFailure(
                "nonce must be 32 lowercase hexadecimal characters (128 bits)",
                {"field": "nonce"},
            )
        return value

    @field_validator("payload_hash")
    @classmethod
    def _check_payload_hash(cls, value: str) -> str:
        return require_sha256_hex(value, field="payload_hash")

    @field_validator("signed_digest")
    @classmethod
    def _check_signed_digest(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_sha256_hex(value, field="signed_digest")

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

    @field_validator("signer_key_id")
    @classmethod
    def _check_signer_key_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_identity(value, field="signer_key_id")

    @field_validator("timestamp")
    @classmethod
    def _check_timestamp(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="timestamp")

    @field_validator("expires_at")
    @classmethod
    def _check_expires_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="expires_at")

    @field_validator("provenance_chain")
    @classmethod
    def _check_provenance_chain(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for digest in value:
            require_sha256_hex(digest, field="provenance_chain")
        if len(set(value)) != len(value):
            raise ValidationFailure(
                "provenance_chain entries must be unique",
                {"field": "provenance_chain"},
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
                    {"field": "metadata", "key": key},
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
    def _check_window_signature_and_size(self) -> Self:
        lifetime = self.expires_at - self.timestamp
        lifetime_seconds = lifetime.total_seconds()
        if lifetime <= timedelta(0):
            raise ValidationFailure(
                "expires_at must be strictly after timestamp",
                {
                    "field": "expires_at",
                    "timestamp": self.timestamp.isoformat(),
                    "expires_at": self.expires_at.isoformat(),
                },
            )
        if lifetime_seconds < MIN_ENVELOPE_TTL_SECONDS:
            raise ValidationFailure(
                "envelope lifetime must be at least one second",
                {"field": "expires_at", "lifetime_seconds": lifetime_seconds},
            )
        if lifetime_seconds > MAX_ENVELOPE_TTL_SECONDS:
            raise ValidationFailure(
                f"envelope lifetime cannot exceed {MAX_ENVELOPE_TTL_SECONDS} seconds",
                {"field": "expires_at", "lifetime_seconds": lifetime_seconds},
            )
        if self.signature is not None and (
            self.signed_digest is None or self.signer_key_id is None
        ):
            raise ValidationFailure(
                "a signed envelope requires signed_digest and signer_key_id",
                {
                    "field": "signature",
                    "has_signed_digest": self.signed_digest is not None,
                    "has_signer_key_id": self.signer_key_id is not None,
                },
            )
        encoded = canonical_json_bytes(self.canonical_claims())
        if len(encoded) > MAX_ENVELOPE_BYTES:
            raise ValidationFailure(
                f"canonical envelope exceeds the {MAX_ENVELOPE_BYTES}-byte limit",
                {"field": "envelope", "canonical_bytes": len(encoded)},
            )
        return self

    @property
    def ttl_seconds(self) -> int:
        """Return the declared lifetime in whole seconds."""
        return int((self.expires_at - self.timestamp).total_seconds())

    @property
    def issued_at(self) -> datetime:
        """Return the issue instant (wire name used by ``jclp_messages.issued_at``)."""
        return self.timestamp

    @property
    def sender_id(self) -> str:
        """Return the sender identity (database column name ``sender_id``)."""
        return self.sender_identity

    @property
    def recipient_id(self) -> str:
        """Return the recipient identity (database column name ``recipient_id``)."""
        return self.recipient_identity

    @property
    def payload_dtype(self) -> str:
        """Return the payload dtype (database column name ``payload_dtype``)."""
        return self.tensor_schema.dtype

    @property
    def payload_shape(self) -> tuple[int, ...]:
        """Return the payload shape (database column name ``payload_shape``)."""
        return self.tensor_schema.shape

    @property
    def is_signed(self) -> bool:
        """Return whether the envelope carries a signature, digest and signer key id."""
        return (
            self.signature is not None
            and self.signed_digest is not None
            and self.signer_key_id is not None
        )

    def is_expired(self, now: datetime) -> bool:
        """Return whether ``now`` is at or past ``expires_at``.

        Raises:
            ValidationFailure: When ``now`` is naive or not expressed in UTC.
        """
        instant = require_utc_datetime(now, field="now")
        return instant >= self.expires_at

    def canonical_claims(self) -> dict[str, Any]:
        """Return the exact, float-free field set that a signature covers.

        ``signed_digest`` and ``signature`` are excluded: they are the signature envelope, not
        signed content. The result contains only ``str``, ``int``, ``bool``, ``None``, ``list`` and
        ``dict`` values, so it can be encoded by
        :func:`john_connor.core.hashing.canonical_json_bytes` without loss.
        """
        return {
            "protocol_version": int(self.protocol_version),
            "message_id": str(self.message_id),
            "sender_identity": self.sender_identity,
            "recipient_identity": self.recipient_identity,
            "sender_model_id": str(self.sender_model_id),
            "recipient_model_id": str(self.recipient_model_id),
            "adapter_id": None if self.adapter_id is None else str(self.adapter_id),
            "representation_type": self.representation_type,
            "tensor_schema": {
                "dtype": self.tensor_schema.dtype,
                "shape": [int(dimension) for dimension in self.tensor_schema.shape],
                "encoding": self.tensor_schema.encoding,
            },
            "semantic_task": self.semantic_task,
            "context_id": None if self.context_id is None else str(self.context_id),
            "timestamp": _canonical_instant(self.timestamp),
            "expires_at": _canonical_instant(self.expires_at),
            "nonce": self.nonce,
            "payload_hash": self.payload_hash,
            "authorization_scope": {
                "capabilities": list(self.authorization_scope.capabilities),
                "max_uses": int(self.authorization_scope.max_uses),
                "issued_by": self.authorization_scope.issued_by,
            },
            "provenance_chain": list(self.provenance_chain),
            "metadata": dict(sorted(self.metadata.items())),
        }


def _require_identity(value: str, *, field: str) -> str:
    """Return ``value`` if it matches the JCLP identity grammar.

    Raises:
        ValidationFailure: When the value is not a lowercase JCLP identity.
    """
    if _IDENTITY_RE.fullmatch(value) is None:
        raise ValidationFailure(
            f"{field} must match [a-z0-9][a-z0-9:_.-]{{0,63}}",
            {"field": field, "value": value[:128]},
        )
    return value


def _canonical_instant(value: datetime) -> str:
    """Return a fixed-width UTC instant string used in canonical claims."""
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
