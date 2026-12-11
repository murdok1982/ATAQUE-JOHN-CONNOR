"""Protocol wire schemas: envelope submission, message projections and audit evidence.

Every schema is closed (``extra="forbid"``): an unknown field is a 422 and the generated OpenAPI
document describes the complete contract. ``EnvelopeSubmit.envelope`` is the domain
:class:`~john_connor.protocol.envelope.JCLPEnvelope`, so the wire boundary applies the same strict
validation (version, digest grammar, signature shape, bounded window and metadata) that the
transport revalidates before it accepts a message.

``payload_b64`` is bounded in bytes, not characters: the declared ceiling is the transport payload
limit (64 MiB), decoded strictly (no whitespace, no missing padding) before the service is entered.
The request body size limit is therefore a property of this schema rather than of a middleware
accident.

Response models are pure projections of persisted rows; they add no facts and invent none
(``SPEC.md REQ-40``).
"""

from __future__ import annotations

import base64
import binascii
import json
from datetime import datetime
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from john_connor.api.schemas.common import Meta
from john_connor.protocol.envelope import JCLPEnvelope
from john_connor.protocol.transport import MAX_TRANSPORT_PAYLOAD_BYTES

if TYPE_CHECKING:
    from john_connor.storage.repositories import AuditEntry, MessageRecord, SecurityEvent

__all__ = [
    "MAX_ENCODED_PAYLOAD_CHARS",
    "MESSAGE_ID_PATTERN",
    "AuditEntryResponse",
    "EnvelopeSubmit",
    "MessageAcceptedResponse",
    "MessageDetailResponse",
    "MessageListResponse",
    "MessageQuery",
    "MessageResponse",
    "ProtocolEventResponse",
]

#: Canonical lowercase hyphenated UUID form used by every message path parameter.
MESSAGE_ID_PATTERN: Final[str] = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"

#: Longest base64 text a ``payload_b64`` field may carry (padded 4-character groups).
MAX_ENCODED_PAYLOAD_CHARS: Final[int] = 4 * ((MAX_TRANSPORT_PAYLOAD_BYTES + 2) // 3)

#: Delivery states admitted by the message list filter.
type MessageStatusLiteral = Literal["QUEUED", "IN_FLIGHT", "DELIVERED", "REJECTED", "EXPIRED"]


def _closed() -> ConfigDict:
    """Return the shared read-only configuration for response value objects."""
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class EnvelopeSubmit(BaseModel):
    """Request body for ``POST /api/v1/protocol/messages``."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    envelope: JCLPEnvelope
    payload_b64: str = Field(min_length=1, max_length=MAX_ENCODED_PAYLOAD_CHARS)

    @field_validator("payload_b64")
    @classmethod
    def _check_payload(cls, value: str) -> str:
        payload = _decode_payload(value)
        if not payload:
            raise ValueError("payload_b64 must decode to a non-empty payload")
        if len(payload) > MAX_TRANSPORT_PAYLOAD_BYTES:
            raise ValueError("payload_b64 exceeds the transport payload ceiling")
        return value

    def payload_bytes(self) -> bytes:
        """Decode and return the bounded payload bytes.

        The validator already proved the encoding; decoding is repeated here so the route receives
        immutable bytes and the schema carries no hidden mutable state.

        Raises:
            ValueError: When the field is not strict base64 (defensive; unreachable after
                validation).
        """
        return _decode_payload(self.payload_b64)


def _decode_payload(value: str) -> bytes:
    """Decode ``value`` as strict base64.

    Raises:
        ValueError: When the text is not canonical padded base64.
    """
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("payload_b64 must be canonical padded base64") from exc


class MessageResponse(BaseModel):
    """Projection of one persisted ``jclp_messages`` row."""

    model_config = _closed()

    message_id: str
    protocol_version: int
    sender_id: str
    recipient_id: str
    sender_model_id: str
    recipient_model_id: str
    adapter_id: str | None = None
    payload_hash: str
    payload_shape: list[int] = Field(min_length=1)
    payload_dtype: str
    nonce: str
    issued_at: datetime
    expires_at: datetime
    signed_digest: str
    signer_key_id: str
    status: str
    rejection_code: str | None = None
    created_at: datetime

    @classmethod
    def from_record(cls, record: MessageRecord) -> MessageResponse:
        """Project a persisted message, decoding its stored shape array."""
        return cls(
            message_id=record.message_id,
            protocol_version=record.protocol_version,
            sender_id=record.sender_id,
            recipient_id=record.recipient_id,
            sender_model_id=record.sender_model_id,
            recipient_model_id=record.recipient_model_id,
            adapter_id=record.adapter_id,
            payload_hash=record.payload_hash,
            payload_shape=_decode_shape(record.payload_shape),
            payload_dtype=record.payload_dtype,
            nonce=record.nonce,
            issued_at=record.issued_at,
            expires_at=record.expires_at,
            signed_digest=record.signed_digest,
            signer_key_id=record.signer_key_id,
            status=record.status.value,
            rejection_code=record.rejection_code,
            created_at=record.created_at,
        )


def _decode_shape(value: str) -> list[int]:
    """Decode the deterministic JSON shape array stored by the repository.

    Raises:
        ValueError: When the stored value is not a JSON integer array.
    """
    try:
        decoded: object = json.loads(value)
    except ValueError as exc:
        raise ValueError("stored payload shape is not valid JSON") from exc
    if not isinstance(decoded, list) or not decoded:
        raise ValueError("stored payload shape is not a non-empty array")
    shape: list[int] = []
    for dimension in decoded:
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise ValueError("stored payload shape must contain integers")
        shape.append(dimension)
    return shape


class MessageQuery(BaseModel):
    """Validated query parameters of ``GET /api/v1/protocol/messages``."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)
    status: MessageStatusLiteral | None = None


class MessageListResponse(BaseModel):
    """One page of persisted messages plus its pagination metadata."""

    model_config = _closed()

    data: list[MessageResponse]
    meta: Meta


class MessageAcceptedResponse(BaseModel):
    """The ``202 Accepted`` body of a delivered message."""

    model_config = _closed()

    message_id: str
    status: Literal["DELIVERED"]


class ProtocolEventResponse(BaseModel):
    """A security event linked to a message row."""

    model_config = _closed()

    id: str
    occurred_at: datetime
    severity: str
    category: str
    source: str
    message_id: str | None = None
    request_id: str
    detail_json: str

    @classmethod
    def from_event(cls, event: SecurityEvent) -> ProtocolEventResponse:
        """Project a persisted security event."""
        return cls(
            id=event.id,
            occurred_at=event.occurred_at,
            severity=event.severity.value,
            category=event.category,
            source=event.source.value,
            message_id=event.message_id,
            request_id=event.request_id,
            detail_json=event.detail_json,
        )


class AuditEntryResponse(BaseModel):
    """A linked entry of the append-only audit chain."""

    model_config = _closed()

    seq: int
    occurred_at: datetime
    actor: str
    action: str
    subject: str
    payload_hash: str
    prev_entry_hash: str
    entry_hash: str

    @classmethod
    def from_entry(cls, entry: AuditEntry) -> AuditEntryResponse:
        """Project a persisted audit entry."""
        return cls(
            seq=entry.seq,
            occurred_at=entry.occurred_at,
            actor=entry.actor,
            action=entry.action,
            subject=entry.subject,
            payload_hash=entry.payload_hash,
            prev_entry_hash=entry.prev_entry_hash,
            entry_hash=entry.entry_hash,
        )


class MessageDetailResponse(BaseModel):
    """One message with its linked security events and audit entries."""

    model_config = _closed()

    message: MessageResponse
    events: list[ProtocolEventResponse]
    audit: list[AuditEntryResponse]
