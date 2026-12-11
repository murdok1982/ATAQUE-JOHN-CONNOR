"""Protocol endpoints: submit a signed message, list messages, read one with its evidence.

Handlers are thin projections (``SPEC.md REQ-40``): the request is validated by a closed Pydantic
schema, the work is delegated to :class:`~john_connor.protocol.transport.LocalTransport` or to the
typed repositories, and the response is a schema projection. No SQL, no filesystem access and no
cryptography is executed here.

Capabilities are declared per route: submission requires ``operator`` and every read requires
``auditor``. The role gate runs before the handler and before any domain call.

Transport resolution
--------------------
:func:`get_protocol_transport` is the single dependency seam, so a test may override it with a
pre-built transport (exactly like the latent service seam). Otherwise the production transport is
composed from the container's repositories, artifact store and clock, and the newest Ed25519 key in
the configured key directory is loaded. No key is generated implicitly: an instrument with no key
fails closed with a configuration error instead of inventing secret material.

Read projections
----------------
The detail endpoint returns the persisted message with the security events linked to its internal
row id and the audit entries whose subject is its envelope id. The repositories expose neither join
in v1, so both are read from a bounded page (500 events / 1000 audit entries) and filtered here; the
M8 API task replaces this with filtered queries when the forensics surface lands.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, status

from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.common import ErrorEnvelope, Meta
from john_connor.api.schemas.protocol import (
    MESSAGE_ID_PATTERN,
    AuditEntryResponse,
    EnvelopeSubmit,
    MessageAcceptedResponse,
    MessageDetailResponse,
    MessageListResponse,
    MessageQuery,
    MessageResponse,
    ProtocolEventResponse,
)
from john_connor.bootstrap import ServiceContainer
from john_connor.config.settings import JCSettings
from john_connor.core.errors import ConfigurationError
from john_connor.protocol.transport import (
    ACTION_MESSAGE_DECIDED,
    MAX_TRANSPORT_PAYLOAD_BYTES,
    LocalTransport,
    SigningKey,
)
from john_connor.provenance.keys import KeyManager

__all__ = ["get_protocol_transport", "router"]

router = APIRouter(tags=["protocol"])

#: Bounded page used to find linked evidence without a dedicated query.
_EVENT_SCAN_LIMIT = 500
_AUDIT_SCAN_LIMIT = 1000

_FORBIDDEN_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The resolved capability label cannot perform this operation.",
}
_NOT_FOUND_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "No such message.",
}
_CONFLICT_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The envelope conflicts with persisted state (replay, expiry or status).",
}
_UNPROCESSABLE_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "Invalid envelope, payload encoding, digest or signature.",
}


def _signing_key(settings: JCSettings, container: ServiceContainer) -> SigningKey:
    """Load the newest configured Ed25519 key.

    Raises:
        ConfigurationError: When the key directory holds no key pair.
    """
    manager = KeyManager(settings.resolved_key_dir, container.clock)
    entries = manager.list()
    if not entries:
        raise ConfigurationError(
            "no protocol signing key is configured; create one with 'jc keys init protocol'",
            {"key_dir": str(settings.resolved_key_dir)},
        )
    newest = max(entries, key=lambda entry: (entry.created_at, entry.name))
    return SigningKey.from_private_bytes(manager.load_private(newest.name))


def get_protocol_transport(
    container: Annotated[ServiceContainer, Depends(get_container)],
) -> LocalTransport:
    """Return the local transport bound to this application.

    A dependency override supplies a deterministic transport in tests; the production path loads
    the configured signing key explicitly and will not generate one on demand.
    """
    settings = container.settings
    return LocalTransport(
        repositories=container.repositories,
        artifacts=container.artifacts,
        signing_key=_signing_key(settings, container),
        now_clock=container.clock,
        max_payload_bytes=min(settings.max_tensor_bytes, MAX_TRANSPORT_PAYLOAD_BYTES),
    )


@router.post(
    "/protocol/messages",
    response_model=MessageAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "model": ErrorEnvelope,
            "description": "The envelope carries no signature.",
        },
        status.HTTP_403_FORBIDDEN: _FORBIDDEN_RESPONSE,
        status.HTTP_409_CONFLICT: _CONFLICT_RESPONSE,
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "model": ErrorEnvelope,
            "description": "The payload exceeds the transport ceiling.",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Verify, persist and deliver one signed JCLP message (operator).",
)
def submit_message(
    body: EnvelopeSubmit,
    transport: Annotated[LocalTransport, Depends(get_protocol_transport)],
    _role: Annotated[Role, Depends(require_role(Role.OPERATOR))],
) -> MessageAcceptedResponse:
    """Delegate to the transport and project the delivery receipt."""
    payload = body.payload_bytes()
    receipt = transport.send(body.envelope, payload)
    return MessageAcceptedResponse(message_id=receipt.message_id, status="DELIVERED")


@router.get(
    "/protocol/messages",
    response_model=MessageListResponse,
    responses={status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE},
    summary="List persisted JCLP messages, newest first (auditor).",
)
def list_messages(
    container: Annotated[ServiceContainer, Depends(get_container)],
    query: Annotated[MessageQuery, Query()],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> MessageListResponse:
    """Return one page of message rows and the total for the same filter."""
    records, total = container.repositories.messages.list(
        status=query.status,
        limit=query.limit,
        offset=query.offset,
    )
    return MessageListResponse(
        data=[MessageResponse.from_record(record) for record in records],
        meta=Meta(total=total, limit=query.limit, offset=query.offset),
    )


@router.get(
    "/protocol/messages/{message_id}",
    response_model=MessageDetailResponse,
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Read one JCLP message with its linked events and audit entries (auditor).",
)
def get_message(
    message_id: Annotated[
        str,
        Path(
            min_length=36,
            max_length=36,
            pattern=MESSAGE_ID_PATTERN,
            description="Canonical lowercase UUID of the envelope.",
        ),
    ],
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> MessageDetailResponse:
    """Project the message plus the evidence rows that name it."""
    record = container.repositories.messages.get_by_message_id(message_id)
    events, _ = container.repositories.events.list(
        limit=_EVENT_SCAN_LIMIT,
        offset=0,
    )
    audit_entries = container.repositories.audit.list_entries(
        limit=_AUDIT_SCAN_LIMIT,
        offset=0,
    )
    return MessageDetailResponse(
        message=MessageResponse.from_record(record),
        events=[
            ProtocolEventResponse.from_event(event)
            for event in events
            if event.message_id == record.id
        ],
        audit=[
            AuditEntryResponse.from_entry(entry)
            for entry in audit_entries
            if entry.subject == record.message_id and entry.action == ACTION_MESSAGE_DECIDED
        ],
    )
