"""Registry endpoints: list, detail, fingerprint, ingest and delete.

Every handler is a thin projection layer (``SPEC.md REQ-40``): it validates the request through a
Pydantic schema, delegates to :class:`john_connor.models.registry.ModelRegistry` or to the typed
repositories, and returns a response model. It contains no SQL, no filesystem access and no
provenance derivation.

Capabilities are declared per route: reads require ``auditor``, ingest/delete require ``operator``.
The role gate runs before the domain layer, so the read-only role cannot mutate evidence even if a
handler were later changed by mistake.

Error mapping is entirely the single exception handler's job: a registry ``ConflictError`` becomes
409, a ``SecurityViolation`` from the traversal guard becomes 403, a ``ResourceLimitError`` from the
header DoS guard becomes 413, a ``ModelLoadError`` becomes 422, and ``NotFoundError`` becomes 404.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Response, status

from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.common import ErrorEnvelope, Meta
from john_connor.api.schemas.models import (
    FingerprintResponse,
    IngestRequest,
    ModelListResponse,
    ModelResponse,
    ModelsQuery,
)
from john_connor.bootstrap import ServiceContainer

__all__ = ["router"]

router = APIRouter(tags=["registry"])

_FORBIDDEN_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "Capability, provenance or model-root containment denied.",
}
_NOT_FOUND_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "No such model.",
}
_CONFLICT_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The request conflicts with the current registry state.",
}
_UNPROCESSABLE_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "Invalid input or model artifact.",
}


@router.get(
    "/models",
    response_model=ModelListResponse,
    responses={status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE},
    summary="List registered checkpoints, newest first.",
)
def list_models(
    container: Annotated[ServiceContainer, Depends(get_container)],
    query: Annotated[ModelsQuery, Query()],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> ModelListResponse:
    """Return one page of registry records, optionally filtered by provenance tier."""
    records, total = container.registry.list_models(
        limit=query.limit,
        offset=query.offset,
        provenance=query.provenance,
    )
    return ModelListResponse(
        data=[ModelResponse.from_record(record) for record in records],
        meta=Meta(total=total, limit=query.limit, offset=query.offset),
    )


@router.post(
    "/models/ingest",
    response_model=ModelResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN_RESPONSE,
        status.HTTP_409_CONFLICT: _CONFLICT_RESPONSE,
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "model": ErrorEnvelope,
            "description": "Declared tensor bytes exceed the hard bound.",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Fingerprint and register one local checkpoint (operator).",
)
def ingest_model(
    body: IngestRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.OPERATOR))],
) -> ModelResponse:
    """Delegate to the registry; the artifact must resolve inside the configured model root."""
    record = container.registry.ingest(body.path, name=body.name, notes=body.notes)
    return ModelResponse.from_record(record)


@router.get(
    "/models/{model_id}",
    response_model=ModelResponse,
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Read one registered checkpoint.",
)
def get_model(
    model_id: Annotated[
        str,
        Path(
            min_length=1,
            max_length=64,
            description="Canonical lowercase UUID of a registered checkpoint.",
        ),
    ],
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> ModelResponse:
    """Return the record identified by ``model_id`` or a typed 404."""
    return ModelResponse.from_record(container.registry.get_model(model_id))


@router.get(
    "/models/{model_id}/fingerprint",
    response_model=FingerprintResponse,
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Read the content identity and measured architecture of one checkpoint.",
)
def get_model_fingerprint(
    model_id: Annotated[
        str,
        Path(
            min_length=1,
            max_length=64,
            description="Canonical lowercase UUID of a registered checkpoint.",
        ),
    ],
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> FingerprintResponse:
    """Return the stored fingerprint of ``model_id`` or a typed 404."""
    return FingerprintResponse.from_record(container.registry.get_model(model_id))


@router.delete(
    "/models/{model_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN_RESPONSE,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_409_CONFLICT: _CONFLICT_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Delete one registry record that nothing references (operator).",
)
def delete_model(
    model_id: Annotated[
        str,
        Path(
            min_length=1,
            max_length=64,
            description="Canonical lowercase UUID of a registered checkpoint.",
        ),
    ],
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.OPERATOR))],
) -> Response:
    """Delete the record; a referenced model is a 409 and leaves the row untouched."""
    container.repositories.models.delete(model_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
