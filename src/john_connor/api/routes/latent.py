"""Latent endpoints: capture, read one representation, and pair similarity.

Every handler is a thin projection layer (``SPEC.md REQ-40``): the request is validated by a
Pydantic schema, the work is delegated to the injected
:class:`~john_connor.representations.service.RepresentationService`, and the response is a schema
projection. No SQL, no filesystem access and no math is executed here.

Capabilities are declared per route: capture and similarity require ``researcher``, reading
requires ``auditor``. The role gate runs before the handler and before any domain call, so the
read-only role can never create a capture.

Service resolution
------------------
``get_latent_service`` is the single dependency seam. It honours a ``latent_service`` attribute
when a container-like object exposes one (the integration harness uses this to inject a
deterministic provider factory / service), and otherwise builds the production service from the
container's registry, repositories, artifact store and clock. The service itself holds no request
state, so per-request construction is cheap and introduces no hidden global.

Error mapping is entirely the single exception handler's job: an unknown model or representation
is 404, an invalid body/layer/strategy is 422, a capability failure is 403, and an artifact whose
digest no longer matches is 422 ``jc.integrity.artifact_corrupted``.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, status

from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.common import ErrorEnvelope
from john_connor.api.schemas.latent import (
    CaptureRequest,
    PreviewResponse,
    RepresentationResponse,
    SimilarityQuery,
    SimilarityResponse,
)
from john_connor.bootstrap import ServiceContainer
from john_connor.representations.service import RepresentationService

__all__ = ["get_latent_service", "router"]

router = APIRouter(tags=["latent"])

_FORBIDDEN_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The resolved capability label cannot perform this operation.",
}
_NOT_FOUND_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "No such model or representation.",
}
_UNPROCESSABLE_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "Invalid text, layer, strategy, bounds or stored artifact.",
}


def get_latent_service(
    container: Annotated[ServiceContainer, Depends(get_container)],
) -> RepresentationService:
    """Return the representation service bound to this application.

    An injected ``container.latent_service`` wins (tests and embedding callers); otherwise the
    production service is composed from the container's already-initialized singletons.
    """
    injected = getattr(container, "latent_service", None)
    if isinstance(injected, RepresentationService):
        return injected
    return RepresentationService(
        registry=container.registry,
        repositories=container.repositories,
        artifacts=container.artifacts,
        clock=container.clock,
    )


@router.post(
    "/latent/capture",
    response_model=RepresentationResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN_RESPONSE,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "model": ErrorEnvelope,
            "description": "The encoded sequence exceeds the capture ceiling.",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Capture one text as a persisted latent representation (researcher).",
)
def capture_latent(
    body: CaptureRequest,
    service: Annotated[RepresentationService, Depends(get_latent_service)],
    _role: Annotated[Role, Depends(require_role(Role.RESEARCHER))],
) -> RepresentationResponse:
    """Delegate to the service and project the persisted record."""
    record = service.capture_text(
        body.model_id,
        body.text,
        layer=body.layer,
        strategy=body.strategy,
        start=body.start,
        end=body.end,
    )
    return RepresentationResponse.from_record(record)


@router.post(
    "/latent/similarity",
    response_model=SimilarityResponse,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN_RESPONSE,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Compare two stored representations with a native estimator (researcher).",
)
def compare_latent(
    body: SimilarityQuery,
    service: Annotated[RepresentationService, Depends(get_latent_service)],
    _role: Annotated[Role, Depends(require_role(Role.RESEARCHER))],
) -> SimilarityResponse:
    """Read both verified artifacts, run the estimator and project the report."""
    report = service.compare(body.left_id, body.right_id, method=body.method)
    return SimilarityResponse.from_report(body.left_id, body.right_id, report)


@router.get(
    "/latent/{representation_id}",
    response_model=PreviewResponse,
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Read one representation's metadata, statistics and preview.",
)
def get_latent(
    representation_id: Annotated[
        str,
        Path(
            min_length=1,
            max_length=64,
            description="Canonical lowercase UUID of a persisted representation.",
        ),
    ],
    service: Annotated[RepresentationService, Depends(get_latent_service)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> PreviewResponse:
    """Return the record plus the digest-verified leading values of its artifact."""
    record = service.get(representation_id)
    return PreviewResponse(
        representation=RepresentationResponse.from_record(record),
        preview=service.preview(record),
    )
