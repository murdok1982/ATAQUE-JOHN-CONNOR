"""Semantic decoding endpoint (REQ-24): ranked candidates from verified representations."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.common import ErrorEnvelope
from john_connor.api.schemas.decoding import CandidateResponse, DecodeRequest, DecodeResponse
from john_connor.bootstrap import ServiceContainer
from john_connor.decoding.service import DecodeApplicationService

__all__ = ["router"]

router = APIRouter(tags=["decoding"])

_FORBIDDEN = {
    "model": ErrorEnvelope,
    "description": "Capability label cannot perform this operation.",
}
_NOT_FOUND = {"model": ErrorEnvelope, "description": "No such representation."}
_UNPROCESSABLE = {"model": ErrorEnvelope, "description": "Invalid ids, labels, bounds or arrays."}


@router.post(
    "/decoding/decode",
    response_model=DecodeResponse,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Fit a ridge probe on labelled representations and rank candidates (researcher).",
)
def decode(
    body: DecodeRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.RESEARCHER))],
) -> DecodeResponse:
    service = DecodeApplicationService(
        representations=container.repositories.representations,
        artifacts=container.artifacts,
    )
    result = service.decode(
        representation_id=body.representation_id,
        train_representation_ids=body.train_representation_ids,
        labels=body.labels,
        top_k=body.top_k,
        alpha=body.alpha,
    )
    return DecodeResponse(
        representation_id=result["representation_id"],
        candidates=[CandidateResponse(**item) for item in result["candidates"]],
        n_train=result["n_train"],
        n_classes=result["n_classes"],
        note=result["note"],
    )
