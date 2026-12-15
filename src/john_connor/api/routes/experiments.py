"""Experiment endpoints: create, lock, list, inspect and start runs."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, status

from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.common import ErrorEnvelope, Meta, PaginationQuery
from john_connor.api.schemas.experiments import (
    ExperimentCreateRequest,
    ExperimentListResponse,
    ExperimentResponse,
    ExperimentRunResponse,
    ExperimentRunsListResponse,
    RunStartRequest,
)
from john_connor.bootstrap import ServiceContainer
from john_connor.core.hashing import sha256_text
from john_connor.core.ids import uuid7
from john_connor.experiments.definition import ExperimentDefinition, Stage
from john_connor.experiments.dispatch import run_registered_experiment
from john_connor.storage.repositories import RunRecord

__all__ = ["router"]

router = APIRouter(tags=["experiments"])

_FORBIDDEN = {
    "model": ErrorEnvelope,
    "description": "Capability label cannot perform this operation.",
}
_NOT_FOUND = {"model": ErrorEnvelope, "description": "No such experiment or run."}
_CONFLICT = {
    "model": ErrorEnvelope,
    "description": "Slug/version conflict, unlocked experiment or unavailable runner.",
}
_UNPROCESSABLE = {
    "model": ErrorEnvelope,
    "description": "Invalid experiment design or run request.",
}
_ID_PATH = Path(min_length=36, max_length=36)


def _run_response(record: RunRecord) -> ExperimentRunResponse:
    try:
        config = json.loads(record.config_json)
    except ValueError:
        config = {}
    return ExperimentRunResponse(
        id=record.id,
        experiment_id=record.experiment_id,
        seed=record.seed,
        config=config if isinstance(config, dict) else {},
        manifest_hash=record.manifest_hash,
        status=record.status.value,
        error=record.error,
        started_at=record.started_at,
        finished_at=record.finished_at,
    )


@router.get(
    "/experiments",
    response_model=ExperimentListResponse,
    summary="List experiment definitions, newest first (auditor).",
)
def list_experiments(
    container: Annotated[ServiceContainer, Depends(get_container)],
    query: Annotated[PaginationQuery, Query()],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> ExperimentListResponse:
    definitions = container.repositories.experiments.list(limit=query.limit, offset=query.offset)
    return ExperimentListResponse(
        data=[ExperimentResponse.from_definition(item) for item in definitions],
        meta=Meta(total=len(definitions), limit=query.limit, offset=query.offset),
    )


@router.post(
    "/experiments",
    response_model=ExperimentResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_409_CONFLICT: _CONFLICT,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Register a DRAFT experiment definition (researcher).",
)
def create_experiment(
    body: ExperimentCreateRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    role: Annotated[Role, Depends(require_role(Role.RESEARCHER))],
) -> ExperimentResponse:
    now = container.clock.now()
    definition = ExperimentDefinition(
        id=str(uuid7(container.clock)),
        slug=body.slug,
        title=body.title,
        stage=Stage(body.stage),
        hypothesis_refs=tuple(body.hypothesis_refs),
        design=body.design,
        tolerance=body.tolerance,
        created_at=now,
    )
    with container.repositories.transaction():
        stored = container.repositories.experiments.add(definition)
        container.repositories.audit.append(
            actor=f"api.{role.value}",
            action="EXPERIMENT_CREATED",
            subject=stored.id,
            payload_hash=sha256_text(f"{stored.id}:{stored.slug}:{stored.created_at.isoformat()}"),
            occurred_at=now,
        )
    return ExperimentResponse.from_definition(stored)


@router.get(
    "/experiments/{experiment_id}",
    response_model=ExperimentRunsListResponse,
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Read one experiment definition with its runs (auditor).",
)
def get_experiment(
    experiment_id: Annotated[str, _ID_PATH],
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> ExperimentRunsListResponse:
    definition = container.repositories.experiments.get(experiment_id)
    runs = container.repositories.runs.list_for_experiment(experiment_id)
    return ExperimentRunsListResponse(
        experiment=ExperimentResponse.from_definition(definition),
        runs=[_run_response(item) for item in runs],
    )


@router.post(
    "/experiments/{experiment_id}/lock",
    response_model=ExperimentResponse,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Lock a DRAFT experiment so runs use an immutable design (researcher).",
)
def lock_experiment(
    experiment_id: Annotated[str, _ID_PATH],
    container: Annotated[ServiceContainer, Depends(get_container)],
    role: Annotated[Role, Depends(require_role(Role.RESEARCHER))],
) -> ExperimentResponse:
    with container.repositories.transaction():
        stored = container.repositories.experiments.lock(experiment_id)
        container.repositories.audit.append(
            actor=f"api.{role.value}",
            action="EXPERIMENT_LOCKED",
            subject=stored.id,
            payload_hash=sha256_text(f"{stored.id}:LOCKED"),
            occurred_at=container.clock.now(),
        )
    return ExperimentResponse.from_definition(stored)


@router.post(
    "/experiments/{experiment_id}/runs",
    response_model=ExperimentRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_409_CONFLICT: _CONFLICT,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary=(
        "Execute one registered experiment definition and return its terminal run (researcher)."
    ),
)
def start_run(
    experiment_id: Annotated[str, _ID_PATH],
    body: RunStartRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.RESEARCHER))],
) -> ExperimentRunResponse:
    definition = container.repositories.experiments.get(experiment_id)
    definition.ensure_runnable()
    record = run_registered_experiment(
        container,
        definition,
        seed=body.seed,
        config=dict(body.config),
    )
    return _run_response(record)
