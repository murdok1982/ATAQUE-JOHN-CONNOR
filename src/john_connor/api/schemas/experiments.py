"""Experiment, run and report wire schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from john_connor.api.schemas.common import Meta
from john_connor.experiments.definition import DESIGN_MAX_BYTES, ExperimentDefinition

_EXPERIMENT_SLUG_PATTERN = r"^EXP-S[123]-[0-9]{3}$"

__all__ = [
    "ExperimentCreateRequest",
    "ExperimentListResponse",
    "ExperimentResponse",
    "ExperimentRunResponse",
    "ExperimentRunsListResponse",
    "ReportFigureResponse",
    "ReportResponse",
    "RunStartRequest",
]


def _closed() -> ConfigDict:
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class ExperimentCreateRequest(BaseModel):
    """Create a DRAFT experiment definition."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    slug: str = Field(min_length=10, max_length=64, pattern=_EXPERIMENT_SLUG_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    stage: Literal[1, 2, 3]
    hypothesis_refs: list[str] = Field(min_length=1, max_length=16)
    design: dict[str, Any]
    tolerance: float = Field(default=1e-9, ge=0.0, le=1.0, allow_inf_nan=False)


class ExperimentResponse(BaseModel):
    """Projection of one immutable experiment definition."""

    model_config = _closed()

    id: str
    slug: str
    title: str
    stage: int
    hypothesis_refs: list[str]
    design: dict[str, Any]
    tolerance: float
    status: str
    created_at: datetime

    @classmethod
    def from_definition(cls, definition: ExperimentDefinition) -> ExperimentResponse:
        return cls(
            id=definition.id,
            slug=definition.slug,
            title=definition.title,
            stage=int(definition.stage),
            hypothesis_refs=list(definition.hypothesis_refs),
            design=dict(definition.design),
            tolerance=float(definition.tolerance),
            status=definition.status.value,
            created_at=definition.created_at,
        )


class ExperimentRunResponse(BaseModel):
    """Projection of one run row."""

    model_config = _closed()

    id: str
    experiment_id: str
    seed: int
    config: dict[str, Any]
    manifest_hash: str
    status: str
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class ExperimentRunsListResponse(BaseModel):
    """Experiment detail with its runs."""

    model_config = _closed()

    experiment: ExperimentResponse
    runs: list[ExperimentRunResponse]


class ExperimentListResponse(BaseModel):
    """One page of experiment definitions."""

    model_config = _closed()

    data: list[ExperimentResponse]
    meta: Meta


class RunStartRequest(BaseModel):
    """Start one reproducible run for a locked, registered experiment slug."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _bounded(self) -> Self:
        size = len(str(self.config).encode("utf-8"))
        if size > DESIGN_MAX_BYTES:
            raise ValueError("config exceeds the bounded design budget")
        return self


class ReportFigureResponse(BaseModel):
    """One generated SVG figure attached to a run report."""

    model_config = _closed()

    name: str
    svg: str


class ReportResponse(BaseModel):
    """Materialised report for one run."""

    model_config = _closed()

    run_id: str
    report_md: str
    metrics: dict[str, Any]
    figures: list[ReportFigureResponse]
