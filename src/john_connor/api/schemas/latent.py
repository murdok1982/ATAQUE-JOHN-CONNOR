"""Latent-representation wire schemas: capture requests, projections and similarity reports.

Every model is a *closed* schema (``extra="forbid"``): an unknown field is a 422, never silently
dropped, and the generated OpenAPI document therefore describes the complete contract. Response
models are pure projections of :class:`~john_connor.representations.entity.RepresentationRecord`
and :class:`~john_connor.representations.similarity.SimilarityReport`; they add no facts and invent
none (``SPEC.md REQ-40``: handlers contain no business logic).

``CaptureRequest`` validates the request at the HTTP boundary before the service is entered. The
slice window is validated cross-field because ``start``/``end`` are only meaningful for
``strategy="slice"``: supplying them for a pooling strategy is a 422 rather than a silently
ignored argument. The extractor and the service re-validate the same facts - defence in depth, not
duplicated policy, because the service is also called from the CLI and tests.
"""

from __future__ import annotations

from datetime import datetime
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from john_connor.representations.entity import LAYER_INDEX_MAX, RepresentationRecord
from john_connor.representations.similarity import SimilarityReport

__all__ = [
    "CaptureRequest",
    "CaptureStrategy",
    "PreviewResponse",
    "RepresentationResponse",
    "RepresentationStatsResponse",
    "SimilarityQuery",
    "SimilarityResponse",
]

#: Longest text accepted by the HTTP boundary; the capture ceiling is 512 UTF-8 bytes.
MAX_CAPTURE_TEXT_CHARS: Final[int] = 4096

#: Canonical lowercase hyphenated UUID form; a malformed id is a 422, not a 404.
_UUID_PATTERN: Final[str] = (
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)

#: Position strategies admitted by the capture endpoint.
type CaptureStrategy = Literal["last", "mean", "all", "slice"]


def _closed() -> ConfigDict:
    """Return the shared read-only configuration for response value objects."""
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class CaptureRequest(BaseModel):
    """Request body for ``POST /api/v1/latent/capture``."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    model_id: str = Field(min_length=36, max_length=36, pattern=_UUID_PATTERN)
    text: str = Field(min_length=1, max_length=MAX_CAPTURE_TEXT_CHARS)
    layer: int = Field(ge=0, le=LAYER_INDEX_MAX)
    strategy: CaptureStrategy = "mean"
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_slice_bounds(self) -> Self:
        if self.strategy == "slice":
            if self.start is None or self.end is None:
                raise ValueError("slice strategy requires explicit start and end bounds")
            if self.start >= self.end:
                raise ValueError("slice bounds must satisfy 0 <= start < end")
        elif self.start is not None or self.end is not None:
            raise ValueError("start/end are only valid with the slice strategy")
        return self


class RepresentationStatsResponse(BaseModel):
    """Measured statistics carried by a persisted representation."""

    model_config = _closed()

    mean: float = Field(allow_inf_nan=False)
    std: float = Field(ge=0.0, allow_inf_nan=False)
    norm: float = Field(ge=0.0, allow_inf_nan=False)
    min: float = Field(allow_inf_nan=False)
    max: float = Field(allow_inf_nan=False)
    finite_fraction: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @classmethod
    def from_record(cls, record: RepresentationRecord) -> RepresentationStatsResponse:
        """Project the statistics of ``record`` without recomputation."""
        stats = record.stats
        return cls(
            mean=stats.mean,
            std=stats.std,
            norm=stats.norm,
            min=stats.min,
            max=stats.max,
            finite_fraction=stats.finite_fraction,
        )


class RepresentationResponse(BaseModel):
    """Metadata projection of one persisted representation."""

    model_config = _closed()

    id: str
    model_id: str
    run_id: str | None = None
    layer_index: int = Field(ge=0, le=LAYER_INDEX_MAX)
    position_strategy: str
    shape: list[int] = Field(min_length=1)
    dtype: str
    stats: RepresentationStatsResponse
    artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime

    @classmethod
    def from_record(cls, record: RepresentationRecord) -> RepresentationResponse:
        """Project a domain record; this is the only conversion used by the routes."""
        return cls(
            id=record.id,
            model_id=record.model_id,
            run_id=record.run_id,
            layer_index=record.layer_index,
            position_strategy=record.position_strategy.value,
            shape=[int(dimension) for dimension in record.shape],
            dtype=record.dtype,
            stats=RepresentationStatsResponse.from_record(record),
            artifact_hash=record.artifact_hash,
            created_at=record.created_at,
        )


class PreviewResponse(BaseModel):
    """A representation plus the verified leading values of its artifact."""

    model_config = _closed()

    representation: RepresentationResponse
    preview: list[float] = Field(min_length=1)


class SimilarityQuery(BaseModel):
    """Request body for ``POST /api/v1/latent/similarity``."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    left_id: str = Field(min_length=36, max_length=36, pattern=_UUID_PATTERN)
    right_id: str = Field(min_length=36, max_length=36, pattern=_UUID_PATTERN)
    method: Literal["cka_linear", "cka_rbf", "svcca", "cca"] = "cka_linear"


class SimilarityResponse(BaseModel):
    """Similarity of two stored representations under one native estimator."""

    model_config = _closed()

    left_id: str
    right_id: str
    method: str
    value: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    n: int = Field(ge=2)
    notes: list[str]

    @classmethod
    def from_report(
        cls,
        left_id: str,
        right_id: str,
        report: SimilarityReport,
    ) -> SimilarityResponse:
        """Project a similarity report, keeping the ids the caller supplied."""
        return cls(
            left_id=left_id,
            right_id=right_id,
            method=report.method,
            value=report.value,
            n=report.n,
            notes=list(report.notes),
        )
