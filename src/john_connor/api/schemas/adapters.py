"""Adapter and compatibility wire schemas (``ARCHITECTURE.md §4``).

Two contracts live here:

* **Compatibility** - a read-only projection of
  :class:`~john_connor.models.compatibility.CompatibilityReport`. It adds no fact: the verdict,
  the canonical reason list, the eight measured dimensions and the two capability flags are copied
  verbatim, so a client that sees ``COMPATIBLE`` *cannot* infer weight-swappability.
* **Adapters** - the request that fits one declarative adapter from caller-supplied paired arrays,
  and the projections of the persisted :class:`~john_connor.adapters.entity.AdapterRecord` and its
  held-out :class:`~john_connor.latent_mapping.fitting.FittingReport`.

Every request model is closed (``extra="forbid"``) and frozen. The training arrays are the only
large payload the API accepts, so they are bounded *twice*: the container shape is limited to
``512 x 512`` rows/columns and every element must be a finite JSON number. The validator works in
``mode="before"`` on the raw JSON value because Pydantic's lax mode would otherwise coerce numeric
strings and booleans; a machine-learning server must not guess what the researcher meant.

The fit endpoint never invents data: the paired arrays are mandatory, and the adapter is fitted on
exactly those rows by :func:`john_connor.latent_mapping.fitting.fit_adapter`. The models named in
the body are resolved in the registry and only supply identity, fingerprints and declared widths.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from john_connor.adapters.entity import (
    MAX_ADAPTER_PARAMETERS,
    AdapterRecord,
    AdapterStatus,
    AdapterType,
)
from john_connor.api.schemas.common import Meta, PaginationQuery
from john_connor.latent_mapping.fitting import FittingReport
from john_connor.models.compatibility import (
    CompatibilityReason,
    CompatibilityReport,
    CompatibilityVerdict,
)

__all__ = [
    "MAX_ADAPTER_ARRAY_AXIS",
    "MIN_ADAPTER_TRAINING_ROWS",
    "AdapterFitRequest",
    "AdapterFitResponse",
    "AdapterListResponse",
    "AdapterQuery",
    "AdapterResponse",
    "CompatibilityQuery",
    "CompatibilityResponse",
]

#: Hard bound on each training-array axis (``512 x 512`` = 262,144 elements per array).
MAX_ADAPTER_ARRAY_AXIS: Final[int] = 512

#: A held-out split is only meaningful with at least two paired rows.
MIN_ADAPTER_TRAINING_ROWS: Final[int] = 2

#: Canonical lowercase hyphenated UUID form; a malformed id is a 422, never a 404.
_UUID_PATTERN: Final[str] = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"

#: Registry/adapter slug grammar (mirrors ``models.entities.SLUG_PATTERN``).
_SLUG_PATTERN: Final[str] = r"^[a-z0-9][a-z0-9_.-]{0,63}$"

#: A signing key is addressed by its 32-hex key id or by its local key name. Both are bounded
#: before the key directory is consulted.
_KEY_REFERENCE_PATTERN: Final[str] = r"^(?:[0-9a-f]{32}|[a-z0-9][a-z0-9_-]{0,63})$"


def _closed() -> ConfigDict:
    """Return the shared read-only configuration for response value objects."""
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


def _frozen_request() -> ConfigDict:
    """Return the shared strict configuration for request bodies."""
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


def _validate_matrix(value: object, *, field: str) -> list[list[float]]:
    """Validate one rectangular, finite, bounded JSON matrix.

    Args:
        value: The raw JSON value decoded by Pydantic.
        field: Field name used in the raised ``ValueError``.

    Returns:
        A rectangular ``rows x columns`` matrix of floats with ``2 <= rows <= 512`` and
        ``1 <= columns <= 512``.

    Raises:
        ValueError: The value is not a list of equal-length lists of finite numbers, or it is
            outside the declared bounds. The rejected values are never echoed.
    """
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of rows")
    if not MIN_ADAPTER_TRAINING_ROWS <= len(value) <= MAX_ADAPTER_ARRAY_AXIS:
        raise ValueError(
            f"{field} must contain between {MIN_ADAPTER_TRAINING_ROWS} and "
            f"{MAX_ADAPTER_ARRAY_AXIS} rows"
        )
    rows: list[list[float]] = []
    width: int | None = None
    for row in value:
        if not isinstance(row, list):
            raise ValueError(f"{field} must be a list of rows")
        if not 1 <= len(row) <= MAX_ADAPTER_ARRAY_AXIS:
            raise ValueError(
                f"{field} rows must contain between 1 and {MAX_ADAPTER_ARRAY_AXIS} values"
            )
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{field} must be rectangular (every row the same width)")
        converted: list[float] = []
        for item in row:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"{field} must contain only numeric values")
            number = float(item)
            if not math.isfinite(number):
                raise ValueError(f"{field} must contain only finite values")
            converted.append(number)
        rows.append(converted)
    return rows


class CompatibilityQuery(BaseModel):
    """Query parameters of ``GET /api/v1/compatibility``.

    A source and destination id are required and must be canonical UUIDs. ``src == dst`` is
    admissible on purpose: it describes the same registered checkpoint twice and therefore returns
    the ``IDENTICAL`` verdict instead of being rejected as a malformed request.
    """

    model_config = _frozen_request()

    src: str = Field(min_length=36, max_length=36, pattern=_UUID_PATTERN)
    dst: str = Field(min_length=36, max_length=36, pattern=_UUID_PATTERN)


class CompatibilityResponse(BaseModel):
    """The compatibility decision for one ordered model pair (REQ-10, threat ``T-05``)."""

    model_config = _closed()

    verdict: CompatibilityVerdict
    reasons: list[CompatibilityReason]
    dimensions: dict[str, int | None]
    compatible_for_representation: bool
    weight_swappable: bool

    @classmethod
    def from_report(cls, report: CompatibilityReport) -> CompatibilityResponse:
        """Project a domain report; this is the only conversion used by the route."""
        return cls(
            verdict=report.verdict,
            reasons=list(report.reasons),
            dimensions=dict(report.dimensions),
            compatible_for_representation=report.compatible_for_representation,
            weight_swappable=report.weight_swappable,
        )


class AdapterFitRequest(BaseModel):
    """Request body for ``POST /api/v1/adapters/fit``.

    The caller supplies the exact paired training data. The endpoint never synthesises rows, so a
    fit is always traceable to the evidence the researcher submitted.
    """

    model_config = _frozen_request()

    src_model_id: str = Field(min_length=36, max_length=36, pattern=_UUID_PATTERN)
    dst_model_id: str = Field(min_length=36, max_length=36, pattern=_UUID_PATTERN)
    adapter_type: AdapterType
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    test_fraction: float = Field(default=0.2, gt=0.0, lt=1.0, allow_inf_nan=False)
    source_values: list[list[float]]
    target_values: list[list[float]]
    signing_key_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=_KEY_REFERENCE_PATTERN,
    )
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=_SLUG_PATTERN,
    )

    @field_validator("source_values", "target_values", mode="before")
    @classmethod
    def _check_matrix(cls, value: object, info: ValidationInfo) -> list[list[float]]:
        return _validate_matrix(value, field=str(info.field_name))

    @model_validator(mode="after")
    def _check_paired_rows(self) -> Self:
        if len(self.source_values) != len(self.target_values):
            raise ValueError(
                "source_values and target_values must contain the same number of paired rows"
            )
        return self


class AdapterResponse(BaseModel):
    """Wire projection of one persisted declarative adapter."""

    model_config = _closed()

    id: str
    name: str
    adapter_type: AdapterType
    src_model_id: str
    dst_model_id: str
    src_dim: int = Field(gt=0)
    dst_dim: int = Field(gt=0)
    parameter_count: int = Field(ge=0, le=MAX_ADAPTER_PARAMETERS)
    artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    train_run_id: str | None = None
    r2_score: float | None = Field(default=None, allow_inf_nan=False)
    baseline_delta: float | None = Field(default=None, allow_inf_nan=False)
    status: AdapterStatus
    created_at: datetime

    @classmethod
    def from_record(cls, record: AdapterRecord) -> AdapterResponse:
        """Project a domain record; this is the only conversion used by the routes."""
        return cls(
            id=record.id,
            name=record.name,
            adapter_type=record.adapter_type,
            src_model_id=record.src_model_id,
            dst_model_id=record.dst_model_id,
            src_dim=record.src_dim,
            dst_dim=record.dst_dim,
            parameter_count=record.parameter_count,
            artifact_hash=record.artifact_hash,
            manifest_hash=record.manifest_hash,
            train_run_id=record.train_run_id,
            r2_score=record.r2_score,
            baseline_delta=record.baseline_delta,
            status=record.status,
            created_at=record.created_at,
        )


class AdapterFitResponse(BaseModel):
    """A fitted adapter plus the held-out evidence that drove its status.

    ``no_gain`` is the REQ-23 verdict: an adapter that does not strictly beat its identity
    baseline is recorded as ``NO_GAIN`` and can never be activated.
    """

    model_config = _closed()

    adapter: AdapterResponse
    adapter_type: AdapterType
    r2_train: float = Field(allow_inf_nan=False)
    r2_test: float = Field(allow_inf_nan=False)
    mse_test: float = Field(ge=0.0, allow_inf_nan=False)
    cosine_test: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    baseline_identity_r2: float | None = Field(default=None, allow_inf_nan=False)
    baseline_delta: float = Field(allow_inf_nan=False)
    parameter_count: int = Field(ge=0, le=MAX_ADAPTER_PARAMETERS)
    n_train: int = Field(ge=1)
    n_test: int = Field(ge=1)
    seed: int = Field(ge=0)
    no_gain: bool

    @classmethod
    def from_report(cls, record: AdapterRecord, report: FittingReport) -> AdapterFitResponse:
        """Project the persisted record and the report produced by the same fit call."""
        return cls(
            adapter=AdapterResponse.from_record(record),
            adapter_type=report.adapter_type,
            r2_train=report.r2_train,
            r2_test=report.r2_test,
            mse_test=report.mse_test,
            cosine_test=report.cosine_test,
            baseline_identity_r2=report.baseline_identity_r2,
            baseline_delta=report.baseline_delta,
            parameter_count=report.parameter_count,
            n_train=report.n_train,
            n_test=report.n_test,
            seed=report.seed,
            no_gain=not report.beats_identity,
        )


class AdapterQuery(PaginationQuery):
    """Query parameters of ``GET /api/v1/adapters``: page bounds plus an exact status filter."""

    status: AdapterStatus | None = None


class AdapterListResponse(BaseModel):
    """One page of persisted adapters plus its pagination metadata."""

    model_config = _closed()

    data: list[AdapterResponse]
    meta: Meta
