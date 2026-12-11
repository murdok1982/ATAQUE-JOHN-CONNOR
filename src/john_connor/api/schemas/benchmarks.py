"""Benchmark wire schemas: strict run requests and result projections.

The HTTP boundary is the only place a caller can hand the process an array. ``BenchmarkRunRequest``
therefore bounds the matrix (at most 512 rows x 512 columns), requires finite floats, aligns the
label vector with the rows, and rejects a single-class request before any domain call. The suite
re-validates the same facts because it is also called from tests and future CLI commands - defence
in depth, not duplicated policy.

Response models are pure projections of :class:`~john_connor.benchmarks.suite.BenchmarkResult`;
they add no facts and invent none. Every metric carries its CI and ``n`` on the wire, exactly as the
protocol requires.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from john_connor.benchmarks.suite import (
    AdapterResult,
    BenchmarkConfig,
    BenchmarkResult,
    MetricValue,
    Verdict,
)
from john_connor.decoding.calibration import CalibrationBin, ECEResult

__all__ = [
    "MAX_BENCHMARK_COLUMNS",
    "MAX_BENCHMARK_LABELS",
    "MAX_BENCHMARK_LABEL_LENGTH",
    "MAX_BENCHMARK_ROWS",
    "AdapterResultResponse",
    "BaselineResultResponse",
    "BenchmarkConfigRequest",
    "BenchmarkResultResponse",
    "BenchmarkRunRequest",
    "BenchmarkRunResponse",
    "BenchmarkStatus",
    "CalibrationBinResponse",
    "CalibrationResponse",
    "MetricValueResponse",
]

#: Row ceiling mirrored by the suite (``SPEC.md`` section 6.5 and the task contract).
MAX_BENCHMARK_ROWS: Final[int] = 512

#: Column ceiling mirrored by the suite.
MAX_BENCHMARK_COLUMNS: Final[int] = 512

#: Label-vector ceiling; equals the row ceiling so a valid request can always be labelled.
MAX_BENCHMARK_LABELS: Final[int] = 512

#: Longest accepted label, matching the suite's boundary.
MAX_BENCHMARK_LABEL_LENGTH: Final[int] = 64

#: Smallest number of distinct classes a classification request accepts.
MIN_DISTINCT_LABELS: Final[int] = 2

#: A finite float is mandatory: NaN/Inf would poison every downstream statistic.
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]

#: Run lifecycle states exposed before the result exists.
type BenchmarkStatus = Literal["QUEUED", "RUNNING", "FINISHED", "FAILED"]

#: Maximum seed accepted by the dataset generators.
_MAX_SEED: Final[int] = 2**63 - 1

#: Accepted dataset spellings, normalised to the canonical name.
_CANONICAL_DATASETS: Final[dict[str, str]] = {
    "sps-1": "SPS-1",
    "sps1": "SPS-1",
    "sps_1": "SPS-1",
    "bytecorp-1": "ByteCorp-1",
    "bytecorp1": "ByteCorp-1",
    "bytecorp_1": "ByteCorp-1",
}


def _closed() -> ConfigDict:
    """Return the shared read-only configuration for response value objects."""
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class BenchmarkConfigRequest(BaseModel):
    """Validated configuration block of a benchmark run."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    dataset_name: str = Field(default="SPS-1", min_length=1, max_length=32)
    seed: int = Field(default=0, ge=0, le=_MAX_SEED)
    target_fpr: float = Field(default=0.05, gt=0.0, lt=1.0, allow_inf_nan=False)
    bootstrap_resamples: int = Field(default=2000, ge=100, le=1_000_000)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0, allow_inf_nan=False)

    @field_validator("dataset_name")
    @classmethod
    def _canonical_dataset(cls, value: str) -> str:
        key = value.strip().lower().replace("_", "-")
        try:
            return _CANONICAL_DATASETS[key]
        except KeyError:
            raise ValueError("dataset_name must be SPS-1 or ByteCorp-1") from None

    def to_config(self) -> BenchmarkConfig:
        """Return the immutable suite configuration for this request."""
        return BenchmarkConfig(
            dataset_name=self.dataset_name,
            seed=self.seed,
            target_fpr=self.target_fpr,
            bootstrap_resamples=self.bootstrap_resamples,
            confidence=self.confidence,
        )


class BenchmarkRunRequest(BaseModel):
    """Request body for ``POST /api/v1/benchmarks/run``.

    ``features`` is a rectangular nested list of finite floats. The model validator enforces the
    width bound and the label alignment that a JSON schema cannot express.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    features: list[list[FiniteFloat]] = Field(
        min_length=2,
        max_length=MAX_BENCHMARK_ROWS,
        description="Latent features [n_rows][n_features]; n_rows/n_features <= 512.",
    )
    labels: list[Annotated[str, Field(min_length=1, max_length=MAX_BENCHMARK_LABEL_LENGTH)]] = (
        Field(
            min_length=2,
            max_length=MAX_BENCHMARK_LABELS,
            description="One string class label per feature row.",
        )
    )
    config: BenchmarkConfigRequest = Field(default_factory=BenchmarkConfigRequest)

    @model_validator(mode="after")
    def _check_matrix(self) -> Self:
        widths = {len(row) for row in self.features}
        if len(widths) != 1:
            raise ValueError("every feature row must have the same width")
        width = next(iter(widths))
        if not 1 <= width <= MAX_BENCHMARK_COLUMNS:
            raise ValueError(f"feature width must lie in [1, {MAX_BENCHMARK_COLUMNS}]")
        if len(self.labels) != len(self.features):
            raise ValueError("labels must contain one entry per feature row")
        if len(set(self.labels)) < MIN_DISTINCT_LABELS:
            raise ValueError("a benchmark needs at least two distinct labels")
        return self


class BenchmarkRunResponse(BaseModel):
    """``202 Accepted`` response for a queued benchmark run."""

    model_config = _closed()

    run_id: str = Field(min_length=32, max_length=64, pattern=r"^[0-9a-f][0-9a-f-]{31,63}$")
    status: BenchmarkStatus
    created_at: datetime


class MetricValueResponse(BaseModel):
    """One metric with its CI and sample size."""

    model_config = _closed()

    value: float = Field(allow_inf_nan=False)
    ci_lower: float = Field(allow_inf_nan=False)
    ci_upper: float = Field(allow_inf_nan=False)
    n: int = Field(ge=1)

    @classmethod
    def from_metric(cls, metric: MetricValue) -> MetricValueResponse:
        """Project a domain metric."""
        return cls(
            value=float(metric.value),
            ci_lower=float(metric.ci_lower),
            ci_upper=float(metric.ci_upper),
            n=int(metric.n),
        )


class BaselineResultResponse(BaseModel):
    """One B1-B6 row on the benchmark split."""

    model_config = _closed()

    name: str = Field(min_length=1, max_length=128)
    task: Literal["classification", "reconstruction", "control"]
    metric: str = Field(min_length=1, max_length=128)
    value: float | None = Field(default=None, allow_inf_nan=False)
    n_train: int = Field(ge=0)
    n_test: int = Field(ge=1)
    seed: int = Field(ge=0)
    applicable: bool
    notes: str = Field(max_length=2048)


class AdapterResultResponse(BaseModel):
    """One same-split adapter control row."""

    model_config = _closed()

    adapter_type: str = Field(min_length=1, max_length=64)
    applicable: bool
    parameter_count: int = Field(ge=0)
    n_test: int = Field(ge=0)
    r2_test: float | None = Field(default=None)
    mse_test: float | None = Field(default=None, ge=0.0)
    cosine_test: float | None = Field(default=None, ge=-1.0, le=1.0)
    baseline_identity_r2: float | None = Field(default=None)
    baseline_delta: float | None = Field(default=None)
    notes: str = Field(max_length=2048)

    @classmethod
    def from_adapter(cls, adapter: AdapterResult) -> AdapterResultResponse:
        """Project a domain adapter-control row."""
        return cls(
            adapter_type=adapter.adapter_type,
            applicable=bool(adapter.applicable),
            parameter_count=int(adapter.parameter_count),
            n_test=int(adapter.n_test),
            r2_test=None if adapter.r2_test is None else float(adapter.r2_test),
            mse_test=None if adapter.mse_test is None else float(adapter.mse_test),
            cosine_test=None if adapter.cosine_test is None else float(adapter.cosine_test),
            baseline_identity_r2=(
                None
                if adapter.baseline_identity_r2 is None
                else float(adapter.baseline_identity_r2)
            ),
            baseline_delta=(
                None if adapter.baseline_delta is None else float(adapter.baseline_delta)
            ),
            notes=adapter.notes,
        )


class CalibrationBinResponse(BaseModel):
    """One reliability-diagram bin."""

    model_config = _closed()

    index: int = Field(ge=0)
    lower: float = Field(ge=0.0, le=1.0)
    upper: float = Field(ge=0.0, le=1.0)
    midpoint: float = Field(ge=0.0, le=1.0)
    count: int = Field(ge=0)
    mean_confidence: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    gap: float = Field(ge=-1.0, le=1.0)

    @classmethod
    def from_bin(cls, calibration_bin: CalibrationBin) -> CalibrationBinResponse:
        """Project a calibration bin."""
        return cls(
            index=int(calibration_bin.index),
            lower=float(calibration_bin.lower),
            upper=float(calibration_bin.upper),
            midpoint=float(calibration_bin.midpoint),
            count=int(calibration_bin.count),
            mean_confidence=float(calibration_bin.mean_confidence),
            accuracy=float(calibration_bin.accuracy),
            gap=float(calibration_bin.gap),
        )


class CalibrationResponse(BaseModel):
    """ECE and the complete set of reliability bins."""

    model_config = _closed()

    ece: float = Field(ge=0.0, le=1.0)
    n_bins: int = Field(ge=2)
    total: int = Field(ge=1)
    bins: list[CalibrationBinResponse] = Field(min_length=2)

    @classmethod
    def from_result(cls, calibration: ECEResult) -> CalibrationResponse:
        """Project a complete calibration result."""
        return cls(
            ece=float(calibration.ece),
            n_bins=int(calibration.n_bins),
            total=int(calibration.total),
            bins=[CalibrationBinResponse.from_bin(item) for item in calibration.bins],
        )


class BenchmarkResultResponse(BaseModel):
    """Completed benchmark result returned by ``GET /benchmarks/results/{run_id}``."""

    model_config = _closed()

    run_id: str = Field(min_length=32, max_length=64, pattern=r"^[0-9a-f][0-9a-f-]{31,63}$")
    dataset_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics: dict[str, MetricValueResponse]
    baselines: list[BaselineResultResponse]
    adapter_results: list[AdapterResultResponse]
    calibration: CalibrationResponse
    verdict: Verdict
    warnings: list[str]
    started_at: datetime
    finished_at: datetime

    @classmethod
    def from_result(cls, result: BenchmarkResult) -> BenchmarkResultResponse:
        """Project a completed domain result."""
        return cls(
            run_id=result.run_id,
            dataset_hash=result.dataset_hash,
            metrics={
                name: MetricValueResponse.from_metric(metric)
                for name, metric in result.metrics.items()
            },
            baselines=[
                BaselineResultResponse(
                    name=row.name,
                    task=row.task,
                    metric=row.metric,
                    value=None if row.value is None else float(row.value),
                    n_train=int(row.n_train),
                    n_test=int(row.n_test),
                    seed=int(row.seed),
                    applicable=bool(row.applicable),
                    notes=row.notes,
                )
                for row in result.baselines
            ],
            adapter_results=[
                AdapterResultResponse.from_adapter(row) for row in result.adapter_results
            ],
            calibration=CalibrationResponse.from_result(result.calibration),
            verdict=result.verdict,
            warnings=list(result.warnings),
            started_at=result.started_at,
            finished_at=result.finished_at,
        )
