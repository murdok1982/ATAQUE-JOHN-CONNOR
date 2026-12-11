"""Held-out evaluation of a fitted adapter (REQ-23, AC-16).

Every number this module returns is measured on data the adapter did not fit. The functions are
pure: they never mutate the adapter, never persist anything, and reject a malformed prediction
before computing a metric.

The module owns four deliberately separate notions:

- ``r2``: coefficient of determination against the target column means. ``0.0`` is the
  zero-information (mean-predictor) baseline, so a negative value is a real, reportable result.
- ``reconstruction_mse``: element-wise mean squared error in destination units.
- ``cosine_alignment``: mean per-row cosine similarity (rows with a zero norm contribute ``0.0``).
- ``identity_baseline_r2``: baseline B4 of ``RESEARCH_PROTOCOL.md`` section 8, or ``None`` when
  ``src_dim != dst_dim`` (reported as ``NOT_APPLICABLE``, never silently replaced).

For the CCA projection family the adapter's ``transform`` returns ``k`` canonical variates, not a
destination-width tensor. :func:`adapter_prediction` therefore prefers an explicit
``reconstruct`` method when present; comparing a ``k``-wide score with a ``dst_dim``-wide target
would be a dimension error, not a scientific result.
"""

# ``X``/``Y`` are the operand names fixed by RESEARCH_PROTOCOL.md section 7.
# ruff: noqa: N803

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from john_connor.adapters.identity import (
    FloatMatrix,
    as_adapter_matrix,
    identity_baseline_r2,
    mean_cosine_alignment,
    mean_squared_error,
    r2_score,
)
from john_connor.core.errors import CompatibilityError, ValidationFailure

__all__ = [
    "AdapterPredictor",
    "DestinationReconstructor",
    "EvaluationReport",
    "adapter_prediction",
    "baseline_delta",
    "cosine_alignment",
    "evaluate_adapter",
    "identity_baseline_r2",
    "r2",
    "reconstruction_mse",
]


@runtime_checkable
class AdapterPredictor(Protocol):
    """The read-only prediction surface an evaluation needs."""

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project source vectors into the adapter's output space."""
        ...


@runtime_checkable
class DestinationReconstructor(Protocol):
    """An adapter that can emit a destination-width tensor from source vectors."""

    def reconstruct(self, X: ArrayLike) -> NDArray[np.float64]:
        """Map source vectors into the declared destination width."""
        ...


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Held-out metrics for one adapter on one split.

    Attributes:
        r2: Coefficient of determination against the target means.
        mse: Mean squared reconstruction error.
        cosine: Mean per-row cosine alignment in ``[-1, 1]``.
        n_samples: Number of evaluated rows; at least one.
        baseline_identity_r2: Identity-baseline ``R^2`` or ``None`` when B4 is not applicable.
        baseline_delta: ``r2 - baseline`` when the baseline applies, else ``r2`` against the
            zero-information baseline ``0.0``.
    """

    r2: float
    mse: float
    cosine: float
    n_samples: int
    baseline_identity_r2: float | None
    baseline_delta: float

    def __post_init__(self) -> None:
        resolved_r2 = _finite(self.r2, field="r2")
        resolved_mse = _finite(self.mse, field="mse")
        resolved_cosine = _finite(self.cosine, field="cosine")
        resolved_delta = _finite(self.baseline_delta, field="baseline_delta")
        if resolved_mse < 0.0:
            raise ValidationFailure(
                "mse must be non-negative",
                {"field": "mse", "mse": resolved_mse},
            )
        if not -1.0 <= resolved_cosine <= 1.0:
            raise ValidationFailure(
                "cosine must lie in [-1, 1]",
                {"field": "cosine", "cosine": resolved_cosine},
            )
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, int):
            raise ValidationFailure(
                "n_samples must be an integer",
                {"field": "n_samples", "value_type": type(self.n_samples).__name__},
            )
        if self.n_samples < 1:
            raise ValidationFailure(
                "n_samples must be at least one",
                {"field": "n_samples", "n_samples": self.n_samples},
            )
        baseline = self.baseline_identity_r2
        if baseline is not None:
            baseline = _finite(baseline, field="baseline_identity_r2")
        object.__setattr__(self, "r2", resolved_r2)
        object.__setattr__(self, "mse", resolved_mse)
        object.__setattr__(self, "cosine", resolved_cosine)
        object.__setattr__(self, "baseline_delta", resolved_delta)
        object.__setattr__(self, "baseline_identity_r2", baseline)

    @property
    def baseline_applicable(self) -> bool:
        """Whether the identity baseline B4 was defined for this pair."""
        return self.baseline_identity_r2 is not None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable metric summary."""
        return {
            "r2": self.r2,
            "mse": self.mse,
            "cosine": self.cosine,
            "n_samples": self.n_samples,
            "baseline_identity_r2": self.baseline_identity_r2,
            "baseline_delta": self.baseline_delta,
            "baseline_applicable": self.baseline_applicable,
        }


def r2(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Return the coefficient of determination against the target column means.

    Raises:
        ValidationFailure: The operands are malformed or have different shapes.
    """
    return r2_score(predictions, targets)


def reconstruction_mse(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Return the element-wise mean squared error in destination units.

    Raises:
        ValidationFailure: The operands are malformed or have different shapes.
    """
    return mean_squared_error(predictions, targets)


def cosine_alignment(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Return the mean per-row cosine similarity; zero-norm rows contribute zero.

    Raises:
        ValidationFailure: The operands are malformed or have different shapes.
    """
    return mean_cosine_alignment(predictions, targets)


def adapter_prediction(adapter: AdapterPredictor, X: ArrayLike) -> FloatMatrix:
    """Return the adapter's prediction in the space its quality must be scored in.

    A family that exposes ``reconstruct`` (the CCA projection) is evaluated on its
    destination-width reconstruction; every other family is evaluated on ``transform``.

    Args:
        adapter: Any adapter exposing ``transform`` (and optionally ``reconstruct``).
        X: Source matrix of shape ``(n, src_dim)``.

    Returns:
        A contiguous ``float64`` prediction matrix.

    Raises:
        ValidationFailure: ``X`` or the adapter output is malformed.
        CompatibilityError: The adapter output is not two-dimensional with a positive width.
    """
    matrix = as_adapter_matrix(X, name="X", min_rows=1)
    if isinstance(adapter, DestinationReconstructor):
        prediction = adapter.reconstruct(matrix)
    else:
        prediction = adapter.transform(matrix)
    return as_adapter_matrix(prediction, name="predictions", min_rows=1)


def evaluate_adapter(adapter: AdapterPredictor, X: ArrayLike, Y: ArrayLike) -> EvaluationReport:
    """Evaluate ``adapter`` on the held-out pair ``(X, Y)``.

    Args:
        adapter: Fitted adapter exposing ``transform``.
        X: Held-out source matrix.
        Y: Held-out destination matrix.

    Returns:
        An :class:`EvaluationReport` with ``R^2``, MSE, cosine and the identity-baseline delta.

    Raises:
        ValidationFailure: A malformed operand or prediction.
        CompatibilityError: The prediction width differs from the target width
            (``DIM_MISMATCH``).
        ResourceLimitError: An operand exceeds the adapter element bound.
    """
    observed = as_adapter_matrix(Y, name="Y", min_rows=1)
    predicted = adapter_prediction(adapter, X)
    if predicted.shape != observed.shape:
        raise CompatibilityError(
            "adapter prediction width does not match the evaluation target",
            {
                "reason": "DIM_MISMATCH",
                "field": "predictions",
                "prediction_shape": [int(size) for size in predicted.shape],
                "target_shape": [int(size) for size in observed.shape],
            },
        )
    baseline = identity_baseline_r2(X, observed)
    score = r2_score(predicted, observed)
    return EvaluationReport(
        r2=score,
        mse=mean_squared_error(predicted, observed),
        cosine=mean_cosine_alignment(predicted, observed),
        n_samples=int(observed.shape[0]),
        baseline_identity_r2=baseline,
        baseline_delta=score - (baseline if baseline is not None else 0.0),
    )


def baseline_delta(adapter: AdapterPredictor, X: ArrayLike, Y: ArrayLike) -> float:
    """Return the adapter's ``R^2`` improvement over identity on the same data.

    When B4 is not applicable (``src_dim != dst_dim``) the reference is the zero-information
    baseline ``0.0``; :meth:`EvaluationReport.baseline_applicable` exposes which case applied.

    Raises:
        ValidationFailure: A malformed operand.
        CompatibilityError: The prediction width differs from the target width.
    """
    return evaluate_adapter(adapter, X, Y).baseline_delta


def _finite(value: object, *, field: str) -> float:
    """Return ``value`` as a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            f"{field} must be a finite number",
            {"field": field, "value_type": type(value).__name__},
        )
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValidationFailure(f"{field} must be finite", {"field": field})
    return resolved
