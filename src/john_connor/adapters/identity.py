"""The identity adapter and the shared array-validation boundary for every adapter family.

An identity adapter is the null mapping: it requires ``src_dim == dst_dim``, carries zero
parameters and returns a copy of its input. It exists as a first-class family because REQ-23 makes
it a mandatory baseline (B4): an adapter that does not beat identity is ``NO_GAIN`` and may not be
activated.

This module also owns the small validation and scoring kernel used by ``affine``, ``orthogonal``,
``cca_projection`` and ``mlp_shallow``:

- :func:`as_adapter_matrix` is the single gate that promotes an external operand to a finite,
  contiguous ``float64`` matrix and rejects a wrong declared width with
  ``CompatibilityError(reason='DIM_MISMATCH')`` *before* any parameter is touched;
- :func:`require_fit_pair` additionally enforces paired samples and the declared source and
  destination widths;
- :func:`fit_statistics` computes ``R^2``, MSE and mean row cosine exactly as the held-out
  evaluation module reports them, so an in-sample fit report and a held-out report differ only in
  the data they see;
- :func:`identity_baseline_r2` returns ``None`` when the baseline is not applicable
  (``src_dim != dst_dim``), the explicit ``NOT_APPLICABLE`` state from ``RESEARCH_PROTOCOL.md``
  section 8 (B4).

Numeric contract: parameters are stored as ``float64`` internally and serialised as ``float32``
(``safetensors`` schemas). ``transform`` returns a fresh contiguous ``float64`` array; it never
mutates its operand and never returns a view over adapter state.
"""

# ``X``/``Y`` are the operand names fixed by RESEARCH_PROTOCOL.md section 7; renaming them would
# break traceability between the code and the formulas quoted in SPEC.md.
# ruff: noqa: N803

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from john_connor.adapters.base import AdapterFitReport, FloatArray
from john_connor.adapters.entity import AdapterType
from john_connor.core.errors import CompatibilityError, ResourceLimitError, ValidationFailure

__all__ = [
    "MAX_ADAPTER_MATRIX_ELEMENTS",
    "MIN_FIT_SAMPLES",
    "FloatMatrix",
    "IdentityAdapter",
    "as_adapter_matrix",
    "as_adapter_vector",
    "build_fit_report",
    "fit_statistics",
    "identity_baseline_r2",
    "mean_cosine_alignment",
    "mean_squared_error",
    "r2_score",
    "require_fit_pair",
    "require_positive_dim",
    "require_seed",
    "require_transform_matrix",
]

type FloatMatrix = NDArray[np.float64]
"""A two-dimensional ``float64`` matrix with observations in rows."""

#: Ceiling on one adapter operand (16,777,216 elements = 128 MiB of float64). It restates the
#: matrix bound of :mod:`john_connor.representations.algebra` at the adapter boundary.
MAX_ADAPTER_MATRIX_ELEMENTS: Final[int] = 16_777_216

#: Fitting needs at least two paired observations for a residual to exist.
MIN_FIT_SAMPLES: Final[int] = 2

#: The only accepted rank for an adapter matrix operand.
_MATRIX_RANK: Final[int] = 2

#: The only accepted rank for an adapter vector operand.
_VECTOR_RANK: Final[int] = 1


@dataclass(frozen=True, slots=True)
class IdentityAdapter:
    """The parameter-free ``dst = src`` mapping (baseline B4).

    Args:
        src_dim: Declared source width; must be positive.
        dst_dim: Declared destination width; must equal ``src_dim``.
        seed: Explicit fitting seed recorded in the report (identity fitting is deterministic and
            does not consume randomness).

    Raises:
        CompatibilityError: ``src_dim != dst_dim`` (an identity map cannot change width).
        ValidationFailure: A width is not a positive integer or the seed is invalid.
    """

    src_dim: int
    dst_dim: int
    seed: int = 0
    adapter_type: AdapterType = field(default=AdapterType.IDENTITY, init=False)

    def __post_init__(self) -> None:
        src_dim = require_positive_dim(self.src_dim, field="src_dim")
        dst_dim = require_positive_dim(self.dst_dim, field="dst_dim")
        seed = require_seed(self.seed)
        if src_dim != dst_dim:
            raise CompatibilityError(
                "an identity adapter requires src_dim == dst_dim",
                {
                    "reason": "DIM_MISMATCH",
                    "adapter_type": AdapterType.IDENTITY.value,
                    "src_dim": src_dim,
                    "dst_dim": dst_dim,
                },
            )
        object.__setattr__(self, "src_dim", src_dim)
        object.__setattr__(self, "dst_dim", dst_dim)
        object.__setattr__(self, "seed", seed)

    @property
    def parameter_count(self) -> int:
        """An identity map stores no parameters."""
        return 0

    def fit(self, X: ArrayLike, Y: ArrayLike) -> AdapterFitReport:
        """Validate the pair and return in-sample evidence (the map itself never changes)."""
        left, right = require_fit_pair(
            X,
            Y,
            src_dim=self.src_dim,
            dst_dim=self.dst_dim,
            name_x="X",
            name_y="Y",
        )
        return build_fit_report(
            self.transform(left),
            right,
            seed=self.seed,
            parameter_count=self.parameter_count,
            baseline_identity_r2=identity_baseline_r2(left, right),
        )

    def transform(self, X: ArrayLike) -> FloatMatrix:
        """Return a contiguous ``float64`` copy of ``X`` after validating its width.

        Raises:
            CompatibilityError: The operand width differs from ``src_dim`` (``DIM_MISMATCH``).
            ValidationFailure: The operand is not a finite, non-empty 2-D matrix.
            ResourceLimitError: The operand exceeds the adapter element bound.
        """
        return require_transform_matrix(X, src_dim=self.src_dim, name="X")

    def to_arrays(self) -> dict[str, FloatArray]:
        """An identity adapter serialises to an empty tensor mapping."""
        return {}

    @classmethod
    def from_arrays(
        cls,
        arrays: Mapping[str, FloatArray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> IdentityAdapter:
        """Reconstruct an identity adapter, rejecting any parameter tensor.

        Raises:
            ValidationFailure: ``arrays`` is non-empty or the dimensions are invalid.
        """
        if not isinstance(arrays, Mapping):
            raise ValidationFailure(
                "adapter arrays must be a mapping of name to array",
                {"value_type": type(arrays).__name__},
            )
        if arrays:
            raise ValidationFailure(
                "an identity adapter must not carry parameter arrays",
                {"tensors": sorted(str(name) for name in arrays)},
            )
        return cls(src_dim=src_dim, dst_dim=dst_dim)


def as_adapter_matrix(
    value: ArrayLike,
    *,
    name: str,
    expected_width: int | None = None,
    min_rows: int = 1,
) -> FloatMatrix:
    """Validate ``value`` as a finite 2-D matrix and return an owned contiguous ``float64`` copy.

    Args:
        value: External array-like operand.
        name: Operand label used in error details.
        expected_width: When given, the column count must equal it.
        min_rows: Minimum accepted row count (1 for inference, 2 for fitting).

    Returns:
        A fresh contiguous ``float64`` matrix of shape ``(n, d)``.

    Raises:
        ValidationFailure: Not convertible, complex, not 2-D, too few rows, empty columns, or
            containing non-finite values.
        CompatibilityError: ``expected_width`` is given and the column count differs
            (``DIM_MISMATCH``).
        ResourceLimitError: The element count exceeds :data:`MAX_ADAPTER_MATRIX_ELEMENTS`.
    """
    resolved_min_rows = require_positive_dim(min_rows, field="min_rows")
    resolved_width: int | None = None
    if expected_width is not None:
        resolved_width = require_positive_dim(expected_width, field="expected_width")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} cannot be converted to a numeric array",
            {"field": name, "error": type(exc).__name__},
        ) from exc
    if np.iscomplexobj(raw):
        raise ValidationFailure(
            f"{name} must be real-valued",
            {"field": name, "dtype": str(raw.dtype)},
        )
    if raw.size > MAX_ADAPTER_MATRIX_ELEMENTS:
        raise ResourceLimitError(
            f"{name} exceeds the adapter matrix element bound",
            {
                "field": name,
                "elements": int(raw.size),
                "max_elements": MAX_ADAPTER_MATRIX_ELEMENTS,
            },
        )
    try:
        matrix = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} cannot be converted to a float64 array",
            {"field": name, "error": type(exc).__name__},
        ) from exc
    if matrix.ndim != _MATRIX_RANK:
        raise ValidationFailure(
            f"{name} must be a two-dimensional matrix",
            {"field": name, "ndim": int(matrix.ndim), "shape": [int(size) for size in raw.shape]},
        )
    rows, columns = matrix.shape
    if rows < resolved_min_rows:
        raise ValidationFailure(
            f"{name} must have at least {resolved_min_rows} rows",
            {"field": name, "rows": int(rows), "min_rows": resolved_min_rows},
        )
    if columns < 1:
        raise ValidationFailure(
            f"{name} must have at least one column",
            {"field": name, "columns": int(columns)},
        )
    if matrix.size > MAX_ADAPTER_MATRIX_ELEMENTS:
        raise ResourceLimitError(
            f"{name} exceeds the adapter matrix element bound",
            {
                "field": name,
                "elements": int(matrix.size),
                "max_elements": MAX_ADAPTER_MATRIX_ELEMENTS,
            },
        )
    if not bool(np.isfinite(matrix).all()):
        raise ValidationFailure(
            f"{name} contains non-finite values",
            {"field": name, "shape": [int(rows), int(columns)]},
        )
    if resolved_width is not None and int(columns) != resolved_width:
        raise CompatibilityError(
            f"{name} width does not match the adapter's declared width",
            {
                "reason": "DIM_MISMATCH",
                "field": name,
                "declared": resolved_width,
                "actual": int(columns),
            },
        )
    return np.ascontiguousarray(matrix)


def as_adapter_vector(
    value: ArrayLike,
    *,
    name: str,
    expected_length: int | None = None,
) -> FloatMatrix:
    """Validate ``value`` as a finite 1-D vector and return it as shape ``(1, d)``.

    Adapter intercepts and centring offsets are vectors, but the serialisation contract is
    matrix-friendly; returning ``(1, d)`` keeps every internal operand two-dimensional.

    Args:
        value: External array-like vector.
        name: Operand label used in error details.
        expected_length: When given, the length must equal it.

    Returns:
        A contiguous ``float64`` array of shape ``(1, n)``.

    Raises:
        ValidationFailure: Not convertible, complex, not 1-D, empty, or non-finite.
        CompatibilityError: ``expected_length`` is given and the length differs.
    """
    resolved_length: int | None = None
    if expected_length is not None:
        resolved_length = require_positive_dim(expected_length, field="expected_length")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} cannot be converted to a numeric array",
            {"field": name, "error": type(exc).__name__},
        ) from exc
    if np.iscomplexobj(raw):
        raise ValidationFailure(
            f"{name} must be real-valued",
            {"field": name, "dtype": str(raw.dtype)},
        )
    if raw.size > MAX_ADAPTER_MATRIX_ELEMENTS:
        raise ResourceLimitError(
            f"{name} exceeds the adapter element bound",
            {
                "field": name,
                "elements": int(raw.size),
                "max_elements": MAX_ADAPTER_MATRIX_ELEMENTS,
            },
        )
    try:
        vector = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} cannot be converted to a float64 array",
            {"field": name, "error": type(exc).__name__},
        ) from exc
    if vector.ndim != _VECTOR_RANK:
        raise ValidationFailure(
            f"{name} must be a one-dimensional vector",
            {"field": name, "ndim": int(vector.ndim), "shape": [int(size) for size in raw.shape]},
        )
    if vector.size < 1:
        raise ValidationFailure(f"{name} must not be empty", {"field": name})
    if resolved_length is not None and int(vector.size) != resolved_length:
        raise CompatibilityError(
            f"{name} length does not match the adapter's declared width",
            {
                "reason": "DIM_MISMATCH",
                "field": name,
                "declared": resolved_length,
                "actual": int(vector.size),
            },
        )
    if not bool(np.isfinite(vector).all()):
        raise ValidationFailure(f"{name} contains non-finite values", {"field": name})
    if vector.size > MAX_ADAPTER_MATRIX_ELEMENTS:
        raise ResourceLimitError(
            f"{name} exceeds the adapter element bound",
            {
                "field": name,
                "elements": int(vector.size),
                "max_elements": MAX_ADAPTER_MATRIX_ELEMENTS,
            },
        )
    return np.ascontiguousarray(vector.reshape(1, -1))


def require_transform_matrix(value: ArrayLike, *, src_dim: int, name: str) -> FloatMatrix:
    """Validate an inference operand against the declared source width.

    Raises:
        CompatibilityError: The width differs (``DIM_MISMATCH``).
        ValidationFailure: The operand is malformed.
    """
    return as_adapter_matrix(value, name=name, expected_width=src_dim, min_rows=1)


def require_fit_pair(
    X: ArrayLike,
    Y: ArrayLike,
    *,
    src_dim: int,
    dst_dim: int,
    name_x: str = "X",
    name_y: str = "Y",
) -> tuple[FloatMatrix, FloatMatrix]:
    """Validate a paired fitting operand against the declared source/destination widths.

    Args:
        X: Source matrix of shape ``(n, src_dim)``.
        Y: Destination matrix of shape ``(n, dst_dim)``.
        src_dim: Declared source width.
        dst_dim: Declared destination width.
        name_x: Label for ``X`` in error details.
        name_y: Label for ``Y`` in error details.

    Returns:
        ``(X, Y)`` as owned contiguous ``float64`` matrices.

    Raises:
        ValidationFailure: Either operand is malformed, finite-checked, or the row counts differ.
        CompatibilityError: Either width differs from its declared value (``DIM_MISMATCH``).
        ResourceLimitError: An operand exceeds the adapter element bound.
    """
    left = as_adapter_matrix(
        X,
        name=name_x,
        expected_width=src_dim,
        min_rows=MIN_FIT_SAMPLES,
    )
    right = as_adapter_matrix(
        Y,
        name=name_y,
        expected_width=dst_dim,
        min_rows=MIN_FIT_SAMPLES,
    )
    if left.shape[0] != right.shape[0]:
        raise ValidationFailure(
            "adapter fitting requires the same number of paired rows",
            {
                "field": "X/Y",
                "x_rows": int(left.shape[0]),
                "y_rows": int(right.shape[0]),
            },
        )
    return left, right


def r2_score(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Return the coefficient of determination ``1 - SS_res / SS_tot``.

    ``SS_tot`` is taken about the target column means, so ``0.0`` is the zero-information
    (mean-predictor) baseline. A constant target with an exact prediction is scored ``1.0``; a
    constant target with any residual is scored ``0.0`` because the ratio is undefined.

    Args:
        predictions: Predicted matrix.
        targets: Reference matrix of the same shape.

    Raises:
        ValidationFailure: The operands differ in shape or are empty.
    """
    predicted, observed = _require_same_shape(predictions, targets)
    residual = float(np.sum(np.square(observed - predicted)))
    total = float(np.sum(np.square(observed - observed.mean(axis=0))))
    if total <= 0.0:
        return 1.0 if residual <= 0.0 else 0.0
    return 1.0 - residual / total


def mean_squared_error(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Return the element-wise mean squared error of two equally shaped matrices.

    Raises:
        ValidationFailure: The operands differ in shape or are empty.
    """
    predicted, observed = _require_same_shape(predictions, targets)
    return float(np.mean(np.square(observed - predicted)))


def mean_cosine_alignment(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Return the mean per-row cosine similarity between two equally shaped matrices.

    A row whose prediction or target has zero norm contributes ``0.0``; the function therefore
    never divides by zero and never returns a NaN. The result is clamped to ``[-1, 1]`` against
    round-off from the floating-point dot products.

    Raises:
        ValidationFailure: The operands differ in shape or are empty.
    """
    predicted, observed = _require_same_shape(predictions, targets)
    predicted_norms = np.linalg.norm(predicted, axis=1)
    observed_norms = np.linalg.norm(observed, axis=1)
    denominator = predicted_norms * observed_norms
    numerator = np.sum(predicted * observed, axis=1)
    valid = denominator > 0.0
    if not bool(np.any(valid)):
        return 0.0
    similarities = numerator[valid] / denominator[valid]
    return float(np.clip(np.mean(similarities), -1.0, 1.0))


def fit_statistics(predictions: ArrayLike, targets: ArrayLike) -> tuple[float, float, float]:
    """Return ``(r2, mse, cosine)`` for a prediction/target pair.

    Raises:
        ValidationFailure: The operands differ in shape or are empty.
    """
    return (
        r2_score(predictions, targets),
        mean_squared_error(predictions, targets),
        mean_cosine_alignment(predictions, targets),
    )


def identity_baseline_r2(X: ArrayLike, Y: ArrayLike) -> float | None:
    """Return the ``R^2`` of the identity mapping ``dst = src``, or ``None`` when inapplicable.

    Following baseline B4 of ``RESEARCH_PROTOCOL.md`` section 8, identity is only defined when the
    source and destination widths agree. A wider or narrower destination yields ``None``, which
    callers report as ``NOT_APPLICABLE`` rather than silently substituting a different baseline.

    Raises:
        ValidationFailure: The operands are malformed or the row counts differ.
    """
    left = as_adapter_matrix(X, name="X", min_rows=1)
    right = as_adapter_matrix(Y, name="Y", min_rows=1)
    if left.shape[0] != right.shape[0]:
        raise ValidationFailure(
            "identity baseline requires paired rows",
            {"field": "X/Y", "x_rows": int(left.shape[0]), "y_rows": int(right.shape[0])},
        )
    if left.shape[1] != right.shape[1]:
        return None
    return r2_score(left, right)


def build_fit_report(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    seed: int,
    parameter_count: int,
    baseline_identity_r2: float | None,
    n_train: int | None = None,
    n_test: int = 0,
) -> AdapterFitReport:
    """Assemble a validated :class:`AdapterFitReport` from predictions and targets.

    ``baseline_delta`` is ``r2 - baseline`` when the identity baseline applies, and ``r2`` against
    the zero-information baseline ``0.0`` when it does not (B4 ``NOT_APPLICABLE``). The report's
    ``n_test`` is zero for a closed-form in-sample report and the internal validation size for the
    MLP; the idempotent held-out report is produced by
    :func:`john_connor.latent_mapping.fitting.fit_adapter`.

    Args:
        predictions: Predictions in destination space.
        targets: Observed destination matrix.
        seed: Explicit seed recorded as evidence.
        parameter_count: Stored scalar count of the fitted adapter.
        baseline_identity_r2: Identity-baseline ``R^2`` or ``None`` when not applicable.
        n_train: Training rows; defaults to the target row count.
        n_test: Held-out or validation rows.

    Raises:
        ValidationFailure: The operands are malformed, the counts are invalid, or the computed
            statistics are not finite.
    """
    predicted, observed = _require_same_shape(predictions, targets)
    r2, mse, cosine = fit_statistics(predicted, observed)
    baseline = 0.0
    if baseline_identity_r2 is not None:
        baseline = _require_finite(baseline_identity_r2, field="baseline_identity_r2")
    rows = int(observed.shape[0])
    resolved_train = rows if n_train is None else require_positive_dim(n_train, field="n_train")
    resolved_test = _require_non_negative_int(n_test, field="n_test")
    for value, label in ((r2, "r2"), (mse, "mse"), (cosine, "cosine")):
        if not math.isfinite(value):
            raise ValidationFailure(
                f"computed {label} is not finite",
                {"field": label, "value": float(value)},
            )
    return AdapterFitReport(
        r2=r2,
        mse=mse,
        cosine=cosine,
        n_train=resolved_train,
        n_test=resolved_test,
        seed=require_seed(seed),
        parameter_count=_require_non_negative_int(parameter_count, field="parameter_count"),
        baseline_delta=r2 - baseline,
    )


def require_positive_dim(value: object, *, field: str) -> int:
    """Return ``value`` as a strictly positive integer dimension.

    Raises:
        ValidationFailure: The value is a boolean, float, string, or non-positive.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    if value < 1:
        raise ValidationFailure(
            f"{field} must be a positive integer",
            {"field": field, "value": value},
        )
    return value


def require_seed(value: object) -> int:
    """Return ``value`` as a non-negative RNG seed.

    Raises:
        ValidationFailure: The value is a boolean, non-integer, or negative.
    """
    resolved = _require_non_negative_int(value, field="seed")
    return resolved


def _require_non_negative_int(value: object, *, field: str) -> int:
    """Return ``value`` as a non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    if value < 0:
        raise ValidationFailure(
            f"{field} must be non-negative",
            {"field": field, "value": value},
        )
    return value


def _require_finite(value: object, *, field: str) -> float:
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


def _require_same_shape(
    predictions: ArrayLike,
    targets: ArrayLike,
) -> tuple[FloatMatrix, FloatMatrix]:
    """Return two validated matrices after asserting equal non-empty shapes."""
    predicted = as_adapter_matrix(predictions, name="predictions", min_rows=1)
    observed = as_adapter_matrix(targets, name="targets", min_rows=1)
    if predicted.shape != observed.shape:
        raise ValidationFailure(
            "predictions and targets must have the same shape",
            {
                "field": "predictions/targets",
                "predictions_shape": [int(size) for size in predicted.shape],
                "targets_shape": [int(size) for size in observed.shape],
            },
        )
    return predicted, observed
