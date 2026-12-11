"""Closed-form affine adapter with an optional ridge stabiliser (REQ-21, AC-16).

The affine family fits ``Y ~ X @ W + b`` by least squares. Fitting centres both operands and
supports the intercept exactly, so the closed-form solution is the textbook ridge regression on
the centred design::

    W = (Xc^T Xc + reg * I)^{-1} Xc^T Yc
    b = mean(Y) - mean(X) @ W

With ``reg = 0`` and a full-rank design the solution is the ordinary least-squares estimator; with
the default ``reg = 1e-6`` it is *ridge*, and the admitted bias is ``O(reg / n)`` in the weights,
which is why AC-16's ``1e-6`` recovery tolerance holds for synthetic noiseless data with hundreds
of rows. The regulariser is a fitting hyper-parameter and is not stored as a parameter.

Serialised layout (``float32`` in the artifact, exact sum = :meth:`parameter_count`)::

    weight : (src_dim, dst_dim)
    bias   : (dst_dim,)

``transform`` computes in ``float64`` and returns a fresh contiguous ``float64`` array. It never
mutates the operand and rejects a wrong width with ``CompatibilityError(reason='DIM_MISMATCH')``
before touching any parameter (AC-17).
"""

# ``X``/``Y`` are the operand names fixed by RESEARCH_PROTOCOL.md section 7.
# ruff: noqa: N803

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from john_connor.adapters.base import AdapterFitReport, FloatArray
from john_connor.adapters.budget import budget_report, enforce_budget
from john_connor.adapters.entity import AdapterType
from john_connor.adapters.identity import (
    FloatMatrix,
    as_adapter_matrix,
    as_adapter_vector,
    build_fit_report,
    identity_baseline_r2,
    require_fit_pair,
    require_positive_dim,
    require_seed,
    require_transform_matrix,
)
from john_connor.core.errors import CompatibilityError, ValidationFailure

__all__ = ["DEFAULT_AFFINE_RIDGE", "AffineAdapter"]

#: Default ridge added to the centred Gram matrix. It is small enough to leave a noiseless linear
#: relationship recoverable within AC-16's ``1e-6`` while keeping a rank-deficient design solvable.
DEFAULT_AFFINE_RIDGE: float = 1e-6


class AffineAdapter:
    """Least-squares affine map ``X @ W + b`` (``src_dim`` -> ``dst_dim``).

    Instances are fitted by :meth:`fit` or reconstructed by :meth:`from_arrays`; an unfitted
    instance cannot transform or serialise parameters. All mutating state is replaced atomically at
    the end of a successful fit, so a failed fit leaves the previous parameters intact.

    Args:
        src_dim: Declared source width.
        dst_dim: Declared destination width.
        reg: Non-negative ridge added to the centred Gram matrix.
        seed: Explicit fitting seed recorded in the report.
        weight: Optional pre-fitted weight of shape ``(src_dim, dst_dim)``.
        bias: Optional pre-fitted intercept of shape ``(dst_dim,)``.

    Raises:
        AdapterBudgetError: ``src_dim * dst_dim + dst_dim`` exceeds the hard budget; raised before
            any array is allocated.
        ValidationFailure: A dimension, the regulariser, the seed or an optional array is invalid.
        CompatibilityError: A supplied array does not match the declared layout.
    """

    __slots__ = ("_bias", "_dst_dim", "_reg", "_seed", "_src_dim", "_weight")

    def __init__(
        self,
        src_dim: int,
        dst_dim: int,
        *,
        reg: float = DEFAULT_AFFINE_RIDGE,
        seed: int = 0,
        weight: ArrayLike | None = None,
        bias: ArrayLike | None = None,
    ) -> None:
        src = require_positive_dim(src_dim, field="src_dim")
        dst = require_positive_dim(dst_dim, field="dst_dim")
        resolved_reg = _require_ridge(reg)
        resolved_seed = require_seed(seed)
        enforce_budget(src * dst + dst)
        self._src_dim = src
        self._dst_dim = dst
        self._reg = resolved_reg
        self._seed = resolved_seed
        self._weight: FloatMatrix | None = None
        self._bias: FloatMatrix | None = None
        if (weight is None) != (bias is None):
            raise ValidationFailure(
                "affine weight and bias must be supplied together",
                {
                    "field": "weight/bias",
                    "has_weight": weight is not None,
                    "has_bias": bias is not None,
                },
            )
        if weight is not None and bias is not None:
            self._weight = _validated_weight(weight, src_dim=src, dst_dim=dst)
            self._bias = _validated_bias(bias, dst_dim=dst)

    @property
    def adapter_type(self) -> AdapterType:
        """The declarative family of this adapter."""
        return AdapterType.AFFINE

    @property
    def src_dim(self) -> int:
        """Declared source width."""
        return self._src_dim

    @property
    def dst_dim(self) -> int:
        """Declared destination width."""
        return self._dst_dim

    @property
    def reg(self) -> float:
        """Ridge value used by the last fit."""
        return self._reg

    @property
    def seed(self) -> int:
        """Explicit seed recorded by this adapter."""
        return self._seed

    @property
    def parameter_count(self) -> int:
        """Stored scalar count: ``src_dim * dst_dim + dst_dim``."""
        return self._src_dim * self._dst_dim + self._dst_dim

    @property
    def fitted(self) -> bool:
        """Whether this instance carries fitted parameters."""
        return self._weight is not None

    @property
    def weight(self) -> FloatMatrix:
        """The fitted weight matrix (read-only by convention).

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        if self._weight is None:
            raise ValidationFailure(
                "affine adapter is not fitted",
                {"field": "weight", "adapter_type": AdapterType.AFFINE.value},
            )
        return self._weight

    @property
    def bias(self) -> FloatMatrix:
        """The fitted intercept vector of shape ``(dst_dim,)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        if self._bias is None:
            raise ValidationFailure(
                "affine adapter is not fitted",
                {"field": "bias", "adapter_type": AdapterType.AFFINE.value},
            )
        return self._bias

    def fit(self, X: ArrayLike, Y: ArrayLike) -> AdapterFitReport:
        """Fit the affine map on ``X -> Y`` and return in-sample evidence.

        Args:
            X: Source matrix of shape ``(n, src_dim)``, at least two rows.
            Y: Destination matrix of shape ``(n, dst_dim)``.

        Returns:
            An :class:`AdapterFitReport` whose ``baseline_delta`` compares the in-sample ``R^2``
            with the identity baseline when the widths agree and with the mean predictor otherwise.

        Raises:
            ValidationFailure: Malformed operands or paired-row mismatch.
            CompatibilityError: A width differs from the declared layout (``DIM_MISMATCH``).
            ResourceLimitError: An operand exceeds the adapter element bound.
        """
        left, right = require_fit_pair(
            X,
            Y,
            src_dim=self._src_dim,
            dst_dim=self._dst_dim,
        )
        weight, bias = self._solve(left, right)
        self._weight = weight
        self._bias = bias
        predictions = self._apply(left)
        return build_fit_report(
            predictions,
            right,
            seed=self._seed,
            parameter_count=self.parameter_count,
            baseline_identity_r2=identity_baseline_r2(left, right),
        )

    def transform(self, X: ArrayLike) -> FloatMatrix:
        """Apply the fitted affine map to a batch of source vectors.

        Raises:
            ValidationFailure: The adapter is unfitted or the operand is malformed.
            CompatibilityError: The operand width differs from ``src_dim`` (``DIM_MISMATCH``).
        """
        matrix = require_transform_matrix(X, src_dim=self._src_dim, name="X")
        return self._apply(matrix)

    def to_arrays(self) -> dict[str, FloatArray]:
        """Return the fitted parameters as contiguous ``float32`` arrays.

        Raises:
            ValidationFailure: The adapter is unfitted.
        """
        weight = self.weight
        bias = self.bias
        return {
            "weight": np.ascontiguousarray(weight, dtype=np.float32).copy(),
            "bias": np.ascontiguousarray(bias, dtype=np.float32).copy(),
        }

    @classmethod
    def from_arrays(
        cls,
        arrays: Mapping[str, FloatArray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> AffineAdapter:
        """Reconstruct a fitted affine adapter from stored arrays.

        Raises:
            ValidationFailure: The mapping is malformed, missing a tensor or carrying extras.
            CompatibilityError: A tensor shape does not match the declared layout.
        """
        entries = _require_entry_mapping(arrays, expected=("weight", "bias"))
        return cls(
            src_dim=src_dim,
            dst_dim=dst_dim,
            weight=entries["weight"],
            bias=entries["bias"],
        )

    def report(self) -> dict[str, object]:
        """Return a JSON-serialisable budget and fitting summary."""
        return budget_report(
            AdapterType.AFFINE,
            src_dim=self._src_dim,
            dst_dim=self._dst_dim,
            parameter_count=self.parameter_count,
        ).to_dict() | {"reg": self._reg, "seed": self._seed, "fitted": self.fitted}

    def _solve(self, left: FloatMatrix, right: FloatMatrix) -> tuple[FloatMatrix, FloatMatrix]:
        """Return the centred ridge least-squares weight and intercept."""
        x_mean = left.mean(axis=0)
        y_mean = right.mean(axis=0)
        centered_x = left - x_mean
        centered_y = right - y_mean
        gram = centered_x.T @ centered_x
        cross = centered_x.T @ centered_y
        try:
            if self._reg > 0.0:
                regularised = gram + self._reg * np.eye(self._src_dim, dtype=np.float64)
                weight = np.linalg.solve(regularised, cross)
            else:
                weight = np.linalg.lstsq(centered_x, centered_y, rcond=None)[0]
        except np.linalg.LinAlgError:
            # A numerically singular design still has a deterministic minimum-norm solution; the
            # fallback never silently shrinks the declared map. ``lstsq`` is rank-revealing and
            # reproducible for a fixed input.
            weight = np.linalg.lstsq(centered_x, centered_y, rcond=None)[0]
        resolved_weight = np.ascontiguousarray(weight, dtype=np.float64)
        resolved_bias = np.ascontiguousarray(y_mean - x_mean @ resolved_weight, dtype=np.float64)
        return resolved_weight, resolved_bias

    def _apply(self, matrix: FloatMatrix) -> FloatMatrix:
        """Apply fitted parameters to an already validated matrix."""
        if self._weight is None or self._bias is None:
            raise ValidationFailure(
                "affine adapter is not fitted",
                {"field": "weight", "adapter_type": AdapterType.AFFINE.value},
            )
        prediction = matrix @ self._weight + self._bias
        return np.ascontiguousarray(prediction, dtype=np.float64)


def _require_ridge(value: object) -> float:
    """Return ``value`` as a finite, non-negative ridge coefficient."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            "reg must be a finite, non-negative number",
            {"field": "reg", "value_type": type(value).__name__},
        )
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValidationFailure(
            "reg must be finite and non-negative",
            {"field": "reg", "value": resolved},
        )
    return resolved


def _validated_weight(value: ArrayLike, *, src_dim: int, dst_dim: int) -> FloatMatrix:
    """Validate an affine weight tensor against the exact declared shape."""
    matrix = as_adapter_matrix(value, name="weight", expected_width=dst_dim, min_rows=src_dim)
    if matrix.shape != (src_dim, dst_dim):
        raise CompatibilityError(
            "affine weight shape does not match the declared layout",
            {
                "reason": "SHAPE_MISMATCH",
                "field": "weight",
                "expected": [src_dim, dst_dim],
                "actual": [int(size) for size in matrix.shape],
            },
        )
    return matrix


def _validated_bias(value: ArrayLike, *, dst_dim: int) -> FloatMatrix:
    """Validate an affine intercept vector against the exact declared length."""
    vector = as_adapter_vector(value, name="bias", expected_length=dst_dim)
    return np.ascontiguousarray(vector.reshape(dst_dim), dtype=np.float64)


def _require_entry_mapping(
    arrays: Mapping[str, FloatArray],
    *,
    expected: tuple[str, ...],
) -> Mapping[str, FloatArray]:
    """Require exactly the expected tensor names in ``arrays``.

    Raises:
        ValidationFailure: The value is not a mapping, a tensor is missing, or an extra tensor is
            present.
    """
    if not isinstance(arrays, Mapping):
        raise ValidationFailure(
            "adapter arrays must be a mapping of name to array",
            {"value_type": type(arrays).__name__},
        )
    present = set(arrays)
    required = set(expected)
    if present != required:
        raise ValidationFailure(
            "adapter array layout does not match the declared family",
            {
                "missing": sorted(required - present),
                "unexpected": sorted(present - required),
            },
        )
    return arrays
