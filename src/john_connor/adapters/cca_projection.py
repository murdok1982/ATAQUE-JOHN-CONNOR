"""CCA-projection adapter: map both sides into a shared canonical subspace (REQ-21).

Canonical correlation analysis finds pairs of directions ``(u_i, v_i)`` that maximize the
correlation between ``X u_i`` and ``Y v_i``. The fitted object is therefore not a map into the
destination *model* width; it is a shared ``k``-dimensional canonical space. This adapter stores
both sides of the fitted pair and exposes three explicit operations:

- :meth:`CCAProjectionAdapter.transform`: ``(X - mean(X)) @ x_weights``, shape ``(n, k)``;
- :meth:`CCAProjectionAdapter.project_target`: ``(Y - mean(Y)) @ y_weights``, shape ``(n, k)``;
- :meth:`CCAProjectionAdapter.reconstruct`: canonical source scores mapped back through the
  destination directions, ``scores @ y_weights.T + mean(Y)``, shape ``(n, dst_dim)``.

``src_dim`` and ``dst_dim`` remain the declared **model** widths, so the artifact binds to the same
model descriptors as every other family (REQ-22, AC-17). The reduced width is the explicit
:attr:`projection_dim`; a consumer that needs a destination-width tensor must call
:meth:`reconstruct` rather than :meth:`transform`. Held-out quality is therefore always measured on
the reconstructed destination tensor, never by comparing a ``k``-wide score with a ``dst_dim``-wide
target.

Serialised layout (``float32``; every stored scalar is counted)::

    x_weights : (src_dim, k)
    y_weights : (dst_dim, k)
    x_mean    : (src_dim,)
    y_mean    : (dst_dim,)
    reconstruction_weights : (k, dst_dim)

The count is ``k * (src_dim + 2*dst_dim) + src_dim + dst_dim``. Centring offsets are stored because
CCA directions are defined on centred operands; dropping them would silently shift every
projection. ``reconstruction_weights`` is the least-squares map from canonical scores back to the
centred destination, so :meth:`CCAProjectionAdapter.reconstruct` is an honest destination-width
prediction rather than a rescaled canonical basis. Fitting uses
:func:`john_connor.representations.metrics.cca` on the training split only.
"""

# ``X``/``Y`` are the operand names fixed by RESEARCH_PROTOCOL.md section 7.
# ruff: noqa: N803

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Final, cast

import numpy as np
from numpy.typing import ArrayLike

from john_connor.adapters.base import AdapterFitReport, FloatArray
from john_connor.adapters.budget import (
    DEFAULT_MAX_PROJECTION_DIM,
    budget_report,
    enforce_budget,
    max_projection_dim,
    projection_parameter_count,
)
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
from john_connor.representations.metrics import CCA_REGULARIZATION_DEFAULT, cca

__all__ = ["CCAProjectionAdapter"]

#: The only accepted rank for a stored direction matrix.
_MATRIX_DIMENSIONS: Final[int] = 2


class CCAProjectionAdapter:
    """Ridge-regularized CCA projection with an explicit reduced width ``k``.

    Args:
        src_dim: Declared source model width.
        dst_dim: Declared destination model width.
        n_components: Canonical pairs ``k``. ``None`` resolves to
            ``min(src_dim, dst_dim, DEFAULT_MAX_PROJECTION_DIM)`` further capped by the parameter
            budget.
        reg: Non-negative ridge added to both within-set covariances.
        seed: Explicit fitting seed recorded in the report (CCA consumes no randomness).
        x_weights: Optional ``(src_dim, k)`` canonical directions.
        y_weights: Optional ``(dst_dim, k)`` canonical directions.
        x_mean: Optional ``(src_dim,)`` source centring offset.
        y_mean: Optional ``(dst_dim,)`` destination centring offset.
        reconstruction_weights: Optional ``(k, dst_dim)`` canonical-to-destination regression.

    Raises:
        AdapterBudgetError: The resolved layout exceeds the hard parameter budget; raised before
            any array is allocated.
        ValidationFailure: A dimension, component count, regulariser, seed or optional array is
            invalid, or ``k`` exceeds ``min(src_dim, dst_dim)``.
        CompatibilityError: A supplied array does not match the declared layout.
    """

    __slots__ = (
        "_dst_dim",
        "_n_components",
        "_reconstruction_weights",
        "_reg",
        "_seed",
        "_src_dim",
        "_x_mean",
        "_x_weights",
        "_y_mean",
        "_y_weights",
    )

    def __init__(
        self,
        src_dim: int,
        dst_dim: int,
        *,
        n_components: int | None = None,
        reg: float = CCA_REGULARIZATION_DEFAULT,
        seed: int = 0,
        x_weights: ArrayLike | None = None,
        y_weights: ArrayLike | None = None,
        x_mean: ArrayLike | None = None,
        y_mean: ArrayLike | None = None,
        reconstruction_weights: ArrayLike | None = None,
    ) -> None:
        src = require_positive_dim(src_dim, field="src_dim")
        dst = require_positive_dim(dst_dim, field="dst_dim")
        resolved_reg = _require_ridge(reg)
        resolved_seed = require_seed(seed)
        provided = (x_weights, y_weights, x_mean, y_mean, reconstruction_weights)
        if any(item is not None for item in provided) and not all(
            item is not None for item in provided
        ):
            raise ValidationFailure(
                "CCA projection arrays must be supplied together",
                {
                    "field": ("x_weights/y_weights/x_mean/y_mean/reconstruction_weights"),
                    "supplied": [
                        name
                        for name, item in zip(
                            (
                                "x_weights",
                                "y_weights",
                                "x_mean",
                                "y_mean",
                                "reconstruction_weights",
                            ),
                            provided,
                            strict=True,
                        )
                        if item is not None
                    ],
                },
            )
        if n_components is None and x_weights is None:
            components = _resolve_components(src, dst)
        elif n_components is None:
            components = require_positive_dim(
                _component_count_from_weights(x_weights, fallback=1),
                field="n_components",
            )
        else:
            components = require_positive_dim(n_components, field="n_components")
        maximum = min(src, dst)
        if components > maximum:
            raise ValidationFailure(
                "CCA component count cannot exceed min(src_dim, dst_dim)",
                {
                    "field": "n_components",
                    "n_components": components,
                    "src_dim": src,
                    "dst_dim": dst,
                    "maximum": maximum,
                },
            )
        enforce_budget(projection_parameter_count(src, dst, components))
        self._src_dim = src
        self._dst_dim = dst
        self._n_components = components
        self._reg = resolved_reg
        self._seed = resolved_seed
        self._x_weights: FloatMatrix | None = None
        self._y_weights: FloatMatrix | None = None
        self._x_mean: FloatMatrix | None = None
        self._y_mean: FloatMatrix | None = None
        self._reconstruction_weights: FloatMatrix | None = None
        if x_weights is not None:
            self._x_weights = _validated_matrix(
                x_weights,
                name="x_weights",
                rows=src,
                columns=components,
            )
            self._y_weights = _validated_matrix(
                cast(ArrayLike, y_weights),
                name="y_weights",
                rows=dst,
                columns=components,
            )
            self._x_mean = _validated_vector(
                cast(ArrayLike, x_mean),
                name="x_mean",
                length=src,
            )
            self._y_mean = _validated_vector(
                cast(ArrayLike, y_mean),
                name="y_mean",
                length=dst,
            )
            self._reconstruction_weights = _validated_matrix(
                cast(ArrayLike, reconstruction_weights),
                name="reconstruction_weights",
                rows=components,
                columns=dst,
            )

    @property
    def adapter_type(self) -> AdapterType:
        """The declarative family of this adapter."""
        return AdapterType.CCA_PROJECTION

    @property
    def src_dim(self) -> int:
        """Declared source model width."""
        return self._src_dim

    @property
    def dst_dim(self) -> int:
        """Declared destination model width."""
        return self._dst_dim

    @property
    def projection_dim(self) -> int:
        """Width ``k`` of the shared canonical space produced by :meth:`transform`."""
        return self._n_components

    @property
    def n_components(self) -> int:
        """Alias of :attr:`projection_dim` (the fitted number of canonical pairs)."""
        return self._n_components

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
        """Stored scalar count of both direction matrices and both centring offsets."""
        return projection_parameter_count(self._src_dim, self._dst_dim, self._n_components)

    @property
    def fitted(self) -> bool:
        """Whether this instance carries fitted parameters."""
        return self._x_weights is not None

    @property
    def x_weights(self) -> FloatMatrix:
        """Canonical source directions of shape ``(src_dim, k)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        return self._require_fitted()["x_weights"]

    @property
    def y_weights(self) -> FloatMatrix:
        """Canonical destination directions of shape ``(dst_dim, k)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        return self._require_fitted()["y_weights"]

    @property
    def x_mean(self) -> FloatMatrix:
        """Source centring offset of shape ``(src_dim,)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        return self._require_fitted()["x_mean"]

    @property
    def y_mean(self) -> FloatMatrix:
        """Destination centring offset of shape ``(dst_dim,)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        return self._require_fitted()["y_mean"]

    @property
    def reconstruction_weights(self) -> FloatMatrix:
        """Least-squares map from canonical scores to destination width, shape ``(k, dst_dim)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        return self._require_fitted()["reconstruction_weights"]

    def fit(self, X: ArrayLike, Y: ArrayLike) -> AdapterFitReport:
        """Fit the canonical directions on ``X -> Y`` and return in-sample evidence.

        Quality is measured on :meth:`reconstruct` (destination width), not on the ``k``-wide
        scores, so ``r2`` is directly comparable with the other adapter families and with B4.

        Raises:
            CompatibilityError: An operand width differs from ``src_dim``/``dst_dim``.
            ValidationFailure: Malformed operands, paired-row mismatch, or a zero-variance block
                (CCA is undefined there).
            ResourceLimitError: An operand exceeds the adapter element bound.
        """
        left, right = require_fit_pair(
            X,
            Y,
            src_dim=self._src_dim,
            dst_dim=self._dst_dim,
        )
        result = cca(left, right, n_components=self._n_components, reg=self._reg)
        resolved_x_weights = np.ascontiguousarray(result.x_weights, dtype=np.float64)
        resolved_y_weights = np.ascontiguousarray(result.y_weights, dtype=np.float64)
        resolved_x_mean = np.ascontiguousarray(left.mean(axis=0), dtype=np.float64)
        resolved_y_mean = np.ascontiguousarray(right.mean(axis=0), dtype=np.float64)
        scores = (left - resolved_x_mean) @ resolved_x_weights
        resolved_reconstruction = np.ascontiguousarray(
            np.linalg.lstsq(scores, right - resolved_y_mean, rcond=None)[0],
            dtype=np.float64,
        )
        self._x_weights = resolved_x_weights
        self._y_weights = resolved_y_weights
        self._x_mean = resolved_x_mean
        self._y_mean = resolved_y_mean
        self._reconstruction_weights = resolved_reconstruction
        return build_fit_report(
            self._reconstruct(left),
            right,
            seed=self._seed,
            parameter_count=self.parameter_count,
            baseline_identity_r2=identity_baseline_r2(left, right),
        )

    def transform(self, X: ArrayLike) -> FloatMatrix:
        """Project ``X`` into the shared canonical space, returning shape ``(n, k)``.

        Raises:
            ValidationFailure: The adapter is unfitted or the operand is malformed.
            CompatibilityError: The operand width differs from ``src_dim`` (``DIM_MISMATCH``).
        """
        matrix = require_transform_matrix(X, src_dim=self._src_dim, name="X")
        fitted = self._require_fitted()
        scores = (matrix - fitted["x_mean"]) @ fitted["x_weights"]
        return np.ascontiguousarray(scores, dtype=np.float64)

    def project_target(self, Y: ArrayLike) -> FloatMatrix:
        """Project destination vectors into the canonical space, returning shape ``(n, k)``.

        Raises:
            ValidationFailure: The adapter is unfitted or the operand is malformed.
            CompatibilityError: The operand width differs from ``dst_dim`` (``DIM_MISMATCH``).
        """
        matrix = require_transform_matrix(Y, src_dim=self._dst_dim, name="Y")
        fitted = self._require_fitted()
        scores = (matrix - fitted["y_mean"]) @ fitted["y_weights"]
        return np.ascontiguousarray(scores, dtype=np.float64)

    def reconstruct(self, X: ArrayLike) -> FloatMatrix:
        """Reconstruct a destination-width tensor from source vectors.

        Raises:
            ValidationFailure: The adapter is unfitted or the operand is malformed.
            CompatibilityError: The operand width differs from ``src_dim`` (``DIM_MISMATCH``).
        """
        matrix = require_transform_matrix(X, src_dim=self._src_dim, name="X")
        return self._reconstruct(matrix)

    def to_arrays(self) -> dict[str, FloatArray]:
        """Return the fitted parameters as contiguous ``float32`` arrays.

        Raises:
            ValidationFailure: The adapter is unfitted.
        """
        fitted = self._require_fitted()
        return {
            "x_weights": np.ascontiguousarray(fitted["x_weights"], dtype=np.float32).copy(),
            "y_weights": np.ascontiguousarray(fitted["y_weights"], dtype=np.float32).copy(),
            "x_mean": np.ascontiguousarray(fitted["x_mean"], dtype=np.float32).copy(),
            "y_mean": np.ascontiguousarray(fitted["y_mean"], dtype=np.float32).copy(),
            "reconstruction_weights": np.ascontiguousarray(
                fitted["reconstruction_weights"],
                dtype=np.float32,
            ).copy(),
        }

    @classmethod
    def from_arrays(
        cls,
        arrays: Mapping[str, FloatArray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> CCAProjectionAdapter:
        """Reconstruct a fitted CCA projection from stored arrays.

        Raises:
            ValidationFailure: The mapping is malformed, missing a tensor or carrying extras.
            CompatibilityError: A tensor shape does not match the declared layout.
        """
        expected = (
            "x_weights",
            "y_weights",
            "x_mean",
            "y_mean",
            "reconstruction_weights",
        )
        if not isinstance(arrays, Mapping):
            raise ValidationFailure(
                "adapter arrays must be a mapping of name to array",
                {"value_type": type(arrays).__name__},
            )
        present = set(arrays)
        if present != set(expected):
            raise ValidationFailure(
                "CCA projection arrays must contain both direction matrices, both means and "
                "the reconstruction regression",
                {
                    "missing": sorted(set(expected) - present),
                    "unexpected": sorted(present - set(expected)),
                },
            )
        return cls(
            src_dim=src_dim,
            dst_dim=dst_dim,
            x_weights=arrays["x_weights"],
            y_weights=arrays["y_weights"],
            x_mean=arrays["x_mean"],
            y_mean=arrays["y_mean"],
            reconstruction_weights=arrays["reconstruction_weights"],
        )

    def report(self) -> dict[str, object]:
        """Return a JSON-serialisable budget and fitting summary."""
        return budget_report(
            AdapterType.CCA_PROJECTION,
            src_dim=self._src_dim,
            dst_dim=self._dst_dim,
            parameter_count=self.parameter_count,
            hidden_dim=self._n_components,
        ).to_dict() | {"reg": self._reg, "seed": self._seed, "fitted": self.fitted}

    def _reconstruct(self, matrix: FloatMatrix) -> FloatMatrix:
        """Map source vectors back to the destination width through the fitted regression."""
        fitted = self._require_fitted()
        scores = (matrix - fitted["x_mean"]) @ fitted["x_weights"]
        predicted = scores @ fitted["reconstruction_weights"] + fitted["y_mean"]
        return np.ascontiguousarray(predicted, dtype=np.float64)

    def _require_fitted(self) -> dict[str, FloatMatrix]:
        """Return the fitted tensors or raise a typed not-fitted failure."""
        if (
            self._x_weights is None
            or self._y_weights is None
            or self._x_mean is None
            or self._y_mean is None
            or self._reconstruction_weights is None
        ):
            raise ValidationFailure(
                "CCA projection adapter is not fitted",
                {"field": "x_weights", "adapter_type": AdapterType.CCA_PROJECTION.value},
            )
        return {
            "x_weights": self._x_weights,
            "y_weights": self._y_weights,
            "x_mean": self._x_mean,
            "y_mean": self._y_mean,
            "reconstruction_weights": self._reconstruction_weights,
        }


def _resolve_components(src_dim: int, dst_dim: int) -> int:
    """Resolve the default canonical component count under the modelling and parameter caps."""
    affordable = max_projection_dim(src_dim, dst_dim)
    return max(1, min(src_dim, dst_dim, DEFAULT_MAX_PROJECTION_DIM, affordable))


def _component_count_from_weights(value: object, *, fallback: int) -> int:
    """Return the column count of a stored ``x_weights`` tensor without trusting its dtype."""
    if value is None:
        return fallback
    array = np.asarray(value)
    if array.ndim != _MATRIX_DIMENSIONS or array.shape[1] < 1:
        raise ValidationFailure(
            "x_weights must be a two-dimensional matrix with at least one component",
            {"field": "x_weights", "shape": [int(size) for size in array.shape]},
        )
    return int(array.shape[1])


def _validated_matrix(
    value: ArrayLike,
    *,
    name: str,
    rows: int,
    columns: int,
) -> FloatMatrix:
    """Validate a direction matrix against the exact declared shape."""
    matrix = as_adapter_matrix(value, name=name, expected_width=columns, min_rows=rows)
    if matrix.shape != (rows, columns):
        raise CompatibilityError(
            f"{name} shape does not match the declared layout",
            {
                "reason": "SHAPE_MISMATCH",
                "field": name,
                "expected": [rows, columns],
                "actual": [int(size) for size in matrix.shape],
            },
        )
    return matrix


def _validated_vector(value: ArrayLike, *, name: str, length: int) -> FloatMatrix:
    """Validate a centring offset against the exact declared length."""
    vector = as_adapter_vector(value, name=name, expected_length=length)
    return np.ascontiguousarray(vector.reshape(length), dtype=np.float64)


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
