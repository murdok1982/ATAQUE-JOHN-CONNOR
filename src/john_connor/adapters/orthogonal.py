"""SVD-Procrustes orthogonal adapter for square representation spaces (REQ-17, REQ-21).

The family is deliberately restricted to ``src_dim == dst_dim``: an orthogonal map preserves
geometry, so it cannot change width. Fitting uses the project's native estimator
:func:`john_connor.representations.metrics.procrustes`, which solves

    R = U Vt   from   Xc^T Yc = U S Vt

and applies the documented reflection policy. The default policy is **proper rotation only**:
when the unconstrained optimum has ``det = -1`` the last left singular vector is negated and the
closest element of ``SO(d)`` is returned. ``allow_reflection=True`` opts into the improper map
explicitly and records it in the fit report; the policy is never inferred from data at load time.

Flags:

- ``with_translation=False`` (default): the stored map is the linear operator alone,
  ``X @ W``. The rotation is still estimated after centring (standard Procrustes); the intercept
  is intentionally dropped, so ``Y = X Q`` is recovered exactly but a destination mean shift is
  not.
- ``with_translation=True``: an intercept of width ``d`` is stored and the map is
  ``X @ W + b`` with ``b = mean(Y) - mean(X) @ W``, matching the centred Procrustes parametrisation.
- ``with_scale=False`` (default): ``W = R`` and ``W.T @ W = I`` / ``det(W) = +1``.
  ``with_scale=True`` multiplies by the non-negative Procrustes scale and absorbs it into ``W``;
  the operator is then orthogonal up to a positive scale and no extra scalar is stored, which keeps
  the parameter count equal to the declared ``d*d (+d)`` layout.

Serialised layout (``float32``): ``weight (d, d)`` plus ``bias (d,)`` when translation is stored.
``transform`` computes in ``float64`` and returns a fresh contiguous ``float64`` array.
"""

# ``X``/``Y`` are the operand names fixed by RESEARCH_PROTOCOL.md section 7.
# ruff: noqa: N803

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from john_connor.adapters.base import AdapterFitReport, FloatArray
from john_connor.adapters.budget import budget_report, enforce_budget, orthogonal_parameter_count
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
from john_connor.representations.metrics import procrustes

__all__ = ["OrthogonalAdapter"]


class OrthogonalAdapter:
    """SVD-Procrustes orthogonal (or scaled/translated) square adapter.

    Args:
        src_dim: Declared source width.
        dst_dim: Declared destination width; must equal ``src_dim``.
        with_scale: Whether the non-negative Procrustes scale is absorbed into the stored map.
        with_translation: Whether an intercept is fitted and stored.
        allow_reflection: Whether improper maps (``det = -1``) are admissible. The default ``False``
            enforces a proper rotation.
        seed: Explicit fitting seed recorded in the report (Procrustes consumes no randomness).
        weight: Optional pre-fitted ``(d, d)`` operator.
        bias: Optional pre-fitted ``(d,)`` intercept; requires ``with_translation=True``.

    Raises:
        CompatibilityError: ``src_dim != dst_dim`` or a supplied array does not match the layout.
        AdapterBudgetError: The declared layout exceeds the parameter budget.
        ValidationFailure: A flag, dimension, seed or optional array is invalid.
    """

    __slots__ = (
        "_allow_reflection",
        "_bias",
        "_dst_dim",
        "_seed",
        "_src_dim",
        "_weight",
        "_with_scale",
        "_with_translation",
    )

    def __init__(
        self,
        src_dim: int,
        dst_dim: int,
        *,
        with_scale: bool = False,
        with_translation: bool = False,
        allow_reflection: bool = False,
        seed: int = 0,
        weight: ArrayLike | None = None,
        bias: ArrayLike | None = None,
    ) -> None:
        src = require_positive_dim(src_dim, field="src_dim")
        dst = require_positive_dim(dst_dim, field="dst_dim")
        if src != dst:
            raise CompatibilityError(
                "an orthogonal adapter requires src_dim == dst_dim",
                {
                    "reason": "DIM_MISMATCH",
                    "adapter_type": AdapterType.ORTHOGONAL.value,
                    "src_dim": src,
                    "dst_dim": dst,
                },
            )
        scaled = _require_bool(with_scale, field="with_scale")
        translated = _require_bool(with_translation, field="with_translation")
        reflected = _require_bool(allow_reflection, field="allow_reflection")
        resolved_seed = require_seed(seed)
        enforce_budget(orthogonal_parameter_count(src, with_translation=translated))
        if bias is not None and not translated:
            raise ValidationFailure(
                "a stored orthogonal intercept requires with_translation=True",
                {"field": "bias", "with_translation": translated},
            )
        if translated and weight is not None and bias is None:
            raise ValidationFailure(
                "with_translation=True requires a fitted bias",
                {"field": "bias", "adapter_type": AdapterType.ORTHOGONAL.value},
            )
        self._src_dim = src
        self._dst_dim = dst
        self._with_scale = scaled
        self._with_translation = translated
        self._allow_reflection = reflected
        self._seed = resolved_seed
        self._weight: FloatMatrix | None = None
        self._bias: FloatMatrix | None = None
        if weight is not None:
            self._weight = _validated_weight(weight, dim=src)
        if bias is not None:
            self._bias = _validated_bias(bias, dim=src)

    @property
    def adapter_type(self) -> AdapterType:
        """The declarative family of this adapter."""
        return AdapterType.ORTHOGONAL

    @property
    def src_dim(self) -> int:
        """Declared source width."""
        return self._src_dim

    @property
    def dst_dim(self) -> int:
        """Declared destination width."""
        return self._dst_dim

    @property
    def with_scale(self) -> bool:
        """Whether fitting absorbs the Procrustes scale."""
        return self._with_scale

    @property
    def with_translation(self) -> bool:
        """Whether an intercept is stored."""
        return self._with_translation

    @property
    def allow_reflection(self) -> bool:
        """Whether improper orthogonal maps are admissible."""
        return self._allow_reflection

    @property
    def seed(self) -> int:
        """Explicit seed recorded by this adapter."""
        return self._seed

    @property
    def parameter_count(self) -> int:
        """Stored scalar count: ``d*d`` plus ``d`` when an intercept is stored."""
        return orthogonal_parameter_count(self._src_dim, with_translation=self._with_translation)

    @property
    def fitted(self) -> bool:
        """Whether this instance carries fitted parameters."""
        return self._weight is not None

    @property
    def weight(self) -> FloatMatrix:
        """The fitted ``(d, d)`` operator (read-only by convention).

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        if self._weight is None:
            raise ValidationFailure(
                "orthogonal adapter is not fitted",
                {"field": "weight", "adapter_type": AdapterType.ORTHOGONAL.value},
            )
        return self._weight

    @property
    def bias(self) -> FloatMatrix:
        """The fitted intercept, or a zero vector when translation is not stored.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        if self._weight is None:
            raise ValidationFailure(
                "orthogonal adapter is not fitted",
                {"field": "bias", "adapter_type": AdapterType.ORTHOGONAL.value},
            )
        if self._bias is None:
            return np.zeros(self._dst_dim, dtype=np.float64)
        return self._bias

    def fit(self, X: ArrayLike, Y: ArrayLike) -> AdapterFitReport:
        """Fit the Procrustes map on ``X -> Y`` and return in-sample evidence.

        The SVD, reflection decision and scale are produced by the native estimator; this method
        only applies the adapter's declared flags and stores the resulting operator atomically.

        Raises:
            CompatibilityError: An operand width differs from ``src_dim``/``dst_dim``.
            ValidationFailure: Malformed operands, paired-row mismatch or a constant source matrix
                (Procrustes is undefined there).
            ResourceLimitError: An operand exceeds the adapter element bound.
        """
        left, right = require_fit_pair(
            X,
            Y,
            src_dim=self._src_dim,
            dst_dim=self._dst_dim,
        )
        result = procrustes(left, right, allow_reflection=self._allow_reflection)
        rotation = np.ascontiguousarray(result.rotation, dtype=np.float64)
        weight = rotation * result.scale if self._with_scale else rotation
        resolved_weight = np.ascontiguousarray(weight, dtype=np.float64)
        if self._with_translation:
            resolved_bias = np.ascontiguousarray(
                result.translation - result.source_mean @ resolved_weight,
                dtype=np.float64,
            )
        else:
            resolved_bias = np.zeros(self._dst_dim, dtype=np.float64)
        self._weight = resolved_weight
        self._bias = resolved_bias
        return build_fit_report(
            self._apply(left),
            right,
            seed=self._seed,
            parameter_count=self.parameter_count,
            baseline_identity_r2=identity_baseline_r2(left, right),
        )

    def transform(self, X: ArrayLike) -> FloatMatrix:
        """Apply the fitted orthogonal map to a batch of source vectors.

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
        arrays: dict[str, FloatArray] = {
            "weight": np.ascontiguousarray(self.weight, dtype=np.float32).copy(),
        }
        if self._with_translation:
            arrays["bias"] = np.ascontiguousarray(self.bias, dtype=np.float32).copy()
        return arrays

    @classmethod
    def from_arrays(
        cls,
        arrays: Mapping[str, FloatArray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> OrthogonalAdapter:
        """Reconstruct a fitted orthogonal adapter from stored arrays.

        The presence of a ``bias`` tensor determines ``with_translation``. The fitted operator is
        used verbatim: a stored scale is already absorbed, so ``with_scale`` is only meaningful at
        fitting time and is left ``False`` here.

        Raises:
            ValidationFailure: The mapping is malformed, missing a tensor or carrying extras.
            CompatibilityError: A tensor shape does not match the declared layout.
        """
        if not isinstance(arrays, Mapping):
            raise ValidationFailure(
                "adapter arrays must be a mapping of name to array",
                {"value_type": type(arrays).__name__},
            )
        present = set(arrays)
        if present not in ({"weight"}, {"weight", "bias"}):
            raise ValidationFailure(
                "orthogonal adapter arrays must contain weight and optionally bias",
                {
                    "missing": sorted({"weight"} - present),
                    "unexpected": sorted(present - {"weight", "bias"}),
                },
            )
        return cls(
            src_dim=src_dim,
            dst_dim=dst_dim,
            with_translation="bias" in present,
            weight=arrays["weight"],
            bias=arrays["bias"] if "bias" in present else None,
        )

    def report(self) -> dict[str, object]:
        """Return a JSON-serialisable budget and fitting summary."""
        return budget_report(
            AdapterType.ORTHOGONAL,
            src_dim=self._src_dim,
            dst_dim=self._dst_dim,
            parameter_count=self.parameter_count,
        ).to_dict() | {
            "with_scale": self._with_scale,
            "with_translation": self._with_translation,
            "allow_reflection": self._allow_reflection,
            "seed": self._seed,
            "fitted": self.fitted,
        }

    def _apply(self, matrix: FloatMatrix) -> FloatMatrix:
        """Apply fitted parameters to an already validated matrix."""
        if self._weight is None:
            raise ValidationFailure(
                "orthogonal adapter is not fitted",
                {"field": "weight", "adapter_type": AdapterType.ORTHOGONAL.value},
            )
        bias = self._bias if self._bias is not None else np.zeros(self._dst_dim)
        prediction = matrix @ self._weight + bias
        return np.ascontiguousarray(prediction, dtype=np.float64)


def _require_bool(value: object, *, field: str) -> bool:
    """Return ``value`` unchanged when it is a real boolean."""
    if not isinstance(value, bool):
        raise ValidationFailure(
            f"{field} must be a boolean",
            {"field": field, "value_type": type(value).__name__},
        )
    return value


def _validated_weight(value: ArrayLike, *, dim: int) -> FloatMatrix:
    """Validate the square operator against the exact declared shape."""
    matrix = as_adapter_matrix(value, name="weight", expected_width=dim, min_rows=dim)
    if matrix.shape != (dim, dim):
        raise CompatibilityError(
            "orthogonal weight shape does not match the declared layout",
            {
                "reason": "SHAPE_MISMATCH",
                "field": "weight",
                "expected": [dim, dim],
                "actual": [int(size) for size in matrix.shape],
            },
        )
    return matrix


def _validated_bias(value: ArrayLike, *, dim: int) -> FloatMatrix:
    """Validate the intercept against the exact declared length."""
    vector = as_adapter_vector(value, name="bias", expected_length=dim)
    return np.ascontiguousarray(vector.reshape(dim), dtype=np.float64)
