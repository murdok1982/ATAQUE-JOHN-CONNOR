"""One-hidden-layer tanh MLP adapter trained deterministically on CPU (REQ-21, AC-18).

The family is a small universal approximator for a nonlinear cross-model map::

    X -> tanh((X - mu) / sigma @ W1 + b1) @ W2 + b2

Training is full-batch Adam written against NumPy only - no PyTorch, no GPU, no background
thread pool, no random global state. Determinism comes from three explicit choices:

1. an injected integer seed drives the initialization and the internal validation split;
2. every epoch is a full-batch deterministic pass (there is no mini-batch shuffle order to vary);
3. the best validation checkpoint is restored and the input/output standardisers are folded into
   ``W1``/``b1`` and ``W2``/``b2`` at the end, so the serialised function is exactly the trained
   function and no moment statistics need to be stored.

The parameter budget is enforced **before** any array is allocated or any epoch runs (AC-18):
``h * (src_dim + dst_dim + 1) + dst_dim`` is computed from the declared widths, checked against
200,000, and refused with :class:`~john_connor.adapters.budget.AdapterBudgetError` naming the count.
The default hidden width is resolved under the same budget and capped at
:data:`~john_connor.adapters.budget.DEFAULT_MAX_HIDDEN_DIM` for CPU predictability.

Serialised layout (``float32``; the exact sum is :meth:`MLPShallowAdapter.parameter_count`)::

    weight_hidden : (src_dim, h)
    bias_hidden   : (h,)
    weight_output : (h, dst_dim)
    bias_output   : (dst_dim,)

``transform`` computes in ``float64`` and returns a fresh contiguous ``float64`` array.
"""

# ``X``/``Y`` are the operand names fixed by RESEARCH_PROTOCOL.md section 7.
# ruff: noqa: N803

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from john_connor.adapters.base import AdapterFitReport, FloatArray
from john_connor.adapters.budget import (
    DEFAULT_MAX_HIDDEN_DIM,
    budget_report,
    enforce_budget,
    max_hidden_dim,
    mlp_parameter_count,
)
from john_connor.adapters.entity import AdapterType
from john_connor.adapters.identity import (
    MAX_ADAPTER_MATRIX_ELEMENTS,
    MIN_FIT_SAMPLES,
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
from john_connor.core.errors import CompatibilityError, ResourceLimitError, ValidationFailure

__all__ = [
    "EARLY_STOP_PATIENCE",
    "GRADIENT_CLIP_NORM",
    "INTERNAL_VALIDATION_FRACTION",
    "LEARNING_RATE",
    "MAX_EPOCHS",
    "MLPShallowAdapter",
]

#: Maximum full-batch Adam epochs. Early stopping normally terminates far earlier.
MAX_EPOCHS: Final[int] = 500

#: Epochs without a strict validation improvement before the best checkpoint is restored.
EARLY_STOP_PATIENCE: Final[int] = 40

#: Adam step size for the standardised problem.
LEARNING_RATE: Final[float] = 0.01

#: Fraction of the provided training rows reserved for the internal early-stopping checkpoint.
INTERNAL_VALIDATION_FRACTION: Final[float] = 0.2

#: Global gradient-norm clip; keeps tanh saturation from causing an Adam overshoot.
GRADIENT_CLIP_NORM: Final[float] = 5.0

#: Ceiling on the largest ``n x max(hidden, dst)`` activation intermediate (4,194,304 elements =
#: 32 MiB of float64 per array). Full-batch Adam holds several such arrays; this bound keeps the CPU
#: profile inside its memory envelope and refuses an oversized request before allocating.
MAX_TRAINING_ACTIVATION_ELEMENTS: Final[int] = MAX_ADAPTER_MATRIX_ELEMENTS // 4

_ADAM_BETA1: Final[float] = 0.9
_ADAM_BETA2: Final[float] = 0.999
_ADAM_EPSILON: Final[float] = 1e-8
_IMPROVEMENT_EPSILON: Final[float] = 1e-12
_STANDARD_DEVIATION_FLOOR: Final[float] = 1e-8
_VALIDATION_SPLIT_SALT: Final[int] = 0x5EED
_MATRIX_DIMENSIONS: Final[int] = 2

type IndexVector = NDArray[np.int64]
type ParameterTuple = tuple[FloatMatrix, FloatMatrix, FloatMatrix, FloatMatrix]


class MLPShallowAdapter:
    """Parameter-budgeted one-hidden-layer tanh MLP (``src_dim`` -> ``dst_dim``).

    Args:
        src_dim: Declared source width.
        dst_dim: Declared destination width.
        hidden_dim: Hidden width ``h``; ``None`` resolves to
            ``min(DEFAULT_MAX_HIDDEN_DIM, max affordable h)``.
        seed: Explicit integer seed for initialization and the internal validation split.
        weight_hidden: Optional ``(src_dim, h)`` first-layer weight.
        bias_hidden: Optional ``(h,)`` first-layer bias.
        weight_output: Optional ``(h, dst_dim)`` second-layer weight.
        bias_output: Optional ``(dst_dim,)`` second-layer bias.

    Raises:
        AdapterBudgetError: The declared layout exceeds the hard parameter budget; raised before
            any parameter array is allocated.
        ValidationFailure: A dimension, seed or optional array is invalid, or an array set is
            incomplete.
        CompatibilityError: A supplied array does not match the declared layout.
    """

    __slots__ = (
        "_bias_hidden",
        "_bias_output",
        "_dst_dim",
        "_hidden_dim",
        "_seed",
        "_src_dim",
        "_weight_hidden",
        "_weight_output",
    )

    def __init__(
        self,
        src_dim: int,
        dst_dim: int,
        hidden_dim: int | None = None,
        *,
        seed: int = 0,
        weight_hidden: ArrayLike | None = None,
        bias_hidden: ArrayLike | None = None,
        weight_output: ArrayLike | None = None,
        bias_output: ArrayLike | None = None,
    ) -> None:
        src = require_positive_dim(src_dim, field="src_dim")
        dst = require_positive_dim(dst_dim, field="dst_dim")
        resolved_seed = require_seed(seed)
        arrays = (weight_hidden, bias_hidden, weight_output, bias_output)
        if any(item is not None for item in arrays) and not all(
            item is not None for item in arrays
        ):
            raise ValidationFailure(
                "MLP parameter arrays must be supplied together",
                {
                    "field": "weight_hidden/bias_hidden/weight_output/bias_output",
                    "supplied": [
                        name
                        for name, item in zip(
                            ("weight_hidden", "bias_hidden", "weight_output", "bias_output"),
                            arrays,
                            strict=True,
                        )
                        if item is not None
                    ],
                },
            )
        if hidden_dim is None and weight_hidden is not None:
            raise ValidationFailure(
                "hidden_dim must be declared when MLP parameter arrays are supplied",
                {"field": "hidden_dim"},
            )
        if hidden_dim is None:
            hidden = min(DEFAULT_MAX_HIDDEN_DIM, max_hidden_dim(src, dst))
        else:
            hidden = require_positive_dim(hidden_dim, field="hidden_dim")
        # Budget first: this is the AC-18 enforcement point and it runs before any allocation.
        enforce_budget(mlp_parameter_count(src, dst, hidden))
        self._src_dim = src
        self._dst_dim = dst
        self._hidden_dim = hidden
        self._seed = resolved_seed
        self._weight_hidden: FloatMatrix | None = None
        self._bias_hidden: FloatMatrix | None = None
        self._weight_output: FloatMatrix | None = None
        self._bias_output: FloatMatrix | None = None
        if weight_hidden is not None:
            self._weight_hidden = _validated_matrix(
                weight_hidden,
                name="weight_hidden",
                shape=(src, hidden),
            )
            self._bias_hidden = _validated_vector(
                cast(ArrayLike, bias_hidden),
                name="bias_hidden",
                length=hidden,
            )
            self._weight_output = _validated_matrix(
                cast(ArrayLike, weight_output),
                name="weight_output",
                shape=(hidden, dst),
            )
            self._bias_output = _validated_vector(
                cast(ArrayLike, bias_output),
                name="bias_output",
                length=dst,
            )

    @property
    def adapter_type(self) -> AdapterType:
        """The declarative family of this adapter."""
        return AdapterType.MLP_SHALLOW

    @property
    def src_dim(self) -> int:
        """Declared source width."""
        return self._src_dim

    @property
    def dst_dim(self) -> int:
        """Declared destination width."""
        return self._dst_dim

    @property
    def hidden_dim(self) -> int:
        """Hidden width ``h`` of the tanh layer."""
        return self._hidden_dim

    @property
    def seed(self) -> int:
        """Explicit seed used by the last fit."""
        return self._seed

    @property
    def parameter_count(self) -> int:
        """Stored scalar count: ``(src*h + h) + (h*dst + dst)``."""
        return mlp_parameter_count(self._src_dim, self._dst_dim, self._hidden_dim)

    @property
    def fitted(self) -> bool:
        """Whether this instance carries fitted parameters."""
        return self._weight_hidden is not None

    @property
    def weight_hidden(self) -> FloatMatrix:
        """First-layer weight of shape ``(src_dim, h)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        self._require_fitted()
        return cast(FloatMatrix, self._weight_hidden)

    @property
    def bias_hidden(self) -> FloatMatrix:
        """First-layer bias of shape ``(h,)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        self._require_fitted()
        return cast(FloatMatrix, self._bias_hidden)

    @property
    def weight_output(self) -> FloatMatrix:
        """Second-layer weight of shape ``(h, dst_dim)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        self._require_fitted()
        return cast(FloatMatrix, self._weight_output)

    @property
    def bias_output(self) -> FloatMatrix:
        """Second-layer bias of shape ``(dst_dim,)``.

        Raises:
            ValidationFailure: The adapter has not been fitted.
        """
        self._require_fitted()
        return cast(FloatMatrix, self._bias_output)

    def fit(self, X: ArrayLike, Y: ArrayLike) -> AdapterFitReport:
        """Train the MLP on ``X -> Y`` and return internal-validation evidence.

        The provided rows are split deterministically into a training part and a small internal
        validation part used only for early stopping and for the returned report. An external
        held-out split remains the caller's responsibility
        (:func:`john_connor.latent_mapping.fitting.fit_adapter`), so the evidence returned here
        cannot leak into a held-out evaluation.

        Raises:
            CompatibilityError: An operand width differs from ``src_dim``/``dst_dim``.
            ValidationFailure: Malformed operands or paired-row mismatch.
            ResourceLimitError: An operand exceeds the adapter element bound.
        """
        left, right = require_fit_pair(
            X,
            Y,
            src_dim=self._src_dim,
            dst_dim=self._dst_dim,
        )
        if left.shape[0] < MIN_FIT_SAMPLES:
            raise ValidationFailure(
                "MLP fitting requires at least two training rows",
                {"field": "X", "rows": int(left.shape[0])},
            )
        activation_elements = left.shape[0] * max(self._hidden_dim, self._dst_dim)
        if activation_elements > MAX_TRAINING_ACTIVATION_ELEMENTS:
            raise ResourceLimitError(
                "MLP training activation would exceed the CPU memory envelope",
                {
                    "rows": int(left.shape[0]),
                    "width": max(self._hidden_dim, self._dst_dim),
                    "elements": activation_elements,
                    "max_elements": MAX_TRAINING_ACTIVATION_ELEMENTS,
                },
            )
        train_index, validation_index = _internal_split(left.shape[0], self._seed)
        training_x = left[train_index]
        training_y = right[train_index]
        validation_x = left[validation_index]
        validation_y = right[validation_index]
        arrays = _train_mlp(
            training_x,
            training_y,
            validation_x,
            validation_y,
            hidden_dim=self._hidden_dim,
            seed=self._seed,
        )
        (
            self._weight_hidden,
            self._bias_hidden,
            self._weight_output,
            self._bias_output,
        ) = arrays
        return build_fit_report(
            self._apply(validation_x),
            validation_y,
            seed=self._seed,
            parameter_count=self.parameter_count,
            baseline_identity_r2=identity_baseline_r2(validation_x, validation_y),
            n_train=int(training_x.shape[0]),
            n_test=int(validation_x.shape[0]),
        )

    def transform(self, X: ArrayLike) -> FloatMatrix:
        """Apply the fitted MLP to a batch of source vectors.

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
        self._require_fitted()
        return {
            "weight_hidden": np.ascontiguousarray(self.weight_hidden, dtype=np.float32).copy(),
            "bias_hidden": np.ascontiguousarray(self.bias_hidden, dtype=np.float32).copy(),
            "weight_output": np.ascontiguousarray(self.weight_output, dtype=np.float32).copy(),
            "bias_output": np.ascontiguousarray(self.bias_output, dtype=np.float32).copy(),
        }

    @classmethod
    def from_arrays(
        cls,
        arrays: Mapping[str, FloatArray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> MLPShallowAdapter:
        """Reconstruct a fitted MLP adapter from stored arrays.

        Raises:
            ValidationFailure: The mapping is malformed, missing a tensor or carrying extras.
            CompatibilityError: A tensor shape does not match the declared layout.
        """
        expected = ("weight_hidden", "bias_hidden", "weight_output", "bias_output")
        if not isinstance(arrays, Mapping):
            raise ValidationFailure(
                "adapter arrays must be a mapping of name to array",
                {"value_type": type(arrays).__name__},
            )
        present = set(arrays)
        if present != set(expected):
            raise ValidationFailure(
                "MLP arrays must contain weight_hidden, bias_hidden, weight_output and bias_output",
                {
                    "missing": sorted(set(expected) - present),
                    "unexpected": sorted(present - set(expected)),
                },
            )
        hidden = _hidden_from_weights(arrays["weight_hidden"])
        return cls(
            src_dim=src_dim,
            dst_dim=dst_dim,
            hidden_dim=hidden,
            weight_hidden=arrays["weight_hidden"],
            bias_hidden=arrays["bias_hidden"],
            weight_output=arrays["weight_output"],
            bias_output=arrays["bias_output"],
        )

    def report(self) -> dict[str, object]:
        """Return a JSON-serialisable budget and fitting summary."""
        return budget_report(
            AdapterType.MLP_SHALLOW,
            src_dim=self._src_dim,
            dst_dim=self._dst_dim,
            parameter_count=self.parameter_count,
            hidden_dim=self._hidden_dim,
        ).to_dict() | {"seed": self._seed, "fitted": self.fitted}

    def _require_fitted(self) -> None:
        """Raise a typed not-fitted failure when any parameter array is absent."""
        if (
            self._weight_hidden is None
            or self._bias_hidden is None
            or self._weight_output is None
            or self._bias_output is None
        ):
            raise ValidationFailure(
                "MLP adapter is not fitted",
                {"field": "weight_hidden", "adapter_type": AdapterType.MLP_SHALLOW.value},
            )

    def _apply(self, matrix: FloatMatrix) -> FloatMatrix:
        """Apply fitted parameters to an already validated matrix."""
        self._require_fitted()
        prediction = _forward(
            matrix,
            cast(FloatMatrix, self._weight_hidden),
            cast(FloatMatrix, self._bias_hidden),
            cast(FloatMatrix, self._weight_output),
            cast(FloatMatrix, self._bias_output),
        )
        return np.ascontiguousarray(prediction, dtype=np.float64)


def _internal_split(rows: int, seed: int) -> tuple[IndexVector, IndexVector]:
    """Return deterministic sorted train/validation index arrays.

    ``rows`` is at least two (enforced by :func:`require_fit_pair`). The validation part is always
    non-empty and the training part always retains at least one row.
    """
    validation_rows = max(1, round(INTERNAL_VALIDATION_FRACTION * rows))
    validation_rows = min(validation_rows, rows - 1)
    permutation = np.random.default_rng([seed, _VALIDATION_SPLIT_SALT]).permutation(rows)
    validation_index = np.sort(permutation[:validation_rows]).astype(np.int64)
    training_index = np.sort(permutation[validation_rows:]).astype(np.int64)
    return np.ascontiguousarray(training_index), np.ascontiguousarray(validation_index)


@dataclass(frozen=True, slots=True)
class _Standardised:
    """Training and validation operands with the train-only standardiser."""

    x: FloatMatrix
    y: FloatMatrix
    validation_x: FloatMatrix
    validation_y: FloatMatrix
    x_mean: FloatMatrix
    x_scale: FloatMatrix
    y_mean: FloatMatrix
    y_scale: FloatMatrix


def _train_mlp(
    X: FloatMatrix,
    Y: FloatMatrix,
    validation_x: FloatMatrix,
    validation_y: FloatMatrix,
    *,
    hidden_dim: int,
    seed: int,
) -> ParameterTuple:
    """Train the network and return folded ``(W1, b1, W2, b2)`` parameters.

    The standardisers are fitted on the training rows only and folded into the affine layers after
    early stopping, so the returned parameters are the complete function and contain no moment
    statistics beyond the declared parameter count.
    """
    data = _standardise(X, Y, validation_x, validation_y)
    parameters = _initial_parameters(
        np.random.default_rng(seed),
        src_dim=int(X.shape[1]),
        hidden_dim=hidden_dim,
        dst_dim=int(Y.shape[1]),
    )
    first_moment, second_moment = _zero_moments(parameters)
    best_parameters = parameters
    best_loss = math.inf
    stale_epochs = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        gradients = _gradients(data.x, data.y, parameters)
        parameters, (first_moment, second_moment) = _adam_update(
            parameters,
            _clip_gradients(gradients),
            first_moment,
            second_moment,
            step=epoch,
        )
        validation_loss = _validation_loss(data.validation_x, data.validation_y, parameters)
        if validation_loss < best_loss - _IMPROVEMENT_EPSILON:
            best_loss = validation_loss
            best_parameters = parameters
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= EARLY_STOP_PATIENCE:
                break
    return _fold(best_parameters, data)


def _standardise(
    X: FloatMatrix,
    Y: FloatMatrix,
    validation_x: FloatMatrix,
    validation_y: FloatMatrix,
) -> _Standardised:
    """Fit the standardiser on the training rows only and apply it to both parts."""
    x_mean = X.mean(axis=0)
    x_scale = _safe_scale(X.std(axis=0))
    y_mean = Y.mean(axis=0)
    y_scale = _safe_scale(Y.std(axis=0))
    return _Standardised(
        x=np.ascontiguousarray((X - x_mean) / x_scale, dtype=np.float64),
        y=np.ascontiguousarray((Y - y_mean) / y_scale, dtype=np.float64),
        validation_x=np.ascontiguousarray((validation_x - x_mean) / x_scale, dtype=np.float64),
        validation_y=np.ascontiguousarray(
            (validation_y - y_mean) / y_scale,
            dtype=np.float64,
        ),
        x_mean=np.ascontiguousarray(x_mean, dtype=np.float64),
        x_scale=np.ascontiguousarray(x_scale, dtype=np.float64),
        y_mean=np.ascontiguousarray(y_mean, dtype=np.float64),
        y_scale=np.ascontiguousarray(y_scale, dtype=np.float64),
    )


def _initial_parameters(
    rng: np.random.Generator,
    *,
    src_dim: int,
    hidden_dim: int,
    dst_dim: int,
) -> ParameterTuple:
    """Draw deterministic Xavier-uniform weights and zero biases."""
    first_limit = math.sqrt(6.0 / float(src_dim + hidden_dim))
    second_limit = math.sqrt(6.0 / float(hidden_dim + dst_dim))
    weight_hidden = np.asarray(
        rng.uniform(-first_limit, first_limit, size=(src_dim, hidden_dim)),
        dtype=np.float64,
    )
    bias_hidden = np.zeros(hidden_dim, dtype=np.float64)
    weight_output = np.asarray(
        rng.uniform(-second_limit, second_limit, size=(hidden_dim, dst_dim)),
        dtype=np.float64,
    )
    bias_output = np.zeros(dst_dim, dtype=np.float64)
    return weight_hidden, bias_hidden, weight_output, bias_output


def _zero_moments(parameters: ParameterTuple) -> tuple[ParameterTuple, ParameterTuple]:
    """Return two zero-initialised Adam moment tuples matching ``parameters``."""
    first = tuple(np.zeros_like(parameter) for parameter in parameters)
    second = tuple(np.zeros_like(parameter) for parameter in parameters)
    return (
        (first[0], first[1], first[2], first[3]),
        (second[0], second[1], second[2], second[3]),
    )


def _gradients(x: FloatMatrix, y: FloatMatrix, parameters: ParameterTuple) -> ParameterTuple:
    """Compute the full-batch MSE gradient of the tanh network."""
    weight_hidden, bias_hidden, weight_output, bias_output = parameters
    activation = np.tanh(x @ weight_hidden + bias_hidden)
    prediction = activation @ weight_output + bias_output
    error = prediction - y
    samples = float(x.shape[0])
    gradient_output = activation.T @ error / samples
    gradient_bias_output = error.mean(axis=0)
    delta = (error @ weight_output.T) * (1.0 - activation * activation)
    gradient_hidden = x.T @ delta / samples
    gradient_bias_hidden = delta.mean(axis=0)
    return gradient_hidden, gradient_bias_hidden, gradient_output, gradient_bias_output


def _validation_loss(x: FloatMatrix, y: FloatMatrix, parameters: ParameterTuple) -> float:
    """Return the mean squared error on the internal validation part."""
    weight_hidden, bias_hidden, weight_output, bias_output = parameters
    prediction = np.tanh(x @ weight_hidden + bias_hidden) @ weight_output + bias_output
    return float(np.mean(np.square(prediction - y)))


def _fold(parameters: ParameterTuple, data: _Standardised) -> ParameterTuple:
    """Fold the standardisers into the affine layers so no moments need to be stored."""
    weight_hidden, bias_hidden, weight_output, bias_output = parameters
    folded_hidden = np.ascontiguousarray(weight_hidden / data.x_scale[:, None], dtype=np.float64)
    folded_bias_hidden = np.ascontiguousarray(
        bias_hidden - (data.x_mean / data.x_scale) @ weight_hidden,
        dtype=np.float64,
    )
    folded_output = np.ascontiguousarray(weight_output * data.y_scale[None, :], dtype=np.float64)
    folded_bias_output = np.ascontiguousarray(
        bias_output * data.y_scale + data.y_mean,
        dtype=np.float64,
    )
    return folded_hidden, folded_bias_hidden, folded_output, folded_bias_output


def _safe_scale(scale: FloatMatrix) -> FloatMatrix:
    """Replace a numerically zero standard deviation with one (constant feature)."""
    return np.where(scale < _STANDARD_DEVIATION_FLOOR, 1.0, scale)


def _clip_gradients(gradients: ParameterTuple) -> ParameterTuple:
    """Clip the global gradient norm while preserving the direction."""
    norm = math.sqrt(sum(float(np.sum(np.square(gradient))) for gradient in gradients))
    if norm <= GRADIENT_CLIP_NORM or norm <= 0.0:
        return gradients
    factor = GRADIENT_CLIP_NORM / norm
    return (
        np.ascontiguousarray(gradients[0] * factor, dtype=np.float64),
        np.ascontiguousarray(gradients[1] * factor, dtype=np.float64),
        np.ascontiguousarray(gradients[2] * factor, dtype=np.float64),
        np.ascontiguousarray(gradients[3] * factor, dtype=np.float64),
    )


def _adam_update(
    parameters: ParameterTuple,
    gradients: ParameterTuple,
    first_moment: ParameterTuple,
    second_moment: ParameterTuple,
    *,
    step: int,
) -> tuple[ParameterTuple, tuple[ParameterTuple, ParameterTuple]]:
    """Apply one full-batch Adam update and return the new parameters and moments."""
    bias_correction_first = 1.0 - _ADAM_BETA1**step
    bias_correction_second = 1.0 - _ADAM_BETA2**step
    updated: list[FloatMatrix] = []
    updated_first: list[FloatMatrix] = []
    updated_second: list[FloatMatrix] = []
    for parameter, gradient, moment, variance in zip(
        parameters,
        gradients,
        first_moment,
        second_moment,
        strict=True,
    ):
        new_moment = _ADAM_BETA1 * moment + (1.0 - _ADAM_BETA1) * gradient
        new_variance = _ADAM_BETA2 * variance + (1.0 - _ADAM_BETA2) * gradient * gradient
        corrected_moment = new_moment / bias_correction_first
        corrected_variance = new_variance / bias_correction_second
        step_size = LEARNING_RATE * corrected_moment / (np.sqrt(corrected_variance) + _ADAM_EPSILON)
        updated.append(np.ascontiguousarray(parameter - step_size, dtype=np.float64))
        updated_first.append(new_moment)
        updated_second.append(new_variance)
    return (
        (updated[0], updated[1], updated[2], updated[3]),
        (
            (updated_first[0], updated_first[1], updated_first[2], updated_first[3]),
            (updated_second[0], updated_second[1], updated_second[2], updated_second[3]),
        ),
    )


def _forward(
    matrix: FloatMatrix,
    weight_hidden: FloatMatrix,
    bias_hidden: FloatMatrix,
    weight_output: FloatMatrix,
    bias_output: FloatMatrix,
) -> FloatMatrix:
    """Evaluate the network on an already validated matrix."""
    activation = np.tanh(matrix @ weight_hidden + bias_hidden)
    prediction = activation @ weight_output + bias_output
    return np.ascontiguousarray(prediction, dtype=np.float64)


def _validated_matrix(
    value: ArrayLike,
    *,
    name: str,
    shape: tuple[int, int],
) -> FloatMatrix:
    """Validate a parameter matrix against the exact declared shape."""
    matrix = as_adapter_matrix(value, name=name, expected_width=shape[1], min_rows=shape[0])
    if matrix.shape != shape:
        raise CompatibilityError(
            f"{name} shape does not match the declared layout",
            {
                "reason": "SHAPE_MISMATCH",
                "field": name,
                "expected": [shape[0], shape[1]],
                "actual": [int(size) for size in matrix.shape],
            },
        )
    return matrix


def _validated_vector(value: ArrayLike, *, name: str, length: int) -> FloatMatrix:
    """Validate a one-dimensional parameter vector against the declared length."""
    vector = as_adapter_vector(value, name=name, expected_length=length)
    return np.ascontiguousarray(vector.reshape(length), dtype=np.float64)


def _hidden_from_weights(value: ArrayLike) -> int:
    """Return the hidden width of a stored ``weight_hidden`` tensor without trusting its dtype."""
    array = np.asarray(value)
    if array.ndim != _MATRIX_DIMENSIONS or array.shape[1] < 1:
        raise ValidationFailure(
            "weight_hidden must be a two-dimensional matrix with at least one hidden unit",
            {"field": "weight_hidden", "shape": [int(size) for size in array.shape]},
        )
    return int(array.shape[1])
