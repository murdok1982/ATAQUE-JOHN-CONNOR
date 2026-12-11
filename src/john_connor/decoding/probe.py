"""Linear/ridge semantic probe over latent features (REQ-24, AC-20).

A *semantic probe* is the simplest falsifiable decoder in this programme: a linear map from an
``d``-dimensional latent vector to one score per candidate symbol, trained with a closed-form
ridge penalty. It exists to answer one question - can a held-out latent vector be mapped to its
generating family better than chance? - and it exposes the rank list plus the calibration summary,
never a bare label (``SPEC.md`` section 0: a decoder's confidence is not ground truth).

Estimator
---------
One-vs-rest ridge regression with an unpenalised intercept, solved in closed form::

    Z      = (X - mean_train) / scale_train          # standardisation fitted on train only
    Zc     = Z - mean(Z),        Yc = onehot(y) - mean(onehot(y))
    B      = (Zc^T Zc + alpha * I)^-1 Zc^T Yc
    b      = mean(Y) - mean(Z) B
    score  = Z B + b

Centering the design and the targets is algebraically identical to augmenting the design with a
column of ones that carries no penalty, so the intercept is never shrunk toward zero (a shrunk
intercept would bias the class priors and corrupt any statement about chance-level accuracy).
``alpha`` penalises only the weight matrix.

Scores become probabilities through a numerically stabilised softmax (row max subtracted before
exponentiation, so no ``exp`` overflow is possible). That softmax is a *reporting* device: it makes
the rank list comparable across rows and lets ``ECE`` be measured, but it does not turn a linear
score into a calibrated posterior. ``decoding.calibration.ece`` exists precisely to quantify that
gap.

Determinism
-----------
There is no randomness anywhere in this module: the solution is the exact closed form, ``predict_*``
is a pure function of the fitted parameters, and two fits on identical input produce identical
weights. ``seed`` is carried in :class:`FitReport` only because every run manifest in this
programme records the seed that produced its numbers, even when the estimator is seed-independent.

Hard boundaries (``SPEC.md`` section 6.5, ``AGENTS.md`` section 4)
-----------------------------------------------------------------
``fit`` rejects a non-2-D design, fewer than two training rows, non-finite values, zero columns,
fewer than one class, more than :data:`MAX_CLASSES` classes, and more than :data:`MAX_FEATURES`
features. A rejected ``fit`` leaves the probe unfitted: every intermediate is computed locally and
state is assigned only after the report has been built. Inference on an unfitted probe raises
:class:`NotFittedError`; inference on a wrongly sized vector raises :class:`DimensionMismatch`.
``defense`` never imports this module (``ARCHITECTURE.md`` section 2.1): a decoder score can never
vote on its own authorization.
"""

# ``X``/``y`` are the notation fixed by ``RESEARCH_PROTOCOL.md`` section 7 and
# ``ARCHITECTURE.md`` section 2.3 (``SemanticDecoder``); renaming the operands to satisfy N803 would
# break the traceability of every formula to its specification.
# ruff: noqa: N803

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt

from john_connor.core.errors import (
    CompatibilityError,
    ConflictError,
    ResourceLimitError,
    ValidationFailure,
)

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_TOP_K",
    "MAX_CLASSES",
    "MAX_FEATURES",
    "MAX_WORKING_ELEMENTS",
    "MIN_TRAIN_ITEMS",
    "DimensionMismatch",
    "FitReport",
    "NotFittedError",
    "RidgeProbe",
    "SemanticDecoder",
    "as_class_labels",
]

#: Ridge penalty used when the caller does not justify another value (dimensionless).
DEFAULT_ALPHA: Final[float] = 1.0

#: Default rank-list depth. Five is the protocol's reported ``top-5`` cut.
DEFAULT_TOP_K: Final[int] = 5

#: A probe needs at least two observations to estimate an intercept and at least one per class.
MIN_TRAIN_ITEMS: Final[int] = 2

#: Widest latent the probe accepts. The subject models are 64-wide; 1024 bounds the ``d x d`` Gram
#: matrix to 8 MiB of float64 before any allocation happens.
MAX_FEATURES: Final[int] = 1024

#: Most classes a single probe may carry. The reported datasets use 12 (SPS-1) and 256 (vocab).
MAX_CLASSES: Final[int] = 4096

#: Working-set ceiling for one design matrix, restating ``SPEC.md`` section 6.5 (2,000,000 elements
#: per payload tensor) for float64 analysis.
MAX_WORKING_ELEMENTS: Final[int] = 2_000_000

FloatMatrix = npt.NDArray[np.float64]
FloatVector = npt.NDArray[np.float64]
IntVector = npt.NDArray[np.int64]

#: The only admissible rank for a design matrix (one row per observation).
_MATRIX_DIMENSIONS: Final[int] = 2


class NotFittedError(ConflictError):
    """The probe was asked to predict or report before :meth:`RidgeProbe.fit` completed."""

    code = "jc.decoding.not_fitted"
    http_status = 409
    title = "Decoder Not Fitted"


class DimensionMismatch(CompatibilityError):  # noqa: N818 - name fixed by ARCHITECTURE.md §2.3
    """An inference matrix does not have the feature width the probe was fitted on."""

    code = "jc.decoding.dimension_mismatch"
    http_status = 422
    title = "Latent Dimension Mismatch"


def _as_matrix(value: object, *, name: str, min_rows: int) -> FloatMatrix:
    """Validate ``value`` as a finite, bounded 2-D ``float64`` matrix and return an owned copy.

    The copy is deliberate: no caller array is ever aliased, so neither the fit nor a prediction can
    mutate the researcher's data (a contract invariant), and later arithmetic cannot write through
    to the caller's buffer.
    """
    try:
        matrix = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} must be a two-dimensional real-valued matrix",
            {"argument": name, "reason": "not convertible to float64"},
        ) from exc
    if matrix.ndim != _MATRIX_DIMENSIONS:
        raise ValidationFailure(
            f"{name} must be a two-dimensional matrix",
            {"argument": name, "ndim": int(matrix.ndim), "shape": list(matrix.shape)},
        )
    rows = int(matrix.shape[0])
    columns = int(matrix.shape[1])
    if rows < min_rows:
        raise ValidationFailure(
            f"{name} must contain at least {min_rows} row(s)",
            {"argument": name, "rows": rows, "minimum": min_rows},
        )
    if columns < 1:
        raise ValidationFailure(
            f"{name} must contain at least one feature column",
            {"argument": name, "columns": columns},
        )
    if columns > MAX_FEATURES:
        raise ResourceLimitError(
            f"{name} declares {columns} features, the ceiling is {MAX_FEATURES}",
            {"argument": name, "columns": columns, "max_features": MAX_FEATURES},
        )
    if rows * columns > MAX_WORKING_ELEMENTS:
        raise ResourceLimitError(
            f"{name} declares {rows * columns} elements, the ceiling is {MAX_WORKING_ELEMENTS}",
            {
                "argument": name,
                "shape": [rows, columns],
                "elements": rows * columns,
                "max_elements": MAX_WORKING_ELEMENTS,
            },
        )
    if not bool(np.isfinite(matrix).all()):
        raise ValidationFailure(
            f"{name} contains a non-finite value",
            {
                "argument": name,
                "non_finite": int(np.count_nonzero(~np.isfinite(matrix))),
                "shape": [rows, columns],
            },
        )
    return matrix


def _labels_from_integer_array(array: npt.NDArray[np.generic], *, name: str) -> IntVector:
    """Widen an integer-typed array to contiguous ``int64`` (rejecting ``uint64`` overflow)."""
    if array.dtype.kind == "u" and int(array.max()) > int(np.iinfo(np.int64).max):
        raise ValidationFailure(
            f"{name} contains a value outside the int64 range",
            {"argument": name, "dtype": str(array.dtype)},
        )
    return np.ascontiguousarray(array, dtype=np.int64)


def _labels_from_float_array(array: npt.NDArray[np.generic], *, name: str) -> IntVector:
    """Accept a float label column only when every value is an exact finite integer."""
    if not bool(np.isfinite(array).all()):
        raise ValidationFailure(
            f"{name} contains a non-finite value",
            {"argument": name, "non_finite": int(np.count_nonzero(~np.isfinite(array)))},
        )
    if bool(np.any(np.abs(array) > 2.0**53)) or bool(np.any(array != np.floor(array))):
        raise ValidationFailure(
            f"{name} must contain exact integers",
            {"argument": name, "reason": "fractional or out-of-range label"},
        )
    return np.ascontiguousarray(array, dtype=np.int64)


def _labels_from_object_array(array: npt.NDArray[np.generic], *, name: str) -> IntVector:
    """Convert an object/string array element by element, rejecting bools and non-integers."""
    labels = np.empty(int(array.size), dtype=np.int64)
    for index, item in enumerate(array.tolist()):
        if isinstance(item, bool):
            raise ValidationFailure(
                f"{name} must contain integers, not booleans",
                {"argument": name, "index": index},
            )
        try:
            labels[index] = operator.index(item)
        except (TypeError, OverflowError) as exc:
            raise ValidationFailure(
                f"{name} must contain integers",
                {"argument": name, "index": index, "value_type": type(item).__name__},
            ) from exc
    return labels


def as_class_labels(
    value: object,
    *,
    name: str = "labels",
    expected_size: int | None = None,
) -> IntVector:
    """Validate ``value`` as a one-dimensional sequence of integer class labels.

    Class labels are integers, never booleans and never fractional: a label is an identity, so
    ``1.5`` or ``True`` is a caller defect rather than something to round or coerce. An integer
    NumPy array is taken as-is (widened to ``int64``); a floating array is accepted only when every
    element is finite and exactly integral, which keeps a label column that travelled through a CSV
    or a JSON round-trip usable without silently truncating anything.

    Args:
        value: Array-like label container (list, tuple, or NumPy array).
        name: Operand label used in error details.
        expected_size: Required number of labels, or ``None`` to accept any non-empty length.

    Returns:
        A new contiguous ``int64`` array of labels, in the caller's order.

    Raises:
        ValidationFailure: Not convertible to an array, not one-dimensional, empty, of the wrong
            length, boolean, non-finite, fractional, outside the ``int64`` range, or containing a
            value that is not an exact integer.
    """
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} must be a one-dimensional sequence of integer labels",
            {"argument": name, "reason": "not convertible to an array"},
        ) from exc
    if array.ndim != 1:
        raise ValidationFailure(
            f"{name} must be one-dimensional",
            {"argument": name, "ndim": int(array.ndim), "shape": list(array.shape)},
        )
    if array.size == 0:
        raise ValidationFailure(
            f"{name} must contain at least one label",
            {"argument": name, "size": 0},
        )
    if expected_size is not None and int(array.size) != expected_size:
        raise ValidationFailure(
            f"{name} must contain exactly {expected_size} labels",
            {"argument": name, "size": int(array.size), "expected": expected_size},
        )
    if array.dtype.kind == "b":
        raise ValidationFailure(
            f"{name} must contain integers, not booleans",
            {"argument": name, "dtype": str(array.dtype)},
        )
    if array.dtype.kind in "iu":
        return _labels_from_integer_array(array, name=name)
    if array.dtype.kind == "f":
        return _labels_from_float_array(array, name=name)
    return _labels_from_object_array(array, name=name)


def _require_top_k(value: object, *, n_classes: int) -> int:
    """Validate a rank-list depth and cap it at the number of classes."""
    if isinstance(value, bool):
        raise ValidationFailure(
            "k must be an integer, not a boolean",
            {"argument": "k", "value_type": "bool"},
        )
    try:
        requested = operator.index(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValidationFailure(
            "k must be an integer",
            {"argument": "k", "value_type": type(value).__name__},
        ) from exc
    if requested < 1:
        raise ValidationFailure(
            "k must be >= 1",
            {"argument": "k", "value": requested, "minimum": 1},
        )
    return min(requested, n_classes)


def _softmax(scores: FloatMatrix) -> FloatMatrix:
    """Row-wise softmax of an already validated finite score matrix.

    The row maximum is subtracted first, so every exponent is ``<= 0`` and the largest term is
    exactly ``1.0``: the result can neither overflow nor divide by zero, and each row sums to one
    within a few ulps.
    """
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


@dataclass(frozen=True, slots=True)
class FitReport:
    """What a completed fit actually produced, recorded for the run manifest.

    Attributes:
        train_accuracy: Argmax accuracy of the fitted probe on its own training split.
        n_train: Number of training rows used.
        n_classes: Number of distinct classes seen in training.
        parameter_count: Free parameters of the fitted map, ``n_classes * (n_features + 1)``.
        alpha: Ridge penalty actually used.
        seed: Seed recorded in the run manifest. The closed form is seed-independent; this field
            documents the run, it does not influence the fit.
    """

    train_accuracy: float
    n_train: int
    n_classes: int
    parameter_count: int
    alpha: float
    seed: int

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.train_accuracy) <= 1.0:
            raise ValidationFailure(
                "train_accuracy must lie in [0, 1]",
                {"field": "train_accuracy", "value": self.train_accuracy},
            )
        if int(self.n_train) < MIN_TRAIN_ITEMS:
            raise ValidationFailure(
                f"n_train must be >= {MIN_TRAIN_ITEMS}",
                {"field": "n_train", "value": self.n_train},
            )
        if int(self.n_classes) < 1:
            raise ValidationFailure(
                "n_classes must be >= 1",
                {"field": "n_classes", "value": self.n_classes},
            )
        if int(self.parameter_count) < 0:
            raise ValidationFailure(
                "parameter_count must be >= 0",
                {"field": "parameter_count", "value": self.parameter_count},
            )
        if not float(self.alpha) > 0.0:
            raise ValidationFailure(
                "alpha must be > 0",
                {"field": "alpha", "value": self.alpha},
            )
        if int(self.seed) < 0:
            raise ValidationFailure(
                "seed must be >= 0",
                {"field": "seed", "value": self.seed},
            )

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON-ready mapping of the report (plain ``int``/``float`` values only)."""
        return {
            "train_accuracy": float(self.train_accuracy),
            "n_train": int(self.n_train),
            "n_classes": int(self.n_classes),
            "parameter_count": int(self.parameter_count),
            "alpha": float(self.alpha),
            "seed": int(self.seed),
        }


class SemanticDecoder(Protocol):
    """Structural contract for a fitted semantic decoder (``ARCHITECTURE.md`` section 2.3).

    Implementations map latent vectors to a rank list of class candidates with scores and always
    expose the calibration summary. Nothing here exposes a label without its score.

    Members:
        fit: Train on ``(X, y)`` and return the report recorded in the run manifest.
        predict_proba: Per-class probabilities for each row, shape ``(n, n_classes)``.
        predict_topk: Ranked *class indices* (positions in ``classes_``) per row, each of length
            ``min(k, n_classes)``.
        parameter_count: Number of free parameters of the fitted map.
        classes_: Class labels in ascending order, as learned during ``fit``.
    """

    def fit(self, X: npt.ArrayLike, y: Sequence[int] | npt.ArrayLike) -> FitReport: ...

    def predict_proba(self, X: npt.ArrayLike) -> FloatMatrix: ...

    def predict_topk(
        self, X: npt.ArrayLike, k: int = DEFAULT_TOP_K
    ) -> tuple[tuple[int, ...], ...]: ...

    @property
    def parameter_count(self) -> int: ...

    @property
    def classes_(self) -> tuple[int, ...]: ...


class RidgeProbe:
    """One-vs-rest ridge probe with a stabilised softmax head (REQ-24, AC-20).

    Args:
        alpha: Ridge penalty; must be finite and strictly positive so the normal equations are
            positive definite and the closed form always has a unique solution.
        standardize: When ``True`` (default) features are standardised with training-split means and
            population standard deviations before the solve. Zero-variance columns are centred but
            never divided by zero.
        seed: Non-negative integer recorded in every :class:`FitReport`. The estimator is
            deterministic, so the seed never changes a weight; it exists for manifest traceability.
    """

    __slots__ = (
        "_alpha",
        "_classes",
        "_coef",
        "_intercept",
        "_mean",
        "_n_features",
        "_report",
        "_scale",
        "_seed",
        "_standardize",
    )

    def __init__(
        self,
        *,
        alpha: float = DEFAULT_ALPHA,
        standardize: bool = True,
        seed: int = 0,
    ) -> None:
        self._alpha = self._require_alpha(alpha)
        if not isinstance(standardize, bool):
            raise ValidationFailure(
                "standardize must be a boolean",
                {"argument": "standardize", "value_type": type(standardize).__name__},
            )
        self._standardize = standardize
        self._seed = self._require_seed(seed)
        self._coef: FloatMatrix | None = None
        self._intercept: FloatVector | None = None
        self._mean: FloatVector | None = None
        self._scale: FloatVector | None = None
        self._classes: IntVector | None = None
        self._n_features: int | None = None
        self._report: FitReport | None = None

    @staticmethod
    def _require_alpha(alpha: object) -> float:
        """Validate the ridge penalty."""
        if isinstance(alpha, bool):
            raise ValidationFailure(
                "alpha must be a number, not a boolean",
                {"argument": "alpha", "value_type": "bool"},
            )
        try:
            penalty = float(alpha)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValidationFailure(
                "alpha must be a real number",
                {"argument": "alpha", "value_type": type(alpha).__name__},
            ) from exc
        if not np.isfinite(penalty) or penalty <= 0.0:
            raise ValidationFailure(
                "alpha must be finite and strictly positive",
                {"argument": "alpha", "value": penalty},
            )
        return penalty

    @staticmethod
    def _require_seed(seed: object) -> int:
        """Validate the manifest seed."""
        if isinstance(seed, bool):
            raise ValidationFailure(
                "seed must be an integer, not a boolean",
                {"argument": "seed", "value_type": "bool"},
            )
        try:
            value = operator.index(seed)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ValidationFailure(
                "seed must be an integer",
                {"argument": "seed", "value_type": type(seed).__name__},
            ) from exc
        if value < 0:
            raise ValidationFailure(
                "seed must be >= 0",
                {"argument": "seed", "value": value},
            )
        return value

    @property
    def alpha(self) -> float:
        """Ridge penalty this probe uses."""
        return self._alpha

    @property
    def seed(self) -> int:
        """Seed recorded in this probe's :class:`FitReport`."""
        return self._seed

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`fit` has completed successfully."""
        return self._coef is not None

    @property
    def fit_report(self) -> FitReport | None:
        """The report from the last successful fit, or ``None`` while unfitted."""
        return self._report

    @property
    def classes_(self) -> tuple[int, ...]:
        """Class labels in ascending order.

        Raises:
            NotFittedError: The probe has not been fitted.
        """
        classes = self._fitted_classes()
        return tuple(int(label) for label in classes)

    @property
    def parameter_count(self) -> int:
        """Number of free parameters: one weight vector and one intercept per class.

        Raises:
            NotFittedError: The probe has not been fitted.
        """
        report = self._fitted_report()
        return report.parameter_count

    @property
    def coef_(self) -> FloatMatrix:
        """Fitted weight matrix of shape ``(n_features, n_classes)``, as an owned copy."""
        coef, _ = self._fitted_parameters()
        return coef.copy()

    @property
    def intercept_(self) -> FloatVector:
        """Fitted intercept vector of length ``n_classes``, as an owned copy."""
        _, intercept = self._fitted_parameters()
        return intercept.copy()

    @property
    def n_features_in_(self) -> int:
        """Feature width the probe was fitted on.

        Raises:
            NotFittedError: The probe has not been fitted.
        """
        if self._n_features is None:
            raise NotFittedError(
                "n_features_in_ is undefined before fit",
                {"attribute": "n_features_in_"},
            )
        return self._n_features

    def _fitted_parameters(self) -> tuple[FloatMatrix, FloatVector]:
        """Return the fitted ``(coef, intercept)`` pair or raise :class:`NotFittedError`."""
        if self._coef is None or self._intercept is None:
            raise NotFittedError(
                "the probe must be fitted before inference",
                {"operation": "predict", "remedy": "call fit(X, y) first"},
            )
        return self._coef, self._intercept

    def _fitted_classes(self) -> IntVector:
        """Return the fitted class labels or raise :class:`NotFittedError`."""
        if self._classes is None:
            raise NotFittedError(
                "classes_ is undefined before fit",
                {"attribute": "classes_"},
            )
        return self._classes

    def _fitted_report(self) -> FitReport:
        """Return the last fit report or raise :class:`NotFittedError`."""
        if self._report is None:
            raise NotFittedError(
                "the probe has no fit report before fit",
                {"attribute": "fit_report"},
            )
        return self._report

    def fit(self, X: npt.ArrayLike, y: Sequence[int] | npt.ArrayLike) -> FitReport:
        """Fit the closed-form ridge map and return its :class:`FitReport`.

        The whole computation is performed on locals; probe state is assigned only after the report
        has been validated, so a rejected or failed fit leaves the probe in its previous state.

        Args:
            X: Design matrix of shape ``(n, d)`` with ``n >= 2`` and ``1 <= d <= MAX_FEATURES``.
            y: One integer class label per row of ``X``.

        Returns:
            The validated :class:`FitReport` for this fit.

        Raises:
            ValidationFailure: ``X`` is not a finite 2-D matrix of sufficient size, ``y`` is not an
                aligned integer label vector, or fewer than one class is present.
            ResourceLimitError: The design or the class count exceeds its ceiling.
        """
        matrix = _as_matrix(X, name="X", min_rows=MIN_TRAIN_ITEMS)
        rows = int(matrix.shape[0])
        features = int(matrix.shape[1])
        labels = as_class_labels(y, name="y", expected_size=rows)

        classes, encoded = np.unique(labels, return_inverse=True)
        n_classes = int(classes.size)
        if n_classes < 1:  # pragma: no cover - as_class_labels already rejects an empty vector
            raise ValidationFailure(
                "y must contain at least one class",
                {"argument": "y", "n_classes": n_classes},
            )
        if n_classes > MAX_CLASSES:
            raise ResourceLimitError(
                f"y declares {n_classes} classes, the ceiling is {MAX_CLASSES}",
                {"argument": "y", "n_classes": n_classes, "max_classes": MAX_CLASSES},
            )

        offset, scale, centered = self._design_statistics(matrix)
        one_hot = np.zeros((rows, n_classes), dtype=np.float64)
        one_hot[np.arange(rows), encoded] = 1.0
        targets = one_hot - one_hot.mean(axis=0)

        gram = centered.T @ centered
        gram[np.diag_indices_from(gram)] += self._alpha
        try:
            coef = np.linalg.solve(gram, centered.T @ targets)
        # ``alpha > 0`` keeps the system positive definite, so this branch is unreachable by
        # contract; it exists so a future change of the penalty cannot fail silently.
        except np.linalg.LinAlgError as exc:  # pragma: no cover - alpha > 0 guarantees a solution
            raise ValidationFailure(  # pragma: no cover - unreachable by contract
                "the ridge normal equations are singular",
                {"alpha": self._alpha, "reason": "unexpected non-positive-definite system"},
            ) from exc
        # The intercept is unpenalised: ``b = mean(Y) - mean(centered) B``. ``mean(centered)`` is
        # zero up to rounding, but using it keeps the formula exact for a refit on any data.
        intercept = one_hot.mean(axis=0) - centered.mean(axis=0) @ coef
        if not bool(np.isfinite(coef).all() and np.isfinite(intercept).all()):
            raise ValidationFailure(  # pragma: no cover - finite input cannot produce inf weights
                "the ridge solution is not finite",
                {"alpha": self._alpha, "shape": list(coef.shape)},
            )

        probabilities = _softmax(centered @ coef + intercept)
        predicted = classes[np.argmax(probabilities, axis=1)]
        accuracy = float(np.mean(predicted == labels))
        report = FitReport(
            train_accuracy=accuracy,
            n_train=rows,
            n_classes=n_classes,
            parameter_count=n_classes * (features + 1),
            alpha=self._alpha,
            seed=self._seed,
        )

        self._coef = np.ascontiguousarray(coef, dtype=np.float64)
        self._intercept = np.ascontiguousarray(intercept, dtype=np.float64)
        self._mean = offset
        self._scale = scale
        self._classes = np.ascontiguousarray(classes, dtype=np.int64)
        self._n_features = features
        self._report = report
        return report

    def _design_statistics(
        self, matrix: FloatMatrix
    ) -> tuple[FloatVector, FloatVector, FloatMatrix]:
        """Return ``(offset, scale, centered_design)`` for the training matrix.

        The returned ``(offset, scale)`` pair is the *effective* affine transform stored on the
        probe: at inference, ``(X - offset) / scale`` reproduces the exact training design,
        including the centering step, so a fit and a prediction can never disagree by a rounding
        residual.
        """
        mean = matrix.mean(axis=0)
        if not self._standardize:
            scale = np.ones_like(mean)
            return mean, scale, matrix - mean
        deviation = matrix.std(axis=0)
        # A constant column carries no information; dividing by zero would. Leave it centred at 0.
        scale = np.where(deviation > 0.0, deviation, 1.0)
        standardized = (matrix - mean) / scale
        center_shift = standardized.mean(axis=0)
        centered = standardized - center_shift
        return mean + center_shift * scale, scale, centered

    def _transform(self, matrix: FloatMatrix) -> FloatMatrix:
        """Apply the training-fitted affine transform to an already validated matrix."""
        if self._mean is None or self._scale is None:  # pragma: no cover - guarded by the caller
            raise NotFittedError(  # pragma: no cover - unreachable after a successful fit
                "the probe must be fitted before inference",
                {"operation": "predict", "remedy": "call fit(X, y) first"},
            )
        return (matrix - self._mean) / self._scale

    def _validated_features(self, X: npt.ArrayLike, *, min_rows: int) -> FloatMatrix:
        """Validate an inference design against the fitted feature width."""
        if self._n_features is None:
            raise NotFittedError(
                "the probe must be fitted before inference",
                {"operation": "predict", "remedy": "call fit(X, y) first"},
            )
        matrix = _as_matrix(X, name="X", min_rows=min_rows)
        columns = int(matrix.shape[1])
        if columns != self._n_features:
            raise DimensionMismatch(
                f"X has {columns} features, the probe was fitted on {self._n_features}",
                {
                    "argument": "X",
                    "columns": columns,
                    "expected": self._n_features,
                },
            )
        return matrix

    def decision_function(self, X: npt.ArrayLike) -> FloatMatrix:
        """Return the raw per-class scores of shape ``(n, n_classes)``.

        Args:
            X: Design matrix of shape ``(n, d)`` with the fitted width ``d``.

        Returns:
            The linear scores ``Z B + b``.

        Raises:
            NotFittedError: The probe has not been fitted.
            DimensionMismatch: ``X`` does not have the fitted feature width.
            ValidationFailure: ``X`` is not a finite 2-D matrix.
            ResourceLimitError: ``X`` exceeds the working-set ceiling.
        """
        coef, intercept = self._fitted_parameters()
        matrix = self._validated_features(X, min_rows=1)
        return self._transform(matrix) @ coef + intercept

    def predict_proba(self, X: npt.ArrayLike) -> FloatMatrix:
        """Return per-class probabilities of shape ``(n, n_classes)``.

        Probabilities come from a row-stabilised softmax over the ridge scores. Every row is
        non-negative and sums to one within floating-point error.

        Args:
            X: Design matrix of shape ``(n, d)`` with the fitted width ``d``.

        Returns:
            A ``float64`` matrix of shape ``(n, n_classes)``.

        Raises:
            NotFittedError: The probe has not been fitted.
            DimensionMismatch: ``X`` does not have the fitted feature width.
            ValidationFailure: ``X`` is not a finite 2-D matrix.
            ResourceLimitError: ``X`` exceeds the working-set ceiling.
        """
        return _softmax(self.decision_function(X))

    def predict_topk(
        self,
        X: npt.ArrayLike,
        k: int = DEFAULT_TOP_K,
    ) -> tuple[tuple[int, ...], ...]:
        """Return the ranked class *indices* for each row of ``X``.

        Each row carries ``min(k, n_classes)`` positions into :attr:`classes_`, ordered by
        descending probability. Ties are broken by ascending class label, so the order is a pure
        function of the probabilities and the label set - never of memory layout.

        Args:
            X: Design matrix of shape ``(n, d)`` with the fitted width ``d``.
            k: Requested depth; must be ``>= 1`` and is capped at the number of classes.

        Returns:
            A tuple with one tuple of class indices per row.

        Raises:
            NotFittedError: The probe has not been fitted.
            DimensionMismatch: ``X`` does not have the fitted feature width.
            ValidationFailure: ``X`` is invalid or ``k < 1``.
        """
        classes = self._fitted_classes()
        depth = _require_top_k(k, n_classes=int(classes.size))
        probabilities = self.predict_proba(X)
        order = np.argsort(-probabilities, axis=1, kind="stable")[:, :depth]
        return tuple(tuple(int(position) for position in row) for row in order)
