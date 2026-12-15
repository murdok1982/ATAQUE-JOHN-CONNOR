"""Per-model reference distribution for anomaly detection (REQ-33, T-01).

A :class:`ReferenceDistribution` is fitted once, offline, on clean representations captured from
the *recipient* model. It stores:

* the column mean and per-dimension standard deviation of the clean sample;
* the PCA basis retained at ``variance_retained``, the full singular spectrum and the residual
  (out-of-subspace) variance;
* the clean norm distribution, the clean spectral-entropy distribution and the five feature
  statistics used to standardize and attribute a score;
* the calibrated feature weights (equal by default).

The file format is plain JSON via :meth:`to_dict` / :meth:`from_dict` and
:meth:`to_json` / :meth:`from_json`. Pickle is never used or accepted. The loader validates the
full schema, every array shape, finiteness, orthonormality of the retained basis, and the
normalization of the spectrum and weights; a hostile reference cannot be smuggled in through the
serialized artifact.

Scoring
-------
``score(vector)`` extracts the five bounded features of
:mod:`john_connor.anomaly_detection.features` and combines them as::

    z_i      = (feature_i - mean_i) / std_i          # standardize on clean data
    excess_i = softplus(z_i - 2) - softplus(-2)      # smooth margin at two sigma
    intensity = sum_i w_i * excess_i ** 2            # w_i equal by default
    score     = 1 - exp(-intensity)                  # bounded in [0, 1]

The score is a monotone, bounded transform of the anomaly intensity. It is **not** a probability:
thresholds are calibrated separately against ``target_fpr`` in
:mod:`john_connor.anomaly_detection.thresholds`, and the achieved false-positive rate is always
reported rather than silently tuned.

Determinism
-----------
Fitting uses a single deterministic SVD and a fixed feature order; no RNG is involved. Two fits on
the same matrix produce identical arrays and identical :meth:`to_dict` payloads.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Self, cast

import numpy as np
import numpy.typing as npt

from john_connor.anomaly_detection.features import (
    _LOG1P_EXP_LIMIT,
    _MIN_VARIANCE,
    _NEGATIVE_SOFTPLUS,
    _ZERO_TOLERANCE,
    FEATURE_COUNT,
    FEATURE_NAMES,
    MAX_FEATURE_VALUE,
    MAX_STANDARDIZED_VALUE,
    SMOOTH_MARGIN,
    AnomalyFeatures,
    ReferenceModel,
    _extraction_context,
    _require_stat_tuple,
    extract_features,
    raw_contributions,
)
from john_connor.core.errors import ValidationFailure
from john_connor.representations.algebra import as_float_matrix
from john_connor.representations.metrics import pca

__all__ = [
    "DEFAULT_REG",
    "DEFAULT_VARIANCE_RETAINED",
    "MIN_REFERENCE_SAMPLES",
    "REFERENCE_SCHEMA_VERSION",
    "ReferenceAnomalyDetector",
    "ReferenceDistribution",
    "score_against",
    "score_features",
    "score_matrix_against",
]

FloatVector = npt.NDArray[np.float64]
FloatMatrix = npt.NDArray[np.float64]

#: Version of the serialized reference schema. A loader refuses any other version.
REFERENCE_SCHEMA_VERSION: Final[int] = 1

#: A reference fitted on fewer clean vectors cannot support a 95% variance decision or a 5% FPR
#: threshold with any finite-sample credibility. The same floor is enforced by threshold
#: calibration.
MIN_REFERENCE_SAMPLES: Final[int] = 20

#: Default fraction of clean variance retained in the PCA subspace.
DEFAULT_VARIANCE_RETAINED: Final[float] = 0.95

#: Default relative ridge added to every eigenvalue of the regularized Mahalanobis metric.
DEFAULT_REG: Final[float] = 1e-6

_FEATURE_STD_FLOOR: Final[float] = 1e-9
_NORM_STD_FLOOR: Final[float] = 1e-9
_ORTHONORMALITY_TOLERANCE: Final[float] = 1e-6
_NORMALIZATION_TOLERANCE: Final[float] = 1e-6
_ZERO_VARIANCE_TOLERANCE: Final[float] = 1e-15
_MIN_RESIDUAL_DIMENSION: Final[int] = 2
_MATRIX_DIMENSIONS: Final[int] = 2
_BOUND_PAIR_LENGTH: Final[int] = 2
_TINY: Final[float] = np.finfo(np.float64).tiny

_REQUIRED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "dimension",
        "n_samples",
        "variance_retained",
        "reg",
        "mean",
        "std",
        "norm_mean",
        "norm_std",
        "components",
        "singular_values",
        "eigenvalues",
        "explained_variance_ratio",
        "residual_variance",
        "residual_dimension",
        "ridge",
        "entropy",
        "eigenvalue_entropy",
        "entropy_normalizer",
        "spectrum",
        "feature_mean",
        "feature_std",
        "bounds",
        "weights",
    }
)


def _finite_vector(values: object, *, field: str, length: int | None = None) -> FloatVector:
    """Coerce a sequence to a finite one-dimensional ``float64`` array."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{field} must be a numeric vector",
            {"field": field, "error": type(exc).__name__},
        ) from exc
    if array.ndim != 1 or array.size < 1:
        raise ValidationFailure(
            f"{field} must be a non-empty vector",
            {"field": field, "shape": list(array.shape)},
        )
    if length is not None and int(array.size) != length:
        raise ValidationFailure(
            f"{field} has the wrong length",
            {"field": field, "expected": length, "actual": int(array.size)},
        )
    if not bool(np.isfinite(array).all()):
        raise ValidationFailure(
            f"{field} must contain only finite values",
            {"field": field},
        )
    return array


def _finite_matrix(values: object, *, field: str) -> FloatMatrix:
    """Coerce a sequence to a finite two-dimensional ``float64`` array."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{field} must be a numeric matrix",
            {"field": field, "error": type(exc).__name__},
        ) from exc
    if array.ndim != _MATRIX_DIMENSIONS or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValidationFailure(
            f"{field} must be a non-empty matrix",
            {"field": field, "shape": list(array.shape)},
        )
    if not bool(np.isfinite(array).all()):
        raise ValidationFailure(
            f"{field} must contain only finite values",
            {"field": field},
        )
    return array


def _non_negative(vector: FloatVector, *, field: str) -> FloatVector:
    """Require every entry of an already finite vector to be non-negative."""
    if bool(np.any(vector < 0.0)):
        raise ValidationFailure(
            f"{field} must be non-negative",
            {"field": field, "minimum": float(vector.min())},
        )
    return vector


def _require_int(value: object, *, field: str, minimum: int) -> int:
    """Validate a plain integer control value (booleans are rejected as type confusion)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "type": type(value).__name__},
        )
    if value < minimum:
        raise ValidationFailure(
            f"{field} must be >= {minimum}",
            {"field": field, "value": value},
        )
    return value


def _require_float(
    value: object,
    *,
    field: str,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_minimum: bool = False,
) -> float:
    """Validate a finite real control value."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValidationFailure(
            f"{field} must be a real number",
            {"field": field, "type": type(value).__name__},
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValidationFailure(
            f"{field} must be finite",
            {"field": field},
        )
    if minimum is not None:
        too_small = number <= minimum if strict_minimum else number < minimum
        if too_small:
            comparator = ">" if strict_minimum else ">="
            raise ValidationFailure(
                f"{field} must be {comparator} {minimum}",
                {"field": field, "value": number},
            )
    if maximum is not None and number > maximum:
        raise ValidationFailure(
            f"{field} must be <= {maximum}",
            {"field": field, "value": number},
        )
    return number


def _tuple_of_floats(values: object, *, field: str, length: int) -> tuple[float, ...]:
    """Validate a fixed-length tuple of finite floats."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValidationFailure(
            f"{field} must be a length-{length} sequence",
            {"field": field, "type": type(values).__name__},
        )
    items = tuple(values)
    if len(items) != length:
        raise ValidationFailure(
            f"{field} must have exactly {length} entries",
            {"field": field, "length": len(items)},
        )
    return tuple(_require_float(item, field=field) for item in items)


def _bounds_tuple(values: object) -> tuple[tuple[float, float], ...]:
    """Validate five ``(low, high)`` feature bounds."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValidationFailure(
            "bounds must be a sequence of (low, high) pairs",
            {"field": "bounds", "type": type(values).__name__},
        )
    items = tuple(values)
    if len(items) != FEATURE_COUNT:
        raise ValidationFailure(
            f"bounds must have exactly {FEATURE_COUNT} entries",
            {"field": "bounds", "length": len(items)},
        )
    parsed: list[tuple[float, float]] = []
    for pair in items:
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence):
            raise ValidationFailure(
                "each bound must be a (low, high) pair",
                {"field": "bounds", "type": type(pair).__name__},
            )
        entries = tuple(pair)
        if len(entries) != _BOUND_PAIR_LENGTH:
            raise ValidationFailure(
                "each bound must have exactly two entries",
                {"field": "bounds", "length": len(entries)},
            )
        low = _require_float(entries[0], field="bounds.low")
        high = _require_float(entries[1], field="bounds.high")
        if high < low:
            raise ValidationFailure(
                "a feature bound must satisfy low <= high",
                {"field": "bounds", "low": low, "high": high},
            )
        parsed.append((low, high))
    return tuple(parsed)


def _normalize_weights(
    weights: Mapping[str, float] | npt.ArrayLike | None,
) -> tuple[float, ...]:
    """Validate and normalize the five feature weights (equal when omitted)."""
    if weights is None:
        return tuple(1.0 / FEATURE_COUNT for _ in FEATURE_NAMES)
    if isinstance(weights, Mapping):
        keys = set(weights)
        expected = set(FEATURE_NAMES)
        if keys != expected:
            raise ValidationFailure(
                "weights require exactly the declared feature names",
                {
                    "field": "weights",
                    "missing": sorted(expected - keys),
                    "unexpected": sorted(keys - expected),
                },
            )
        values = [weights[name] for name in FEATURE_NAMES]
    else:
        try:
            array = np.asarray(weights, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationFailure(
                "weights must be a length-5 numeric sequence",
                {"field": "weights", "error": type(exc).__name__},
            ) from exc
        if array.ndim != 1 or array.size != FEATURE_COUNT:
            raise ValidationFailure(
                "weights must be a length-5 sequence",
                {"field": "weights", "shape": list(array.shape)},
            )
        values = [float(item) for item in array]
    parsed: list[float] = []
    for name, value in zip(FEATURE_NAMES, values, strict=True):
        number = _require_float(value, field=f"weights.{name}", minimum=0.0)
        parsed.append(number)
    total = math.fsum(parsed)
    if not math.isfinite(total) or total <= 0.0:
        raise ValidationFailure(
            "feature weights must have a positive finite sum",
            {"field": "weights", "sum": repr(total)},
        )
    return tuple(value / total for value in parsed)


def _row_signs(matrix: FloatMatrix) -> FloatVector:
    """Return per-row signs making the largest-magnitude entry of each row positive."""
    indices = np.argmax(np.abs(matrix), axis=1)
    picked = np.take_along_axis(matrix, indices[:, None], axis=1)[:, 0]
    signs: FloatVector = np.where(picked < 0.0, -1.0, 1.0)
    return signs


def _spectral_entropy(distribution: FloatVector) -> float:
    """Return the natural-log entropy of a normalized non-negative distribution."""
    positive = distribution[distribution > 0.0]
    if positive.size == 0:
        return 0.0
    return float(-np.sum(positive * np.log(positive)))


@dataclass(frozen=True, slots=True)
class _SpectralFit:
    """Validated spectral summary shared by the fitting and feature-statistics stages."""

    mean: FloatVector
    std: FloatVector
    norm_mean: float
    norm_std: float
    components: FloatMatrix
    singular_values: FloatVector
    eigenvalues: FloatVector
    explained_variance_ratio: FloatVector
    residual_variance: float
    residual_dimension: int
    ridge: float
    entropy: float
    eigenvalue_entropy: float
    entropy_normalizer: float
    spectrum: tuple[float, ...]


def _validate_fit_inputs(
    clean: npt.ArrayLike,
    variance_retained: float,
    reg: float,
    weights: Mapping[str, float] | npt.ArrayLike | None,
) -> tuple[FloatMatrix, float, float, tuple[float, ...]]:
    """Validate the matrix and control parameters of :meth:`ReferenceDistribution.fit`."""
    matrix = as_float_matrix(clean, name="clean")
    n_samples, dimension = matrix.shape
    if n_samples < MIN_REFERENCE_SAMPLES:
        raise ValidationFailure(
            f"a reference needs at least {MIN_REFERENCE_SAMPLES} clean vectors",
            {"field": "clean", "n_samples": n_samples, "minimum": MIN_REFERENCE_SAMPLES},
        )
    retained_fraction = _require_float(
        variance_retained,
        field="variance_retained",
        minimum=0.0,
        maximum=1.0,
        strict_minimum=True,
    )
    ridge_parameter = _require_float(
        reg, field="reg", minimum=0.0, maximum=1.0, strict_minimum=True
    )
    weight_tuple = _normalize_weights(weights)
    if bool(np.all(matrix == matrix[0])):
        raise ValidationFailure(
            "clean vectors must not be constant",
            {"field": "clean", "n_samples": n_samples, "dimension": dimension},
        )
    return matrix, retained_fraction, ridge_parameter, weight_tuple


def _fit_spectrum(
    matrix: FloatMatrix,
    retained_fraction: float,
    ridge_parameter: float,
) -> _SpectralFit:
    """Fit the PCA basis, regularized metric and spectral statistics of the clean sample."""
    _, dimension = matrix.shape
    analysis = pca(matrix)
    total_variance = float(analysis.explained_variance.sum())
    if not math.isfinite(total_variance) or total_variance <= _ZERO_VARIANCE_TOLERANCE:
        raise ValidationFailure(
            "clean vectors have no usable variance",
            {"field": "clean", "total_variance": repr(total_variance)},
        )
    available = int(analysis.components.shape[0])
    cumulative = np.cumsum(analysis.explained_variance_ratio)
    retained = int(np.searchsorted(cumulative, retained_fraction - 1e-12, side="left") + 1)
    retained = min(retained, available)
    if dimension >= _MIN_RESIDUAL_DIMENSION:
        retained = min(retained, dimension - 1)
    retained = max(1, retained)
    components = analysis.components[:retained]
    eigenvalues = analysis.explained_variance
    singular_values = analysis.singular_values
    residual_dimension = dimension - retained
    mean_variance = total_variance / float(dimension)
    ridge = ridge_parameter * mean_variance
    if not math.isfinite(ridge) or ridge <= 0.0:
        ridge = max(ridge_parameter * _TINY, _TINY)

    discarded = eigenvalues[retained:]
    residual_variance = float(discarded.mean()) if discarded.size else 0.0
    residual_variance = max(residual_variance, ridge)
    residual_total = max(
        float(discarded.sum()) if discarded.size else 0.0,
        float(residual_dimension) * ridge,
    )
    spectrum_values = eigenvalues[:retained].copy()
    if residual_dimension > 0:
        spectrum_values = np.concatenate((spectrum_values, np.array([residual_total])))
    spectrum_total = float(spectrum_values.sum())
    if not math.isfinite(spectrum_total) or spectrum_total <= 0.0:
        raise ValidationFailure(
            "clean spectrum is degenerate",
            {"field": "clean", "spectrum_total": repr(spectrum_total)},
        )
    spectrum = spectrum_values / spectrum_total
    eigenvalue_entropy = _spectral_entropy(spectrum)
    bins = int(spectrum.size)
    entropy_normalizer = math.log(float(bins)) if bins > 1 else 0.0

    std = np.asarray(matrix.std(axis=0, ddof=1), dtype=np.float64)
    std = np.maximum(std, math.sqrt(ridge))
    if not bool(np.isfinite(std).all()) or bool(np.any(std <= 0.0)):
        raise ValidationFailure(
            "clean per-dimension dispersion is degenerate",
            {"field": "std"},
        )
    scales = np.max(np.abs(matrix), axis=1)
    safe_scales = np.where(scales > 0.0, scales, 1.0)
    scaled_rows = matrix / safe_scales[:, None]
    norms = scales * np.sqrt(np.einsum("ij,ij->i", scaled_rows, scaled_rows))
    if not bool(np.isfinite(norms).all()):
        raise ValidationFailure(
            "clean norms exceed the numeric range",
            {"field": "clean"},
        )
    norm_mean = float(norms.mean())
    norm_std = float(norms.std(ddof=1))
    norm_std = max(norm_std, _NORM_STD_FLOOR * max(1.0, abs(norm_mean)))
    entropy = _clean_spectral_entropy(matrix, analysis.mean, components, residual_dimension)
    return _SpectralFit(
        mean=analysis.mean,
        std=std,
        norm_mean=norm_mean,
        norm_std=norm_std,
        components=components,
        singular_values=singular_values,
        eigenvalues=eigenvalues,
        explained_variance_ratio=analysis.explained_variance_ratio,
        residual_variance=residual_variance,
        residual_dimension=residual_dimension,
        ridge=ridge,
        entropy=entropy,
        eigenvalue_entropy=eigenvalue_entropy,
        entropy_normalizer=entropy_normalizer,
        spectrum=tuple(float(value) for value in spectrum),
    )


def _apply_feature_statistics(
    matrix: FloatMatrix,
    placeholder: ReferenceDistribution,
) -> ReferenceDistribution:
    """Measure the five features on the clean sample and attach their statistics."""
    n_samples = int(matrix.shape[0])
    feature_rows = np.empty((n_samples, FEATURE_COUNT), dtype=np.float64)
    for index in range(n_samples):
        feature_rows[index] = extract_features(matrix[index], placeholder).values()
    if not bool(np.isfinite(feature_rows).all()):
        raise ValidationFailure(
            "clean features are not finite",
            {"field": "clean"},
        )
    feature_mean = feature_rows.mean(axis=0)
    feature_std = feature_rows.std(axis=0, ddof=1)
    floor = _FEATURE_STD_FLOOR * np.maximum(1.0, np.abs(feature_mean))
    feature_std = np.maximum(feature_std, floor)
    bounds = tuple(
        (float(feature_rows[:, column].min()), float(feature_rows[:, column].max()))
        for column in range(FEATURE_COUNT)
    )
    return replace(
        placeholder,
        feature_mean=tuple(float(value) for value in feature_mean),
        feature_std=tuple(float(value) for value in feature_std),
        bounds=bounds,
    )


@dataclass(frozen=True, slots=True)
class ReferenceDistribution:
    """A fitted, immutable, JSON-serializable reference distribution.

    ``components`` are the retained PCA directions (one per row, sign-canonicalized), and
    ``residual_dimension`` is the dimension of the orthogonal complement. ``spectrum`` is the
    normalized variance distribution used by the spectral-drift feature over ``len(components)``
    retained bins plus one aggregated residual bin when the complement is non-empty.
    """

    mean: FloatVector
    std: FloatVector
    norm_mean: float
    norm_std: float
    components: FloatMatrix
    singular_values: FloatVector
    eigenvalues: FloatVector
    explained_variance_ratio: FloatVector
    residual_variance: float
    residual_dimension: int
    ridge: float
    entropy: float
    eigenvalue_entropy: float
    entropy_normalizer: float
    spectrum: tuple[float, ...]
    feature_mean: tuple[float, ...]
    feature_std: tuple[float, ...]
    bounds: tuple[tuple[float, float], ...]
    weights: tuple[float, ...]
    n_samples: int
    dimension: int
    variance_retained: float
    reg: float

    def __post_init__(self) -> None:  # noqa: PLR0912, PLR0915 - single schema gate
        dimension = _require_int(self.dimension, field="dimension", minimum=1)
        n_samples = _require_int(self.n_samples, field="n_samples", minimum=1)
        mean = _finite_vector(self.mean, field="mean", length=dimension)
        std = _non_negative(_finite_vector(self.std, field="std", length=dimension), field="std")
        if bool(np.any(std <= 0.0)):
            raise ValidationFailure(
                "std must be strictly positive",
                {"field": "std", "minimum": float(std.min())},
            )
        components = _finite_matrix(self.components, field="components")
        if int(components.shape[1]) != dimension:
            raise ValidationFailure(
                "components must have one column per dimension",
                {"field": "components", "shape": list(components.shape), "dimension": dimension},
            )
        retained = int(components.shape[0])
        residual_dimension = _require_int(
            self.residual_dimension, field="residual_dimension", minimum=0
        )
        if residual_dimension != dimension - retained:
            raise ValidationFailure(
                "residual_dimension must equal dimension - retained components",
                {
                    "field": "residual_dimension",
                    "residual_dimension": residual_dimension,
                    "dimension": dimension,
                    "retained": retained,
                },
            )
        singular_values = _non_negative(
            _finite_vector(self.singular_values, field="singular_values"),
            field="singular_values",
        )
        eigenvalues = _non_negative(
            _finite_vector(self.eigenvalues, field="eigenvalues"),
            field="eigenvalues",
        )
        if int(eigenvalues.size) < retained:
            raise ValidationFailure(
                "eigenvalues must cover every retained component",
                {"field": "eigenvalues", "retained": retained, "size": int(eigenvalues.size)},
            )
        if int(singular_values.size) != int(eigenvalues.size):
            raise ValidationFailure(
                "singular_values and eigenvalues must have the same length",
                {
                    "singular_values": int(singular_values.size),
                    "eigenvalues": int(eigenvalues.size),
                },
            )
        explained = _finite_vector(self.explained_variance_ratio, field="explained_variance_ratio")
        if int(explained.size) != int(eigenvalues.size):
            raise ValidationFailure(
                "explained_variance_ratio must match the spectrum length",
                {"explained": int(explained.size), "eigenvalues": int(eigenvalues.size)},
            )
        if bool(np.any((explained < 0.0) | (explained > 1.0))):
            raise ValidationFailure(
                "explained variance ratios must lie in [0, 1]",
                {"field": "explained_variance_ratio"},
            )
        ridge = _require_float(self.ridge, field="ridge", minimum=0.0, strict_minimum=True)
        residual_variance = _require_float(
            self.residual_variance,
            field="residual_variance",
            minimum=0.0,
            strict_minimum=True,
        )
        norm_std = _require_float(self.norm_std, field="norm_std", minimum=0.0, strict_minimum=True)
        norm_mean = _require_float(self.norm_mean, field="norm_mean")
        entropy = _require_float(self.entropy, field="entropy")
        eigenvalue_entropy = _require_float(self.eigenvalue_entropy, field="eigenvalue_entropy")
        entropy_normalizer = _require_float(
            self.entropy_normalizer, field="entropy_normalizer", minimum=0.0
        )
        variance_retained = _require_float(
            self.variance_retained,
            field="variance_retained",
            minimum=0.0,
            maximum=1.0,
            strict_minimum=True,
        )
        reg = _require_float(self.reg, field="reg", minimum=0.0, maximum=1.0, strict_minimum=True)
        spectrum_array = _non_negative(
            _finite_vector(self.spectrum, field="spectrum"), field="spectrum"
        )
        expected_bins = retained + (1 if residual_dimension > 0 else 0)
        if int(spectrum_array.size) != expected_bins:
            raise ValidationFailure(
                "spectrum must have one bin per retained component plus one residual bin",
                {"expected": expected_bins, "actual": int(spectrum_array.size)},
            )
        spectrum_total = float(spectrum_array.sum())
        if (
            not math.isfinite(spectrum_total)
            or abs(spectrum_total - 1.0) > _NORMALIZATION_TOLERANCE
        ):
            raise ValidationFailure(
                "spectrum must sum to one",
                {"field": "spectrum", "sum": repr(spectrum_total)},
            )
        feature_mean = _tuple_of_floats(
            self.feature_mean, field="feature_mean", length=FEATURE_COUNT
        )
        feature_std = _tuple_of_floats(self.feature_std, field="feature_std", length=FEATURE_COUNT)
        if any(value <= 0.0 for value in feature_std):
            raise ValidationFailure(
                "feature_std must be strictly positive",
                {"field": "feature_std"},
            )
        bounds = _bounds_tuple(self.bounds)
        weights = _tuple_of_floats(self.weights, field="weights", length=FEATURE_COUNT)
        if any(value < 0.0 for value in weights):
            raise ValidationFailure(
                "weights must be non-negative",
                {"field": "weights"},
            )
        weight_total = math.fsum(weights)
        if abs(weight_total - 1.0) > _NORMALIZATION_TOLERANCE:
            raise ValidationFailure(
                "weights must sum to one",
                {"field": "weights", "sum": repr(weight_total)},
            )
        if n_samples < MIN_REFERENCE_SAMPLES:
            raise ValidationFailure(
                f"a reference needs at least {MIN_REFERENCE_SAMPLES} clean vectors",
                {"field": "n_samples", "value": n_samples},
            )
        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "n_samples", n_samples)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "singular_values", singular_values)
        object.__setattr__(self, "eigenvalues", eigenvalues)
        object.__setattr__(self, "explained_variance_ratio", explained)
        object.__setattr__(self, "ridge", ridge)
        object.__setattr__(self, "residual_variance", residual_variance)
        object.__setattr__(self, "norm_std", norm_std)
        object.__setattr__(self, "norm_mean", norm_mean)
        object.__setattr__(self, "entropy", entropy)
        object.__setattr__(self, "eigenvalue_entropy", eigenvalue_entropy)
        object.__setattr__(self, "entropy_normalizer", entropy_normalizer)
        object.__setattr__(self, "variance_retained", variance_retained)
        object.__setattr__(self, "reg", reg)
        object.__setattr__(self, "spectrum", tuple(float(value) for value in spectrum_array))
        object.__setattr__(self, "feature_mean", feature_mean)
        object.__setattr__(self, "feature_std", feature_std)
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "weights", weights)

    @classmethod
    def fit(
        cls,
        clean: npt.ArrayLike,
        *,
        variance_retained: float = DEFAULT_VARIANCE_RETAINED,
        reg: float = DEFAULT_REG,
        weights: Mapping[str, float] | npt.ArrayLike | None = None,
    ) -> ReferenceDistribution:
        """Fit a reference distribution from a matrix of clean vectors.

        Args:
            clean: Finite matrix of shape ``(n, d)``, one clean representation per row. At least
                :data:`MIN_REFERENCE_SAMPLES` rows are required; a constant matrix is rejected
                because it has no principal direction and no meaningful variance.
            variance_retained: Fraction of clean variance retained in the PCA subspace, strictly
                inside ``(0, 1]``. At most ``d - 1`` components are retained for ``d >= 2`` so the
                residual subspace is never degenerate.
            reg: Relative ridge in ``(0, 1]`` added to every eigenvalue of the Mahalanobis metric.
            weights: Optional per-feature weights keyed by name or ordered as
                :data:`~john_connor.anomaly_detection.features.FEATURE_NAMES`. Equal weights are
                used by default; weights are normalized to sum to one.

        Returns:
            A fitted :class:`ReferenceDistribution`.

        Raises:
            ValidationFailure: If the clean matrix is invalid, too small, constant, or a control
                parameter is out of range.
            ResourceLimitError: If the clean matrix exceeds the algebra element ceiling.
        """
        matrix, retained_fraction, ridge_parameter, weight_tuple = _validate_fit_inputs(
            clean, variance_retained, reg, weights
        )
        parts = _fit_spectrum(matrix, retained_fraction, ridge_parameter)
        placeholder = cls(
            mean=parts.mean,
            std=parts.std,
            norm_mean=parts.norm_mean,
            norm_std=parts.norm_std,
            components=parts.components,
            singular_values=parts.singular_values,
            eigenvalues=parts.eigenvalues,
            explained_variance_ratio=parts.explained_variance_ratio,
            residual_variance=parts.residual_variance,
            residual_dimension=parts.residual_dimension,
            ridge=parts.ridge,
            entropy=parts.entropy,
            eigenvalue_entropy=parts.eigenvalue_entropy,
            entropy_normalizer=parts.entropy_normalizer,
            spectrum=parts.spectrum,
            feature_mean=(0.0,) * FEATURE_COUNT,
            feature_std=(1.0,) * FEATURE_COUNT,
            bounds=((0.0, 0.0),) * FEATURE_COUNT,
            weights=weight_tuple,
            n_samples=int(matrix.shape[0]),
            dimension=int(matrix.shape[1]),
            variance_retained=retained_fraction,
            reg=ridge_parameter,
        )
        return _apply_feature_statistics(matrix, placeholder)

    def score(self, vector: npt.ArrayLike) -> float:
        """Return the bounded anomaly score of ``vector`` against this reference.

        The score is ``1 - exp(-intensity)`` in ``[0, 1]``. It is deterministic and never mutates
        the reference.

        Raises:
            ValidationFailure: If the vector is non-finite or has the wrong dimension.
        """
        return score_against(vector, self)

    def score_features(self, features: AnomalyFeatures) -> float:
        """Score an already extracted feature vector (useful for batched pipelines)."""
        return score_features(features, self)

    def score_many(self, vectors: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Score a bounded matrix of vectors against this reference in one validated pass.

        Equivalent to calling :meth:`score` per row, but the reference context and feature
        statistics are validated once, which keeps the 512-vector payload budget (SPEC section 6.4).
        """
        return score_matrix_against(vectors, self)

    def contributions(self, features: AnomalyFeatures) -> tuple[float, ...]:
        """Return the calibrated raw intensity contributions of ``features``."""
        return raw_contributions(features, self)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dict at full float precision."""
        return {
            "schema_version": REFERENCE_SCHEMA_VERSION,
            "dimension": int(self.dimension),
            "n_samples": int(self.n_samples),
            "variance_retained": float(self.variance_retained),
            "reg": float(self.reg),
            "mean": [float(value) for value in self.mean],
            "std": [float(value) for value in self.std],
            "norm_mean": float(self.norm_mean),
            "norm_std": float(self.norm_std),
            "components": [[float(value) for value in row] for row in self.components],
            "singular_values": [float(value) for value in self.singular_values],
            "eigenvalues": [float(value) for value in self.eigenvalues],
            "explained_variance_ratio": [float(value) for value in self.explained_variance_ratio],
            "residual_variance": float(self.residual_variance),
            "residual_dimension": int(self.residual_dimension),
            "ridge": float(self.ridge),
            "entropy": float(self.entropy),
            "eigenvalue_entropy": float(self.eigenvalue_entropy),
            "entropy_normalizer": float(self.entropy_normalizer),
            "spectrum": [float(value) for value in self.spectrum],
            "feature_mean": [float(value) for value in self.feature_mean],
            "feature_std": [float(value) for value in self.feature_std],
            "bounds": [[float(low), float(high)] for low, high in self.bounds],
            "weights": [float(value) for value in self.weights],
        }

    def to_json(self) -> str:
        """Serialize the reference to canonical JSON (sorted keys, no NaN/Infinity)."""
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )

    @classmethod
    def from_dict(cls, payload: object) -> Self:
        """Load and strictly validate a reference from a JSON-compatible dict.

        Every key is required, unknown keys are rejected, arrays must have consistent shapes, the
        retained basis must be orthonormal, and the spectrum/weights must be normalized.

        Raises:
            ValidationFailure: If the payload is not a valid version-1 reference.
        """
        if not isinstance(payload, Mapping):
            raise ValidationFailure(
                "a serialized reference must be a mapping",
                {"field": "reference", "type": type(payload).__name__},
            )
        keys = set(payload)
        if keys != _REQUIRED_KEYS:
            raise ValidationFailure(
                "serialized reference has missing or unexpected keys",
                {
                    "field": "reference",
                    "missing": sorted(_REQUIRED_KEYS - keys),
                    "unexpected": sorted(keys - _REQUIRED_KEYS),
                },
            )
        version = payload["schema_version"]
        if version != REFERENCE_SCHEMA_VERSION:
            raise ValidationFailure(
                "unsupported reference schema version",
                {"field": "schema_version", "value": repr(version)},
            )
        dimension = _require_int(payload["dimension"], field="dimension", minimum=1)
        n_samples = _require_int(
            payload["n_samples"], field="n_samples", minimum=MIN_REFERENCE_SAMPLES
        )
        retained_fraction = _require_float(
            payload["variance_retained"],
            field="variance_retained",
            minimum=0.0,
            maximum=1.0,
            strict_minimum=True,
        )
        reg = _require_float(
            payload["reg"], field="reg", minimum=0.0, maximum=1.0, strict_minimum=True
        )
        mean = _finite_vector(payload["mean"], field="mean", length=dimension)
        std = _non_negative(
            _finite_vector(payload["std"], field="std", length=dimension), field="std"
        )
        components = _finite_matrix(payload["components"], field="components")
        singular_values = _non_negative(
            _finite_vector(payload["singular_values"], field="singular_values"),
            field="singular_values",
        )
        eigenvalues = _non_negative(
            _finite_vector(payload["eigenvalues"], field="eigenvalues"),
            field="eigenvalues",
        )
        explained = _finite_vector(
            payload["explained_variance_ratio"], field="explained_variance_ratio"
        )
        _validate_components(components, dimension=dimension)
        reference = cls(
            mean=mean,
            std=std,
            norm_mean=_require_float(payload["norm_mean"], field="norm_mean"),
            norm_std=_require_float(
                payload["norm_std"], field="norm_std", minimum=0.0, strict_minimum=True
            ),
            components=components,
            singular_values=singular_values,
            eigenvalues=eigenvalues,
            explained_variance_ratio=explained,
            residual_variance=_require_float(
                payload["residual_variance"],
                field="residual_variance",
                minimum=0.0,
                strict_minimum=True,
            ),
            residual_dimension=_require_int(
                payload["residual_dimension"], field="residual_dimension", minimum=0
            ),
            ridge=_require_float(payload["ridge"], field="ridge", minimum=0.0, strict_minimum=True),
            entropy=_require_float(payload["entropy"], field="entropy"),
            eigenvalue_entropy=_require_float(
                payload["eigenvalue_entropy"], field="eigenvalue_entropy"
            ),
            entropy_normalizer=_require_float(
                payload["entropy_normalizer"], field="entropy_normalizer", minimum=0.0
            ),
            spectrum=tuple(
                float(value)
                for value in _non_negative(
                    _finite_vector(payload["spectrum"], field="spectrum"), field="spectrum"
                )
            ),
            feature_mean=cast(tuple[float, ...], payload["feature_mean"]),
            feature_std=cast(tuple[float, ...], payload["feature_std"]),
            bounds=cast(tuple[tuple[float, float], ...], payload["bounds"]),
            weights=cast(tuple[float, ...], payload["weights"]),
            n_samples=n_samples,
            dimension=dimension,
            variance_retained=retained_fraction,
            reg=reg,
        )
        return reference

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Load a reference from a JSON string.

        Raises:
            ValidationFailure: If the text is not valid JSON or not a valid reference payload.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValidationFailure(
                "a serialized reference must be a non-empty JSON string",
                {"field": "reference"},
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValidationFailure(
                "reference JSON is malformed",
                {"field": "reference", "line": exc.lineno, "column": exc.colno},
            ) from exc
        return cls.from_dict(payload)

    def save(self, path: str | Path) -> Path:
        """Write the reference to ``path`` as canonical JSON and return the resolved path."""
        target = Path(path)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read and validate a reference from a JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def _validate_components(components: FloatMatrix, *, dimension: int) -> None:
    """Validate the shape and orthonormality of a deserialized PCA basis."""
    if int(components.shape[1]) != dimension:
        raise ValidationFailure(
            "components must have one column per dimension",
            {"field": "components", "shape": list(components.shape), "dimension": dimension},
        )
    gram = components @ components.T
    if gram.shape != (components.shape[0], components.shape[0]):
        raise ValidationFailure(
            "components basis has an inconsistent grammar",
            {"field": "components", "shape": list(components.shape)},
        )
    if not bool(np.allclose(gram, np.eye(components.shape[0]), atol=_ORTHONORMALITY_TOLERANCE)):
        raise ValidationFailure(
            "components must be orthonormal",
            {"field": "components", "tolerance": _ORTHONORMALITY_TOLERANCE},
        )


def _clean_spectral_entropy(
    matrix: FloatMatrix,
    mean: FloatVector,
    components: FloatMatrix,
    residual_dimension: int,
) -> float:
    """Mean per-vector spectral entropy of the clean sample.

    The computation is performed on a globally scaled centred matrix so that extreme finite input
    cannot overflow the energy reduction; the energy fractions are scale-invariant.
    """
    centered = matrix - mean
    scale = float(np.max(np.abs(centered))) if centered.size else 0.0
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0
    scaled = centered / scale
    coefficients = scaled @ components.T
    if not bool(np.isfinite(coefficients).all()):
        raise ValidationFailure(
            "clean projection overflowed",
            {"field": "clean"},
        )
    retained_energy = np.einsum("ij,ij->i", coefficients, coefficients)
    total_energy = np.einsum("ij,ij->i", scaled, scaled)
    residual_energy = np.maximum(total_energy - retained_energy, 0.0)
    positive = total_energy > 0.0
    if not bool(np.any(positive)):
        return 0.0
    bins = int(components.shape[0]) + (1 if residual_dimension > 0 else 0)
    energy = np.zeros((int(matrix.shape[0]), bins), dtype=np.float64)
    energy[:, : int(components.shape[0])] = coefficients * coefficients
    if residual_dimension > 0:
        energy[:, int(components.shape[0])] = residual_energy
    energy[positive] /= total_energy[positive, None]
    positive_energy = energy > 0.0
    logarithms = np.log(np.where(positive_energy, energy, 1.0))
    entropies = -np.sum(np.where(positive_energy, energy * logarithms, 0.0), axis=1)
    return float(entropies[positive].mean())


def score_features(features: AnomalyFeatures, reference: ReferenceModel) -> float:
    """Return the bounded score of extracted ``features`` against ``reference``.

    ``score = 1 - exp(-sum(raw_contributions))``, clipped to ``[0, 1]``. The function is pure and
    accepts any reference implementing :class:`ReferenceModel`.
    """
    raw = raw_contributions(features, reference)
    intensity = math.fsum(raw)
    if not math.isfinite(intensity):
        raise ValidationFailure(
            "anomaly intensity is not finite",
            {"field": "score"},
        )
    if intensity <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, 1.0 - math.exp(-intensity))))


_MATRIX_RANK: Final[int] = 2


def score_against(vector: npt.ArrayLike, reference: ReferenceModel) -> float:
    """Extract features from ``vector`` and score them against ``reference``."""
    return score_features(extract_features(vector, reference), reference)


def score_matrix_against(  # noqa: PLR0915 - vectorised kernel is one pass
    vectors: npt.ArrayLike,
    reference: ReferenceModel,
) -> npt.NDArray[np.float64]:
    """Score ``[n, d]`` vectors against ``reference`` with one vectorised pass.

    Mathematically equivalent to :func:`score_against` per row; the five features, standardisation
    and bounded score are computed with NumPy reductions across rows so a 512-vector payload stays
    inside the SPEC section 6.4 budget.
    """
    matrix = np.array(vectors, dtype=np.float64, copy=False)
    if (
        matrix.ndim != _MATRIX_RANK
        or matrix.shape[1] != int(reference.dimension)
        or matrix.shape[0] < 1
    ):
        raise ValidationFailure(
            "vectors must be a non-empty [n, dimension] finite matrix",
            {"field": "vectors", "shape": list(matrix.shape)},
        )
    if not bool(np.isfinite(matrix).all()):
        raise ValidationFailure("vectors contain a non-finite value", {"field": "vectors"})
    context = _extraction_context(reference)
    means = np.asarray(
        _require_stat_tuple(reference.feature_mean, field="feature_mean"), dtype=np.float64
    )
    scales = np.asarray(
        _require_stat_tuple(reference.feature_std, field="feature_std"), dtype=np.float64
    )
    weights = np.asarray(_require_stat_tuple(reference.weights, field="weights"), dtype=np.float64)
    if bool(np.any(weights < 0.0)):
        raise ValidationFailure("feature weights must be non-negative", {"field": "weights"})
    if bool(np.any(scales <= 0.0)) or not bool(np.all(np.isfinite(scales))):
        raise ValidationFailure("reference feature statistics are invalid", {"field": "scales"})

    def _row_norm(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        scale = np.max(np.abs(values), axis=1)
        safe = np.where(scale > 0.0, scale, 1.0)
        scaled = values / safe[:, None]
        result: npt.NDArray[np.float64] = np.asarray(
            scale * np.sqrt(np.einsum("ij,ij->i", scaled, scaled)), dtype=np.float64
        )
        return result

    norms = _row_norm(matrix)
    norm_deviation = np.clip(
        np.abs(norms - context.norm_mean) / context.norm_std, 0.0, MAX_FEATURE_VALUE
    )
    delta = matrix - context.mean
    delta_norm = _row_norm(delta)
    nonzero = delta_norm > _ZERO_TOLERANCE
    unit = np.zeros_like(delta)
    unit[nonzero] = delta[nonzero] / delta_norm[nonzero, None]
    components = context.components
    retained = int(components.shape[0])
    coefficients = unit @ components.T
    retained_energy = np.clip(np.einsum("ij,ij->i", coefficients, coefficients), 0.0, 1.0)
    residual_energy = np.clip(1.0 - retained_energy, 0.0, 1.0)
    precision = 1.0 / np.sqrt(
        np.maximum(context.eigenvalues[:retained] + context.ridge, _MIN_VARIANCE)
    )
    mahalanobis = np.einsum("ij,j,ij->i", coefficients, precision * precision, coefficients)
    if context.residual_dimension > 0:
        mahalanobis = mahalanobis + residual_energy / max(
            context.residual_variance + context.ridge, _MIN_VARIANCE
        )
    mean_shift = np.clip(delta_norm * np.sqrt(np.maximum(mahalanobis, 0.0)), 0.0, MAX_FEATURE_VALUE)
    bins = retained + (1 if context.residual_dimension > 0 else 0)
    energy = np.zeros((matrix.shape[0], bins), dtype=np.float64)
    energy[:, :retained] = coefficients * coefficients
    if context.residual_dimension > 0:
        energy[:, retained] = residual_energy
    energy_sum = energy.sum(axis=1)
    valid_energy = energy_sum > 0.0
    energy[valid_energy] /= energy_sum[valid_energy, None]
    if bins > 1:
        spectrum = np.asarray(context.spectrum, dtype=np.float64)
        spectrum_sum = float(spectrum.sum())
        right_cdf = (
            np.cumsum(spectrum / spectrum_sum)[:-1]
            if math.isfinite(spectrum_sum) and spectrum_sum > 0.0
            else np.zeros(bins - 1)
        )
        left_cdf = np.cumsum(energy, axis=1)[:, :-1]
        spectral_drift = np.clip(
            np.abs(left_cdf - right_cdf).sum(axis=1) / float(bins - 1), 0.0, 1.0
        )
    else:
        spectral_drift = np.zeros(matrix.shape[0], dtype=np.float64)
    if context.entropy_normalizer > 0.0:
        positive = energy > 0.0
        logs = np.log(np.where(positive, energy, 1.0))
        entropies = -np.sum(np.where(positive, energy * logs, 0.0), axis=1)
        entropy_delta = np.clip(
            np.abs(entropies - context.entropy) / context.entropy_normalizer, 0.0, 1.0
        )
    else:
        entropy_delta = np.zeros(matrix.shape[0], dtype=np.float64)
    mean_shift = np.where(nonzero, mean_shift, 0.0)
    subspace_residual = np.where(nonzero, residual_energy, 0.0)
    spectral_drift = np.where(nonzero, spectral_drift, 0.0)
    entropy_delta = np.where(nonzero, entropy_delta, 0.0)
    features = np.column_stack(
        (norm_deviation, mean_shift, subspace_residual, spectral_drift, entropy_delta)
    )
    standardized = np.clip(
        (features - means) / scales, -MAX_STANDARDIZED_VALUE, MAX_STANDARDIZED_VALUE
    )
    shifted = standardized - SMOOTH_MARGIN
    softplus = np.where(shifted < _LOG1P_EXP_LIMIT, np.logaddexp(0.0, shifted), shifted)
    excess = softplus - _NEGATIVE_SOFTPLUS
    contributions = weights * excess * excess
    intensity = contributions.sum(axis=1)
    if not bool(np.isfinite(intensity).all()):
        raise ValidationFailure("anomaly intensity is not finite", {"field": "score"})
    scores = np.where(intensity <= 0.0, 0.0, 1.0 - np.exp(-np.maximum(intensity, 0.0)))
    bounded: npt.NDArray[np.float64] = np.asarray(np.clip(scores, 0.0, 1.0), dtype=np.float64)
    return bounded


class ReferenceAnomalyDetector:
    """Default :class:`~john_connor.anomaly_detection.features.AnomalyDetector` implementation.

    The facade keeps the defense engine's seam free of storage concerns: it fits a
    :class:`ReferenceDistribution` from clean vectors and scores one vector against an existing
    reference. It holds no state, so two detector instances are interchangeable and deterministic.
    """

    def fit_reference(self, vectors: npt.ArrayLike) -> ReferenceDistribution:
        """Fit a reference distribution from a clean vector matrix."""
        return ReferenceDistribution.fit(vectors)

    def score(self, vector: npt.ArrayLike, reference: ReferenceModel) -> float:
        """Score one vector against ``reference`` in ``[0, 1]``."""
        return score_against(vector, reference)
