"""Five bounded, attributable anomaly features for latent representations (REQ-33).

The detector never returns an opaque score: every score is the bounded transform of a vector of
five features, and every feature can be attributed back to a per-feature contribution. The
features are computed against a fitted
:class:`~john_connor.anomaly_detection.reference.ReferenceDistribution` and are, by construction,
finite and non-negative for every finite input vector:

===========================  ===========================================================
Feature                      Definition
===========================  ===========================================================
``norm_deviation``           ``| ||x|| - mean(||clean||) | / std(||clean||)``
``mean_shift``               regularized Mahalanobis distance to the reference mean
``subspace_residual``        fraction of centred energy outside the retained PCA subspace
``spectral_drift``           Wasserstein-1 distance between the vector energy spectrum and
                             the reference singular-value spectrum, normalized to ``[0, 1]``
``entropy_delta``            ``|H(x) - H(reference)| / log(m)`` where ``H`` is the spectral
                             entropy of the energy distribution and ``m`` the number of
                             spectral bins
===========================  ===========================================================

Boundedness and attribution
---------------------------
The two distance-like features (``norm_deviation`` and ``mean_shift``) are unbounded above but
are saturated at :data:`MAX_FEATURE_VALUE` so that a hostile finite vector cannot overflow the
score. The three spectral features are bounded in ``[0, 1]`` by construction. All five are
finite and in ``[0, inf)``.

:func:`attribute` normalizes a contribution vector to a probability distribution over the five
features. The calibrated path, :func:`raw_contributions`, standardizes each feature against the
clean reference distribution, applies a smooth margin (a feature must exceed roughly two clean
standard deviations before it contributes), and squares the excess. The score in
``ReferenceDistribution.score`` is ``1 - exp(-sum(contributions))``; attribution therefore sums to
the anomaly *intensity* ``-log(1 - score)``, not to the score itself, and dividing by the sum
yields the exact share of each feature.

Determinism and purity
----------------------
Every function here is pure: no I/O, no RNG, no global mutable state, and the reference is never
mutated. Non-finite vectors, wrong dimensions, and inconsistent reference models raise
:class:`john_connor.core.errors.ValidationFailure` at the boundary; they are never scored.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from john_connor.core.errors import ValidationFailure
from john_connor.representations.algebra import as_float_vector

__all__ = [
    "FEATURE_COUNT",
    "FEATURE_NAMES",
    "MAX_FEATURE_VALUE",
    "MAX_STANDARDIZED_VALUE",
    "SMOOTH_MARGIN",
    "AnomalyDetector",
    "AnomalyFeatures",
    "FeatureAttribution",
    "ReferenceModel",
    "attribute",
    "extract_features",
    "raw_contributions",
]

FloatVector = npt.NDArray[np.float64]
FloatMatrix = npt.NDArray[np.float64]

#: Canonical feature order. The order is part of the contract: persisted attributions and JSON
#: reports refer to these names, so they are never renamed or reordered.
FEATURE_NAMES: Final[tuple[str, ...]] = (
    "norm_deviation",
    "mean_shift",
    "subspace_residual",
    "spectral_drift",
    "entropy_delta",
)

#: Number of bounded features produced for every scored vector.
FEATURE_COUNT: Final[int] = len(FEATURE_NAMES)

#: Saturation applied to the two unbounded distance features. It is far above any meaningful
#: deviation (a 10^12-sigma event) and only exists so finite input cannot produce an infinite
#: feature or an overflowing score.
MAX_FEATURE_VALUE: Final[float] = 1e12

#: Standardized feature values are clipped here before squaring. Any value beyond this is already
#: a total anomaly; clipping keeps the contribution arithmetic finite.
MAX_STANDARDIZED_VALUE: Final[float] = 1e6

#: Margin, in clean standard deviations, below which a feature does not contribute. The smooth
#: softplus form makes the transition continuous and keeps the score differentiable in the input.
SMOOTH_MARGIN: Final[float] = 2.0

#: ``softplus(-SMOOTH_MARGIN)`` evaluated once; subtracting it makes a feature exactly at the clean
#: mean contribute zero instead of a constant offset.
_NEGATIVE_SOFTPLUS: Final[float] = float(np.logaddexp(0.0, -SMOOTH_MARGIN))

_ZERO_TOLERANCE: Final[float] = 1e-12
_MIN_VARIANCE: Final[float] = 1e-300
_LOG1P_EXP_LIMIT: Final[float] = 700.0
_MATRIX_DIMENSIONS: Final[int] = 2


class ReferenceModel(Protocol):
    """Structural contract for a fitted reference distribution.

    ``ReferenceDistribution`` implements this protocol. Declaring it as a protocol lets the
    feature kernel live in this module without importing ``reference.py`` (which imports this
    module), avoiding a package cycle while keeping the type precise.
    """

    @property
    def dimension(self) -> int: ...

    @property
    def n_samples(self) -> int: ...

    @property
    def mean(self) -> FloatVector: ...

    @property
    def std(self) -> FloatVector: ...

    @property
    def norm_mean(self) -> float: ...

    @property
    def norm_std(self) -> float: ...

    @property
    def components(self) -> FloatMatrix: ...

    @property
    def singular_values(self) -> FloatVector: ...

    @property
    def eigenvalues(self) -> FloatVector: ...

    @property
    def residual_variance(self) -> float: ...

    @property
    def residual_dimension(self) -> int: ...

    @property
    def ridge(self) -> float: ...

    @property
    def entropy(self) -> float: ...

    @property
    def entropy_normalizer(self) -> float: ...

    @property
    def spectrum(self) -> tuple[float, ...]: ...

    @property
    def feature_mean(self) -> tuple[float, ...]: ...

    @property
    def feature_std(self) -> tuple[float, ...]: ...

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]: ...

    @property
    def weights(self) -> tuple[float, ...]: ...

    @property
    def variance_retained(self) -> float: ...

    @property
    def reg(self) -> float: ...


@runtime_checkable
class AnomalyDetector(Protocol):
    """The defense-engine seam: fit a reference and score a vector against it.

    Invariants (enforced by the concrete implementation):

    * ``score`` returns a finite value in ``[0, 1]``;
    * scoring never mutates the reference model;
    * non-finite or wrong-shaped input is rejected, never scored.
    """

    def fit_reference(self, vectors: npt.ArrayLike) -> ReferenceModel:
        """Fit a reference distribution from a matrix of clean vectors."""
        ...

    def score(self, vector: npt.ArrayLike, reference: ReferenceModel) -> float:
        """Return the bounded anomaly score of one vector against ``reference``."""
        ...


@dataclass(frozen=True, slots=True)
class AnomalyFeatures:
    """The five bounded features extracted from one representation.

    Every field is a finite non-negative float; construction validates that invariant, so a
    downstream consumer never has to re-check for ``NaN``/``inf``. Values above
    :data:`MAX_FEATURE_VALUE` are only produced by a caller that constructs the object directly;
    :func:`extract_features` saturates at that bound.
    """

    norm_deviation: float
    mean_shift: float
    subspace_residual: float
    spectral_drift: float
    entropy_delta: float

    def __post_init__(self) -> None:
        for name in FEATURE_NAMES:
            value = _require_feature_value(getattr(self, name), field=name)
            object.__setattr__(self, name, value)

    def values(self) -> tuple[float, float, float, float, float]:
        """Return the five features in :data:`FEATURE_NAMES` order."""
        return (
            self.norm_deviation,
            self.mean_shift,
            self.subspace_residual,
            self.spectral_drift,
            self.entropy_delta,
        )

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-friendly mapping in canonical order."""
        return {name: float(getattr(self, name)) for name in FEATURE_NAMES}

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> AnomalyFeatures:
        """Build features from an exact five-key mapping.

        Raises:
            ValidationFailure: If a key is missing, extra, or a value is not a finite
                non-negative real number.
        """
        if not isinstance(payload, Mapping):
            raise ValidationFailure(
                "anomaly features must be a mapping",
                {"field": "features", "type": type(payload).__name__},
            )
        keys = set(payload)
        expected = set(FEATURE_NAMES)
        if keys != expected:
            raise ValidationFailure(
                "anomaly features require exactly the declared keys",
                {
                    "field": "features",
                    "missing": sorted(expected - keys),
                    "unexpected": sorted(keys - expected),
                },
            )
        return cls(
            norm_deviation=_require_feature_value(
                payload["norm_deviation"], field="norm_deviation"
            ),
            mean_shift=_require_feature_value(payload["mean_shift"], field="mean_shift"),
            subspace_residual=_require_feature_value(
                payload["subspace_residual"], field="subspace_residual"
            ),
            spectral_drift=_require_feature_value(
                payload["spectral_drift"], field="spectral_drift"
            ),
            entropy_delta=_require_feature_value(payload["entropy_delta"], field="entropy_delta"),
        )


class FeatureAttribution(Mapping[str, float]):
    """Immutable, normalized attribution over the five features.

    A mapping subclass so callers can use ``attribution["subspace_residual"]`` and
    ``max(attribution, key=attribution.__getitem__)`` directly. Values are non-negative and sum to
    one up to floating-point rounding; :attr:`dominant` names the largest contributor with ties
    broken by :data:`FEATURE_NAMES` order.
    """

    __slots__ = ("_values",)

    def __init__(self, values: Mapping[str, float]) -> None:
        ordered = {name: float(values[name]) for name in FEATURE_NAMES}
        self._values = MappingProxyType(ordered)

    def __getitem__(self, key: str) -> float:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"FeatureAttribution({dict(self._values)!r})"

    @property
    def dominant(self) -> str:
        """Name of the feature with the largest normalized contribution."""
        order = {name: index for index, name in enumerate(FEATURE_NAMES)}
        return max(FEATURE_NAMES, key=lambda name: (self._values[name], -order[name]))

    def to_dict(self) -> dict[str, float]:
        """Return a plain JSON-friendly mapping."""
        return dict(self._values)


def _require_feature_value(value: object, *, field: str) -> float:
    """Validate one feature value: a finite, non-negative real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValidationFailure(
            f"{field} must be a real number",
            {"field": field, "type": type(value).__name__},
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValidationFailure(
            f"{field} must be finite",
            {"field": field, "value": repr(number)},
        )
    if number < 0.0:
        raise ValidationFailure(
            f"{field} must be non-negative",
            {"field": field, "value": number},
        )
    return number


def _smooth_excess(z: float) -> float:
    """Return the continuous, monotone excess of ``z`` over :data:`SMOOTH_MARGIN`.

    ``softplus(z - m) - softplus(-m)`` is zero at ``z = 0``, grows like ``z`` for large ``z``, and
    is bounded below by ``-softplus(-m)`` for very negative ``z``. Squaring it penalizes low-side
    outliers only mildly while letting high-side deviations dominate, which is the correct
    asymmetry for poisoning detection.
    """
    excess = math.log1p(math.exp(z - SMOOTH_MARGIN)) if z - SMOOTH_MARGIN < _LOG1P_EXP_LIMIT else z
    return excess - _NEGATIVE_SOFTPLUS


def _standardized_excess(
    value: float,
    mean: float,
    scale: float,
    *,
    field: str,
) -> float:
    """Standardize ``value`` and return its signed smooth excess, clipped for finiteness."""
    if not (math.isfinite(mean) and math.isfinite(scale) and scale > 0.0):
        raise ValidationFailure(
            "reference feature statistics are invalid",
            {"field": field, "mean": repr(mean), "scale": repr(scale)},
        )
    z = (value - mean) / scale
    if math.isnan(z):
        raise ValidationFailure(
            "standardized feature is not a number",
            {"field": field, "value": repr(value)},
        )
    z = min(max(z, -MAX_STANDARDIZED_VALUE), MAX_STANDARDIZED_VALUE)
    return _smooth_excess(z)


def raw_contributions(
    features: AnomalyFeatures,
    reference: ReferenceModel,
) -> tuple[float, ...]:
    """Return the calibrated per-feature intensity contributions (unnormalized).

    Each contribution is ``w_i * smooth_excess(z_i)^2`` where ``z_i`` is the feature standardized
    against the clean reference distribution, ``w_i`` is the reference weight (equal by default),
    and ``smooth_excess`` is the soft-margin excess documented in :func:`_smooth_excess`. The
    contributions are finite and non-negative; their sum is the anomaly intensity
    ``-log(1 - score)``.

    Raises:
        ValidationFailure: If the reference feature statistics or weights are inconsistent.
    """
    features = _require_features(features)
    means = _require_stat_tuple(reference.feature_mean, field="feature_mean")
    scales = _require_stat_tuple(reference.feature_std, field="feature_std")
    weights = _require_stat_tuple(reference.weights, field="weights")
    raw: list[float] = []
    for name, value, mean, scale, weight in zip(
        FEATURE_NAMES, features.values(), means, scales, weights, strict=True
    ):
        if weight < 0.0:
            raise ValidationFailure(
                "feature weights must be non-negative",
                {"field": "weights", "feature": name, "weight": weight},
            )
        excess = _standardized_excess(value, mean, scale, field=name)
        contribution = weight * excess * excess
        if not math.isfinite(contribution):
            # The clip above makes this unreachable for a conforming reference; keep the guard so a
            # malformed reference is rejected instead of poisoning the score.
            raise ValidationFailure(
                "feature contribution is not finite",
                {"field": "contributions", "feature": name},
            )
        raw.append(contribution)
    return tuple(raw)


def attribute(
    features: AnomalyFeatures,
    contributions: Mapping[str, float] | npt.ArrayLike | None = None,
) -> FeatureAttribution:
    """Normalize per-feature contributions into an exact attribution distribution.

    Args:
        features: The extracted features being explained.
        contributions: Optional raw contributions, either a mapping keyed by feature name or a
            length-5 sequence/array in :data:`FEATURE_NAMES` order. When omitted, the default
            reference-free view uses ``value / (1 + value)`` for each feature, a bounded monotone
            transform documented for callers that do not hold the reference. The calibrated path
            is ``attribute(features, reference.contributions(features))``.

    Returns:
        A :class:`FeatureAttribution` whose values are non-negative and sum to one (up to
        floating-point rounding) and whose :attr:`~FeatureAttribution.dominant` names the largest
        contributor.

    Raises:
        ValidationFailure: If ``features`` is not an :class:`AnomalyFeatures`, a contribution is
            missing/extra, or a contribution is non-finite or negative.
    """
    features = _require_features(features)
    raw = _coerce_contributions(contributions, features)
    total = math.fsum(raw)
    if not math.isfinite(total) or total <= 0.0:
        # Zero evidence is not the same as "certain": return the documented uniform fallback.
        return FeatureAttribution(dict.fromkeys(FEATURE_NAMES, 1.0 / FEATURE_COUNT))
    ordered = {name: value / total for name, value in zip(FEATURE_NAMES, raw, strict=True)}
    # Assign the floating-point residual to the largest contributor so the displayed shares sum to
    # one exactly in common cases without ever making a share negative.
    dominant = max(FEATURE_NAMES, key=lambda name: (ordered[name], -FEATURE_NAMES.index(name)))
    others = math.fsum(value for name, value in ordered.items() if name != dominant)
    ordered[dominant] = max(0.0, 1.0 - others)
    return FeatureAttribution(ordered)


def _coerce_contributions(
    contributions: Mapping[str, float] | npt.ArrayLike | None,
    features: AnomalyFeatures,
) -> tuple[float, ...]:
    """Validate and normalize the ``contributions`` argument of :func:`attribute`."""
    if contributions is None:
        return tuple(value / (1.0 + value) for value in features.values())
    if isinstance(contributions, Mapping):
        keys = set(contributions)
        expected = set(FEATURE_NAMES)
        if keys != expected:
            raise ValidationFailure(
                "contributions require exactly the declared keys",
                {
                    "field": "contributions",
                    "missing": sorted(expected - keys),
                    "unexpected": sorted(keys - expected),
                },
            )
        values = [contributions[name] for name in FEATURE_NAMES]
    else:
        try:
            array = np.asarray(contributions, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationFailure(
                "contributions must be a length-5 numeric sequence",
                {"field": "contributions", "error": type(exc).__name__},
            ) from exc
        if array.ndim != 1 or array.size != FEATURE_COUNT:
            raise ValidationFailure(
                "contributions must be a length-5 sequence",
                {"field": "contributions", "shape": list(array.shape)},
            )
        values = [float(item) for item in array]
    raw: list[float] = []
    for name, value in zip(FEATURE_NAMES, values, strict=True):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValidationFailure(
                "each contribution must be a real number",
                {"field": "contributions", "feature": name, "type": type(value).__name__},
            )
        number = float(value)
        if not math.isfinite(number):
            raise ValidationFailure(
                "each contribution must be finite",
                {"field": "contributions", "feature": name},
            )
        if number < 0.0:
            raise ValidationFailure(
                "each contribution must be non-negative",
                {"field": "contributions", "feature": name, "value": number},
            )
        raw.append(number)
    return tuple(raw)


def _require_features(features: object) -> AnomalyFeatures:
    """Require an already validated :class:`AnomalyFeatures` instance."""
    if not isinstance(features, AnomalyFeatures):
        raise ValidationFailure(
            "features must be an AnomalyFeatures instance",
            {"field": "features", "type": type(features).__name__},
        )
    return features


def _require_stat_tuple(values: object, *, field: str) -> tuple[float, ...]:
    """Validate a length-5 tuple of finite floats used as reference statistics."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValidationFailure(
            f"{field} must be a length-5 sequence",
            {"field": field, "type": type(values).__name__},
        )
    items = tuple(values)
    if len(items) != FEATURE_COUNT:
        raise ValidationFailure(
            f"{field} must have exactly {FEATURE_COUNT} entries",
            {"field": field, "length": len(items)},
        )
    parsed: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise ValidationFailure(
                f"{field} entries must be real numbers",
                {"field": field, "type": type(item).__name__},
            )
        number = float(item)
        if not math.isfinite(number):
            raise ValidationFailure(
                f"{field} entries must be finite",
                {"field": field},
            )
        parsed.append(number)
    return tuple(parsed)


def _reference_vector(values: object, *, field: str, expected: int | None = None) -> FloatVector:
    """Validate a one-dimensional finite reference array, optionally fixing its length."""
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
    if expected is not None and int(array.size) != expected:
        raise ValidationFailure(
            f"{field} has the wrong length",
            {"field": field, "expected": expected, "actual": int(array.size)},
        )
    if not bool(np.isfinite(array).all()):
        raise ValidationFailure(
            f"{field} must contain only finite values",
            {"field": field},
        )
    return array


def _reference_matrix(
    values: object,
    *,
    field: str,
    columns: int,
) -> FloatMatrix:
    """Validate a two-dimensional finite reference array with ``columns`` columns."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{field} must be a numeric matrix",
            {"field": field, "error": type(exc).__name__},
        ) from exc
    if array.ndim != _MATRIX_DIMENSIONS or array.shape[1] != columns or array.shape[0] < 1:
        raise ValidationFailure(
            f"{field} has the wrong shape",
            {"field": field, "shape": list(array.shape), "columns": columns},
        )
    if not bool(np.isfinite(array).all()):
        raise ValidationFailure(
            f"{field} must contain only finite values",
            {"field": field},
        )
    return array


def _stable_norm(vector: FloatVector) -> float:
    """Return the L2 norm without overflow for any finite vector.

    ``np.linalg.norm`` squares the entries before reducing; a finite vector with entries around
    ``1e300`` therefore overflows and emits a ``RuntimeWarning``. Scaling by the largest magnitude
    first keeps the reduction in ``[0, d]`` and only the final multiplication can overflow, which
    is checked and surfaced as a validation failure instead of a non-finite score.
    """
    scale = float(np.max(np.abs(vector))) if vector.size else 0.0
    if not math.isfinite(scale):
        raise ValidationFailure(
            "vector magnitude exceeds the numeric range",
            {"field": "vector"},
        )
    if scale == 0.0:
        return 0.0
    scaled = vector / scale
    factor = float(np.sqrt(np.dot(scaled, scaled)))
    norm = scale * factor
    if not math.isfinite(norm):
        raise ValidationFailure(
            "vector magnitude exceeds the numeric range",
            {"field": "vector"},
        )
    return norm


def _clamp(value: float, *, field: str, upper: float) -> float:
    """Clamp a derived feature to ``[0, upper]``; reject ``NaN`` explicitly."""
    if math.isnan(value):
        raise ValidationFailure(
            f"{field} is not a number",
            {"field": field},
        )
    if value < 0.0:
        return 0.0
    if value > upper:
        return float(upper)
    return float(value)


def _wasserstein_1(left: FloatVector, right: FloatVector) -> float:
    """Wasserstein-1 distance between two distributions on the ordered component axis.

    The support is the component index normalized to ``[0, 1]``; the distance is
    ``sum_i |CDF_left(i) - CDF_right(i)| / (m - 1)`` over the ``m - 1`` unit intervals, which is
    bounded in ``[0, 1]`` because every CDF difference is at most one.
    """
    if left.size != right.size:
        raise ValidationFailure(
            "spectral distributions must have the same length",
            {"left": int(left.size), "right": int(right.size)},
        )
    if left.size <= 1:
        return 0.0
    l_sum = float(left.sum())
    r_sum = float(right.sum())
    if l_sum <= 0.0 or r_sum <= 0.0 or not (math.isfinite(l_sum) and math.isfinite(r_sum)):
        return 0.0
    l_cdf = np.cumsum(left / l_sum)[:-1]
    r_cdf = np.cumsum(right / r_sum)[:-1]
    width = 1.0 / float(left.size - 1)
    distance = float(np.sum(np.abs(l_cdf - r_cdf)) * width)
    return min(1.0, max(0.0, distance))


def _spectral_entropy(distribution: FloatVector) -> float:
    """Return the natural-log entropy of a non-negative distribution."""
    total = float(distribution.sum())
    if total <= 0.0 or not math.isfinite(total):
        return 0.0
    normalized = distribution / total
    positive = normalized[normalized > 0.0]
    if positive.size == 0:
        return 0.0
    return float(-np.sum(positive * np.log(positive)))


@dataclass(frozen=True, slots=True)
class _ExtractionContext:
    """Validated reference fields needed by the feature kernel."""

    mean: FloatVector
    components: FloatMatrix
    eigenvalues: FloatVector
    residual_dimension: int
    spectrum: FloatVector
    norm_mean: float
    norm_std: float
    residual_variance: float
    ridge: float
    entropy: float
    entropy_normalizer: float


def _basis_context(
    reference: ReferenceModel,
) -> tuple[FloatVector, FloatMatrix, FloatVector, int, FloatVector]:
    """Validate the basis and return (mean, components, eigenvalues, residual, spectrum)."""
    mean = _reference_vector(reference.mean, field="reference.mean", expected=reference.dimension)
    components = _reference_matrix(
        reference.components, field="reference.components", columns=reference.dimension
    )
    retained = int(components.shape[0])
    eigenvalues = _reference_vector(reference.eigenvalues, field="reference.eigenvalues")
    if int(eigenvalues.size) < retained:
        raise ValidationFailure(
            "reference eigenvalues do not cover the retained components",
            {"retained": retained, "eigenvalues": int(eigenvalues.size)},
        )
    residual_dimension = int(reference.residual_dimension)
    if residual_dimension != int(reference.dimension) - retained:
        raise ValidationFailure(
            "reference residual dimension is inconsistent",
            {
                "dimension": int(reference.dimension),
                "retained": retained,
                "residual_dimension": residual_dimension,
            },
        )
    spectrum = _reference_vector(reference.spectrum, field="reference.spectrum")
    expected_bins = retained + (1 if residual_dimension > 0 else 0)
    if int(spectrum.size) != expected_bins:
        raise ValidationFailure(
            "reference spectrum length is inconsistent",
            {"expected": expected_bins, "actual": int(spectrum.size)},
        )
    return mean, components, eigenvalues, residual_dimension, spectrum


def _scalar_context(
    reference: ReferenceModel,
) -> tuple[float, float, float, float, float, float]:
    """Validate and return the scalar reference statistics."""
    norm_mean = float(reference.norm_mean)
    norm_std = float(reference.norm_std)
    residual_variance = float(reference.residual_variance)
    ridge = float(reference.ridge)
    entropy = float(reference.entropy)
    entropy_normalizer = float(reference.entropy_normalizer)
    if not (math.isfinite(norm_mean) and math.isfinite(norm_std) and norm_std > 0.0):
        raise ValidationFailure(
            "reference norm statistics are invalid",
            {"norm_mean": repr(norm_mean), "norm_std": repr(norm_std)},
        )
    if not (math.isfinite(residual_variance) and residual_variance > 0.0):
        raise ValidationFailure(
            "reference residual variance is invalid",
            {"residual_variance": repr(residual_variance)},
        )
    if not (math.isfinite(ridge) and ridge > 0.0):
        raise ValidationFailure(
            "reference ridge is invalid",
            {"ridge": repr(ridge)},
        )
    if not (math.isfinite(entropy) and math.isfinite(entropy_normalizer)):
        raise ValidationFailure(
            "reference entropy statistics are invalid",
            {"entropy": repr(entropy), "entropy_normalizer": repr(entropy_normalizer)},
        )
    return norm_mean, norm_std, residual_variance, ridge, entropy, entropy_normalizer


def _extraction_context(reference: ReferenceModel) -> _ExtractionContext:
    """Build the validated extraction context from a reference model."""
    mean, components, eigenvalues, residual_dimension, spectrum = _basis_context(reference)
    norm_mean, norm_std, residual_variance, ridge, entropy, entropy_normalizer = _scalar_context(
        reference
    )
    return _ExtractionContext(
        mean=mean,
        components=components,
        eigenvalues=eigenvalues,
        residual_dimension=residual_dimension,
        spectrum=spectrum,
        norm_mean=norm_mean,
        norm_std=norm_std,
        residual_variance=residual_variance,
        ridge=ridge,
        entropy=entropy,
        entropy_normalizer=entropy_normalizer,
    )


def _feature_values(
    x: FloatVector,
    norm_deviation: float,
    context: _ExtractionContext,
) -> AnomalyFeatures:
    """Compute the projection, spectral and entropy features from a validated vector."""
    delta = x - context.mean
    delta_norm = _stable_norm(delta)
    if delta_norm <= _ZERO_TOLERANCE:
        return AnomalyFeatures(
            norm_deviation=norm_deviation,
            mean_shift=0.0,
            subspace_residual=0.0,
            spectral_drift=0.0,
            entropy_delta=0.0,
        )

    retained = int(context.components.shape[0])
    unit = delta / delta_norm
    coefficients = context.components @ unit
    if not bool(np.isfinite(coefficients).all()):
        raise ValidationFailure(
            "reference projection overflowed",
            {"field": "reference.components"},
        )
    retained_energy = float(np.dot(coefficients, coefficients))
    retained_energy = min(1.0, max(0.0, retained_energy))
    residual_energy = max(0.0, 1.0 - retained_energy)

    precision = 1.0 / np.sqrt(
        np.maximum(context.eigenvalues[:retained] + context.ridge, _MIN_VARIANCE)
    )
    mahalanobis_unit_sq = float(np.sum((coefficients * precision) ** 2))
    if context.residual_dimension > 0:
        mahalanobis_unit_sq += residual_energy / max(
            context.residual_variance + context.ridge, _MIN_VARIANCE
        )
    mean_shift = _clamp(
        delta_norm * math.sqrt(max(0.0, mahalanobis_unit_sq)),
        field="mean_shift",
        upper=MAX_FEATURE_VALUE,
    )

    bins = retained + (1 if context.residual_dimension > 0 else 0)
    energy = np.empty(bins, dtype=np.float64)
    energy[:retained] = coefficients * coefficients
    if context.residual_dimension > 0:
        energy[retained] = residual_energy
    energy_sum = float(energy.sum())
    if energy_sum > 0.0 and math.isfinite(energy_sum):
        energy /= energy_sum
    else:
        energy[:] = 0.0
    spectral_drift = _clamp(
        _wasserstein_1(energy, context.spectrum),
        field="spectral_drift",
        upper=1.0,
    )
    entropy_delta = 0.0
    if context.entropy_normalizer > 0.0:
        entropy_delta = _clamp(
            abs(_spectral_entropy(energy) - context.entropy) / context.entropy_normalizer,
            field="entropy_delta",
            upper=1.0,
        )
    return AnomalyFeatures(
        norm_deviation=norm_deviation,
        mean_shift=mean_shift,
        subspace_residual=_clamp(residual_energy, field="subspace_residual", upper=1.0),
        spectral_drift=spectral_drift,
        entropy_delta=entropy_delta,
    )


def extract_features(vector: npt.ArrayLike, reference: ReferenceModel) -> AnomalyFeatures:
    """Extract the five bounded features of ``vector`` against ``reference``.

    The extraction is deterministic and never mutates ``reference``. A zero-deviation vector
    (exactly the reference mean) has zero ``mean_shift``, ``subspace_residual``,
    ``spectral_drift`` and ``entropy_delta``; ``norm_deviation`` still measures how unusual its
    norm is, which is correct because the mean vector is not necessarily a typical observation.

    Args:
        vector: One finite representation of length ``reference.dimension``.
        reference: A fitted reference distribution implementing :class:`ReferenceModel`.

    Returns:
        The five finite, non-negative features.

    Raises:
        ValidationFailure: If the vector is non-finite or the wrong length, if the reference is
            internally inconsistent, or if a derived quantity is not a number.
    """
    x = as_float_vector(vector, name="vector")
    if int(x.size) != int(reference.dimension):
        raise ValidationFailure(
            "vector dimension does not match the reference distribution",
            {"field": "vector", "expected": int(reference.dimension), "actual": int(x.size)},
        )
    context = _extraction_context(reference)
    norm = _stable_norm(x)
    norm_deviation = _clamp(
        abs(norm - context.norm_mean) / context.norm_std,
        field="norm_deviation",
        upper=MAX_FEATURE_VALUE,
    )
    return _feature_values(x, norm_deviation, context)
