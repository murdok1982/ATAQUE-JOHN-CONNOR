"""Native statistical tooling for instance-level inference (REQ-19, AC-15).

This module implements the estimator machinery fixed by ``RESEARCH_PROTOCOL.md`` section 10 with
NumPy only - no scikit-learn, no statsmodels, no plotting library:

* **Percentile bootstrap** over *instance-level* values. Callers must pass one value per instance
  (for example one accuracy per held-out sequence), never one value per feature vector, so that
  within-instance dependence is respected exactly as the protocol requires.
* **Paired bootstrap** over per-instance differences, used for adapter-vs-baseline and
  probe-vs-B2 comparisons.
* **Two-sided permutation test** on the difference of means, with the conservative
  ``(1 + extreme) / (1 + n_permutations)`` p-value that can never report zero from a finite
  resample.
* **Holm-Bonferroni** correction over the confirmatory hypothesis family.
* **Cliff's delta** with explicit tie handling and a documented sign convention.

Every public function validates its input at the boundary (finite, one-dimensional, minimum
sample size), seeds its own ``numpy.random.Generator`` so results are bit-reproducible for a fixed
seed, and guarantees a finite result. Invalid input raises
:class:`john_connor.core.errors.ValidationFailure` with a structured payload; no function returns
``NaN`` or ``inf``.

Epistemic note: a confidence interval is a statement about the estimator under the resampling
scheme, not a statement that a claim is true. A p-value is reported together with the number of
permutations and the observed statistic, never alone (protocol section 7).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from john_connor.core.errors import ValidationFailure

__all__ = [
    "MAX_RESAMPLES",
    "MIN_BOOTSTRAP_SAMPLES",
    "MIN_PERMUTATIONS",
    "BootstrapCI",
    "HolmResult",
    "PermutationResult",
    "bootstrap_ci",
    "cliffs_delta",
    "holm_bonferroni",
    "paired_bootstrap_ci",
    "permutation_test",
]

#: A bootstrap over a single observation is degenerate; two is the smallest useful sample.
MIN_BOOTSTRAP_SAMPLES: Final[int] = 2

#: Below this count the percentile interval is too coarse to be reported as a confidence interval.
MIN_RESAMPLES: Final[int] = 2

#: Protocol section 10 asks for 10,000; this cap keeps a hostile caller from exhausting memory.
MAX_RESAMPLES: Final[int] = 1_000_000

#: The permutation test needs enough relabelings for a meaningful conservative p-value bound.
MIN_PERMUTATIONS: Final[int] = 100

#: Upper bound on resampled elements held in memory at once (chunked resampling).
_MAX_CHUNK_ELEMENTS: Final[int] = 1_000_000

_ALTERNATIVES: Final[frozenset[str]] = frozenset({"two-sided", "greater", "less"})

FloatVector = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """A percentile bootstrap confidence interval for a point estimator.

    Attributes:
        estimate: The point estimate computed on the observed sample (the mean).
        lower: Lower percentile bound at ``(1 - confidence) / 2``.
        upper: Upper percentile bound at ``1 - (1 - confidence) / 2``.
        confidence: Declared coverage level in ``(0, 1)``.
        n_resamples: Number of bootstrap resamples actually drawn.
    """

    estimate: float
    lower: float
    upper: float
    confidence: float
    n_resamples: int


@dataclass(frozen=True, slots=True)
class PermutationResult:
    """Result of a permutation test on the difference of two group means.

    Attributes:
        observed: Observed statistic, ``mean(a) - mean(b)``.
        p_value: Conservative p-value, ``(1 + extreme) / (1 + n_permutations)``.
        n_permutations: Number of relabelings performed; always reported with the p-value.
    """

    observed: float
    p_value: float
    n_permutations: int


@dataclass(frozen=True, slots=True)
class HolmResult:
    """Holm-Bonferroni adjusted p-values, order-preserving and monotone in sorted order.

    Attributes:
        adjusted: Adjusted p-values in the *same order* as the input family.
        rejected: Per-hypothesis decisions at ``alpha``, in the same order as the input.
        alpha: Family-wise error rate used for the decisions.
    """

    adjusted: tuple[float, ...]
    rejected: tuple[bool, ...]
    alpha: float


def _as_finite_vector(
    values: npt.ArrayLike,
    *,
    name: str,
    min_size: int,
) -> FloatVector:
    """Convert ``values`` to a finite one-dimensional float64 array or raise."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} must be a one-dimensional numeric sequence",
            {"argument": name, "reason": "not convertible to float64"},
        ) from exc
    if array.ndim != 1:
        raise ValidationFailure(
            f"{name} must be one-dimensional",
            {"argument": name, "ndim": int(array.ndim), "shape": list(array.shape)},
        )
    if array.size < min_size:
        raise ValidationFailure(
            f"{name} needs at least {min_size} observations",
            {"argument": name, "size": int(array.size), "min_size": min_size},
        )
    if not bool(np.isfinite(array).all()):
        raise ValidationFailure(
            f"{name} must contain only finite values",
            {"argument": name, "non_finite": int(np.count_nonzero(~np.isfinite(array)))},
        )
    return array


def _require_int(value: int, *, name: str, minimum: int, maximum: int | None = None) -> int:
    """Validate an integer control parameter (booleans are rejected as type confusion)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{name} must be an integer",
            {"argument": name, "type": type(value).__name__},
        )
    if value < minimum:
        raise ValidationFailure(
            f"{name} must be >= {minimum}",
            {"argument": name, "value": value, "minimum": minimum},
        )
    if maximum is not None and value > maximum:
        raise ValidationFailure(
            f"{name} must be <= {maximum}",
            {"argument": name, "value": value, "maximum": maximum},
        )
    return value


def _require_seed(seed: int) -> int:
    """Validate a non-negative seed and return it unchanged."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValidationFailure(
            "seed must be an integer",
            {"argument": "seed", "type": type(seed).__name__},
        )
    if seed < 0:
        raise ValidationFailure(
            "seed must be non-negative",
            {"argument": "seed", "value": seed},
        )
    return seed


def _require_confidence(confidence: float) -> float:
    """Validate a coverage level strictly inside ``(0, 1)``."""
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        raise ValidationFailure(
            "confidence must be a real number",
            {"argument": "confidence", "type": type(confidence).__name__},
        )
    value = float(confidence)
    if not np.isfinite(value):
        raise ValidationFailure(
            "confidence must be finite",
            {"argument": "confidence", "value": value},
        )
    if value <= 0 or value >= 1:
        raise ValidationFailure(
            "confidence must lie strictly between 0 and 1",
            {"argument": "confidence", "value": value},
        )
    return value


def _generator(seed: int) -> np.random.Generator:
    """Return a deterministic PCG64 generator for ``seed``."""
    return np.random.default_rng(_require_seed(seed))


def _bootstrap_means(data: FloatVector, n_resamples: int, rng: np.random.Generator) -> FloatVector:
    """Draw ``n_resamples`` bootstrap means, resampling instance indices with replacement."""
    n = int(data.size)
    chunk = max(1, _MAX_CHUNK_ELEMENTS // n)
    means = np.empty(n_resamples, dtype=np.float64)
    filled = 0
    while filled < n_resamples:
        size = min(chunk, n_resamples - filled)
        indices = rng.integers(0, n, size=(size, n))
        means[filled : filled + size] = data[indices].mean(axis=1)
        filled += size
    return means


def bootstrap_ci(
    values: npt.ArrayLike,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int,
) -> BootstrapCI:
    """Percentile bootstrap confidence interval for the mean of instance-level values.

    Args:
        values: One finite value per instance. Do **not** pass per-feature or per-vector values:
            the protocol resamples at the instance level to respect within-instance dependence.
        n_resamples: Number of bootstrap resamples; ``>= 2`` and ``<= 1_000_000``.
        confidence: Coverage level strictly inside ``(0, 1)``.
        seed: Non-negative integer seed for the PCG64 generator; the same seed and sample always
            produce byte-identical bounds.

    Returns:
        A :class:`BootstrapCI` whose bounds are finite and ordered ``lower <= upper``.

    Raises:
        ValidationFailure: If the sample is not one-dimensional, non-finite, too short, or a
            control parameter is out of range.
    """
    data = _as_finite_vector(values, name="values", min_size=MIN_BOOTSTRAP_SAMPLES)
    resamples = _require_int(
        n_resamples, name="n_resamples", minimum=MIN_RESAMPLES, maximum=MAX_RESAMPLES
    )
    coverage = _require_confidence(confidence)
    rng = _generator(seed)

    estimate = float(data.mean())
    means = _bootstrap_means(data, resamples, rng)
    tail = (1.0 - coverage) / 2.0
    lower = float(np.quantile(means, tail))
    upper = float(np.quantile(means, 1.0 - tail))
    if not (np.isfinite(estimate) and np.isfinite(lower) and np.isfinite(upper)):
        raise ValidationFailure(
            "bootstrap produced a non-finite estimate",
            {"argument": "values", "estimate": estimate, "lower": lower, "upper": upper},
        )
    return BootstrapCI(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence=coverage,
        n_resamples=resamples,
    )


def paired_bootstrap_ci(
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int,
) -> BootstrapCI:
    """Percentile bootstrap CI for the mean of paired per-instance differences ``a - b``.

    The two samples must be aligned by instance and therefore have identical length. Resampling
    keeps the pairing intact: an instance's ``(a_i, b_i)`` pair is drawn or dropped together.

    Args:
        a: First aligned sample (for example per-instance adapter metric).
        b: Second aligned sample (for example the same instance's baseline metric).
        n_resamples: Number of bootstrap resamples; ``>= 2``.
        confidence: Coverage level strictly inside ``(0, 1)``.
        seed: Non-negative integer seed.

    Returns:
        A :class:`BootstrapCI` for the mean paired difference. A zero difference yields
        ``[0.0, 0.0]`` exactly.

    Raises:
        ValidationFailure: If the samples differ in length or any shared validation fails.
    """
    left = _as_finite_vector(a, name="a", min_size=MIN_BOOTSTRAP_SAMPLES)
    right = _as_finite_vector(b, name="b", min_size=MIN_BOOTSTRAP_SAMPLES)
    if left.shape != right.shape:
        raise ValidationFailure(
            "paired samples must have identical length",
            {"argument": "a", "size_a": int(left.size), "size_b": int(right.size)},
        )
    return bootstrap_ci(
        left - right,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )


def _permutation_statistics(
    pooled: FloatVector,
    n_first: int,
    n_permutations: int,
    rng: np.random.Generator,
) -> FloatVector:
    """Draw the null distribution of ``mean(first group) - mean(second group)``."""
    n_total = int(pooled.size)
    chunk = max(1, _MAX_CHUNK_ELEMENTS // n_total)
    statistics = np.empty(n_permutations, dtype=np.float64)
    filled = 0
    while filled < n_permutations:
        size = min(chunk, n_permutations - filled)
        keys = rng.random((size, n_total))
        order = np.argsort(keys, axis=1)
        shuffled = pooled[order]
        statistics[filled : filled + size] = shuffled[:, :n_first].mean(axis=1) - shuffled[
            :, n_first:
        ].mean(axis=1)
        filled += size
    return statistics


def permutation_test(
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    *,
    n_permutations: int = 2000,
    seed: int,
    alternative: str = "two-sided",
) -> PermutationResult:
    """Permutation test on the difference of two group means.

    The statistic is ``mean(a) - mean(b)``. Labels are shuffled over the pooled sample, which is
    the protocol's null for "these two groups are exchangeable". The p-value uses the conservative
    ``(1 + extreme) / (1 + n_permutations)`` form, so it is never smaller than
    ``1 / (1 + n_permutations)`` and never zero.

    Args:
        a: First sample; at least two finite observations.
        b: Second sample; at least two finite observations.
        n_permutations: Number of relabelings; at least ``100``.
        seed: Non-negative integer seed.
        alternative: ``"two-sided"`` (default), ``"greater"`` (``a`` tends to exceed ``b``) or
            ``"less"``.

    Returns:
        A :class:`PermutationResult` carrying the observed statistic, the p-value and the exact
        number of permutations performed.

    Raises:
        ValidationFailure: If samples are invalid, ``n_permutations < 100``, or ``alternative`` is
            unknown.
    """
    left = _as_finite_vector(a, name="a", min_size=MIN_BOOTSTRAP_SAMPLES)
    right = _as_finite_vector(b, name="b", min_size=MIN_BOOTSTRAP_SAMPLES)
    permutations = _require_int(n_permutations, name="n_permutations", minimum=MIN_PERMUTATIONS)
    if alternative not in _ALTERNATIVES:
        raise ValidationFailure(
            "alternative must be one of the supported modes",
            {"argument": "alternative", "value": alternative, "allowed": sorted(_ALTERNATIVES)},
        )
    rng = _generator(seed)

    observed = float(left.mean() - right.mean())
    pooled = np.concatenate((left, right))
    null_statistics = _permutation_statistics(pooled, int(left.size), permutations, rng)

    if alternative == "two-sided":
        extreme = int(np.count_nonzero(np.abs(null_statistics) >= abs(observed)))
    elif alternative == "greater":
        extreme = int(np.count_nonzero(null_statistics >= observed))
    else:
        extreme = int(np.count_nonzero(null_statistics <= observed))

    p_value = (1.0 + extreme) / (1.0 + permutations)
    return PermutationResult(
        observed=observed,
        p_value=float(p_value),
        n_permutations=permutations,
    )


def holm_bonferroni(
    p_values: Sequence[float] | npt.ArrayLike,
    alpha: float = 0.05,
) -> HolmResult:
    """Holm-Bonferroni family-wise correction, preserving input order.

    Adjusted p-values are ``min(1, max_{j <= i} (m - j + 1) * p_(j))`` over the ascending order,
    then mapped back to the caller's order. They are therefore monotone non-decreasing when the
    family is sorted ascending, and a hypothesis is rejected exactly when its adjusted value is
    ``<= alpha``.

    Args:
        p_values: One p-value per hypothesis, each finite and in ``[0, 1]``.
        alpha: Family-wise error rate strictly inside ``(0, 1)``.

    Returns:
        A :class:`HolmResult` with adjusted values and rejections in the original order.

    Raises:
        ValidationFailure: If the family is empty, any p-value is outside ``[0, 1]``, or ``alpha``
            is out of range.
    """
    raw = _as_finite_vector(p_values, name="p_values", min_size=1)
    if bool(np.any(raw < 0.0)) or bool(np.any(raw > 1.0)):
        violations = int(np.count_nonzero((raw < 0.0) | (raw > 1.0)))
        raise ValidationFailure(
            "every p-value must lie in [0, 1]",
            {"argument": "p_values", "violations": violations},
        )
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise ValidationFailure(
            "alpha must be a real number",
            {"argument": "alpha", "type": type(alpha).__name__},
        )
    family_alpha = float(alpha)
    if not np.isfinite(family_alpha) or family_alpha <= 0 or family_alpha >= 1:
        raise ValidationFailure(
            "alpha must lie strictly between 0 and 1",
            {"argument": "alpha", "value": family_alpha},
        )

    m = int(raw.size)
    order = np.argsort(raw, kind="stable")
    sorted_adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = float((m - rank) * raw[index])
        running = max(running, candidate)
        sorted_adjusted[rank] = min(1.0, running)

    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = sorted_adjusted
    rejected = adjusted <= family_alpha
    return HolmResult(
        adjusted=tuple(float(value) for value in adjusted),
        rejected=tuple(bool(value) for value in rejected),
        alpha=family_alpha,
    )


def cliffs_delta(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Cliff's delta effect size with explicit tie handling.

    Sign convention: a value ``> 0`` means observations in ``a`` tend to be **larger** than
    observations in ``b``; ``< 0`` means they tend to be smaller; ``0`` means no stochastic
    dominance. Pairs ``(x, y)`` with ``x == y`` contribute zero.

    The estimator is::

        delta = (#{x > y} - #{x < y}) / (n_a * n_b)

    which lies in ``[-1, 1]`` and is antisymmetric: ``cliffs_delta(a, b) == -cliffs_delta(b, a)``.

    Args:
        a: First sample; at least one finite observation.
        b: Second sample; at least one finite observation.

    Returns:
        The effect size as a Python float.

    Raises:
        ValidationFailure: If either sample is empty, non-finite or not one-dimensional.
    """
    left = _as_finite_vector(a, name="a", min_size=1)
    right = _as_finite_vector(b, name="b", min_size=1)

    n_left = int(left.size)
    n_right = int(right.size)
    rows = max(1, _MAX_CHUNK_ELEMENTS // n_right)
    greater = 0
    less = 0
    for start in range(0, n_left, rows):
        block = left[start : start + rows, np.newaxis]
        differences = block - right[np.newaxis, :]
        greater += int(np.count_nonzero(differences > 0.0))
        less += int(np.count_nonzero(differences < 0.0))

    delta = (greater - less) / (n_left * n_right)
    return float(delta)
