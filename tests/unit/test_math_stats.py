"""Unit tests for native statistical inference (JC-024, REQ-19, AC-15).

The protocol fixes the machinery in ``RESEARCH_PROTOCOL.md`` section 10: percentile bootstrap
resampling at the instance level, a paired bootstrap over per-instance differences, a conservative
two-sided permutation test that always reports its permutation count, Holm-Bonferroni correction,
and Cliff's delta for ordinal effect size.

These tests pin the analytic identities (a zero difference has a degenerate interval, identical
groups give ``p = 1``, complete separation gives ``delta = +-1``), the deterministic behaviour for a
fixed seed, the calibration of the permutation test on pure noise, and every input boundary.
"""

from __future__ import annotations

import numpy as np
import pytest

from john_connor.core.errors import ValidationFailure
from john_connor.representations.stats import (
    BootstrapCI,
    bootstrap_ci,
    cliffs_delta,
    holm_bonferroni,
    paired_bootstrap_ci,
    permutation_test,
)

pytestmark = pytest.mark.unit


def test_bootstrap_ci_is_deterministic_and_contains_estimate() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    first = bootstrap_ci(values, n_resamples=2000, confidence=0.95, seed=7)
    second = bootstrap_ci(values, n_resamples=2000, confidence=0.95, seed=7)

    assert isinstance(first, BootstrapCI)
    assert first == second
    assert first.n_resamples == 2000
    assert first.confidence == 0.95
    assert first.estimate == pytest.approx(3.0)
    assert first.lower <= first.estimate <= first.upper
    assert first.lower <= first.upper
    assert all(np.isfinite(value) for value in (first.estimate, first.lower, first.upper))


def test_bootstrap_ci_coverage_on_normal_sample() -> None:
    # 50 independent samples of size 50 from N(10, 2): a 95% interval should cover the true mean
    # in the large majority of trials. The seed is fixed so the assertion is reproducible.
    rng = np.random.default_rng(2026)
    true_mean = 10.0
    trials = 50
    covered = 0
    for _ in range(trials):
        sample = rng.normal(true_mean, 2.0, size=50)
        interval = bootstrap_ci(sample, n_resamples=200, confidence=0.95, seed=11)
        assert interval.n_resamples == 200
        covered += int(interval.lower <= true_mean <= interval.upper)

    assert covered / trials >= 0.85


def test_paired_bootstrap_zero_difference_is_degenerate() -> None:
    sample = [0.2, 0.4, 0.6, 0.8, 1.0]
    interval = paired_bootstrap_ci(sample, sample, n_resamples=2000, seed=3)

    assert interval.estimate == 0.0
    assert interval.lower == 0.0
    assert interval.upper == 0.0
    assert interval.confidence == 0.95


def test_paired_bootstrap_known_shift_is_exact() -> None:
    interval = paired_bootstrap_ci([3.0, 4.0, 5.0, 6.0], [1.0, 2.0, 3.0, 4.0], seed=5)

    assert interval.estimate == pytest.approx(2.0)
    assert interval.lower == pytest.approx(2.0)
    assert interval.upper == pytest.approx(2.0)


@pytest.mark.parametrize(
    "values",
    [
        [],
        [1.0],
        [1.0, float("nan")],
        [1.0, float("inf")],
        [[1.0, 2.0]],
    ],
)
def test_bootstrap_rejects_invalid_samples(values: object) -> None:
    with pytest.raises(ValidationFailure):
        bootstrap_ci(values, seed=1)


@pytest.mark.parametrize("n_resamples", [1, 0, -5, 1_000_001, True, 2.5])
def test_bootstrap_rejects_invalid_resample_counts(n_resamples: object) -> None:
    with pytest.raises(ValidationFailure):
        bootstrap_ci([1.0, 2.0, 3.0], n_resamples=n_resamples, seed=1)


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, 1.5, float("nan"), True])
def test_bootstrap_rejects_invalid_confidence(confidence: object) -> None:
    with pytest.raises(ValidationFailure):
        bootstrap_ci([1.0, 2.0, 3.0], confidence=confidence, seed=1)


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_bootstrap_rejects_invalid_seed(seed: object) -> None:
    with pytest.raises(ValidationFailure):
        bootstrap_ci([1.0, 2.0, 3.0], seed=seed)


def test_paired_bootstrap_rejects_length_mismatch() -> None:
    with pytest.raises(ValidationFailure):
        paired_bootstrap_ci([1.0, 2.0, 3.0], [1.0, 2.0], seed=1)


def test_permutation_test_identical_groups_gives_p_one() -> None:
    sample = [0.1, 0.2, 0.3, 0.4, 0.5]
    result = permutation_test(sample, sample, n_permutations=199, seed=9)

    assert result.observed == 0.0
    assert result.p_value == 1.0
    assert result.n_permutations == 199


def test_permutation_test_complete_separation_gives_small_p() -> None:
    first = np.zeros(20)
    second = np.ones(20)
    result = permutation_test(first, second, n_permutations=199, seed=3)

    assert result.observed == pytest.approx(-1.0)
    assert result.n_permutations == 199
    assert result.p_value <= 1.0 / (1.0 + result.n_permutations)


def test_permutation_test_null_calibration() -> None:
    """AC-15: pure-noise nulls are conservatively calibrated and report the permutation count."""
    p_values = []
    for replicate in range(100):
        rng = np.random.default_rng(10_000 + replicate)
        first = rng.normal(0.0, 1.0, size=30)
        second = rng.normal(0.0, 1.0, size=30)
        result = permutation_test(first, second, n_permutations=199, seed=replicate)
        assert result.n_permutations == 199
        p_values.append(result.p_value)

    observed = np.asarray(p_values)
    assert 0.3 <= float(observed.mean()) <= 0.7
    # Conservative empirical rejection rate at alpha = 0.05 (AC-15 upper bound).
    assert float(np.mean(observed <= 0.05)) <= 0.075


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_permutation_test_reports_permutation_count(alternative: str) -> None:
    result = permutation_test(
        [1.0, 2.0, 3.0], [1.0, 2.0, 4.0], n_permutations=100, seed=2, alternative=alternative
    )

    assert result.n_permutations == 100
    assert result.p_value >= 1.0 / 101.0
    assert result.p_value <= 1.0


def test_permutation_test_is_seed_deterministic() -> None:
    first = [0.2, 0.9, 0.4, 1.1, 0.7, 0.5]
    second = [0.1, 0.3, 0.2, 0.4, 0.6, 0.2]
    assert permutation_test(first, second, seed=123) == permutation_test(first, second, seed=123)


@pytest.mark.parametrize("n_permutations", [99, 0, -1, True, 199.5])
def test_permutation_test_rejects_insufficient_permutations(n_permutations: object) -> None:
    with pytest.raises(ValidationFailure):
        permutation_test([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], n_permutations=n_permutations, seed=1)


def test_permutation_test_rejects_unknown_alternative() -> None:
    with pytest.raises(ValidationFailure):
        permutation_test([1.0, 2.0], [1.0, 3.0], alternative="smaller", seed=1)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ([], [1.0, 2.0]),
        ([1.0], [1.0, 2.0]),
        ([1.0, float("nan")], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, float("inf")]),
        ([[1.0, 2.0]], [1.0, 2.0]),
    ],
)
def test_permutation_test_rejects_invalid_samples(first: object, second: object) -> None:
    with pytest.raises(ValidationFailure):
        permutation_test(first, second, seed=1)


def test_holm_known_example() -> None:
    result = holm_bonferroni([0.01, 0.04, 0.03, 0.005], alpha=0.05)

    assert result.adjusted == pytest.approx((0.03, 0.06, 0.06, 0.02))
    assert result.rejected == (True, False, False, True)
    assert result.alpha == 0.05


def test_holm_preserves_order_and_is_monotone() -> None:
    p_values = [0.04, 0.001, 0.03, 0.02]
    result = holm_bonferroni(p_values)

    assert len(result.adjusted) == len(p_values)
    assert len(result.rejected) == len(p_values)
    # Adjusted p-values are never below the raw value they replace.
    assert all(adjusted >= raw for adjusted, raw in zip(result.adjusted, p_values, strict=True))
    # Once sorted by raw p-value, adjusted values are non-decreasing (monotone step-up).
    order = np.argsort(p_values)
    sorted_adjusted = [result.adjusted[int(index)] for index in order]
    assert sorted_adjusted == sorted(sorted_adjusted)


def test_holm_all_rejected() -> None:
    result = holm_bonferroni([0.001, 0.002, 0.003], alpha=0.05)
    assert all(result.rejected)
    assert all(adjusted <= 0.05 for adjusted in result.adjusted)


def test_holm_none_rejected() -> None:
    result = holm_bonferroni([0.5, 0.6, 0.9], alpha=0.05)
    assert not any(result.rejected)


def test_holm_single_hypothesis() -> None:
    result = holm_bonferroni([0.049], alpha=0.05)
    assert result.adjusted == pytest.approx((0.049,))
    assert result.rejected == (True,)


@pytest.mark.parametrize(
    "p_values",
    [
        [],
        [-0.01, 0.5],
        [0.5, 1.01],
        [0.5, float("nan")],
        [[0.1, 0.2]],
    ],
)
def test_holm_rejects_invalid_family(p_values: object) -> None:
    with pytest.raises(ValidationFailure):
        holm_bonferroni(p_values)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.5, 1.5, float("nan"), True])
def test_holm_rejects_invalid_alpha(alpha: object) -> None:
    with pytest.raises(ValidationFailure):
        holm_bonferroni([0.01, 0.02], alpha=alpha)


def test_cliffs_delta_identical_samples_are_zero() -> None:
    assert cliffs_delta([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    assert cliffs_delta([1.0, 1.0], [1.0, 1.0]) == 0.0


def test_cliffs_delta_complete_separation() -> None:
    assert cliffs_delta([2.0, 3.0, 4.0], [0.0, 1.0]) == 1.0
    assert cliffs_delta([0.0, 1.0], [2.0, 3.0, 4.0]) == -1.0


def test_cliffs_delta_is_antisymmetric_with_ties() -> None:
    first = [1.0, 2.0, 2.0, 3.0]
    second = [2.0, 2.0, 3.0]

    forward = cliffs_delta(first, second)
    backward = cliffs_delta(second, first)

    assert forward == pytest.approx(-backward)
    assert -1.0 <= forward <= 1.0
    assert forward == pytest.approx(-0.25)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ([], [1.0]),
        ([1.0], []),
        ([float("nan")], [1.0]),
        ([1.0], [float("inf")]),
        ([[1.0]], [1.0]),
    ],
)
def test_cliffs_delta_rejects_invalid_samples(first: object, second: object) -> None:
    with pytest.raises(ValidationFailure):
        cliffs_delta(first, second)
