"""Unit tests for SVCCA with per-side variance truncation (REQ-16, protocol metric M-07).

The fixture builds matrices with a *known* spectrum: the singular values are set explicitly, so the
explained-variance ratios (and therefore the retained dimension for any threshold) are analytic
rather than observed. Tolerances:

- identical inputs give canonical correlations of exactly 1 up to round-off (``1e-12``): PCA scores
  have diagonal covariance, so CCA of a matrix with itself is the identity pencil;
- independent inputs are asserted below ``0.5`` rather than "lower than identity", because a bare
  inequality would pass for a broken estimator that returns 0.999.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from john_connor.core.errors import ValidationFailure
from john_connor.representations.metrics import SVCCAResult, svcca

pytestmark = pytest.mark.unit

SEED = 20261211
VARIANCE_TARGETS = (50.0, 30.0, 15.0, 4.0, 1.0)
RATIOS = np.array(VARIANCE_TARGETS) / float(np.sum(VARIANCE_TARGETS))

FloatMatrix = NDArray[np.float64]


def _spectrum_matrix(n: int, variances: tuple[float, ...], seed: int) -> FloatMatrix:
    """Return an ``n x len(variances)`` matrix whose per-direction sample variance is exact.

    The columns are centred and the singular values are set to ``sqrt(variance * (n - 1))``, so the
    PCA spectrum is ``variances`` and the explained-variance ratios are analytic.
    """
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, len(variances)))
    raw = raw - raw.mean(axis=0)
    left, _, right = np.linalg.svd(raw, full_matrices=False)
    target = np.sqrt(np.asarray(variances, dtype=np.float64) * (n - 1))
    matrix: FloatMatrix = (left * target) @ right
    return matrix


def test_identical_inputs_give_unit_correlations() -> None:
    """SVCCA of a matrix against itself has every canonical correlation equal to 1.

    ``variance_retained=1.0`` keeps all five analytic directions so the shape assertion is about the
    estimator, not about the default truncation (covered separately below).
    """
    data = _spectrum_matrix(300, VARIANCE_TARGETS, SEED)
    result = svcca(data, data.copy(), variance_retained=1.0)

    assert result.canonical_correlations.shape == (len(VARIANCE_TARGETS),)
    assert np.allclose(result.canonical_correlations, 1.0, atol=1e-12)
    assert result.similarity == pytest.approx(1.0, abs=1e-12)
    assert result.n_samples == 300


def test_independent_inputs_give_lower_similarity() -> None:
    """Independent draws must be clearly below identity, with bounded descending correlations."""
    left = _spectrum_matrix(300, VARIANCE_TARGETS, SEED)
    right = _spectrum_matrix(300, VARIANCE_TARGETS, SEED + 1)

    independent = svcca(left, right)
    identical = svcca(left, left.copy())

    assert independent.similarity < 0.5
    assert independent.similarity < identical.similarity
    assert np.all(independent.canonical_correlations >= 0.0)
    assert np.all(independent.canonical_correlations <= 1.0)
    assert np.all(np.diff(independent.canonical_correlations) <= 1e-12)


def test_variance_retention_selects_expected_dimensions() -> None:
    """The retained dimension is the smallest ``k`` whose cumulative ratio reaches the threshold."""
    data = _spectrum_matrix(400, VARIANCE_TARGETS, SEED)
    cumulative = np.cumsum(RATIOS)

    assert cumulative[3] == pytest.approx(0.99, abs=1e-12)

    at_99 = svcca(data, data, variance_retained=0.99)
    assert at_99.x_dim == 4
    assert at_99.y_dim == 4
    assert at_99.x_variance_retained == pytest.approx(cumulative[3], abs=1e-9)
    assert at_99.x_variance_retained >= 0.99

    at_95 = svcca(data, data, variance_retained=0.95)
    assert at_95.x_dim == 3
    assert at_95.x_variance_retained == pytest.approx(cumulative[2], abs=1e-9)

    everything = svcca(data, data, variance_retained=1.0)
    assert everything.x_dim == len(VARIANCE_TARGETS)
    assert everything.x_variance_retained == pytest.approx(1.0, abs=1e-12)


def test_max_components_caps_both_sides() -> None:
    """An explicit cap can only reduce the retained dimension, never increase it."""
    left = _spectrum_matrix(200, VARIANCE_TARGETS, SEED)
    right = _spectrum_matrix(200, (40.0, 20.0, 10.0), SEED + 2)

    capped = svcca(left, right, variance_retained=1.0, max_components=2)

    assert capped.x_dim == 2
    assert capped.y_dim == 2
    assert capped.x_basis.shape == (len(VARIANCE_TARGETS), 2)
    assert capped.y_basis.shape == (3, 2)
    assert capped.canonical_correlations.shape == (2,)


def test_bases_are_orthonormal_and_scores_are_projections() -> None:
    """``x_scores`` is the projection of centred ``X`` onto the retained orthonormal basis."""
    data = _spectrum_matrix(150, VARIANCE_TARGETS, SEED)
    result = svcca(data, data, variance_retained=0.95)

    assert np.allclose(result.x_basis.T @ result.x_basis, np.eye(result.x_dim), atol=1e-12)
    expected = (data - data.mean(axis=0)) @ result.x_basis
    assert np.allclose(result.x_scores, expected, atol=1e-10)
    assert result.x_scores.shape == (150, result.x_dim)


def test_svcca_rejects_mismatched_samples_and_invalid_threshold() -> None:
    """Paired observations must align, and the retention threshold lives in ``(0, 1]``."""
    left = _spectrum_matrix(60, (5.0, 3.0, 1.0), SEED)
    right = _spectrum_matrix(61, (5.0, 3.0, 1.0), SEED)

    with pytest.raises(ValidationFailure, match="same number of samples"):
        svcca(left, right)
    for threshold in (0.0, -0.5, 1.5, float("nan")):
        with pytest.raises(ValidationFailure, match="variance_retained"):
            svcca(left, left, variance_retained=threshold)


def test_svcca_rejects_invalid_max_components_and_constant_input() -> None:
    """A non-positive cap and a zero-variance side are caller errors."""
    data = _spectrum_matrix(40, (4.0, 2.0, 1.0), SEED)

    with pytest.raises(ValidationFailure, match="max_components"):
        svcca(data, data, max_components=0)
    with pytest.raises(ValidationFailure, match="zero total variance"):
        svcca(np.full((40, 3), 1.0), data)


def test_to_dict_is_json_friendly() -> None:
    """The summary carries the protocol metric and the retained dimensions, no matrices."""
    data = _spectrum_matrix(90, VARIANCE_TARGETS, SEED)
    payload = svcca(data, data).to_dict()

    assert payload["n_samples"] == 90
    assert payload["x_dim"] == 4, "the protocol default retains 99% of the variance, i.e. four dims"
    assert payload["similarity"] == pytest.approx(1.0, abs=1e-12)
    assert isinstance(payload["canonical_correlations"], list)
    assert "x_basis" not in payload
    assert "x_scores" not in payload


def test_result_is_frozen() -> None:
    """A result cannot be mutated after construction."""
    data = _spectrum_matrix(50, (3.0, 2.0), SEED)
    result: SVCCAResult = svcca(data, data)

    with pytest.raises(AttributeError):
        result.similarity = 0.0  # type: ignore[misc]
