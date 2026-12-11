"""Unit tests for the ridge-regularized CCA estimator (REQ-16, REQ-17 groundwork).

The generator is analytic: three independent latent factors drive both sides, so the true canonical
correlations above the latent rank are zero and the first three are 1 minus the noise contribution.
Tolerances:

- ``reg = 0`` reproduces the exact unregularized solution, so the variate correlation identity holds
  at ``1e-10`` (the whitening eigenvalue floor is ``1e-12`` relative and contributes ~1e-12);
- with the default ridge of ``1e-6`` the correlations are shrunk towards zero by a relative amount
  of order ``reg / lambda_min``, which is why the 1.0 assertion is only made with ``reg = 0``.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from john_connor.core.errors import ValidationFailure
from john_connor.representations.metrics import CCAResult, cca

pytestmark = pytest.mark.unit

SEED = 20261211
LATENT_RANK = 3
NOISE_SIGMA = 0.01

FloatMatrix = NDArray[np.float64]


def _shared_latent(
    n: int = 400, p: int = 4, q: int = 3, seed: int = SEED
) -> tuple[FloatMatrix, FloatMatrix, FloatMatrix]:
    """Return ``(X, Y, latent)`` from a common latent factor plus tiny independent noise."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n, LATENT_RANK))
    left_map = rng.standard_normal((LATENT_RANK, p))
    right_map = rng.standard_normal((LATENT_RANK, q))
    left = latent @ left_map + NOISE_SIGMA * rng.standard_normal((n, p))
    right = latent @ right_map + NOISE_SIGMA * rng.standard_normal((n, q))
    return left, right, latent


def test_correlated_latent_data_yields_first_correlation_near_one() -> None:
    """Three shared factors give three correlations near 1 and the rest near 0."""
    left, right, _ = _shared_latent()
    result = cca(left, right)

    assert result.canonical_correlations.shape == (LATENT_RANK,)
    assert result.canonical_correlations[0] > 0.99
    assert np.all(result.canonical_correlations[:LATENT_RANK] > 0.95)
    assert np.all(result.canonical_correlations < 1.0)


def test_canonical_correlations_are_descending_and_bounded() -> None:
    """``M-07`` requires descending canonical correlations inside ``[0, 1]``."""
    rng = np.random.default_rng(SEED)
    left = rng.standard_normal((120, 5))
    right = rng.standard_normal((120, 5))
    result = cca(left, right)

    correlations = result.canonical_correlations
    assert correlations.shape == (5,)
    assert np.all(correlations >= 0.0)
    assert np.all(correlations <= 1.0)
    assert np.all(np.diff(correlations) <= 1e-12)


def test_zero_ridge_recovers_unit_correlations_for_identical_inputs() -> None:
    """Without ridge, CCA of a matrix with itself is the identity pencil."""
    left, _, _ = _shared_latent()
    result = cca(left, left.copy(), reg=0.0)

    assert np.allclose(result.canonical_correlations, 1.0, atol=1e-12)
    assert result.reg == 0.0


def test_variates_correlate_at_the_reported_value() -> None:
    """With ``reg = 0`` the Pearson correlation of each variate pair equals the canonical value."""
    left, right, _ = _shared_latent()
    result = cca(left, right, reg=0.0)

    for index, expected in enumerate(result.canonical_correlations):
        measured = float(np.corrcoef(result.x_scores[:, index], result.y_scores[:, index])[0, 1])
        assert measured == pytest.approx(float(expected), abs=1e-10)
    assert np.allclose(
        result.x_scores,
        (left - left.mean(axis=0)) @ result.x_weights,
        atol=1e-12,
    )
    assert np.allclose(
        result.y_scores,
        (right - right.mean(axis=0)) @ result.y_weights,
        atol=1e-12,
    )


def test_weights_have_the_documented_sign_convention() -> None:
    """The largest-magnitude loading of every canonical direction is positive."""
    left, right, _ = _shared_latent()
    result = cca(left, right)

    for column in range(result.canonical_correlations.size):
        column_values = result.x_weights[:, column]
        assert column_values[int(np.argmax(np.abs(column_values)))] > 0.0
    assert result.x_weights.shape == (left.shape[1], LATENT_RANK)
    assert result.y_weights.shape == (right.shape[1], LATENT_RANK)


def test_regularization_keeps_collinear_input_stable() -> None:
    """A duplicated column makes the covariance singular; ridge keeps every value finite."""
    left, right, _ = _shared_latent()
    duplicated = np.hstack((left, left[:, :1]))

    result = cca(duplicated, right, reg=1e-6)

    assert result.x_weights.shape == (duplicated.shape[1], LATENT_RANK)
    assert np.all(np.isfinite(result.x_weights))
    assert np.all(np.isfinite(result.canonical_correlations))
    assert np.all(result.canonical_correlations <= 1.0)
    assert np.all(np.diff(result.canonical_correlations) <= 1e-12)


def test_larger_ridge_shrinks_correlations_monotonically() -> None:
    """Ridge trades correlation for stability, so the first correlation cannot rise with ``reg``."""
    left, right, _ = _shared_latent()
    values = [
        float(cca(left, right, reg=ridge).canonical_correlations[0]) for ridge in (0.0, 1e-3, 1e-1)
    ]

    assert values[0] >= values[1] >= values[2]
    assert values[0] > 0.99


def test_truncation_returns_the_leading_pairs() -> None:
    """``n_components`` returns a prefix of the full canonical series."""
    left, right, _ = _shared_latent()
    full = cca(left, right)
    truncated = cca(left, right, n_components=2)

    assert truncated.canonical_correlations.shape == (2,)
    assert np.allclose(
        truncated.canonical_correlations, full.canonical_correlations[:2], atol=1e-12
    )
    assert truncated.x_weights.shape == (left.shape[1], 2)


def test_cca_is_deterministic() -> None:
    """Two calls on the same bits return identical weights and correlations."""
    left, right, _ = _shared_latent()
    first = cca(left, right)
    second = cca(left, right)

    assert np.array_equal(first.x_weights, second.x_weights)
    assert np.array_equal(first.y_weights, second.y_weights)
    assert np.array_equal(first.canonical_correlations, second.canonical_correlations)


def test_cca_rejects_sample_count_mismatch() -> None:
    """CCA is a paired-observation estimator."""
    rng = np.random.default_rng(SEED)
    with pytest.raises(ValidationFailure, match="same number of samples"):
        cca(rng.standard_normal((50, 3)), rng.standard_normal((51, 3)))


def test_cca_rejects_invalid_regularization_and_components() -> None:
    """Negative or non-finite ridge, and an out-of-range component count, are caller errors."""
    left, right, _ = _shared_latent(n=60)

    with pytest.raises(ValidationFailure, match="reg"):
        cca(left, right, reg=-1e-6)
    with pytest.raises(ValidationFailure, match="reg"):
        cca(left, right, reg=float("inf"))
    with pytest.raises(ValidationFailure, match="reg must be a number"):
        cca(left, right, reg="1e-6")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure, match="n_components"):
        cca(left, right, n_components=4)
    with pytest.raises(ValidationFailure, match="n_components"):
        cca(left, right, n_components=0)


def test_cca_rejects_constant_block() -> None:
    """A zero-variance side has no canonical directions."""
    left, right, _ = _shared_latent(n=80)

    with pytest.raises(ValidationFailure, match="zero variance"):
        cca(np.full((80, 3), 2.0), right)
    with pytest.raises(ValidationFailure, match="zero variance"):
        cca(left, np.full((80, 3), -1.0), reg=1e-3)


def test_to_dict_is_json_friendly() -> None:
    """The summary carries ``n``, ``reg`` and the correlations; weights stay out of the payload."""
    left, right, _ = _shared_latent(n=100)
    payload = cca(left, right).to_dict()

    assert payload["n_samples"] == 100
    assert payload["reg"] == pytest.approx(1e-6)
    assert isinstance(payload["canonical_correlations"], list)
    assert "x_weights" not in payload
    assert "x_scores" not in payload


def test_result_is_frozen() -> None:
    """A result cannot be mutated after construction."""
    left, right, _ = _shared_latent(n=40)
    result: CCAResult = cca(left, right)

    with pytest.raises(AttributeError):
        result.reg = 0.5  # type: ignore[misc]
