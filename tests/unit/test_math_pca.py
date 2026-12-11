"""Unit tests for the native PCA/SVD estimator and principal angles (REQ-15, AC-11).

Tolerances are stated per assertion and are never widened to hide a defect:

- the explained-variance path is compared against ``numpy.linalg.svd`` with ``rtol=1e-12`` because
  both sides run the same reduction, so only round-off separates them;
- the same spectrum is cross-checked against ``numpy.linalg.eigvalsh`` of the covariance matrix
  (a different LAPACK routine) with ``rtol=1e-10``, which is the AC-11 ``1e-8`` requirement applied
  with two decades of margin;
- principal angles are ``arccos`` of a singular value, so an *exactly* aligned pair returns
  ``~sqrt(eps) = 1.5e-8`` radians rather than a bitwise zero; the analytic comparison therefore uses
  ``atol=1e-8`` (the AC-11 figure) and the "identical inputs" check uses ``atol=1e-7``.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from john_connor.core.errors import ValidationFailure
from john_connor.representations.metrics import PCAResult, pca, principal_angles

pytestmark = pytest.mark.unit

SEED = 20261211
SIGNAL_RANK = 3
SIGNAL_SCALES = np.array([8.0, 5.0, 3.0])
NOISE_SIGMA = 0.25

FloatMatrix = NDArray[np.float64]


def _rank_three_problem(
    n: int, d: int, seed: int = SEED
) -> tuple[FloatMatrix, FloatMatrix, FloatMatrix]:
    """Return ``(X, signal, signal_basis)`` for a rank-3 structure plus isotropic noise.

    ``signal`` is exactly rank 3 with orthonormal row-space basis ``signal_basis`` (shape
    ``(3, d)``), so the analytic reference subspace is known by construction rather than inferred.
    """
    rng = np.random.default_rng(seed)
    signal_basis = np.linalg.qr(rng.standard_normal((d, SIGNAL_RANK)))[0].T
    # Orthonormal coordinates scaled to unit sample variance per direction: column norms are
    # ``scale * sqrt(n)``, so each signal direction carries variance ``scale**2`` (not ``1/n``).
    coordinates = np.linalg.qr(rng.standard_normal((n, SIGNAL_RANK)))[0] * (
        SIGNAL_SCALES * np.sqrt(n)
    )
    signal = coordinates @ signal_basis
    noise = NOISE_SIGMA * rng.standard_normal((n, d))
    return signal + noise, signal, signal_basis


def test_pca_matches_analytic_svd() -> None:
    """AC-11: ratios, angles and the rank-3 residual match the analytic SVD reference."""
    n, d = 240, 12
    data, signal, signal_basis = _rank_three_problem(n, d)
    result = pca(data, SIGNAL_RANK)

    centered = data - data.mean(axis=0)
    _, reference_singular, reference_components = np.linalg.svd(centered, full_matrices=False)
    reference_variance = reference_singular**2 / (n - 1)
    reference_ratio = reference_variance / reference_variance.sum()

    assert np.allclose(
        result.explained_variance_ratio, reference_ratio[:SIGNAL_RANK], rtol=1e-12, atol=1e-14
    )
    assert np.allclose(
        result.singular_values, reference_singular[:SIGNAL_RANK], rtol=1e-12, atol=1e-12
    )

    covariance = centered.T @ centered / (n - 1)
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
    assert np.allclose(result.explained_variance, eigenvalues[:SIGNAL_RANK], rtol=1e-10, atol=1e-10)

    # Directions: the sign is canonicalised, so compare magnitudes with the SVD reference.
    assert np.allclose(
        np.abs(result.components), np.abs(reference_components[:SIGNAL_RANK]), atol=1e-10
    )
    assert np.allclose(result.components @ result.components.T, np.eye(SIGNAL_RANK), atol=1e-12)

    reconstruction = result.scores @ result.components + result.mean
    measured_mse = float(np.sum((data - reconstruction) ** 2)) / n
    analytic_residual = float(np.sum(eigenvalues[SIGNAL_RANK:])) * (n - 1) / n
    assert abs(measured_mse - analytic_residual) <= 1e-8 * max(analytic_residual, 1.0)

    # Principal angles between the retained subspace and the injected rank-3 subspace.
    angles = principal_angles(result.components, signal)
    reference_cosine = np.linalg.svd(result.components @ signal_basis.T, compute_uv=False)
    reference_angles = np.sort(np.arccos(np.clip(reference_cosine, -1.0, 1.0)))
    assert angles.shape == (SIGNAL_RANK,)
    assert np.allclose(angles, reference_angles, atol=1e-8)
    assert float(angles.max()) < 0.2, (
        "the injected rank-3 signal must be recovered from 0.5-sigma noise"
    )


def test_explained_variance_ratios_sum_to_one() -> None:
    """A full decomposition explains every bit of the centred variance."""
    data, _, _ = _rank_three_problem(120, 9)
    result = pca(data)

    assert result.n_components == min(data.shape)
    assert float(result.explained_variance_ratio.sum()) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(result.explained_variance_ratio) <= 1e-15)


def test_full_decomposition_reconstructs_input() -> None:
    """With ``min(n, d)`` components the centred data is reproduced to round-off."""
    data, _, _ = _rank_three_problem(150, 7)
    result = pca(data)

    reconstruction = result.scores @ result.components + result.mean
    assert np.allclose(reconstruction, data, atol=1e-10)
    assert float(np.abs(reconstruction - data).max()) < 1e-10


def test_component_sign_convention_is_deterministic() -> None:
    """Each component's largest-magnitude loading is positive and repeat calls are identical."""
    data, _, _ = _rank_three_problem(90, 6)
    first = pca(data)
    second = pca(data)

    for component in first.components:
        peak = int(np.argmax(np.abs(component)))
        assert component[peak] > 0.0

    assert np.array_equal(first.components, second.components)
    assert np.array_equal(first.scores, second.scores)
    assert np.array_equal(first.explained_variance_ratio, second.explained_variance_ratio)


def test_scores_match_the_projection_of_centred_data() -> None:
    """``scores`` is exactly ``(X - mean) @ components.T`` in float64."""
    data, _, _ = _rank_three_problem(80, 5)
    result = pca(data, 2)

    expected = (data - result.mean) @ result.components.T
    assert np.allclose(result.scores, expected, atol=1e-12)
    assert result.scores.shape == (80, 2)
    assert result.n_samples == 80
    assert result.n_features == 5


def test_principal_angles_identical_and_orthogonal() -> None:
    """Identical subspaces give zero radians; complementary subspaces give pi/2."""
    rng = np.random.default_rng(SEED)
    data = rng.standard_normal((64, 8))

    identical = principal_angles(data, data.copy())
    assert float(identical.max()) <= 1e-7, (
        "arccos near 1 returns ~sqrt(eps) rather than exactly zero"
    )

    rotated = principal_angles(data, data @ np.linalg.qr(rng.standard_normal((8, 8)))[0])
    assert float(rotated.max()) <= 1e-7

    left = rng.standard_normal((64, 8))
    left[:, 4:] = 0.0
    right = rng.standard_normal((64, 8))
    right[:, :4] = 0.0
    orthogonal = principal_angles(left, right)
    assert orthogonal.shape == (4,)
    assert np.allclose(orthogonal, np.pi / 2.0, atol=1e-8)


def test_principal_angles_respect_n_components() -> None:
    """``n_components`` caps the angle count; a cap above the rank changes nothing.

    The cap truncates *both* bases to their leading directions, which defines a different subspace
    pair than the full bases, so the capped angles are not a prefix of the full ones - only the
    count is bounded. A cap at or above the numerical rank must reproduce the full result.
    """
    data, signal, _ = _rank_three_problem(70, 6)
    retained = pca(data, SIGNAL_RANK).components
    full = principal_angles(retained, signal)
    at_rank = principal_angles(retained, signal, SIGNAL_RANK)
    capped = principal_angles(retained, signal, 2)

    assert full.shape == (SIGNAL_RANK,)
    assert np.allclose(at_rank, full, atol=1e-12)
    assert capped.shape == (2,)
    assert np.all(capped >= 0.0)
    assert np.all(capped <= np.pi / 2.0)


def test_pca_rejects_out_of_range_components() -> None:
    """Asking for more components than ``min(n, d)`` is a caller error, never a truncation."""
    data = np.arange(24, dtype=np.float64).reshape(6, 4)

    with pytest.raises(ValidationFailure, match="n_components"):
        pca(data, 5)
    with pytest.raises(ValidationFailure, match="n_components"):
        pca(data, 0)
    with pytest.raises(ValidationFailure, match="n_components"):
        pca(data, -1)


def test_pca_rejects_constant_matrix() -> None:
    """A zero-variance matrix has no principal directions."""
    constant = np.full((10, 3), 2.5)

    with pytest.raises(ValidationFailure, match="zero total variance"):
        pca(constant)
    with pytest.raises(ValidationFailure, match="zero total variance"):
        pca(np.zeros((10, 4)))


def test_pca_rejects_non_finite_and_one_dimensional_input() -> None:
    """The validation gate rejects rank-1 input and non-finite values before any reduction."""
    with pytest.raises(ValidationFailure, match="two-dimensional"):
        pca(np.arange(10, dtype=np.float64))
    with pytest.raises(ValidationFailure, match="non-finite"):
        pca(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValidationFailure, match="non-finite"):
        pca(np.array([[1.0, np.inf], [2.0, 3.0]]))
    with pytest.raises(ValidationFailure, match="at least 2 rows"):
        pca(np.array([[1.0, 2.0]]))


def test_principal_angles_reject_incompatible_inputs() -> None:
    """Different widths, zero matrices and an oversized component cap are all rejected."""
    with pytest.raises(ValidationFailure, match="common feature dimension"):
        principal_angles(np.ones((5, 3)), np.ones((5, 4)))
    with pytest.raises(ValidationFailure, match="all-zero"):
        principal_angles(np.zeros((5, 3)), np.ones((5, 3)))
    with pytest.raises(ValidationFailure, match="n_components"):
        principal_angles(np.ones((5, 3)) + np.eye(5, 3), np.ones((4, 3)) + np.eye(4, 3), 4)


def test_to_dict_is_json_friendly() -> None:
    """The summary is made of plain floats and lists, suitable for a manifest payload."""
    data, _, _ = _rank_three_problem(40, 4)
    payload = pca(data, 2).to_dict()

    assert isinstance(payload, dict)
    assert payload["n_samples"] == 40
    assert payload["n_features"] == 4
    assert payload["n_components"] == 2
    assert isinstance(payload["mean"], list)
    assert isinstance(payload["components"], list)
    assert isinstance(payload["components"][0], list)
    assert all(isinstance(value, float) for value in payload["mean"])
    assert len(payload["explained_variance_ratio"]) == 2


def test_pca_result_is_frozen() -> None:
    """A result cannot be mutated after construction (it feeds manifests and reports)."""
    result: PCAResult = pca(np.arange(20, dtype=np.float64).reshape(5, 4), 2)

    with pytest.raises(AttributeError):
        result.components = np.zeros((2, 4))  # type: ignore[misc]
