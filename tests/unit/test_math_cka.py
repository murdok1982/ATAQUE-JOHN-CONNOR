"""Unit tests for linear and RBF CKA (REQ-16, AC-12, protocol metrics M-05/M-06).

CKA is a normalized Frobenius cosine, so the analytic identities are exact up to round-off:
``cka(X, X) = 1``, symmetry, invariance to an orthogonal change of features and to an isotropic
rescaling. Tolerances:

- identities and invariances use ``1e-12`` (a few ulp of a ratio whose terms are exactly equal);
- the RBF variant is compared against an explicit bandwidth with ``1e-9`` because the default
  bandwidth comes from a median heuristic evaluated through a Gram expansion, which perturbs the
  bandwidth by ~1e-16 relative before it reaches the kernel.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from john_connor.core.errors import ResourceLimitError, ValidationFailure
from john_connor.representations.metrics import (
    RBF_KERNEL_MAX_ELEMENTS,
    RBF_MEDIAN_MAX_POINTS,
    cka,
    linear_cka,
    rbf_cka,
)

pytestmark = pytest.mark.unit

SEED = 20261211
FloatMatrix = NDArray[np.float64]


def _orthonormal(rows: int, columns: int, seed: int) -> FloatMatrix:
    """Return a matrix with orthonormal columns (``Q.T @ Q == I``)."""
    rng = np.random.default_rng(seed)
    return np.asarray(np.linalg.qr(rng.standard_normal((rows, columns)))[0])


def _data(n: int = 120, p: int = 6, seed: int = SEED) -> FloatMatrix:
    return np.asarray(np.random.default_rng(seed).standard_normal((n, p)))


def test_identical_inputs_give_one() -> None:
    """``cka(X, X) == 1`` for both kernels, including a rectangular feature map."""
    data = _data()
    assert linear_cka(data, data.copy()) == pytest.approx(1.0, abs=1e-12)
    assert rbf_cka(data, data.copy()) == pytest.approx(1.0, abs=1e-12)

    rotated = data @ _orthonormal(6, 6, SEED + 1)
    assert linear_cka(data, rotated) == pytest.approx(1.0, abs=1e-12)


def test_symmetry() -> None:
    """``cka(X, Y) == cka(Y, X)`` for both kernels, including different widths.

    RBF symmetry across widths is checked with an explicit bandwidth: the median heuristic needs a
    shared feature space (documented), while the kernel comparison itself does not.
    """
    left = _data(80, 5, SEED)
    right = _data(80, 3, SEED + 7)

    assert linear_cka(left, right) == pytest.approx(linear_cka(right, left), abs=1e-12)
    assert rbf_cka(left, right, gamma=0.3) == pytest.approx(
        rbf_cka(right, left, gamma=0.3), abs=1e-12
    )
    assert rbf_cka(right, right, gamma=0.3) == pytest.approx(1.0, abs=1e-12)


def test_bounded_between_zero_and_one() -> None:
    """Independent, anti-correlated and sign-flipped samples all stay inside ``[0, 1]``."""
    rng = np.random.default_rng(SEED)
    for _ in range(6):
        left = rng.standard_normal((60, 4))
        right = rng.standard_normal((60, 4))
        wide = rng.standard_normal((60, 7))
        for value in (
            linear_cka(left, wide),
            linear_cka(left, -right),
            linear_cka(left, 4.0 * right + 3.0),
            rbf_cka(left, right),
            rbf_cka(left, wide, gamma=0.1),
        ):
            assert 0.0 <= value <= 1.0


def test_invariant_to_orthogonal_transform() -> None:
    """CKA is invariant to an orthogonal change of basis of either feature space (M-05)."""
    left = _data(90, 5, SEED)
    right = _data(90, 5, SEED + 2)
    reference = linear_cka(left, right)

    rotation = _orthonormal(5, 5, SEED + 3)
    assert linear_cka(left @ rotation, right) == pytest.approx(reference, abs=1e-12)
    assert linear_cka(left, right @ np.linalg.qr(rotation.T)[0]) == pytest.approx(
        reference, abs=1e-12
    )

    # Non-square orthonormal map: 5 features -> 8 features, same geometry.
    embedding = _orthonormal(5, 8, SEED + 4)
    assert linear_cka(left @ embedding, right) == pytest.approx(reference, abs=1e-12)


def test_invariant_to_isotropic_scaling() -> None:
    """Scaling either operand by a positive constant cancels exactly in the ratio."""
    left = _data(70, 4, SEED)
    right = _data(70, 4, SEED + 1)
    reference = linear_cka(left, right)

    assert linear_cka(3.5 * left, right) == pytest.approx(reference, abs=1e-12)
    assert linear_cka(left, 0.001 * right) == pytest.approx(reference, abs=1e-12)


def test_rbf_median_heuristic_bandwidth() -> None:
    """The default bandwidth is ``1 / median(pooled squared distance)`` (M-06)."""
    left = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    right = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])

    pooled = np.vstack((left, right))
    differences = pooled[:, None, :] - pooled[None, :, :]
    squared = np.einsum("ijk,ijk->ij", differences, differences)
    upper = np.triu_indices(pooled.shape[0], k=1)
    expected_gamma = 1.0 / float(np.median(squared[upper]))

    assert rbf_cka(left, right) == pytest.approx(rbf_cka(left, right, expected_gamma), abs=1e-12)
    assert 0.0 < rbf_cka(left, right) <= 1.0


def test_rbf_explicit_gamma_is_orthogonally_invariant() -> None:
    """With a fixed bandwidth, rotating one side preserves its kernel exactly."""
    left = _data(90, 5, SEED)
    right = _data(90, 4, SEED + 5)
    gamma = 0.25
    reference = rbf_cka(left, right, gamma)

    assert rbf_cka(left @ _orthonormal(5, 5, SEED + 6), right, gamma) == pytest.approx(
        reference, abs=1e-9
    )


def test_rbf_separates_identical_from_independent_samples() -> None:
    """Identity is 1, an independent draw is far lower, and a shifted draw lower still."""
    left = _data(150, 6, SEED)
    right = _data(150, 6, SEED + 11)

    identical = rbf_cka(left, left.copy())
    independent = rbf_cka(left, right)
    shifted = rbf_cka(left, 5.0 * right + 20.0)

    assert identical == pytest.approx(1.0, abs=1e-12)
    assert independent < 0.5
    assert shifted < independent


def test_rbf_cka_is_deterministic_across_calls() -> None:
    """The median heuristic and the kernels are reproducible bit for bit with no RNG involved."""
    left = _data(64, 3, SEED)
    right = _data(64, 3, SEED + 9)

    assert rbf_cka(left, right) == rbf_cka(left, right)


def test_rbf_cka_handles_pooled_samples_above_the_subsample_cap() -> None:
    """Above the cap the heuristic uses the documented deterministic subsample and stays stable."""
    samples = RBF_MEDIAN_MAX_POINTS // 2 + 40
    left = _data(samples, 3, SEED)
    right = _data(samples, 3, SEED + 1)

    first = rbf_cka(left, right)
    second = rbf_cka(left, right)

    assert first == second
    assert 0.0 <= first <= 1.0


def test_cka_facade_dispatch() -> None:
    """The facade selects the estimator and rejects combinations that make no sense."""
    left = _data(40, 3, SEED)
    right = _data(40, 3, SEED + 1)

    assert cka(left, right) == linear_cka(left, right)
    assert cka(left, right, kernel="linear") == linear_cka(left, right)
    assert cka(left, right, kernel="rbf", gamma=0.5) == rbf_cka(left, right, gamma=0.5)

    with pytest.raises(ValidationFailure, match="gamma is only meaningful"):
        cka(left, right, kernel="linear", gamma=0.5)
    with pytest.raises(ValidationFailure, match="unknown CKA kernel"):
        cka(left, right, kernel="polynomial")  # type: ignore[arg-type]


def test_cka_rejects_one_dimensional_and_non_finite_input() -> None:
    """The estimator never promotes or repairs an invalid operand."""
    with pytest.raises(ValidationFailure, match="two-dimensional"):
        linear_cka(np.arange(10, dtype=np.float64), np.arange(10, dtype=np.float64))
    with pytest.raises(ValidationFailure, match="non-finite"):
        linear_cka(np.array([[1.0, np.nan], [2.0, 3.0]]), np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValidationFailure, match="non-finite"):
        rbf_cka(np.ones((5, 2)), np.array([[1.0, 2.0], [3.0, np.inf]]).repeat(3, axis=0)[:5])


def test_cka_rejects_sample_count_mismatch() -> None:
    """Paired-observation estimators require the two row counts to agree."""
    with pytest.raises(ValidationFailure, match="same number of samples"):
        linear_cka(np.ones((10, 3)) + np.eye(10, 3), np.ones((11, 3)) + np.eye(11, 3))
    with pytest.raises(ValidationFailure, match="same number of samples"):
        rbf_cka(np.ones((10, 3)) + np.eye(10, 3), np.ones((11, 3)) + np.eye(11, 3))


def test_cka_rejects_constant_feature_block() -> None:
    """Zero variance makes the ratio 0/0; it must be reported, not silently scored as 0."""
    constant = np.full((8, 3), 2.0)
    varying = np.arange(24, dtype=np.float64).reshape(8, 3)

    with pytest.raises(ValidationFailure, match="zero-variance"):
        linear_cka(constant, varying)
    with pytest.raises(ValidationFailure, match="zero-variance"):
        linear_cka(varying, constant)


def test_rbf_cka_rejects_degenerate_pooled_sample() -> None:
    """Coincident rows make the median heuristic undefined, and a constant sample has no kernel."""
    constant = np.full((6, 2), 1.5)

    with pytest.raises(ValidationFailure, match="degenerate"):
        rbf_cka(constant, constant)
    with pytest.raises(ValidationFailure, match="centred kernel matrix is identically zero"):
        rbf_cka(constant, constant, gamma=0.5)


def test_rbf_cka_requires_shared_width_for_the_heuristic() -> None:
    """The pooled median needs one feature space; different widths need an explicit bandwidth."""
    left = _data(30, 4, SEED)
    right = _data(30, 6, SEED + 1)

    with pytest.raises(ValidationFailure, match="shared feature space"):
        rbf_cka(left, right)
    assert 0.0 <= rbf_cka(left, right, gamma=0.25) <= 1.0


def test_rbf_cka_rejects_non_positive_gamma() -> None:
    """A bandwidth must be strictly positive."""
    left = _data(20, 2, SEED)
    right = _data(20, 2, SEED + 1)

    with pytest.raises(ValidationFailure, match="strictly positive"):
        rbf_cka(left, right, gamma=0.0)
    with pytest.raises(ValidationFailure, match="strictly positive"):
        rbf_cka(left, right, gamma=-1.0)
    with pytest.raises(ValidationFailure, match="strictly positive"):
        rbf_cka(left, right, gamma=float("nan"))
    with pytest.raises(ValidationFailure, match="gamma must be a number"):
        rbf_cka(left, right, gamma="0.5")  # type: ignore[arg-type]


def test_rbf_cka_rejects_a_quadratic_kernel_above_the_ceiling() -> None:
    """RBF CKA allocates ``n x n`` kernels; the bound is checked before any allocation."""
    samples = int(np.sqrt(RBF_KERNEL_MAX_ELEMENTS)) + 1
    rng = np.random.default_rng(SEED)
    left = rng.standard_normal((samples, 1))
    right = rng.standard_normal((samples, 1))

    with pytest.raises(ResourceLimitError, match="quadratic"):
        rbf_cka(left, right, gamma=0.5)


def test_linear_cka_rejects_an_oversized_within_set_gram() -> None:
    """``M-05`` forms ``d x d`` Gram matrices; the element ceiling is a hard, explicit limit."""
    wide = np.arange(4 * 4_200, dtype=np.float64).reshape(4, 4_200) * 1e-3
    other = np.arange(4 * 4_200, dtype=np.float64).reshape(4, 4_200) * 2e-3

    with pytest.raises(ResourceLimitError, match="Gram matrix"):
        linear_cka(wide, other)
