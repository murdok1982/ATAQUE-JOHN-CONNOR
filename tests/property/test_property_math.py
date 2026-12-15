"""Hypothesis properties for the native mathematics kernel (AC-12, REQ-15).

The properties below are the analytic laws the estimators must satisfy for *every* admissible input,
not spot checks on a fixture:

- CKA is a Frobenius cosine, so it is symmetric, bounded by 1, and equal to 1 for identical inputs;
- the PCA spectrum is invariant to an orthogonal change of feature basis, the retained directions
  are orthonormal, and a full decomposition reconstructs the input.

``max_examples=200`` is the AC-12 figure. ``deadline=None`` is deliberate: the estimators are BLAS
calls whose wall time varies with the drawn shape, so a per-example deadline would test the host's
load rather than the code.

Domain restriction, stated rather than hidden: Hypothesis happily draws columns whose standard
deviation is ~1e-156, for which the centred Gram matrix underflows to exactly zero. That is a
*numerically constant* operand, and both estimators document (and unit-test) that a constant operand
is undefined, so the properties require a standard deviation of at least ``1e-6`` per column. The
filter is on the mathematically relevant condition, not on the seed. The run is "no network" by
construction (numpy only).
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from john_connor.representations.metrics import linear_cka, pca, rbf_cka

pytestmark = pytest.mark.property

MAX_EXAMPLES = 200
ELEMENTS = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False)
PROPERTY_SETTINGS = settings(
    max_examples=MAX_EXAMPLES,
    deadline=None,
    suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
)


@PROPERTY_SETTINGS
@given(data=st.data())
def test_cka_metric_properties(data: st.DataObject) -> None:
    """AC-12: ``0 <= cka <= 1``, symmetry, and identity across 200 generated shapes.

    Identity is asserted only for operands with at least one varying feature, which is the
    documented domain of the estimator (a constant block makes ``M-05`` a 0/0 ratio).
    """
    n_samples = data.draw(st.integers(min_value=2, max_value=30))
    left_features = data.draw(st.integers(min_value=1, max_value=6))
    right_features = data.draw(st.integers(min_value=1, max_value=6))
    left = data.draw(arrays(np.float64, (n_samples, left_features), elements=ELEMENTS))
    right = data.draw(arrays(np.float64, (n_samples, right_features), elements=ELEMENTS))

    assume(bool(np.all(np.std(left, axis=0) >= 1e-6)))
    assume(bool(np.all(np.std(right, axis=0) >= 1e-6)))

    forward = linear_cka(left, right)
    assert 0.0 <= forward <= 1.0
    assert abs(forward - linear_cka(right, left)) <= 1e-12
    assert abs(linear_cka(left, left.copy()) - 1.0) <= 1e-12
    assert abs(linear_cka(right, right.copy()) - 1.0) <= 1e-12


@PROPERTY_SETTINGS
@given(data=st.data())
def test_rbf_cka_bounds_and_symmetry(data: st.DataObject) -> None:
    """The RBF variant keeps the same algebraic laws for an explicit bandwidth."""
    n_samples = data.draw(st.integers(min_value=2, max_value=12))
    features = data.draw(st.integers(min_value=1, max_value=4))
    left = data.draw(arrays(np.float64, (n_samples, features), elements=ELEMENTS))
    right = data.draw(arrays(np.float64, (n_samples, features), elements=ELEMENTS))
    gamma = data.draw(
        st.floats(min_value=1e-3, max_value=5.0, allow_nan=False, allow_infinity=False)
    )

    assume(bool(np.all(np.std(left, axis=0) >= 1e-6)))
    assume(bool(np.all(np.std(right, axis=0) >= 1e-6)))

    forward = rbf_cka(left, right, gamma)
    assert 0.0 <= forward <= 1.0
    assert abs(forward - rbf_cka(right, left, gamma)) <= 1e-12
    assert abs(rbf_cka(left, left.copy(), gamma) - 1.0) <= 1e-12


@PROPERTY_SETTINGS
@given(data=st.data())
def test_pca_shape_invariance(data: st.DataObject) -> None:
    """The PCA spectrum is invariant to an orthogonal feature rotation, and the fit is exact."""
    n_samples = data.draw(st.integers(min_value=4, max_value=24))
    n_features = data.draw(st.integers(min_value=2, max_value=6))
    matrix = data.draw(arrays(np.float64, (n_samples, n_features), elements=ELEMENTS))
    assume(bool(np.all(np.std(matrix, axis=0) >= 1e-6)))

    generator = data.draw(arrays(np.float64, (n_features, n_features), elements=ELEMENTS))
    generator_scale = float(np.max(np.abs(generator))) if generator.size else 0.0
    assume(generator_scale > 0.0)
    # Scale and flush subnormals before the determinant: subnormal draws (|x| ~ 1e-324) make
    # LAPACK's det divide by zero, which is a property of the test's conditioning check, not of the
    # estimator (PCA itself flushes subnormals before its SVD for the same reason).
    normalised_generator = generator / generator_scale
    normalised_generator[np.abs(normalised_generator) < float(np.finfo(np.float64).tiny)] = 0.0
    assume(abs(float(np.linalg.det(normalised_generator))) > 1e-3)
    rotation = np.linalg.qr(generator)[0]

    base = pca(matrix)
    rotated = pca(matrix @ rotation)

    expected_components = min(matrix.shape)
    assert base.n_components == expected_components
    assert rotated.n_components == expected_components

    # Spectrum invariance: an orthogonal change of basis cannot move the eigenvalues.
    assert np.allclose(
        base.explained_variance_ratio, rotated.explained_variance_ratio, rtol=1e-9, atol=1e-12
    )
    # Ratios are a probability distribution over the components, in descending order. A
    # rank-deficient draw legitimately yields zero-variance components; only the leader is
    # positive.
    assert float(base.explained_variance_ratio.sum()) == pytest.approx(1.0, abs=1e-10)
    assert np.all(base.explained_variance_ratio >= 0.0)
    assert base.explained_variance_ratio[0] > 0.0
    assert np.all(np.diff(base.explained_variance_ratio) <= 1e-14)

    # Directions are orthonormal with the documented positive-peak sign convention.
    assert np.allclose(base.components @ base.components.T, np.eye(expected_components), atol=1e-10)
    for component in base.components:
        assert component[int(np.argmax(np.abs(component)))] > 0.0

    # A full decomposition reconstructs the input to round-off relative to its own magnitude.
    reconstruction = base.scores @ base.components + base.mean
    tolerance = 1e-9 * max(1.0, float(np.abs(matrix).max()))
    assert np.allclose(reconstruction, matrix, atol=tolerance)
