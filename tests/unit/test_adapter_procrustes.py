"""Linear adapter families: closed-form recovery, held-out discipline and reflection policy.

The analytic references are exact. For an orthogonal ``Q`` and ``Y = X @ Q``:

- Procrustes must recover ``Q`` itself (centring commutes with a right multiplication), so the
  adapter weight is compared element-wise at ``1e-8``;
- ``W.T @ W = I`` is asserted at ``1e-10`` and ``det(W) = +1`` at ``1e-12``;
- the reflection policy is a declared choice, not a data-dependent guess: the default refuses an
  improper optimum, ``allow_reflection=True`` opts in.

For affine data ``Y = X @ A + b`` the least-squares solution recovers ``A`` and ``b`` within
``1e-6`` even with the default ``1e-6`` ridge, because the regularisation bias is ``O(reg / n)``
for the sample sizes used here (AC-16). Held-out scores come exclusively from
:func:`john_connor.latent_mapping.fitting.fit_adapter`.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from john_connor.adapters.affine import AffineAdapter
from john_connor.adapters.entity import AdapterType
from john_connor.adapters.identity import IdentityAdapter
from john_connor.adapters.orthogonal import OrthogonalAdapter
from john_connor.core.errors import CompatibilityError, ValidationFailure
from john_connor.latent_mapping import fit_adapter, held_out_split

pytestmark = pytest.mark.unit

SEED = 20261211
FloatMatrix = NDArray[np.float64]


def _orthogonal(dim: int, seed: int, *, proper: bool) -> FloatMatrix:
    """Return an orthogonal matrix with ``det = +1`` or ``det = -1``."""
    rng = np.random.default_rng(seed)
    candidate = np.asarray(np.linalg.qr(rng.standard_normal((dim, dim)))[0])
    if (float(np.linalg.det(candidate)) > 0.0) != proper:
        candidate = candidate.copy()
        candidate[:, 0] = -candidate[:, 0]
    return candidate


def _source(n: int = 200, dim: int = 4, seed: int = SEED) -> FloatMatrix:
    """Return a full-rank source matrix with a non-zero column mean (centring is exercised)."""
    rng = np.random.default_rng(seed)
    return np.asarray(rng.standard_normal((n, dim)) + np.arange(1, dim + 1), dtype=np.float64)


def test_orthogonal_recovers_known_rotation() -> None:
    """AC-13/AC-16: the fitted orthogonal operator is the ground-truth proper rotation."""
    source = _source(dim=4)
    rotation = _orthogonal(4, SEED + 1, proper=True)
    target = source @ rotation

    adapter = OrthogonalAdapter(src_dim=4, dst_dim=4)
    report = adapter.fit(source, target)

    assert np.abs(adapter.weight - rotation).max() < 1e-8
    assert np.linalg.norm(adapter.weight.T @ adapter.weight - np.eye(4)) < 1e-10
    assert float(np.linalg.det(adapter.weight)) == pytest.approx(1.0, abs=1e-12)
    assert np.abs(adapter.transform(source) - target).max() < 1e-8
    assert adapter.transform(source).dtype == np.float64
    assert adapter.transform(source).flags["C_CONTIGUOUS"] is True
    assert report.r2 > 0.999999
    assert report.n_train == source.shape[0]
    assert report.parameter_count == 16
    assert adapter.to_arrays()["weight"].shape == (4, 4)


def test_orthogonal_reflection_policy_is_explicit_and_deterministic() -> None:
    """An improper optimum is refused by default and accepted only when declared."""
    source = _source(dim=3)
    improper = _orthogonal(3, SEED + 2, proper=False)
    target = source @ improper

    denied = OrthogonalAdapter(src_dim=3, dst_dim=3)
    denied.fit(source, target)
    assert float(np.linalg.det(denied.weight)) == pytest.approx(1.0, abs=1e-12)
    assert not np.allclose(denied.weight, improper, atol=1e-3)
    assert np.linalg.norm(denied.transform(source) - target) > 1.0

    allowed = OrthogonalAdapter(src_dim=3, dst_dim=3, allow_reflection=True)
    allowed.fit(source, target)
    assert np.abs(allowed.weight - improper).max() < 1e-8
    assert float(np.linalg.det(allowed.weight)) == pytest.approx(-1.0, abs=1e-12)
    assert np.abs(allowed.transform(source) - target).max() < 1e-8

    # Re-fitting the same declaration is deterministic.
    repeated = OrthogonalAdapter(src_dim=3, dst_dim=3, allow_reflection=True)
    repeated.fit(source, target)
    assert np.array_equal(allowed.weight, repeated.weight)


def test_orthogonal_scale_and_translation_flags() -> None:
    """A declared similarity map (rotation + scale + translation) is recovered exactly."""
    source = _source(dim=4)
    rotation = _orthogonal(4, SEED + 3, proper=True)
    offset = np.array([0.5, -1.25, 2.0, 0.75])
    target = 1.75 * (source @ rotation) + offset

    adapter = OrthogonalAdapter(
        src_dim=4,
        dst_dim=4,
        with_scale=True,
        with_translation=True,
    )
    report = adapter.fit(source, target)

    assert np.abs(adapter.transform(source) - target).max() < 1e-8
    assert report.r2 > 0.999999
    assert adapter.parameter_count == 20
    assert set(adapter.to_arrays()) == {"weight", "bias"}
    normalized = adapter.weight / 1.75
    assert np.linalg.norm(normalized.T @ normalized - np.eye(4)) < 1e-10


def test_affine_recovers_ground_truth_rotation() -> None:
    """AC-16: affine recovers ``scale * rotation`` and the intercept within ``1e-6``."""
    source = _source(n=320, dim=4)
    rotation = _orthogonal(4, SEED + 4, proper=True)
    scale = 2.5
    offset = np.array([1.0, -2.0, 0.25, 3.5])
    target = scale * (source @ rotation) + offset

    adapter = AffineAdapter(src_dim=4, dst_dim=4)
    adapter.fit(source, target)

    assert np.abs(adapter.weight - scale * rotation).max() < 1e-6
    assert np.abs(adapter.bias - offset).max() < 1e-6
    assert np.abs(adapter.transform(source) - target).max() < 1e-6
    assert adapter.parameter_count == 20


def test_held_out_r2_beats_identity_for_affine_and_orthogonal() -> None:
    """AC-16: both linear families generalise to the held-out split at ``R^2 >= 0.95``."""
    source = _source(n=240, dim=5)
    rotation = _orthogonal(5, SEED + 5, proper=True)
    target = source @ rotation
    for adapter_type in (AdapterType.AFFINE, AdapterType.ORTHOGONAL):
        adapter, report = fit_adapter(adapter_type, source, target, seed=SEED)
        assert report.r2_test >= 0.95
        assert report.r2_train >= 0.95
        assert report.baseline_identity_r2 is not None
        assert report.baseline_delta > 0.0
        assert report.n_train > 0
        assert report.n_test > 0
        assert report.to_adapter_fit_report().r2 == report.r2_test
        assert np.asarray(adapter.transform(source)).shape == target.shape


def test_affine_handles_dimension_change_without_identity_baseline() -> None:
    """A cross-width affine map is scored against the zero-information baseline, not B4."""
    rng = np.random.default_rng(SEED)
    source = _source(n=180, dim=6)
    projection = rng.standard_normal((6, 3))
    offset = np.array([0.4, -0.6, 1.2])
    target = source @ projection + offset + 1e-3 * rng.standard_normal((source.shape[0], 3))

    adapter, report = fit_adapter("affine", source, target, seed=7)

    assert isinstance(adapter, AffineAdapter)
    assert report.src_dim == 6
    assert report.dst_dim == 3
    assert report.baseline_identity_r2 is None
    assert report.baseline_applicable is False
    assert report.baseline_delta == pytest.approx(report.r2_test)
    assert report.r2_test >= 0.99
    assert report.parameter_count == 6 * 3 + 3


def test_identity_is_exact_parameter_free_and_rejects_width_change() -> None:
    """Identity is the B4 baseline: exact, zero parameters, square-only."""
    matrix = _source(n=32, dim=5)
    adapter = IdentityAdapter(src_dim=5, dst_dim=5)
    report = adapter.fit(matrix, matrix)
    transformed = adapter.transform(matrix)

    assert report.r2 == pytest.approx(1.0)
    assert report.mse == pytest.approx(0.0)
    assert report.cosine == pytest.approx(1.0)
    assert report.baseline_delta == pytest.approx(0.0)
    assert report.parameter_count == 0
    assert np.array_equal(transformed, matrix)
    assert transformed is not matrix
    assert transformed.dtype == np.float64
    assert adapter.to_arrays() == {}
    assert IdentityAdapter.from_arrays({}, src_dim=5, dst_dim=5).parameter_count == 0

    with pytest.raises(CompatibilityError) as rejected:
        IdentityAdapter(src_dim=5, dst_dim=6)
    assert rejected.value.details["reason"] == "DIM_MISMATCH"


def test_transform_rejects_wrong_width_and_non_finite_operands() -> None:
    """REQ-22: a wrong width is a dimension contract failure, never a silent reshape."""
    adapter = AffineAdapter(src_dim=4, dst_dim=3)
    adapter.fit(_source(n=50, dim=4), np.zeros((50, 3)))
    with pytest.raises(CompatibilityError) as mismatch:
        adapter.transform(np.zeros((2, 5)))
    assert mismatch.value.details["reason"] == "DIM_MISMATCH"
    assert mismatch.value.details["declared"] == 4
    assert mismatch.value.details["actual"] == 5

    with pytest.raises(ValidationFailure):
        adapter.transform(np.array([[1.0, np.nan, 0.0, 2.0]]))
    with pytest.raises(ValidationFailure):
        adapter.transform(np.zeros(4))


def test_held_out_split_is_disjoint_deterministic_and_non_empty() -> None:
    """The split is a permutation partition: no overlap, both sides non-empty, seed-controlled."""
    train, test = held_out_split(50, 0.2, SEED)
    assert train.shape == (40,)
    assert test.shape == (10,)
    assert set(train.tolist()).isdisjoint(test.tolist())
    assert sorted(train.tolist() + test.tolist()) == list(range(50))

    repeated_train, repeated_test = held_out_split(50, 0.2, SEED)
    assert np.array_equal(train, repeated_train)
    assert np.array_equal(test, repeated_test)

    other_train, other_test = held_out_split(50, 0.2, SEED + 1)
    assert not (np.array_equal(test, other_test) and np.array_equal(train, other_train))

    small_train, small_test = held_out_split(3, 0.2, 0)
    assert small_test.size == 1
    assert small_train.size == 2


def test_fit_adapter_never_uses_test_rows_for_parameter_estimation() -> None:
    """Changing only the held-out rows must not change a closed-form fit (no leakage)."""
    rng = np.random.default_rng(SEED)
    source = _source(n=120, dim=4)
    weight = rng.standard_normal((4, 4))
    target = source @ weight + 0.01 * rng.standard_normal((120, 4))
    _, test_index = held_out_split(120, 0.25, SEED)

    first, first_report = fit_adapter("affine", source, target, seed=SEED, test_fraction=0.25)
    corrupted = target.copy()
    corrupted[test_index] = corrupted[test_index] * -4.0 + 7.5
    second, second_report = fit_adapter("affine", source, corrupted, seed=SEED, test_fraction=0.25)

    assert isinstance(first, AffineAdapter)
    assert isinstance(second, AffineAdapter)
    assert np.array_equal(first.weight, second.weight)
    assert np.array_equal(first.bias, second.bias)
    assert first_report.r2_train == pytest.approx(second_report.r2_train)
    assert first_report.r2_test != pytest.approx(second_report.r2_test)


def test_parameterised_families_require_an_exact_array_layout() -> None:
    """The store's factories own their layout: missing, extra or wrongly shaped tensors fail."""
    weight = np.zeros((3, 2), dtype=np.float32)
    bias = np.zeros(2, dtype=np.float32)
    affine = AffineAdapter.from_arrays({"weight": weight, "bias": bias}, src_dim=3, dst_dim=2)
    assert affine.parameter_count == 8
    assert affine.transform(np.ones((2, 3))).shape == (2, 2)

    with pytest.raises(ValidationFailure):
        AffineAdapter.from_arrays({"weight": weight}, src_dim=3, dst_dim=2)
    with pytest.raises(ValidationFailure):
        AffineAdapter.from_arrays(
            {"weight": weight, "bias": bias, "scale": np.ones(1, dtype=np.float32)},
            src_dim=3,
            dst_dim=2,
        )
    with pytest.raises(CompatibilityError):
        AffineAdapter(
            src_dim=3,
            dst_dim=2,
            weight=np.zeros((3, 4), dtype=np.float32),
            bias=bias,
        )
    with pytest.raises(ValidationFailure):
        AffineAdapter(src_dim=3, dst_dim=2).transform(np.zeros((2, 3)))
    with pytest.raises(ValidationFailure):
        IdentityAdapter.from_arrays(
            {"weight": np.ones((2, 2), dtype=np.float32)},
            src_dim=2,
            dst_dim=2,
        )


def test_orthogonal_from_arrays_requires_a_square_operator() -> None:
    """A stored orthogonal operator is accepted verbatim and the layout is closed."""
    rotation = _orthogonal(3, SEED + 6, proper=True).astype(np.float32)
    adapter = OrthogonalAdapter.from_arrays({"weight": rotation}, src_dim=3, dst_dim=3)
    assert np.allclose(adapter.weight, rotation, atol=1e-7)
    assert adapter.parameter_count == 9
    assert set(adapter.to_arrays()) == {"weight"}

    with pytest.raises(ValidationFailure):
        OrthogonalAdapter.from_arrays(
            {"weight": rotation, "scale": np.ones(1, dtype=np.float32)},
            src_dim=3,
            dst_dim=3,
        )
    translated = OrthogonalAdapter.from_arrays(
        {"weight": rotation, "bias": np.zeros(3, dtype=np.float32)},
        src_dim=3,
        dst_dim=3,
    )
    assert translated.with_translation is True
    assert translated.parameter_count == 12
    with pytest.raises(ValidationFailure):
        OrthogonalAdapter(src_dim=3, dst_dim=3, with_translation=True, weight=rotation)
