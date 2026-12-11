"""Budgeted families: MLP training determinism/quality and CCA projection semantics.

AC-18 is a *pre-training* refusal: the computed parameter count must be named before any epoch or
array allocation. The tests therefore call the constructor with a layout whose smallest possible
hidden width already exceeds 200,000 and assert the count in both ``details`` and the message.

The MLP is trained with full-batch NumPy Adam, so its determinism claim is testable byte-for-byte:
two adapters built with the same seed on the same rows must serialise identical arrays. Training
time is bounded on CPU by early stopping; the assertion uses a generous ceiling to stay robust on
a loaded machine while still failing a runaway loop.

CCA projection is dimension-reducing by design: ``transform`` returns ``k`` canonical variates, so
the empirical check is on the shape of both sides and on the destination-width ``reconstruct``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from numpy.typing import NDArray

from john_connor.adapters.budget import (
    ADAPTER_BUDGET_REASON,
    AdapterBudgetError,
    count_parameters,
    enforce_budget,
)
from john_connor.adapters.cca_projection import CCAProjectionAdapter
from john_connor.adapters.entity import MAX_ADAPTER_PARAMETERS
from john_connor.adapters.mlp_shallow import MLPShallowAdapter
from john_connor.core.errors import CompatibilityError, ResourceLimitError, ValidationFailure
from john_connor.latent_mapping import fit_adapter

pytestmark = pytest.mark.unit

SEED = 20261211
FloatMatrix = NDArray[np.float64]


def _nonlinear_problem(
    n: int = 300,
    src_dim: int = 4,
    dst_dim: int = 2,
    seed: int = SEED,
) -> tuple[FloatMatrix, FloatMatrix]:
    """A smooth nonlinear map with two outputs: not learnable by a linear adapter."""
    rng = np.random.default_rng(seed)
    source = np.asarray(rng.standard_normal((n, src_dim)), dtype=np.float64)
    first = np.sin(source[:, 0]) + source[:, 1] * source[:, 2]
    second = np.tanh(source[:, 3]) + 0.3 * source[:, 0] * source[:, 1]
    if dst_dim == 2:
        target = np.column_stack([first, second])
    else:
        target = np.column_stack([first + 0.1 * index * second for index in range(dst_dim)])
    return np.ascontiguousarray(source), np.ascontiguousarray(target)


def test_parameter_budget_enforced_pre_training() -> None:
    """AC-18: an over-budget layout is refused at construction, naming the computed count."""
    expected = MAX_ADAPTER_PARAMETERS + 3
    with pytest.raises(AdapterBudgetError) as refusal:
        MLPShallowAdapter(src_dim=200_000, dst_dim=1, hidden_dim=1)

    details = refusal.value.details
    assert details["parameter_count"] == expected
    assert details["limit"] == MAX_ADAPTER_PARAMETERS
    assert details["reason"] == ADAPTER_BUDGET_REASON
    assert f"{expected:,}" in str(refusal.value)
    assert isinstance(refusal.value, ResourceLimitError)
    assert refusal.value.code == "jc.adapters.budget_exceeded"


def test_budget_arithmetic_bounds_real_shapes() -> None:
    """The budget helpers accept real tensor layouts and refuse the first oversize count."""
    assert count_parameters([(4, 8), (8,), (8, 3), (3,)]) == 67
    assert count_parameters([]) == 0
    assert enforce_budget(MAX_ADAPTER_PARAMETERS) == MAX_ADAPTER_PARAMETERS
    with pytest.raises(AdapterBudgetError) as refusal:
        enforce_budget(MAX_ADAPTER_PARAMETERS + 1)
    assert refusal.value.details["parameter_count"] == MAX_ADAPTER_PARAMETERS + 1
    with pytest.raises(ValidationFailure):
        count_parameters([(2.5, 3)])


def test_default_hidden_width_respects_budget() -> None:
    """The default hidden width is budget-bounded and within the CPU modelling cap."""
    adapter = MLPShallowAdapter(src_dim=8, dst_dim=5)
    assert adapter.hidden_dim == 64
    assert adapter.parameter_count == 64 * (8 + 5 + 1) + 5
    assert adapter.parameter_count <= MAX_ADAPTER_PARAMETERS
    assert adapter.report()["within_budget"] is True


def test_budget_too_small_for_any_hidden_width_raises() -> None:
    """Even one hidden unit is refused when the declared widths cannot fit the budget."""
    with pytest.raises(AdapterBudgetError) as refusal:
        MLPShallowAdapter(src_dim=150_000, dst_dim=100_000)
    assert refusal.value.details["parameter_count"] > MAX_ADAPTER_PARAMETERS
    with pytest.raises(AdapterBudgetError):
        CCAProjectionAdapter(src_dim=150_000, dst_dim=150_000)


def test_training_is_deterministic_for_a_fixed_seed() -> None:
    """Identical seed and rows produce byte-identical serialised parameters and reports."""
    source, target = _nonlinear_problem()
    first = MLPShallowAdapter(src_dim=4, dst_dim=2, hidden_dim=24, seed=SEED)
    second = MLPShallowAdapter(src_dim=4, dst_dim=2, hidden_dim=24, seed=SEED)
    first_report = first.fit(source, target)
    second_report = second.fit(source, target)

    for name, array in first.to_arrays().items():
        assert np.array_equal(array, second.to_arrays()[name]), name
    assert first_report.r2 == pytest.approx(second_report.r2)
    assert first_report.mse == pytest.approx(second_report.mse)
    assert first_report.n_train == second_report.n_train
    assert first_report.n_test == second_report.n_test

    alternative = MLPShallowAdapter(src_dim=4, dst_dim=2, hidden_dim=24, seed=SEED + 1)
    alternative.fit(source, target)
    assert not np.array_equal(
        first.to_arrays()["weight_hidden"], alternative.to_arrays()["weight_hidden"]
    )


def test_mlp_learns_a_nonlinear_map_on_held_out_data() -> None:
    """A shallow tanh MLP reaches held-out ``R^2 > 0.8`` on a smooth nonlinear synthetic map."""
    source, target = _nonlinear_problem()
    adapter, report = fit_adapter("mlp_shallow", source, target, seed=SEED)

    assert isinstance(adapter, MLPShallowAdapter)
    assert report.r2_train > 0.8
    assert report.r2_test > 0.8
    assert report.parameter_count == (
        report.src_dim * adapter.hidden_dim
        + adapter.hidden_dim
        + adapter.hidden_dim * report.dst_dim
        + report.dst_dim
    )
    assert report.parameter_count <= MAX_ADAPTER_PARAMETERS
    assert report.n_test >= 1
    prediction = adapter.transform(source)
    assert prediction.shape == target.shape
    assert prediction.dtype == np.float64
    assert prediction.flags["C_CONTIGUOUS"] is True


def test_training_time_is_bounded_on_cpu() -> None:
    """The deterministic full-batch loop finishes well inside the performance envelope."""
    source, target = _nonlinear_problem(n=200)
    adapter = MLPShallowAdapter(src_dim=4, dst_dim=2, hidden_dim=16, seed=SEED)
    started = time.process_time()
    adapter.fit(source, target)
    elapsed = time.process_time() - started
    assert elapsed < 10.0
    assert adapter.fitted is True


def test_fit_report_records_an_internal_validation_split() -> None:
    """The MLP's own report covers a non-empty early-stopping split, never zero test rows."""
    source, target = _nonlinear_problem(n=120)
    adapter = MLPShallowAdapter(src_dim=4, dst_dim=2, hidden_dim=12, seed=SEED)
    report = adapter.fit(source, target)
    assert report.n_train >= 1
    assert report.n_test >= 1
    assert report.n_train + report.n_test == source.shape[0]
    assert np.isfinite(report.r2)
    assert np.isfinite(report.mse)


def test_mlp_array_round_trip_preserves_the_function() -> None:
    """Serialised ``float32`` arrays reconstruct the same prediction within storage precision."""
    source, target = _nonlinear_problem(n=90)
    adapter = MLPShallowAdapter(src_dim=4, dst_dim=2, hidden_dim=10, seed=3)
    adapter.fit(source, target)
    arrays = adapter.to_arrays()
    assert set(arrays) == {"weight_hidden", "bias_hidden", "weight_output", "bias_output"}
    assert sum(int(array.size) for array in arrays.values()) == adapter.parameter_count
    for array in arrays.values():
        assert array.dtype == np.float32
        assert array.flags["C_CONTIGUOUS"] is True

    restored = MLPShallowAdapter.from_arrays(arrays, src_dim=4, dst_dim=2)
    assert restored.hidden_dim == adapter.hidden_dim
    assert np.allclose(restored.transform(source), adapter.transform(source), atol=1e-5)


def test_unfitted_mlp_cannot_transform_or_serialise() -> None:
    """An allocated-but-unfitted adapter fails loudly instead of returning zeros."""
    adapter = MLPShallowAdapter(src_dim=3, dst_dim=2)
    with pytest.raises(ValidationFailure):
        adapter.transform(np.zeros((2, 3)))
    with pytest.raises(ValidationFailure):
        adapter.to_arrays()


def test_cca_projection_uses_canonical_directions_on_both_sides() -> None:
    """CCA emits ``k`` canonical variates per side and reconstructs the destination width."""
    rng = np.random.default_rng(SEED)
    source = np.asarray(rng.standard_normal((220, 6)), dtype=np.float64)
    mixing = rng.standard_normal((6, 5))
    target = source @ mixing + 0.01 * rng.standard_normal((220, 5))

    adapter, report = fit_adapter("cca_projection", source, target, seed=SEED)

    assert isinstance(adapter, CCAProjectionAdapter)
    components = adapter.projection_dim
    assert 1 <= components <= min(6, 5)
    assert adapter.transform(source).shape == (220, components)
    assert adapter.project_target(target).shape == (220, components)
    assert adapter.reconstruct(source).shape == target.shape
    assert report.r2_test > 0.9
    assert report.parameter_count == components * (6 + 2 * 5) + 6 + 5
    assert report.parameter_count == sum(int(array.size) for array in adapter.to_arrays().values())

    restored = CCAProjectionAdapter.from_arrays(
        adapter.to_arrays(),
        src_dim=6,
        dst_dim=5,
    )
    assert restored.projection_dim == components
    assert np.allclose(restored.transform(source), adapter.transform(source), atol=1e-5)
    assert np.allclose(restored.reconstruct(source), adapter.reconstruct(source), atol=1e-5)


def test_cca_component_count_cannot_exceed_shared_width() -> None:
    """``k <= min(src_dim, dst_dim)`` is a validated contract, not a clamped request."""
    with pytest.raises(ValidationFailure):
        CCAProjectionAdapter(src_dim=4, dst_dim=3, n_components=4)


def test_cca_array_layout_is_closed_and_component_count_is_checked() -> None:
    """A CCA artifact must carry every tensor, and an explicit ``k`` must match it."""
    source, target = _nonlinear_problem(n=120, src_dim=6, dst_dim=5)
    adapter, _ = fit_adapter("cca_projection", source, target, seed=SEED)
    arrays = adapter.to_arrays()
    assert set(arrays) == {
        "x_weights",
        "y_weights",
        "x_mean",
        "y_mean",
        "reconstruction_weights",
    }
    with pytest.raises(ValidationFailure):
        CCAProjectionAdapter.from_arrays(
            {name: value for name, value in arrays.items() if name != "x_mean"},
            src_dim=6,
            dst_dim=5,
        )
    with pytest.raises(CompatibilityError):
        CCAProjectionAdapter(
            src_dim=6,
            dst_dim=5,
            n_components=3,
            x_weights=arrays["x_weights"],
            y_weights=arrays["y_weights"],
            x_mean=arrays["x_mean"],
            y_mean=arrays["y_mean"],
            reconstruction_weights=arrays["reconstruction_weights"],
        )
