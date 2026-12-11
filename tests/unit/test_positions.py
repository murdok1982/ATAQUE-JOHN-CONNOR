"""Unit tests for the ``last | mean | all | slice`` position strategies (JC-032).

These tests pin the behaviour the capture path relies on: the last *valid* position of a padded
row, a masked mean that matches a hand-computed reference within 1e-12, a validated half-open
slice that records its indices, an unpooled full tensor, and strict rejection of malformed
tensors, masks and windows. They also prove the input is never mutated and never aliased by the
returned values.
"""

from __future__ import annotations

import numpy as np
import pytest

from john_connor.core.errors import ValidationFailure
from john_connor.instrumentation.positions import (
    PositionSelection,
    PositionStrategy,
    select_positions,
)
from john_connor.representations.entity import PositionStrategy as EntityPositionStrategy

pytestmark = pytest.mark.unit


def make_hidden(batch: int = 2, seq: int = 4, dim: int = 3, seed: int = 20261211) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((batch, seq, dim))


def test_strategy_enum_is_the_representation_entity_enum() -> None:
    assert PositionStrategy is EntityPositionStrategy
    assert {member.value for member in PositionStrategy} == {"last", "mean", "all", "slice"}


def test_last_without_mask_selects_the_final_position() -> None:
    hidden = make_hidden()

    selection = select_positions(hidden, PositionStrategy.LAST)

    assert isinstance(selection, PositionSelection)
    assert selection.strategy is PositionStrategy.LAST
    assert selection.pooled is True
    assert selection.values.shape == (2, 3)
    np.testing.assert_array_equal(selection.values, hidden[:, -1, :])
    assert selection.positions == (3, 3)


def test_last_with_mask_selects_the_final_valid_position_per_row() -> None:
    hidden = make_hidden(batch=3, seq=4, dim=2)
    mask = np.array(
        [
            [True, True, True, True],
            [True, True, False, False],
            [True, False, False, False],
        ],
        dtype=np.bool_,
    )

    selection = select_positions(hidden, PositionStrategy.LAST, mask=mask)

    assert selection.positions == (3, 1, 0)
    expected = np.stack([hidden[0, 3], hidden[1, 1], hidden[2, 0]])
    np.testing.assert_array_equal(selection.values, expected)


def test_last_rejects_a_row_without_a_valid_position() -> None:
    hidden = make_hidden(batch=2, seq=3, dim=2)
    mask = np.array([[True, True, True], [False, False, False]], dtype=np.bool_)

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.LAST, mask=mask)

    assert excinfo.value.details["field"] == "mask"
    assert excinfo.value.details["rows"] == (1,)


def test_last_rejects_an_all_false_mask() -> None:
    hidden = make_hidden(batch=2, seq=3, dim=2)
    mask = np.zeros((2, 3), dtype=np.bool_)

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.LAST, mask=mask)

    assert excinfo.value.details["field"] == "mask"


def test_mean_without_mask_matches_the_arithmetic_mean() -> None:
    hidden = make_hidden().astype(np.float64)

    selection = select_positions(hidden, PositionStrategy.MEAN)

    assert selection.strategy is PositionStrategy.MEAN
    assert selection.pooled is True
    assert selection.positions == ()
    assert selection.values.shape == (2, 3)
    np.testing.assert_allclose(selection.values, hidden.mean(axis=1), rtol=0.0, atol=1e-12)


def test_mean_with_mask_equals_a_manual_masked_mean_within_1e_12() -> None:
    hidden = make_hidden(batch=3, seq=4, dim=2).astype(np.float64)
    mask = np.array(
        [
            [True, True, True, True],
            [True, True, False, False],
            [True, False, True, False],
        ],
        dtype=np.bool_,
    )

    selection = select_positions(hidden, PositionStrategy.MEAN, mask=mask)

    manual = np.stack([hidden[row][mask[row]].mean(axis=0) for row in range(hidden.shape[0])])
    np.testing.assert_allclose(selection.values, manual, rtol=0.0, atol=1e-12)
    assert selection.positions == ()


def test_mean_rejects_a_zero_length_row() -> None:
    hidden = make_hidden(batch=2, seq=3, dim=2)
    mask = np.array([[True, True, True], [False, False, False]], dtype=np.bool_)

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.MEAN, mask=mask)

    assert excinfo.value.details["rows"] == (1,)


def test_mean_preserves_float32_dtype_and_accumulates_accurately() -> None:
    hidden = make_hidden(batch=2, seq=5, dim=4).astype(np.float32)
    mask = np.array(
        [
            [True, False, True, True, False],
            [True, True, True, True, True],
        ],
        dtype=np.bool_,
    )

    selection = select_positions(hidden, PositionStrategy.MEAN, mask=mask)

    assert selection.values.dtype == np.float32
    manual = np.stack([hidden[row][mask[row]].astype(np.float64).mean(axis=0) for row in range(2)])
    np.testing.assert_allclose(selection.values, manual, rtol=0.0, atol=1e-6)


def test_slice_averages_the_window_and_records_positions() -> None:
    hidden = make_hidden(seq=5).astype(np.float64)

    selection = select_positions(hidden, PositionStrategy.SLICE, start=1, end=4)

    assert selection.strategy is PositionStrategy.SLICE
    assert selection.pooled is True
    assert selection.values.shape == (2, 3)
    np.testing.assert_allclose(
        selection.values, hidden[:, 1:4, :].mean(axis=1), rtol=0.0, atol=1e-12
    )
    assert selection.positions == (1, 2, 3)


def test_slice_defaults_to_the_full_sequence_and_equals_mean() -> None:
    hidden = make_hidden(seq=4).astype(np.float64)

    sliced = select_positions(hidden, PositionStrategy.SLICE)
    averaged = select_positions(hidden, PositionStrategy.MEAN)

    np.testing.assert_allclose(sliced.values, averaged.values, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(sliced.values, hidden.mean(axis=1), rtol=0.0, atol=1e-12)
    assert sliced.positions == (0, 1, 2, 3)
    assert averaged.positions == ()


def test_slice_accepts_the_full_valid_window() -> None:
    hidden = make_hidden(seq=4)

    selection = select_positions(hidden, PositionStrategy.SLICE, start=0, end=4)

    assert selection.values.shape == (2, 3)
    assert selection.positions == (0, 1, 2, 3)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (-1, 2),
        (4, 4),
        (5, 6),
        (2, 2),
        (3, 2),
        (0, 5),
        (0, -1),
    ],
)
def test_slice_rejects_out_of_bounds_windows(start: int, end: int) -> None:
    hidden = make_hidden(batch=2, seq=4, dim=3)

    with pytest.raises(ValidationFailure):
        select_positions(hidden, PositionStrategy.SLICE, start=start, end=end)


@pytest.mark.parametrize("strategy", [PositionStrategy.LAST, PositionStrategy.MEAN])
def test_slice_bounds_are_rejected_for_other_strategies(strategy: PositionStrategy) -> None:
    hidden = make_hidden()

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, strategy, start=0, end=2)

    assert excinfo.value.details["field"] == "start"


def test_slice_with_mask_averages_only_the_valid_positions_in_the_window() -> None:
    hidden = make_hidden(batch=2, seq=4, dim=2).astype(np.float64)
    mask = np.array(
        [
            [True, True, True, False],
            [True, True, False, True],
        ],
        dtype=np.bool_,
    )

    selection = select_positions(hidden, PositionStrategy.SLICE, start=1, end=4, mask=mask)

    manual = np.stack(
        [
            hidden[0, 1:3].mean(axis=0),
            np.stack([hidden[1, 1], hidden[1, 3]]).mean(axis=0),
        ]
    )
    np.testing.assert_allclose(selection.values, manual, rtol=0.0, atol=1e-12)
    assert selection.positions == (1, 2, 3)


def test_slice_rejects_a_row_without_valid_positions_in_the_window() -> None:
    hidden = make_hidden(batch=2, seq=4, dim=2)
    mask = np.array(
        [
            [True, True, True, False],
            [True, False, False, False],
        ],
        dtype=np.bool_,
    )

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.SLICE, start=1, end=3, mask=mask)

    assert excinfo.value.details["field"] == "mask"
    assert excinfo.value.details["rows"] == (1,)
    assert excinfo.value.details["start"] == 1
    assert excinfo.value.details["end"] == 3


def test_all_returns_an_isolated_full_tensor() -> None:
    hidden = make_hidden(seq=4)

    selection = select_positions(hidden, PositionStrategy.ALL)

    assert selection.strategy is PositionStrategy.ALL
    assert selection.pooled is False
    assert selection.values.shape == (2, 4, 3)
    np.testing.assert_array_equal(selection.values, hidden)
    assert selection.positions == (0, 1, 2, 3)
    assert not np.shares_memory(selection.values, hidden)


def test_all_rejects_a_mask() -> None:
    hidden = make_hidden()
    mask = np.ones((2, 4), dtype=np.bool_)

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.ALL, mask=mask)

    assert excinfo.value.details["field"] == "mask"


def test_all_rejects_slice_bounds() -> None:
    hidden = make_hidden()

    with pytest.raises(ValidationFailure):
        select_positions(hidden, PositionStrategy.ALL, end=2)


def test_outputs_never_alias_the_input_tensor() -> None:
    hidden = make_hidden()
    mask = np.ones((2, 4), dtype=np.bool_)

    for strategy in (PositionStrategy.LAST, PositionStrategy.MEAN, PositionStrategy.ALL):
        selection = select_positions(
            hidden, strategy, mask=mask if strategy is not PositionStrategy.ALL else None
        )
        assert not np.shares_memory(selection.values, hidden), strategy

    sliced = select_positions(hidden, PositionStrategy.SLICE, start=1, end=3)
    assert not np.shares_memory(sliced.values, hidden)


def test_input_tensor_is_never_mutated() -> None:
    hidden = make_hidden()
    original = hidden.copy()
    mask = np.array(
        [
            [True, True, True, False],
            [True, False, True, True],
        ],
        dtype=np.bool_,
    )
    mask_original = mask.copy()

    select_positions(hidden, PositionStrategy.LAST, mask=mask)
    select_positions(hidden, PositionStrategy.MEAN, mask=mask)
    select_positions(hidden, PositionStrategy.SLICE, start=0, end=2)
    select_positions(hidden, PositionStrategy.ALL)

    np.testing.assert_array_equal(hidden, original)
    np.testing.assert_array_equal(mask, mask_original)


@pytest.mark.parametrize(
    "hidden",
    [
        np.zeros((3, 4), dtype=np.float64),
        np.zeros((2, 3, 4, 5), dtype=np.float64),
        np.zeros((4,), dtype=np.float64),
        np.zeros((), dtype=np.float64),
    ],
)
def test_rank_must_be_three(hidden: np.ndarray) -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.LAST)

    assert excinfo.value.details["field"] == "hidden"
    assert excinfo.value.details["ndim"] == hidden.ndim


@pytest.mark.parametrize(
    "shape",
    [
        (0, 4, 3),
        (2, 0, 3),
        (2, 4, 0),
    ],
)
def test_every_dimension_must_be_positive(shape: tuple[int, int, int]) -> None:
    hidden = np.zeros(shape, dtype=np.float64)

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.LAST)

    assert excinfo.value.details["field"] == "hidden"


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint8])
def test_hidden_states_must_be_floating_point(dtype: type[np.generic]) -> None:
    hidden = np.zeros((2, 3, 4), dtype=dtype)

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.MEAN)

    assert excinfo.value.details["field"] == "hidden"
    assert "dtype" in excinfo.value.details


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_hidden_states_are_rejected(bad_value: float) -> None:
    hidden = make_hidden(batch=2, seq=3, dim=2)
    hidden[1, 2, 0] = bad_value

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.MEAN)

    assert excinfo.value.details["field"] == "hidden"


@pytest.mark.parametrize("hidden", [[[1.0, 2.0]], 7, None])
def test_non_array_hidden_states_are_rejected(hidden: object) -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.LAST)  # type: ignore[arg-type]

    assert excinfo.value.details["field"] == "hidden"


def test_mask_shape_is_validated() -> None:
    hidden = make_hidden(batch=2, seq=4, dim=3)
    mask = np.ones((2, 3), dtype=np.bool_)

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.LAST, mask=mask)

    assert excinfo.value.details["field"] == "mask"
    assert excinfo.value.details["expected"] == (2, 4)


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_mask_dtype_must_be_boolean(dtype: type[np.generic]) -> None:
    hidden = make_hidden()
    mask = np.ones((2, 4), dtype=dtype)

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.LAST, mask=mask)

    assert excinfo.value.details["field"] == "mask"
    assert "dtype" in excinfo.value.details


def test_mask_must_be_an_array() -> None:
    hidden = make_hidden()

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, PositionStrategy.LAST, mask=[[True, True, True, True]] * 2)  # type: ignore[arg-type]

    assert excinfo.value.details["field"] == "mask"


def test_strategy_accepts_its_string_value() -> None:
    hidden = make_hidden()

    selection = select_positions(hidden, "last")

    assert selection.strategy is PositionStrategy.LAST
    np.testing.assert_array_equal(selection.values, hidden[:, -1, :])


@pytest.mark.parametrize("strategy", ["median", "", "LAST", "first"])
def test_unknown_strategy_values_are_rejected(strategy: str) -> None:
    hidden = make_hidden()

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, strategy)

    assert excinfo.value.details["field"] == "strategy"


@pytest.mark.parametrize("strategy", [7, None, ["last"]])
def test_non_string_strategy_objects_are_rejected(strategy: object) -> None:
    hidden = make_hidden()

    with pytest.raises(ValidationFailure) as excinfo:
        select_positions(hidden, strategy)  # type: ignore[arg-type]

    assert excinfo.value.details["field"] == "strategy"


def test_selection_rejects_a_strategy_shape_mismatch() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        PositionSelection(
            values=np.zeros((2, 3), dtype=np.float64),
            strategy=PositionStrategy.ALL,
            positions=(),
            pooled=False,
        )

    assert excinfo.value.details["field"] == "values"


def test_selection_rejects_an_inconsistent_pooled_flag() -> None:
    with pytest.raises(ValidationFailure) as excinfo:
        PositionSelection(
            values=np.zeros((2, 3), dtype=np.float64),
            strategy=PositionStrategy.LAST,
            positions=(0, 1),
            pooled=False,
        )

    assert excinfo.value.details["field"] == "pooled"
