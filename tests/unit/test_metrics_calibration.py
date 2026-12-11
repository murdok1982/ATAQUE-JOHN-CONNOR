"""Unit tests for expected calibration error and reliability data (JC-024, REQ-26, M-13).

``RESEARCH_PROTOCOL.md`` M-13 fixes the metric as ``sum_b (n_b / N) * |acc_b - conf_b|`` over ten
equal-width confidence bins. These tests pin the analytic cases (perfect calibration gives ECE ~ 0,
uniform over-confidence gives ECE equal to the confidence gap), the weighted formula on a hand
computed two-bin example, the half-open bin convention, the retention of empty bins with a zero
gap, and the JSON/SVG readiness of the reliability payload.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from john_connor.core.errors import ValidationFailure
from john_connor.decoding.calibration import CalibrationBin, ECEResult, ece, reliability_data

pytestmark = pytest.mark.unit


def perfectly_calibrated_inputs(per_bin: int = 20) -> tuple[list[float], list[int]]:
    """Ten bins whose accuracy equals the bin's mean confidence exactly when ``per_bin`` is 20."""
    confidences: list[float] = []
    correct: list[int] = []
    for index in range(10):
        confidence = (2 * index + 1) / 20.0
        positive = min(per_bin, round(confidence * per_bin))
        confidences.extend([confidence] * per_bin)
        correct.extend([1] * positive)
        correct.extend([0] * (per_bin - positive))
    return confidences, correct


def test_ece_perfectly_calibrated_is_zero() -> None:
    confidences, correct = perfectly_calibrated_inputs()
    result = ece(confidences, correct)

    assert isinstance(result, ECEResult)
    assert result.ece <= 1e-12
    assert result.n_bins == 10
    assert result.total == 200
    assert len(result.bins) == 10


def test_ece_overconfident_is_positive_and_equals_gap() -> None:
    result = ece([0.9] * 100, [0] * 100)

    assert result.ece == pytest.approx(0.9)
    assert result.ece > 0.5


def test_ece_weighted_two_bin_formula() -> None:
    # Bin 0: [0, 0.5), two observations at 0.25, accuracy 0.5, gap 0.25.
    # Bin 1: [0.5, 1.0], one observation at 0.75, accuracy 1.0, gap 0.25.
    result = ece([0.25, 0.25, 0.75], [1, 0, 1], n_bins=2)

    assert result.ece == pytest.approx(0.25)
    assert tuple(bin_.count for bin_ in result.bins) == (2, 1)


def test_bins_are_complete_and_finite() -> None:
    confidences = [0.0, 0.05, 0.15, 0.44, 0.55, 0.66, 0.77, 0.88, 0.99, 1.0]
    correct = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    result = ece(confidences, correct)

    assert len(result.bins) == 10
    assert sum(bin_.count for bin_ in result.bins) == len(confidences)
    previous_upper = 0.0
    for index, bin_ in enumerate(result.bins):
        assert bin_.index == index
        assert bin_.lower == pytest.approx(previous_upper)
        assert bin_.upper == pytest.approx((index + 1) / 10.0)
        assert bin_.count >= 0
        for value in (bin_.lower, bin_.upper, bin_.mean_confidence, bin_.accuracy, bin_.gap):
            assert np.isfinite(value)
        if bin_.count == 0:
            assert bin_.gap == 0.0
            assert bin_.mean_confidence == 0.0
            assert bin_.accuracy == 0.0
        else:
            assert bin_.gap == pytest.approx(bin_.accuracy - bin_.mean_confidence)
        previous_upper = bin_.upper


def test_empty_bins_are_retained_with_zero_gap() -> None:
    result = ece([0.55], [1])

    assert len(result.bins) == 10
    non_empty = [bin_ for bin_ in result.bins if bin_.count == 1]
    assert len(non_empty) == 1
    assert non_empty[0].index == 5
    assert non_empty[0].gap == pytest.approx(1.0 - 0.55)
    assert all(bin_.count == 0 and bin_.gap == 0.0 for bin_ in result.bins if bin_.count == 0)


def test_half_open_bin_boundaries() -> None:
    # 0.0 -> bin 0, 0.1 -> bin 1, 1.0 -> final bin (inclusive upper bound).
    result = ece([0.0, 0.1, 0.9999, 1.0], [1, 1, 1, 1])

    counts = tuple(bin_.count for bin_ in result.bins)
    assert counts[0] == 1
    assert counts[1] == 1
    assert counts[9] == 2
    assert sum(counts) == 4


def test_reliability_data_is_json_and_svg_ready() -> None:
    confidences, correct = perfectly_calibrated_inputs(per_bin=5)
    data = reliability_data(confidences, correct)

    assert len(data) == 10
    encoded = json.dumps(data)
    assert isinstance(encoded, str)
    expected_keys = {
        "index",
        "lower",
        "upper",
        "midpoint",
        "count",
        "mean_confidence",
        "accuracy",
        "gap",
    }
    for record in data:
        assert set(record) == expected_keys
        assert isinstance(record["index"], int)
        assert isinstance(record["count"], int)
        assert isinstance(record["gap"], float)
        assert record["lower"] <= record["midpoint"] <= record["upper"]
    assert sum(int(record["count"]) for record in data) == len(confidences)


def test_reliability_data_matches_ece_bins() -> None:
    confidences = [0.12, 0.32, 0.72, 0.92]
    correct = [0, 1, 1, 0]
    data = reliability_data(confidences, correct)
    result = ece(confidences, correct)

    assert [record["count"] for record in data] == [bin_.count for bin_ in result.bins]
    assert [record["gap"] for record in data] == pytest.approx([bin_.gap for bin_ in result.bins])
    assert isinstance(result.bins[0], CalibrationBin)


@pytest.mark.parametrize(
    ("confidences", "correct"),
    [
        ([], []),
        ([0.5], []),
        ([], [1]),
        ([-0.01], [1]),
        ([1.01], [1]),
        ([float("nan")], [1]),
        ([float("inf")], [1]),
        ([0.5], [0.5]),
        ([0.5], [2]),
        ([0.5], [-1]),
        ([[0.5]], [1]),
    ],
)
def test_ece_rejects_invalid_inputs(confidences: object, correct: object) -> None:
    with pytest.raises(ValidationFailure):
        ece(confidences, correct)
    with pytest.raises(ValidationFailure):
        reliability_data(confidences, correct)


@pytest.mark.parametrize("n_bins", [1, 0, -3, 1001, True, 2.5])
def test_ece_rejects_invalid_bin_counts(n_bins: object) -> None:
    with pytest.raises(ValidationFailure):
        ece([0.5], [1], n_bins=n_bins)
    with pytest.raises(ValidationFailure):
        reliability_data([0.5], [1], n_bins=n_bins)


def test_ece_default_is_ten_bins() -> None:
    result = ece([0.15, 0.85], [1, 1])
    assert result.n_bins == 10
