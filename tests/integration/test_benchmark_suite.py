"""Integration tests for the benchmark suite orchestration (JC-053, AC-19).

The fixtures here are *measurement fixtures*, not scientific evidence: synthetic feature rows are
constructed with a known class structure so the suite's plumbing (split, probe, baseline matrix,
bootstrap CIs, H3 decision) can be verified end to end. The raw payloads still come from the real
SPS-1 generator, because the B2/B6 surface baselines consume those bytes.

AC-19 evidence is ``test_decoder_reports_all_baselines_with_ci``: every reported metric carries a
point estimate, a percentile-bootstrap interval and ``n``; every B2..B6 baseline row is present and
computed on the same split.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from john_connor.benchmarks.baselines import (
    B2_NAME,
    B3_NAME,
    B4_NAME,
    B5_NAME,
    B6_NAIVE_BAYES_NAME,
    B6_NEAREST_CENTROID_NAME,
)
from john_connor.benchmarks.datasets import Dataset, generate_sps1
from john_connor.benchmarks.suite import (
    BenchmarkConfig,
    BenchmarkResult,
    MetricValue,
    run_benchmark,
)
from john_connor.core.errors import ValidationFailure

pytestmark = [pytest.mark.integration]

SEED = 20261211
FEATURES = 8
CLASSES = 12
BOOTSTRAP = 200


def _labels(n_items: int, seed: int) -> list[str]:
    """Return a deterministic, balanced, payload-independent label assignment."""
    labels = [f"family_{index % CLASSES}" for index in range(n_items)]
    order = np.random.default_rng(seed).permutation(n_items)
    return [labels[int(position)] for position in order]


def _separable_features(labels: Sequence[str], seed: int) -> np.ndarray:
    """Build features whose class means are well separated, with small within-class noise."""
    rng = np.random.default_rng(seed)
    vocabulary = sorted(set(labels))
    means = rng.normal(scale=2.5, size=(len(vocabulary), FEATURES))
    index = {label: position for position, label in enumerate(vocabulary)}
    return np.asarray(
        [means[index[label]] + rng.normal(scale=0.15, size=FEATURES) for label in labels],
        dtype=np.float64,
    )


def _noise_features(n_items: int, seed: int) -> np.ndarray:
    """Build pure-noise features with no class structure."""
    return np.random.default_rng(seed).normal(size=(n_items, FEATURES))


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    """The canonical SPS-1 dataset used by every suite test in this module."""
    return generate_sps1(SEED)


@pytest.fixture(scope="module")
def separable(dataset: Dataset) -> tuple[np.ndarray, list[str]]:
    """Separable synthetic features labelled independently of the payload bytes."""
    labels = _labels(len(dataset.items), SEED + 1)
    return _separable_features(labels, SEED + 2), labels


@pytest.fixture(scope="module")
def noise(dataset: Dataset) -> tuple[np.ndarray, list[str]]:
    """Pure-noise synthetic features over the same label assignment."""
    labels = _labels(len(dataset.items), SEED + 1)
    return _noise_features(len(dataset.items), SEED + 3), labels


def _config(**overrides: object) -> BenchmarkConfig:
    """Return a fast benchmark configuration for tests."""
    values: dict[str, object] = {
        "dataset_name": "SPS-1",
        "seed": SEED,
        "bootstrap_resamples": BOOTSTRAP,
        "confidence": 0.95,
    }
    values.update(overrides)
    return BenchmarkConfig(**values)  # type: ignore[arg-type]


def test_decoder_reports_all_baselines_with_ci(
    dataset: Dataset,
    separable: tuple[np.ndarray, list[str]],
) -> None:
    """AC-19: probe metrics, baseline matrix, CIs and ``n`` are all present on one split."""
    features, labels = separable
    result = run_benchmark(features, labels, _config())

    assert isinstance(result, BenchmarkResult)
    assert result.dataset_hash == dataset.manifest.dataset_hash
    assert result.verdict in {"SUPPORTED", "REFUTED", "UNDERPOWERED"}

    expected_metrics = {
        "probe_top1",
        "probe_top5",
        "probe_mrr",
        "probe_ece",
        "b2_byte_ngram_top1",
        "b5_nearest_centroid_top1",
        "b6_shuffled_labels_nearest_centroid_top1",
        "b6_shuffled_labels_naive_bayes_top1",
        "transfer_accuracy_delta",
        "transfer_accuracy_delta_vs_best",
    }
    assert expected_metrics == set(result.metrics)

    n_test = result.metrics["probe_top1"].n
    assert n_test >= 58
    for name, metric in result.metrics.items():
        assert isinstance(metric, MetricValue), name
        assert metric.n == n_test, name
        assert metric.ci_lower <= metric.value <= metric.ci_upper, name
    assert result.calibration.total == n_test
    assert abs(result.calibration.ece - result.metrics["probe_ece"].value) <= 1e-12

    names = {row.name for row in result.baselines}
    assert {
        B2_NAME,
        B3_NAME,
        B4_NAME,
        B5_NAME,
        B6_NEAREST_CENTROID_NAME,
        B6_NAIVE_BAYES_NAME,
    } <= names
    assert all(row.n_test == n_test for row in result.baselines)
    assert all(row.seed == SEED for row in result.baselines)

    b4_rows = [row for row in result.baselines if row.name == B4_NAME]
    assert b4_rows
    assert not any(row.applicable for row in b4_rows)
    assert all(row.notes == "TARGET_FEATURES_MISSING" for row in b4_rows)

    assert result.adapter_results
    assert result.adapter_results[0].adapter_type == "identity"
    assert result.adapter_results[0].applicable is False


def test_run_is_deterministic_for_a_fixed_seed(
    separable: tuple[np.ndarray, list[str]],
) -> None:
    """Two runs over the same inputs and seed produce identical measurements."""
    features, labels = separable
    first = run_benchmark(features, labels, _config())
    second = run_benchmark(features, labels, _config())

    assert first.dataset_hash == second.dataset_hash
    assert first.verdict == second.verdict
    assert {name: metric.as_dict() for name, metric in first.metrics.items()} == {
        name: metric.as_dict() for name, metric in second.metrics.items()
    }
    assert [
        (row.name, row.metric, row.value, row.n_train, row.n_test) for row in first.baselines
    ] == [(row.name, row.metric, row.value, row.n_train, row.n_test) for row in second.baselines]
    assert first.calibration.as_dict() == second.calibration.as_dict()
    assert first.run_id != second.run_id


def test_h3_is_supported_on_separable_features(
    separable: tuple[np.ndarray, list[str]],
) -> None:
    """A linearly separable latent space beats the surface baseline with a CI above zero."""
    features, labels = separable
    result = run_benchmark(features, labels, _config())

    delta = result.metrics["transfer_accuracy_delta"]
    assert delta.ci_lower > 0.0
    assert delta.value >= 0.10
    assert result.verdict == "SUPPORTED"


def test_h3_is_refuted_on_pure_noise(noise: tuple[np.ndarray, list[str]]) -> None:
    """Noise cannot beat the surface baseline; the CI includes zero and H3 is refuted."""
    features, labels = noise
    result = run_benchmark(features, labels, _config())

    delta = result.metrics["transfer_accuracy_delta"]
    assert delta.ci_lower <= 0.0 <= delta.ci_upper
    assert result.verdict == "REFUTED"
    assert any(warning.startswith("H3_BELOW_FALSIFICATION_FLOOR") for warning in result.warnings)


def test_underpowered_cell_is_never_demonstrated(
    separable: tuple[np.ndarray, list[str]],
) -> None:
    """A test cell below the protocol minimum is reported as UNDERPOWERED."""
    features, labels = separable
    result = run_benchmark(features, labels, _config(), test_fraction=0.10)

    assert result.metrics["probe_top1"].n < 58
    assert result.verdict == "UNDERPOWERED"
    assert any(warning.startswith("UNDERPOWERED_CELL") for warning in result.warnings)


def test_target_features_enable_identity_control(
    separable: tuple[np.ndarray, list[str]],
) -> None:
    """Supplying a destination matrix turns B3/B4 and the identity adapter into applicable rows."""
    features, labels = separable
    result = run_benchmark(features, labels, _config(), target_features=features)

    b4_rows = [row for row in result.baselines if row.name == B4_NAME]
    assert b4_rows
    assert all(row.applicable for row in b4_rows)
    r2_row = next(row for row in b4_rows if row.metric == "r2_reconstruction")
    assert r2_row.value == pytest.approx(1.0)

    identity = result.adapter_results[0]
    assert identity.applicable is True
    assert identity.r2_test == pytest.approx(1.0)
    assert identity.mse_test == pytest.approx(0.0)
    assert identity.baseline_delta == pytest.approx(0.0)
    assert not any("B3_B4_NOT_APPLICABLE" in warning for warning in result.warnings)


def test_features_are_never_invented(
    separable: tuple[np.ndarray, list[str]],
) -> None:
    """A row count that does not cover the dataset is rejected instead of padded."""
    features, labels = separable
    with pytest.raises(ValidationFailure):
        run_benchmark(features[:-1], labels[:-1], _config())


def test_configuration_boundaries_are_strict() -> None:
    """Invalid configuration and label sequences fail before any computation."""
    with pytest.raises(ValidationFailure):
        BenchmarkConfig(dataset_name="unknown", seed=SEED)
    with pytest.raises(ValidationFailure):
        BenchmarkConfig(dataset_name="SPS-1", seed=SEED, confidence=1.0)
    with pytest.raises(ValidationFailure):
        BenchmarkConfig(dataset_name="SPS-1", seed=SEED, bootstrap_resamples=10)

    dataset = generate_sps1(SEED)
    features = _noise_features(len(dataset.items), SEED)
    with pytest.raises(ValidationFailure):
        run_benchmark(features, [f"only_{index}" for index in range(len(features))], _config())
