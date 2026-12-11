"""Unit tests for baselines B1-B6 (JC-051, ``RESEARCH_PROTOCOL.md`` section 8).

What is pinned here
-------------------
1. **B2 learns and does not cheat** - the byte n-gram naive Bayes beats chance on a structurally
   separable synthetic byte dataset, and sits near chance when the labels are random.
2. **B3 is a real control** - the column permutation preserves the marginal values of every column
   and destroys the pairwise correspondence between dimensions and rows.
3. **B4 is honest** - a width mismatch yields ``NOT_APPLICABLE`` with ``DIM_MISMATCH`` and no
   synthesized number; an exact copy yields ``R^2 = 1`` and ``MSE = 0``.
4. **B5 recovers separated clusters** and breaks distance ties deterministically.
5. **B6 sits near chance** (``<= 0.25`` for 12 classes on 200 samples, averaged over five seeds).
6. **Determinism and split identity** - two matrix runs return identical rows, and every row
   reports the same ``n_train``/``n_test``/``seed``.
7. **B1 (slow, opt-in)** - the random-init control yields ``[n, 64]`` features, identical across two
   captures with the same seed, and never substitutes another baseline when its config is missing.

B1 runs on the real local ``moe_v7`` configuration (2,623,296 parameters, hidden 64) and is skipped
when that artifact is absent. It is deliberately limited to four 12-byte items: about 0.1 s and
roughly 10 MiB on the verified CPU host.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from john_connor.benchmarks.baselines import (
    B1_NAME,
    B2_NAME,
    B3_NAME,
    B4_NAME,
    B5_NAME,
    B6_NAIVE_BAYES_NAME,
    B6_NEAREST_CENTROID_NAME,
    MAX_PAYLOAD_BYTES,
    NOTE_CONSTANT_TARGET,
    NOTE_DIM_MISMATCH,
    NOTE_TARGET_MISSING,
    BaselineResult,
    BaselineUnavailableError,
    apply_dimension_permutation,
    byte_ngram_naive_bayes,
    dimension_permutation,
    identity_mapping,
    nearest_centroid,
    permuted_dimensions,
    random_init_features,
    run_baseline_matrix,
    shuffled_label_control,
    shuffled_labels,
)
from john_connor.core.errors import ResourceLimitError, ValidationFailure

pytestmark = pytest.mark.unit

SEED = 20261211

FloatMatrix = NDArray[np.float64]

#: Local checkpoints root, overridable exactly as the model registry documents.
_MODEL_ROOT = Path(
    os.environ.get(
        "JC_MODEL_ROOT",
        "/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints",
    )
)
_MOE_V7 = _MODEL_ROOT / "moe_v7"
_B1_SKIP = pytest.mark.skipif(
    not (_MOE_V7 / "config.json").is_file(),
    reason="local moe_v7 artifact is absent (B1 is an opt-in slow control)",
)


# --------------------------------------------------------------------------------------
# Deterministic fixtures
# --------------------------------------------------------------------------------------


def _separable_bytes(per_class: int = 40, n_classes: int = 4) -> tuple[list[bytes], list[str]]:
    """Return 12-byte payloads whose class-specific 3-gram block is unique per class."""
    payloads: list[bytes] = []
    labels: list[str] = []
    for class_id in range(n_classes):
        block = bytes([10 + 40 * class_id, 11 + 40 * class_id, 12 + 40 * class_id])
        for instance in range(per_class):
            payloads.append(block * 3 + bytes([instance]))
            labels.append(f"family_{class_id}")
    return payloads, labels


def _stratified_split(
    labels: Sequence[str], *, train_fraction: float = 0.75
) -> tuple[list[int], list[int]]:
    """Split per class so every class is present in both partitions."""
    by_class: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        by_class.setdefault(label, []).append(index)
    train: list[int] = []
    test: list[int] = []
    for label in sorted(by_class):
        indices = by_class[label]
        cut = max(1, round(len(indices) * train_fraction))
        train.extend(indices[:cut])
        test.extend(indices[cut:])
    return train, test


def _class_features(labels: Sequence[str], *, width: int = 5) -> FloatMatrix:
    """Return features clustered around one deterministic centre per class."""
    distinct = sorted(set(labels))
    rng = np.random.default_rng(SEED)
    centres = rng.standard_normal((len(distinct), width)) * 5.0
    position = {name: index for index, name in enumerate(distinct)}
    noise = rng.standard_normal((len(labels), width)) * 0.05
    return np.asarray(
        centres[[position[label] for label in labels]] + noise,
        dtype=np.float64,
    )


# --------------------------------------------------------------------------------------
# B2 - byte n-gram naive Bayes
# --------------------------------------------------------------------------------------


def test_naive_bayes_learns_separable_bytes() -> None:
    """B2 must beat chance decisively when the class signal lives in the raw 3-grams."""
    payloads, labels = _separable_bytes()
    train, test = _stratified_split(labels)
    result = byte_ngram_naive_bayes(
        [payloads[index] for index in train],
        [labels[index] for index in train],
        [payloads[index] for index in test],
        [labels[index] for index in test],
    )
    assert result.classes == tuple(sorted(set(labels)))
    assert result.n_train == len(train)
    assert result.n_test == len(test)
    assert result.ngram_order == 3
    assert result.alpha == 1.0
    assert result.vocabulary_size > 1
    assert result.unseen_test_labels == 0
    assert result.posterior.shape == (len(test), len(result.classes))
    assert result.accuracy >= 0.95
    assert result.accuracy > 1.0 / len(result.classes)


def test_naive_bayes_is_near_chance_on_random_labels() -> None:
    """Shuffled labels must remove the signal: the same payloads then score near chance."""
    payloads, labels = _separable_bytes()
    train, test = _stratified_split(labels)
    rng = np.random.default_rng(SEED)
    random_labels = [labels[int(index)] for index in rng.permutation(len(labels))]
    result = byte_ngram_naive_bayes(
        [payloads[index] for index in train],
        [random_labels[index] for index in train],
        [payloads[index] for index in test],
        [random_labels[index] for index in test],
    )
    assert result.accuracy <= 0.5
    assert result.accuracy < 0.95
    assert sum(result.mean_posterior) == pytest.approx(1.0)


def test_naive_bayes_posteriors_are_normalised() -> None:
    """Every posterior row is a probability distribution, whatever the inputs are."""
    payloads, labels = _separable_bytes()
    train, test = _stratified_split(labels)
    result = byte_ngram_naive_bayes(
        [payloads[index] for index in train],
        [labels[index] for index in train],
        [payloads[index] for index in test],
        [labels[index] for index in test],
    )
    row_sums = np.asarray(result.posterior).sum(axis=1)
    assert np.allclose(row_sums, 1.0, rtol=0.0, atol=1e-12)
    assert all(0.0 <= value <= 1.0 for value in np.asarray(result.posterior).ravel())
    assert result.posterior.flags.writeable is False


def test_naive_bayes_is_deterministic() -> None:
    """Two identical fits produce identical predictions, posteriors and vocabulary size."""
    payloads, labels = _separable_bytes()
    train, test = _stratified_split(labels)
    first = byte_ngram_naive_bayes(
        [payloads[index] for index in train],
        [labels[index] for index in train],
        [payloads[index] for index in test],
        [labels[index] for index in test],
    )
    second = byte_ngram_naive_bayes(
        [payloads[index] for index in train],
        [labels[index] for index in train],
        [payloads[index] for index in test],
        [labels[index] for index in test],
    )
    assert first.predictions == second.predictions
    assert np.array_equal(first.posterior, second.posterior)
    assert first.vocabulary_size == second.vocabulary_size


# --------------------------------------------------------------------------------------
# B3 - dimension permutation
# --------------------------------------------------------------------------------------


def test_permuted_dimensions_preserve_marginals_and_copy() -> None:
    """B3 preserves the value multiset of every column and never aliases the input."""
    rng = np.random.default_rng(SEED)
    features = rng.standard_normal((64, 8))
    permutation = dimension_permutation(8, SEED)
    permuted = permuted_dimensions(features, SEED)

    assert permuted is not features
    assert permuted.dtype == np.float64
    assert permuted.shape == features.shape
    for position, source in enumerate(permutation):
        assert np.array_equal(permuted[:, position], features[:, int(source)])
    assert np.array_equal(np.sort(features, axis=None), np.sort(permuted, axis=None))
    assert not np.array_equal(permuted, features)

    # The returned control is a copy: mutating it cannot corrupt the source matrix.
    permuted[0, 0] = 12345.0
    assert features[0, int(permutation[0])] != 12345.0


def test_permuted_dimensions_destroy_row_correspondence() -> None:
    """On the identity matrix every row survives only at another index: correspondence is broken."""
    identity = np.eye(6)
    permutation = dimension_permutation(6, 7)
    permuted = permuted_dimensions(identity, 7)

    assert list(permutation) != list(range(6))
    assert not np.array_equal(permuted, identity)
    rows_before = {tuple(row) for row in identity.tolist()}
    rows_after = {tuple(row) for row in permuted.tolist()}
    assert rows_after == rows_before
    assert [tuple(row) for row in permuted.tolist()] != [tuple(row) for row in identity.tolist()]


def test_apply_dimension_permutation_requires_a_bijection() -> None:
    """A repeated or out-of-range index is rejected instead of silently duplicating a column."""
    features = np.arange(12, dtype=np.float64).reshape(3, 4)
    with pytest.raises(ValidationFailure):
        apply_dimension_permutation(features, [0, 0, 2, 3])
    with pytest.raises(ValidationFailure):
        apply_dimension_permutation(features, [0, 1, 2, 4])
    with pytest.raises(ValidationFailure):
        dimension_permutation(0, SEED)


# --------------------------------------------------------------------------------------
# B4 - identity mapping
# --------------------------------------------------------------------------------------


def test_identity_mapping_width_mismatch_is_not_applicable() -> None:
    """The protocol's mandated ``NOT_APPLICABLE`` verdict, with no invented number."""
    source = np.zeros((10, 4), dtype=np.float64)
    destination = np.zeros((10, 5), dtype=np.float64)
    result = identity_mapping(source, destination)

    assert result.applicable is False
    assert result.notes == NOTE_DIM_MISMATCH
    assert result.r2 is None
    assert result.mse is None
    assert result.cosine_alignment is None
    assert result.source_dim == 4
    assert result.target_dim == 5
    assert result.n == 10


def test_identity_mapping_exact_copy_is_perfect() -> None:
    """``dst = src`` on an exact copy gives R^2 = 1, MSE = 0 and unit cosine alignment."""
    rng = np.random.default_rng(SEED)
    source = rng.standard_normal((24, 6))
    result = identity_mapping(source, source.copy())

    assert result.applicable is True
    assert result.notes == ""
    assert result.r2 == pytest.approx(1.0, abs=1e-12)
    assert result.mse == pytest.approx(0.0, abs=1e-24)
    assert result.cosine_alignment == pytest.approx(1.0, abs=1e-12)
    assert result.n == 24


def test_identity_mapping_constant_target_reports_undefined_r2() -> None:
    """A zero-variance destination leaves R^2 undefined; it is reported as such, not as 0.0."""
    source = np.random.default_rng(SEED).standard_normal((8, 3))
    destination = np.ones((8, 3))
    result = identity_mapping(source, destination)

    assert result.applicable is True
    assert result.r2 is None
    assert NOTE_CONSTANT_TARGET in result.notes
    assert result.mse is not None
    assert result.cosine_alignment is not None


def test_identity_mapping_requires_paired_rows() -> None:
    """Unpaired matrices are a schema error, not a metric with a missing row."""
    with pytest.raises(ValidationFailure):
        identity_mapping(np.zeros((3, 2)), np.zeros((4, 2)))


# --------------------------------------------------------------------------------------
# B5 - nearest centroid
# --------------------------------------------------------------------------------------


def test_nearest_centroid_recovers_separated_clusters() -> None:
    """Three well-separated clusters must be recovered exactly, with integer labels accepted."""
    rng = np.random.default_rng(SEED)
    centres = np.asarray([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    features: list[FloatMatrix] = []
    labels: list[int] = []
    for class_id, centre in enumerate(centres):
        features.append(centre + 0.1 * rng.standard_normal((12, 2)))
        labels.extend([class_id] * 12)
    matrix = np.vstack(features)
    train = [index for index in range(len(labels)) if index % 4 != 3]
    test = [index for index in range(len(labels)) if index % 4 == 3]

    result = nearest_centroid(
        matrix[train],
        [labels[index] for index in train],
        matrix[test],
        [labels[index] for index in test],
    )

    assert result.accuracy == pytest.approx(1.0)
    assert result.classes == ("0", "1", "2")
    assert result.centroids.shape == (3, 2)
    assert result.n_train == len(train)
    assert result.n_test == len(test)
    assert result.unseen_test_labels == 0


def test_nearest_centroid_ties_break_on_sorted_class_order() -> None:
    """Equidistant centroids resolve to the first class in canonical order, deterministically."""
    train = np.asarray([[0.0, 0.0], [0.0, 0.0], [2.0, 0.0], [2.0, 0.0]])
    test = np.asarray([[1.0, 0.0], [1.0, 0.0]])
    result = nearest_centroid(train, ["b", "b", "a", "a"], test, ["a", "b"])

    assert result.classes == ("a", "b")
    assert result.predictions == ("a", "a")
    assert result.accuracy == pytest.approx(0.5)
    assert np.array_equal(result.centroids, np.asarray([[2.0, 0.0], [0.0, 0.0]]))


def test_nearest_centroid_rejects_width_mismatch() -> None:
    """Train and test features must live in the same space."""
    with pytest.raises(ValidationFailure):
        nearest_centroid(
            np.zeros((4, 2)),
            ["a", "a", "b", "b"],
            np.zeros((2, 3)),
            ["a", "b"],
        )


# --------------------------------------------------------------------------------------
# B6 - shuffled labels
# --------------------------------------------------------------------------------------


def test_shuffled_labels_preserve_multiset_and_are_deterministic() -> None:
    """``shuffled_labels`` permutes only the order, and the same seed reproduces the order."""
    labels = [f"class_{index % 12}" for index in range(120)]
    first = shuffled_labels(labels, SEED)
    second = shuffled_labels(labels, SEED)

    assert first == second
    assert Counter(first) == Counter(labels)
    assert first != tuple(labels)
    assert len(first) == len(labels)


def test_shuffled_label_control_sits_near_chance() -> None:
    """B6 must average at or below 0.25 accuracy for 12 classes on 200 samples over five seeds."""
    rng = np.random.default_rng(SEED)
    features = rng.standard_normal((200, 6))
    labels = [f"class_{index % 12}" for index in range(200)]
    train = [index for index in range(200) if index % 2 == 0]
    test = [index for index in range(200) if index % 2 == 1]

    accuracies = [
        shuffled_label_control(features, labels, train, test, seed).accuracy for seed in range(5)
    ]

    assert max(accuracies) <= 0.5
    assert float(np.mean(accuracies)) <= 0.25
    assert all(0.0 <= value <= 1.0 for value in accuracies)


# --------------------------------------------------------------------------------------
# Baseline matrix
# --------------------------------------------------------------------------------------


def test_run_baseline_matrix_reports_every_required_baseline() -> None:
    """B2/B3/B4/B5/B6 all appear, on one split, with n and seed recorded on every row."""
    payloads, labels = _separable_bytes()
    features = _class_features(labels)
    train, test = _stratified_split(labels)

    results = run_baseline_matrix(
        payloads,
        features,
        labels,
        train,
        test,
        SEED,
        target_features=features.copy(),
    )

    names = [row.name for row in results]
    assert names == [
        B2_NAME,
        B3_NAME,
        B4_NAME,
        B4_NAME,
        B4_NAME,
        B5_NAME,
        B6_NEAREST_CENTROID_NAME,
        B6_NAIVE_BAYES_NAME,
    ]
    metrics = [row.metric for row in results]
    assert metrics.count("r2_reconstruction") == 2
    assert metrics.count("reconstruction_mse") == 1
    assert metrics.count("cosine_alignment") == 1
    for row in results:
        assert isinstance(row, BaselineResult)
        assert row.applicable is True
        assert row.value is not None
        assert np.isfinite(row.value)
        assert row.n_train == len(train)
        assert row.n_test == len(test)
        assert row.seed == SEED

    by_name = {row.name: row for row in results if row.name in (B2_NAME, B5_NAME)}
    assert by_name[B2_NAME].value == pytest.approx(1.0)
    assert by_name[B5_NAME].value == pytest.approx(1.0)
    identity_r2 = next(
        row for row in results if row.name == B4_NAME and row.metric == "r2_reconstruction"
    )
    assert identity_r2.value == pytest.approx(1.0, abs=1e-12)
    permuted_r2 = next(row for row in results if row.name == B3_NAME)
    assert permuted_r2.applicable is True
    assert permuted_r2.value is not None
    assert permuted_r2.value < identity_r2.value
    assert "permuted" in permuted_r2.notes


def test_run_baseline_matrix_reports_missing_target_as_not_applicable() -> None:
    """Without a destination matrix B4 is ``NOT_APPLICABLE``, never faked as identity(X, X)."""
    payloads, labels = _separable_bytes(per_class=8)
    features = _class_features(labels)
    train, test = _stratified_split(labels)

    results = run_baseline_matrix(payloads, features, labels, train, test, SEED)
    not_applicable = [row for row in results if not row.applicable]

    assert [row.name for row in not_applicable] == [B3_NAME, B4_NAME]
    for row in not_applicable:
        assert row.value is None
        assert row.notes.endswith(NOTE_TARGET_MISSING)


def test_run_baseline_matrix_is_deterministic_across_runs() -> None:
    """Two identical matrix runs produce byte-identical rows."""
    payloads, labels = _separable_bytes(per_class=12)
    features = _class_features(labels)
    train, test = _stratified_split(labels)

    def _snapshot(rows: Sequence[BaselineResult]) -> list[tuple[str, str, float | None, bool]]:
        return [(row.name, row.metric, row.value, row.applicable) for row in rows]

    first = run_baseline_matrix(
        payloads, features, labels, train, test, SEED, target_features=features * 0.5 + 0.25
    )
    second = run_baseline_matrix(
        payloads, features, labels, train, test, SEED, target_features=features * 0.5 + 0.25
    )

    assert _snapshot(first) == _snapshot(second)


def test_run_baseline_matrix_rejects_overlapping_splits() -> None:
    """A train/test overlap would leak instances; it is a validation error."""
    payloads, labels = _separable_bytes(per_class=8)
    features = _class_features(labels)
    train, test = _stratified_split(labels)
    with pytest.raises(ValidationFailure):
        run_baseline_matrix(payloads, features, labels, train, [*test, train[0]], SEED)


def test_run_baseline_matrix_rejects_row_count_drift() -> None:
    """Fewer items than feature rows is a schema error, not a silently truncated baseline."""
    payloads, labels = _separable_bytes(per_class=8)
    features = _class_features(labels)
    train, test = _stratified_split(labels)
    with pytest.raises(ValidationFailure):
        run_baseline_matrix(payloads[:-1], features, labels, train, test, SEED)


# --------------------------------------------------------------------------------------
# Validation boundaries
# --------------------------------------------------------------------------------------


def test_naive_bayes_rejects_invalid_boundaries() -> None:
    """Smoothing, n-gram order and payload length are validated at the server boundary."""
    payloads, labels = _separable_bytes(per_class=4)
    with pytest.raises(ValidationFailure):
        byte_ngram_naive_bayes(payloads, labels, payloads, labels, alpha=0.0)
    with pytest.raises(ValidationFailure):
        byte_ngram_naive_bayes(payloads, labels, payloads, labels, ngram_order=0)
    with pytest.raises(ValidationFailure):
        byte_ngram_naive_bayes([b"ab"], ["a"], [b"abc"], ["a"])


def test_naive_bayes_rejects_oversized_payloads() -> None:
    """One payload larger than the documented ceiling is a resource error, not an allocation."""
    oversized = b"x" * (MAX_PAYLOAD_BYTES + 1)
    with pytest.raises(ResourceLimitError):
        byte_ngram_naive_bayes([oversized], ["a"], [b"abc"], ["a"])


def test_labels_that_collide_after_normalisation_are_rejected() -> None:
    """``1`` and ``"1"`` are different labels; normalising both to ``"1"`` would merge them."""
    payloads, _ = _separable_bytes(per_class=4)
    with pytest.raises(ValidationFailure):
        byte_ngram_naive_bayes(
            payloads,
            [1] * 8 + ["1"] * 8,
            payloads[:4],
            [1] * 4,
        )


def test_not_applicable_result_cannot_carry_a_value() -> None:
    """A fabricated number on a ``NOT_APPLICABLE`` row is rejected by the value type itself."""
    with pytest.raises(ValidationFailure):
        BaselineResult(
            name=B4_NAME,
            task="reconstruction",
            metric="r2_reconstruction",
            value=0.0,
            n_train=10,
            n_test=5,
            seed=SEED,
            applicable=False,
            notes=NOTE_DIM_MISMATCH,
        )


# --------------------------------------------------------------------------------------
# B1 - random-init model control (slow, opt-in)
# --------------------------------------------------------------------------------------


def test_random_init_features_missing_config_raises_typed_error(tmp_path: Path) -> None:
    """An absent configuration is a typed ``BaselineUnavailableError``, never a silent fallback."""
    with pytest.raises(BaselineUnavailableError) as excinfo:
        random_init_features(
            [b"abcdefghijkl"],
            config_path=tmp_path / "absent_model",
            seed=SEED,
        )
    assert excinfo.value.details["reason"] == "CONFIG_MISSING"


@pytest.mark.slow
@_B1_SKIP
def test_random_init_features_shape_and_determinism() -> None:
    """B1 yields ``[n, 64]`` finite float32 features, identical for two captures with one seed."""
    items = [
        b"aaaaaaaaaaaa",
        b"abababababab",
        b"0123456789ab",
        bytes(range(12)),
    ]
    first = random_init_features(items, config_path=_MOE_V7, seed=SEED)
    second = random_init_features(items, config_path=_MOE_V7, seed=SEED)

    assert first.values.shape == (len(items), 64)
    assert first.values.dtype == np.float32
    assert first.n_items == len(items)
    assert first.hidden_size == 64
    assert first.num_layers == 2
    assert first.layer == 2
    assert first.parameter_count == 2_623_296
    assert first.values.flags.writeable is False
    assert np.isfinite(first.values).all()
    assert np.array_equal(first.values, second.values)
    assert first.parameter_count == second.parameter_count

    # A different seed must produce different random weights, hence different features.
    other = random_init_features(items, config_path=_MOE_V7, seed=SEED + 1)
    assert not np.array_equal(first.values, other.values)


@pytest.mark.slow
@_B1_SKIP
def test_random_init_features_accepts_a_config_file() -> None:
    """``config_path`` may point at the directory or at ``config.json`` itself."""
    config_file = _MOE_V7 / "config.json"
    items = [b"abcdefghijkl", b"lkjihgfedcba"]
    from_directory = random_init_features(items, config_path=_MOE_V7, seed=SEED)
    from_file = random_init_features(items, config_path=config_file, seed=SEED)

    assert np.array_equal(from_directory.values, from_file.values)
    assert from_file.values.shape == (2, 64)


@pytest.mark.slow
@_B1_SKIP
def test_run_baseline_matrix_includes_b1_when_requested() -> None:
    """With a config, B1 is the first row and the rest of the matrix still shares the split."""
    payloads, labels = _separable_bytes(per_class=4)
    features = _class_features(labels)
    train, test = _stratified_split(labels)

    results = run_baseline_matrix(
        payloads,
        features,
        labels,
        train,
        test,
        SEED,
        target_features=features.copy(),
        random_init_config=_MOE_V7,
    )

    assert results[0].name == B1_NAME
    assert results[0].task == "classification"
    assert results[0].applicable is True
    assert results[0].value is not None
    assert results[0].n_train == len(train)
    assert results[0].n_test == len(test)
    assert results[0].seed == SEED
    assert "params=2623296" in results[0].notes
    assert [row.name for row in results[1:]] == [
        B2_NAME,
        B3_NAME,
        B4_NAME,
        B4_NAME,
        B4_NAME,
        B5_NAME,
        B6_NEAREST_CENTROID_NAME,
        B6_NAIVE_BAYES_NAME,
    ]
