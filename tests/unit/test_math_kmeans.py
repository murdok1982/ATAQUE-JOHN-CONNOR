"""Unit tests for native k-means++/Lloyd clustering (REQ-18, AC-14).

Determinism is asserted on bytes, not on approximate agreement: the same seed must produce the same
labels, centroids, inertia and iteration trace. The monotonicity assertion is on the recorded
per-iteration inertia, which the estimator appends only while it strictly improves, so a
floating-point plateau truncates the trace instead of violating the invariant.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from john_connor.core.errors import ValidationFailure
from john_connor.representations.metrics import KMeansResult, kmeans

pytestmark = pytest.mark.unit

SEED = 7
CLUSTER_CENTRES = np.array([[0.0, 0.0], [12.0, 0.0], [0.0, 12.0]])
POINTS_PER_CLUSTER = 60
SPREAD = 0.15

FloatMatrix = NDArray[np.float64]


def _separated_clusters(seed: int = 20261211) -> tuple[FloatMatrix, NDArray[np.int64]]:
    """Return three well-separated Gaussian clusters plus their generating labels."""
    rng = np.random.default_rng(seed)
    blocks = [
        centre + SPREAD * rng.standard_normal((POINTS_PER_CLUSTER, centre.size))
        for centre in CLUSTER_CENTRES
    ]
    labels = np.repeat(np.arange(CLUSTER_CENTRES.shape[0], dtype=np.int64), POINTS_PER_CLUSTER)
    return np.vstack(blocks), labels


def _partition(labels: NDArray[np.int64]) -> frozenset[frozenset[int]]:
    """Return the label partition as a set of index sets (invariant to relabelling)."""
    groups: dict[int, set[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), set()).add(index)
    return frozenset(frozenset(members) for members in groups.values())


def test_deterministic_and_monotone_inertia() -> None:
    """AC-14: ``seed=7`` twice gives identical labels and a non-increasing inertia trace."""
    data, _ = _separated_clusters()

    first = kmeans(data, 3, seed=SEED)
    second = kmeans(data, 3, seed=SEED)

    assert np.array_equal(first.labels, second.labels)
    assert np.array_equal(first.centroids, second.centroids)
    assert first.inertia == second.inertia
    assert first.inertia_history == second.inertia_history
    assert first.n_iter == second.n_iter

    assert first.n_iter == len(first.inertia_history)
    assert first.n_iter >= 1
    assert all(
        later <= earlier + 0.0
        for earlier, later in zip(first.inertia_history, first.inertia_history[1:], strict=False)
    )
    assert first.inertia <= first.inertia_history[-1]


def test_separated_clusters_are_recovered_exactly() -> None:
    """Three separated blobs are partitioned exactly and their centroids match the generators."""
    data, generating = _separated_clusters()
    result = kmeans(data, 3, seed=SEED)

    assert _partition(result.labels) == _partition(generating)
    assert result.centroids.shape == (3, 2)
    assert np.allclose(
        np.sort(result.centroids, axis=0), np.sort(CLUSTER_CENTRES, axis=0), atol=5e-2
    )
    # Analytic within-cluster spread: n * d * sigma**2 (isotropic, sigma = SPREAD), with 25% slack.
    expected_within = data.shape[0] * data.shape[1] * SPREAD**2
    assert result.inertia < 1.25 * expected_within
    assert result.inertia < 0.05 * kmeans(data, 1, seed=SEED).inertia
    assert result.k == 3
    assert result.seed == SEED


def test_centroids_are_in_canonical_lexicographic_order() -> None:
    """The label numbering does not depend on the initialization order."""
    data, _ = _separated_clusters()
    result = kmeans(data, 3, seed=SEED, n_init=1)

    order = np.lexsort((result.centroids[:, 1], result.centroids[:, 0]))
    assert np.array_equal(order, np.arange(3))
    assert result.centroids[0, 0] < result.centroids[1, 0] < result.centroids[2, 0]


def test_single_cluster_is_the_sample_mean() -> None:
    """``k = 1`` has a closed form: one centroid at the mean, inertia equal to the total spread."""
    rng = np.random.default_rng(SEED)
    data = rng.standard_normal((40, 3))
    result = kmeans(data, 1, seed=SEED)

    assert np.allclose(result.centroids[0], data.mean(axis=0), atol=1e-12)
    assert result.inertia == pytest.approx(
        float(np.sum((data - data.mean(axis=0)) ** 2)), rel=1e-12
    )
    assert np.all(result.labels == 0)


def test_more_restarts_never_worsen_the_inertia() -> None:
    """``n_init`` keeps the best restart, so it cannot be worse than a single one."""
    rng = np.random.default_rng(SEED)
    data = rng.standard_normal((120, 4))

    single = kmeans(data, 4, seed=SEED, n_init=1)
    many = kmeans(data, 4, seed=SEED, n_init=10)

    assert many.inertia <= single.inertia + 1e-12
    assert many.n_init == 10


def test_duplicate_points_do_not_produce_nan() -> None:
    """Coincident rows cannot be split; the fit must stay finite and report zero inertia."""
    data = np.ones((25, 2))
    result = kmeans(data, 3, seed=SEED)

    assert np.all(np.isfinite(result.centroids))
    assert np.all(np.isfinite(result.inertia_history))
    assert result.inertia == 0.0
    assert result.inertia_history == (0.0,)
    assert np.bincount(result.labels).size == 1


def test_different_seeds_stay_valid() -> None:
    """The seed changes the path, never the contract: labels cover ``k`` clusters or fewer."""
    data, _ = _separated_clusters()
    for seed in (0, 1, 2, 3, 11):
        result = kmeans(data, 3, seed=seed)
        assert result.labels.shape == (data.shape[0],)
        assert set(np.unique(result.labels)) <= {0, 1, 2}
        assert result.inertia > 0.0
        assert np.isfinite(result.inertia)


def test_k_validation() -> None:
    """``k`` must be an integer inside ``[1, n]``."""
    data = np.arange(20, dtype=np.float64).reshape(10, 2)

    with pytest.raises(ValidationFailure, match=r"\[1, n_samples\]"):
        kmeans(data, 0, seed=SEED)
    with pytest.raises(ValidationFailure, match=r"\[1, n_samples\]"):
        kmeans(data, 11, seed=SEED)
    with pytest.raises(ValidationFailure, match="k must be an integer"):
        kmeans(data, 2.0, seed=SEED)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure, match="k must be an integer"):
        kmeans(data, True, seed=SEED)


def test_hyperparameter_validation() -> None:
    """Restarts, iterations, tolerance and seed are bounded explicitly."""
    data = np.arange(20, dtype=np.float64).reshape(10, 2)

    with pytest.raises(ValidationFailure, match="n_init"):
        kmeans(data, 2, seed=SEED, n_init=0)
    with pytest.raises(ValidationFailure, match="max_iter"):
        kmeans(data, 2, seed=SEED, max_iter=0)
    with pytest.raises(ValidationFailure, match="tol"):
        kmeans(data, 2, seed=SEED, tol=-1.0)
    with pytest.raises(ValidationFailure, match="tol"):
        kmeans(data, 2, seed=SEED, tol=float("nan"))
    with pytest.raises(ValidationFailure, match="seed"):
        kmeans(data, 2, seed=-1)


def test_invalid_matrix_is_rejected() -> None:
    """The shared validation gate applies: 1-D, non-finite and single-row inputs are refused."""
    with pytest.raises(ValidationFailure, match="two-dimensional"):
        kmeans(np.arange(10, dtype=np.float64), 2, seed=SEED)
    with pytest.raises(ValidationFailure, match="non-finite"):
        kmeans(np.array([[1.0, np.nan], [2.0, 3.0]]), 2, seed=SEED)
    with pytest.raises(ValidationFailure, match="at least 2 rows"):
        kmeans(np.array([[1.0, 2.0]]), 1, seed=SEED)


def test_to_dict_is_json_friendly() -> None:
    """The summary carries labels, centroids and the iteration trace as plain lists."""
    data, _ = _separated_clusters()
    payload = kmeans(data, 3, seed=SEED).to_dict()

    assert payload["n_samples"] == data.shape[0]
    assert payload["k"] == 3
    assert payload["seed"] == SEED
    assert isinstance(payload["labels"], list)
    assert isinstance(payload["inertia_history"], list)
    assert isinstance(payload["centroids"][0][0], float)
    assert payload["n_iter"] == len(payload["inertia_history"])


def test_result_is_frozen() -> None:
    """A result cannot be mutated after construction."""
    data, _ = _separated_clusters()
    result: KMeansResult = kmeans(data, 3, seed=SEED)

    with pytest.raises(AttributeError):
        result.inertia = 0.0  # type: ignore[misc]
