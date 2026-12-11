"""Integration tests for the representation similarity reporting layer (JC-034).

The matrices are synthetic and analytic: either the two sides share a latent factor (high CKA /
SVCCA / CCA) or they are deliberately mismatched (rejected sample count). No network, no model and
no checkpoint is touched; every estimator is the native NumPy implementation from
:mod:`john_connor.representations.metrics`.
"""

from __future__ import annotations

import numpy as np
import pytest

from john_connor.core.errors import ValidationFailure
from john_connor.representations.similarity import (
    SIMILARITY_METHODS,
    SimilarityMatrix,
    SimilarityReport,
    compare,
    pairwise_layer_similarity,
)

pytestmark = pytest.mark.integration

SEED = 20261211
SAMPLES = 64
FEATURES = 6


def _correlated_pair(
    *,
    samples: int = SAMPLES,
    features: int = FEATURES,
    noise: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(left, right)`` where ``right`` shares ``left``'s latent factor."""
    rng = np.random.default_rng(SEED)
    latent = rng.standard_normal((samples, features))
    shared_map = rng.standard_normal((features, features))
    left = latent @ shared_map + noise * rng.standard_normal((samples, features))
    right = latent @ shared_map + noise * rng.standard_normal((samples, features))
    return left, right


def test_linear_cka_is_high_for_a_shared_latent_factor() -> None:
    """A linear invertible map plus tiny noise yields a near-one linear CKA."""
    left, right = _correlated_pair()

    report = compare(left, right, method="cka_linear")

    assert report.method == "cka_linear"
    assert report.n == SAMPLES
    assert report.value > 0.99
    assert report.notes
    assert report.layer is None


def test_linear_cka_of_an_orthogonal_transform_is_one() -> None:
    """CKA is invariant to orthogonal rotation, so a rotation of ``left`` scores one."""
    left, _ = _correlated_pair()
    rotated = (
        left @ np.linalg.qr(np.random.default_rng(SEED).standard_normal((FEATURES, FEATURES)))[0]
    )

    report = compare(left, rotated)

    assert report.value == pytest.approx(1.0, abs=1e-9)


def test_rbf_cka_is_high_for_a_shared_latent_factor() -> None:
    """The RBF kernel view of the same pair is also near one."""
    left, right = _correlated_pair()

    report = compare(left, right, method="cka_rbf")

    assert report.method == "cka_rbf"
    assert report.value > 0.9


def test_svcca_is_high_for_a_shared_latent_factor() -> None:
    """PCA truncation plus CCA keeps the shared structure and reports a high mean correlation."""
    left, right = _correlated_pair()

    report = compare(left, right, method="svcca")

    assert report.method == "svcca"
    assert report.value > 0.95


def test_cca_is_high_for_a_shared_latent_factor() -> None:
    """Ridge-regularized CCA reports a bounded mean canonical correlation."""
    left, right = _correlated_pair()

    report = compare(left, right, method="cca")

    assert report.method == "cca"
    assert 0.0 <= report.value <= 1.0
    assert report.value > 0.9


def test_independent_samples_score_lower_than_a_shared_latent_factor() -> None:
    """Independent samples are not reported as strongly similar (a sanity floor, not a p-value)."""
    rng = np.random.default_rng(SEED + 1)
    left = rng.standard_normal((SAMPLES, FEATURES))
    right = rng.standard_normal((SAMPLES, FEATURES))
    shared, shared_right = _correlated_pair()

    independent = compare(left, right)
    correlated = compare(shared, shared_right)

    assert independent.value < correlated.value


def test_mismatched_sample_counts_are_rejected() -> None:
    """Both sides must describe the same paired observations."""
    left = np.zeros((4, FEATURES), dtype=np.float64)
    right = np.zeros((5, FEATURES), dtype=np.float64)

    with pytest.raises(ValidationFailure) as excinfo:
        compare(left, right)

    assert excinfo.value.details["left_rows"] == 4
    assert excinfo.value.details["right_rows"] == 5


def test_method_must_be_known() -> None:
    """An unknown estimator is a typed 422, never a silent default."""
    left, right = _correlated_pair()

    with pytest.raises(ValidationFailure) as excinfo:
        compare(left, right, method="mutual_information")

    assert excinfo.value.details["field"] == "method"
    assert excinfo.value.details["supported"] == tuple(SIMILARITY_METHODS)


def test_one_dimensional_operands_are_rejected() -> None:
    """A single vector is not a sample matrix."""
    vector = np.arange(FEATURES, dtype=np.float64)

    with pytest.raises(ValidationFailure):
        compare(vector, vector)


def test_non_finite_operands_are_rejected() -> None:
    """NaN/Inf never reach an estimator."""
    left, right = _correlated_pair()
    left[0, 0] = np.nan

    with pytest.raises(ValidationFailure):
        compare(left, right)


def test_single_sample_is_rejected() -> None:
    """One paired observation cannot support a similarity estimate."""
    with pytest.raises(ValidationFailure):
        compare(np.ones((1, FEATURES)), np.ones((1, FEATURES)))


def test_pairwise_layer_similarity_tags_every_layer() -> None:
    """One report per shared layer, ascending, with the sample count preserved."""
    left_layers = {
        2: _correlated_pair()[0],
        0: _correlated_pair()[0],
    }
    right_layers = {
        0: _correlated_pair()[1],
        2: _correlated_pair()[1],
    }

    reports = pairwise_layer_similarity(left_layers, right_layers, method="cka_linear")

    assert [report.layer for report in reports] == [0, 2]
    assert all(report.n == SAMPLES for report in reports)
    assert all(report.value > 0.99 for report in reports)


def test_pairwise_layer_similarity_rejects_layer_drift() -> None:
    """A layer present on only one side is a typed 422, not silently skipped."""
    left = {0: np.ones((SAMPLES, FEATURES)), 1: np.ones((SAMPLES, FEATURES))}
    right = {0: np.ones((SAMPLES, FEATURES))}

    with pytest.raises(ValidationFailure) as excinfo:
        pairwise_layer_similarity(left, right)

    assert excinfo.value.details["field"] == "layers"


def test_pairwise_layer_similarity_rejects_empty_mappings() -> None:
    """An empty family has nothing to report and is rejected."""
    with pytest.raises(ValidationFailure):
        pairwise_layer_similarity({}, {})


def test_similarity_matrix_from_reports_keeps_the_mean() -> None:
    """The family summary carries the arithmetic mean, the shared ``n`` and the notes."""
    reports = [
        SimilarityReport(method="cka_linear", value=0.9, n=SAMPLES, layer=0, notes=("n0",)),
        SimilarityReport(method="cka_linear", value=0.7, n=SAMPLES, layer=1, notes=("n1",)),
    ]

    matrix = SimilarityMatrix.from_reports(reports)

    assert matrix.method == "cka_linear"
    assert matrix.mean == pytest.approx(0.8)
    assert matrix.n == SAMPLES
    assert matrix.per_layer == tuple(reports)
    assert matrix.notes == ("n0", "n1")


def test_similarity_report_rejects_out_of_range_values() -> None:
    """A report value outside [0, 1] is refused at construction."""
    with pytest.raises(ValidationFailure):
        SimilarityReport(method="cka_linear", value=1.5, n=SAMPLES)
    with pytest.raises(ValidationFailure):
        SimilarityReport(method="cka_linear", value=0.5, n=1)


def test_similarity_matrix_rejects_inconsistent_reports() -> None:
    """Members must agree on the method and the sample count."""
    with pytest.raises(ValidationFailure):
        SimilarityMatrix(
            method="cka_linear",
            mean=0.5,
            n=SAMPLES,
            per_layer=(
                SimilarityReport(method="cka_linear", value=0.5, n=SAMPLES),
                SimilarityReport(method="svcca", value=0.5, n=SAMPLES),
            ),
        )
    with pytest.raises(ValidationFailure):
        SimilarityMatrix(
            method="cka_linear",
            mean=0.5,
            n=SAMPLES,
            per_layer=(
                SimilarityReport(method="cka_linear", value=0.5, n=SAMPLES),
                SimilarityReport(method="cka_linear", value=0.5, n=SAMPLES + 1),
            ),
        )
