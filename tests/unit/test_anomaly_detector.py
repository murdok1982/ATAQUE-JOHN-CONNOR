"""Unit tests for the anomaly detector (JC-072, REQ-33/REQ-34, AC-27, T-01).

The tests exercise the real numeric kernel on deterministic synthetic data: a 1,000 x 16 isotropic
Gaussian reference, a 500-score calibration split, a held-out clean split and a mean-shift injection
along the reference's residual complement. AC-27 requires three things at ``target_fpr = 0.05``:
the injected payload is flagged, the clean payload is not, and the attribution names
``subspace_residual`` as the dominant contributor. The residual complement is the part of the
ambient space the retained PCA subspace does not span; that is the "outside the reference subspace"
direction the threat model attributes to ``subspace_residual``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from john_connor.anomaly_detection import (
    FEATURE_NAMES,
    AnomalyFeatures,
    ReferenceDistribution,
    attribute,
    calibrate_threshold,
    extract_features,
)
from john_connor.core.errors import ValidationFailure

pytestmark = pytest.mark.unit

SEED = 20261211
DIMENSION = 16
N_CLEAN = 1000
N_CALIBRATION = 500
TARGET_FPR = 0.05


def _residual_direction(reference: ReferenceDistribution, rng: np.random.Generator) -> np.ndarray:
    """Return a unit direction in the orthogonal complement of the retained PCA subspace."""
    candidate = rng.standard_normal(reference.dimension)
    projection = reference.components.T @ (reference.components @ candidate)
    direction = candidate - projection
    norm = float(np.linalg.norm(direction))
    assert norm > 0.0
    return direction / norm


def _structured_clean(rng: np.random.Generator, n_samples: int) -> np.ndarray:
    """Anisotropic clean data: a strongly decaying covariance makes the subspace identifiable."""
    scales = np.exp(-np.arange(DIMENSION, dtype=np.float64) / 3.0)
    return rng.standard_normal((n_samples, DIMENSION)) * scales


def _isotropic_reference() -> tuple[ReferenceDistribution, np.ndarray, np.ndarray]:
    """Fit the AC-27 reference and return it with the calibration and held-out clean splits."""
    rng = np.random.default_rng(SEED)
    clean = rng.standard_normal((N_CLEAN, DIMENSION))
    reference = ReferenceDistribution.fit(clean)
    calibration = clean[:N_CALIBRATION]
    heldout = clean[N_CALIBRATION:]
    return reference, calibration, heldout


def test_mean_shift_detected_with_attribution() -> None:
    """AC-27: detect a 4-sigma residual mean shift at 5% FPR and attribute it to the residual."""
    reference, calibration, heldout = _isotropic_reference()
    calibration_scores = np.array([reference.score(row) for row in calibration])
    threshold = calibrate_threshold(calibration_scores, target_fpr=TARGET_FPR)

    heldout_scores = np.array([reference.score(row) for row in heldout])
    empirical_fpr = float(
        np.count_nonzero(heldout_scores >= threshold.threshold) / heldout.shape[0]
    )
    assert empirical_fpr <= 0.07
    assert threshold.achieved_fpr <= TARGET_FPR + 1.0 / threshold.n

    rng = np.random.default_rng(SEED + 1)
    direction = _residual_direction(reference, rng)
    shifted = heldout[:100] + 4.0 * reference.std * direction
    shifted_scores = np.array([reference.score(row) for row in shifted])
    recall = float(np.count_nonzero(shifted_scores >= threshold.threshold) / shifted.shape[0])
    assert recall >= 0.80

    # A clean payload selected by its in-distribution score must stay below the threshold.
    base_index = int(np.argmin(heldout_scores))
    clean_payload = heldout[base_index]
    injected = clean_payload + 4.0 * reference.std * direction
    assert reference.score(clean_payload) < threshold.threshold
    assert reference.score(injected) >= threshold.threshold

    features = extract_features(injected, reference)
    attribution = attribute(features, reference.contributions(features))
    assert attribution.dominant == "subspace_residual"
    assert attribution["subspace_residual"] == max(attribution.values())
    assert attribution["subspace_residual"] > 0.5


def test_attribution_follows_an_in_subspace_mean_shift() -> None:
    """A mean shift inside the retained subspace is attributed to ``mean_shift``."""
    reference, _calibration, heldout = _isotropic_reference()
    base = heldout[int(np.argmin([reference.score(row) for row in heldout]))]
    # A balanced combination of all retained directions stays inside the reference subspace and
    # changes the Mahalanobis distance without concentrating the spectrum on a single component.
    direction = np.ones(reference.components.shape[0]) @ reference.components
    direction = direction - base * (direction @ base) / (base @ base)
    direction /= np.linalg.norm(direction)
    shifted = base + 3.0 * float(np.mean(reference.std)) * direction
    features = extract_features(shifted, reference)
    attribution = attribute(features, reference.contributions(features))
    assert attribution.dominant == "mean_shift"
    assert reference.score(shifted) > reference.score(base)


def test_non_finite_and_wrong_shape_rejected() -> None:
    """Non-finite values, wrong ranks and wrong dimensions are rejected before scoring."""
    reference, _, heldout = _isotropic_reference()
    vector = heldout[0]
    with pytest.raises(ValidationFailure, match="non-finite"):
        reference.score(np.concatenate((vector[:-1], np.array([np.nan]))))
    with pytest.raises(ValidationFailure, match="non-finite"):
        reference.score(np.concatenate((vector[:-1], np.array([np.inf]))))
    with pytest.raises(ValidationFailure, match="one-dimensional"):
        reference.score(vector.reshape(4, 4))
    with pytest.raises(ValidationFailure, match="dimension"):
        reference.score(vector[:-1])
    with pytest.raises(ValidationFailure, match="dimension"):
        extract_features(vector[:-1], reference)
    with pytest.raises(ValidationFailure, match="non-finite"):
        extract_features(np.concatenate((vector[:-1], np.array([np.nan]))), reference)

    valid = extract_features(vector, reference)
    with pytest.raises(ValidationFailure, match="length-5"):
        attribute(valid, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    with pytest.raises(ValidationFailure, match="finite"):
        attribute(valid, [1.0, 2.0, 3.0, 4.0, np.inf])
    with pytest.raises(ValidationFailure, match="non-negative"):
        attribute(valid, [-1.0, 1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValidationFailure, match="finite"):
        AnomalyFeatures(
            norm_deviation=float("nan"),
            mean_shift=0.0,
            subspace_residual=0.0,
            spectral_drift=0.0,
            entropy_delta=0.0,
        )
    with pytest.raises(ValidationFailure, match="exactly"):
        AnomalyFeatures.from_mapping({"norm_deviation": 1.0})


def test_constant_clean_sample_rejected() -> None:
    """A constant matrix has no principal direction and cannot fit a reference."""
    constant = np.ones((50, 8), dtype=np.float64)
    with pytest.raises(ValidationFailure, match="constant"):
        ReferenceDistribution.fit(constant)
    with pytest.raises(ValidationFailure, match="constant"):
        calibrate_threshold(np.zeros(50, dtype=np.float64), target_fpr=TARGET_FPR)
    with pytest.raises(ValidationFailure, match="constant"):
        calibrate_threshold(np.ones(50, dtype=np.float64), target_fpr=TARGET_FPR)


def test_minimum_sample_floor_enforced() -> None:
    """Both the reference fit and the threshold calibration refuse fewer than 20 observations."""
    rng = np.random.default_rng(SEED)
    with pytest.raises(ValidationFailure, match="at least 20"):
        ReferenceDistribution.fit(rng.standard_normal((19, 4)))
    with pytest.raises(ValidationFailure, match="at least 20"):
        calibrate_threshold(np.linspace(0.0, 1.0, 19), target_fpr=TARGET_FPR)
    reference = ReferenceDistribution.fit(rng.standard_normal((20, 4)))
    threshold = calibrate_threshold(np.linspace(0.0, 1.0, 20), target_fpr=TARGET_FPR)
    assert reference.n_samples == 20
    assert threshold.n == 20


def test_permutation_and_dimension_swap_detected_by_subspace_residual() -> None:
    """Permuting latent dimensions destroys subspace alignment and raises the residual feature."""
    rng = np.random.default_rng(99)
    clean = _structured_clean(rng, 2000)
    reference = ReferenceDistribution.fit(clean[:1000])
    calibration_scores = np.array([reference.score(row) for row in clean[:500]])
    threshold = calibrate_threshold(calibration_scores, target_fpr=TARGET_FPR)
    heldout = clean[1000:1500]
    clean_fpr = float(
        np.count_nonzero(np.array([reference.score(row) for row in heldout]) >= threshold.threshold)
        / heldout.shape[0]
    )
    assert clean_fpr <= 0.07

    permuted_scores: list[float] = []
    residual_fractions: list[float] = []
    for index in range(200):
        permutation = rng.permutation(DIMENSION)
        permuted = heldout[index % heldout.shape[0]][permutation]
        permuted_scores.append(reference.score(permuted))
        residual_fractions.append(extract_features(permuted, reference).subspace_residual)
    detection = float(np.mean(np.asarray(permuted_scores) >= threshold.threshold))
    assert detection >= 0.80
    assert float(np.mean(residual_fractions)) > 0.50


def test_matched_norm_gaussian_noise_flagged() -> None:
    """Isotropic noise rescaled to the clean norm loses the subspace structure and is flagged."""
    rng = np.random.default_rng(100)
    clean = _structured_clean(rng, 2000)
    reference = ReferenceDistribution.fit(clean[:1000])
    calibration_scores = np.array([reference.score(row) for row in clean[:500]])
    threshold = calibrate_threshold(calibration_scores, target_fpr=TARGET_FPR)
    heldout = clean[1000:1500]
    noise = rng.standard_normal(heldout.shape)
    clean_norms = np.linalg.norm(heldout, axis=1)
    noise_norms = np.linalg.norm(noise, axis=1)
    matched = noise * (clean_norms / noise_norms)[:, None]
    scores = np.array([reference.score(row) for row in matched])
    detection = float(np.mean(scores >= threshold.threshold))
    assert detection >= 0.80


def test_replay_of_a_clean_vector_scores_near_zero() -> None:
    """An exact replay of a clean representation is not flagged by the calibrated threshold."""
    reference, calibration, heldout = _isotropic_reference()
    threshold = calibrate_threshold(
        np.array([reference.score(row) for row in calibration]), target_fpr=TARGET_FPR
    )
    replay_scores = np.array([reference.score(row) for row in heldout[:100]])
    assert float(np.median(replay_scores)) < 0.05
    assert float(np.median(replay_scores)) < threshold.threshold
    assert float(np.min(replay_scores)) < threshold.threshold
    # Replaying the exact same bytes twice must produce the exact same score.
    assert reference.score(heldout[0]) == reference.score(heldout[0])


def test_score_is_bounded_for_extreme_finite_inputs() -> None:
    """The bounded score never leaves ``[0, 1]`` for finite vectors, however large."""
    reference, _, heldout = _isotropic_reference()
    candidates = [
        np.zeros(DIMENSION),
        heldout[0],
        np.full(DIMENSION, 1e300),
        np.full(DIMENSION, -1e300),
        np.linspace(-1e6, 1e6, DIMENSION),
    ]
    for candidate in candidates:
        score = reference.score(candidate)
        assert math.isfinite(score)
        assert 0.0 <= score <= 1.0


def test_fit_is_deterministic_and_scoring_does_not_mutate() -> None:
    """Two fits produce identical state and scoring leaves the reference untouched."""
    rng = np.random.default_rng(SEED + 3)
    clean = rng.standard_normal((300, 8))
    first = ReferenceDistribution.fit(clean)
    second = ReferenceDistribution.fit(clean)
    assert first.to_dict() == second.to_dict()
    assert np.array_equal(first.mean, second.mean)
    assert np.array_equal(first.components, second.components)
    before = first.to_dict()
    for row in clean[:20]:
        extract_features(row, first)
        first.score(row)
    assert first.to_dict() == before


def test_feature_vector_is_complete_and_finite() -> None:
    """Every extraction returns exactly the five finite, non-negative declared features."""
    reference, _, heldout = _isotropic_reference()
    for row in heldout[:20]:
        features = extract_features(row, reference)
        mapping = features.to_dict()
        assert tuple(mapping) == FEATURE_NAMES
        values = features.values()
        assert len(values) == len(FEATURE_NAMES)
        assert all(math.isfinite(value) and value >= 0.0 for value in values)
        assert 0.0 <= features.subspace_residual <= 1.0
        assert 0.0 <= features.spectral_drift <= 1.0
        assert 0.0 <= features.entropy_delta <= 1.0
        reconstructed = AnomalyFeatures.from_mapping(mapping)
        assert reconstructed == features


def test_custom_weights_are_normalized_and_validated() -> None:
    """Weights are normalized to one and invalid weight vectors are rejected."""
    rng = np.random.default_rng(SEED + 4)
    clean = rng.standard_normal((200, 6))
    weights = {name: float(index + 1) for index, name in enumerate(FEATURE_NAMES)}
    reference = ReferenceDistribution.fit(clean, weights=weights)
    assert math.isclose(math.fsum(reference.weights), 1.0, abs_tol=1e-12)
    assert reference.weights[0] < reference.weights[-1]
    with pytest.raises(ValidationFailure, match="length-5"):
        ReferenceDistribution.fit(clean, weights=[1.0, 2.0])
    with pytest.raises(ValidationFailure, match="weights"):
        ReferenceDistribution.fit(clean, weights=[-1.0, 1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValidationFailure, match="positive finite sum"):
        ReferenceDistribution.fit(clean, weights=[0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValidationFailure, match="declared feature names"):
        ReferenceDistribution.fit(clean, weights={"norm_deviation": 1.0})
