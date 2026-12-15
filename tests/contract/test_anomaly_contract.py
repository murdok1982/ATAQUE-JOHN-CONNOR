"""Contract tests for the anomaly detector interfaces (JC-072, REQ-33/REQ-34).

The contract is expressed as executable invariants over a fitted reference and the public facade:
deterministic fitting and scoring across independent instances, a lossless JSON round trip (no
pickle), a bounded score with a complete non-empty attribution, strict rejection of malformed
serialized references, an ordered decision band, and zero network access during fitting, scoring
and calibration.
"""

from __future__ import annotations

import copy
import json
import math
import socket
from pathlib import Path

import numpy as np
import pytest

from john_connor.anomaly_detection import (
    FEATURE_NAMES,
    AnomalyDetector,
    AnomalyFeatures,
    AnomalyVerdict,
    DecisionBand,
    ReferenceAnomalyDetector,
    ReferenceDistribution,
    attribute,
    calibrate_threshold,
    classify,
    extract_features,
)
from john_connor.core.errors import ValidationFailure

pytestmark = pytest.mark.contract

SEED = 20261211
DIMENSION = 8
N_SAMPLES = 300


def _clean(rng: np.random.Generator, n_samples: int = N_SAMPLES) -> np.ndarray:
    return rng.standard_normal((n_samples, DIMENSION))


def _reference() -> ReferenceDistribution:
    return ReferenceDistribution.fit(_clean(np.random.default_rng(SEED)))


def _payload() -> dict[str, object]:
    return _reference().to_dict()


def test_detector_protocol_is_satisfied_by_the_facade() -> None:
    """The concrete facade implements the defense-engine seam."""
    detector = ReferenceAnomalyDetector()
    assert isinstance(detector, AnomalyDetector)
    rng = np.random.default_rng(SEED)
    clean = _clean(rng)
    reference = detector.fit_reference(clean)
    assert reference.n_samples == N_SAMPLES
    score = detector.score(clean[0], reference)
    assert 0.0 <= score <= 1.0
    assert score == reference.score(clean[0])


def test_fitting_and_scoring_are_deterministic_across_instances() -> None:
    """Two independent fits on the same bytes produce identical state and identical scores."""
    rng = np.random.default_rng(SEED + 1)
    clean = _clean(rng)
    first = ReferenceDistribution.fit(clean)
    second = ReferenceDistribution.fit(clean)
    assert first.to_dict() == second.to_dict()
    assert np.array_equal(first.mean, second.mean)
    assert np.array_equal(first.components, second.components)
    assert np.array_equal(first.spectrum, np.asarray(second.spectrum))
    for row in clean[:25]:
        assert first.score(row) == second.score(row)


def test_reference_json_round_trip_preserves_scores(tmp_path: Path) -> None:
    """The reference survives dict, string and file JSON round trips without losing a score."""
    reference = _reference()
    payload = reference.to_dict()
    assert payload["schema_version"] == 1
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
    from_dict = ReferenceDistribution.from_dict(json.loads(encoded))
    assert from_dict.to_dict() == payload
    from_json = ReferenceDistribution.from_json(reference.to_json())
    assert from_json.to_dict() == payload
    target = reference.save(tmp_path / "reference.json")
    from_file = ReferenceDistribution.load(target)
    assert from_file.to_dict() == payload
    rng = np.random.default_rng(SEED + 2)
    for row in _clean(rng, 25):
        expected = reference.score(row)
        assert from_dict.score(row) == expected
        assert from_json.score(row) == expected
        assert from_file.score(row) == expected


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_key",
        "extra_key",
        "bad_version",
        "non_finite",
        "bad_component_shape",
        "non_orthonormal",
        "bad_spectrum",
        "bad_weights",
        "too_few_samples",
    ],
)
def test_reference_loader_rejects_malformed_payloads(mutation: str) -> None:
    """A hostile or corrupted serialized reference is rejected, never loaded."""
    payload = copy.deepcopy(_payload())
    if mutation == "missing_key":
        payload.pop("mean")
    elif mutation == "extra_key":
        payload["unexpected"] = 1
    elif mutation == "bad_version":
        payload["schema_version"] = 2
    elif mutation == "non_finite":
        cast_mean = payload["mean"]
        assert isinstance(cast_mean, list)
        cast_mean[0] = float("nan")
    elif mutation == "bad_component_shape":
        components = payload["components"]
        assert isinstance(components, list)
        components[0] = components[0][:-1]
    elif mutation == "non_orthonormal":
        components = payload["components"]
        assert isinstance(components, list)
        row = components[0]
        assert isinstance(row, list)
        row[0] = float(row[0]) + 1.0
    elif mutation == "bad_spectrum":
        spectrum = payload["spectrum"]
        assert isinstance(spectrum, list)
        spectrum[0] = float(spectrum[0]) + 1.0
    elif mutation == "bad_weights":
        weights = payload["weights"]
        assert isinstance(weights, list)
        weights[0] = float(weights[0]) + 1.0
    elif mutation == "too_few_samples":
        payload["n_samples"] = 19
    with pytest.raises(ValidationFailure):
        ReferenceDistribution.from_dict(payload)


def test_reference_json_loader_rejects_non_json_and_non_mapping() -> None:
    """The text and mapping boundaries are strict."""
    with pytest.raises(ValidationFailure, match="malformed"):
        ReferenceDistribution.from_json("{not json")
    with pytest.raises(ValidationFailure, match="mapping"):
        ReferenceDistribution.from_dict([])
    with pytest.raises(ValidationFailure, match="non-empty JSON"):
        ReferenceDistribution.from_json("")


def test_score_and_attribution_are_bounded_and_complete() -> None:
    """Scores stay in [0, 1]; attribution is non-empty, non-negative and sums to one."""
    reference = _reference()
    rng = np.random.default_rng(SEED + 3)
    candidates = np.vstack(
        [
            _clean(rng, 100),
            np.zeros((1, DIMENSION)),
            np.full((1, DIMENSION), 1e100),
            np.full((1, DIMENSION), -1e100),
        ]
    )
    for row in candidates:
        score = reference.score(row)
        assert np.isfinite(score)
        assert 0.0 <= score <= 1.0
        features = extract_features(row, reference)
        assert tuple(features.to_dict()) == FEATURE_NAMES
        assert all(np.isfinite(value) and value >= 0.0 for value in features.values())
        attribution = attribute(features, reference.contributions(features))
        assert len(attribution) == len(FEATURE_NAMES)
        assert all(value >= 0.0 for value in attribution.values())
        assert abs(math.fsum(attribution.values()) - 1.0) < 1e-12
        assert attribution.dominant in FEATURE_NAMES
        default = attribute(features)
        assert abs(math.fsum(default.values()) - 1.0) < 1e-12


def test_calibrated_threshold_reports_achieved_fpr() -> None:
    """Calibration is rank based, monotone in the target and reports its achieved rate."""
    reference = _reference()
    rng = np.random.default_rng(SEED + 4)
    scores = np.array([reference.score(row) for row in _clean(rng, 500)])
    low = calibrate_threshold(scores, target_fpr=0.01)
    medium = calibrate_threshold(scores, target_fpr=0.05)
    high = calibrate_threshold(scores, target_fpr=0.10)
    assert low.n == medium.n == high.n == 500
    assert low.threshold >= medium.threshold >= high.threshold
    for threshold, target in ((low, 0.01), (medium, 0.05), (high, 0.10)):
        assert 0.0 <= threshold.achieved_fpr <= 1.0
        assert threshold.achieved_fpr <= target + 1.0 / threshold.n


def test_decision_band_is_ordered_and_classifies() -> None:
    """Review is below block, and the three verdicts map to the documented bands."""
    reference = _reference()
    rng = np.random.default_rng(SEED + 5)
    scores = np.array([reference.score(row) for row in _clean(rng, 500)])
    band = DecisionBand.calibrate(scores, target_fpr=0.05)
    assert band.review_threshold <= band.block_threshold
    assert band.review_fpr > band.target_fpr
    assert band.classify(0.0) is AnomalyVerdict.ALLOW
    assert band.classify(band.review_threshold) is AnomalyVerdict.REVIEW
    assert band.classify(band.block_threshold) is AnomalyVerdict.BLOCK
    assert classify(0.0, band) is AnomalyVerdict.ALLOW
    with pytest.raises(ValidationFailure, match="band"):
        classify(0.0, object())  # type: ignore[arg-type]


def test_scoring_never_mutates_the_reference() -> None:
    """The reference is a value; scoring is a pure read."""
    reference = _reference()
    before = reference.to_dict()
    rng = np.random.default_rng(SEED + 6)
    for row in _clean(rng, 50):
        reference.score(row)
        reference.contributions(extract_features(row, reference))
    assert reference.to_dict() == before


def test_no_network_during_fit_score_and_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    """The detector is offline: no socket is opened during any public operation."""

    def deny(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("anomaly detection attempted a network connection")

    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    rng = np.random.default_rng(SEED + 7)
    clean = _clean(rng)
    reference = ReferenceDistribution.fit(clean)
    scores = np.array([reference.score(row) for row in clean[:100]])
    threshold = calibrate_threshold(scores, target_fpr=0.05)
    band = DecisionBand.calibrate(scores, target_fpr=0.05)
    assert threshold.threshold >= 0.0
    verdict = band.classify(reference.score(clean[0]))
    assert isinstance(verdict, AnomalyVerdict)


def test_anomaly_features_mapping_is_strict() -> None:
    """The feature value object accepts exactly the five declared keys."""
    reference = _reference()
    features = extract_features(_clean(np.random.default_rng(SEED + 8), 1)[0], reference)
    payload = features.to_dict()
    assert AnomalyFeatures.from_mapping(payload) == features
    missing = dict(payload)
    missing.pop("norm_deviation")
    with pytest.raises(ValidationFailure, match="exactly"):
        AnomalyFeatures.from_mapping(missing)
    extra = dict(payload)
    extra["unknown"] = 1.0
    with pytest.raises(ValidationFailure, match="exactly"):
        AnomalyFeatures.from_mapping(extra)
