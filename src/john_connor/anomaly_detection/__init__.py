"""Calibrated distributional and reconstruction-based anomaly detection (REQ-33, REQ-34).

The public surface is three layers:

* :class:`~john_connor.anomaly_detection.features.AnomalyFeatures` and
  :func:`~john_connor.anomaly_detection.features.extract_features` - the five bounded,
  attributable features computed against a reference distribution;
* :class:`~john_connor.anomaly_detection.reference.ReferenceDistribution` - the per-model fit,
  the bounded score and the JSON-only persistence format;
* :func:`~john_connor.anomaly_detection.thresholds.calibrate_threshold` and
  :class:`~john_connor.anomaly_detection.thresholds.DecisionBand` - the offline ``target_fpr``
  calibration and the allow/review/block band.

A defense pipeline consumes :class:`~john_connor.anomaly_detection.features.AnomalyDetector`; the
default implementation is
:class:`~john_connor.anomaly_detection.reference.ReferenceAnomalyDetector`.
"""

from __future__ import annotations

from john_connor.anomaly_detection.features import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    MAX_FEATURE_VALUE,
    MAX_STANDARDIZED_VALUE,
    SMOOTH_MARGIN,
    AnomalyDetector,
    AnomalyFeatures,
    FeatureAttribution,
    ReferenceModel,
    attribute,
    extract_features,
    raw_contributions,
)
from john_connor.anomaly_detection.reference import (
    DEFAULT_REG,
    DEFAULT_VARIANCE_RETAINED,
    MIN_REFERENCE_SAMPLES,
    REFERENCE_SCHEMA_VERSION,
    ReferenceAnomalyDetector,
    ReferenceDistribution,
    score_against,
    score_features,
)
from john_connor.anomaly_detection.thresholds import (
    DEFAULT_REVIEW_MULTIPLIER,
    DEFAULT_TARGET_FPR,
    MIN_CALIBRATION_SAMPLES,
    AnomalyVerdict,
    DecisionBand,
    Threshold,
    calibrate_threshold,
    classify,
)

__all__ = [
    "DEFAULT_REG",
    "DEFAULT_REVIEW_MULTIPLIER",
    "DEFAULT_TARGET_FPR",
    "DEFAULT_VARIANCE_RETAINED",
    "FEATURE_COUNT",
    "FEATURE_NAMES",
    "MAX_FEATURE_VALUE",
    "MAX_STANDARDIZED_VALUE",
    "MIN_CALIBRATION_SAMPLES",
    "MIN_REFERENCE_SAMPLES",
    "REFERENCE_SCHEMA_VERSION",
    "SMOOTH_MARGIN",
    "AnomalyDetector",
    "AnomalyFeatures",
    "AnomalyVerdict",
    "DecisionBand",
    "FeatureAttribution",
    "ReferenceAnomalyDetector",
    "ReferenceDistribution",
    "ReferenceModel",
    "Threshold",
    "attribute",
    "calibrate_threshold",
    "classify",
    "extract_features",
    "raw_contributions",
    "score_against",
    "score_features",
]
