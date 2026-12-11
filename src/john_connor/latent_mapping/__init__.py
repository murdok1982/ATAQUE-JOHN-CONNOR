"""Native latent mapping: held-out fitting, evaluation and the ``NO_GAIN`` selection gate."""

from __future__ import annotations

from john_connor.latent_mapping.evaluation import (
    AdapterPredictor,
    DestinationReconstructor,
    EvaluationReport,
    adapter_prediction,
    baseline_delta,
    cosine_alignment,
    evaluate_adapter,
    identity_baseline_r2,
    r2,
    reconstruction_mse,
)
from john_connor.latent_mapping.fitting import (
    DEFAULT_TEST_FRACTION,
    AdapterLike,
    FittingReport,
    fit_adapter,
    held_out_split,
)
from john_connor.latent_mapping.selection import (
    NO_GAIN,
    NO_GAIN_TOLERANCE_DEFAULT,
    REASON_ALL_STALE,
    REASON_BEST,
    REASON_NO_CANDIDATES,
    SelectionCandidate,
    SelectionResult,
    assert_activatable,
    select_adapter,
)

__all__ = [
    "DEFAULT_TEST_FRACTION",
    "NO_GAIN",
    "NO_GAIN_TOLERANCE_DEFAULT",
    "REASON_ALL_STALE",
    "REASON_BEST",
    "REASON_NO_CANDIDATES",
    "AdapterLike",
    "AdapterPredictor",
    "DestinationReconstructor",
    "EvaluationReport",
    "FittingReport",
    "SelectionCandidate",
    "SelectionResult",
    "adapter_prediction",
    "assert_activatable",
    "baseline_delta",
    "cosine_alignment",
    "evaluate_adapter",
    "fit_adapter",
    "held_out_split",
    "identity_baseline_r2",
    "r2",
    "reconstruction_mse",
    "select_adapter",
]
