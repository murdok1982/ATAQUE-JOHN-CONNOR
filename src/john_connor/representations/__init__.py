"""Representation schemas, validation, pooling, normalisation and statistics."""

from __future__ import annotations

# Import order matters: ``entity`` imports ``models.entities``, whose package initialiser reaches
# back into this package through the storage repositories. Importing ``model_entities`` first
# initialises that triangle in one deterministic direction instead of depending on which module a
# caller happened to import first. Statistics-only consumers (``john_connor.representations.stats``)
# stay importable from a cold interpreter because of this ordering.
import john_connor.models.entities as _model_entities  # noqa: F401  (import-order anchor)
from john_connor.representations.entity import (
    LAYER_INDEX_MAX,
    MAX_TENSOR_ELEMENTS,
    MAX_TENSOR_RANK,
    SUPPORTED_REPRESENTATION_DTYPES,
    PositionStrategy,
    RepresentationRecord,
    RepresentationStats,
)
from john_connor.representations.stats import (
    MAX_RESAMPLES,
    MIN_BOOTSTRAP_SAMPLES,
    MIN_PERMUTATIONS,
    BootstrapCI,
    HolmResult,
    PermutationResult,
    bootstrap_ci,
    cliffs_delta,
    holm_bonferroni,
    paired_bootstrap_ci,
    permutation_test,
)

__all__ = [
    "LAYER_INDEX_MAX",
    "MAX_RESAMPLES",
    "MAX_TENSOR_ELEMENTS",
    "MAX_TENSOR_RANK",
    "MIN_BOOTSTRAP_SAMPLES",
    "MIN_PERMUTATIONS",
    "SUPPORTED_REPRESENTATION_DTYPES",
    "BootstrapCI",
    "HolmResult",
    "PermutationResult",
    "PositionStrategy",
    "RepresentationRecord",
    "RepresentationStats",
    "bootstrap_ci",
    "cliffs_delta",
    "holm_bonferroni",
    "paired_bootstrap_ci",
    "permutation_test",
]
