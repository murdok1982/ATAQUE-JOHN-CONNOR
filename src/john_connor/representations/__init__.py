"""Representation schemas, validation, pooling, normalisation, algebra and statistics."""

from __future__ import annotations

# Import order matters: ``entity`` imports ``models.entities``, whose package initialiser reaches
# back into this package through the storage repositories. Importing ``model_entities`` first
# initialises that triangle in one deterministic direction instead of depending on which module a
# caller happened to import first. Statistics-only consumers (``john_connor.representations.stats``)
# stay importable from a cold interpreter because of this ordering.
import john_connor.models.entities as _model_entities  # noqa: F401  (import-order anchor)
from john_connor.representations.algebra import (
    DEFAULT_MAX_ELEMENTS,
    MIN_SAMPLES,
    ZERO_NORM_EPS,
    FloatMatrix,
    FloatVector,
    as_float_matrix,
    as_float_vector,
    center,
    cosine_similarity,
    cosine_similarity_matrix,
    euclidean_distance,
    gram_matrix,
    l2_normalize,
    pairwise_euclidean,
    row_norms,
)
from john_connor.representations.entity import (
    LAYER_INDEX_MAX,
    MAX_TENSOR_ELEMENTS,
    MAX_TENSOR_RANK,
    SUPPORTED_REPRESENTATION_DTYPES,
    PositionStrategy,
    RepresentationRecord,
    RepresentationStats,
)
from john_connor.representations.metrics import (
    CCA_REGULARIZATION_DEFAULT,
    CKA_KERNELS,
    SVCCA_VARIANCE_RETAINED_DEFAULT,
    CCAResult,
    CkaKernel,
    KMeansResult,
    PCAResult,
    ProcrustesResult,
    SVCCAResult,
    cca,
    cka,
    kmeans,
    linear_cka,
    pca,
    principal_angles,
    procrustes,
    rbf_cka,
    svcca,
)

# The service composes instrumentation, model-provider and storage seams. Importing it eagerly would
# close a package-initialisation cycle (service -> instrumentation.extractor -> positions ->
# representations.entity -> representations.__init__), so it is resolved lazily via PEP 562 below.
from john_connor.representations.similarity import (
    SIMILARITY_METHODS,
    SimilarityMatrix,
    SimilarityMethod,
    SimilarityReport,
    compare,
    pairwise_layer_similarity,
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
    "CCA_REGULARIZATION_DEFAULT",
    "CKA_KERNELS",
    "DEFAULT_MAX_ELEMENTS",
    "LAYER_INDEX_MAX",
    "MAX_RESAMPLES",
    "MAX_TENSOR_ELEMENTS",
    "MAX_TENSOR_RANK",
    "MIN_BOOTSTRAP_SAMPLES",
    "MIN_PERMUTATIONS",
    "MIN_SAMPLES",
    "SIMILARITY_METHODS",
    "SUPPORTED_REPRESENTATION_DTYPES",
    "SVCCA_VARIANCE_RETAINED_DEFAULT",
    "ZERO_NORM_EPS",
    "BootstrapCI",
    "CCAResult",
    "CkaKernel",
    "FloatMatrix",
    "FloatVector",
    "HolmResult",
    "KMeansResult",
    "PCAResult",
    "PermutationResult",
    "PositionStrategy",
    "ProcrustesResult",
    "RepresentationRecord",
    "RepresentationService",
    "RepresentationStats",
    "SVCCAResult",
    "SimilarityMatrix",
    "SimilarityMethod",
    "SimilarityReport",
    "as_float_matrix",
    "as_float_vector",
    "bootstrap_ci",
    "cca",
    "center",
    "cka",
    "cliffs_delta",
    "compare",
    "cosine_similarity",
    "cosine_similarity_matrix",
    "euclidean_distance",
    "gram_matrix",
    "holm_bonferroni",
    "kmeans",
    "l2_normalize",
    "linear_cka",
    "paired_bootstrap_ci",
    "pairwise_euclidean",
    "pairwise_layer_similarity",
    "pca",
    "permutation_test",
    "principal_angles",
    "procrustes",
    "rbf_cka",
    "row_norms",
    "svcca",
]


_SERVICE_EXPORTS = frozenset({"RepresentationService"})


def __getattr__(name: str) -> object:
    """Resolve heavyweight service symbols lazily to keep package imports acyclic."""
    if name in _SERVICE_EXPORTS:
        from importlib import import_module

        module = import_module("john_connor.representations.service")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
