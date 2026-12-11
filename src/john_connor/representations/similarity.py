"""Similarity reports over captured latent representations (``RESEARCH_PROTOCOL.md §7``).

The estimators themselves live in :mod:`john_connor.representations.metrics`; this module is the
small reporting layer that turns one of them into an auditable value object. It adds no formula of
its own and never upgrades a geometric similarity into a semantic claim:

* ``cka_linear`` - protocol metric ``M-05`` (linear CKA, centred features);
* ``cka_rbf`` - protocol metric ``M-06`` (RBF-kernel CKA, median-heuristic bandwidth);
* ``svcca`` - protocol metric ``M-07`` (PCA-truncated CCA, mean canonical correlation);
* ``cca`` - ridge-regularized CCA, reported as the mean canonical correlation.

Every entry point validates its operands at the boundary (2-D, finite, bounded element count) and
requires the two sides to describe the **same number of paired samples**. No estimator is defined
on a single observation, so ``n < 2`` is a typed 422 rather than a fabricated ``0`` or ``1``.

Epistemic note (``RESEARCH_PROTOCOL.md §1``): a high value means the two geometries are similar
under the reported estimator. It is not evidence of shared semantics, equivalence or correctness,
and the report's ``notes`` field restates the normalization the value depends on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import ArrayLike

from john_connor.core.errors import ValidationFailure
from john_connor.representations.algebra import FloatMatrix, as_float_matrix
from john_connor.representations.metrics import cca, linear_cka, rbf_cka, svcca

__all__ = [
    "SIMILARITY_METHODS",
    "SimilarityMatrix",
    "SimilarityMethod",
    "SimilarityReport",
    "compare",
    "pairwise_layer_similarity",
]

type SimilarityMethod = Literal["cka_linear", "cka_rbf", "svcca", "cca"]

#: The closed set of report methods; a value outside it is rejected, never mapped to a default.
SIMILARITY_METHODS: Final[tuple[SimilarityMethod, ...]] = (
    "cka_linear",
    "cka_rbf",
    "svcca",
    "cca",
)

#: A similarity report needs paired observations; one sample cannot support an estimate.
_MIN_PAIRED_SAMPLES: Final[int] = 2

#: Tolerance for the recomputed family mean (float summation order only).
_MEAN_TOLERANCE: Final[float] = 1e-12

#: Short normalization statement attached to every report so a value is never context-free.
_METHOD_NOTES: Final[Mapping[SimilarityMethod, str]] = {
    "cka_linear": (
        "linear CKA (M-05): column-centred features, Frobenius-norm cosine; "
        "invariant to isotropic rescaling and orthogonal rotation of either side"
    ),
    "cka_rbf": (
        "RBF CKA (M-06): double-centred Gaussian kernels with the median-heuristic bandwidth; "
        "sample-dependent normalization, not comparable across different sample sets"
    ),
    "svcca": (
        "SVCCA (M-07): per-side PCA at the declared variance threshold, then CCA; "
        "reported as the mean canonical correlation"
    ),
    "cca": (
        "ridge-regularized CCA: canonical correlations of whitenened covariance blocks; "
        "reported as the mean canonical correlation and dependent on the regularization"
    ),
}


@dataclass(frozen=True, slots=True)
class SimilarityReport:
    """One similarity value for one pair of representation matrices.

    Attributes:
        method: Estimator identifier; one of :data:`SIMILARITY_METHODS`.
        value: Finite similarity in ``[0, 1]`` under the reported estimator.
        n: Number of paired samples (rows) both operands contributed.
        layer: Optional hidden-state index this report belongs to.
        notes: Normalization statements that must travel with the value.
    """

    method: SimilarityMethod
    value: float
    n: int
    layer: int | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.method not in SIMILARITY_METHODS:
            raise ValidationFailure(
                "similarity method is not supported",
                {"field": "method", "value": str(self.method)},
            )
        if not np.isfinite(self.value):
            raise ValidationFailure(
                "similarity value must be finite",
                {"field": "value", "value": self.value, "method": self.method},
            )
        if self.value < 0.0 or self.value > 1.0:
            raise ValidationFailure(
                "similarity value must lie in [0, 1]",
                {"field": "value", "value": self.value, "method": self.method},
            )
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < _MIN_PAIRED_SAMPLES:
            raise ValidationFailure(
                "similarity requires at least two paired samples",
                {"field": "n", "value": self.n, "method": self.method},
            )
        if self.layer is not None and (
            isinstance(self.layer, bool) or not isinstance(self.layer, int) or self.layer < 0
        ):
            raise ValidationFailure(
                "layer must be a non-negative integer when present",
                {"field": "layer", "value": self.layer},
            )


@dataclass(frozen=True, slots=True)
class SimilarityMatrix:
    """A per-layer family of reports plus its mean value.

    Attributes:
        method: Estimator shared by every member report.
        mean: Arithmetic mean of the member values.
        n: Number of paired samples; every member must agree on it.
        per_layer: Member reports, ordered by ascending layer index.
        notes: Union of the member normalization notes (order-preserving, deduplicated).
    """

    method: SimilarityMethod
    mean: float
    n: int
    per_layer: tuple[SimilarityReport, ...]
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.per_layer:
            raise ValidationFailure(
                "a similarity matrix requires at least one layer report",
                {"field": "per_layer", "length": 0},
            )
        if len({report.method for report in self.per_layer}) != 1:
            methods = sorted({report.method for report in self.per_layer})
            raise ValidationFailure(
                "every layer report must use one method",
                {"field": "method", "methods": methods},
            )
        if len({report.n for report in self.per_layer}) != 1:
            raise ValidationFailure(
                "every layer report must agree on the sample count",
                {"field": "n", "counts": sorted({report.n for report in self.per_layer})},
            )
        expected = sum(report.value for report in self.per_layer) / len(self.per_layer)
        if not np.isfinite(self.mean) or abs(self.mean - expected) > _MEAN_TOLERANCE:
            raise ValidationFailure(
                "mean must equal the arithmetic mean of the layer values",
                {"field": "mean", "value": self.mean, "expected": expected},
            )

    @classmethod
    def from_reports(cls, reports: Sequence[SimilarityReport]) -> SimilarityMatrix:
        """Build a matrix from per-layer reports (order is preserved)."""
        items = tuple(reports)
        if not items:
            raise ValidationFailure(
                "at least one similarity report is required",
                {"field": "reports", "length": 0},
            )
        notes: list[str] = []
        for report in items:
            for note in report.notes:
                if note not in notes:
                    notes.append(note)
        return cls(
            method=items[0].method,
            mean=sum(report.value for report in items) / len(items),
            n=items[0].n,
            per_layer=items,
            notes=tuple(notes),
        )


def compare(
    left: ArrayLike,
    right: ArrayLike,
    *,
    method: str = "cka_linear",
) -> SimilarityReport:
    """Compare two ``(n_samples, n_features)`` matrices under ``method``.

    Args:
        left: First sample matrix; paired row-for-row with ``right``.
        right: Second sample matrix; same row count as ``left``.
        method: One of :data:`SIMILARITY_METHODS` (default linear CKA).

    Returns:
        A :class:`SimilarityReport` carrying the value, the paired sample count, the method and
        the normalization notes.

    Raises:
        ValidationFailure: Unknown method, non-2-D input, non-finite input, fewer than two
            samples, or a row-count mismatch.
        ResourceLimitError: An operand exceeds the element ceiling.
    """
    selected = _require_method(method)
    left_matrix = as_float_matrix(left, name="left")
    right_matrix = as_float_matrix(right, name="right")
    if left_matrix.shape[0] != right_matrix.shape[0]:
        raise ValidationFailure(
            "similarity operands must have the same number of paired samples",
            {
                "field": "samples",
                "left_rows": int(left_matrix.shape[0]),
                "right_rows": int(right_matrix.shape[0]),
                "method": selected,
            },
        )
    value = _estimate(selected, left_matrix, right_matrix)
    return SimilarityReport(
        method=selected,
        value=_bounded_similarity(value, method=selected),
        n=int(left_matrix.shape[0]),
        notes=(_METHOD_NOTES[selected],),
    )


def pairwise_layer_similarity(
    left_by_layer: Mapping[int, ArrayLike],
    right_by_layer: Mapping[int, ArrayLike],
    method: str = "cka_linear",
) -> list[SimilarityReport]:
    """Compare the same layer of two representations, one report per shared layer.

    Args:
        left_by_layer: Layer index -> ``(n_samples, n_features)`` matrix.
        right_by_layer: Layer index -> matrix with the same layers and sample count.
        method: Estimator used for every layer.

    Returns:
        One report per layer, ascending by layer index, each tagged with its ``layer``.

    Raises:
        ValidationFailure: Empty mappings, non-integer layer indices, a layer present on only
            one side, or any failure of :func:`compare`.
    """
    left = _require_layers(left_by_layer, field="left_by_layer")
    right = _require_layers(right_by_layer, field="right_by_layer")
    if left.keys() != right.keys():
        raise ValidationFailure(
            "both representations must expose the same layer indices",
            {
                "field": "layers",
                "left": sorted(left),
                "right": sorted(right),
            },
        )
    selected = _require_method(method)
    reports: list[SimilarityReport] = []
    for layer in sorted(left):
        report = compare(left[layer], right[layer], method=selected)
        reports.append(
            SimilarityReport(
                method=report.method,
                value=report.value,
                n=report.n,
                layer=layer,
                notes=report.notes,
            )
        )
    return reports


def _estimate(method: SimilarityMethod, left: FloatMatrix, right: FloatMatrix) -> float:
    """Dispatch to the native estimator and return a plain finite float."""
    if method == "cka_linear":
        return float(linear_cka(left, right))
    if method == "cka_rbf":
        return float(rbf_cka(left, right))
    if method == "svcca":
        return float(svcca(left, right).similarity)
    correlations = np.asarray(cca(left, right).canonical_correlations, dtype=np.float64)
    if correlations.size == 0:
        raise ValidationFailure(
            "CCA returned no canonical correlations",
            {"method": method, "n": int(left.shape[0])},
        )
    return float(correlations.mean())


def _bounded_similarity(value: float, *, method: SimilarityMethod) -> float:
    """Return ``value`` clamped to ``[0, 1]`` within numerical tolerance.

    Every estimator used here is bounded by Cauchy-Schwarz in exact arithmetic. LAPACK rounding
    can produce ``1 + 2e-16``; snapping that to exactly one is a representation fix, not a change
    of the measured quantity, and a value outside the tolerance is still an error.
    """
    if not np.isfinite(value):
        raise ValidationFailure(
            "similarity estimator produced a non-finite value",
            {"field": "value", "method": method},
        )
    tolerance = 1e-9
    if value < -tolerance or value > 1.0 + tolerance:
        raise ValidationFailure(
            "similarity estimator produced a value outside [0, 1]",
            {"field": "value", "value": value, "method": method},
        )
    return float(min(1.0, max(0.0, value)))


def _require_method(method: object) -> SimilarityMethod:
    """Return a validated estimator identifier or raise a typed 422."""
    if isinstance(method, str) and method in SIMILARITY_METHODS:
        return method
    raise ValidationFailure(
        "method must be one of cka_linear, cka_rbf, svcca, cca",
        {"field": "method", "value": str(method), "supported": list(SIMILARITY_METHODS)},
    )


def _require_layers(value: object, *, field: str) -> Mapping[int, ArrayLike]:
    """Validate a layer mapping: non-empty, integer keys, array-like values."""
    if not isinstance(value, Mapping) or not value:
        raise ValidationFailure(
            f"{field} must be a non-empty mapping of layer index to matrix",
            {"field": field, "value_type": type(value).__name__},
        )
    layers: dict[int, ArrayLike] = {}
    for key, matrix in value.items():
        if isinstance(key, bool) or not isinstance(key, int) or key < 0:
            raise ValidationFailure(
                f"{field} layer indices must be non-negative integers",
                {"field": field, "key": repr(key)},
            )
        layers[key] = matrix
    return layers
