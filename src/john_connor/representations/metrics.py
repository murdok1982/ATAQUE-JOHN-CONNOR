"""Native representation-similarity estimators (PCA, CKA, SVCCA, CCA, Procrustes, k-means).

Every estimator in this module is implemented directly on NumPy ``float64``. No scikit-learn
equivalent is imported, wrapped or shadowed: the formulas below *are* the specification
(``RESEARCH_PROTOCOL.md`` section 7) and each docstring states the estimator, its normalization and
the assumptions it makes, so a reviewer can check the code against the protocol line by line.

Estimator inventory and protocol mapping
----------------------------------------
==============================  ================  ===============================================
Function                        Protocol id       Normalization
==============================  ================  ===============================================
:func:`pca`                     -                 column-centred; variance divides by ``n - 1``
:func:`principal_angles`        -                 orthonormal row-space bases; angles in [0, pi/2]
:func:`linear_cka`              ``M-05``          centred features; Frobenius-norm cosine
:func:`rbf_cka`                 ``M-06``          double-centred kernel; median-heuristic bandwidth
:func:`svcca`                   ``M-07``          per-side PCA (99% default) then CCA
:func:`cca`                     -                 ridge-regularized, whitened cross-covariance
:func:`procrustes`              -                 centred; optimal orthogonal map (+ scale/offset)
:func:`kmeans`                  -                 k-means++ seeding, Lloyd iterations
==============================  ================  ===============================================

Shared conventions
------------------
- **Determinism.** SVD/eigh are deterministic for a given LAPACK build, and every remaining
  degree of freedom is pinned: component and weight signs follow a stated convention, k-means uses
  an explicit ``np.random.default_rng(seed)`` and a canonical centroid order. Two calls on the same
  bits in the same process return the same bits.
- **Sign convention (PCA / CCA).** The eigenvector sign is arbitrary in the eigenproblem; this
  module fixes it so that the largest-magnitude loading of each component is **positive**. Reports
  and manifests therefore do not churn between runs because of a sign flip.
- **Bounded work.** Every estimator reuses the element ceiling and the finiteness gate of
  :mod:`john_connor.representations.algebra`; nothing here accepts ``NaN``/``Inf`` or an
  unvalidated 1-D array.
- **Epistemic scope.** A high CKA or SVCCA value says the two representation geometries are
  similar. It does **not** say the two models mean the same thing, and no value from this module
  may be reported as semantic equivalence (``RESEARCH_PROTOCOL.md`` section 1).
"""

# ``X``/``Y``/``A``/``B`` are the notation fixed by ``RESEARCH_PROTOCOL.md`` section 7 (M-05..M-09)
# and by ``SPEC.md`` AC-11..AC-14; renaming the operands would break traceability to the formulas.
# ruff: noqa: N803

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from john_connor.core.errors import ResourceLimitError, ValidationFailure
from john_connor.representations.algebra import (
    DEFAULT_MAX_ELEMENTS,
    MIN_SAMPLES,
    FloatMatrix,
    FloatVector,
    as_float_matrix,
)

__all__ = [
    "CCA_REGULARIZATION_DEFAULT",
    "CKA_KERNELS",
    "RBF_KERNEL_MAX_ELEMENTS",
    "RBF_MEDIAN_MAX_POINTS",
    "SVCCA_VARIANCE_RETAINED_DEFAULT",
    "CCAResult",
    "CkaKernel",
    "KMeansResult",
    "PCAResult",
    "ProcrustesResult",
    "SVCCAResult",
    "cca",
    "cka",
    "kmeans",
    "linear_cka",
    "pca",
    "principal_angles",
    "procrustes",
    "rbf_cka",
    "svcca",
]

type IntVector = NDArray[np.int64]
"""A one-dimensional ``int64`` array (k-means labels)."""

type CkaKernel = Literal["linear", "rbf"]

CKA_KERNELS: Final[tuple[CkaKernel, ...]] = ("linear", "rbf")
"""Kernel families admitted by the :func:`cka` facade."""

SVCCA_VARIANCE_RETAINED_DEFAULT: Final[float] = 0.99
"""``M-07`` fixes SVCCA at 99% retained variance per side."""

CCA_REGULARIZATION_DEFAULT: Final[float] = 1e-6
"""Ridge added to each within-set covariance before whitening (default CCA stability margin)."""

RBF_MEDIAN_MAX_POINTS: Final[int] = 2048
"""Above this pooled sample count the median heuristic uses a deterministic strided subsample."""

RBF_KERNEL_MAX_ELEMENTS: Final[int] = 67_108_864
"""Ceiling on one ``n x n`` kernel matrix (512 MiB of float64); RBF CKA is quadratic by nature."""

_VARIANCE_RETENTION_TOLERANCE: Final[float] = 1e-12
"""Relative slack when comparing a cumulative variance ratio against the retention threshold."""

_WHITENING_FLOOR_RATIO: Final[float] = 1e-12
"""Eigenvalue floor, relative to the largest, keeping whitening finite for rank-deficient input."""


# --------------------------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------------------------


def _vector_list(vector: FloatVector) -> list[float]:
    """Return a JSON-friendly list of floats for a 1-D array."""
    values: list[float] = np.asarray(vector, dtype=np.float64).reshape(-1).tolist()
    return values


def _matrix_list(matrix: FloatMatrix) -> list[list[float]]:
    """Return a JSON-friendly row-major list of floats for a 2-D array."""
    values: list[list[float]] = np.asarray(matrix, dtype=np.float64).tolist()
    return values


@dataclass(frozen=True, slots=True)
class PCAResult:
    """Result of a principal component analysis performed through the SVD of the centred matrix.

    The decomposition is ``Xc = U diag(s) Vt`` with ``Xc = X - mean``. ``components`` holds the
    right singular vectors in descending singular-value order, ``scores`` holds the projected
    observations, and the explained variance follows the sample-covariance normalization of
    ``SPEC.md`` AC-11 (divide by ``n - 1``), so ``explained_variance`` sums to the total sample
    variance of ``X``.
    """

    mean: FloatVector
    """Column means removed before the decomposition (shape ``(d,)``)."""

    components: FloatMatrix
    """Principal directions, one per row (shape ``(k, d)``), sign-canonicalised."""

    singular_values: FloatVector
    """Retained singular values of the centred matrix (shape ``(k,)``), descending."""

    explained_variance: FloatVector
    """``s**2 / (n - 1)`` per retained component (shape ``(k,)``)."""

    explained_variance_ratio: FloatVector
    """Retained variance over *total* variance of the centred matrix (shape ``(k,)``)."""

    scores: FloatMatrix
    """Projected observations ``Xc @ components.T`` (shape ``(n, k)``)."""

    @property
    def n_samples(self) -> int:
        """Number of observations in the decomposed matrix."""
        return int(self.scores.shape[0])

    @property
    def n_features(self) -> int:
        """Number of original features."""
        return int(self.mean.shape[0])

    @property
    def n_components(self) -> int:
        """Number of retained components."""
        return int(self.components.shape[0])

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary (full precision, no rounding)."""
        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "n_components": self.n_components,
            "mean": _vector_list(self.mean),
            "components": _matrix_list(self.components),
            "singular_values": _vector_list(self.singular_values),
            "explained_variance": _vector_list(self.explained_variance),
            "explained_variance_ratio": _vector_list(self.explained_variance_ratio),
            "scores": _matrix_list(self.scores),
        }


@dataclass(frozen=True, slots=True)
class SVCCAResult:
    """Result of singular-vector CCA (``M-07``): per-side PCA truncation followed by CCA.

    ``x_basis``/``y_basis`` are the retained PCA directions (features x components) and
    ``x_scores``/``y_scores`` the corresponding projections of the *centred* inputs. The
    projection bases are deliberately excluded from :meth:`to_dict`: they are matrices of feature
    loadings, and a report payload must stay bounded. They remain available as fields for adapters.
    """

    canonical_correlations: FloatVector
    """Canonical correlations of the retained subspaces, descending, in ``[0, 1]``."""

    similarity: float
    """Mean canonical correlation, i.e. protocol metric ``M-07``."""

    x_dim: int
    """Number of PCA dimensions retained for ``X``."""

    y_dim: int
    """Number of PCA dimensions retained for ``Y``."""

    x_variance_retained: float
    """Cumulative explained-variance ratio actually reached on the ``X`` side."""

    y_variance_retained: float
    """Cumulative explained-variance ratio actually reached on the ``Y`` side."""

    x_basis: FloatMatrix
    """Retained PCA directions of ``X`` (shape ``(d_x, x_dim)``)."""

    y_basis: FloatMatrix
    """Retained PCA directions of ``Y`` (shape ``(d_y, y_dim)``)."""

    x_scores: FloatMatrix
    """Projection of centred ``X`` onto ``x_basis`` (shape ``(n, x_dim)``)."""

    y_scores: FloatMatrix
    """Projection of centred ``Y`` onto ``y_basis`` (shape ``(n, y_dim)``)."""

    @property
    def n_samples(self) -> int:
        """Number of paired observations."""
        return int(self.x_scores.shape[0])

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary (bases and scores stay out of the payload)."""
        return {
            "n_samples": self.n_samples,
            "x_dim": self.x_dim,
            "y_dim": self.y_dim,
            "x_variance_retained": self.x_variance_retained,
            "y_variance_retained": self.y_variance_retained,
            "canonical_correlations": _vector_list(self.canonical_correlations),
            "similarity": self.similarity,
        }


@dataclass(frozen=True, slots=True)
class CCAResult:
    """Result of a ridge-regularized canonical correlation analysis.

    ``x_weights``/``y_weights`` are the canonical direction vectors (features x components); the
    canonical variates are ``x_scores = Xc @ x_weights`` and ``y_scores = Yc @ y_weights``. With
    ``reg = 0`` the variates have unit covariance on their own side and their Pearson correlation
    equals ``canonical_correlations`` to numerical precision; a positive ``reg`` shrinks that
    identity slightly, which is the price of a solvable system when ``n <= d``.
    """

    canonical_correlations: FloatVector
    """Descending canonical correlations in ``[0, 1]``."""

    x_weights: FloatMatrix
    """Canonical directions for ``X`` (shape ``(d_x, k)``), sign-canonicalised."""

    y_weights: FloatMatrix
    """Canonical directions for ``Y`` (shape ``(d_y, k)``), sign-canonicalised."""

    x_scores: FloatMatrix
    """Canonical variates of ``X`` (shape ``(n, k)``)."""

    y_scores: FloatMatrix
    """Canonical variates of ``Y`` (shape ``(n, k)``)."""

    reg: float
    """Ridge value added to both within-set covariance matrices."""

    n_samples: int
    """Number of paired observations."""

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary (weights and variates stay out of the payload)."""
        return {
            "n_samples": self.n_samples,
            "reg": self.reg,
            "canonical_correlations": _vector_list(self.canonical_correlations),
        }


@dataclass(frozen=True, slots=True)
class ProcrustesResult:
    """Result of an orthogonal (optionally reflective) Procrustes alignment of ``X`` onto ``Y``.

    The fitted map is::

        align(X) = scale * (X - source_mean) @ rotation + translation

    with ``rotation`` orthogonal. ``rotation`` minimizes ``||Xc R - Yc||_F`` over the permitted
    group (``SO(d)`` by default, ``O(d)`` when ``allow_reflection=True``).
    """

    rotation: FloatMatrix
    """Orthogonal matrix (shape ``(d, d)``) mapping centred ``X`` onto centred ``Y``."""

    scale: float
    """Non-negative least-squares scale applied after the rotation."""

    source_mean: FloatVector
    """Column means of ``X`` removed before the rotation (shape ``(d,)``)."""

    translation: FloatVector
    """Column means of ``Y``, added after the rotation (shape ``(d,)``).

    This is the offset of the *centred* parametrization, not the effective intercept in the original
    units: ``align(X) = scale * (X - source_mean) @ rotation + translation``, so the intercept is
    ``translation - scale * source_mean @ rotation``.
    """

    residual: float
    """Frobenius norm ``||scale * Xc @ R - Yc||_F`` of the centred fit."""

    reflected: bool
    """True exactly when the applied rotation has ``det = -1`` (an improper map was used)."""

    singular_values: FloatVector
    """Singular values of ``Xc.T @ Yc`` in descending order (alignment spectrum)."""

    n_samples: int
    """Number of paired observations."""

    def transform(self, vectors: ArrayLike) -> FloatMatrix:
        """Apply the fitted similarity map to new observations of the same width.

        Args:
            vectors: Matrix of shape ``(m, d)`` with the same ``d`` as the aligned ``X``.

        Returns:
            Aligned matrix of shape ``(m, d)``.

        Raises:
            ValidationFailure: ``vectors`` is invalid or its width differs from ``d``.
        """
        matrix = as_float_matrix(vectors, name="vectors")
        expected = int(self.rotation.shape[1])
        if matrix.shape[1] != expected:
            raise ValidationFailure(
                "procrustes transform requires the aligned feature dimension",
                {"field": "vectors", "features": matrix.shape[1], "expected": expected},
            )
        aligned: FloatMatrix = self.scale * (matrix - self.source_mean) @ self.rotation
        aligned = aligned + self.translation
        return aligned

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary of the fitted map."""
        return {
            "n_samples": self.n_samples,
            "rotation": _matrix_list(self.rotation),
            "scale": self.scale,
            "source_mean": _vector_list(self.source_mean),
            "translation": _vector_list(self.translation),
            "residual": self.residual,
            "reflected": self.reflected,
            "singular_values": _vector_list(self.singular_values),
        }


@dataclass(frozen=True, slots=True)
class KMeansResult:
    """Result of a seeded k-means fit.

    Centroids are sorted lexicographically by coordinate and labels are remapped to match, so the
    label numbering is canonical: two fits with the same seed produce the same labels *and* the
    same centroid order, and a fit that finds the same partition from a different initialization
    order still reports it identically.
    """

    labels: IntVector
    """Cluster index per observation (shape ``(n,)``) in canonical centroid order."""

    centroids: FloatMatrix
    """Final centroids, lexicographically ordered (shape ``(k, d)``)."""

    inertia: float
    """Sum of squared distances from each observation to its assigned centroid."""

    inertia_history: tuple[float, ...]
    """Inertia measured at each Lloyd iteration; non-increasing by construction."""

    n_iter: int
    """Number of recorded Lloyd iterations for the best restart."""

    n_init: int
    """Number of independent k-means++ restarts performed."""

    seed: int
    """Seed used for every restart's k-means++ initialization."""

    k: int
    """Number of clusters."""

    @property
    def n_samples(self) -> int:
        """Number of clustered observations."""
        return int(self.labels.size)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary including the per-iteration inertia trace."""
        return {
            "n_samples": self.n_samples,
            "k": self.k,
            "seed": self.seed,
            "n_init": self.n_init,
            "n_iter": self.n_iter,
            "inertia": self.inertia,
            "inertia_history": list(self.inertia_history),
            "centroids": _matrix_list(self.centroids),
            "labels": [int(label) for label in self.labels],
        }


# --------------------------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------------------------


def _require_positive_int(value: object, field: str) -> int:
    """Return ``value`` as a positive ``int`` or raise a typed validation failure."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValidationFailure(
            f"{field} must be a positive integer", {"field": field, "value": repr(value)}
        )
    return value


def _require_finite_float(value: object, field: str, *, minimum: float) -> float:
    """Return ``value`` as a finite ``float`` at or above ``minimum``, or raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(f"{field} must be a number", {"field": field, "value": repr(value)})
    number = float(value)
    if not np.isfinite(number) or number < minimum:
        raise ValidationFailure(
            f"{field} must be finite and >= {minimum}",
            {"field": field, "value": number, "minimum": minimum},
        )
    return number


def _require_positive_float(value: object, field: str) -> float:
    """Return ``value`` as a finite, strictly positive ``float``, or raise a typed failure."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(f"{field} must be a number", {"field": field, "value": repr(value)})
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValidationFailure(
            f"{field} must be finite and strictly positive",
            {"field": field, "value": number},
        )
    return number


def _row_signs(matrix: FloatMatrix) -> FloatVector:
    """Return per-row signs (+1/-1) making the largest-magnitude entry of each row positive."""
    indices = np.argmax(np.abs(matrix), axis=1)
    picked = np.take_along_axis(matrix, indices[:, None], axis=1)[:, 0]
    signs: FloatVector = np.where(picked < 0.0, -1.0, 1.0)
    return signs


def _column_signs(matrix: FloatMatrix) -> FloatVector:
    """Return per-column signs (+1/-1) making the largest-magnitude entry of a column positive."""
    indices = np.argmax(np.abs(matrix), axis=0)
    picked = np.take_along_axis(matrix, indices[None, :], axis=0)[0, :]
    signs: FloatVector = np.where(picked < 0.0, -1.0, 1.0)
    return signs


def _pca_from_matrix(matrix: FloatMatrix, n_components: int | None) -> PCAResult:
    """Run PCA on an already validated matrix (shared by :func:`pca` and :func:`svcca`)."""
    n_samples, n_features = matrix.shape
    mean: FloatVector = matrix.mean(axis=0)
    centered = matrix - mean
    # Scale before LAPACK: subnormal operands (|x| ~ 1e-300) underflow during the SVD and raise a
    # RuntimeWarning, while the spectrum is scale-equivariant. Dividing by the largest magnitude
    # leaves the singular vectors unchanged and makes the ratios identical.
    scale = float(np.max(np.abs(centered))) if centered.size else 0.0
    if scale == 0.0 or not np.isfinite(scale):
        raise ValidationFailure(
            "PCA is undefined for a matrix with zero total variance",
            {"field": "X", "n_samples": n_samples, "n_features": n_features},
        )
    scaled = centered / scale
    # Subnormal residuals relative to the dominant scale are numerically zero and make some LAPACK
    # drivers emit divide-by-zero RuntimeWarnings; flush them before the SVD.
    scaled[np.abs(scaled) < float(np.finfo(np.float64).tiny)] = 0.0
    _, singular_scaled, right = np.linalg.svd(scaled, full_matrices=False)
    singular = singular_scaled * scale
    available = int(singular.size)
    if n_components is None:
        kept = available
    else:
        kept = _require_positive_int(n_components, "n_components")
        maximum = min(n_samples, n_features)
        if kept > maximum:
            raise ValidationFailure(
                "n_components exceeds the numerical rank bound",
                {
                    "field": "n_components",
                    "value": kept,
                    "max_components": maximum,
                    "n_samples": n_samples,
                    "n_features": n_features,
                },
            )
    variance = singular**2 / float(n_samples - 1)
    total = float(variance.sum())
    if total <= 0.0:
        raise ValidationFailure(
            "PCA is undefined for a matrix with zero total variance",
            {"field": "X", "n_samples": n_samples, "n_features": n_features},
        )
    signs = _row_signs(right)
    components = right * signs[:, None]
    scores: FloatMatrix = centered @ components.T
    return PCAResult(
        mean=mean,
        components=components[:kept],
        singular_values=singular[:kept],
        explained_variance=variance[:kept],
        explained_variance_ratio=variance[:kept] / total,
        scores=scores[:, :kept],
    )


def _row_space_basis(matrix: FloatMatrix, max_components: int | None) -> FloatMatrix:
    """Return an orthonormal basis of the row space, truncated at the numerical rank.

    Trailing singular vectors of a rank-deficient matrix are an SVD-arbitrary completion of the
    basis, not a property of the data; including them would make principal angles depend on
    LAPACK's arbitrary choice. The numerical rank is therefore taken at
    ``max(shape) * eps * sigma_1``.
    """
    _, singular, right = np.linalg.svd(matrix, full_matrices=False)
    largest = float(singular[0]) if singular.size else 0.0
    if largest <= 0.0:
        raise ValidationFailure(
            "principal angles are undefined for an all-zero matrix",
            {"field": "matrix", "shape": list(matrix.shape)},
        )
    tolerance = largest * float(max(matrix.shape)) * float(np.finfo(np.float64).eps)
    rank = max(int(np.count_nonzero(singular > tolerance)), 1)
    if max_components is not None:
        rank = min(rank, max_components)
    basis: FloatMatrix = right[:rank].T
    return basis


def _double_center(gram: FloatMatrix) -> FloatMatrix:
    """Double-centre a Gram matrix: ``K - 1k.T/n - k1.T/n + 1K1.T/n**2``."""
    row_means: FloatVector = gram.mean(axis=1)
    column_means: FloatVector = gram.mean(axis=0)
    grand_mean = float(gram.mean())
    centered: FloatMatrix = gram - row_means[:, None] - column_means[None, :] + grand_mean
    return centered


def _squared_distances(matrix: FloatMatrix, reference: FloatMatrix) -> FloatMatrix:
    """Return the dense matrix of squared Euclidean distances between two row sets.

    Evaluated with the Gram expansion ``||x - y||**2 = ||x||**2 + ||y||**2 - 2 x.y`` and clipped at
    zero. The expansion is the right trade-off here: the kernel path needs a smooth monotone
    transform of the distance and the ``n x m`` result must fit in memory, while materializing an
    ``n x m x d`` difference tensor would cost ``4,608 * 4,608 * 64`` float64 values (10.9 GB) at
    the platform's capture size. The exact, non-cancelling form is used by
    :func:`john_connor.representations.algebra.pairwise_euclidean`, where distances themselves are
    reported.
    """
    matrix_norms: FloatVector = np.einsum("ij,ij->i", matrix, matrix)
    reference_norms: FloatVector = np.einsum("ij,ij->i", reference, reference)
    gram = matrix @ reference.T
    squared: FloatMatrix = matrix_norms[:, None] + reference_norms[None, :] - 2.0 * gram
    return np.maximum(squared, 0.0)


def _median_pooled_squared_distance(pooled: FloatMatrix) -> float:
    """Median of the off-diagonal squared distances of the pooled sample (RBF bandwidth heuristic).

    For pooled sizes above :data:`RBF_MEDIAN_MAX_POINTS` the heuristic uses an evenly spaced,
    deterministic row subsample of exactly that many points. The subsample is documented rather than
    silent: the median heuristic is already a scale heuristic, and bounding it keeps a 10k-sample
    comparison inside the CPU budget without changing the estimator family.
    """
    count = int(pooled.shape[0])
    sample = pooled
    if count > RBF_MEDIAN_MAX_POINTS:
        positions = np.linspace(0.0, float(count - 1), RBF_MEDIAN_MAX_POINTS)
        indices = np.unique(np.rint(positions).astype(np.int64))
        sample = pooled[indices]
    size = int(sample.shape[0])
    if size < MIN_SAMPLES:  # pragma: no cover - as_float_matrix guarantees two rows per side
        raise ValidationFailure(
            "RBF bandwidth heuristic requires at least two pooled points", {"pooled": count}
        )
    squared = _squared_distances(sample, sample)
    upper = np.triu_indices(size, k=1)
    median = float(np.median(squared[upper]))
    if median <= 0.0:
        raise ValidationFailure(
            "cannot estimate the RBF bandwidth: the pooled sample is degenerate "
            "(all rows coincide, so every pairwise squared distance is zero)",
            {"pooled": count, "median_squared_distance": median},
        )
    return median


def _rbf_kernel(matrix: FloatMatrix, gamma: float) -> FloatMatrix:
    """Return the Gaussian kernel ``exp(-gamma * ||x_i - x_j||**2)`` with a unit diagonal."""
    squared = _squared_distances(matrix, matrix)
    kernel: FloatMatrix = np.exp(-gamma * squared)
    return kernel


def _cka_from_centered_kernels(left: FloatMatrix, right: FloatMatrix) -> float:
    """Return the HSIC cosine ``<Kc, Lc>_F / (||Kc||_F ||Lc||_F)`` clipped to ``[0, 1]``.

    This is the *only* CKA normalization used here, and it is the normalization of protocol
    ``M-05``: for the linear kernel ``Kc = Xc Xc.T``, ``<Kc, Lc>_F`` equals ``||Yc.T Xc||_F**2`` and
    ``||Kc||_F`` equals ``||Xc.T Xc||_F`` (same non-zero singular values), so the two formulas are
    the same estimator. Cauchy-Schwarz bounds the ratio by 1 without any clamping; the clip only
    absorbs the last floating-point bit.
    """
    numerator = float(np.sum(left * right))
    left_norm = float(np.sqrt(np.sum(left * left)))
    right_norm = float(np.sqrt(np.sum(right * right)))
    if left_norm <= 0.0 or right_norm <= 0.0:
        raise ValidationFailure(
            "CKA is undefined when a centred kernel matrix is identically zero",
            {"left_norm": left_norm, "right_norm": right_norm},
        )
    return float(np.clip(numerator / (left_norm * right_norm), 0.0, 1.0))


def _whitening_matrix(covariance: FloatMatrix) -> FloatMatrix:
    """Return ``W`` with ``W.T @ C @ W = I`` via the symmetric eigendecomposition of ``C``.

    Eigenvalues are floored at ``WHITENING_FLOOR_RATIO`` times the largest one, which is what makes
    a rank-deficient (``n <= d``) block solvable without an explicit pseudo-inverse and without the
    instability of the generalized eigenvalue problem.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    largest = float(eigenvalues[-1]) if eigenvalues.size else 0.0
    if largest <= 0.0:  # pragma: no cover - the caller rejects zero-variance blocks first
        raise ValidationFailure(
            "CCA whitening requires a covariance with positive variance",
            {"largest_eigenvalue": largest},
        )
    floor = largest * _WHITENING_FLOOR_RATIO
    eigenvalues = np.maximum(eigenvalues, floor)
    scales = 1.0 / np.sqrt(eigenvalues)
    whitener: FloatMatrix = eigenvectors * scales[None, :]
    return whitener


def _cca_from_matrices(
    left: FloatMatrix,
    right: FloatMatrix,
    n_components: int | None,
    reg: float,
) -> CCAResult:
    """Run ridge CCA on already validated, equally tall matrices."""
    n_samples = int(left.shape[0])
    left_features = int(left.shape[1])
    right_features = int(right.shape[1])
    maximum = min(left_features, right_features)
    kept = maximum if n_components is None else _require_positive_int(n_components, "n_components")
    if kept > maximum:
        raise ValidationFailure(
            "n_components exceeds the canonical correlation count",
            {
                "field": "n_components",
                "value": kept,
                "max_components": maximum,
                "x_features": left_features,
                "y_features": right_features,
            },
        )
    left_centered = left - left.mean(axis=0)
    right_centered = right - right.mean(axis=0)
    left_energy = float(np.sum(left_centered * left_centered))
    right_energy = float(np.sum(right_centered * right_centered))
    if left_energy <= 0.0 or right_energy <= 0.0:
        raise ValidationFailure(
            "CCA is undefined when a feature block has zero variance",
            {"x_energy": left_energy, "y_energy": right_energy},
        )
    denominator = float(n_samples - 1)
    left_covariance = left_centered.T @ left_centered / denominator
    right_covariance = right_centered.T @ right_centered / denominator
    left_covariance = left_covariance + reg * np.eye(left_features)
    right_covariance = right_covariance + reg * np.eye(right_features)
    cross_covariance = left_centered.T @ right_centered / denominator
    left_whitener = _whitening_matrix(left_covariance)
    right_whitener = _whitening_matrix(right_covariance)
    whitened = left_whitener.T @ cross_covariance @ right_whitener
    left_vectors, singular, right_vectors_t = np.linalg.svd(whitened, full_matrices=False)
    weights_x: FloatMatrix = left_whitener @ left_vectors[:, :kept]
    weights_y: FloatMatrix = right_whitener @ right_vectors_t.T[:, :kept]
    signs = _column_signs(weights_x)
    weights_x = weights_x * signs[None, :]
    weights_y = weights_y * signs[None, :]
    return CCAResult(
        canonical_correlations=np.clip(singular[:kept], 0.0, 1.0),
        x_weights=weights_x,
        y_weights=weights_y,
        x_scores=left_centered @ weights_x,
        y_scores=right_centered @ weights_y,
        reg=reg,
        n_samples=n_samples,
    )


def _assign_clusters(matrix: FloatMatrix, centroids: FloatMatrix) -> tuple[IntVector, float]:
    """Assign each row to its nearest centroid, returning labels and inertia.

    Distances are computed one centroid at a time (``O(n d)`` memory instead of ``O(n k d)``) with a
    strict ``<`` comparison, so ties resolve to the lowest centroid index deterministically.
    """
    n_samples = int(matrix.shape[0])
    labels = np.zeros(n_samples, dtype=np.int64)
    best = np.full(n_samples, np.inf, dtype=np.float64)
    for index in range(int(centroids.shape[0])):
        differences = matrix - centroids[index]
        squared: FloatVector = np.einsum("ij,ij->i", differences, differences)
        closer = squared < best
        best[closer] = squared[closer]
        labels[closer] = index
    inertia = float(best.sum())
    return labels, inertia


def _update_centroids(
    matrix: FloatMatrix,
    labels: IntVector,
    previous: FloatMatrix,
) -> FloatMatrix:
    """Recompute centroids as cluster means, keeping the previous position for empty clusters.

    An empty cluster happens when every observation is strictly closer to another centroid, so the
    mean is undefined. Keeping the previous position preserves the cluster count without inventing
    a point or producing ``NaN``; the next assignment can reclaim the cluster if the boundary moves.
    """
    k = int(previous.shape[0])
    n_features = int(matrix.shape[1])
    centroids = np.empty((k, n_features), dtype=np.float64)
    for index in range(k):
        members = matrix[labels == index]
        if members.shape[0] > 0:
            centroids[index] = members.mean(axis=0)
        else:
            centroids[index] = previous[index]
    return centroids


def _kmeans_plus_plus(matrix: FloatMatrix, k: int, rng: np.random.Generator) -> FloatMatrix:
    """Draw ``k`` initial centroids with the k-means++ D**2 sampling scheme.

    The first centre is uniform over the rows; each subsequent centre is drawn from the rows with
    probability proportional to the squared distance to the nearest chosen centre. When every row
    already coincides with a chosen centre (duplicate points), the remaining centres are placed on
    the first not-yet-used rows in index order: the choice cannot change any distance, and it keeps
    the initialization deterministic instead of looping or dividing by zero.
    """
    n_samples, n_features = matrix.shape
    centroids = np.empty((k, n_features), dtype=np.float64)
    used: set[int] = set()
    first = int(rng.integers(0, n_samples))
    used.add(first)
    centroids[0] = matrix[first]
    initial_difference = matrix - centroids[0]
    closest: FloatVector = np.einsum("ij,ij->i", initial_difference, initial_difference)
    for index in range(1, k):
        total = float(closest.sum())
        if total > 0.0 and np.isfinite(total):
            cumulative = np.cumsum(closest / total)
            target = float(rng.random())
            selected = int(np.searchsorted(cumulative, target, side="right"))
            selected = min(selected, n_samples - 1)
        else:
            selected = min(
                (candidate for candidate in range(n_samples) if candidate not in used),
                default=min(used),
            )
        used.add(selected)
        centroids[index] = matrix[selected]
        differences = matrix - centroids[index]
        distances: FloatVector = np.einsum("ij,ij->i", differences, differences)
        closest = np.minimum(closest, distances)
    return centroids


def _canonical_order(centroids: FloatMatrix) -> IntVector:
    """Return a lexicographic centroid permutation (column 0 primary)."""
    n_features = int(centroids.shape[1])
    keys = tuple(centroids[:, index] for index in range(n_features - 1, -1, -1))
    order: IntVector = np.lexsort(keys).astype(np.int64)
    return order


# --------------------------------------------------------------------------------------------
# Estimators
# --------------------------------------------------------------------------------------------


def pca(X: ArrayLike, n_components: int | None = None) -> PCAResult:
    """Principal component analysis through the thin SVD of the column-centred matrix.

    Estimator: ``Xc = X - mean(X)`` then ``Xc = U diag(s) Vt``. The principal directions are the
    rows of ``Vt``; the scores are ``U diag(s)`` restricted to the retained components. Explained
    variance uses the unbiased sample-covariance normalization ``s**2 / (n - 1)`` and the ratio
    divides by the **total** variance of ``Xc`` (all numerical components), so the ratios of a full
    decomposition sum to exactly 1.

    Normalization: centring only. No scaling, whitening or sphering is applied; a feature measured
    in larger units therefore dominates, exactly as PCA intends.

    Assumptions:
        - ``X`` is a finite 2-D matrix with ``n >= 2`` and at least one positive-variance feature
          (a constant matrix has no principal directions and is rejected);
        - ``1 <= n_components <= min(n, d)`` - asking for more components than the matrix has
          numerical rank is a caller error, not a silent truncation;
        - the sign of each direction is canonicalised so its largest-magnitude loading is positive.

    Args:
        X: Data matrix of shape ``(n, d)``.
        n_components: Number of components to retain; defaults to ``min(n, d)``.

    Returns:
        A :class:`PCAResult` with directions, singular values, variances, ratios and scores.

    Raises:
        ValidationFailure: ``X`` is invalid, has zero total variance, or ``n_components`` is out of
            range.
        ResourceLimitError: ``X`` exceeds the element ceiling.
    """
    return _pca_from_matrix(as_float_matrix(X, name="X"), n_components)


def principal_angles(
    A: ArrayLike,
    B: ArrayLike,
    n_components: int | None = None,
) -> FloatVector:
    """Return the principal angles between the row spaces of ``A`` and ``B``.

    Estimator: each operand is factorized by SVD; the orthonormal basis of its row space is
    ``Vt.T`` truncated at the numerical rank. The singular values ``sigma_i`` of the product of the
    two bases satisfy ``cos(theta_i) = sigma_i``, so ``theta_i = arccos(sigma_i)`` lies in
    ``[0, pi/2]``. Angles are returned in ascending order (the largest ``sigma`` gives the smallest,
    most aligned angle).

    Normalization: none. The row-space basis depends only on direction, not on the row count or the
    row ordering - this is why ``principal_angles(X, X @ Q) == 0`` for any invertible ``Q``.

    Assumptions:
        - ``A`` and ``B`` have the same feature dimension and are finite 2-D matrices;
        - the shared feature space is meaningful (both matrices represent the *same* features);
        - rank-deficient operands are handled by truncating at the numerical rank
          (``max(shape) * eps * sigma_1``), so trailing SVD completions never fabricate an angle.

    Args:
        A: Matrix of shape ``(n_a, d)``.
        B: Matrix of shape ``(n_b, d)``.
        n_components: Optional cap on the number of angles per operand.

    Returns:
        Vector of ``k <= min(rank(A), rank(B), n_components)`` angles in ``[0, pi/2]``, ascending.

    Raises:
        ValidationFailure: An operand is invalid, the widths differ, an operand is all-zero, or
            ``n_components`` is out of range.
        ResourceLimitError: An operand exceeds the element ceiling.
    """
    left = as_float_matrix(A, name="A")
    right = as_float_matrix(B, name="B")
    if left.shape[1] != right.shape[1]:
        raise ValidationFailure(
            "principal angles require a common feature dimension",
            {"field": "A/B", "a_features": left.shape[1], "b_features": right.shape[1]},
        )
    if n_components is not None:
        cap = _require_positive_int(n_components, "n_components")
        maximum = min(*left.shape, *right.shape)
        if cap > maximum:
            raise ValidationFailure(
                "n_components exceeds the available subspace dimension",
                {"field": "n_components", "value": cap, "max_components": maximum},
            )
    left_basis = _row_space_basis(left, n_components)
    right_basis = _row_space_basis(right, n_components)
    cosine = np.linalg.svd(left_basis.T @ right_basis, compute_uv=False)
    angles = np.arccos(np.clip(cosine, -1.0, 1.0))
    clipped: FloatVector = np.clip(np.sort(angles), 0.0, np.pi / 2.0)
    return clipped


def linear_cka(X: ArrayLike, Y: ArrayLike) -> float:
    """Return the linear CKA (protocol metric ``M-05``) between two feature matrices.

    Estimator, verbatim from ``RESEARCH_PROTOCOL.md`` section 7::

        CKA = ||Yc.T @ Xc||_F**2 / (||Xc.T @ Xc||_F * ||Yc.T @ Yc||_F)

    where ``Xc``/``Yc`` are the feature-wise centred inputs. This is the feature-space form of the
    Hilbert-Schmidt independence criterion normalized by the self-similarities; it equals the
    centered-Gram form for a linear kernel, but is evaluated directly on features so no ``n x n``
    matrix is formed.

    Normalization: column centring only. Because numerator and denominator both scale with the
    feature magnitudes, the value is invariant to an isotropic rescaling of either operand and to
    an orthogonal rotation of either feature space - the two invariances CKA is used for here.

    Assumptions:
        - both operands have the same number of rows (paired observations) and finite values;
        - neither operand is constant: a zero-variance block makes the ratio ``0/0`` and is
          rejected rather than reported as ``0``.

    Args:
        X: Matrix of shape ``(n, p)``.
        Y: Matrix of shape ``(n, q)``.

    Returns:
        CKA in ``[0, 1]``; ``1.0`` when ``Y`` is an orthogonal transform of ``X``.

    Raises:
        ValidationFailure: Invalid operand, row-count mismatch, or a constant operand.
        ResourceLimitError: An operand exceeds the element ceiling.
    """
    left = as_float_matrix(X, name="X")
    right = as_float_matrix(Y, name="Y")
    _require_same_samples(left, right, estimator="linear CKA")
    left_centered = left - left.mean(axis=0)
    right_centered = right - right.mean(axis=0)
    _require_within_set_budget(left_centered, name="X")
    _require_within_set_budget(right_centered, name="Y")
    left_gram = left_centered.T @ left_centered
    right_gram = right_centered.T @ right_centered
    cross = left_centered.T @ right_centered
    numerator = float(np.sum(cross * cross))
    left_norm = float(np.sqrt(np.sum(left_gram * left_gram)))
    right_norm = float(np.sqrt(np.sum(right_gram * right_gram)))
    if left_norm <= 0.0 or right_norm <= 0.0:
        raise ValidationFailure(
            "linear CKA is undefined for a zero-variance operand",
            {"left_norm": left_norm, "right_norm": right_norm},
        )
    return float(np.clip(numerator / (left_norm * right_norm), 0.0, 1.0))


def _require_within_set_budget(matrix: FloatMatrix, *, name: str) -> None:
    """Bound the ``d x d`` within-set Gram matrix that ``M-05`` forms explicitly."""
    features = int(matrix.shape[1])
    if features * features > DEFAULT_MAX_ELEMENTS:
        raise ResourceLimitError(
            "within-set Gram matrix exceeds the element bound",
            {
                "field": name,
                "features": features,
                "elements": features * features,
                "max_elements": DEFAULT_MAX_ELEMENTS,
            },
        )


def _require_same_samples(left: FloatMatrix, right: FloatMatrix, *, estimator: str) -> None:
    """Reject operands whose row counts differ (paired-observation estimators)."""
    if left.shape[0] != right.shape[0]:
        raise ValidationFailure(
            f"{estimator} requires the same number of samples",
            {
                "estimator": estimator,
                "x_samples": int(left.shape[0]),
                "y_samples": int(right.shape[0]),
            },
        )


def rbf_cka(X: ArrayLike, Y: ArrayLike, gamma: float | None = None) -> float:
    """Return the RBF-kernel CKA (protocol metric ``M-06``) between two feature matrices.

    Estimator: ``M-06`` as the HSIC cosine between double-centred Gaussian kernels::

        RBF-CKA = <Kc, Lc>_F / (||Kc||_F ||Lc||_F),   K_ij = exp(-gamma * ||x_i - x_j||**2)

    This is the same estimator as ``M-05`` evaluated in kernel space: for the linear kernel the
    identical expression reduces to ``||Yc.T Xc||_F**2 / (||Xc.T Xc||_F ||Yc.T Yc||_F)``. Double
    centring removes the ``k(x,x)`` diagonal bias, so two independent samples do not appear
    correlated merely because every self-similarity is 1.

    Normalization: double centring of each kernel matrix plus the kernel bandwidth. When ``gamma``
    is ``None`` it is the median heuristic ``1 / median(pooled squared distances)`` computed on the
    pooled rows of both operands; above :data:`RBF_MEDIAN_MAX_POINTS` pooled points a deterministic
    evenly spaced subsample is used and stated in the result, never silently. The heuristic needs a
    shared feature space, so operands of different widths require an explicit ``gamma`` (kernel CKA
    itself is well defined across widths; only the pooled median is not).

    Assumptions:
        - equal row counts and finite values;
        - equal feature widths unless ``gamma`` is given explicitly;
        - the pooled sample is non-degenerate (all rows coinciding makes every distance zero, and a
          constant sample has no centred kernel to compare);
        - a fixed ``gamma`` is required for comparing CKA values across different sample sets,
          because the median heuristic is sample-dependent by construction.

    Args:
        X: Matrix of shape ``(n, p)``.
        Y: Matrix of shape ``(n, q)``.
        gamma: Explicit RBF bandwidth; ``None`` selects the median heuristic.

    Returns:
        RBF CKA in ``[0, 1]``.

    Raises:
        ValidationFailure: Invalid operand, row-count mismatch, non-positive ``gamma``, mismatched
            widths without ``gamma``, or a degenerate pooled sample.
        ResourceLimitError: An operand or the ``n x n`` kernel matrix exceeds its element bound.
    """
    left = as_float_matrix(X, name="X")
    right = as_float_matrix(Y, name="Y")
    _require_same_samples(left, right, estimator="RBF CKA")
    _require_kernel_budget(int(left.shape[0]))
    if gamma is None:
        if left.shape[1] != right.shape[1]:
            raise ValidationFailure(
                "the RBF median heuristic requires a shared feature space; pass gamma explicitly "
                "to compare operands of different widths",
                {"field": "X/Y", "x_features": left.shape[1], "y_features": right.shape[1]},
            )
        pooled = np.vstack((left, right))
        bandwidth = 1.0 / _median_pooled_squared_distance(pooled)
    else:
        bandwidth = _require_positive_float(gamma, "gamma")
    left_kernel = _double_center(_rbf_kernel(left, bandwidth))
    right_kernel = _double_center(_rbf_kernel(right, bandwidth))
    return _cka_from_centered_kernels(left_kernel, right_kernel)


def _require_kernel_budget(n_samples: int) -> None:
    """Reject an ``n x n`` kernel matrix above the quadratic ceiling before allocating it."""
    if n_samples * n_samples > RBF_KERNEL_MAX_ELEMENTS:
        raise ResourceLimitError(
            "RBF CKA is quadratic: the kernel matrix exceeds the element bound",
            {
                "n_samples": n_samples,
                "elements": n_samples * n_samples,
                "max_elements": RBF_KERNEL_MAX_ELEMENTS,
            },
        )


def cka(
    X: ArrayLike,
    Y: ArrayLike,
    *,
    kernel: CkaKernel = "linear",
    gamma: float | None = None,
) -> float:
    """Dispatch to :func:`linear_cka` or :func:`rbf_cka` by kernel name.

    Args:
        X: Matrix of shape ``(n, p)``.
        Y: Matrix of shape ``(n, q)``.
        kernel: ``"linear"`` (default, ``M-05``) or ``"rbf"`` (``M-06``).
        gamma: RBF bandwidth; only valid with ``kernel="rbf"`` and ``None`` for the heuristic.

    Returns:
        CKA in ``[0, 1]``.

    Raises:
        ValidationFailure: Unknown kernel, a ``gamma`` passed with the linear kernel, or any
            failure of the selected estimator.
    """
    if kernel == "linear":
        if gamma is not None:
            raise ValidationFailure(
                "gamma is only meaningful for the rbf kernel",
                {"field": "gamma", "kernel": kernel},
            )
        return linear_cka(X, Y)
    if kernel == "rbf":
        return rbf_cka(X, Y, gamma)
    raise ValidationFailure(
        "unknown CKA kernel",
        {"field": "kernel", "value": repr(kernel), "supported": list(CKA_KERNELS)},
    )


def _retained_dimension(
    ratios: FloatVector,
    threshold: float,
    max_components: int | None,
) -> int:
    """Return the smallest ``k`` whose cumulative ratio reaches ``threshold`` (at least one)."""
    cumulative = np.cumsum(ratios)
    index = int(np.searchsorted(cumulative + _VARIANCE_RETENTION_TOLERANCE, threshold, side="left"))
    retained = max(index + 1, 1)
    retained = min(retained, int(ratios.size))
    if max_components is not None:
        retained = min(retained, max_components)
    return retained


def svcca(
    X: ArrayLike,
    Y: ArrayLike,
    variance_retained: float = SVCCA_VARIANCE_RETAINED_DEFAULT,
    max_components: int | None = None,
) -> SVCCAResult:
    """Singular Vector CCA (protocol metric ``M-07``) with per-side variance truncation.

    Estimator (Raghu et al., as fixed by the protocol): each side is centred and factorized by SVD;
    the smallest number of principal directions whose cumulative explained-variance ratio reaches
    ``variance_retained`` is kept (at least one direction per side); CCA is then computed on the
    retained PCA scores. Because PCA scores are mutually uncorrelated, CCA on them is exactly CCA
    after whitening-equivalent denoising, which is the entire point of SVCCA: it removes directions
    that carry noise, not structure.

    Normalization: centring plus PCA truncation. ``similarity`` is the arithmetic mean of the
    canonical correlations, which is the number the protocol test asserts.

    Assumptions:
        - equal row counts and at least one positive-variance feature per side;
        - ``0 < variance_retained <= 1``; ``1.0`` keeps every numerical component;
        - the truncation is data-dependent, so SVCCA values are only comparable across equal
          ``variance_retained`` and comparable sample sizes.

    Args:
        X: Matrix of shape ``(n, d_x)``.
        Y: Matrix of shape ``(n, d_y)``.
        variance_retained: Cumulative variance ratio to keep per side (default 0.99).
        max_components: Optional cap on the retained dimensions per side.

    Returns:
        A :class:`SVCCAResult` with canonical correlations, retained dimensions and similarity.

    Raises:
        ValidationFailure: Invalid operands, unequal row counts, or a threshold outside ``(0, 1]``.
        ResourceLimitError: An operand exceeds the element ceiling.
    """
    threshold = _require_finite_float(variance_retained, "variance_retained", minimum=0.0)
    if not 0.0 < threshold <= 1.0:
        raise ValidationFailure(
            "variance_retained must lie in (0, 1]",
            {"field": "variance_retained", "value": threshold},
        )
    cap = (
        None if max_components is None else _require_positive_int(max_components, "max_components")
    )
    left = as_float_matrix(X, name="X")
    right = as_float_matrix(Y, name="Y")
    _require_same_samples(left, right, estimator="SVCCA")
    left_pca = _pca_from_matrix(left, None)
    right_pca = _pca_from_matrix(right, None)
    left_dim = _retained_dimension(left_pca.explained_variance_ratio, threshold, cap)
    right_dim = _retained_dimension(right_pca.explained_variance_ratio, threshold, cap)
    left_scores = left_pca.scores[:, :left_dim]
    right_scores = right_pca.scores[:, :right_dim]
    cca_result = _cca_from_matrices(left_scores, right_scores, None, 0.0)
    correlations = cca_result.canonical_correlations
    return SVCCAResult(
        canonical_correlations=correlations,
        similarity=float(np.mean(correlations)),
        x_dim=left_dim,
        y_dim=right_dim,
        x_variance_retained=float(np.sum(left_pca.explained_variance_ratio[:left_dim])),
        y_variance_retained=float(np.sum(right_pca.explained_variance_ratio[:right_dim])),
        x_basis=left_pca.components[:left_dim].T,
        y_basis=right_pca.components[:right_dim].T,
        x_scores=left_scores,
        y_scores=right_scores,
    )


def cca(
    X: ArrayLike,
    Y: ArrayLike,
    n_components: int | None = None,
    reg: float = CCA_REGULARIZATION_DEFAULT,
) -> CCAResult:
    """Ridge-regularized canonical correlation analysis via whitening plus SVD.

    Estimator: with ``Xc``/``Yc`` the centred operands and ``n`` the sample size::

        Cxx = Xc.T @ Xc / (n - 1) + reg I     Cyy = Yc.T @ Yc / (n - 1) + reg I
        Cxy = Xc.T @ Yc / (n - 1)
        A   = Wx.T @ Cxy @ Wy                 with Wx.T @ Cxx @ Wx = Wy.T @ Cyy @ Wy = I
        A   = U diag(s) Vt                    canonical correlations = s

    The canonical directions are ``wx = Wx U`` and ``wy = Wy V``. The whitening matrices come from
    the symmetric eigendecomposition of each covariance with the eigenvalues floored at ``1e-12``
    times the largest, which is numerically stable and avoids the generalized eigenvalue problem
    entirely (no indefinite pencil, no complex eigenvalues).

    Normalization: centring, then whitening on each side. Because the covariance is divided by
    ``n - 1``, canonical correlations do not depend on the sample size; they do depend on ``reg``,
    which shrinks them towards zero. ``reg = 0`` is admissible and gives the exact unregularized
    solution as long as both blocks are full rank.

    Assumptions:
        - equal row counts (paired observations), finite values, and non-zero variance on both
          sides;
        - ``1 <= n_components <= min(d_x, d_y)``; the default returns every canonical pair;
        - with ``n <= d`` the ridge term (or the eigenvalue floor) is what makes the system
          solvable; results are then regularization-dependent and must be reported with ``reg``.

    Args:
        X: Matrix of shape ``(n, d_x)``.
        Y: Matrix of shape ``(n, d_y)``.
        n_components: Number of canonical pairs to return; defaults to ``min(d_x, d_y)``.
        reg: Non-negative ridge added to both within-set covariances.

    Returns:
        A :class:`CCAResult` with descending correlations, weights and variates.

    Raises:
        ValidationFailure: Invalid operands, unequal row counts, zero-variance block, negative or
            non-finite ``reg``, or ``n_components`` out of range.
        ResourceLimitError: An operand exceeds the element ceiling.
    """
    ridge = _require_finite_float(reg, "reg", minimum=0.0)
    left = as_float_matrix(X, name="X")
    right = as_float_matrix(Y, name="Y")
    _require_same_samples(left, right, estimator="CCA")
    return _cca_from_matrices(left, right, n_components, ridge)


def procrustes(
    X: ArrayLike,
    Y: ArrayLike,
    allow_reflection: bool = False,
) -> ProcrustesResult:
    """Orthogonal Procrustes alignment of ``X`` onto ``Y`` with an explicit reflection policy.

    Estimator: with ``Xc``/``Yc`` the column-centred operands, the orthogonal ``R`` minimizing
    ``||Xc R - Yc||_F`` is ``R = U Vt`` from the SVD of the cross-covariance ``M = Xc.T @ Yc = U S
    Vt``. A non-negative scale ``s = <Yc, Xc R> / ||Xc||_F**2`` and the offset ``mean(Y)`` complete
    the similarity map, which minimizes the same Frobenius objective over ``(R, s, offset)``.

    Reflection policy (deterministic, documented): ``det(U Vt)`` is examined. If it is negative the
    unconstrained optimum is an *improper* orthogonal map.
        - ``allow_reflection=True``: the improper map is returned, ``reflected`` is ``True`` and
          ``det(R) = -1``.
        - ``allow_reflection=False`` (default): the last left singular vector is negated, which
          yields the closest proper rotation (``det(R) = +1``) and the minimum residual over
          ``SO(d)``. ``reflected`` is then ``False``.
    A negative least-squares scale can only appear in the forbidden-reflection case (where the
    unconstrained optimum wants an anti-alignment); it is clamped to ``0`` so a reflection is never
    smuggled in through the scale factor. The residual then equals ``||Yc||_F``.

    Normalization: centring. ``rotation`` acts on centred data, which is why ``Y = X @ Q`` for an
    orthogonal ``Q`` is recovered exactly even when ``mean(X) != 0``.

    Assumptions:
        - ``X`` and ``Y`` have identical shape ``(n, d)`` (rectangular non-isometric alignment is
          the adapters' concern, not this estimator's);
        - ``X`` is not constant (its energy is the denominator of the scale);
        - in odd dimensions ``-I`` has ``det = -1`` and is therefore reachable only with
          ``allow_reflection=True``; in even dimensions ``-I`` is a proper rotation.

    Args:
        X: Source matrix of shape ``(n, d)``.
        Y: Target matrix of shape ``(n, d)``.
        allow_reflection: Whether improper orthogonal maps (``det = -1``) are admissible.

    Returns:
        A :class:`ProcrustesResult` with rotation, scale, translation, residual and reflection flag.

    Raises:
        ValidationFailure: Shape mismatch, invalid operand, constant ``X``, or a non-boolean
            ``allow_reflection``.
        ResourceLimitError: An operand exceeds the element ceiling.
    """
    if not isinstance(allow_reflection, bool):
        raise ValidationFailure(
            "allow_reflection must be a boolean",
            {"field": "allow_reflection", "value": repr(allow_reflection)},
        )
    left = as_float_matrix(X, name="X")
    right = as_float_matrix(Y, name="Y")
    if left.shape != right.shape:
        raise ValidationFailure(
            "procrustes alignment requires identical shapes",
            {"field": "X/Y", "x_shape": list(left.shape), "y_shape": list(right.shape)},
        )
    source_mean: FloatVector = left.mean(axis=0)
    target_mean: FloatVector = right.mean(axis=0)
    source = left - source_mean
    target = right - target_mean
    energy = float(np.sum(source * source))
    if energy <= 0.0:
        raise ValidationFailure(
            "procrustes is undefined for a constant source matrix",
            {"field": "X", "energy": energy},
        )
    left_vectors, singular, right_vectors_t = np.linalg.svd(source.T @ target)
    rotation: FloatMatrix = left_vectors @ right_vectors_t
    if float(np.linalg.det(rotation)) < 0.0 and not allow_reflection:
        left_vectors = left_vectors.copy()
        left_vectors[:, -1] = -left_vectors[:, -1]
        rotation = left_vectors @ right_vectors_t
    raw_scale = float(np.sum(target * (source @ rotation))) / energy
    scale = max(raw_scale, 0.0)
    residual = float(np.linalg.norm(scale * (source @ rotation) - target))
    return ProcrustesResult(
        rotation=rotation,
        scale=scale,
        source_mean=source_mean,
        translation=target_mean,
        residual=residual,
        reflected=bool(float(np.linalg.det(rotation)) < 0.0),
        singular_values=singular,
        n_samples=int(left.shape[0]),
    )


def kmeans(
    X: ArrayLike,
    k: int,
    *,
    seed: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-8,
) -> KMeansResult:
    """Fit k-means with native k-means++ seeding and Lloyd iterations.

    Estimator: minimize the inertia ``sum_i ||x_i - c_{label(i)}||**2`` by alternating exact
    assignment (nearest centroid, Euclidean) with exact update (cluster mean). ``n_init``
    independent restarts are performed and the lowest-inertia solution is kept (ties keep the
    earliest restart, so the result is deterministic).

    Seeding: k-means++ with ``np.random.default_rng(seed)``. The first centre is uniform over rows;
    each next centre is drawn with probability proportional to the squared distance to the nearest
    chosen centre, using a single generator drawn in a fixed order. Duplicate-point degeneracy is
    resolved by an index-ordered fallback rather than by looping.

    Normalization: none. k-means minimizes squared Euclidean distance in the input units, so
    features on different scales dominate; standardizing before the call is a modelling decision and
    is not applied silently here.

    Determinism and monotonicity: for a fixed ``seed`` two calls return identical labels, centroids,
    inertia and iteration count. Each recorded iteration is strictly better than the previous one
    (the trace stops at the first non-improvement, including a floating-point plateau), so
    ``inertia_history`` is non-increasing by construction. Centroids are finally sorted
    lexicographically and labels remapped, which makes the label numbering canonical.

    Assumptions:
        - ``X`` is a finite 2-D matrix with ``n >= 2`` rows; ``1 <= k <= n``;
        - ``n_init >= 1``, ``max_iter >= 1``, ``tol >= 0`` (the restart stops once no centroid moves
          more than ``tol`` in squared Euclidean distance);
        - empty clusters keep their previous centroid and are re-seeded by the next assignment, so
          the number of clusters is preserved without producing ``NaN``.

    Args:
        X: Data matrix of shape ``(n, d)``.
        k: Number of clusters, in ``[1, n]``.
        seed: Non-negative integer seed for the k-means++ initialization.
        n_init: Number of independent restarts.
        max_iter: Maximum Lloyd iterations per restart.
        tol: Squared centroid-displacement threshold at which a restart stops (``0`` disables it).

    Returns:
        A :class:`KMeansResult` with canonical labels, centroids, inertia and the iteration trace.

    Raises:
        ValidationFailure: Invalid matrix or hyperparameters, or ``k`` outside ``[1, n]``.
        ResourceLimitError: ``X`` exceeds the element ceiling.
    """
    matrix = as_float_matrix(X, name="X")
    n_samples, n_features = matrix.shape
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValidationFailure("k must be an integer", {"field": "k", "value": repr(k)})
    if k < 1 or k > n_samples:
        raise ValidationFailure(
            "k must lie in [1, n_samples]",
            {"field": "k", "value": k, "n_samples": n_samples},
        )
    restarts = _require_positive_int(n_init, "n_init")
    iterations = _require_positive_int(max_iter, "max_iter")
    threshold = _require_finite_float(tol, "tol", minimum=0.0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValidationFailure(
            "seed must be a non-negative integer", {"field": "seed", "value": repr(seed)}
        )
    _require_assignment_budget(n_samples, n_features, k)
    rng = np.random.default_rng(seed)
    best: KMeansResult | None = None
    for _ in range(restarts):
        candidate = _fit_once(
            matrix,
            k,
            rng,
            max_iter=iterations,
            tol=threshold,
            seed=seed,
            n_init=restarts,
        )
        if best is None or candidate.inertia < best.inertia:
            best = candidate
    assert best is not None  # restarts >= 1 guarantees at least one fit
    return best


def _require_assignment_budget(n_samples: int, n_features: int, k: int) -> None:
    """Bound the per-iteration assignment working set (``n * d`` doubles) explicitly."""
    elements = n_samples * n_features
    if elements > DEFAULT_MAX_ELEMENTS:  # pragma: no cover - as_float_matrix already enforces this
        raise ResourceLimitError(
            "k-means assignment working set exceeds the element bound",
            {"elements": elements, "max_elements": DEFAULT_MAX_ELEMENTS},
        )
    if k > n_samples:  # pragma: no cover - validated by the caller
        raise ValidationFailure(
            "k cannot exceed the number of samples", {"k": k, "n_samples": n_samples}
        )


def _fit_once(
    matrix: FloatMatrix,
    k: int,
    rng: np.random.Generator,
    *,
    max_iter: int,
    tol: float,
    seed: int,
    n_init: int,
) -> KMeansResult:
    """Run one k-means++/Lloyd restart with a monotone inertia trace."""
    centroids = _kmeans_plus_plus(matrix, k, rng)
    history: list[float] = []
    previous_inertia = float("inf")
    for _ in range(max_iter):
        current_labels, current_inertia = _assign_clusters(matrix, centroids)
        if history and current_inertia > previous_inertia:
            break
        history.append(current_inertia)
        previous_inertia = current_inertia
        updated = _update_centroids(matrix, current_labels, centroids)
        shift = float(np.max(np.sum((updated - centroids) ** 2, axis=1)))
        centroids = updated
        if shift <= tol:
            break
    labels, inertia = _assign_clusters(matrix, centroids)
    order = _canonical_order(centroids)
    inverse = np.empty(k, dtype=np.int64)
    inverse[order] = np.arange(k, dtype=np.int64)
    canonical_labels: IntVector = inverse[labels]
    canonical_centroids: FloatMatrix = centroids[order]
    return KMeansResult(
        labels=canonical_labels,
        centroids=canonical_centroids,
        inertia=inertia,
        inertia_history=tuple(history),
        n_iter=len(history),
        n_init=n_init,
        seed=seed,
        k=k,
    )
