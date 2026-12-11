"""Native float64 linear-algebra primitives for latent-representation analysis.

Every function here is a pure function over NumPy arrays: no I/O, no global state, no hidden
allocation outside the returned array. This module is the *validation boundary* for the research
mathematics kernel - the estimators in :mod:`john_connor.representations.metrics` only ever consume
matrices built by :func:`as_float_matrix` / :func:`as_float_vector`, so shape, finiteness and size
bounds are enforced exactly once, at the edge.

Numeric contract
----------------
- **Accumulator dtype:** every array is promoted to ``float64`` on the way in, even when the caller
  passes ``float32`` captures. Intermediate reductions therefore carry ~1e-16 relative error per
  operation instead of ~1e-7, which is what makes the analytic reference assertions in
  ``tests/unit/test_math_*.py`` meaningful at ``1e-8``.
- **No implicit resizing:** a 1-D array is rejected by :func:`as_float_matrix` rather than silently
  promoted to a row. A caller that means "one sample" must say ``X[None, :]``.
- **Bounded work:** every routine that forms an ``n x m`` intermediate (a Gram matrix, a pairwise
  distance block, a cosine matrix) first checks the element count against ``max_elements`` and
  raises :class:`john_connor.core.errors.ResourceLimitError` *before* allocating. The default
  16,777,216 elements is the 64 MiB float32 capture ceiling restated for float64 work
  (``SPEC.md`` section 6.5, ``representations.entity.MAX_TENSOR_ELEMENTS``).

Zero vectors
------------
Cosine similarity and L2 normalisation are undefined at the origin. The policy is explicit and
uniform: :func:`cosine_similarity` and :func:`cosine_similarity_matrix` **reject** a zero vector,
while :func:`l2_normalize` leaves an all-zero row untouched (normalising it cannot change it). A
caller that wants a direction-only view and tolerates zeros must use :func:`l2_normalize`; a caller
that needs a comparable similarity must handle the rejection.
"""

# ``X``/``Y``/``A``/``B`` are the notation fixed by ``RESEARCH_PROTOCOL.md`` section 7 (M-05..M-09);
# renaming the operands to satisfy N803 would break the traceability of every formula to its spec.
# ruff: noqa: N803

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from john_connor.core.errors import ResourceLimitError, ValidationFailure

__all__ = [
    "DEFAULT_MAX_ELEMENTS",
    "MATRIX_DIMENSIONS",
    "MIN_SAMPLES",
    "WORKING_SET_ELEMENTS",
    "ZERO_NORM_EPS",
    "FloatMatrix",
    "FloatVector",
    "as_float_matrix",
    "as_float_vector",
    "center",
    "cosine_similarity",
    "cosine_similarity_matrix",
    "euclidean_distance",
    "gram_matrix",
    "l2_normalize",
    "pairwise_euclidean",
    "row_norms",
]

type FloatVector = NDArray[np.float64]
"""A one-dimensional ``float64`` array (a single observation)."""

type FloatMatrix = NDArray[np.float64]
"""A two-dimensional ``float64`` array with observations in rows and features in columns."""

DEFAULT_MAX_ELEMENTS: Final[int] = 16_777_216
"""Default element ceiling for any input matrix or ``n x m`` intermediate (64 MiB of float32)."""

MIN_SAMPLES: Final[int] = 2
"""Minimum number of rows: every estimator here needs at least two observations to be defined."""

MATRIX_DIMENSIONS: Final[int] = 2
"""The only accepted rank for a matrix operand."""

WORKING_SET_ELEMENTS: Final[int] = 4_194_304
"""Element ceiling for an internal temporary (32 MiB of float64), used to size row blocks."""

ZERO_NORM_EPS: Final[float] = 1e-12
"""Below this L2 norm a vector is treated as the origin, where cosine similarity is undefined."""


def _to_float64(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert ``value`` to an owned ``float64`` array, or fail with a typed validation error.

    Complex input is rejected explicitly instead of being cast with a ``ComplexWarning``: silently
    discarding the imaginary part would corrupt a scientific input without a trace.
    """
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} cannot be converted to a float64 array",
            {"field": name, "error": type(exc).__name__},
        ) from exc
    if np.iscomplexobj(raw):
        raise ValidationFailure(
            f"{name} must be real-valued",
            {"field": name, "dtype": str(raw.dtype)},
        )
    try:
        array = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} cannot be converted to a float64 array",
            {"field": name, "error": type(exc).__name__},
        ) from exc
    if array.dtype != np.float64:  # pragma: no cover - defensive: np.array honours dtype
        raise ValidationFailure(
            f"{name} did not convert to float64",
            {"field": name, "dtype": str(array.dtype)},
        )
    return array


def _check_element_budget(elements: int, *, name: str, max_elements: int) -> None:
    """Reject a declared element count above ``max_elements`` before any allocation."""
    if elements > max_elements:
        raise ResourceLimitError(
            f"{name} exceeds the configured element bound",
            {"field": name, "elements": elements, "max_elements": max_elements},
        )


def _validate_max_elements(max_elements: int) -> None:
    """Reject a non-positive or non-integer element budget."""
    if isinstance(max_elements, bool) or not isinstance(max_elements, int) or max_elements <= 0:
        raise ValidationFailure(
            "max_elements must be a positive integer",
            {"field": "max_elements", "value": repr(max_elements)},
        )


def as_float_matrix(
    value: ArrayLike,
    *,
    name: str = "X",
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> FloatMatrix:
    """Validate ``value`` as a finite, non-empty 2-D matrix and return an owned ``float64`` copy.

    This is the single entry gate of the mathematics kernel. The returned array is always a fresh
    contiguous ``float64`` allocation: a caller cannot alias, mutate or downcast the analysis input
    after validation, and no later routine has to re-check dtype or finiteness.

    Estimator / normalization: none (identity conversion with dtype promotion).

    Assumptions enforced here:

    - exactly two dimensions (``n`` observations x ``d`` features), ``n >= MIN_SAMPLES``,
      ``d >= 1``;
    - every element finite (``NaN``/``+-Inf`` are rejected, never propagated into an estimator);
    - ``n * d <= max_elements`` so no caller can trigger an unbounded allocation.

    Args:
        value: Array-like input (list, nested list, or NumPy array of any real dtype).
        name: Operand label used in error details (defaults to ``"X"``).
        max_elements: Element ceiling for this operand.

    Returns:
        A new ``float64`` array of shape ``(n, d)``.

    Raises:
        ValidationFailure: Not convertible to ``float64``, complex-valued, not 2-D, fewer than two
            rows, zero columns, or containing a non-finite value.
        ResourceLimitError: ``n * d`` exceeds ``max_elements``.
    """
    _validate_max_elements(max_elements)
    matrix = _to_float64(value, name)
    if matrix.ndim != MATRIX_DIMENSIONS:
        raise ValidationFailure(
            f"{name} must be a two-dimensional matrix",
            {"field": name, "ndim": matrix.ndim, "shape": list(matrix.shape)},
        )
    rows, columns = matrix.shape
    if rows < MIN_SAMPLES:
        raise ValidationFailure(
            f"{name} must have at least {MIN_SAMPLES} rows",
            {"field": name, "rows": rows, "min_rows": MIN_SAMPLES},
        )
    if columns < 1:
        raise ValidationFailure(
            f"{name} must have at least one column",
            {"field": name, "columns": columns},
        )
    _check_element_budget(matrix.size, name=name, max_elements=max_elements)
    if not bool(np.isfinite(matrix).all()):
        raise ValidationFailure(
            f"{name} contains non-finite values",
            {"field": name, "shape": list(matrix.shape)},
        )
    return matrix


def as_float_vector(
    value: ArrayLike,
    *,
    name: str = "a",
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> FloatVector:
    """Validate ``value`` as a finite, non-empty 1-D vector and return an owned ``float64`` copy.

    Estimator / normalization: none (identity conversion with dtype promotion).

    Assumptions enforced here: exactly one dimension, at least one element, every element finite,
    and ``len <= max_elements``.

    Args:
        value: Array-like input of a real dtype.
        name: Operand label used in error details (defaults to ``"a"``).
        max_elements: Element ceiling for this operand.

    Returns:
        A new ``float64`` vector.

    Raises:
        ValidationFailure: Not convertible to ``float64``, complex-valued, not 1-D, empty, or
            non-finite.
        ResourceLimitError: ``len`` exceeds ``max_elements``.
    """
    _validate_max_elements(max_elements)
    vector = _to_float64(value, name)
    if vector.ndim != 1:
        raise ValidationFailure(
            f"{name} must be a one-dimensional vector",
            {"field": name, "ndim": vector.ndim, "shape": list(vector.shape)},
        )
    if vector.size < 1:
        raise ValidationFailure(f"{name} must not be empty", {"field": name})
    _check_element_budget(vector.size, name=name, max_elements=max_elements)
    if not bool(np.isfinite(vector).all()):
        raise ValidationFailure(f"{name} contains non-finite values", {"field": name})
    return vector


def _column_means(matrix: FloatMatrix) -> FloatVector:
    """Column means of an already validated matrix (no revalidation, no copy of the input)."""
    means: FloatVector = matrix.mean(axis=0)
    return means


def _centered(matrix: FloatMatrix) -> FloatMatrix:
    """Centre an already validated matrix feature-wise without revalidation."""
    return matrix - _column_means(matrix)


def row_norms(X: ArrayLike) -> FloatVector:
    """Return the Euclidean (L2) norm of every row of ``X``.

    Estimator: ``||x_i||_2 = sqrt(sum_j x_ij**2)``, evaluated in ``float64`` with a single
    ``einsum`` row reduction (no temporary ``n x d`` square). No normalization or centering is
    applied.

    Args:
        X: Matrix of shape ``(n, d)``.

    Returns:
        Vector of ``n`` non-negative norms.

    Raises:
        ValidationFailure: ``X`` is not a finite 2-D matrix.
        ResourceLimitError: ``X`` exceeds the default element ceiling.
    """
    matrix = as_float_matrix(X, name="X")
    norms: FloatVector = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
    return norms


def center(X: ArrayLike) -> FloatMatrix:
    """Return ``X`` with each feature centred on its sample mean.

    Estimator: arithmetic mean per column, subtracted feature-wise (``x_ij - mean_i x_ij``). The
    mean is the ordinary sample mean (divisor ``n``); no scaling, weighting or winsorising is
    applied, so the result has exactly zero column means up to floating-point rounding.

    Assumptions: the sample mean is the intended centre (the pipeline in
    ``RESEARCH_PROTOCOL.md`` section 13 step 3 centres train and test with **train** statistics;
    that discipline is the caller's responsibility - this function only computes the centre it is
    given).

    Args:
        X: Matrix of shape ``(n, d)``.

    Returns:
        Centred matrix of shape ``(n, d)`` as a new ``float64`` array.

    Raises:
        ValidationFailure: ``X`` is not a finite 2-D matrix with at least two rows.
        ResourceLimitError: ``X`` exceeds the default element ceiling.
    """
    return _centered(as_float_matrix(X, name="X"))


def l2_normalize(X: ArrayLike, eps: float = ZERO_NORM_EPS) -> FloatMatrix:
    """Scale every row of ``X`` to unit L2 norm, leaving rows shorter than ``eps`` untouched.

    Estimator: ``x_i / ||x_i||_2`` with ``||x_i||_2 = sqrt(sum_j x_ij**2)``. This is the standard
    projection onto the unit sphere and it removes only the magnitude, never the direction.

    Assumptions:
        - ``eps`` bounds the division: a row whose norm is ``<= eps`` is *already* numerically
          indistinguishable from the origin, so it is returned unchanged (all zeros, or eps-scale
          noise) instead of being amplified by 1/eps. A zero row therefore has zero norm, not unit
          norm; callers that need directions must reject zeros themselves.

    Args:
        X: Matrix of shape ``(n, d)``.
        eps: Non-negative, finite norm threshold below which a row is not rescaled.

    Returns:
        Row-normalized matrix of shape ``(n, d)``.

    Raises:
        ValidationFailure: ``X`` is invalid, or ``eps`` is negative/non-finite.
        ResourceLimitError: ``X`` exceeds the default element ceiling.
    """
    if not np.isfinite(eps) or eps < 0.0:
        raise ValidationFailure(
            "eps must be a finite, non-negative number", {"field": "eps", "value": float(eps)}
        )
    matrix = as_float_matrix(X, name="X")
    norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
    scales = np.ones_like(norms)
    nonzero = norms > eps
    scales[nonzero] = 1.0 / norms[nonzero]
    normalized: FloatMatrix = matrix * scales[:, None]
    return normalized


def cosine_similarity(a: ArrayLike, b: ArrayLike) -> float:
    """Return the cosine similarity of two vectors, clipped to ``[-1, 1]``.

    Estimator: ``(a . b) / (||a||_2 ||b||_2)`` in ``float64``, then clipped to ``[-1, 1]`` to absorb
    floating-point overshoot (the exact value is analytic in ``[-1, 1]``).

    Assumptions: both vectors live in the same feature space and neither is the origin; cosine
    similarity is undefined for a zero vector and is rejected rather than reported as ``0.0``,
    because "no signal" and "orthogonal" are different scientific statements.

    Args:
        a: First vector.
        b: Second vector of the same length.

    Returns:
        Cosine similarity in ``[-1, 1]``.

    Raises:
        ValidationFailure: A vector is not finite 1-D, the lengths differ, or a vector is (within
            ``ZERO_NORM_EPS``) the origin.
    """
    left = as_float_vector(a, name="a")
    right = as_float_vector(b, name="b")
    if left.shape != right.shape:
        raise ValidationFailure(
            "cosine similarity requires vectors of identical length",
            {"field": "a/b", "a_length": int(left.size), "b_length": int(right.size)},
        )
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= ZERO_NORM_EPS or right_norm <= ZERO_NORM_EPS:
        raise ValidationFailure(
            "cosine similarity is undefined for a zero vector",
            {
                "a_norm": left_norm,
                "b_norm": right_norm,
                "zero_norm_eps": ZERO_NORM_EPS,
            },
        )
    value = float(np.dot(left, right)) / (left_norm * right_norm)
    return float(np.clip(value, -1.0, 1.0))


def cosine_similarity_matrix(
    X: ArrayLike,
    Y: ArrayLike,
    *,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> FloatMatrix:
    """Return the dense cosine-similarity matrix between the rows of ``X`` and the rows of ``Y``.

    Estimator: ``S_ij = (x_i . y_j) / (||x_i||_2 ||y_j||_2)``, computed as a single matrix product
    divided by the outer product of row norms, then clipped to ``[-1, 1]``. Equivalent to the
    retrieval-score matrix used by ``M-01``/``M-04`` before ranking.

    Assumptions: both matrices share the feature dimension; no row is the origin (a zero row would
    make its entire similarity row meaningless, so the matrix is rejected instead).

    Args:
        X: Query matrix of shape ``(n, d)``.
        Y: Reference matrix of shape ``(m, d)``.
        max_elements: Ceiling on ``n * m``, checked before the product is formed.

    Returns:
        Matrix of shape ``(n, m)`` with entries in ``[-1, 1]``.

    Raises:
        ValidationFailure: Either operand is invalid, the widths differ, or a row is the origin.
        ResourceLimitError: ``n * m`` exceeds ``max_elements``.
    """
    left = as_float_matrix(X, name="X")
    right = as_float_matrix(Y, name="Y")
    if left.shape[1] != right.shape[1]:
        raise ValidationFailure(
            "cosine similarity requires matrices with the same feature dimension",
            {"field": "X/Y", "x_features": left.shape[1], "y_features": right.shape[1]},
        )
    _check_element_budget(
        left.shape[0] * right.shape[0], name="n_X * n_Y", max_elements=max_elements
    )
    left_norms = np.sqrt(np.einsum("ij,ij->i", left, left))
    right_norms = np.sqrt(np.einsum("ij,ij->i", right, right))
    for label, norms in (("X", left_norms), ("Y", right_norms)):
        offenders = np.flatnonzero(norms <= ZERO_NORM_EPS)
        if offenders.size:
            raise ValidationFailure(
                f"cosine similarity is undefined for a zero row in {label}",
                {
                    "field": label,
                    "row": int(offenders[0]),
                    "zero_rows": int(offenders.size),
                    "zero_norm_eps": ZERO_NORM_EPS,
                },
            )
    similarity: FloatMatrix = (left @ right.T) / np.outer(left_norms, right_norms)
    return np.clip(similarity, -1.0, 1.0)


def euclidean_distance(a: ArrayLike, b: ArrayLike) -> float:
    """Return the Euclidean distance between two vectors.

    Estimator: ``||a - b||_2`` evaluated directly on the difference (not through a Gram expansion),
    so the result stays accurate for nearly identical vectors where the expansion would cancel.

    Assumptions: both vectors live in the same feature space.

    Args:
        a: First vector.
        b: Second vector of the same length.

    Returns:
        Non-negative distance.

    Raises:
        ValidationFailure: A vector is not finite 1-D or the lengths differ.
    """
    left = as_float_vector(a, name="a")
    right = as_float_vector(b, name="b")
    if left.shape != right.shape:
        raise ValidationFailure(
            "euclidean distance requires vectors of identical length",
            {"field": "a/b", "a_length": int(left.size), "b_length": int(right.size)},
        )
    return float(np.linalg.norm(left - right))


def pairwise_euclidean(
    X: ArrayLike,
    Y: ArrayLike,
    *,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> FloatMatrix:
    """Return the dense pairwise Euclidean distance matrix between the rows of ``X`` and ``Y``.

    Estimator: ``D_ij = ||x_i - y_j||_2`` computed from explicit difference blocks and
    ``sqrt(sum_k (dx)**2)`` per pair. The direct form is used instead of the
    ``||x||^2 + ||y||^2 - 2 x.y`` expansion because the expansion cancels catastrophically for
    nearby points and can even produce small negative squared distances.

    Assumptions: both matrices share the feature dimension. Memory: query rows are processed in
    blocks so the ``block x m x d`` temporary never exceeds
    :data:`WORKING_SET_ELEMENTS`; the returned ``n x m`` matrix is bounded by ``max_elements``.

    Args:
        X: Query matrix of shape ``(n, d)``.
        Y: Reference matrix of shape ``(m, d)``.
        max_elements: Ceiling on ``n * m``, checked before the result is allocated.

    Returns:
        Matrix of shape ``(n, m)`` with non-negative distances.

    Raises:
        ValidationFailure: Either operand is invalid or the widths differ.
        ResourceLimitError: ``n * m`` exceeds ``max_elements``.
    """
    left = as_float_matrix(X, name="X")
    right = as_float_matrix(Y, name="Y")
    if left.shape[1] != right.shape[1]:
        raise ValidationFailure(
            "pairwise euclidean distance requires the same feature dimension",
            {"field": "X/Y", "x_features": left.shape[1], "y_features": right.shape[1]},
        )
    _check_element_budget(
        left.shape[0] * right.shape[0], name="n_X * n_Y", max_elements=max_elements
    )
    block = _block_rows(
        reference_rows=int(right.shape[0]),
        features=int(left.shape[1]),
    )
    blocks: list[FloatMatrix] = []
    for start in range(0, int(left.shape[0]), block):
        window = left[start : start + block]
        differences = window[:, None, :] - right[None, :, :]
        squared: FloatMatrix = np.einsum("ijk,ijk->ij", differences, differences)
        blocks.append(np.sqrt(squared))
    distances: FloatMatrix = np.concatenate(blocks, axis=0)
    return distances


def _block_rows(*, reference_rows: int, features: int) -> int:
    """Return a query-row block size whose ``block x m x d`` temporary fits the working set."""
    per_row = max(reference_rows * features, 1)
    return max(1, WORKING_SET_ELEMENTS // per_row)


def gram_matrix(
    X: ArrayLike,
    Y: ArrayLike | None = None,
    *,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> FloatMatrix:
    """Return the linear (inner-product) Gram matrix ``X @ Y.T``, or ``X @ X.T`` when ``Y`` is None.

    Estimator: the linear kernel ``k(x_i, y_j) = x_i . y_j`` with no centering and no scaling. This
    is the primitive that CKA (``M-05``) and SVCCA build on; centering is a separate, explicit step
    (:func:`center`) so a Gram matrix is never silently centred twice.

    Assumptions: ``X`` and ``Y`` share the feature dimension. Sample counts may differ (cross-Gram
    is allowed); the ceiling applies to the ``n_X * n_Y`` result.

    Args:
        X: Left matrix of shape ``(n, d)``.
        Y: Right matrix of shape ``(m, d)``; defaults to ``X``.
        max_elements: Ceiling on ``n * m``.

    Returns:
        Matrix of shape ``(n, m)``.

    Raises:
        ValidationFailure: An operand is invalid or the widths differ.
        ResourceLimitError: ``n * m`` exceeds ``max_elements``.
    """
    left = as_float_matrix(X, name="X")
    right = left if Y is None else as_float_matrix(Y, name="Y")
    if left.shape[1] != right.shape[1]:
        raise ValidationFailure(
            "gram matrix requires the same feature dimension",
            {"field": "X/Y", "x_features": left.shape[1], "y_features": right.shape[1]},
        )
    _check_element_budget(
        left.shape[0] * right.shape[0], name="n_X * n_Y", max_elements=max_elements
    )
    gram: FloatMatrix = left @ right.T
    return gram
