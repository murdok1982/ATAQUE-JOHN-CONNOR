"""Ranked candidates, retrieval metrics and the decoder evaluation report (REQ-24, REQ-26).

REQ-24 is explicit that a decoder must always expose the *rank list*, not only a top-1 label, and
that every candidate carries its score. This module is the single place where probabilities become
an ordered candidate list, so the API, the benchmark suite and the dashboard cannot disagree about
what "rank 3" means.

Tie handling
------------
Probabilities collide (a 256-way softmax over a 2-wide probe, a saturated softmax, a deliberately
flat score vector). A ranking that breaks ties by memory order would be non-reproducible, so ties
are broken by **ascending class label**, independent of the order of the ``classes`` argument. Two
probes that produce the same probability matrix over the same label set therefore produce the same
rank list, and a rerun from the same manifest reproduces the metric bit-for-bit.

Metrics
-------
``top1``, ``top5`` and ``mrr`` are computed from the ranked candidate lists, never from a separate
argmax, so what is reported is exactly what a consumer sees. ``evaluate_decoder`` additionally
measures expected calibration error (10 equal-width bins, ``decoding.calibration.ece``) on the
**max-probability confidence** of each row, which is the confidence a single-label consumer would
actually read off the model.

Epistemic note (``SPEC.md`` section 0): these are retrieval metrics over a synthetic label space.
They do not establish semantic equivalence, and a high ``top1`` is not a claim that a latent message
carries meaning to a recipient model that never agreed to a protocol.
"""

# ``X``/``y`` are the notation fixed by ``RESEARCH_PROTOCOL.md`` section 7 and
# ``ARCHITECTURE.md`` section 2.3 (``SemanticDecoder``); renaming the operands to satisfy N803 would
# break the traceability of every formula to its specification.
# ruff: noqa: N803

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from john_connor.core.errors import ValidationFailure
from john_connor.decoding.calibration import DEFAULT_BINS, ECEResult, ece
from john_connor.decoding.probe import DEFAULT_TOP_K, SemanticDecoder, as_class_labels

__all__ = [
    "PROBABILITY_TOLERANCE",
    "Candidate",
    "DecoderEvaluation",
    "evaluate_decoder",
    "mrr",
    "top1",
    "top5",
    "top_k_candidates",
]

#: Row-sum tolerance for a probability matrix. The softmax path is exact to a few ulps; anything
#: further off is a caller bug (logits passed as probabilities, or an unnormalised score matrix).
PROBABILITY_TOLERANCE: Final[float] = 1e-6

#: ``top5`` is by definition a five-deep cut (the protocol's reported retrieval metric).
_TOP_FIVE: Final[int] = 5

#: Agreement tolerance between a reported metric and the calibration object it came from.
_ECE_AGREEMENT_TOLERANCE: Final[float] = 1e-12

#: The only admissible rank for a probability matrix.
_MATRIX_DIMENSIONS: Final[int] = 2

IntVector = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Candidate:
    """One ranked class candidate with its probability.

    Attributes:
        class_index: Position of the class in the decoder's ``classes_`` sequence.
        class_label: The class label itself (never rendered without a score).
        score: Probability assigned to this class, in ``[0, 1]``.
        rank: One-based rank within its row; ``1`` is the top candidate.
    """

    class_index: int
    class_label: int
    score: float
    rank: int

    def __post_init__(self) -> None:
        if int(self.class_index) < 0:
            raise ValidationFailure(
                "class_index must be >= 0",
                {"field": "class_index", "value": self.class_index},
            )
        if int(self.rank) < 1:
            raise ValidationFailure(
                "rank must be >= 1",
                {"field": "rank", "value": self.rank},
            )
        score = float(self.score)
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValidationFailure(
                "score must be a finite probability in [0, 1]",
                {"field": "score", "value": self.score},
            )

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON-ready mapping of this candidate."""
        return {
            "class_index": int(self.class_index),
            "class_label": int(self.class_label),
            "score": float(self.score),
            "rank": int(self.rank),
        }


@dataclass(frozen=True, slots=True)
class DecoderEvaluation:
    """Held-out retrieval and calibration summary for one fitted decoder.

    Attributes:
        top1: Fraction of queries whose first candidate is the target.
        top5: Fraction of queries whose target appears in the first five candidates (or in every
            candidate, when the requested depth is below five).
        mrr: Mean reciprocal rank; ``0.0`` for a query whose target never appears.
        ece: Expected calibration error over the max-probability confidence, in ``[0, 1]``.
        n: Number of evaluated queries.
        classes: Class labels the decoder was fitted on, ascending.
        calibration: The full :class:`~john_connor.decoding.calibration.ECEResult`, including all
            ten reliability bins, so a report never has to recompute the metric.
    """

    top1: float
    top5: float
    mrr: float
    ece: float
    n: int
    classes: tuple[int, ...]
    calibration: ECEResult

    def __post_init__(self) -> None:
        for field in ("top1", "top5", "mrr", "ece"):
            value = float(getattr(self, field))
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValidationFailure(
                    f"{field} must be a finite value in [0, 1]",
                    {"field": field, "value": value},
                )
        if float(self.top5) + 1e-12 < float(self.top1):
            raise ValidationFailure(
                "top5 cannot be smaller than top1",
                {"field": "top5", "top1": self.top1, "top5": self.top5},
            )
        if int(self.n) < 1:
            raise ValidationFailure(
                "n must be >= 1",
                {"field": "n", "value": self.n},
            )
        labels = as_class_labels(self.classes, name="classes")
        if np.unique(labels).size != labels.size:
            raise ValidationFailure(
                "classes must be distinct",
                {"field": "classes", "n_classes": int(labels.size)},
            )
        object.__setattr__(self, "classes", tuple(int(label) for label in labels))
        if not isinstance(self.calibration, ECEResult):
            raise ValidationFailure(
                "calibration must be an ECEResult",
                {"field": "calibration", "value_type": type(self.calibration).__name__},
            )
        if self.calibration.total != int(self.n):
            raise ValidationFailure(
                "calibration.total must equal n",
                {"field": "calibration", "total": self.calibration.total, "n": int(self.n)},
            )
        if abs(float(self.ece) - float(self.calibration.ece)) > _ECE_AGREEMENT_TOLERANCE:
            raise ValidationFailure(
                "ece must equal calibration.ece",
                {"field": "ece", "value": float(self.ece), "calibration": self.calibration.ece},
            )

    @property
    def n_classes(self) -> int:
        """Number of candidate classes."""
        return len(self.classes)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping, reliability bins included."""
        return {
            "top1": float(self.top1),
            "top5": float(self.top5),
            "mrr": float(self.mrr),
            "ece": float(self.ece),
            "n": int(self.n),
            "n_classes": int(self.n_classes),
            "classes": [int(label) for label in self.classes],
            "calibration": self.calibration.as_dict(),
        }


def _as_probability_matrix(value: object) -> npt.NDArray[np.float64]:
    """Validate a probability matrix: 2-D, finite, bounded and row-stochastic."""
    try:
        proba = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            "proba must be a two-dimensional real-valued matrix",
            {"argument": "proba", "reason": "not convertible to float64"},
        ) from exc
    if proba.ndim != _MATRIX_DIMENSIONS:
        raise ValidationFailure(
            "proba must be a two-dimensional matrix",
            {"argument": "proba", "ndim": int(proba.ndim), "shape": list(proba.shape)},
        )
    rows = int(proba.shape[0])
    columns = int(proba.shape[1])
    if rows < 1 or columns < 1:
        raise ValidationFailure(
            "proba must contain at least one row and one column",
            {"argument": "proba", "shape": [rows, columns]},
        )
    if not bool(np.isfinite(proba).all()):
        raise ValidationFailure(
            "proba contains a non-finite value",
            {
                "argument": "proba",
                "non_finite": int(np.count_nonzero(~np.isfinite(proba))),
                "shape": [rows, columns],
            },
        )
    if bool(np.any(proba < -PROBABILITY_TOLERANCE)) or bool(
        np.any(proba > 1.0 + PROBABILITY_TOLERANCE)
    ):
        raise ValidationFailure(
            "proba must contain probabilities in [0, 1]",
            {"argument": "proba", "tolerance": PROBABILITY_TOLERANCE},
        )
    totals = proba.sum(axis=1)
    if not bool(np.allclose(totals, 1.0, atol=PROBABILITY_TOLERANCE, rtol=0.0)):
        raise ValidationFailure(
            "every row of proba must sum to 1",
            {
                "argument": "proba",
                "tolerance": PROBABILITY_TOLERANCE,
                "min_row_sum": float(totals.min()),
                "max_row_sum": float(totals.max()),
            },
        )
    return proba


def _as_classes(value: object, *, n_columns: int) -> IntVector:
    """Validate the class-label sequence against the probability matrix width."""
    labels = as_class_labels(value, name="classes")
    if int(labels.size) != n_columns:
        raise ValidationFailure(
            "classes must have exactly one label per probability column",
            {"argument": "classes", "n_classes": int(labels.size), "n_columns": n_columns},
        )
    unique = np.unique(labels)
    if int(unique.size) != int(labels.size):
        duplicated = [int(label) for label in labels if int(np.count_nonzero(labels == label)) > 1]
        raise ValidationFailure(
            "classes must be distinct",
            {"argument": "classes", "duplicated": sorted(set(duplicated))},
        )
    return labels


def _as_depth(value: object, *, n_classes: int) -> int:
    """Validate a requested rank-list depth and cap it at the available classes."""
    if isinstance(value, bool):
        raise ValidationFailure(
            "k must be an integer, not a boolean",
            {"argument": "k", "value_type": "bool"},
        )
    try:
        requested = operator.index(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValidationFailure(
            "k must be an integer",
            {"argument": "k", "value_type": type(value).__name__},
        ) from exc
    if requested < 1:
        raise ValidationFailure(
            "k must be >= 1",
            {"argument": "k", "value": requested, "minimum": 1},
        )
    return min(requested, n_classes)


def top_k_candidates(
    proba: npt.ArrayLike,
    classes: Sequence[int],
    k: int = DEFAULT_TOP_K,
) -> list[list[Candidate]]:
    """Rank the candidates of every row by descending probability.

    Args:
        proba: Probability matrix of shape ``(n, n_classes)``; every row must sum to one within
            :data:`PROBABILITY_TOLERANCE`.
        classes: One distinct integer label per column of ``proba``.
        k: Requested depth; ``>= 1``, capped at ``n_classes``.

    Returns:
        One list of :class:`Candidate` per row, each of length ``min(k, n_classes)``, ordered by
        descending score with ties broken by ascending class label.

    Raises:
        ValidationFailure: ``proba`` is not a finite 2-D matrix of probabilities, ``classes`` does
            not match its width or repeats a label, or ``k < 1``.
    """
    matrix = _as_probability_matrix(proba)
    labels = _as_classes(classes, n_columns=int(matrix.shape[1]))
    depth = _as_depth(k, n_classes=int(labels.size))

    ranked: list[list[Candidate]] = []
    for row in range(int(matrix.shape[0])):
        scores = matrix[row]
        # ``lexsort`` uses the last key as primary: descending score, then ascending class label.
        # It is a stable sort, so the result depends only on the values and the label set.
        order = np.lexsort((labels, -scores))[:depth]
        ranked.append(
            [
                Candidate(
                    class_index=int(position),
                    class_label=int(labels[position]),
                    score=float(scores[position]),
                    rank=rank,
                )
                for rank, position in enumerate(order, start=1)
            ]
        )
    return ranked


def _validated_queries(
    ranked: Sequence[Sequence[Candidate]],
    targets: npt.ArrayLike,
) -> tuple[list[list[Candidate]], IntVector]:
    """Validate a ranked list plus its aligned ground-truth labels."""
    queries: list[list[Candidate]] = []
    for index, row in enumerate(ranked):
        candidates = list(row)
        if not candidates:
            raise ValidationFailure(
                "every ranked row must contain at least one candidate",
                {"argument": "ranked", "row": index},
            )
        for candidate in candidates:
            if not isinstance(candidate, Candidate):
                raise ValidationFailure(
                    "ranked rows must contain Candidate objects",
                    {
                        "argument": "ranked",
                        "row": index,
                        "value_type": type(candidate).__name__,
                    },
                )
        queries.append(candidates)
    if not queries:
        raise ValidationFailure(
            "ranked must contain at least one query",
            {"argument": "ranked", "queries": 0},
        )
    labels = as_class_labels(targets, name="targets", expected_size=len(queries))
    return queries, labels


def _top_n_accuracy(
    ranked: Sequence[Sequence[Candidate]],
    targets: npt.ArrayLike,
    depth: int,
) -> float:
    """Fraction of queries whose target appears within the first ``depth`` candidates."""
    queries, labels = _validated_queries(ranked, targets)
    hits = 0
    for row, target in zip(queries, labels, strict=True):
        wanted = int(target)
        hits += int(any(candidate.class_label == wanted for candidate in row[:depth]))
    return hits / len(queries)


def top1(ranked: Sequence[Sequence[Candidate]], targets: npt.ArrayLike) -> float:
    """Top-1 accuracy of an already ranked list.

    Args:
        ranked: One candidate list per query, in query order.
        targets: Ground-truth class label per query.

    Returns:
        Fraction of queries whose first candidate carries the target label.

    Raises:
        ValidationFailure: ``ranked`` is empty or malformed, or ``targets`` is not an aligned
            integer label vector.
    """
    return _top_n_accuracy(ranked, targets, 1)


def top5(ranked: Sequence[Sequence[Candidate]], targets: npt.ArrayLike) -> float:
    """Top-5 accuracy of an already ranked list.

    When a row holds fewer than five candidates the check covers every candidate it has, which is
    exactly what a ``min(k, n_classes)`` rank list can support.

    Args:
        ranked: One candidate list per query, in query order.
        targets: Ground-truth class label per query.

    Returns:
        Fraction of queries whose target appears in the first five candidates.

    Raises:
        ValidationFailure: ``ranked`` is empty or malformed, or ``targets`` is not an aligned
            integer label vector.
    """
    return _top_n_accuracy(ranked, targets, _TOP_FIVE)


def mrr(ranked: Sequence[Sequence[Candidate]], targets: npt.ArrayLike) -> float:
    """Mean reciprocal rank of the target within each query's candidate list.

    A query whose target is absent from its rank list contributes ``0.0``; it is not dropped, so
    the metric stays comparable across runs with different depths.

    Args:
        ranked: One candidate list per query, in query order.
        targets: Ground-truth class label per query.

    Returns:
        The mean of ``1 / rank`` over all queries, in ``[0, 1]``.

    Raises:
        ValidationFailure: ``ranked`` is empty or malformed, or ``targets`` is not an aligned
            integer label vector.
    """
    queries, labels = _validated_queries(ranked, targets)
    total = 0.0
    for row, target in zip(queries, labels, strict=True):
        wanted = int(target)
        for candidate in row:
            if candidate.class_label == wanted:
                total += 1.0 / candidate.rank
                break
    return total / len(queries)


def evaluate_decoder(
    decoder: SemanticDecoder,
    X: npt.ArrayLike,
    y: Sequence[int] | npt.ArrayLike,
    k: int = DEFAULT_TOP_K,
) -> DecoderEvaluation:
    """Evaluate a fitted decoder on a held-out design and label vector.

    The evaluation reads probabilities once, ranks them once, and derives ``top1``, ``top5`` and
    ``mrr`` from those same ranked lists; the calibration error is measured on each row's maximum
    probability against whether that row's top candidate is correct. Nothing is recomputed from a
    second path, so the reported numbers cannot drift from what a consumer of the rank list sees.

    Args:
        decoder: Any fitted :class:`~john_connor.decoding.probe.SemanticDecoder`.
        X: Design matrix of shape ``(n, d)`` with the decoder's fitted width.
        y: One ground-truth class label per row of ``X``; every label must be one of the decoder's
            classes.
        k: Rank-list depth used for the evaluation; ``>= 1``. ``top5`` uses
            ``min(5, k, n_classes)`` candidates.

    Returns:
        A :class:`DecoderEvaluation` with the retrieval metrics and the full calibration result.

    Raises:
        NotFittedError: ``decoder`` has not been fitted (raised by the decoder itself).
        DimensionMismatch: ``X`` does not have the decoder's fitted width.
        ValidationFailure: ``y`` is malformed or contains a label outside ``classes_``.
    """
    probabilities = decoder.predict_proba(X)
    classes = as_class_labels(decoder.classes_, name="classes")
    n_queries = int(probabilities.shape[0])
    if int(classes.size) != int(probabilities.shape[1]):
        raise ValidationFailure(
            "decoder.classes_ does not match the probability width",
            {
                "n_classes": int(classes.size),
                "n_columns": int(probabilities.shape[1]),
            },
        )
    labels = as_class_labels(y, name="y", expected_size=n_queries)
    unknown = sorted(int(label) for label in np.setdiff1d(np.unique(labels), classes))
    if unknown:
        raise ValidationFailure(
            "y contains a label that the decoder was not fitted on",
            {"argument": "y", "unknown_labels": unknown},
        )

    ranked = top_k_candidates(probabilities, decoder.classes_, k)
    correct = np.array(
        [ranked[index][0].class_label == int(labels[index]) for index in range(n_queries)],
        dtype=np.float64,
    )
    confidence = probabilities.max(axis=1)
    calibration = ece(confidence, correct, DEFAULT_BINS)

    return DecoderEvaluation(
        top1=float(correct.mean()),
        top5=top5(ranked, labels),
        mrr=mrr(ranked, labels),
        ece=calibration.ece,
        n=n_queries,
        classes=tuple(int(label) for label in classes),
        calibration=calibration,
    )
