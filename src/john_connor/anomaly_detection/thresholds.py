"""Offline ``target_fpr`` threshold calibration and the tri-state decision band (REQ-34).

Thresholds are computed **before** a run from clean scores and are never re-tuned at request time.
:func:`calibrate_threshold` uses the finite-sample corrected empirical quantile

.. math::

    \\ell = \\frac{\\lceil (n + 1)(1 - \\alpha) \\rceil}{n}

where ``n`` is the number of clean calibration scores and ``alpha`` the target false-positive
rate. The threshold is the ``ceil(ell * n)``-th smallest clean score, so at most
``floor((n + 1) * alpha)`` calibration scores are at or above it. The **achieved** FPR is measured
on the calibration sample and returned with the threshold; it is never assumed to equal the target.

The finite-sample correction has an important, documented consequence: when
``target_fpr * (n + 1) < 1`` the corrected level saturates at the maximum score and the achieved
FPR is ``1 / n``, which is larger than the target. The caller sees the achieved value and decides;
the library does not silently fabricate a lower rate. A constant clean-score sample is rejected
outright because it cannot support any rank-based FPR statement.

Decision band
-------------
:class:`DecisionBand` adds a review threshold at ``review_multiplier * target_fpr`` (twice the
target FPR by default and capped at 0.5). A score below the review threshold is ``allow``, a score
at or above the review threshold but below the block threshold is ``review`` (the ambiguous band
required by ``SECURITY_MODEL.md`` T-01), and a score at or above the block threshold is ``block``.
An anomaly can therefore only *narrow* a decision: it can never widen one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Self

import numpy as np
import numpy.typing as npt

from john_connor.core.errors import ValidationFailure
from john_connor.representations.algebra import as_float_vector

__all__ = [
    "DEFAULT_REVIEW_MULTIPLIER",
    "DEFAULT_TARGET_FPR",
    "MIN_CALIBRATION_SAMPLES",
    "AnomalyVerdict",
    "DecisionBand",
    "Threshold",
    "calibrate_threshold",
    "classify",
]

#: Smallest clean-score sample that can support a rank-based threshold. The same floor is enforced
#: when fitting a reference distribution.
MIN_CALIBRATION_SAMPLES: Final[int] = 20

#: Pre-registered default false-positive target (``RESEARCH_PROTOCOL.md`` H5).
DEFAULT_TARGET_FPR: Final[float] = 0.05

#: The review band starts at twice the block FPR by default.
DEFAULT_REVIEW_MULTIPLIER: Final[float] = 2.0

_MAX_REVIEW_FPR: Final[float] = 0.5


class AnomalyVerdict(StrEnum):
    """The tri-state outcome of comparing a score with a calibrated band."""

    ALLOW = "allow"
    REVIEW = "review"
    BLOCK = "block"


def _validate_target_fpr(target_fpr: object) -> float:
    """Validate a false-positive target strictly inside ``(0, 1)``."""
    if isinstance(target_fpr, bool) or not isinstance(
        target_fpr, (int, float, np.integer, np.floating)
    ):
        raise ValidationFailure(
            "target_fpr must be a real number",
            {"field": "target_fpr", "type": type(target_fpr).__name__},
        )
    value = float(target_fpr)
    if not math.isfinite(value) or value <= 0.0 or value >= 1.0:
        raise ValidationFailure(
            "target_fpr must lie strictly between 0 and 1",
            {"field": "target_fpr", "value": repr(value)},
        )
    return value


def _validate_score(score: object) -> float:
    """Validate a bounded anomaly score in ``[0, 1]``."""
    if isinstance(score, bool) or not isinstance(score, (int, float, np.integer, np.floating)):
        raise ValidationFailure(
            "score must be a real number",
            {"field": "score", "type": type(score).__name__},
        )
    value = float(score)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValidationFailure(
            "score must be finite and lie in [0, 1]",
            {"field": "score", "value": repr(value)},
        )
    return value


@dataclass(frozen=True, slots=True)
class Threshold:
    """A calibrated score threshold together with its measured error rate.

    Attributes:
        threshold: The score at or above which a payload is considered anomalous.
        achieved_fpr: Fraction of the calibration sample at or above ``threshold``.
        n: Number of clean calibration scores used.
    """

    threshold: float
    achieved_fpr: float
    n: int

    def __post_init__(self) -> None:
        threshold = _validate_score(self.threshold)
        achieved = _validate_score(self.achieved_fpr)
        n = self.n
        if isinstance(n, bool) or not isinstance(n, int):
            raise ValidationFailure(
                "n must be an integer",
                {"field": "n", "type": type(n).__name__},
            )
        if n < 1:
            raise ValidationFailure(
                "n must be positive",
                {"field": "n", "value": n},
            )
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "achieved_fpr", achieved)
        object.__setattr__(self, "n", n)


def calibrate_threshold(
    clean_scores: npt.ArrayLike,
    target_fpr: float = DEFAULT_TARGET_FPR,
) -> Threshold:
    """Calibrate a threshold on clean scores at a target false-positive rate.

    The empirical quantile uses the finite-sample correction
    ``level = ceil((n + 1) * (1 - target_fpr)) / n`` and the threshold is the
    ``ceil(level * n)``-th smallest clean score (1-based), i.e. the
    ``ceil(level * n) - 1``-th index in a zero-based sorted array. The achieved FPR is the
    fraction of calibration scores at or above that threshold; ties can push it above the target
    and are reported rather than hidden.

    Args:
        clean_scores: One finite anomaly score per clean calibration payload. At least
            :data:`MIN_CALIBRATION_SAMPLES` scores are required; a constant sample is rejected.
        target_fpr: Pre-registered false-positive target strictly inside ``(0, 1)``.

    Returns:
        A :class:`Threshold` with the score, the achieved FPR and ``n``.

    Raises:
        ValidationFailure: If the sample is non-finite, too short, constant, or the target is out
            of range.
    """
    scores = as_float_vector(clean_scores, name="clean_scores")
    n = int(scores.size)
    if n < MIN_CALIBRATION_SAMPLES:
        raise ValidationFailure(
            f"threshold calibration needs at least {MIN_CALIBRATION_SAMPLES} clean scores",
            {"field": "clean_scores", "n": n, "minimum": MIN_CALIBRATION_SAMPLES},
        )
    if not bool(np.all(scores >= 0.0)) or not bool(np.all(scores <= 1.0)):
        raise ValidationFailure(
            "clean scores must lie in [0, 1]",
            {"field": "clean_scores"},
        )
    target = _validate_target_fpr(target_fpr)
    if bool(np.all(scores == scores[0])):
        raise ValidationFailure(
            "a constant clean-score sample cannot calibrate a false-positive rate",
            {"field": "clean_scores", "value": float(scores[0]), "n": n},
        )
    level = math.ceil((n + 1) * (1.0 - target)) / float(n)
    level = min(1.0, max(1.0 / float(n), level))
    ordered = np.sort(scores)
    index = min(n - 1, max(0, math.ceil(level * float(n)) - 1))
    threshold = float(ordered[index])
    achieved = float(np.count_nonzero(scores >= threshold) / float(n))
    return Threshold(threshold=threshold, achieved_fpr=achieved, n=n)


@dataclass(frozen=True, slots=True)
class DecisionBand:
    """A block/review/allow band derived from two calibrated thresholds.

    ``review`` is calibrated at ``review_fpr = min(0.5, review_multiplier * target_fpr)``. Because a
    larger FPR accepts more scores, its threshold is lower than the block threshold; the invariant
    ``review.threshold <= block.threshold`` is enforced at construction.
    """

    block: Threshold
    review: Threshold
    target_fpr: float
    review_fpr: float

    def __post_init__(self) -> None:
        target = _validate_target_fpr(self.target_fpr)
        review_fpr = _validate_target_fpr(self.review_fpr)
        if review_fpr <= target:
            raise ValidationFailure(
                "review_fpr must be greater than target_fpr",
                {"target_fpr": target, "review_fpr": review_fpr},
            )
        if self.review.threshold > self.block.threshold:
            raise ValidationFailure(
                "the review threshold must not exceed the block threshold",
                {
                    "review_threshold": self.review.threshold,
                    "block_threshold": self.block.threshold,
                },
            )
        object.__setattr__(self, "target_fpr", target)
        object.__setattr__(self, "review_fpr", review_fpr)

    @property
    def block_threshold(self) -> float:
        """The score at or above which the verdict is ``block``."""
        return self.block.threshold

    @property
    def review_threshold(self) -> float:
        """The score at or above which the verdict is at least ``review``."""
        return self.review.threshold

    @classmethod
    def calibrate(
        cls,
        clean_scores: npt.ArrayLike,
        *,
        target_fpr: float = DEFAULT_TARGET_FPR,
        review_multiplier: float = DEFAULT_REVIEW_MULTIPLIER,
    ) -> Self:
        """Calibrate both thresholds from one clean-score sample.

        Args:
            clean_scores: Finite clean scores in ``[0, 1]``; at least 20.
            target_fpr: Pre-registered block false-positive target.
            review_multiplier: Multiplier applied to ``target_fpr`` for the review band; strictly
                greater than one and finite. The review FPR is capped at 0.5.

        Raises:
            ValidationFailure: If the sample or either control is invalid.
        """
        target = _validate_target_fpr(target_fpr)
        if isinstance(review_multiplier, bool) or not isinstance(
            review_multiplier, (int, float, np.integer, np.floating)
        ):
            raise ValidationFailure(
                "review_multiplier must be a real number",
                {"field": "review_multiplier", "type": type(review_multiplier).__name__},
            )
        multiplier = float(review_multiplier)
        if not math.isfinite(multiplier) or multiplier <= 1.0:
            raise ValidationFailure(
                "review_multiplier must be finite and greater than one",
                {"field": "review_multiplier", "value": repr(multiplier)},
            )
        review_fpr = min(_MAX_REVIEW_FPR, multiplier * target)
        if review_fpr <= target:
            raise ValidationFailure(
                "target_fpr is too large to leave a review band",
                {"field": "target_fpr", "value": target},
            )
        scores = as_float_vector(clean_scores, name="clean_scores")
        block = calibrate_threshold(scores, target_fpr=target)
        review = calibrate_threshold(scores, target_fpr=review_fpr)
        if review.threshold > block.threshold:
            raise ValidationFailure(
                "calibrated thresholds are not ordered",
                {
                    "review_threshold": review.threshold,
                    "block_threshold": block.threshold,
                },
            )
        return cls(
            block=block,
            review=review,
            target_fpr=target,
            review_fpr=review_fpr,
        )

    def classify(self, score: float) -> AnomalyVerdict:
        """Return ``allow``, ``review`` or ``block`` for a bounded score."""
        value = _validate_score(score)
        if value >= self.block.threshold:
            return AnomalyVerdict.BLOCK
        if value >= self.review.threshold:
            return AnomalyVerdict.REVIEW
        return AnomalyVerdict.ALLOW


def classify(score: float, band: DecisionBand) -> AnomalyVerdict:
    """Module-level convenience wrapper around :meth:`DecisionBand.classify`."""
    if not isinstance(band, DecisionBand):
        raise ValidationFailure(
            "band must be a DecisionBand",
            {"field": "band", "type": type(band).__name__},
        )
    return band.classify(score)
