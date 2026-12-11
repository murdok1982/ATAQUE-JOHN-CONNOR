"""Expected calibration error and reliability-diagram data (REQ-26, M-13).

``RESEARCH_PROTOCOL.md`` section 7 fixes the metric::

    ece = sum_b (n_b / N) * |acc_b - conf_b|,   10 equal-width confidence bins

This module computes that metric natively and exposes the same bins as plain dictionaries so the
buildless dashboard can draw a reliability diagram in SVG without a plotting library and without a
second computation path that could drift from the reported number.

Two conventions are pinned here and must not change silently:

* Bins are half-open ``[lower, upper)`` over ``[0, 1]``; the final bin additionally includes
  ``1.0``. A confidence of exactly ``0.1`` therefore belongs to bin ``1`` (``[0.1, 0.2)``), not to
  bin ``0``.
* An empty bin is **retained** with ``count = 0`` and ``gap = 0.0``. Its ``mean_confidence`` and
  ``accuracy`` are reported as ``0.0`` because there is no observation to average; consumers must
  key on ``count > 0`` before interpreting those two fields. No value is ever ``NaN``.

``gap`` is signed (``accuracy - mean_confidence``): positive means under-confident, negative means
over-confident. The ECE weights the absolute gap, so the sign never affects the metric.

A decoder's confidence is not a probability of correctness (SPEC section 0). ECE quantifies the
mismatch; it does not make the confidence trustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from john_connor.core.errors import ValidationFailure

__all__ = [
    "MAX_BINS",
    "MIN_BINS",
    "CalibrationBin",
    "ECEResult",
    "ece",
    "reliability_data",
]

#: A two-bin partition is the coarsest reliability summary that carries any information.
MIN_BINS: Final[int] = 2

#: Upper bound keeps a hostile caller from allocating an unbounded number of bins.
MAX_BINS: Final[int] = 1000

#: The protocol fixes ten bins for the reported metric; the default carries that contract.
DEFAULT_BINS: Final[int] = 10


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """One equal-width confidence bin for a reliability diagram.

    Attributes:
        index: Zero-based bin index, ascending.
        lower: Inclusive lower confidence bound.
        upper: Exclusive upper bound (inclusive for the final bin).
        count: Number of observations in the bin; ``0`` marks an empty bin.
        mean_confidence: Mean predicted confidence, or ``0.0`` when the bin is empty.
        accuracy: Fraction of correct predictions, or ``0.0`` when the bin is empty.
        gap: Signed difference ``accuracy - mean_confidence``; ``0.0`` when the bin is empty.
    """

    index: int
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float
    gap: float

    @property
    def midpoint(self) -> float:
        """Horizontal coordinate for plotting this bin."""
        return (self.lower + self.upper) / 2.0

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON/SVG-ready mapping (plain ``int`` and ``float`` only)."""
        return {
            "index": int(self.index),
            "lower": float(self.lower),
            "upper": float(self.upper),
            "midpoint": float(self.midpoint),
            "count": int(self.count),
            "mean_confidence": float(self.mean_confidence),
            "accuracy": float(self.accuracy),
            "gap": float(self.gap),
        }


@dataclass(frozen=True, slots=True)
class ECEResult:
    """Expected calibration error together with the bins that produced it.

    Attributes:
        ece: Weighted expected calibration error in ``[0, 1]``.
        bins: All bins, including empty ones, in ascending confidence order.
    """

    ece: float
    bins: tuple[CalibrationBin, ...]

    @property
    def n_bins(self) -> int:
        """Number of equal-width bins."""
        return len(self.bins)

    @property
    def total(self) -> int:
        """Total number of observations across the bins."""
        return sum(bin_.count for bin_ in self.bins)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping of the metric and its reliability data."""
        return {
            "ece": float(self.ece),
            "n_bins": int(self.n_bins),
            "total": int(self.total),
            "bins": [bin_.as_dict() for bin_ in self.bins],
        }


def _as_finite_vector(values: npt.ArrayLike, *, name: str) -> npt.NDArray[np.float64]:
    """Convert ``values`` to a non-empty, finite, one-dimensional float64 array or raise."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{name} must be a one-dimensional numeric sequence",
            {"argument": name, "reason": "not convertible to float64"},
        ) from exc
    if array.ndim != 1:
        raise ValidationFailure(
            f"{name} must be one-dimensional",
            {"argument": name, "ndim": int(array.ndim), "shape": list(array.shape)},
        )
    if array.size == 0:
        raise ValidationFailure(
            f"{name} must contain at least one observation",
            {"argument": name, "size": 0},
        )
    if not bool(np.isfinite(array).all()):
        raise ValidationFailure(
            f"{name} must contain only finite values",
            {"argument": name, "non_finite": int(np.count_nonzero(~np.isfinite(array)))},
        )
    return array


def _require_bins(n_bins: int) -> int:
    """Validate the bin count and return it unchanged."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int):
        raise ValidationFailure(
            "n_bins must be an integer",
            {"argument": "n_bins", "type": type(n_bins).__name__},
        )
    if n_bins < MIN_BINS:
        raise ValidationFailure(
            f"n_bins must be >= {MIN_BINS}",
            {"argument": "n_bins", "value": n_bins, "minimum": MIN_BINS},
        )
    if n_bins > MAX_BINS:
        raise ValidationFailure(
            f"n_bins must be <= {MAX_BINS}",
            {"argument": "n_bins", "value": n_bins, "maximum": MAX_BINS},
        )
    return n_bins


def _validate_inputs(
    confidences: npt.ArrayLike,
    correct: npt.ArrayLike,
    n_bins: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
    """Validate the pair of aligned vectors and the bin count."""
    confidence_values = _as_finite_vector(confidences, name="confidences")
    correctness = _as_finite_vector(correct, name="correct")
    bins = _require_bins(n_bins)

    if confidence_values.shape != correctness.shape:
        raise ValidationFailure(
            "confidences and correct must have identical length",
            {
                "argument": "correct",
                "confidence_count": int(confidence_values.size),
                "correct_count": int(correctness.size),
            },
        )
    if bool(np.any(confidence_values < 0.0)) or bool(np.any(confidence_values > 1.0)):
        raise ValidationFailure(
            "every confidence must lie in [0, 1]",
            {
                "argument": "confidences",
                "violations": int(
                    np.count_nonzero((confidence_values < 0.0) | (confidence_values > 1.0))
                ),
            },
        )
    if not bool(np.isin(correctness, (0.0, 1.0)).all()):
        # Unique offending values let the caller fix a bad label column without a dump of the data.
        invalid = ~np.isin(correctness, (0.0, 1.0))
        offending = sorted({float(value) for value in correctness[invalid]})
        raise ValidationFailure(
            "correct must contain only 0 or 1",
            {"argument": "correct", "offending_values": offending},
        )
    return confidence_values, correctness, bins


def _build_bins(
    confidence_values: npt.NDArray[np.float64],
    correctness: npt.NDArray[np.float64],
    n_bins: int,
) -> tuple[CalibrationBin, ...]:
    """Assign observations to equal-width bins and summarise every bin."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # ``side="right"`` keeps the documented half-open convention, including conf == 0.1 -> bin 1.
    indices = np.searchsorted(edges, confidence_values, side="right") - 1
    indices = np.clip(indices, 0, n_bins - 1)

    records: list[CalibrationBin] = []
    for index in range(n_bins):
        mask = indices == index
        count = int(np.count_nonzero(mask))
        lower = float(edges[index])
        upper = float(edges[index + 1])
        if count == 0:
            records.append(
                CalibrationBin(
                    index=index,
                    lower=lower,
                    upper=upper,
                    count=0,
                    mean_confidence=0.0,
                    accuracy=0.0,
                    gap=0.0,
                )
            )
            continue
        mean_confidence = float(confidence_values[mask].mean())
        accuracy = float(correctness[mask].mean())
        records.append(
            CalibrationBin(
                index=index,
                lower=lower,
                upper=upper,
                count=count,
                mean_confidence=mean_confidence,
                accuracy=accuracy,
                gap=accuracy - mean_confidence,
            )
        )
    return tuple(records)


def ece(
    confidences: npt.ArrayLike,
    correct: npt.ArrayLike,
    n_bins: int = DEFAULT_BINS,
) -> ECEResult:
    """Expected calibration error over equal-width confidence bins.

    Args:
        confidences: Per-instance predicted confidence in ``[0, 1]``.
        correct: Per-instance correctness, exactly ``0`` or ``1``.
        n_bins: Number of equal-width bins over ``[0, 1]``; ``>= 2`` and ``<= 1000``. The
            protocol's reported metric uses ten (the default).

    Returns:
        An :class:`ECEResult` with the weighted ECE and every bin (empty bins included).

    Raises:
        ValidationFailure: If the vectors are empty, mismatched in length, non-finite, contain a
            confidence outside ``[0, 1]``, a correctness value other than ``0``/``1``, or the bin
            count is out of range.
    """
    confidence_values, correctness, bins = _validate_inputs(confidences, correct, n_bins)
    records = _build_bins(confidence_values, correctness, bins)
    total = int(confidence_values.size)
    weighted_gap = sum(record.count / total * abs(record.gap) for record in records)
    return ECEResult(ece=float(weighted_gap), bins=records)


def reliability_data(
    confidences: npt.ArrayLike,
    correct: npt.ArrayLike,
    n_bins: int = DEFAULT_BINS,
) -> list[dict[str, float | int]]:
    """Return the reliability-diagram bins as JSON/SVG-ready dictionaries.

    Fields per bin: ``index``, ``lower``, ``upper``, ``midpoint``, ``count``,
    ``mean_confidence``, ``accuracy`` and ``gap``. Empty bins are retained with ``count = 0`` and
    ``gap = 0.0`` so a renderer can keep the x-axis uniform instead of collapsing the diagram.

    Args:
        confidences: Per-instance predicted confidence in ``[0, 1]``.
        correct: Per-instance correctness, exactly ``0`` or ``1``.
        n_bins: Number of equal-width bins over ``[0, 1]``; ``>= 2`` and ``<= 1000``.

    Returns:
        A list of plain mappings, one per bin, in ascending confidence order.

    Raises:
        ValidationFailure: Under the same conditions as :func:`ece`.
    """
    confidence_values, correctness, bins = _validate_inputs(confidences, correct, n_bins)
    return [record.as_dict() for record in _build_bins(confidence_values, correctness, bins)]
