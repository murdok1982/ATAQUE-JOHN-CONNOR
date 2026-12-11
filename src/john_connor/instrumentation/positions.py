"""Sequence-position strategies for latent capture (JC-032, REQ-12/REQ-14).

A captured hidden-state tensor is ``[batch, seq, dim]``. A representation is one vector per row,
so the sequence axis must be resolved by an explicit, recorded strategy before the array leaves
the capture path. This module owns exactly that resolution step:

* ``LAST`` - the final *valid* position of each row. Without a mask this is ``seq - 1``; with a
  mask it is the highest index whose mask entry is ``True``. A row with no valid position is an
  error, never a silently zeroed vector.
* ``MEAN`` - the masked arithmetic mean over the sequence axis, the protocol's primary strategy
  (``RESEARCH_PROTOCOL.md`` section 5) because it removes the length confound. A row with zero
  valid positions is an error: its mean would be ``0/0``.
* ``SLICE`` - the half-open window ``[start, end)``, reduced with the same masked mean, so every
  pooling strategy keeps the ``[batch, dim]`` representation contract. With the default window
  (``start = 0``, ``end = seq``) it is exactly ``MEAN``; its purpose is to restrict the average
  to a declared sub-range (for example content bytes only). Bounds are validated against the
  sequence length and the contributing indices are recorded.
* ``ALL`` - the full ``[batch, seq, dim]`` tensor, unpooled. No mask is accepted here, because
  "all positions" and "drop padded positions" are contradictory instructions.

Design rules
------------
* Inputs are validated at the boundary (:mod:`john_connor.core.errors.ValidationFailure` with a
  structured ``field`` payload): rank, dtype, positivity, finiteness, mask dtype/shape.
* The selected array never aliases the input. Last-position gather, mean and slice all return a
  fresh array, so a caller cannot mutate captured state through a returned view, and this module
  never writes to ``hidden``.
* Every reduction records what it selected in :attr:`PositionSelection.positions`, which is what
  makes a capture auditable after the fact.
* The dtype of ``hidden`` is preserved. The mean accumulates in ``float64`` and is cast back, so
  a float32 capture stays float32 without losing the summation accuracy.
* No torch import: this is NumPy-only array algebra.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from john_connor.core.errors import ValidationFailure
from john_connor.representations.entity import PositionStrategy

__all__ = [
    "PositionSelection",
    "PositionStrategy",
    "select_positions",
]

#: Bounded row list in error details: an error payload must stay loggable for a large batch.
_MAX_REPORTED_ROWS: Final[int] = 16

#: A hidden-state capture is always ``[batch, seq, dim]``; any other rank is a caller bug.
_HIDDEN_RANK: Final[int] = 3

FloatArray = npt.NDArray[np.floating[Any]]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class PositionSelection:
    """Result of applying a position strategy to a hidden-state tensor.

    Attributes:
        values: ``[batch, dim]`` for the pooling strategies (``LAST``, ``MEAN``, ``SLICE``) and
            ``[batch, seq, dim]`` for ``ALL``.
        strategy: The strategy that was applied; recorded with the artifact.
        positions: Sequence indices the strategy selected. For ``LAST`` this is the per-row
            chosen index (length ``batch``); for ``SLICE`` the window indices; for ``ALL`` every
            index of the sequence. For ``MEAN`` it is empty, because with a mask the contributing
            set is row-specific and the mask, not an index, describes it.
        pooled: ``True`` when the sequence axis was reduced (``LAST``, ``MEAN``, ``SLICE``) and
            ``False`` for ``ALL``.
    """

    values: FloatArray
    strategy: PositionStrategy
    positions: tuple[int, ...]
    pooled: bool

    def __post_init__(self) -> None:
        if not isinstance(self.values, np.ndarray):
            raise ValidationFailure(
                "selection values must be a numpy array",
                {"field": "values", "value_type": type(self.values).__name__},
            )
        expected_rank = _HIDDEN_RANK if self.strategy is PositionStrategy.ALL else 2
        if self.values.ndim != expected_rank:
            raise ValidationFailure(
                "selection values have the wrong rank for the strategy",
                {
                    "field": "values",
                    "strategy": self.strategy.value,
                    "ndim": self.values.ndim,
                    "expected_ndim": expected_rank,
                },
            )
        if self.pooled != (self.strategy is not PositionStrategy.ALL):
            raise ValidationFailure(
                "pooled must be False exactly for the ALL strategy",
                {"field": "pooled", "strategy": self.strategy.value, "pooled": self.pooled},
            )


def select_positions(
    hidden: FloatArray,
    strategy: PositionStrategy | str,
    *,
    start: int | None = None,
    end: int | None = None,
    mask: BoolArray | None = None,
) -> PositionSelection:
    """Resolve the sequence axis of ``hidden`` with ``strategy``.

    Args:
        hidden: Hidden states shaped ``[batch, seq, dim]``, floating-point and finite. The array
            is read, never modified, and the returned values never alias it.
        strategy: A :class:`PositionStrategy` or its string value.
        start: First index of the ``SLICE`` window, inclusive. Only valid for ``SLICE``.
        end: End index of the ``SLICE`` window, exclusive. Only valid for ``SLICE``. Defaults to
            ``seq``; ``start`` defaults to ``0``.
        mask: Optional validity mask shaped ``[batch, seq]`` and boolean. ``True`` marks a real
            position and ``False`` a padded one. Accepted for ``LAST``, ``MEAN`` and ``SLICE``.

    Returns:
        A :class:`PositionSelection` carrying the values, the strategy actually applied, the
        selected positions and whether the sequence axis was pooled.

    Raises:
        ValidationFailure: When the tensor, mask, strategy or window fails validation, or when a
            row has no position for the requested strategy.
    """
    hidden_array = _require_hidden(hidden)
    resolved = _require_strategy(strategy)
    batch = int(hidden_array.shape[0])
    seq = int(hidden_array.shape[1])
    checked_mask = None if mask is None else _require_mask(mask, batch=batch, seq=seq)

    if resolved is PositionStrategy.LAST:
        _reject_window(start, end, strategy=resolved)
        return _select_last(hidden_array, checked_mask)
    if resolved is PositionStrategy.MEAN:
        _reject_window(start, end, strategy=resolved)
        return _select_mean(hidden_array, checked_mask)
    if resolved is PositionStrategy.SLICE:
        window = _require_window(start, end, seq=seq)
        return _select_slice(hidden_array, window, checked_mask)
    if checked_mask is not None:
        raise ValidationFailure(
            "a mask is not applicable to the ALL strategy",
            {"field": "mask", "strategy": resolved.value},
        )
    _reject_window(start, end, strategy=resolved)
    return _select_all(hidden_array)


def _select_last(hidden: FloatArray, mask: BoolArray | None) -> PositionSelection:
    """Gather the last valid position of every row."""
    batch = int(hidden.shape[0])
    seq = int(hidden.shape[1])
    rows = np.arange(batch, dtype=np.intp)
    if mask is None:
        indices = np.full(batch, seq - 1, dtype=np.intp)
    else:
        has_valid = np.asarray(mask.any(axis=1), dtype=np.bool_)
        if not bool(has_valid.all()):
            missing = [int(row) for row in np.flatnonzero(~has_valid)[:_MAX_REPORTED_ROWS]]
            raise ValidationFailure(
                "every row needs at least one valid position for the LAST strategy",
                {"field": "mask", "rows": missing, "batch": batch},
            )
        reversed_mask = np.ascontiguousarray(mask[:, ::-1])
        indices = np.asarray(seq - 1 - np.argmax(reversed_mask, axis=1), dtype=np.intp)
    values = np.asarray(hidden[rows, indices, :], dtype=hidden.dtype).copy()
    return PositionSelection(
        values=values,
        strategy=PositionStrategy.LAST,
        positions=tuple(int(index) for index in indices),
        pooled=True,
    )


def _select_mean(hidden: FloatArray, mask: BoolArray | None) -> PositionSelection:
    """Average over the sequence axis, honouring the mask when one is supplied."""
    batch = int(hidden.shape[0])
    seq = int(hidden.shape[1])
    if mask is None:
        totals = np.asarray(hidden.sum(axis=1, dtype=np.float64), dtype=np.float64)
        counts = np.full((batch, 1), float(seq), dtype=np.float64)
    else:
        valid_counts = np.asarray(mask.sum(axis=1, dtype=np.int64), dtype=np.int64)
        empty = [int(row) for row in np.flatnonzero(valid_counts == 0)[:_MAX_REPORTED_ROWS]]
        if empty:
            raise ValidationFailure(
                "every row needs at least one valid position for the MEAN strategy",
                {"field": "mask", "rows": empty, "batch": batch},
            )
        masked = np.where(mask[:, :, None], hidden, np.zeros((), dtype=hidden.dtype))
        totals = np.asarray(masked.sum(axis=1, dtype=np.float64), dtype=np.float64)
        counts = valid_counts.astype(np.float64).reshape(batch, 1)
    values = np.asarray(totals / counts, dtype=hidden.dtype)
    return PositionSelection(
        values=values,
        strategy=PositionStrategy.MEAN,
        positions=(),
        pooled=True,
    )


def _select_slice(
    hidden: FloatArray,
    window: tuple[int, int],
    mask: BoolArray | None,
) -> PositionSelection:
    """Average the fixed ``[start, end)`` window of every row, honouring the mask."""
    start, end = window
    batch = int(hidden.shape[0])
    segment = hidden[:, start:end, :]
    if mask is None:
        totals = np.asarray(segment.sum(axis=1, dtype=np.float64), dtype=np.float64)
        counts = np.full((batch, 1), float(end - start), dtype=np.float64)
    else:
        window_mask = mask[:, start:end]
        valid_counts = np.asarray(window_mask.sum(axis=1, dtype=np.int64), dtype=np.int64)
        empty = [int(row) for row in np.flatnonzero(valid_counts == 0)[:_MAX_REPORTED_ROWS]]
        if empty:
            raise ValidationFailure(
                "every row needs at least one valid position inside the slice window",
                {
                    "field": "mask",
                    "rows": empty,
                    "start": start,
                    "end": end,
                    "batch": batch,
                },
            )
        masked = np.where(window_mask[:, :, None], segment, np.zeros((), dtype=hidden.dtype))
        totals = np.asarray(masked.sum(axis=1, dtype=np.float64), dtype=np.float64)
        counts = valid_counts.astype(np.float64).reshape(batch, 1)
    values = np.asarray(totals / counts, dtype=hidden.dtype)
    return PositionSelection(
        values=values,
        strategy=PositionStrategy.SLICE,
        positions=tuple(range(start, end)),
        pooled=True,
    )


def _select_all(hidden: FloatArray) -> PositionSelection:
    """Return an isolated copy of the full ``[batch, seq, dim]`` tensor."""
    return PositionSelection(
        values=hidden.copy(),
        strategy=PositionStrategy.ALL,
        positions=tuple(range(int(hidden.shape[1]))),
        pooled=False,
    )


def _require_hidden(hidden: FloatArray) -> FloatArray:
    """Validate the hidden-state tensor and return it unchanged."""
    if not isinstance(hidden, np.ndarray):
        raise ValidationFailure(
            "hidden states must be a numpy array",
            {"field": "hidden", "value_type": type(hidden).__name__},
        )
    if hidden.ndim != _HIDDEN_RANK:
        raise ValidationFailure(
            "hidden states must have rank 3 [batch, seq, dim]",
            {
                "field": "hidden",
                "ndim": hidden.ndim,
                "shape": [int(size) for size in hidden.shape],
            },
        )
    if not np.issubdtype(hidden.dtype, np.floating):
        raise ValidationFailure(
            "hidden states must be a floating-point array",
            {"field": "hidden", "dtype": str(hidden.dtype)},
        )
    batch, seq, dim = (int(size) for size in hidden.shape)
    if batch <= 0 or seq <= 0 or dim <= 0:
        raise ValidationFailure(
            "hidden state dimensions must be positive",
            {"field": "hidden", "shape": [batch, seq, dim]},
        )
    if not bool(np.isfinite(hidden).all()):
        raise ValidationFailure(
            "hidden states must be finite; non-finite activations cannot be captured",
            {"field": "hidden", "shape": [batch, seq, dim]},
        )
    return hidden


def _require_mask(mask: BoolArray, *, batch: int, seq: int) -> BoolArray:
    """Validate the validity mask and return it unchanged."""
    if not isinstance(mask, np.ndarray):
        raise ValidationFailure(
            "mask must be a numpy array",
            {"field": "mask", "value_type": type(mask).__name__},
        )
    if mask.dtype != np.bool_:
        raise ValidationFailure(
            "mask must be a boolean array",
            {"field": "mask", "dtype": str(mask.dtype)},
        )
    if mask.shape != (batch, seq):
        raise ValidationFailure(
            "mask must have shape [batch, seq]",
            {
                "field": "mask",
                "shape": [int(size) for size in mask.shape],
                "expected": [batch, seq],
            },
        )
    if not bool(mask.any()):
        raise ValidationFailure(
            "mask must mark at least one position as valid",
            {"field": "mask", "shape": [batch, seq]},
        )
    return mask


def _require_strategy(strategy: PositionStrategy | str) -> PositionStrategy:
    """Resolve a strategy supplied either as the enum or as its string value."""
    if isinstance(strategy, PositionStrategy):
        return strategy
    if isinstance(strategy, str):
        try:
            return PositionStrategy(strategy)
        except ValueError as exc:
            raise ValidationFailure(
                "strategy must be one of last, mean, all, slice",
                {"field": "strategy", "value": strategy},
            ) from exc
    raise ValidationFailure(
        "strategy must be a PositionStrategy or its string value",
        {"field": "strategy", "value_type": type(strategy).__name__},
    )


def _reject_window(start: int | None, end: int | None, *, strategy: PositionStrategy) -> None:
    """Reject ``start``/``end`` for strategies that do not define a window."""
    if start is not None or end is not None:
        raise ValidationFailure(
            "start/end are only valid for the SLICE strategy",
            {
                "field": "start" if start is not None else "end",
                "strategy": strategy.value,
            },
        )


def _require_window(start: int | None, end: int | None, *, seq: int) -> tuple[int, int]:
    """Resolve and validate the half-open ``[start, end)`` window."""
    resolved_start = 0 if start is None else _require_index(start, field="start")
    resolved_end = seq if end is None else _require_index(end, field="end")
    if resolved_start < 0 or resolved_start >= seq:
        raise ValidationFailure(
            "start must satisfy 0 <= start < seq",
            {"field": "start", "start": resolved_start, "seq": seq},
        )
    if resolved_end <= resolved_start or resolved_end > seq:
        raise ValidationFailure(
            "end must satisfy start < end <= seq",
            {"field": "end", "start": resolved_start, "end": resolved_end, "seq": seq},
        )
    return resolved_start, resolved_end


def _require_index(value: object, *, field: str) -> int:
    """Return ``value`` as an ``int``, rejecting booleans and non-integral numbers.

    ``value`` is typed ``object`` so the boundary rejection is modelled as reachable code even
    though the public annotation promises an ``int``.
    """
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValidationFailure(
            f"{field} must be an integer index",
            {"field": field, "value_type": type(value).__name__},
        )
    return int(value)
