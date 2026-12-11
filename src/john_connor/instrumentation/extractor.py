"""Deterministic extraction of latent representations from a model provider.

The extractor is the only place where a forward pass becomes a *representation*: it chooses the
layer, applies the declared position strategy, rejects non-finite activations, computes the
statistics that travel with the artifact, and returns a frozen descriptor (with owned value copies)
the persistence layer can serialize. It holds no model, no session and no cache of its own - it
delegates every forward pass to the injected
:class:`~john_connor.models.provider.ModelProvider` and converts the result to owned float32 NumPy
arrays.

Contracts enforced here (SPEC REQ-12/REQ-14, ARCHITECTURE section 2.3)
---------------------------------------------------------------------
* ``layer`` satisfies ``0 <= layer <= provider.num_layers``; layer ``0`` is the embedding output
  (``transformers`` prepends it to the per-layer hidden states).
* Position strategies are declared, never inferred: ``last``, ``mean``, ``all`` and
  ``slice:start:end``. The reduction itself is delegated to
  :func:`john_connor.instrumentation.positions.select_positions`, which owns the one authoritative
  semantics for the sequence axis (``last``/``mean``/``slice`` pool to ``[batch, hidden]``, ``all``
  keeps ``[batch, sequence, hidden]``); the extractor records the declared bounds with the capture.
* Non-finite activations, empty sequences, a drifted hidden width and a mismatched hidden-state
  count raise :class:`CaptureError`; nothing is returned, stored, or silently truncated.
* Sequence and batch ceilings raise :class:`~john_connor.core.errors.ResourceLimitError` *before*
  any forward pass.

Determinism (REQ-11) comes from the provider; the extractor adds none of its own randomness and
never mutates the arrays a provider returns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from john_connor.core.errors import JCError, ResourceLimitError, ValidationFailure
from john_connor.instrumentation.positions import PositionStrategy, select_positions
from john_connor.models.provider import (
    MAX_BATCH_SIZE,
    MAX_SEQUENCE_LENGTH,
    ForwardResult,
    ModelProvider,
)
from john_connor.representations.entity import RepresentationStats

__all__ = [
    "MAX_BATCH_SIZE",
    "MAX_SEQUENCE_LENGTH",
    "CaptureError",
    "CapturedRepresentation",
    "RepresentationExtractor",
    "compute_stats",
]

#: Pin ``capture`` inputs to ``[batch, sequence]``; a rank-n tensor has no position strategy.
_INPUT_RANK: Final[int] = 2

#: Hidden-state tensors are ``[batch, sequence, hidden]``.
_HIDDEN_RANK: Final[int] = 3


class CaptureError(ValidationFailure):
    """A capture violated a hard representation invariant (SPEC REQ-14).

    Defined here because the capture invariants (finite activations, non-empty sequence, layer and
    width drift) belong to the instrumentation boundary that observes them; ``CaptureError`` is part
    of the stable error catalogue like every other :class:`JCError`.
    """

    code = "jc.capture.failed"
    http_status = 422
    title = "Capture Failed"


@dataclass(frozen=True, slots=True)
class CapturedRepresentation:
    """One capture: owned values, provenance of the reduction, and measured statistics.

    ``values`` is an owned, C-contiguous float32 array (never a view into provider storage). The
    shape follows the strategy - ``[batch, hidden]`` for the pooling strategies ``last``/``mean``/
    ``slice`` and ``[batch, sequence, hidden]`` for ``all`` - and is exposed as :attr:`shape` so the
    record cannot disagree with the tensor. ``start``/``end`` record the declared window for
    ``slice`` and are ``None`` otherwise.
    """

    values: NDArray[np.float32]
    layer: int
    strategy: PositionStrategy
    stats: RepresentationStats
    model_id: str
    hidden_size: int
    start: int | None = None
    end: int | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the captured tensor, in row-major order."""
        return tuple(int(dimension) for dimension in self.values.shape)

    @property
    def dtype(self) -> str:
        """Representation dtype (always ``float32``; the platform casts at the boundary)."""
        return "float32"

    @property
    def element_count(self) -> int:
        """Number of scalar elements in the captured tensor."""
        return int(self.values.size)


def compute_stats(values: NDArray[np.float32]) -> RepresentationStats:
    """Return mean/std/L2-norm/min/max/finite-fraction for a captured tensor.

    Statistics are accumulated in float64 and reported as Python floats, so the same bytes always
    produce the same record on the same host. A non-finite element is a hard error rather than a
    ``nan`` stat: a capture that cannot be described is not a capture.

    Raises:
        CaptureError: The array is empty or contains a non-finite value.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise CaptureError(
            "cannot compute statistics for an empty representation",
            {"reason": "EMPTY_REPRESENTATION", "shape": list(array.shape)},
        )
    finite = np.isfinite(array)
    finite_count = int(finite.sum())
    if finite_count != array.size:
        raise CaptureError(
            "representation contains non-finite values",
            {
                "reason": "NON_FINITE_ACTIVATION",
                "non_finite_count": int(array.size - finite_count),
                "elements": int(array.size),
            },
        )
    flattened = array.reshape(-1)
    return RepresentationStats(
        mean=float(array.mean()),
        std=float(array.std()),
        norm=float(np.linalg.norm(flattened)),
        min=float(array.min()),
        max=float(array.max()),
        finite_fraction=float(finite_count / array.size),
    )


class RepresentationExtractor:
    """Apply a declared position strategy to one layer of an injected model provider.

    Args:
        provider: Any loaded/unloadable :class:`ModelProvider`. The extractor never loads or unloads
            it; lifecycle belongs to the caller.
        max_batch_size: Batch ceiling, clamped by :data:`MAX_BATCH_SIZE`.
        max_sequence_length: Sequence ceiling, clamped by :data:`MAX_SEQUENCE_LENGTH` and by the
            provider's own declared ceiling when it exposes one.
    """

    def __init__(
        self,
        provider: ModelProvider,
        *,
        max_batch_size: int = MAX_BATCH_SIZE,
        max_sequence_length: int = MAX_SEQUENCE_LENGTH,
    ) -> None:
        if provider is None:
            raise ValidationFailure("extractor requires a model provider", {"field": "provider"})
        for attribute in ("forward", "num_layers", "hidden_size", "vocab_size", "model_id"):
            if not hasattr(provider, attribute):
                raise ValidationFailure(
                    "provider does not implement the ModelProvider contract",
                    {"field": "provider", "missing": attribute},
                )
        self._provider = provider
        self._max_batch_size = _require_bounded_int(
            max_batch_size, field="max_batch_size", minimum=1, maximum=MAX_BATCH_SIZE
        )
        requested_sequence = _require_bounded_int(
            max_sequence_length,
            field="max_sequence_length",
            minimum=1,
            maximum=MAX_SEQUENCE_LENGTH,
        )
        provider_cap = getattr(provider, "max_sequence_length", None)
        if provider_cap is not None:
            declared = _require_bounded_int(
                provider_cap,
                field="provider.max_sequence_length",
                minimum=1,
                maximum=MAX_SEQUENCE_LENGTH,
            )
            if requested_sequence > declared:
                raise ValidationFailure(
                    "max_sequence_length exceeds the provider's declared ceiling",
                    {
                        "field": "max_sequence_length",
                        "requested": requested_sequence,
                        "provider_max_sequence_length": declared,
                    },
                )
        self._max_sequence_length = requested_sequence

    @property
    def provider(self) -> ModelProvider:
        """The provider this extractor reads from."""
        return self._provider

    @property
    def max_batch_size(self) -> int:
        """Enforced batch ceiling."""
        return self._max_batch_size

    @property
    def max_sequence_length(self) -> int:
        """Enforced sequence ceiling."""
        return self._max_sequence_length

    def capture(
        self,
        input_ids: NDArray[Any],
        *,
        layer: int,
        strategy: PositionStrategy,
        start: int | None = None,
        end: int | None = None,
    ) -> CapturedRepresentation:
        """Capture one layer under one position strategy.

        Args:
            input_ids: Integer array of shape ``[batch, sequence]``.
            layer: Hidden-state index, ``0 <= layer <= provider.num_layers``.
            strategy: Declared position strategy.
            start: Inclusive slice start (only with ``strategy=slice``).
            end: Exclusive slice end (only with ``strategy=slice``).

        Returns:
            A :class:`CapturedRepresentation` with owned float32 values and measured statistics.
            Pooling strategies yield ``[batch, hidden]``; ``all`` yields ``[batch, sequence,
            hidden]``. Nothing is truncated and no partial representation is ever returned.

        Raises:
            ResourceLimitError: Batch or sequence exceeds the enforced ceiling.
            ValidationFailure: Malformed ids, an out-of-range layer, or bounds supplied for a
                non-slice strategy.
            CaptureError: Empty sequence, dimension/count drift, or a non-finite activation.
        """
        ids = self._normalize_input_ids(input_ids)
        sequence = int(ids.shape[1])
        validated_layer = self._require_layer(layer)
        validated_strategy = _require_strategy(strategy)
        bounds = _require_bounds(validated_strategy, start=start, end=end, sequence=sequence)
        result = self._run_forward(ids)
        hidden = self._select_hidden(result, validated_layer, ids)
        # REQ-14: a non-finite activation is a hard capture failure, never a stored statistic. The
        # check precedes the reduction so the error is a CaptureError with the capture context.
        finite_count = int(np.isfinite(hidden).sum())
        if finite_count != hidden.size:
            raise CaptureError(
                "captured representation contains non-finite activations",
                {
                    "reason": "NON_FINITE_ACTIVATION",
                    "model_id": self._provider.model_id,
                    "layer": validated_layer,
                    "strategy": validated_strategy.value,
                    "non_finite_count": int(hidden.size - finite_count),
                    "elements": int(hidden.size),
                },
            )
        selection = select_positions(
            hidden,
            validated_strategy,
            start=bounds[0] if bounds is not None else None,
            end=bounds[1] if bounds is not None else None,
        )
        values = np.array(selection.values, dtype=np.float32, order="C", copy=True)
        return CapturedRepresentation(
            values=values,
            layer=validated_layer,
            strategy=validated_strategy,
            stats=compute_stats(values),
            model_id=self._provider.model_id,
            hidden_size=self._provider.hidden_size,
            start=bounds[0] if bounds is not None else None,
            end=bounds[1] if bounds is not None else None,
        )

    def capture_with_stats(
        self,
        input_ids: NDArray[Any],
        *,
        layer: int,
        strategy: PositionStrategy,
        start: int | None = None,
        end: int | None = None,
    ) -> tuple[NDArray[np.float32], RepresentationStats]:
        """Capture and return ``(values, stats)`` for callers that only need the payload header."""
        captured = self.capture(input_ids, layer=layer, strategy=strategy, start=start, end=end)
        return captured.values, captured.stats

    def extract_embeddings(self, input_ids: NDArray[Any]) -> NDArray[np.float32]:
        """Return the embedding-layer activations (layer ``0``) for every position."""
        captured = self.capture(input_ids, layer=0, strategy=PositionStrategy.ALL)
        return captured.values

    def capture_batch(
        self,
        batch: Sequence[NDArray[Any] | Sequence[int]],
        *,
        layer: int,
        strategy: PositionStrategy,
        start: int | None = None,
        end: int | None = None,
    ) -> list[CapturedRepresentation]:
        """Capture several token sequences in one forward pass.

        Every row must have the same length: padding would change the mean/last semantics and is
        therefore refused rather than invented. Statistics are computed per row, not over the batch.
        """
        rows = list(batch)
        if not rows:
            raise ValidationFailure(
                "capture_batch requires at least one token sequence",
                {"field": "batch", "length": 0},
            )
        if len(rows) > self._max_batch_size:
            raise ResourceLimitError(
                "capture_batch exceeds the configured batch ceiling",
                {
                    "field": "batch",
                    "batch": len(rows),
                    "max_batch_size": self._max_batch_size,
                    "reason": "BATCH_LIMIT_EXCEEDED",
                },
            )
        normalized = [_require_token_row(row, index=index) for index, row in enumerate(rows)]
        lengths = {int(row.shape[0]) for row in normalized}
        if len(lengths) != 1:
            raise ValidationFailure(
                "capture_batch rows must share one sequence length (no implicit padding)",
                {"field": "batch", "lengths": sorted(lengths)},
            )
        stacked = np.stack(normalized).astype(np.int64, copy=False)
        captured = self.capture(stacked, layer=layer, strategy=strategy, start=start, end=end)
        results: list[CapturedRepresentation] = []
        for index in range(len(normalized)):
            values = np.array(captured.values[index], dtype=np.float32, order="C", copy=True)
            results.append(
                CapturedRepresentation(
                    values=values,
                    layer=captured.layer,
                    strategy=captured.strategy,
                    stats=compute_stats(values),
                    model_id=captured.model_id,
                    hidden_size=captured.hidden_size,
                    start=captured.start,
                    end=captured.end,
                )
            )
        return results

    # ------------------------------------------------------------------ internals
    def _normalize_input_ids(self, input_ids: NDArray[Any]) -> NDArray[np.int64]:
        if not isinstance(input_ids, np.ndarray):
            raise ValidationFailure(
                "input_ids must be a NumPy array of token ids",
                {"field": "input_ids", "value_type": type(input_ids).__name__},
            )
        if input_ids.ndim != _INPUT_RANK:
            raise ValidationFailure(
                "input_ids must have shape [batch, sequence]",
                {"field": "input_ids", "ndim": int(input_ids.ndim)},
            )
        if input_ids.dtype.kind not in ("i", "u"):
            raise ValidationFailure(
                "input_ids must use an integer dtype",
                {"field": "input_ids", "dtype": str(input_ids.dtype)},
            )
        batch, sequence = (int(dimension) for dimension in input_ids.shape)
        if batch < 1 or batch > self._max_batch_size:
            raise ResourceLimitError(
                "input_ids batch exceeds the configured capture ceiling",
                {
                    "field": "input_ids",
                    "batch": batch,
                    "max_batch_size": self._max_batch_size,
                    "reason": "BATCH_LIMIT_EXCEEDED",
                },
            )
        if sequence < 1:
            raise CaptureError(
                "capture requires a non-empty token sequence",
                {"field": "input_ids", "sequence": sequence, "reason": "EMPTY_SEQUENCE"},
            )
        if sequence > self._max_sequence_length:
            raise ResourceLimitError(
                "input_ids sequence exceeds the configured capture ceiling",
                {
                    "field": "input_ids",
                    "sequence": sequence,
                    "max_sequence_length": self._max_sequence_length,
                    "reason": "SEQUENCE_LIMIT_EXCEEDED",
                },
            )
        minimum = int(input_ids.min())
        maximum = int(input_ids.max())
        if minimum < 0 or maximum >= self._provider.vocab_size:
            raise ValidationFailure(
                "input_ids contain a token id outside the model vocabulary",
                {
                    "field": "input_ids",
                    "min": minimum,
                    "max": maximum,
                    "vocab_size": self._provider.vocab_size,
                },
            )
        return np.ascontiguousarray(input_ids, dtype=np.int64)

    def _require_layer(self, layer: int) -> int:
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise ValidationFailure(
                "layer must be an integer hidden-state index",
                {"field": "layer", "value_type": type(layer).__name__},
            )
        if layer < 0 or layer > self._provider.num_layers:
            raise ValidationFailure(
                "layer must satisfy 0 <= layer <= provider.num_layers",
                {
                    "field": "layer",
                    "value": layer,
                    "num_layers": self._provider.num_layers,
                },
            )
        return layer

    def _run_forward(self, ids: NDArray[np.int64]) -> ForwardResult:
        try:
            result = self._provider.forward(ids)
        except JCError:
            raise
        except Exception as exc:
            raise CaptureError(
                "the provider forward pass failed during capture",
                {
                    "reason": "FORWARD_FAILED",
                    "model_id": self._provider.model_id,
                    "exception": type(exc).__name__,
                },
            ) from exc
        if not isinstance(result, ForwardResult):
            raise CaptureError(
                "provider returned an object that is not a ForwardResult",
                {
                    "reason": "FORWARD_RESULT_INVALID",
                    "model_id": self._provider.model_id,
                    "value_type": type(result).__name__,
                },
            )
        return result

    def _select_hidden(
        self, result: ForwardResult, layer: int, ids: NDArray[np.int64]
    ) -> NDArray[np.float32]:
        expected_count = self._provider.num_layers + 1
        if result.num_hidden_states != expected_count:
            raise CaptureError(
                "provider hidden-state count disagrees with the declared architecture",
                {
                    "reason": "HIDDEN_STATE_COUNT_DRIFT",
                    "model_id": self._provider.model_id,
                    "hidden_states": result.num_hidden_states,
                    "expected": expected_count,
                },
            )
        batch, sequence = (int(dimension) for dimension in ids.shape)
        if result.sequence_length != sequence:
            raise CaptureError(
                "provider sequence length disagrees with the capture request",
                {
                    "reason": "SEQUENCE_LENGTH_DRIFT",
                    "model_id": self._provider.model_id,
                    "sequence_length": result.sequence_length,
                    "requested": sequence,
                },
            )
        expected_shape = (batch, sequence, self._provider.hidden_size)
        for index, state in enumerate(result.hidden_states):
            if state.dtype != np.float32:
                raise CaptureError(
                    "provider hidden state is not float32",
                    {
                        "reason": "DTYPE_DRIFT",
                        "model_id": self._provider.model_id,
                        "layer": index,
                        "dtype": str(state.dtype),
                    },
                )
            if state.shape != expected_shape:
                raise CaptureError(
                    "provider hidden state disagrees with the declared architecture width",
                    {
                        "reason": "HIDDEN_STATE_SHAPE_DRIFT",
                        "model_id": self._provider.model_id,
                        "layer": index,
                        "shape": list(state.shape),
                        "expected": list(expected_shape),
                    },
                )
        hidden = np.asarray(result.hidden_states[layer], dtype=np.float32)
        if hidden.ndim != _HIDDEN_RANK:
            raise CaptureError(
                "hidden state must have shape [batch, sequence, hidden]",
                {
                    "reason": "HIDDEN_STATE_SHAPE_DRIFT",
                    "model_id": self._provider.model_id,
                    "layer": layer,
                    "ndim": int(hidden.ndim),
                },
            )
        return hidden


def _require_strategy(strategy: PositionStrategy | str) -> PositionStrategy:
    if isinstance(strategy, PositionStrategy):
        return strategy
    if isinstance(strategy, str):
        try:
            return PositionStrategy(strategy)
        except ValueError as exc:
            raise ValidationFailure(
                "position strategy must be one of last, mean, all, slice",
                {
                    "field": "strategy",
                    "value": strategy,
                    "supported": [member.value for member in PositionStrategy],
                },
            ) from exc
    raise ValidationFailure(
        "position strategy must be a PositionStrategy value",
        {"field": "strategy", "value_type": type(strategy).__name__},
    )


def _require_bounds(
    strategy: PositionStrategy,
    *,
    start: int | None,
    end: int | None,
    sequence: int,
) -> tuple[int, int] | None:
    if strategy is not PositionStrategy.SLICE:
        if start is not None or end is not None:
            raise ValidationFailure(
                "start/end bounds are only valid with the slice position strategy",
                {"field": "start", "strategy": strategy.value},
            )
        return None
    if isinstance(start, bool) or not isinstance(start, int):
        raise ValidationFailure(
            "slice strategy requires an integer start",
            {"field": "start", "value_type": type(start).__name__},
        )
    if isinstance(end, bool) or not isinstance(end, int):
        raise ValidationFailure(
            "slice strategy requires an integer end",
            {"field": "end", "value_type": type(end).__name__},
        )
    if start < 0 or end > sequence or start >= end:
        raise ValidationFailure(
            "slice bounds must satisfy 0 <= start < end <= sequence",
            {
                "field": "slice",
                "start": start,
                "end": end,
                "sequence": sequence,
            },
        )
    return (start, end)


def _require_bounded_int(value: object, *, field: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    if value < minimum or value > maximum:
        raise ValidationFailure(
            f"{field} must be between {minimum} and {maximum}",
            {"field": field, "value": value, "min": minimum, "max": maximum},
        )
    return value


def _require_token_row(row: NDArray[Any] | Sequence[int], *, index: int) -> NDArray[np.int64]:
    array = np.asarray(row)
    if array.ndim != 1:
        raise ValidationFailure(
            "every capture_batch row must be one-dimensional",
            {"field": "batch", "index": index, "ndim": int(array.ndim)},
        )
    if array.dtype.kind not in ("i", "u"):
        raise ValidationFailure(
            "every capture_batch row must use an integer dtype",
            {"field": "batch", "index": index, "dtype": str(array.dtype)},
        )
    return np.ascontiguousarray(array, dtype=np.int64)
