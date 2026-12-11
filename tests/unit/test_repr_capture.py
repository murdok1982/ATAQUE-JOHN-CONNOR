"""Representation capture, position strategies and reversible hooks (JC-031/JC-032).

Fast section: a scripted provider replays hand-written hidden states, so every reduced value is
asserted exactly rather than approximately, and every rejection path (layer bounds, sequence and
batch ceilings, empty sequences, non-finite activations, dimension/count drift) is exercised without
touching ``torch`` or a checkpoint.

Hook section: reversibility is proven by attribute identity, restore runs even when the instrumented
body raises, one hostile target cannot keep the rest patched, and a hooked forward pass leaves the
weights bit-identical.

Slow section: the AC-10 node ``test_capture_contract_moe_v7_layer2`` loads the real ``moe_v7``
subject on CPU (skipped only when the checkpoint is absent) and captures layer 2 for
``b"john connor"``: shape ``[1, 11, 64]``, dtype ``float32``, all finite, exactly 3 hidden states
of width 64.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from john_connor.core.errors import ResourceLimitError, ValidationFailure
from john_connor.instrumentation.extractor import (
    CapturedRepresentation,
    CaptureError,
    RepresentationExtractor,
    compute_stats,
)
from john_connor.instrumentation.hooks import (
    HookRestoreError,
    ReversibleHooks,
)
from john_connor.models.provider import (
    MAX_SEQUENCE_LENGTH,
    ForwardResult,
    LocalTransformerProvider,
)
from john_connor.representations.entity import PositionStrategy

pytestmark = pytest.mark.unit

REAL_MODEL_ROOT = Path("/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints")
REAL_MOE_V7 = REAL_MODEL_ROOT / "moe_v7"
REAL_TOKEN_BYTES = b"john connor"

#: Layer 0 (embedding) and layer 1 (single transformer block) of the scripted provider: a
#: ``[1, 3, 2]`` tensor each, so last/mean/all/slice can all be asserted exactly.
LAYER0 = np.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=np.float32)
LAYER1 = np.array([[[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]], dtype=np.float32)


def _ids(sequence: int) -> np.ndarray[Any, Any]:
    return np.arange(sequence, dtype=np.int64).reshape(1, -1)


def _token_ids(text: bytes = REAL_TOKEN_BYTES) -> np.ndarray[Any, Any]:
    return np.frombuffer(text, dtype=np.uint8).astype(np.int64).reshape(1, -1)


class ScriptedProvider:
    """Deterministic provider replaying fixed hidden states and counting forward calls."""

    model_id = "scripted-moe"

    def __init__(
        self,
        hidden_states: tuple[np.ndarray[Any, Any], ...],
        *,
        vocab_size: int = 16,
        reported_num_layers: int | None = None,
        reported_hidden_size: int | None = None,
        max_sequence_length: int | None = None,
    ) -> None:
        self._states = tuple(
            np.array(state, dtype=np.float32, copy=True) for state in hidden_states
        )
        if not self._states:
            raise ValueError("scripted provider needs at least one hidden state")
        self._vocab_size = vocab_size
        self._reported_num_layers = reported_num_layers
        self._reported_hidden_size = reported_hidden_size
        self._max_sequence_length = max_sequence_length
        self._loaded = True
        self.forward_calls = 0

    @property
    def num_layers(self) -> int:
        if self._reported_num_layers is not None:
            return self._reported_num_layers
        return len(self._states) - 1

    @property
    def hidden_size(self) -> int:
        if self._reported_hidden_size is not None:
            return self._reported_hidden_size
        return int(self._states[0].shape[2])

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def max_sequence_length(self) -> int | None:
        return self._max_sequence_length

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def snapshot(self) -> tuple[np.ndarray[Any, Any], ...]:
        return tuple(state.copy() for state in self._states)

    def forward(self, input_ids: np.ndarray[Any, Any]) -> ForwardResult:
        self.forward_calls += 1
        ids = np.asarray(input_ids, dtype=np.int64)
        batch, sequence = ids.shape
        states = tuple(
            np.array(np.broadcast_to(state, (batch, sequence, state.shape[2])), dtype=np.float32)
            for state in self._states
        )
        logits = np.zeros((batch, sequence, self._vocab_size), dtype=np.float32)
        return ForwardResult(hidden_states=states, logits=logits, sequence_length=sequence)


def _scripted(**kwargs: Any) -> ScriptedProvider:
    return ScriptedProvider((LAYER0, LAYER1), **kwargs)


# --------------------------------------------------------------------------- position strategies


@pytest.mark.parametrize(
    ("strategy", "bounds", "expected"),
    [
        (
            PositionStrategy.LAST,
            {},
            np.array([[50.0, 60.0]], dtype=np.float32),
        ),
        (
            PositionStrategy.MEAN,
            {},
            np.array([[30.0, 40.0]], dtype=np.float32),
        ),
        (
            PositionStrategy.ALL,
            {},
            np.array([[[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]], dtype=np.float32),
        ),
        (
            PositionStrategy.SLICE,
            {"start": 0, "end": 2},
            np.array([[20.0, 30.0]], dtype=np.float32),
        ),
        (
            PositionStrategy.SLICE,
            {"start": 1, "end": 3},
            np.array([[40.0, 50.0]], dtype=np.float32),
        ),
    ],
)
def test_position_strategies_reduce_exactly(
    strategy: PositionStrategy, bounds: dict[str, int], expected: np.ndarray[Any, Any]
) -> None:
    extractor = RepresentationExtractor(_scripted())
    captured = extractor.capture(_ids(3), layer=1, strategy=strategy, **bounds)
    assert isinstance(captured, CapturedRepresentation)
    assert captured.values.dtype == np.float32
    assert np.array_equal(captured.values, expected)
    assert captured.shape == expected.shape
    assert captured.strategy is strategy
    assert captured.layer == 1
    assert captured.model_id == "scripted-moe"
    assert captured.hidden_size == 2


def test_mean_strategy_uses_the_sequence_axis_only() -> None:
    extractor = RepresentationExtractor(_scripted())
    captured = extractor.capture(_ids(3), layer=0, strategy=PositionStrategy.MEAN)
    assert captured.shape == (1, 2)
    assert captured.values.tolist() == [[3.0, 4.0]]


def test_capture_reports_measured_statistics() -> None:
    extractor = RepresentationExtractor(_scripted())
    captured = extractor.capture(_ids(3), layer=1, strategy=PositionStrategy.MEAN)
    values = captured.values.astype(np.float64)
    flattened = values.reshape(-1)
    assert captured.stats.mean == pytest.approx(float(values.mean()))
    assert captured.stats.std == pytest.approx(float(values.std()))
    assert captured.stats.norm == pytest.approx(float(np.linalg.norm(flattened)))
    assert captured.stats.min == pytest.approx(30.0)
    assert captured.stats.max == pytest.approx(40.0)
    assert captured.stats.finite_fraction == 1.0
    assert captured.element_count == 2
    assert captured.dtype == "float32"
    assert captured.start is None
    assert captured.end is None


def test_capture_with_stats_matches_capture() -> None:
    extractor = RepresentationExtractor(_scripted())
    values, stats = extractor.capture_with_stats(
        _ids(3), layer=1, strategy=PositionStrategy.SLICE, start=0, end=2
    )
    captured = extractor.capture(_ids(3), layer=1, strategy=PositionStrategy.SLICE, start=0, end=2)
    assert np.array_equal(values, captured.values)
    assert stats == captured.stats
    assert np.array_equal(values, np.array([[20.0, 30.0]], dtype=np.float32))


def test_extract_embeddings_returns_layer_zero() -> None:
    extractor = RepresentationExtractor(_scripted())
    embeddings = extractor.extract_embeddings(_ids(3))
    assert np.array_equal(embeddings, LAYER0)
    assert embeddings.shape == (1, 3, 2)


def test_compute_stats_rejects_empty_and_non_finite() -> None:
    with pytest.raises(CaptureError):
        compute_stats(np.zeros((0, 2), dtype=np.float32))
    poisoned = np.zeros((1, 2), dtype=np.float32)
    poisoned[0, 1] = np.nan
    with pytest.raises(CaptureError) as failure:
        compute_stats(poisoned)
    assert failure.value.details.get("reason") == "NON_FINITE_ACTIVATION"


# --------------------------------------------------------------------------- input and layer gates


@pytest.mark.parametrize("layer", [0, 1])
def test_layer_bounds_include_embeddings_and_last_layer(layer: int) -> None:
    extractor = RepresentationExtractor(_scripted())
    captured = extractor.capture(_ids(3), layer=layer, strategy=PositionStrategy.LAST)
    assert captured.layer == layer


@pytest.mark.parametrize("layer", [-1, 2, 99])
def test_layer_out_of_range_is_rejected(layer: int) -> None:
    extractor = RepresentationExtractor(_scripted())
    with pytest.raises(ValidationFailure) as failure:
        extractor.capture(_ids(3), layer=layer, strategy=PositionStrategy.LAST)
    assert failure.value.details.get("field") == "layer"


@pytest.mark.parametrize("layer", [True, 1.0, "1"])
def test_layer_must_be_an_integer(layer: object) -> None:
    extractor = RepresentationExtractor(_scripted())
    with pytest.raises(ValidationFailure):
        extractor.capture(_ids(3), layer=layer, strategy=PositionStrategy.LAST)  # type: ignore[arg-type]


def test_sequence_cap_is_enforced_before_the_forward_pass() -> None:
    provider = _scripted(max_sequence_length=8)
    extractor = RepresentationExtractor(provider, max_sequence_length=4)
    with pytest.raises(ResourceLimitError) as failure:
        extractor.capture(_ids(5), layer=0, strategy=PositionStrategy.ALL)
    assert failure.value.details.get("reason") == "SEQUENCE_LIMIT_EXCEEDED"
    assert provider.forward_calls == 0


def test_batch_cap_is_enforced_before_the_forward_pass() -> None:
    provider = _scripted()
    extractor = RepresentationExtractor(provider, max_batch_size=2)
    with pytest.raises(ResourceLimitError) as failure:
        extractor.capture(_ids(3).repeat(3, axis=0), layer=0, strategy=PositionStrategy.ALL)
    assert failure.value.details.get("reason") == "BATCH_LIMIT_EXCEEDED"
    assert provider.forward_calls == 0


def test_empty_sequence_is_a_capture_error() -> None:
    provider = _scripted()
    extractor = RepresentationExtractor(provider)
    with pytest.raises(CaptureError) as failure:
        extractor.capture(np.zeros((1, 0), dtype=np.int64), layer=0, strategy=PositionStrategy.ALL)
    assert failure.value.details.get("reason") == "EMPTY_SEQUENCE"
    assert provider.forward_calls == 0


def test_out_of_vocabulary_ids_are_rejected() -> None:
    extractor = RepresentationExtractor(_scripted(vocab_size=8))
    with pytest.raises(ValidationFailure):
        extractor.capture(
            np.array([[0, 8]], dtype=np.int64), layer=0, strategy=PositionStrategy.LAST
        )
    with pytest.raises(ValidationFailure):
        extractor.capture(
            np.array([[-1, 2]], dtype=np.int64), layer=0, strategy=PositionStrategy.LAST
        )


def test_malformed_input_ids_are_rejected() -> None:
    extractor = RepresentationExtractor(_scripted())
    with pytest.raises(ValidationFailure):
        extractor.capture([0, 1, 2], layer=0, strategy=PositionStrategy.ALL)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        extractor.capture(
            np.array([0, 1, 2], dtype=np.int64), layer=0, strategy=PositionStrategy.ALL
        )
    with pytest.raises(ValidationFailure):
        extractor.capture(
            np.array([[0.0, 1.0]], dtype=np.float32), layer=0, strategy=PositionStrategy.ALL
        )


def test_strategy_accepts_its_textual_value_and_rejects_unknown_values() -> None:
    extractor = RepresentationExtractor(_scripted())
    textual = extractor.capture(_ids(3), layer=1, strategy="mean")  # type: ignore[arg-type]
    assert textual.strategy is PositionStrategy.MEAN
    assert textual.values.tolist() == [[30.0, 40.0]]
    with pytest.raises(ValidationFailure):
        extractor.capture(_ids(3), layer=1, strategy="top")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        extractor.capture(_ids(3), layer=1, strategy=object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("start", "end"),
    [(None, 2), (0, None), (1, 1), (2, 1), (-1, 2), (0, 4)],
)
def test_slice_bounds_are_validated(start: int | None, end: int | None) -> None:
    extractor = RepresentationExtractor(_scripted())
    with pytest.raises(ValidationFailure):
        extractor.capture(_ids(3), layer=1, strategy=PositionStrategy.SLICE, start=start, end=end)


@pytest.mark.parametrize(
    "strategy", [PositionStrategy.LAST, PositionStrategy.MEAN, PositionStrategy.ALL]
)
def test_bounds_are_rejected_for_non_slice_strategies(strategy: PositionStrategy) -> None:
    extractor = RepresentationExtractor(_scripted())
    with pytest.raises(ValidationFailure):
        extractor.capture(_ids(3), layer=1, strategy=strategy, start=0, end=2)


# --------------------------------------------------------------------------- drift and non-finite


def test_non_finite_activations_are_rejected() -> None:
    poisoned = LAYER1.copy()
    poisoned[0, 1, 0] = np.inf
    provider = ScriptedProvider((LAYER0, poisoned))
    extractor = RepresentationExtractor(provider)
    with pytest.raises(CaptureError) as failure:
        extractor.capture(_ids(3), layer=1, strategy=PositionStrategy.ALL)
    assert failure.value.details.get("reason") == "NON_FINITE_ACTIVATION"
    assert failure.value.details.get("non_finite_count") == 1
    assert provider.forward_calls == 1


def test_hidden_state_count_drift_is_rejected() -> None:
    extractor = RepresentationExtractor(_scripted(reported_num_layers=2))
    with pytest.raises(CaptureError) as failure:
        extractor.capture(_ids(3), layer=0, strategy=PositionStrategy.ALL)
    assert failure.value.details.get("reason") == "HIDDEN_STATE_COUNT_DRIFT"


def test_hidden_state_width_drift_is_rejected() -> None:
    extractor = RepresentationExtractor(_scripted(reported_hidden_size=3))
    with pytest.raises(CaptureError) as failure:
        extractor.capture(_ids(3), layer=0, strategy=PositionStrategy.ALL)
    assert failure.value.details.get("reason") == "HIDDEN_STATE_SHAPE_DRIFT"


class _SequenceDriftProvider(ScriptedProvider):
    def forward(self, input_ids: np.ndarray[Any, Any]) -> ForwardResult:
        result = super().forward(input_ids)
        object.__setattr__(result, "sequence_length", 99)
        return result


def test_sequence_length_drift_is_rejected() -> None:
    extractor = RepresentationExtractor(_SequenceDriftProvider((LAYER0, LAYER1)))
    with pytest.raises(CaptureError) as failure:
        extractor.capture(_ids(3), layer=0, strategy=PositionStrategy.ALL)
    assert failure.value.details.get("reason") == "SEQUENCE_LENGTH_DRIFT"


class _ForeignResultProvider(ScriptedProvider):
    def forward(self, input_ids: np.ndarray[Any, Any]) -> ForwardResult:
        del input_ids
        return object()  # type: ignore[return-value]


def test_non_forward_result_is_rejected() -> None:
    extractor = RepresentationExtractor(_ForeignResultProvider((LAYER0, LAYER1)))
    with pytest.raises(CaptureError) as failure:
        extractor.capture(_ids(3), layer=0, strategy=PositionStrategy.ALL)
    assert failure.value.details.get("reason") == "FORWARD_RESULT_INVALID"


class _ExplodingProvider(ScriptedProvider):
    def forward(self, input_ids: np.ndarray[Any, Any]) -> ForwardResult:
        del input_ids
        raise RuntimeError("backend unavailable")


def test_backend_failure_is_wrapped_in_a_capture_error() -> None:
    extractor = RepresentationExtractor(_ExplodingProvider((LAYER0, LAYER1)))
    with pytest.raises(CaptureError) as failure:
        extractor.capture(_ids(3), layer=0, strategy=PositionStrategy.ALL)
    assert failure.value.details.get("reason") == "FORWARD_FAILED"


# --------------------------------------------------------------------------- batch capture


def test_capture_batch_returns_one_result_per_row() -> None:
    extractor = RepresentationExtractor(_scripted())
    rows = [np.array([0, 1, 2], dtype=np.int64), np.array([3, 4, 5], dtype=np.int64)]
    captured = extractor.capture_batch(rows, layer=1, strategy=PositionStrategy.ALL)
    assert len(captured) == 2
    assert captured[0].shape == (3, 2)
    assert captured[0].values[0].tolist() == [10.0, 20.0]
    assert captured[1].values[0].tolist() == [10.0, 20.0]
    assert captured[0].stats == compute_stats(captured[0].values)
    assert captured[1].stats == compute_stats(captured[1].values)


def test_capture_batch_rejects_ragged_rows() -> None:
    extractor = RepresentationExtractor(_scripted())
    with pytest.raises(ValidationFailure) as failure:
        extractor.capture_batch(
            [np.array([0, 1], dtype=np.int64), np.array([2], dtype=np.int64)],
            layer=1,
            strategy=PositionStrategy.ALL,
        )
    assert failure.value.details.get("field") == "batch"


def test_capture_batch_rejects_empty_and_oversized_batches() -> None:
    extractor = RepresentationExtractor(_scripted(), max_batch_size=2)
    with pytest.raises(ValidationFailure):
        extractor.capture_batch([], layer=1, strategy=PositionStrategy.ALL)
    with pytest.raises(ResourceLimitError):
        extractor.capture_batch(
            [np.array([0, 1, 2], dtype=np.int64)] * 3,
            layer=1,
            strategy=PositionStrategy.ALL,
        )


# --------------------------------------------------------------------------- constructor gates


def test_extractor_rejects_invalid_providers_and_caps() -> None:
    with pytest.raises(ValidationFailure):
        RepresentationExtractor(None)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        RepresentationExtractor(object())  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        RepresentationExtractor(_scripted(), max_batch_size=0)
    with pytest.raises(ValidationFailure):
        RepresentationExtractor(_scripted(), max_sequence_length=MAX_SEQUENCE_LENGTH + 1)


def test_extractor_cannot_exceed_the_provider_sequence_cap() -> None:
    provider = _scripted(max_sequence_length=8)
    with pytest.raises(ValidationFailure) as failure:
        RepresentationExtractor(provider, max_sequence_length=16)
    assert failure.value.details.get("field") == "max_sequence_length"
    extractor = RepresentationExtractor(provider, max_sequence_length=8)
    assert extractor.max_sequence_length == 8
    assert extractor.max_batch_size == 8


def test_capture_does_not_mutate_inputs_or_provider_states() -> None:
    provider = _scripted()
    snapshot = provider.snapshot()
    extractor = RepresentationExtractor(provider)
    ids = _ids(3)
    ids_before = ids.copy()
    extractor.capture(ids, layer=1, strategy=PositionStrategy.MEAN)
    assert np.array_equal(ids, ids_before)
    assert all(
        np.array_equal(actual, expected)
        for actual, expected in zip(provider.snapshot(), snapshot, strict=True)
    )


# --------------------------------------------------------------------------- reversible hooks


class _RecordingModule:
    def __init__(self, weights: list[float]) -> None:
        self.weights = np.array(weights, dtype=np.float32)
        self.calls = 0

    def forward(self, value: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        self.calls += 1
        return self.weights * value


def _passthrough(original: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return original(*args, **kwargs)


def test_hooks_restore_the_original_forward_exactly() -> None:
    module = _RecordingModule([1.0, 2.0])
    original = module.forward
    seen: list[np.ndarray[Any, Any]] = []

    def observer(original_forward: Callable[..., Any], value: np.ndarray[Any, Any]) -> Any:
        output = original_forward(value)
        seen.append(np.array(output, copy=True))
        return output

    hooks = ReversibleHooks()
    assert hooks.is_active is False
    with hooks:
        hooks.attach(module, "forward", observer)
        assert hooks.is_active is True
        assert hooks.attached == ((module, "forward"),)
        assert "forward" in vars(module)
        result = module.forward(np.array([3.0, 4.0], dtype=np.float32))
    assert result.tolist() == [3.0, 8.0]
    assert len(seen) == 1
    assert "forward" not in vars(module)
    assert module.forward.__func__ is original.__func__
    assert module.calls == 1
    assert hooks.is_active is False


def test_hooks_restore_an_instance_owned_attribute() -> None:
    class _HasHandler:
        def __init__(self) -> None:
            self.handler = lambda value: value * 2

    target = _HasHandler()
    original = target.handler
    hooks = ReversibleHooks()
    hooks.attach(target, "handler", lambda original_fn, value: original_fn(value) + 1)
    assert target.handler(2) == 5
    hooks.detach_all()
    assert target.handler is original
    assert target.handler(2) == 4
    hooks.detach_all()


def _instrument_then_fail(module: _RecordingModule, hooks: ReversibleHooks) -> None:
    """Attach a hook, run a forward pass and raise from inside the context manager body."""
    with hooks:
        hooks.attach(module, "forward", _passthrough)
        module.forward(np.array([1.0], dtype=np.float32))
        raise RuntimeError("boom")


def test_hooks_restore_even_when_the_body_raises() -> None:
    module = _RecordingModule([1.0])
    hooks = ReversibleHooks()
    with pytest.raises(RuntimeError, match="boom"):
        _instrument_then_fail(module, hooks)
    assert "forward" not in vars(module)
    assert hooks.is_active is False


def test_one_unrestorable_target_cannot_keep_the_others_patched() -> None:
    class _Stubborn:
        def forward(self, value: Any) -> Any:
            return value

        def __delattr__(self, name: str) -> None:
            raise AttributeError(f"{name} is frozen")

    stubborn = _Stubborn()
    module = _RecordingModule([1.0])
    hooks = ReversibleHooks()
    hooks.attach(stubborn, "forward", _passthrough)
    hooks.attach(module, "forward", _passthrough)
    with pytest.raises(HookRestoreError) as failure:
        hooks.detach_all()
    assert "forward" not in vars(module)
    assert hooks.is_active is False
    assert failure.value.details.get("failure_count") == 1
    failures = failure.value.details.get("failures")
    assert isinstance(failures, tuple)
    assert failures[0][0] == "forward"
    assert failures[0][1] == "_Stubborn"


def test_hooks_never_modify_weights_or_results() -> None:
    module = _RecordingModule([0.5, -1.5, 2.0])
    weights_before = module.weights.copy()
    value = np.array([2.0, 3.0, 4.0], dtype=np.float32)
    expected = module.forward(value)
    with ReversibleHooks() as hooks:
        hooks.attach(module, "forward", _passthrough)
        observed = module.forward(value)
    assert np.array_equal(observed, expected)
    assert np.array_equal(module.weights, weights_before)


def test_attach_rejects_invalid_targets_and_duplicates() -> None:
    module = _RecordingModule([1.0])
    hooks = ReversibleHooks()
    with pytest.raises(ValidationFailure):
        hooks.attach(None, "forward", _passthrough)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        hooks.attach(module, "missing", _passthrough)
    with pytest.raises(ValidationFailure):
        hooks.attach(module, "weights", _passthrough)
    with pytest.raises(ValidationFailure):
        hooks.attach(module, "forward", "not callable")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        hooks.attach(module, "", _passthrough)
    hooks.attach(module, "forward", _passthrough)
    with pytest.raises(ValidationFailure):
        hooks.attach(module, "forward", _passthrough)
    hooks.detach_all()
    assert hooks.is_active is False


# --------------------------------------------------------------------------- AC-10 (real subject)


@pytest.mark.slow
def test_capture_contract_moe_v7_layer2() -> None:
    """AC-10: layer 2 of ``moe_v7`` for ``b"john connor"`` is ``[1, 11, 64]`` float32 and finite."""
    if not REAL_MOE_V7.is_dir():
        pytest.skip(f"real subject checkpoint is absent: {REAL_MOE_V7}")

    with LocalTransformerProvider(REAL_MOE_V7, seed=0) as provider:
        extractor = RepresentationExtractor(provider)
        tokens = _token_ids()
        assert tokens.shape == (1, 11)

        captured = extractor.capture(tokens, layer=2, strategy=PositionStrategy.ALL)
        assert captured.shape == (1, 11, 64)
        assert captured.values.dtype == np.float32
        assert bool(np.isfinite(captured.values).all())
        assert captured.stats.finite_fraction == 1.0
        assert captured.model_id == "moe_v7"
        assert captured.hidden_size == 64
        assert captured.layer == 2
        assert captured.strategy is PositionStrategy.ALL
        assert captured.element_count == 11 * 64

        rerun = extractor.capture(tokens, layer=2, strategy=PositionStrategy.ALL)
        assert rerun.values.tobytes() == captured.values.tobytes()

        forward = provider.forward(tokens)
        assert forward.num_hidden_states == 3
        assert [state.shape for state in forward.hidden_states] == [
            (1, 11, 64),
            (1, 11, 64),
            (1, 11, 64),
        ]
        assert np.array_equal(forward.hidden_states[2], captured.values)

        last = extractor.capture(tokens, layer=2, strategy=PositionStrategy.LAST)
        assert last.shape == (1, 64)
        assert np.array_equal(last.values[0], captured.values[0, -1, :])

        mean = extractor.capture(tokens, layer=2, strategy=PositionStrategy.MEAN)
        assert mean.shape == (1, 64)
        assert np.allclose(
            mean.values[0], captured.values[0].astype(np.float64).mean(axis=0), atol=1e-6
        )

        sliced = extractor.capture(tokens, layer=2, strategy=PositionStrategy.SLICE, start=2, end=5)
        assert sliced.shape == (1, 64)
        assert np.allclose(
            sliced.values[0],
            captured.values[0, 2:5, :].astype(np.float64).mean(axis=0),
            atol=1e-6,
        )

        embeddings = extractor.extract_embeddings(tokens)
        assert embeddings.shape == (1, 11, 64)
        assert np.array_equal(embeddings, forward.hidden_states[0])
