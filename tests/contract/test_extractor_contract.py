"""Contract tests for ``RepresentationExtractor`` (JC-032, REQ-12/REQ-14, AC-10).

The contract is expressed as invariants over a deterministic in-process provider: identical requests
produce bit-identical bytes (twice, and across two fresh extractor/provider pairs), the extractor
never mutates the request or the provider, statistics always describe the returned bytes, a failed
capture yields no representation and leaves no observable state, the ceilings reject before a
forward pass, and the extractor never loads or unloads the provider it was given.

The slow test repeats the invariant set against the real ``moe_v7`` subject, skipped only when the
checkpoint is absent from this host.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from john_connor.core.errors import ResourceLimitError
from john_connor.instrumentation.extractor import (
    CaptureError,
    RepresentationExtractor,
)
from john_connor.models.provider import (
    MAX_SEQUENCE_LENGTH,
    ForwardResult,
    LocalTransformerProvider,
)
from john_connor.representations.entity import PositionStrategy

pytestmark = pytest.mark.contract

REAL_MODEL_ROOT = Path("/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints")
REAL_MOE_V7 = REAL_MODEL_ROOT / "moe_v7"
REAL_TOKEN_BYTES = b"john connor"

HIDDEN_SIZE = 4
NUM_LAYERS = 2
VOCAB_SIZE = 32
SEQUENCE = 5


def _token_ids(sequence: int = SEQUENCE) -> np.ndarray[Any, Any]:
    return np.arange(sequence, dtype=np.int64).reshape(1, -1)


def _real_token_ids() -> np.ndarray[Any, Any]:
    return np.frombuffer(REAL_TOKEN_BYTES, dtype=np.uint8).astype(np.int64).reshape(1, -1)


class DeterministicProvider:
    """Provider whose hidden states are a pure, seed-fixed function of the token ids."""

    model_id = "contract-moe"

    def __init__(
        self,
        *,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        vocab_size: int = VOCAB_SIZE,
        seed: int = 11,
    ) -> None:
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self._vocab_size = vocab_size
        rng = np.random.default_rng(seed)
        self._embedding = rng.standard_normal((vocab_size, hidden_size), dtype=np.float32)
        self._weights = tuple(
            rng.standard_normal((hidden_size, hidden_size), dtype=np.float32)
            for _ in range(num_layers)
        )
        self._biases = tuple(
            rng.standard_normal(hidden_size, dtype=np.float32) for _ in range(num_layers)
        )
        self._loaded = False
        self.load_calls = 0
        self.unload_calls = 0
        self.forward_calls = 0

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def max_sequence_length(self) -> int:
        return MAX_SEQUENCE_LENGTH

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self.load_calls += 1
        self._loaded = True

    def unload(self) -> None:
        self.unload_calls += 1
        self._loaded = False

    def forward(self, input_ids: np.ndarray[Any, Any]) -> ForwardResult:
        self.forward_calls += 1
        ids = np.asarray(input_ids, dtype=np.int64)
        batch, sequence = ids.shape
        current = np.array(self._embedding[ids], dtype=np.float32)
        states = [current]
        for weight, bias in zip(self._weights, self._biases, strict=True):
            current = np.tanh(current @ weight + bias).astype(np.float32)
            states.append(np.array(current, dtype=np.float32))
        logits = np.zeros((batch, sequence, self._vocab_size), dtype=np.float32)
        return ForwardResult(hidden_states=tuple(states), logits=logits, sequence_length=sequence)


def _extractor(provider: DeterministicProvider | None = None) -> RepresentationExtractor:
    return RepresentationExtractor(DeterministicProvider() if provider is None else provider)


def test_identical_requests_produce_bit_identical_bytes() -> None:
    extractor = _extractor()
    ids = _token_ids()
    first = extractor.capture(ids, layer=2, strategy=PositionStrategy.ALL)
    second = extractor.capture(ids, layer=2, strategy=PositionStrategy.ALL)
    assert first.values.tobytes() == second.values.tobytes()
    assert first.stats == second.stats
    assert first.shape == (1, SEQUENCE, HIDDEN_SIZE)

    fresh = _extractor().capture(ids, layer=2, strategy=PositionStrategy.ALL)
    assert fresh.values.tobytes() == first.values.tobytes()


def test_capture_does_not_mutate_the_request_or_the_provider() -> None:
    provider = DeterministicProvider()
    extractor = RepresentationExtractor(provider)
    ids = _token_ids()
    ids_before = ids.copy()
    baseline = provider.forward(ids)
    states_before = tuple(state.copy() for state in baseline.hidden_states)

    captured = extractor.capture(ids, layer=1, strategy=PositionStrategy.MEAN)

    assert np.array_equal(ids, ids_before)
    assert captured.values.flags.c_contiguous
    after = provider.forward(ids)
    assert all(
        np.array_equal(actual, expected)
        for actual, expected in zip(after.hidden_states, states_before, strict=True)
    )


def test_statistics_describe_the_returned_bytes() -> None:
    captured = _extractor().capture(_token_ids(), layer=0, strategy=PositionStrategy.ALL)
    values = captured.values.astype(np.float64)
    assert captured.stats.mean == pytest.approx(float(values.mean()))
    assert captured.stats.std == pytest.approx(float(values.std()))
    assert captured.stats.norm == pytest.approx(float(np.linalg.norm(values.reshape(-1))))
    assert captured.stats.min == pytest.approx(float(values.min()))
    assert captured.stats.max == pytest.approx(float(values.max()))
    assert captured.stats.finite_fraction == 1.0
    assert captured.element_count == values.size
    assert captured.model_id == "contract-moe"
    assert captured.hidden_size == HIDDEN_SIZE


def test_layer_shapes_follow_the_position_strategy() -> None:
    extractor = _extractor()
    ids = _token_ids()
    expected = {
        PositionStrategy.LAST: (1, HIDDEN_SIZE),
        PositionStrategy.MEAN: (1, HIDDEN_SIZE),
        PositionStrategy.ALL: (1, SEQUENCE, HIDDEN_SIZE),
    }
    for layer in range(NUM_LAYERS + 1):
        for strategy, shape in expected.items():
            captured = extractor.capture(ids, layer=layer, strategy=strategy)
            assert captured.shape == shape
            assert captured.layer == layer
            assert captured.values.dtype == np.float32
            assert bool(np.isfinite(captured.values).all())
    sliced = extractor.capture(ids, layer=2, strategy=PositionStrategy.SLICE, start=1, end=4)
    assert sliced.shape == (1, HIDDEN_SIZE)
    assert sliced.start == 1
    assert sliced.end == 4
    pooled = extractor.capture(ids, layer=2, strategy=PositionStrategy.ALL)
    expected_slice = pooled.values[0, 1:4, :].astype(np.float64).mean(axis=0)
    assert np.allclose(sliced.values[0], expected_slice, atol=1e-6)


def test_layer_zero_is_the_embedding_output() -> None:
    provider = DeterministicProvider()
    extractor = RepresentationExtractor(provider)
    ids = _token_ids()
    captured = extractor.capture(ids, layer=0, strategy=PositionStrategy.ALL)
    forward = provider.forward(ids)
    assert np.array_equal(captured.values, forward.hidden_states[0])


def test_extractor_never_loads_or_unloads_the_provider() -> None:
    provider = DeterministicProvider()
    extractor = RepresentationExtractor(provider)
    captured = extractor.capture(_token_ids(), layer=1, strategy=PositionStrategy.LAST)
    assert captured.layer == 1
    assert provider.load_calls == 0
    assert provider.unload_calls == 0
    assert provider.is_loaded is False


def test_a_failed_capture_yields_no_representation_and_no_state() -> None:
    poisoned = DeterministicProvider()
    extractor = RepresentationExtractor(poisoned)
    ids = _token_ids()

    def _poison(input_ids: np.ndarray[Any, Any]) -> ForwardResult:
        result = DeterministicProvider.forward(poisoned, input_ids)
        object.__setattr__(result, "hidden_states", (result.hidden_states[0],))
        return result

    poisoned.forward = _poison  # type: ignore[method-assign]
    with pytest.raises(CaptureError):
        extractor.capture(ids, layer=0, strategy=PositionStrategy.ALL)
    assert poisoned.forward_calls == 1

    healthy = _extractor()
    survivor = healthy.capture(ids, layer=0, strategy=PositionStrategy.ALL)
    reference = DeterministicProvider().forward(ids).hidden_states[0]
    assert np.array_equal(survivor.values, reference)


def test_ceilings_reject_before_the_forward_pass() -> None:
    provider = DeterministicProvider()
    extractor = RepresentationExtractor(provider, max_sequence_length=3, max_batch_size=1)
    with pytest.raises(ResourceLimitError):
        extractor.capture(_token_ids(4), layer=0, strategy=PositionStrategy.ALL)
    with pytest.raises(ResourceLimitError):
        extractor.capture(
            _token_ids(SEQUENCE).repeat(2, axis=0), layer=0, strategy=PositionStrategy.ALL
        )
    with pytest.raises(CaptureError):
        extractor.capture(np.zeros((1, 0), dtype=np.int64), layer=0, strategy=PositionStrategy.ALL)
    assert provider.forward_calls == 0


@pytest.mark.slow
def test_moe_v7_extractor_contract() -> None:
    """AC-10 on the real subject: ``[1, 11, 64]`` finite float32, reproducible, every strategy."""
    if not REAL_MOE_V7.is_dir():
        pytest.skip(f"real subject checkpoint is absent: {REAL_MOE_V7}")

    with LocalTransformerProvider(REAL_MOE_V7, seed=0) as provider:
        extractor = RepresentationExtractor(provider)
        tokens = _real_token_ids()
        refcount_before = provider.refcount

        captured = extractor.capture(tokens, layer=2, strategy=PositionStrategy.ALL)
        assert captured.shape == (1, 11, 64)
        assert captured.values.dtype == np.float32
        assert bool(np.isfinite(captured.values).all())
        assert captured.model_id == "moe_v7"
        assert captured.hidden_size == 64
        assert provider.refcount == refcount_before

        rerun = extractor.capture(tokens, layer=2, strategy=PositionStrategy.ALL)
        assert rerun.values.tobytes() == captured.values.tobytes()

        last = extractor.capture(tokens, layer=2, strategy=PositionStrategy.LAST)
        mean = extractor.capture(tokens, layer=2, strategy=PositionStrategy.MEAN)
        sliced = extractor.capture(tokens, layer=2, strategy=PositionStrategy.SLICE, start=0, end=4)
        assert last.shape == (1, 64)
        assert mean.shape == (1, 64)
        assert sliced.shape == (1, 64)
        assert np.array_equal(last.values[0], captured.values[0, -1, :])
        assert np.allclose(
            sliced.values[0],
            captured.values[0, 0:4, :].astype(np.float64).mean(axis=0),
            atol=1e-6,
        )

        with pytest.raises(ResourceLimitError):
            extractor.capture(
                np.zeros((1, MAX_SEQUENCE_LENGTH + 1), dtype=np.int64),
                layer=2,
                strategy=PositionStrategy.ALL,
            )
