"""Contract tests for the ``ModelProvider`` interface (JC-031, REQ-11, AC-10).

The fast half pins the interface itself with a fully deterministic in-process provider: facts are
available before loading, ``forward`` returns exactly ``num_layers + 1`` hidden states of the
declared width, and the conversion boundary rejects every malformed backend output. The slow half
loads the real ``moe_v7`` subject from the host's read-only checkpoint root (skipped only when the
checkpoint is absent) and is the AC-10 provider evidence: 3 hidden states, ``[1, 11, 64]`` per
layer, finite logits, bit-identical reruns, refcounted lifecycle and no second materialization.

No network is touched: ``HF_HUB_OFFLINE``/``TRANSFORMERS_OFFLINE`` are forced before any import and
every provider load passes ``local_files_only=True``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from john_connor.core.errors import ResourceLimitError, ValidationFailure
from john_connor.models.entities import ArchitectureSpec, DType
from john_connor.models.fingerprint import (
    ModelLoadError,
    UnsafeArtifactError,
)
from john_connor.models.provider import (
    MAX_BATCH_SIZE,
    MAX_SEQUENCE_LENGTH,
    ForwardResult,
    LocalTransformerProvider,
    ModelNotLoadedError,
    ModelProvider,
    build_forward_result,
)

pytestmark = pytest.mark.contract

REAL_MODEL_ROOT = Path("/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints")
REAL_MOE_V7 = REAL_MODEL_ROOT / "moe_v7"
REAL_TOKEN_BYTES = b"john connor"

#: Declared configuration of the real subject, mirrored for constructor-only tests that must not
#: read weights (hidden 64, 2 layers, 16 heads, vocab 256, 8 experts).
_MOE_V7_CONFIG: dict[str, Any] = {
    "architectures": ["Qwen2MoeForCausalLM"],
    "model_type": "qwen2_moe",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "vocab_size": 256,
    "max_position_embeddings": 32768,
    "dtype": "float32",
    "tie_word_embeddings": False,
}

FAKE_HIDDEN_SIZE = 6
FAKE_NUM_LAYERS = 2
FAKE_VOCAB_SIZE = 16


def _write_config(directory: Path, config: dict[str, Any] | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    payload = _MOE_V7_CONFIG if config is None else config
    (directory / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory


def _fake_architecture() -> ArchitectureSpec:
    return ArchitectureSpec(
        architecture="Qwen2MoeForCausalLM",
        family="qwen2_moe",
        hidden_size=FAKE_HIDDEN_SIZE,
        num_layers=FAKE_NUM_LAYERS,
        vocab_size=FAKE_VOCAB_SIZE,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=12,
        dtype=DType.FLOAT32,
        num_experts=2,
        experts_per_tok=1,
        model_type="qwen2_moe",
    )


class FakeProvider:
    """Complete, deterministic ``ModelProvider`` implementation used for fast contract tests.

    Hidden states are an affine function of the token ids and the layer index, so every expected
    value is reproducible by hand. The class deliberately implements the whole protocol - including
    the refcounted lifecycle - because a contract test must be able to run without a checkpoint.
    """

    def __init__(self, *, seed: int = 3, nonfinite_layer: int | None = None) -> None:
        self._architecture = _fake_architecture()
        self._seed = seed
        self._nonfinite_layer = nonfinite_layer
        self._loaded = False
        self._load_count = 0
        self._refcount = 0
        self.forward_calls = 0

    @property
    def model_id(self) -> str:
        return "fake-moe"

    @property
    def architecture(self) -> ArchitectureSpec:
        return self._architecture

    @property
    def num_layers(self) -> int:
        return FAKE_NUM_LAYERS

    @property
    def hidden_size(self) -> int:
        return FAKE_HIDDEN_SIZE

    @property
    def vocab_size(self) -> int:
        return FAKE_VOCAB_SIZE

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def refcount(self) -> int:
        return self._refcount

    def load(self) -> None:
        if not self._loaded:
            self._loaded = True
            self._load_count += 1
        self._refcount += 1

    def unload(self) -> None:
        if not self._loaded:
            self._refcount = 0
            return
        if self._refcount > 1:
            self._refcount -= 1
            return
        self._refcount = 0
        self._loaded = False

    def forward(self, input_ids: np.ndarray[Any, Any]) -> ForwardResult:
        self.forward_calls += 1
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim != 2:
            raise ValidationFailure("fake provider expects [batch, sequence]", {"ndim": ids.ndim})
        batch, sequence = ids.shape
        base = np.arange(self.hidden_size, dtype=np.float32) + 1.0
        states: list[np.ndarray[Any, Any]] = []
        for layer in range(self.num_layers + 1):
            values = (ids[:, :, None].astype(np.float32) * float(layer + 1) + base).astype(
                np.float32
            )
            if self._nonfinite_layer == layer:
                values[0, 0, 0] = np.nan
            states.append(values)
        logits = np.zeros((batch, sequence, self.vocab_size), dtype=np.float32)
        logits[0, 0, 0] = 0.5
        return ForwardResult(hidden_states=tuple(states), logits=logits, sequence_length=sequence)


class _ArrayTensor:
    """Minimal torch-tensor stand-in for the conversion boundary (detach/to/contiguous/numpy)."""

    def __init__(self, array: np.ndarray[Any, Any]) -> None:
        self._array = array

    def detach(self) -> _ArrayTensor:
        return self

    def to(self, *, device: str | None = None, dtype: Any = None) -> _ArrayTensor:
        del device
        return _ArrayTensor(self._array.astype(dtype if dtype is not None else self._array.dtype))

    def contiguous(self) -> _ArrayTensor:
        return _ArrayTensor(np.ascontiguousarray(self._array))

    def numpy(self) -> np.ndarray[Any, Any]:
        return self._array


class _FakeTorch:
    float32 = np.float32


def _backend_output(
    *,
    batch: int = 1,
    sequence: int = 4,
    hidden: int = FAKE_HIDDEN_SIZE,
    num_layers: int = FAKE_NUM_LAYERS,
    vocab: int = FAKE_VOCAB_SIZE,
    hidden_dtype: Any = np.float32,
    logits_dtype: Any = np.float32,
) -> SimpleNamespace:
    states = tuple(
        _ArrayTensor(np.zeros((batch, sequence, hidden), dtype=hidden_dtype))
        for _ in range(num_layers + 1)
    )
    return SimpleNamespace(
        hidden_states=states,
        logits=_ArrayTensor(np.zeros((batch, sequence, vocab), dtype=logits_dtype)),
    )


def _token_ids(text: bytes = REAL_TOKEN_BYTES) -> np.ndarray[Any, Any]:
    ids = np.frombuffer(text, dtype=np.uint8).astype(np.int64)
    return ids.reshape(1, -1)


# --------------------------------------------------------------------------- protocol conformance


def test_fake_provider_satisfies_the_protocol() -> None:
    provider = FakeProvider()
    assert isinstance(provider, ModelProvider)
    assert provider.is_loaded is False
    assert provider.architecture.num_layers == provider.num_layers
    provider.load()
    assert provider.is_loaded is True
    result = provider.forward(_token_ids(b"abc"))
    assert result.num_hidden_states == FAKE_NUM_LAYERS + 1
    assert result.hidden_size == FAKE_HIDDEN_SIZE
    assert result.sequence_length == 3
    assert result.logits.shape == (1, 3, FAKE_VOCAB_SIZE)
    provider.unload()
    assert provider.is_loaded is False


def test_architecture_is_available_before_load(tmp_path: Path) -> None:
    provider = LocalTransformerProvider(_write_config(tmp_path / "moe_v7"))
    assert isinstance(provider, ModelProvider)
    assert provider.model_id == "moe_v7"
    assert provider.is_loaded is False
    assert provider.load_count == 0
    assert provider.refcount == 0
    assert provider.architecture.hidden_size == 64
    assert provider.num_layers == 2
    assert provider.hidden_size == 64
    assert provider.vocab_size == 256
    assert provider.architecture.family == "qwen2_moe"
    assert provider.architecture.architecture == "Qwen2MoeForCausalLM"
    assert provider.architecture.num_experts == 8


def test_forward_before_load_raises_model_not_loaded(tmp_path: Path) -> None:
    provider = LocalTransformerProvider(_write_config(tmp_path / "moe_v7"))
    with pytest.raises(ModelNotLoadedError) as failure:
        provider.forward(_token_ids(b"x"))
    assert failure.value.code == "jc.model.not_loaded"
    assert failure.value.reason == "MODEL_NOT_LOADED"
    assert provider.is_loaded is False


def test_unload_is_idempotent_and_never_materializes(tmp_path: Path) -> None:
    provider = LocalTransformerProvider(_write_config(tmp_path / "moe_v7"))
    provider.unload()
    provider.unload()
    assert provider.is_loaded is False
    assert provider.load_count == 0
    assert provider.refcount == 0
    assert provider.parameter_count == 0
    with pytest.raises(ModelNotLoadedError):
        provider.state_digest()


# --------------------------------------------------------------------------- constructor contracts


def test_missing_path_is_a_typed_load_error(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError) as failure:
        LocalTransformerProvider(tmp_path / "absent")
    assert failure.value.reason == "PATH_MISSING"


def test_missing_config_is_a_typed_load_error(tmp_path: Path) -> None:
    directory = tmp_path / "no_config"
    directory.mkdir()
    with pytest.raises(ModelLoadError) as failure:
        LocalTransformerProvider(directory)
    assert failure.value.reason == "CONFIG_MISSING"


def test_invalid_json_config_is_a_typed_load_error(tmp_path: Path) -> None:
    directory = tmp_path / "bad_json"
    directory.mkdir()
    (directory / "config.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelLoadError) as failure:
        LocalTransformerProvider(directory)
    assert failure.value.reason == "CONFIG_INVALID"


def test_config_missing_architecture_numbers_is_rejected(tmp_path: Path) -> None:
    config = {key: value for key, value in _MOE_V7_CONFIG.items() if key != "hidden_size"}
    with pytest.raises(ModelLoadError) as failure:
        LocalTransformerProvider(_write_config(tmp_path / "broken", config))
    assert failure.value.reason == "CONFIG_INVALID"
    assert failure.value.details.get("field") == "hidden_size"


def test_constructor_rejects_invalid_arguments(tmp_path: Path) -> None:
    directory = _write_config(tmp_path / "moe_v7")
    with pytest.raises(ValidationFailure) as device_failure:
        LocalTransformerProvider(directory, device="cuda")
    assert device_failure.value.details.get("field") == "device"
    with pytest.raises(ValidationFailure) as dtype_failure:
        LocalTransformerProvider(directory, dtype="int8")
    assert dtype_failure.value.details.get("field") == "dtype"
    with pytest.raises(ValidationFailure) as sequence_failure:
        LocalTransformerProvider(directory, max_sequence_length=MAX_SEQUENCE_LENGTH + 1)
    assert sequence_failure.value.details.get("field") == "max_sequence_length"
    with pytest.raises(ValidationFailure) as threads_failure:
        LocalTransformerProvider(directory, torch_threads=0)
    assert threads_failure.value.details.get("field") == "torch_threads"
    with pytest.raises(ValidationFailure) as seed_failure:
        LocalTransformerProvider(directory, seed=-1)
    assert seed_failure.value.details.get("field") == "seed"
    with pytest.raises(ValidationFailure) as identifier_failure:
        LocalTransformerProvider(directory, model_id="../escape")
    assert identifier_failure.value.details.get("field") == "model_id"


def test_load_without_safetensors_is_a_typed_load_error(tmp_path: Path) -> None:
    provider = LocalTransformerProvider(_write_config(tmp_path / "moe_v7"))
    with pytest.raises(ModelLoadError) as failure:
        provider.load()
    assert failure.value.reason == "WEIGHTS_MISSING"
    assert provider.is_loaded is False
    assert provider.load_count == 0
    assert provider.refcount == 0


def test_unsafe_weight_format_is_rejected_before_deserialization(tmp_path: Path) -> None:
    directory = _write_config(tmp_path / "pickled")
    (directory / "model.bin").write_bytes(b"\x80\x02not-a-safetensors-file")
    provider = LocalTransformerProvider(directory)
    with pytest.raises(UnsafeArtifactError):
        provider.load()
    assert provider.is_loaded is False


# -------------------------------------------------------- conversion boundary (REQ-09/REQ-14)


def test_build_forward_result_returns_owned_float32_arrays() -> None:
    output = _backend_output()
    result = build_forward_result(
        output,
        model_id="fake-moe",
        batch=1,
        sequence=4,
        hidden_size=FAKE_HIDDEN_SIZE,
        num_layers=FAKE_NUM_LAYERS,
        torch=_FakeTorch,
    )
    assert isinstance(result, ForwardResult)
    assert result.num_hidden_states == FAKE_NUM_LAYERS + 1
    assert result.sequence_length == 4
    assert result.batch_size == 1
    assert result.hidden_size == FAKE_HIDDEN_SIZE
    for state in result.hidden_states:
        assert state.dtype == np.float32
        assert state.shape == (1, 4, FAKE_HIDDEN_SIZE)
    assert result.logits.dtype == np.float32
    assert result.logits.shape == (1, 4, FAKE_VOCAB_SIZE)


def test_build_forward_result_rejects_non_finite_logits() -> None:
    output = _backend_output()
    logits = np.zeros((1, 4, FAKE_VOCAB_SIZE), dtype=np.float32)
    logits[0, 0, 0] = np.inf
    output.logits = _ArrayTensor(logits)
    with pytest.raises(ValidationFailure) as failure:
        build_forward_result(
            output,
            model_id="fake-moe",
            batch=1,
            sequence=4,
            hidden_size=FAKE_HIDDEN_SIZE,
            num_layers=FAKE_NUM_LAYERS,
            torch=_FakeTorch,
        )
    assert failure.value.details.get("reason") == "NON_FINITE_LOGITS"


def test_build_forward_result_rejects_non_finite_activations() -> None:
    output = _backend_output()
    poisoned = np.zeros((1, 4, FAKE_HIDDEN_SIZE), dtype=np.float32)
    poisoned[0, 0, 0] = np.nan
    output.hidden_states = (_ArrayTensor(poisoned), *output.hidden_states[1:])
    with pytest.raises(ValidationFailure) as failure:
        build_forward_result(
            output,
            model_id="fake-moe",
            batch=1,
            sequence=4,
            hidden_size=FAKE_HIDDEN_SIZE,
            num_layers=FAKE_NUM_LAYERS,
            torch=_FakeTorch,
        )
    assert failure.value.details.get("reason") == "NON_FINITE_ACTIVATION"


def test_build_forward_result_rejects_hidden_state_count_drift() -> None:
    output = _backend_output()
    output.hidden_states = output.hidden_states[:1]
    with pytest.raises(ValidationFailure) as failure:
        build_forward_result(
            output,
            model_id="fake-moe",
            batch=1,
            sequence=4,
            hidden_size=FAKE_HIDDEN_SIZE,
            num_layers=FAKE_NUM_LAYERS,
            torch=_FakeTorch,
        )
    assert failure.value.details.get("reason") == "HIDDEN_STATE_COUNT_DRIFT"


def test_build_forward_result_rejects_missing_hidden_states() -> None:
    output = _backend_output()
    output.hidden_states = list(output.hidden_states)
    with pytest.raises(ValidationFailure) as failure:
        build_forward_result(
            output,
            model_id="fake-moe",
            batch=1,
            sequence=4,
            hidden_size=FAKE_HIDDEN_SIZE,
            num_layers=FAKE_NUM_LAYERS,
            torch=_FakeTorch,
        )
    assert failure.value.details.get("reason") == "HIDDEN_STATES_MISSING"


def test_build_forward_result_rejects_hidden_state_width_drift() -> None:
    output = _backend_output()
    drifted = np.zeros((1, 4, FAKE_HIDDEN_SIZE + 1), dtype=np.float32)
    output.hidden_states = (_ArrayTensor(drifted), *output.hidden_states[1:])
    with pytest.raises(ValidationFailure) as failure:
        build_forward_result(
            output,
            model_id="fake-moe",
            batch=1,
            sequence=4,
            hidden_size=FAKE_HIDDEN_SIZE,
            num_layers=FAKE_NUM_LAYERS,
            torch=_FakeTorch,
        )
    assert failure.value.details.get("reason") == "HIDDEN_STATE_SHAPE_DRIFT"


def test_build_forward_result_rejects_logits_batch_drift() -> None:
    output = _backend_output()
    output.logits = _ArrayTensor(np.zeros((2, 4, FAKE_VOCAB_SIZE), dtype=np.float32))
    with pytest.raises(ValidationFailure) as failure:
        build_forward_result(
            output,
            model_id="fake-moe",
            batch=1,
            sequence=4,
            hidden_size=FAKE_HIDDEN_SIZE,
            num_layers=FAKE_NUM_LAYERS,
            torch=_FakeTorch,
        )
    assert failure.value.details.get("reason") == "LOGITS_SHAPE_DRIFT"


def test_forward_result_rejects_inconsistent_declarations() -> None:
    state = np.zeros((1, 4, FAKE_HIDDEN_SIZE), dtype=np.float32)
    logits = np.zeros((1, 4, FAKE_VOCAB_SIZE), dtype=np.float32)
    with pytest.raises(ValidationFailure):
        ForwardResult(hidden_states=(), logits=logits, sequence_length=4)
    with pytest.raises(ValidationFailure):
        ForwardResult(hidden_states=(state,), logits=logits, sequence_length=5)
    with pytest.raises(ValidationFailure):
        ForwardResult(
            hidden_states=(np.zeros((1, 4, FAKE_HIDDEN_SIZE), dtype=np.float64),),
            logits=logits,
            sequence_length=4,
        )
    with pytest.raises(ValidationFailure):
        ForwardResult(
            hidden_states=(state, np.zeros((1, 4, FAKE_HIDDEN_SIZE + 1), dtype=np.float32)),
            logits=logits,
            sequence_length=4,
        )
    with pytest.raises(ValidationFailure):
        ForwardResult(
            hidden_states=(np.zeros((1, 4), dtype=np.float32),),
            logits=logits,
            sequence_length=4,
        )


# --------------------------------------------------------------------------- real subject (slow)


@pytest.mark.slow
def test_moe_v7_provider_contract() -> None:
    """AC-10 provider evidence: real ``moe_v7`` states, determinism and the refcounted lifecycle."""
    if not REAL_MOE_V7.is_dir():
        pytest.skip(f"real subject checkpoint is absent: {REAL_MOE_V7}")

    provider = LocalTransformerProvider(REAL_MOE_V7, seed=7)
    assert isinstance(provider, ModelProvider)
    assert provider.model_id == "moe_v7"
    assert provider.is_loaded is False
    assert provider.num_layers == 2
    assert provider.hidden_size == 64
    assert provider.vocab_size == 256
    assert provider.seed == 7
    assert provider.torch_threads == 4
    assert provider.device == "cpu"
    assert provider.architecture.num_experts == 8

    provider.load()
    first_digest = provider.state_digest()
    provider.load()
    assert provider.is_loaded is True
    assert provider.load_count == 1, "a second load must not materialize a second model instance"
    assert provider.refcount == 2
    assert provider.parameter_count == 2_623_296

    tokens = _token_ids()
    first = provider.forward(tokens)
    assert first.sequence_length == 11
    assert first.num_hidden_states == 3
    assert [state.shape for state in first.hidden_states] == [
        (1, 11, 64),
        (1, 11, 64),
        (1, 11, 64),
    ]
    for state in first.hidden_states:
        assert state.dtype == np.float32
        assert bool(np.isfinite(state).all())
    assert first.logits.shape == (1, 11, 256)
    assert first.logits.dtype == np.float32
    assert bool(np.isfinite(first.logits).all())

    second = provider.forward(tokens)
    assert [state.tobytes() for state in first.hidden_states] == [
        state.tobytes() for state in second.hidden_states
    ]
    assert first.logits.tobytes() == second.logits.tobytes()
    assert provider.state_digest() == first_digest, "a forward pass must not mutate weights"

    provider.unload()
    assert provider.is_loaded is True, "one reference remains after a partial unload"
    assert provider.refcount == 1
    provider.unload()
    assert provider.is_loaded is False
    assert provider.refcount == 0
    provider.unload()
    assert provider.is_loaded is False

    with LocalTransformerProvider(REAL_MOE_V7, seed=7) as loaded:
        assert loaded.is_loaded is True
        assert loaded.load_count == 1
    assert loaded.is_loaded is False


@pytest.mark.slow
def test_moe_v7_provider_enforces_input_contract() -> None:
    if not REAL_MOE_V7.is_dir():
        pytest.skip(f"real subject checkpoint is absent: {REAL_MOE_V7}")

    with LocalTransformerProvider(REAL_MOE_V7, seed=7) as provider:
        too_many = np.zeros((MAX_BATCH_SIZE + 1, 4), dtype=np.int64)
        with pytest.raises(ResourceLimitError) as batch_failure:
            provider.forward(too_many)
        assert batch_failure.value.details.get("reason") == "BATCH_LIMIT_EXCEEDED"

        too_long = np.zeros((1, MAX_SEQUENCE_LENGTH + 1), dtype=np.int64)
        with pytest.raises(ResourceLimitError) as sequence_failure:
            provider.forward(too_long)
        assert sequence_failure.value.details.get("reason") == "SEQUENCE_LIMIT_EXCEEDED"

        empty = np.zeros((1, 0), dtype=np.int64)
        with pytest.raises(ResourceLimitError):
            provider.forward(empty)

        with pytest.raises(ValidationFailure):
            provider.forward(np.array([[0, 256]], dtype=np.int64))
        with pytest.raises(ValidationFailure):
            provider.forward(np.array([[0, -1]], dtype=np.int64))
        with pytest.raises(ValidationFailure):
            provider.forward(np.array([[0.0, 1.0]], dtype=np.float32))
        with pytest.raises(ValidationFailure):
            provider.forward(np.array([1, 2], dtype=np.int64))
        with pytest.raises(ValidationFailure):
            provider.forward([[1, 2]])

        result = provider.forward(_token_ids())
        assert result.num_hidden_states == provider.num_layers + 1
