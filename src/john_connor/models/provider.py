"""Model provider protocol and the local CPU transformer implementation.

The research layer never talks to ``torch`` or ``transformers`` directly: it consumes a
:class:`ModelProvider`, which answers three questions - what the checkpoint *is* (architecture
facts measured from ``config.json``), what its hidden states *are* (a forward pass under a frozen
deterministic configuration), and whether it currently holds memory (refcounted lifecycle).

Determinism contract (SPEC REQ-11)
----------------------------------
Every forward pass runs inside ``torch.inference_mode()`` on an ``eval()``-mode model whose
parameters are frozen, with a fixed thread count and a seed applied at construction *and* at
materialization time. The provider never registers a hook that alters weights or activations; the
diagnostic hooks in :mod:`john_connor.instrumentation.hooks` observe and are reversible, and no
provider code path attaches them.

Offline contract (SPEC NFR-01/NFR-04)
------------------------------------
``HF_HUB_OFFLINE``/``TRANSFORMERS_OFFLINE`` are forced before ``transformers`` is imported, every
load passes ``local_files_only=True`` and ``trust_remote_code=False``, and the safetensors header
is validated by :class:`john_connor.models.loader.SafeModelLoader` before a single weight is
deserialized. A missing or unreadable artifact fails with a typed :class:`ModelLoadError`; an unsafe
format fails with :class:`john_connor.core.errors.ArtifactRejected` before any deserialization. The
provider never downloads and never falls back to a different format.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from john_connor.core.errors import ResourceLimitError, ValidationFailure
from john_connor.models.entities import ArchitectureSpec, DType
from john_connor.models.fingerprint import ModelLoadError
from john_connor.models.loader import CONFIG_FILE_NAME, SafeModelLoader

__all__ = [
    "DEFAULT_SEED",
    "MAX_BATCH_SIZE",
    "MAX_SEQUENCE_LENGTH",
    "ForwardResult",
    "LocalTransformerProvider",
    "ModelNotLoadedError",
    "ModelProvider",
    "build_forward_result",
]

#: Hard batch bound for one forward pass (SPEC section 6.5 discipline: bounded resident memory).
MAX_BATCH_SIZE: Final[int] = 8

#: Hard sequence bound for capture, mirrored by the extractor and the settings layer.
MAX_SEQUENCE_LENGTH: Final[int] = 512

#: Input ids are always two-dimensional: ``[batch, sequence]``.
_INPUT_RANK: Final[int] = 2

#: A hidden-state tensor is always three-dimensional: ``[batch, sequence, hidden]``.
_HIDDEN_RANK: Final[int] = 3

#: Environment contract forced before any hub-aware import (SPEC NFR-01/NFR-04).
_OFFLINE_ENVIRONMENT: Final[Mapping[str, str]] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
}

#: Deterministic default seed; callers may override it, never omit determinism.
DEFAULT_SEED: Final[int] = 20261211

#: Upper bound accepted for ``torch_threads``; the platform profile uses four.
_MAX_TORCH_THREADS: Final[int] = 64

#: Only the CPU profile exists in v1 (SPEC section 1.2); CUDA paths are absent, not stubbed.
_SUPPORTED_DEVICE: Final[str] = "cpu"

#: Bounds on the configuration values that become process-wide torch state.
_MIN_SEED: Final[int] = 0
_MAX_SEED: Final[int] = 2**63 - 1


class ModelNotLoadedError(ModelLoadError):
    """A forward pass was requested before the model was materialized.

    ``ModelLoadError`` already carries the stable code/HTTP mapping used by the API layer; this
    subclass adds the contract-specific ``MODEL_NOT_LOADED`` reason required by
    ``ARCHITECTURE.md`` section 2.3 ("calling before ``load()`` raises ``ModelNotLoaded``").
    """

    code = "jc.model.not_loaded"
    http_status = 409
    title = "Model Not Loaded"
    reason_code = "MODEL_NOT_LOADED"


@runtime_checkable
class ModelProvider(Protocol):
    """Read-only view of one locally present checkpoint.

    Implementations expose architectural facts *before* loading (reading ``config.json`` never
    allocates tensor storage), a refcounted lifecycle, and a single deterministic forward entry
    point. ``forward`` is the only operation that requires materialized weights.
    """

    model_id: str
    architecture: ArchitectureSpec
    num_layers: int
    hidden_size: int
    vocab_size: int

    @property
    def is_loaded(self) -> bool:
        """Whether weights are currently held in memory."""
        ...

    def load(self) -> None:
        """Acquire a reference, materializing weights on the first call."""
        ...

    def unload(self) -> None:
        """Release a reference, freeing weights when the count reaches zero."""
        ...

    def forward(self, input_ids: NDArray[Any]) -> ForwardResult:
        """Run one deterministic forward pass over ``[batch, sequence]`` token ids."""
        ...


@dataclass(frozen=True, slots=True)
class ForwardResult:
    """Everything one forward pass exposes to the research layer.

    ``hidden_states`` is ordered ``[embedding, layer 1, ..., layer N]`` - exactly ``num_layers + 1``
    tensors of shape ``[batch, sequence, hidden_size]`` - because
    ``transformers`` appends the embedding output to the per-layer outputs. ``logits`` has shape
    ``[batch, sequence, vocab_size]``. Both are detached, float32, contiguous NumPy arrays owned by
    the caller (no aliasing of torch storage).
    """

    hidden_states: tuple[NDArray[np.float32], ...]
    logits: NDArray[np.float32]
    sequence_length: int

    def __post_init__(self) -> None:
        if not self.hidden_states:
            raise ValidationFailure(
                "a forward result must expose at least the embedding hidden state",
                {"reason": "FORWARD_RESULT_INVALID", "hidden_states": 0},
            )
        if self.hidden_states[0].ndim != _HIDDEN_RANK:
            raise ValidationFailure(
                "hidden states must be shaped [batch, sequence, hidden]",
                {
                    "reason": "FORWARD_RESULT_INVALID",
                    "ndim": int(self.hidden_states[0].ndim),
                },
            )
        batch, sequence, hidden = self.hidden_states[0].shape
        for index, state in enumerate(self.hidden_states):
            if state.dtype != np.float32:
                raise ValidationFailure(
                    "hidden states must be float32",
                    {"reason": "FORWARD_RESULT_INVALID", "index": index, "dtype": str(state.dtype)},
                )
            if state.shape != (batch, sequence, hidden):
                raise ValidationFailure(
                    "hidden states must share one [batch, sequence, hidden] shape",
                    {
                        "reason": "FORWARD_RESULT_INVALID",
                        "index": index,
                        "shape": list(state.shape),
                        "expected": [batch, sequence, hidden],
                    },
                )
        if self.logits.dtype != np.float32:
            raise ValidationFailure(
                "logits must be float32",
                {"reason": "FORWARD_RESULT_INVALID", "dtype": str(self.logits.dtype)},
            )
        if self.logits.shape[:2] != (batch, sequence):
            raise ValidationFailure(
                "logits batch/sequence dimensions must match the hidden states",
                {
                    "reason": "FORWARD_RESULT_INVALID",
                    "logits_shape": list(self.logits.shape),
                    "hidden_shape": [batch, sequence, hidden],
                },
            )
        if self.sequence_length != sequence:
            raise ValidationFailure(
                "sequence_length must equal the sequence dimension of the result",
                {
                    "reason": "FORWARD_RESULT_INVALID",
                    "sequence_length": self.sequence_length,
                    "sequence": sequence,
                },
            )

    @property
    def num_hidden_states(self) -> int:
        """Number of exposed hidden states (``num_layers + 1`` for a conforming provider)."""
        return len(self.hidden_states)

    @property
    def batch_size(self) -> int:
        """Batch dimension of this result."""
        return int(self.hidden_states[0].shape[0])

    @property
    def hidden_size(self) -> int:
        """Hidden width of this result."""
        return int(self.hidden_states[0].shape[2])


@dataclass(slots=True)
class _LoadedState:
    """Materialized weights plus the facts measured at load time."""

    model: Any
    parameter_count: int


class LocalTransformerProvider:
    """CPU-only, offline ``transformers`` provider with a refcounted lifecycle.

    Args:
        path: Local model directory (or a ``model.safetensors`` file with a sibling
            ``config.json``). Read-only; never rewritten.
        max_sequence_length: Requested capture ceiling, clamped by the platform limit of 512.
        torch_threads: Fixed intra-op thread count. Must be identical across reruns to keep the
            determinism contract; the platform profile uses four.
        dtype: Compute dtype, one of ``float32``/``float16``/``bfloat16``. Results are always
            returned as float32.
        device: Only ``cpu`` is supported in v1; a GPU profile is deferred, not stubbed.
        seed: Deterministic PRNG seed applied at construction and at materialization.
        model_id: Optional registry handle; defaults to the directory/file stem.

    Raises:
        ModelLoadError: The path is missing, unreadable, or its ``config.json`` cannot describe an
            admissible architecture.
        ValidationFailure: A constructor argument is outside its declared range.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        max_sequence_length: int = MAX_SEQUENCE_LENGTH,
        torch_threads: int = 4,
        dtype: str = "float32",
        device: str = "cpu",
        seed: int = DEFAULT_SEED,
        model_id: str | None = None,
    ) -> None:
        self._max_sequence_length = _require_bounded_int(
            max_sequence_length,
            field="max_sequence_length",
            minimum=1,
            maximum=MAX_SEQUENCE_LENGTH,
        )
        self._torch_threads = _require_bounded_int(
            torch_threads, field="torch_threads", minimum=1, maximum=_MAX_TORCH_THREADS
        )
        self._seed = _require_bounded_int(seed, field="seed", minimum=_MIN_SEED, maximum=_MAX_SEED)
        if device != _SUPPORTED_DEVICE:
            raise ValidationFailure(
                "only the CPU device profile is supported in v1",
                {"field": "device", "value": device, "supported": [_SUPPORTED_DEVICE]},
            )
        self._device = _SUPPORTED_DEVICE
        self._dtype = _require_dtype(dtype)

        resolved = _resolve_model_path(path)
        config = _read_config(resolved)
        self._path = resolved
        self._architecture = _build_architecture(config, fallback_dtype=self._dtype)
        self._model_id = _require_model_id(model_id, resolved)

        self._state: _LoadedState | None = None
        self._refcount = 0
        self._load_count = 0

        _enforce_offline_environment()
        _configure_torch(_torch(), threads=self._torch_threads, seed=self._seed)

    # ------------------------------------------------------------------ facts
    @property
    def model_id(self) -> str:
        """Registry handle this provider was constructed with."""
        return self._model_id

    @property
    def architecture(self) -> ArchitectureSpec:
        """Architecture facts measured from ``config.json`` (no tensor allocation)."""
        return self._architecture

    @property
    def num_layers(self) -> int:
        """Number of transformer layers (hidden states = ``num_layers + 1``)."""
        return self._architecture.num_layers

    @property
    def hidden_size(self) -> int:
        """Hidden width produced by every layer."""
        return self._architecture.hidden_size

    @property
    def vocab_size(self) -> int:
        """Token vocabulary size used to validate input ids."""
        return self._architecture.vocab_size

    @property
    def path(self) -> Path:
        """Resolved read-only artifact location."""
        return self._path

    @property
    def seed(self) -> int:
        """Seed applied to torch's global PRNG."""
        return self._seed

    @property
    def torch_threads(self) -> int:
        """Fixed intra-op thread count."""
        return self._torch_threads

    @property
    def dtype(self) -> DType:
        """Compute dtype requested at construction."""
        return self._dtype

    @property
    def device(self) -> str:
        """Execution device (always ``cpu`` in v1)."""
        return self._device

    @property
    def max_sequence_length(self) -> int:
        """Per-provider capture ceiling (``<= 512``)."""
        return self._max_sequence_length

    @property
    def max_batch_size(self) -> int:
        """Batch ceiling enforced by :meth:`forward`."""
        return MAX_BATCH_SIZE

    # -------------------------------------------------------------- lifecycle
    @property
    def is_loaded(self) -> bool:
        """Whether weights are currently held in memory."""
        return self._state is not None

    @property
    def refcount(self) -> int:
        """Number of outstanding references (zero when unloaded)."""
        return self._refcount

    @property
    def load_count(self) -> int:
        """How many times weights were materialized (diagnostic; stays 1 while loaded)."""
        return self._load_count

    @property
    def parameter_count(self) -> int:
        """Number of parameters measured at materialization, or ``0`` before loading."""
        return self._state.parameter_count if self._state is not None else 0

    def load(self) -> None:
        """Acquire a reference, materializing the model on the first call.

        Idempotent by design: repeated calls only raise the reference count, so a capture cannot
        race an unload and a second ``load()`` never constructs a second model instance.
        """
        if self._state is not None:
            self._refcount += 1
            return
        state = self._materialize()
        self._state = state
        self._refcount = 1
        self._load_count += 1

    def unload(self) -> None:
        """Release a reference, freeing weights when the count reaches zero.

        Idempotent: unloading an already unloaded provider is a no-op rather than an error, which
        makes ``finally`` blocks safe.
        """
        if self._state is None:
            self._refcount = 0
            return
        if self._refcount > 1:
            self._refcount -= 1
            return
        self._refcount = 0
        self._state = None
        torch = _torch()
        if torch.cuda.is_available():  # pragma: no cover - no CUDA device on the verified host
            torch.cuda.empty_cache()

    def __enter__(self) -> Self:
        self.load()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.unload()

    def state_digest(self) -> str:
        """SHA-256 over parameter names and bytes of the materialized weights.

        This is a runtime diagnostic (proving a forward pass did not mutate weights), not the
        registry fingerprint, which hashes the artifact file.

        Raises:
            ModelNotLoadedError: When called before :meth:`load`.
        """
        state = self._require_loaded()
        torch = _torch()
        digest = hashlib.sha256()
        state_dict: Mapping[str, Any] = state.model.state_dict()
        for name in sorted(state_dict):
            tensor = state_dict[name].detach().to(device="cpu")
            if bool(tensor.is_floating_point()):
                # bfloat16 has no NumPy equivalent; the digest only proves non-mutation, so a
                # deterministic float32 view is the correct normalisation.
                tensor = tensor.to(dtype=torch.float32)
            contiguous = tensor.contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(contiguous.dtype).encode("utf-8"))
            digest.update(contiguous.numpy().tobytes())
        return digest.hexdigest()

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids: NDArray[Any]) -> ForwardResult:
        """Run one deterministic forward pass and return detached float32 arrays.

        Args:
            input_ids: Integer array of shape ``[batch, sequence]`` with
                ``1 <= batch <= 8``, ``1 <= sequence <= max_sequence_length`` and every id in
                ``[0, vocab_size)``.

        Returns:
            A :class:`ForwardResult` with ``num_layers + 1`` hidden states.

        Raises:
            ModelNotLoadedError: The provider was not loaded.
            ResourceLimitError: Batch or sequence exceeds the enforced cap.
            ValidationFailure: The ids are malformed, out of vocabulary, or the model produced a
                non-finite value.
        """
        state = self._require_loaded()
        ids = self._normalize_input_ids(input_ids)
        batch, sequence = ids.shape
        torch = _torch()
        tensor = torch.from_numpy(ids)
        try:
            with torch.inference_mode():
                output = state.model(
                    input_ids=tensor,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
        except Exception as exc:  # any backend failure is a typed forward failure
            raise ValidationFailure(
                "the model forward pass failed",
                {
                    "model_id": self._model_id,
                    "reason": "FORWARD_FAILED",
                    "exception": type(exc).__name__,
                },
            ) from exc

        return build_forward_result(
            output,
            model_id=self._model_id,
            batch=batch,
            sequence=sequence,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            torch=torch,
        )

    # ------------------------------------------------------------------ internals
    def _require_loaded(self) -> _LoadedState:
        state = self._state
        if state is None:
            raise ModelNotLoadedError(
                "provider must be loaded before it can run a forward pass",
                {"model_id": self._model_id, "reason": "MODEL_NOT_LOADED"},
            )
        return state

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
        if batch < 1 or batch > MAX_BATCH_SIZE:
            raise ResourceLimitError(
                "input_ids batch exceeds the configured capture ceiling",
                {
                    "field": "input_ids",
                    "batch": batch,
                    "max_batch_size": MAX_BATCH_SIZE,
                    "reason": "BATCH_LIMIT_EXCEEDED",
                },
            )
        if sequence < 1 or sequence > self._max_sequence_length:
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
        if minimum < 0 or maximum >= self.vocab_size:
            raise ValidationFailure(
                "input_ids contain a token id outside the model vocabulary",
                {
                    "field": "input_ids",
                    "min": minimum,
                    "max": maximum,
                    "vocab_size": self.vocab_size,
                },
            )
        return np.ascontiguousarray(input_ids, dtype=np.int64)

    def _materialize(self) -> _LoadedState:
        _enforce_offline_environment()
        torch = _torch()
        _configure_torch(torch, threads=self._torch_threads, seed=self._seed)

        # Header-only validation first: unsafe formats and shape drift are rejected before a single
        # weight tensor is allocated.
        inspection = SafeModelLoader().validate(self._path)
        declared_dtype = inspection.header.model_dtype

        torch_dtype = _torch_dtype(torch, self._dtype)
        try:
            from transformers import AutoModelForCausalLM  # noqa: PLC0415 - import after env setup
        except Exception as exc:  # a missing backend is a typed load failure
            raise ModelLoadError(
                "the transformers runtime is unavailable in this environment",
                {"reason": "BACKEND_UNAVAILABLE", "exception": type(exc).__name__},
            ) from exc

        model: Any
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(self._path),
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch_dtype,
                attn_implementation="eager",
            )
        except Exception as exc:  # any backend failure is a typed load failure
            raise ModelLoadError(
                "model weights could not be materialized from the local artifact",
                {
                    "path": str(self._path),
                    "reason": "MATERIALIZATION_FAILED",
                    "exception": type(exc).__name__,
                },
            ) from exc

        model.to(self._device)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        _require_backend_shape(
            self._architecture,
            model=model,
            model_id=self._model_id,
            declared_dtype=declared_dtype,
        )
        parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
        _require_finite_weights(model, model_id=self._model_id, torch=torch)
        return _LoadedState(model=model, parameter_count=parameter_count)


def build_forward_result(
    output: Any,
    *,
    model_id: str,
    batch: int,
    sequence: int,
    hidden_size: int,
    num_layers: int,
    torch: Any,
) -> ForwardResult:
    """Convert one backend output into the provider's detached float32 contract.

    This is the single conversion boundary: it checks the hidden-state count, the declared width,
    the sequence agreement, and the finiteness of both activations and logits. It is a pure
    function over an already-computed output, which makes every guard testable without loading a
    model.

    Raises:
        ValidationFailure: ``HIDDEN_STATES_MISSING``, ``HIDDEN_STATE_COUNT_DRIFT``,
            ``HIDDEN_STATE_SHAPE_DRIFT``, ``NON_FINITE_ACTIVATION``, ``LOGITS_SHAPE_DRIFT`` or
            ``NON_FINITE_LOGITS``.
    """
    hidden_states = _to_numpy_hidden_states(
        output.hidden_states,
        model_id=model_id,
        batch=batch,
        sequence=sequence,
        hidden_size=hidden_size,
        num_layers=num_layers,
        torch=torch,
    )
    logits = _to_numpy_float32(output.logits, torch=torch)
    if logits.shape[:2] != (batch, sequence):
        raise ValidationFailure(
            "model logits disagree with the requested batch and sequence",
            {
                "model_id": model_id,
                "reason": "LOGITS_SHAPE_DRIFT",
                "logits_shape": list(logits.shape),
                "expected_prefix": [batch, sequence],
            },
        )
    if not bool(np.isfinite(logits).all()):
        raise ValidationFailure(
            "model produced non-finite logits",
            {"model_id": model_id, "reason": "NON_FINITE_LOGITS"},
        )
    return ForwardResult(hidden_states=hidden_states, logits=logits, sequence_length=sequence)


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


def _require_dtype(value: object) -> DType:
    if isinstance(value, DType):
        return value
    if not isinstance(value, str):
        raise ValidationFailure(
            "dtype must be one of float32, float16, bfloat16",
            {"field": "dtype", "value_type": type(value).__name__},
        )
    try:
        return DType(value)
    except ValueError as exc:
        raise ValidationFailure(
            "dtype must be one of float32, float16, bfloat16",
            {"field": "dtype", "value": value, "supported": [member.value for member in DType]},
        ) from exc


def _require_model_id(model_id: str | None, path: Path) -> str:
    candidate = path.name if path.is_dir() else path.stem
    if model_id is not None:
        candidate = model_id
    if not candidate or candidate != candidate.strip():
        raise ValidationFailure(
            "model_id must be a non-empty handle without surrounding whitespace",
            {"field": "model_id", "value": candidate},
        )
    if candidate.startswith(".") or "/" in candidate or "\\" in candidate:
        raise ValidationFailure(
            "model_id must be a plain name without separators or a leading dot",
            {"field": "model_id", "value": candidate},
        )
    return candidate


def _resolve_model_path(path: Path | str) -> Path:
    try:
        resolved = Path(path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ModelLoadError(
            "model path does not exist or cannot be resolved",
            {"path": str(path), "reason": "PATH_MISSING"},
        ) from exc
    if not resolved.is_dir() and not resolved.is_file():
        raise ModelLoadError(
            "model path is neither a directory nor a regular file",
            {"path": str(resolved), "reason": "PATH_NOT_FILE"},
        )
    return resolved


def _read_config(path: Path) -> Mapping[str, Any]:
    config_path = path / CONFIG_FILE_NAME if path.is_dir() else path.with_name(CONFIG_FILE_NAME)
    try:
        raw = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelLoadError(
            "model config.json is missing or unreadable",
            {"path": str(config_path), "reason": "CONFIG_MISSING"},
        ) from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ModelLoadError(
            "model config.json is not valid JSON",
            {"path": str(config_path), "reason": "CONFIG_INVALID"},
        ) from exc
    if not isinstance(payload, dict):
        raise ModelLoadError(
            "model config.json must contain a JSON object",
            {"path": str(config_path), "reason": "CONFIG_INVALID"},
        )
    return payload


def _require_config_int(config: Mapping[str, Any], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelLoadError(
            f"config.json field {key!r} must be a positive integer",
            {"field": key, "value": repr(value), "reason": "CONFIG_INVALID"},
        )
    return value


def _optional_config_int(config: Mapping[str, Any], key: str) -> int | None:
    value = config.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelLoadError(
            f"config.json field {key!r} must be a non-negative integer when present",
            {"field": key, "value": repr(value), "reason": "CONFIG_INVALID"},
        )
    return value


def _config_str(config: Mapping[str, Any], key: str) -> str | None:
    value = config.get(key)
    return value if isinstance(value, str) else None


def _declared_architecture_name(config: Mapping[str, Any]) -> str:
    architectures = config.get("architectures")
    if isinstance(architectures, list):
        for entry in architectures:
            if isinstance(entry, str) and entry:
                return entry
    model_type = _config_str(config, "model_type")
    if model_type:
        return model_type
    raise ModelLoadError(
        "config.json declares no architecture or model_type",
        {"reason": "CONFIG_INVALID"},
    )


def _build_architecture(config: Mapping[str, Any], *, fallback_dtype: str) -> ArchitectureSpec:
    architecture = _declared_architecture_name(config)
    family = _config_str(config, "model_type")
    if not family:
        raise ModelLoadError(
            "config.json declares no model_type family",
            {"reason": "CONFIG_INVALID"},
        )
    hidden_size = _require_config_int(config, "hidden_size")
    num_layers = _require_config_int(config, "num_hidden_layers")
    vocab_size = _require_config_int(config, "vocab_size")
    num_attention_heads = _require_config_int(config, "num_attention_heads")
    num_key_value_heads = _optional_config_int(config, "num_key_value_heads")
    if num_key_value_heads is None or num_key_value_heads == 0:
        num_key_value_heads = num_attention_heads
    intermediate_size = _require_config_int(config, "intermediate_size")
    raw_dtype = _config_str(config, "dtype") or _config_str(config, "torch_dtype")
    dtype = _require_dtype(raw_dtype if raw_dtype is not None else fallback_dtype)
    try:
        return ArchitectureSpec(
            architecture=architecture,
            family=family,
            hidden_size=hidden_size,
            num_layers=num_layers,
            vocab_size=vocab_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            intermediate_size=intermediate_size,
            dtype=dtype,
            num_experts=_optional_config_int(config, "num_experts"),
            experts_per_tok=_optional_config_int(config, "num_experts_per_tok"),
            model_type=family,
        )
    except ValidationFailure as exc:
        raise ModelLoadError(
            "config.json does not describe an admissible architecture",
            {"reason": "CONFIG_INVALID", "detail": str(exc)},
        ) from exc


def _enforce_offline_environment() -> None:
    """Force the offline contract before any hub-aware import can happen."""
    for name, value in _OFFLINE_ENVIRONMENT.items():
        os.environ[name] = value


def _torch() -> Any:
    """Import torch lazily so the offline environment is set first."""
    import torch  # noqa: PLC0415 - deliberate lazy import after env hardening

    return torch


def _torch_dtype(torch: Any, dtype: DType) -> Any:
    mapping = {
        DType.FLOAT32: torch.float32,
        DType.FLOAT16: torch.float16,
        DType.BFLOAT16: torch.bfloat16,
    }
    return mapping[dtype]


def _configure_torch(torch: Any, *, threads: int, seed: int) -> None:
    """Apply the frozen deterministic configuration (threads + PRNG seed)."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)


def _to_numpy_float32(tensor: Any, *, torch: Any) -> NDArray[np.float32]:
    """Detach a torch tensor into an owned float32 NumPy array."""
    detached = tensor.detach().to(device="cpu", dtype=torch.float32)
    contiguous = detached.contiguous()
    return np.array(contiguous.numpy(), dtype=np.float32, order="C", copy=True)


def _to_numpy_hidden_states(
    hidden_states: object,
    *,
    model_id: str,
    batch: int,
    sequence: int,
    hidden_size: int,
    num_layers: int,
    torch: Any,
) -> tuple[NDArray[np.float32], ...]:
    if not isinstance(hidden_states, tuple):
        raise ValidationFailure(
            "the model did not expose a tuple of hidden states",
            {"model_id": model_id, "reason": "HIDDEN_STATES_MISSING"},
        )
    expected_count = num_layers + 1
    if len(hidden_states) != expected_count:
        raise ValidationFailure(
            "the model exposed an unexpected number of hidden states",
            {
                "model_id": model_id,
                "reason": "HIDDEN_STATE_COUNT_DRIFT",
                "hidden_states": len(hidden_states),
                "expected": expected_count,
            },
        )
    expected_shape = (batch, sequence, hidden_size)
    arrays: list[NDArray[np.float32]] = []
    for index, tensor in enumerate(hidden_states):
        array = _to_numpy_float32(tensor, torch=torch)
        if array.shape != expected_shape:
            raise ValidationFailure(
                "a hidden state disagrees with the declared architecture width",
                {
                    "model_id": model_id,
                    "reason": "HIDDEN_STATE_SHAPE_DRIFT",
                    "layer": index,
                    "shape": list(array.shape),
                    "expected": list(expected_shape),
                },
            )
        if not bool(np.isfinite(array).all()):
            raise ValidationFailure(
                "the model produced non-finite activations",
                {"model_id": model_id, "reason": "NON_FINITE_ACTIVATION", "layer": index},
            )
        arrays.append(array)
    return tuple(arrays)


def _require_backend_shape(
    architecture: ArchitectureSpec,
    *,
    model: Any,
    model_id: str,
    declared_dtype: str,
) -> None:
    """Assert that the loaded backend agrees with the declared architecture."""
    config = model.config
    checks = {
        "hidden_size": architecture.hidden_size,
        "num_hidden_layers": architecture.num_layers,
        "vocab_size": architecture.vocab_size,
    }
    for attribute, declared in checks.items():
        actual = getattr(config, attribute, None)
        if actual is not None and int(actual) != declared:
            raise ModelLoadError(
                "the loaded model configuration disagrees with the declared architecture",
                {
                    "model_id": model_id,
                    "reason": "CONFIG_DRIFT",
                    "field": attribute,
                    "declared": declared,
                    "actual": int(actual),
                },
            )
    if declared_dtype != architecture.dtype.value:
        raise ModelLoadError(
            "the safetensors dtype disagrees with the declared config dtype",
            {
                "model_id": model_id,
                "reason": "DTYPE_CONTRACT_VIOLATION",
                "artifact_dtype": declared_dtype,
                "declared_dtype": architecture.dtype.value,
            },
        )


def _require_finite_weights(model: Any, *, model_id: str, torch: Any) -> None:
    """Reject NaN/Inf weights at the only boundary where values are observable."""
    with torch.inference_mode():
        for name, parameter in model.named_parameters():
            if not bool(torch.isfinite(parameter).all().item()):
                raise ModelLoadError(
                    "model weights contain non-finite values",
                    {
                        "model_id": model_id,
                        "reason": "NON_FINITE_WEIGHTS",
                        "parameter": name,
                    },
                )
