"""Safetensors-only artifact inspection and cryptographic fingerprinting.

This module is the *only* gate through which a model artifact may enter the registry. It never
allocates tensors, never imports ``torch``/``numpy``/``transformers``, and never deserializes
executable formats: it reads the safetensors length-prefixed JSON header, validates every declared
dtype, rank, dimension, element count, byte count and data offset arithmetically, and only then
derives digests and counts. Malicious declarations are therefore rejected before any memory is
reserved for tensor data (threat ``T-08``), and a pickle payload is refused by name *and* magic
bytes before any decoder exists in the process (threat ``T-09``).

Identity model
--------------
- ``weights_digest`` is the streaming SHA-256 of the complete ``.safetensors`` file.
- ``config_digest`` is the SHA-256 of the *canonical* JSON encoding of ``config.json`` (sorted
  keys, no insignificant whitespace, UTF-8). Floating point values are permitted here because a
  model config legitimately contains them (``rms_norm_eps``); the no-float rule applies to
  protocol identity payloads, not to model configuration.
- ``param_count`` is the exact sum of tensor element counts; ``tensor_count`` is the header count.

Header-only inspection cannot detect NaN/Inf *values* (that requires materializing tensors). This
module therefore makes no claim about weight finiteness; that check belongs to the tensor
materialization boundary and is deliberately out of scope here.

Versioned limits
----------------
``LoadLimits.allowed_dtypes`` is intentionally closed over ``F32``/``F16``/``BF16``. Adding
``I8``/``U8`` (or any other safetensors code) requires a *new limits version*
(``LoadLimits.limits_version``) plus an explicit dtype byte-size entry, so a previously validated
artifact classification cannot change silently.
"""

from __future__ import annotations

import importlib
import json
import math
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, NoReturn

from john_connor.core.errors import ArtifactRejected, ResourceLimitError, ValidationFailure
from john_connor.core.hashing import sha256_bytes, sha256_file

SAFE_EXTENSION: Final[str] = ".safetensors"
"""The only artifact extension the loader accepts."""

UNSAFE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".bin", ".pt", ".pth", ".pkl", ".ckpt", ".joblib", ".onnx"}
)
"""Executable/opaque container extensions rejected before any read of their content."""

_HEADER_LENGTH_BYTES: Final[int] = 8
_MAX_HEADER_BYTES: Final[int] = 16 * 1024 * 1024
_MAX_CONFIG_BYTES: Final[int] = 1 * 1024 * 1024
_MAX_INT64: Final[int] = 2**63 - 1
_MAX_TENSOR_NAME_LENGTH: Final[int] = 1024
_METADATA_KEY: Final[str] = "__metadata__"
_PICKLE_MAGICS: Final[tuple[bytes, ...]] = (b"\x80\x02", b"\x80\x03", b"\x80\x04")
_TENSOR_SPEC_KEYS: Final[frozenset[str]] = frozenset({"dtype", "shape", "data_offsets"})
_OFFSET_FIELD_COUNT: Final[int] = 2
_SAFETENSORS_DTYPE_BYTES: Final[Mapping[str, int]] = MappingProxyType(
    {"F32": 4, "F16": 2, "BF16": 2}
)
_TENSOR_DTYPE_TO_MODEL_DTYPE: Final[Mapping[str, str]] = MappingProxyType(
    {"F32": "float32", "F16": "float16", "BF16": "bfloat16"}
)
_CONFIG_DTYPE_ALIASES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "float32": "float32",
        "fp32": "float32",
        "float16": "float16",
        "fp16": "float16",
        "half": "float16",
        "bfloat16": "bfloat16",
        "bf16": "bfloat16",
    }
)

TensorDescriptor = tuple[str, tuple[int, ...], tuple[int, int]]
"""``(dtype, shape, (data_start, data_end))`` for one safetensors tensor."""


class ModelLoadError(ValidationFailure):
    """Base class for typed model loading failures (stable error code, no partial state)."""

    code = "jc.model.load_failed"
    http_status = 422
    title = "Model Load Failed"
    reason_code: ClassVar[str] = "MODEL_LOAD_FAILED"

    def __init__(
        self,
        message: str,
        details: Mapping[str, Any] | None = None,
        *,
        reason: str | None = None,
    ) -> None:
        payload: dict[str, Any] = dict(details or {})
        payload.setdefault("reason", reason or self.reason_code)
        super().__init__(message, payload)

    @property
    def reason(self) -> str:
        """Stable machine-readable reason attached to this failure."""
        value = self.details.get("reason")
        return value if isinstance(value, str) else self.reason_code


class MissingModelConfigError(ModelLoadError):
    """The model directory has no readable sibling ``config.json``."""

    code = "jc.model.config_missing"
    http_status = 422
    title = "Model Configuration Missing"
    reason_code = "CONFIG_MISSING"


class ModelContractViolationError(ModelLoadError):
    """Declared configuration and tensor shapes disagree, or the model is empty."""

    code = "jc.model.contract_violation"
    http_status = 422
    title = "Model Contract Violation"
    reason_code = "CONTRACT_VIOLATION"


class UnsafeArtifactError(ArtifactRejected):
    """An artifact uses a format the platform refuses to load (extension or magic bytes)."""

    code = "jc.artifact.unsafe_format"
    http_status = 422
    title = "Unsafe Artifact Format"


class MalformedArtifactError(ArtifactRejected):
    """The safetensors container itself is structurally invalid."""

    code = "jc.artifact.malformed"
    http_status = 422
    title = "Malformed Artifact"


class TensorDosGuardError(ResourceLimitError):
    """A declared tensor exceeds a hard resource bound (rejected before allocation)."""

    code = "jc.resource.tensor_dos_guard"
    http_status = 413
    title = "Tensor Resource Limit Exceeded"


@dataclass(frozen=True)
class LoadLimits:
    """Hard, versioned bounds applied to every artifact header.

    The defaults mirror ``SPEC.md`` section 6.5 (512 MiB per model file, 4,096 tensors per
    artifact, rank <= 4) plus the pre-allocation element cap from ``T-08``/``AC-29``. A caller may
    tighten any bound; raising one beyond the platform contract is a specification violation, so
    the values below are the maximums the registry is allowed to use.

    ``allowed_dtypes`` is closed on purpose: ``I8``/``U8`` (or any other safetensors code) may be
    added only together with a new ``limits_version`` and a dtype byte-size entry, never by
    widening this tuple in place.
    """

    max_tensor_bytes: int = 64 * 1024 * 1024
    max_total_bytes: int = 512 * 1024 * 1024
    max_tensors: int = 4_096
    max_rank: int = 4
    max_dim: int = 1_000_000
    max_elements_per_tensor: int = 2_000_000
    allowed_dtypes: tuple[str, ...] = ("F32", "F16", "BF16")
    limits_version: str = "1"

    def __post_init__(self) -> None:
        bounds = {
            "max_tensor_bytes": self.max_tensor_bytes,
            "max_total_bytes": self.max_total_bytes,
            "max_tensors": self.max_tensors,
            "max_rank": self.max_rank,
            "max_dim": self.max_dim,
            "max_elements_per_tensor": self.max_elements_per_tensor,
        }
        for field_name, value in bounds.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
        if not isinstance(self.limits_version, str) or not self.limits_version.strip():
            raise ValueError("limits_version must be a non-empty string")
        if not self.allowed_dtypes:
            raise ValueError("allowed_dtypes must contain at least one safetensors dtype code")
        if len(set(self.allowed_dtypes)) != len(self.allowed_dtypes):
            raise ValueError("allowed_dtypes must not contain duplicates")
        for dtype in self.allowed_dtypes:
            if dtype not in _SAFETENSORS_DTYPE_BYTES:
                raise ValueError(
                    f"unsupported safetensors dtype in allowed_dtypes: {dtype!r} "
                    "(adding a dtype requires a new limits_version)"
                )


@dataclass(frozen=True)
class SafetensorsHeader:
    """Validated, immutable view of a safetensors header. No tensor data is read."""

    tensors: Mapping[str, TensorDescriptor]
    metadata: Mapping[str, str]
    header_bytes: int
    data_start: int

    @property
    def tensor_count(self) -> int:
        """Number of tensors declared by the header."""
        return len(self.tensors)

    @property
    def data_bytes(self) -> int:
        """Total size of the tensor data region, derived from the validated offsets."""
        if not self.tensors:
            return 0
        return max(descriptor[2][1] for descriptor in self.tensors.values())

    @property
    def dtypes(self) -> tuple[str, ...]:
        """Sorted distinct safetensors dtype codes present in the header."""
        return tuple(sorted({descriptor[0] for descriptor in self.tensors.values()}))

    @property
    def model_dtype(self) -> str:
        """The model-level dtype (``float32``/``float16``/``bfloat16``) of homogeneous tensors."""
        dtypes = self.dtypes
        if not dtypes:
            raise ModelContractViolationError(
                "model artifact declares no tensors", {"reason": "EMPTY_MODEL"}
            )
        if len(dtypes) > 1:
            raise ModelContractViolationError(
                "model artifact mixes tensor dtypes, which the registry cannot represent",
                {"dtypes": list(dtypes), "reason": "MIXED_DTYPE"},
            )
        return _TENSOR_DTYPE_TO_MODEL_DTYPE[dtypes[0]]

    def element_count(self, name: str) -> int:
        """Return the element count of a declared tensor."""
        try:
            descriptor = self.tensors[name]
        except KeyError as exc:
            raise ValidationFailure(
                "tensor is not declared by the header", {"tensor": name}
            ) from exc
        return math.prod(descriptor[1])


@dataclass(frozen=True)
class ArchitectureSummary:
    """Declared architecture facts extracted from ``config.json`` (never trusted as evidence)."""

    model_type: str
    architectures: tuple[str, ...]
    hidden_size: int | None
    num_hidden_layers: int | None
    vocab_size: int | None
    num_attention_heads: int | None
    num_key_value_heads: int | None
    intermediate_size: int | None
    num_experts: int | None
    num_experts_per_tok: int | None
    dtype: str | None
    tie_word_embeddings: bool | None
    head_dim: int | None

    @property
    def architecture(self) -> str:
        """The declared architecture class, falling back to ``model_type``."""
        if self.architectures:
            return self.architectures[0]
        return self.model_type

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly copy of the declared architecture facts.

        Absent optional fields are reported as ``None``. No value is inferred or defaulted: an
        unknown remains unknown.
        """
        return {
            "model_type": self.model_type,
            "architecture": self.architecture,
            "architectures": list(self.architectures),
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "vocab_size": self.vocab_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "intermediate_size": self.intermediate_size,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "dtype": self.dtype,
            "tie_word_embeddings": self.tie_word_embeddings,
            "head_dim": self.head_dim,
        }


@dataclass(frozen=True)
class ArtifactInspection:
    """Result of a header-only, non-allocating artifact inspection."""

    path: Path
    size: int
    sha256: str
    header: SafetensorsHeader
    architecture: ArchitectureSummary


@dataclass(frozen=True)
class FingerprintResult:
    """Neutral fingerprint of a model artifact, adaptable to the registry entity layer."""

    weights_digest: str
    config_digest: str
    param_count: int
    tensor_count: int
    file_size_bytes: int
    architecture: Mapping[str, Any]
    dtype: str
    tensor_names: tuple[str, ...]

    def to_entity(self) -> object:
        """Adapt this fingerprint to ``models.entities.ModelFingerprint``.

        The entity module is owned by the registry task, so it is imported lazily to avoid a hard
        dependency at import time. When the entity module (or the architecture entity) is not
        available, this raises a ``RuntimeError`` naming the missing adapter instead of silently
        fabricating a substitute type. Required architecture facts are never invented: an
        incomplete ``config.json`` yields a ``RuntimeError`` that lists what is missing.
        """
        try:
            module = importlib.import_module("john_connor.models.entities")
        except ImportError as exc:
            raise RuntimeError(
                "models.entities.ModelFingerprint is unavailable; the registry integration must "
                "adapt FingerprintResult before calling to_entity()"
            ) from exc
        entity_type = getattr(module, "ModelFingerprint", None)
        architecture_type = getattr(module, "ArchitectureSpec", None)
        if (
            entity_type is None
            or architecture_type is None
            or not callable(entity_type)
            or not callable(architecture_type)
        ):
            raise RuntimeError(
                "models.entities.ModelFingerprint/ArchitectureSpec are unavailable; the registry "
                "integration must adapt FingerprintResult before calling to_entity()"
            )
        required: dict[str, Any] = {
            "architecture": self.architecture.get("architecture"),
            "family": self.architecture.get("model_type"),
            "hidden_size": self.architecture.get("hidden_size"),
            "num_layers": self.architecture.get("num_hidden_layers"),
            "vocab_size": self.architecture.get("vocab_size"),
            "num_attention_heads": self.architecture.get("num_attention_heads"),
            "num_key_value_heads": self.architecture.get("num_key_value_heads"),
            "intermediate_size": self.architecture.get("intermediate_size"),
        }
        missing = sorted(key for key, value in required.items() if value is None)
        if missing:
            raise RuntimeError(
                "config.json does not declare the architecture facts required by "
                f"ModelFingerprint: {', '.join(missing)}"
            )
        try:
            architecture = architecture_type(
                architecture=required["architecture"],
                family=required["family"],
                hidden_size=required["hidden_size"],
                num_layers=required["num_layers"],
                vocab_size=required["vocab_size"],
                num_attention_heads=required["num_attention_heads"],
                num_key_value_heads=required["num_key_value_heads"],
                intermediate_size=required["intermediate_size"],
                dtype=self.dtype,
                num_experts=self.architecture.get("num_experts"),
                experts_per_tok=self.architecture.get("num_experts_per_tok"),
                model_type=required["family"],
            )
            entity: object = entity_type(
                weights_digest=self.weights_digest,
                config_digest=self.config_digest,
                param_count=self.param_count,
                tensor_count=self.tensor_count,
                file_size_bytes=self.file_size_bytes,
                architecture=architecture,
            )
        except TypeError as exc:
            raise RuntimeError(
                "models.entities.ModelFingerprint does not accept the FingerprintResult fields; "
                "update the registry adapter to match the entity constructor"
            ) from exc
        return entity


def _reject_unsafe(message: str, reason: str, details: Mapping[str, Any] | None = None) -> NoReturn:
    payload: dict[str, Any] = dict(details or {})
    payload["reason"] = reason
    raise UnsafeArtifactError(message, payload)


def _reject_malformed(
    message: str, reason: str, details: Mapping[str, Any] | None = None
) -> NoReturn:
    payload: dict[str, Any] = dict(details or {})
    payload["reason"] = reason
    raise MalformedArtifactError(message, payload)


def _reject_dos(message: str, reason: str, details: Mapping[str, Any] | None = None) -> NoReturn:
    payload: dict[str, Any] = dict(details or {})
    payload["reason"] = reason
    raise TensorDosGuardError(message, payload)


def _require_regular_file(path: Path) -> None:
    try:
        status = path.stat()
    except OSError as exc:
        raise ModelLoadError(
            "artifact path is missing or unreadable",
            {"path": str(path), "reason": "PATH_UNREADABLE"},
        ) from exc
    if not stat.S_ISREG(status.st_mode):
        raise ModelLoadError(
            "artifact path is not a regular file",
            {"path": str(path), "reason": "PATH_NOT_FILE"},
        )


def _assert_not_pickle(prefix: bytes, path: Path) -> None:
    for magic in _PICKLE_MAGICS:
        if prefix.startswith(magic):
            _reject_unsafe(
                "artifact begins with pickle magic bytes",
                "PICKLE_MAGIC",
                {"path": str(path), "magic_hex": prefix[:2].hex()},
            )


def _decode_header_length(prefix: bytes, file_size: int, path: Path) -> int:
    if len(prefix) != _HEADER_LENGTH_BYTES:
        _reject_malformed(
            "artifact is shorter than the safetensors 8-byte header length prefix",
            "TRUNCATED_HEADER",
            {"path": str(path), "file_size": file_size, "read_bytes": len(prefix)},
        )
    header_length = int.from_bytes(prefix, "little")
    if (
        header_length == 0
        or header_length > _MAX_HEADER_BYTES
        or _HEADER_LENGTH_BYTES + header_length > file_size
    ):
        _reject_malformed(
            "safetensors header length is zero, above the cap, or larger than the file",
            "HEADER_LENGTH_INVALID",
            {
                "path": str(path),
                "header_length": header_length,
                "file_size": file_size,
                "max_header_bytes": _MAX_HEADER_BYTES,
            },
        )
    return header_length


class _DuplicateJsonKeyError(ValueError):
    """Raised by the JSON object hook when a document repeats a key."""

    def __init__(self, key: str) -> None:
        super().__init__(f"duplicate JSON object key: {key!r}")
        self.key = key


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKeyError(key)
        result[key] = value
    return result


def _decode_header_document(raw_header: bytes, path: Path) -> dict[Any, Any]:
    try:
        text = raw_header.decode("utf-8")
    except UnicodeDecodeError as exc:
        _reject_malformed(
            "safetensors header is not valid UTF-8",
            "HEADER_NOT_UTF8",
            {"path": str(path), "error": type(exc).__name__},
        )
    try:
        document = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except _DuplicateJsonKeyError as exc:
        _reject_malformed(
            "safetensors header repeats a JSON object key",
            "DUPLICATE_KEYS",
            {"path": str(path), "key": exc.key},
        )
    except (json.JSONDecodeError, ValueError) as exc:
        _reject_malformed(
            "safetensors header is not valid JSON",
            "HEADER_NOT_JSON",
            {"path": str(path), "error": type(exc).__name__},
        )
    if not isinstance(document, dict):
        _reject_malformed(
            "safetensors header must be a JSON object",
            "HEADER_NOT_OBJECT",
            {"path": str(path), "root_type": type(document).__name__},
        )
    return document


def _validate_metadata(value: Any, path: Path) -> dict[str, str]:
    if not isinstance(value, dict):
        _reject_malformed(
            "__metadata__ must be a JSON object",
            "METADATA_INVALID",
            {"path": str(path), "value_type": type(value).__name__},
        )
    metadata: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            _reject_malformed(
                "__metadata__ keys and values must be strings",
                "METADATA_INVALID",
                {"path": str(path), "key": repr(key), "value_type": type(item).__name__},
            )
        metadata[key] = item
    return metadata


def _validate_tensor_name(name: str, path: Path) -> None:
    if not name or len(name) > _MAX_TENSOR_NAME_LENGTH:
        _reject_malformed(
            "tensor name is empty or above the length cap",
            "TENSOR_NAME_INVALID",
            {"path": str(path), "name_length": len(name)},
        )


def _parse_shape(name: str, raw_shape: Any, limits: LoadLimits, path: Path) -> tuple[int, ...]:
    if not isinstance(raw_shape, list):
        _reject_malformed(
            "tensor shape must be a JSON array",
            "SHAPE_INVALID",
            {"path": str(path), "tensor": name, "shape_type": type(raw_shape).__name__},
        )
    if len(raw_shape) > limits.max_rank:
        _reject_dos(
            "tensor rank exceeds the declared limit",
            "RANK_EXCEEDED",
            {
                "path": str(path),
                "tensor": name,
                "rank": len(raw_shape),
                "max_rank": limits.max_rank,
            },
        )
    dimensions: list[int] = []
    elements = 1
    for index, dimension in enumerate(raw_shape):
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            _reject_malformed(
                "tensor dimensions must be integers",
                "SHAPE_INVALID",
                {"path": str(path), "tensor": name, "dimension_index": index},
            )
        if dimension < 1 or dimension > limits.max_dim:
            _reject_dos(
                "tensor dimension is outside the permitted range",
                "INVALID_DIMENSION",
                {
                    "path": str(path),
                    "tensor": name,
                    "dimension_index": index,
                    "dimension": dimension,
                    "max_dim": limits.max_dim,
                },
            )
        elements *= dimension
        if elements > _MAX_INT64:
            _reject_dos(
                "tensor element count overflows int64",
                "INT64_OVERFLOW",
                {"path": str(path), "tensor": name, "element_count": elements},
            )
        dimensions.append(dimension)
    if elements > limits.max_elements_per_tensor:
        _reject_dos(
            "tensor element count exceeds the pre-allocation cap",
            "ELEMENT_COUNT_EXCEEDED",
            {
                "path": str(path),
                "tensor": name,
                "element_count": elements,
                "max_elements": limits.max_elements_per_tensor,
            },
        )
    return tuple(dimensions)


def _parse_offsets(name: str, raw_offsets: Any, data_size: int, path: Path) -> tuple[int, int]:
    if not isinstance(raw_offsets, list) or len(raw_offsets) != _OFFSET_FIELD_COUNT:
        _reject_malformed(
            "tensor data_offsets must be a two-element JSON array",
            "OFFSET_INVALID",
            {"path": str(path), "tensor": name},
        )
    start, end = raw_offsets
    for offset in (start, end):
        if isinstance(offset, bool) or not isinstance(offset, int):
            _reject_malformed(
                "tensor data offsets must be integers",
                "OFFSET_INVALID",
                {"path": str(path), "tensor": name},
            )
    if start < 0 or end <= start:
        _reject_malformed(
            "tensor data offsets must satisfy 0 <= start < end",
            "OFFSET_INVALID",
            {"path": str(path), "tensor": name, "start": start, "end": end},
        )
    if end > data_size:
        _reject_malformed(
            "tensor data offsets point outside the tensor data region",
            "OFFSET_OUT_OF_RANGE",
            {"path": str(path), "tensor": name, "end": end, "data_size": data_size},
        )
    return start, end


def _parse_tensor_descriptor(
    name: str,
    raw_spec: Any,
    data_size: int,
    limits: LoadLimits,
    path: Path,
) -> tuple[TensorDescriptor, int]:
    if not isinstance(raw_spec, dict) or set(raw_spec) != _TENSOR_SPEC_KEYS:
        _reject_malformed(
            "tensor entry must contain exactly dtype, shape and data_offsets",
            "TENSOR_ENTRY_INVALID",
            {"path": str(path), "tensor": name},
        )
    dtype = raw_spec["dtype"]
    if not isinstance(dtype, str) or dtype not in limits.allowed_dtypes:
        _reject_unsafe(
            "tensor dtype is not in the allowed safetensors dtype set",
            "UNSUPPORTED_DTYPE",
            {
                "path": str(path),
                "tensor": name,
                "dtype": dtype if isinstance(dtype, str) else repr(dtype),
                "allowed_dtypes": list(limits.allowed_dtypes),
            },
        )
    shape = _parse_shape(name, raw_spec["shape"], limits, path)
    elements = math.prod(shape)
    start, end = _parse_offsets(name, raw_spec["data_offsets"], data_size, path)
    expected_bytes = elements * _SAFETENSORS_DTYPE_BYTES[dtype]
    byte_length = end - start
    if byte_length != expected_bytes:
        _reject_malformed(
            "tensor byte range disagrees with its dtype and element count",
            "OFFSET_BYTES_MISMATCH",
            {
                "path": str(path),
                "tensor": name,
                "declared_bytes": byte_length,
                "expected_bytes": expected_bytes,
            },
        )
    if byte_length > limits.max_tensor_bytes:
        _reject_dos(
            "tensor byte size exceeds the per-tensor cap",
            "TENSOR_BYTES_EXCEEDED",
            {
                "path": str(path),
                "tensor": name,
                "bytes": byte_length,
                "max_tensor_bytes": limits.max_tensor_bytes,
            },
        )
    return (dtype, shape, (start, end)), byte_length


def _validate_data_region(intervals: list[tuple[int, int]], data_size: int, path: Path) -> None:
    if not intervals:
        if data_size != 0:
            _reject_malformed(
                "artifact declares no tensors but carries trailing data",
                "DATA_REGION_MISMATCH",
                {"path": str(path), "data_size": data_size},
            )
        return
    cursor = 0
    for start, end in sorted(intervals):
        if start < cursor:
            _reject_malformed(
                "tensor data offsets overlap",
                "OVERLAPPING_OFFSETS",
                {"path": str(path), "start": start, "previous_end": cursor},
            )
        if start != cursor:
            _reject_malformed(
                "tensor data offsets leave a gap",
                "GAPPED_OFFSETS",
                {"path": str(path), "start": start, "expected_start": cursor},
            )
        cursor = end
    if cursor != data_size:
        _reject_malformed(
            "tensor data offsets do not cover the file's data region exactly",
            "DATA_REGION_MISMATCH",
            {"path": str(path), "covered_bytes": cursor, "data_size": data_size},
        )


def _build_header(
    document: dict[Any, Any],
    header_length: int,
    data_size: int,
    limits: LoadLimits,
    path: Path,
) -> SafetensorsHeader:
    metadata = _validate_metadata(document.get(_METADATA_KEY, {}), path)
    tensors: dict[str, TensorDescriptor] = {}
    intervals: list[tuple[int, int]] = []
    total_bytes = 0
    for raw_name, raw_spec in document.items():
        if raw_name == _METADATA_KEY:
            continue
        if not isinstance(raw_name, str):
            _reject_malformed(
                "tensor names must be strings",
                "TENSOR_NAME_INVALID",
                {"path": str(path), "name_type": type(raw_name).__name__},
            )
        name = raw_name
        _validate_tensor_name(name, path)
        descriptor, byte_length = _parse_tensor_descriptor(name, raw_spec, data_size, limits, path)
        tensors[name] = descriptor
        intervals.append(descriptor[2])
        total_bytes += byte_length
        if len(tensors) > limits.max_tensors:
            _reject_dos(
                "artifact declares more tensors than the limit allows",
                "TOO_MANY_TENSORS",
                {
                    "path": str(path),
                    "tensor_count": len(tensors),
                    "max_tensors": limits.max_tensors,
                },
            )
        if total_bytes > limits.max_total_bytes:
            _reject_dos(
                "artifact declares more tensor bytes than the limit allows",
                "TOTAL_BYTES_EXCEEDED",
                {
                    "path": str(path),
                    "total_bytes": total_bytes,
                    "max_total_bytes": limits.max_total_bytes,
                },
            )
    _validate_data_region(intervals, data_size, path)
    return SafetensorsHeader(
        tensors=MappingProxyType(tensors),
        metadata=MappingProxyType(metadata),
        header_bytes=header_length,
        data_start=_HEADER_LENGTH_BYTES + header_length,
    )


def parse_safetensors_header(path: Path, limits: LoadLimits) -> SafetensorsHeader:
    """Parse and validate a safetensors header without allocating tensor storage.

    Raises:
        ModelLoadError: The path is missing, unreadable or not a regular file.
        UnsafeArtifactError: The file begins with pickle magic or uses an unsupported dtype.
        MalformedArtifactError: The container structure, JSON, offsets or metadata are invalid.
        TensorDosGuardError: A declared rank, dimension, element count, byte count or tensor count
            exceeds ``limits``.
    """
    candidate = Path(path)
    _require_regular_file(candidate)
    file_size = candidate.stat().st_size
    with candidate.open("rb") as handle:
        length_prefix = handle.read(_HEADER_LENGTH_BYTES)
        _assert_not_pickle(length_prefix, candidate)
        header_length = _decode_header_length(length_prefix, file_size, candidate)
        raw_header = handle.read(header_length)
    if len(raw_header) != header_length:
        _reject_malformed(
            "safetensors header is truncated",
            "TRUNCATED_HEADER",
            {
                "path": str(candidate),
                "declared_bytes": header_length,
                "read_bytes": len(raw_header),
            },
        )
    document = _decode_header_document(raw_header, candidate)
    data_size = file_size - _HEADER_LENGTH_BYTES - header_length
    return _build_header(document, header_length, data_size, limits, candidate)


def assert_safe_artifact(path: Path) -> None:
    """Reject any artifact that is not a structurally credible ``.safetensors`` file.

    The check happens before any JSON decoder or tensor library is involved: extension allowlist,
    pickle magic bytes, a non-zero bounded little-endian header length that fits inside the file,
    and a header that starts with a JSON object.

    Raises:
        ModelLoadError: The path is missing or not a regular file.
        UnsafeArtifactError: Extension or magic bytes identify a forbidden format.
        MalformedArtifactError: The file is too short or its length prefix is invalid.
    """
    candidate = Path(path)
    _require_regular_file(candidate)
    suffix = candidate.suffix.lower()
    if suffix != SAFE_EXTENSION:
        _reject_unsafe(
            "only .safetensors artifacts are loadable",
            "UNSAFE_EXTENSION",
            {
                "path": str(candidate),
                "suffix": suffix or "<none>",
                "rejected_extensions": sorted(UNSAFE_EXTENSIONS),
            },
        )
    file_size = candidate.stat().st_size
    with candidate.open("rb") as handle:
        length_prefix = handle.read(_HEADER_LENGTH_BYTES)
        _assert_not_pickle(length_prefix, candidate)
        _decode_header_length(length_prefix, file_size, candidate)
        first_header_byte = handle.read(1)
    if first_header_byte != b"{":
        _reject_malformed(
            "safetensors header does not start with a JSON object",
            "HEADER_NOT_OBJECT",
            {"path": str(candidate), "first_byte_hex": first_header_byte.hex()},
        )


def _read_model_config(config_path: Path) -> dict[str, Any]:
    try:
        status = config_path.stat()
    except OSError as exc:
        raise MissingModelConfigError(
            "model directory requires a readable sibling config.json",
            {"path": str(config_path), "reason": "CONFIG_MISSING"},
        ) from exc
    if not stat.S_ISREG(status.st_mode):
        raise ModelLoadError(
            "config.json is not a regular file",
            {"path": str(config_path), "reason": "CONFIG_INVALID"},
        )
    if status.st_size > _MAX_CONFIG_BYTES:
        raise ModelLoadError(
            "config.json exceeds the configuration size cap",
            {
                "path": str(config_path),
                "size_bytes": status.st_size,
                "max_bytes": _MAX_CONFIG_BYTES,
                "reason": "CONFIG_TOO_LARGE",
            },
        )
    try:
        raw_config = config_path.read_bytes()
    except OSError as exc:
        raise ModelLoadError(
            "config.json is unreadable",
            {"path": str(config_path), "reason": "CONFIG_UNREADABLE"},
        ) from exc
    try:
        text = raw_config.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ModelLoadError(
            "config.json is not valid UTF-8",
            {"path": str(config_path), "error": type(exc).__name__, "reason": "CONFIG_INVALID"},
        ) from exc
    try:
        parsed = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ModelLoadError(
            "config.json is not valid JSON",
            {"path": str(config_path), "error": type(exc).__name__, "reason": "CONFIG_INVALID"},
        ) from exc
    if not isinstance(parsed, dict):
        raise ModelLoadError(
            "config.json root must be a JSON object",
            {
                "path": str(config_path),
                "root_type": type(parsed).__name__,
                "reason": "CONFIG_INVALID",
            },
        )
    return parsed


def _optional_positive_int(config: Mapping[str, Any], key: str) -> int | None:
    value = config.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelLoadError(
            f"config field {key!r} must be a positive integer",
            {"field": key, "value_type": type(value).__name__, "reason": "CONFIG_INVALID"},
        )
    return value


def _parse_architectures(config: Mapping[str, Any]) -> tuple[str, ...]:
    raw_architectures = config.get("architectures")
    if raw_architectures is None:
        return ()
    if not isinstance(raw_architectures, list) or not all(
        isinstance(item, str) and item.strip() for item in raw_architectures
    ):
        raise ModelLoadError(
            "config field 'architectures' must be an array of non-empty strings",
            {"field": "architectures", "reason": "CONFIG_INVALID"},
        )
    return tuple(item.strip() for item in raw_architectures)


def _parse_declared_dtype(config: Mapping[str, Any]) -> str | None:
    raw_dtype = config.get("torch_dtype", config.get("dtype"))
    if raw_dtype is None:
        return None
    if not isinstance(raw_dtype, str):
        raise ModelLoadError(
            "declared dtype must be a string",
            {"field": "torch_dtype/dtype", "reason": "CONFIG_INVALID"},
        )
    dtype = _CONFIG_DTYPE_ALIASES.get(raw_dtype.strip().lower())
    if dtype is None:
        raise ModelLoadError(
            "declared dtype is not supported by the CPU profile",
            {"dtype": raw_dtype, "reason": "UNSUPPORTED_DTYPE"},
        )
    return dtype


def _parse_tie_word_embeddings(config: Mapping[str, Any]) -> bool | None:
    raw_tie = config.get("tie_word_embeddings")
    if raw_tie is None:
        return None
    if not isinstance(raw_tie, bool):
        raise ModelLoadError(
            "tie_word_embeddings must be a boolean",
            {"field": "tie_word_embeddings", "reason": "CONFIG_INVALID"},
        )
    return raw_tie


def _validate_attention_geometry(
    hidden_size: int | None,
    num_attention_heads: int | None,
    num_key_value_heads: int | None,
    head_dim: int | None,
) -> None:
    if (
        num_attention_heads is not None
        and num_key_value_heads is not None
        and num_key_value_heads > num_attention_heads
    ):
        raise ModelLoadError(
            "num_key_value_heads cannot exceed num_attention_heads",
            {
                "field": "num_key_value_heads",
                "num_key_value_heads": num_key_value_heads,
                "num_attention_heads": num_attention_heads,
                "reason": "CONFIG_INVALID",
            },
        )
    if (
        hidden_size is not None
        and num_attention_heads is not None
        and head_dim is None
        and hidden_size % num_attention_heads != 0
    ):
        raise ModelLoadError(
            "hidden_size must be divisible by num_attention_heads when head_dim is absent",
            {
                "field": "hidden_size",
                "hidden_size": hidden_size,
                "num_attention_heads": num_attention_heads,
                "reason": "CONFIG_INVALID",
            },
        )


def _parse_architecture(config: Mapping[str, Any]) -> ArchitectureSummary:
    raw_model_type = config.get("model_type")
    if not isinstance(raw_model_type, str) or not raw_model_type.strip():
        raise ModelLoadError(
            "config.json must declare a non-empty model_type",
            {"field": "model_type", "reason": "ARCHITECTURE_UNDECLARED"},
        )
    hidden_size = _optional_positive_int(config, "hidden_size")
    num_attention_heads = _optional_positive_int(config, "num_attention_heads")
    num_key_value_heads = _optional_positive_int(config, "num_key_value_heads")
    head_dim = _optional_positive_int(config, "head_dim")
    _validate_attention_geometry(hidden_size, num_attention_heads, num_key_value_heads, head_dim)
    return ArchitectureSummary(
        model_type=raw_model_type.strip(),
        architectures=_parse_architectures(config),
        hidden_size=hidden_size,
        num_hidden_layers=_optional_positive_int(config, "num_hidden_layers"),
        vocab_size=_optional_positive_int(config, "vocab_size"),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        intermediate_size=_optional_positive_int(config, "intermediate_size"),
        num_experts=_optional_positive_int(config, "num_experts"),
        num_experts_per_tok=_optional_positive_int(config, "num_experts_per_tok"),
        dtype=_parse_declared_dtype(config),
        tie_word_embeddings=_parse_tie_word_embeddings(config),
        head_dim=head_dim,
    )


def _canonical_config_bytes(config: Mapping[str, Any]) -> bytes:
    try:
        encoded = json.dumps(
            config,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ModelLoadError(
            "config.json cannot be canonicalized (non-finite or non-JSON values)",
            {"error": type(exc).__name__, "reason": "CONFIG_INVALID"},
        ) from exc
    return encoded.encode("utf-8")


def inspect_artifact(path: Path, limits: LoadLimits) -> ArtifactInspection:
    """Inspect a safetensors artifact and its sibling ``config.json``.

    Raises:
        UnsafeArtifactError: The artifact format is forbidden.
        MalformedArtifactError: The safetensors container is invalid.
        TensorDosGuardError: A declared tensor exceeds ``limits``.
        MissingModelConfigError: The sibling ``config.json`` is absent.
        ModelLoadError: ``config.json`` is unreadable or invalid.
    """
    candidate = Path(path)
    assert_safe_artifact(candidate)
    header = parse_safetensors_header(candidate, limits)
    architecture = _parse_architecture(_read_model_config(candidate.with_name("config.json")))
    return ArtifactInspection(
        path=candidate,
        size=candidate.stat().st_size,
        sha256=sha256_file(candidate),
        header=header,
        architecture=architecture,
    )


def fingerprint_artifact(path: Path, limits: LoadLimits) -> FingerprintResult:
    """Compute the neutral fingerprint of a model artifact (header-only, streaming digest)."""
    inspection = inspect_artifact(path, limits)
    header = inspection.header
    if header.tensor_count == 0:
        raise ModelContractViolationError(
            "model artifact declares no tensors",
            {"path": str(inspection.path), "reason": "EMPTY_MODEL"},
        )
    param_count = 0
    for descriptor in header.tensors.values():
        param_count += math.prod(descriptor[1])
    if param_count <= 0:
        raise ModelContractViolationError(
            "model artifact declares a non-positive parameter count",
            {"path": str(inspection.path), "param_count": param_count, "reason": "EMPTY_MODEL"},
        )
    config = _read_model_config(inspection.path.with_name("config.json"))
    return FingerprintResult(
        weights_digest=inspection.sha256,
        config_digest=sha256_bytes(_canonical_config_bytes(config)),
        param_count=param_count,
        tensor_count=header.tensor_count,
        file_size_bytes=inspection.size,
        architecture=MappingProxyType(inspection.architecture.as_dict()),
        dtype=header.model_dtype,
        tensor_names=tuple(sorted(header.tensors)),
    )


__all__ = [
    "SAFE_EXTENSION",
    "UNSAFE_EXTENSIONS",
    "ArchitectureSummary",
    "ArtifactInspection",
    "FingerprintResult",
    "LoadLimits",
    "MalformedArtifactError",
    "MissingModelConfigError",
    "ModelContractViolationError",
    "ModelLoadError",
    "SafetensorsHeader",
    "TensorDescriptor",
    "TensorDosGuardError",
    "UnsafeArtifactError",
    "assert_safe_artifact",
    "fingerprint_artifact",
    "inspect_artifact",
    "parse_safetensors_header",
]
