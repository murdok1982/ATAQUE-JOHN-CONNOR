"""Safetensors-only model loader with a fail-closed path and shape contract.

``SafeModelLoader`` is the registry's only entry point for reading a local model directory. It
resolves the caller-provided path (optionally inside an explicit ``allowed_root``), refuses unsafe
weight formats by name before reading content, inspects the safetensors header without allocating
tensors, and — for :meth:`SafeModelLoader.validate` — checks the declared architecture against the
tensor shapes before the registry can commit a row.

The loader is read-only: it never rewrites ``config.json``, never copies weights into the
repository, and never downloads anything. NaN/Inf weight *values* cannot be observed from a header;
that check belongs to the tensor materialization boundary (model provider), not to this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from john_connor.core.errors import ConfigurationError, SecurityViolation
from john_connor.models.fingerprint import (
    UNSAFE_EXTENSIONS,
    ArchitectureSummary,
    ArtifactInspection,
    FingerprintResult,
    LoadLimits,
    MalformedArtifactError,
    MissingModelConfigError,
    ModelContractViolationError,
    ModelLoadError,
    SafetensorsHeader,
    TensorDosGuardError,
    UnsafeArtifactError,
    assert_safe_artifact,
    fingerprint_artifact,
    inspect_artifact,
    parse_safetensors_header,
)

MODEL_FILE_NAME: Final[str] = "model.safetensors"
"""Canonical weights file name inside a model directory."""

CONFIG_FILE_NAME: Final[str] = "config.json"
"""Canonical architecture configuration file name beside the weights."""

_LAYER_TENSOR_PATTERN: Final[re.Pattern[str]] = re.compile(r"model\.layers\.(\d+)")
_ATTENTION_WEIGHT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight"
)
_ROUTER_WEIGHT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"model\.layers\.\d+\.mlp\.gate\.weight"
)
_NORM_WEIGHT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"model\.norm\.weight"
    r"|model\.layers\.\d+\.(?:input_layernorm|post_attention_layernorm)\.weight"
)
_EMBEDDING_NAMES: Final[tuple[str, ...]] = (
    "model.embed_tokens.weight",
    "embed_tokens.weight",
    "transformer.wte.weight",
)


@dataclass(frozen=True)
class _LocatedArtifact:
    """Resolved on-disk locations for one model input."""

    path: Path
    model_file: Path
    config_file: Path


@dataclass(frozen=True)
class _LocatedWeights:
    """Resolved weights file for header-only queries that do not need a config."""

    path: Path
    model_file: Path


class SafeModelLoader:
    """Load model metadata from a local directory or a single safetensors file.

    Args:
        limits: Hard header bounds. Defaults to :class:`LoadLimits` (the platform contract).
        allowed_root: When provided, every resolved path — model file, config file and symlink
            target — must live under this directory. A path that escapes it is rejected with a
            ``HIGH`` :class:`SecurityViolation` after symlink resolution.
    """

    def __init__(
        self,
        limits: LoadLimits | None = None,
        *,
        allowed_root: Path | str | None = None,
    ) -> None:
        if limits is not None and not isinstance(limits, LoadLimits):
            raise TypeError("limits must be a LoadLimits instance")
        self._limits: LoadLimits = LoadLimits() if limits is None else limits
        self._allowed_root = self._resolve_allowed_root(allowed_root)

    @property
    def limits(self) -> LoadLimits:
        """The hard header bounds enforced by this loader."""
        return self._limits

    @property
    def allowed_root(self) -> Path | None:
        """The resolved containment root, or ``None`` when unconstrained."""
        return self._allowed_root

    def inspect(self, path: Path | str) -> ArtifactInspection:
        """Inspect a model directory or safetensors file without allocating tensors."""
        located = self._locate(path)
        return inspect_artifact(located.model_file, self._limits)

    def fingerprint(self, path: Path | str) -> FingerprintResult:
        """Compute weights/config digests and exact param/tensor counts."""
        located = self._locate(path)
        return fingerprint_artifact(located.model_file, self._limits)

    def validate(self, path: Path | str) -> ArtifactInspection:
        """Inspect a model and enforce the declared-vs-actual architecture contract.

        This is the call the registry must make before opening a write transaction: a returned
        inspection has a non-empty tensor set, homogeneous supported dtypes, and shapes that agree
        with the declared architecture (embeddings, final/per-layer norms, attention projections,
        router gates and layer depth).

        Raises:
            ModelContractViolationError: ``SHAPE_CONTRACT_VIOLATION``, ``DTYPE_CONTRACT_VIOLATION``,
                ``LAYER_INDEX_OUT_OF_RANGE``, ``EMPTY_MODEL``, ``MIXED_DTYPE`` or
                ``CONTRACT_CONFIG_INVALID``.
        """
        located = self._locate(path)
        inspection = inspect_artifact(located.model_file, self._limits)
        _enforce_architecture_contract(inspection)
        return inspection

    def _resolve_allowed_root(self, allowed_root: Path | str | None) -> Path | None:
        if allowed_root is None:
            return None
        try:
            root = Path(allowed_root).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ConfigurationError(
                "allowed_root must be an existing, resolvable directory",
                {"allowed_root": str(allowed_root)},
            ) from exc
        if not root.is_dir():
            raise ConfigurationError(
                "allowed_root must be a directory",
                {"allowed_root": str(root)},
            )
        return root

    def _resolve(self, path: Path | str) -> Path:
        candidate = Path(path).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ModelLoadError(
                "model path does not exist or cannot be resolved",
                {"path": str(path), "reason": "PATH_MISSING"},
            ) from exc
        root = self._allowed_root
        if root is not None and not resolved.is_relative_to(root):
            raise SecurityViolation(
                "model path resolves outside the allowed root (path traversal guard)",
                {"path": str(resolved), "allowed_root": str(root)},
                severity="HIGH",
            )
        return resolved

    def _require_config(self, candidate: Path) -> Path:
        try:
            resolved = self._resolve(candidate)
        except ModelLoadError as exc:
            if exc.reason != "PATH_MISSING":
                raise
            raise MissingModelConfigError(
                "model requires a readable sibling config.json",
                {"path": str(candidate), "reason": "CONFIG_MISSING"},
            ) from exc
        if not resolved.is_file():
            raise ModelLoadError(
                "config.json is not a regular file",
                {"path": str(resolved), "reason": "CONFIG_INVALID"},
            )
        return resolved

    def _require_model_file(self, candidate: Path) -> Path:
        try:
            return self._resolve(candidate)
        except ModelLoadError as exc:
            if exc.reason != "PATH_MISSING":
                raise
            _reject_unsafe_weight_sibling(candidate.parent)
            raise ModelLoadError(
                "model directory does not contain model.safetensors",
                {
                    "path": str(candidate.parent),
                    "reason": "WEIGHTS_MISSING",
                    "expected_file": MODEL_FILE_NAME,
                },
            ) from exc

    def _locate(self, path: Path | str) -> _LocatedArtifact:
        resolved = self._resolve(path)
        if resolved.is_dir():
            model_file = self._require_model_file(resolved / MODEL_FILE_NAME)
            config_file = self._require_config(resolved / CONFIG_FILE_NAME)
            return _LocatedArtifact(path=resolved, model_file=model_file, config_file=config_file)
        if not resolved.is_file():
            raise ModelLoadError(
                "model path is neither a directory nor a regular file",
                {"path": str(resolved), "reason": "PATH_NOT_FILE"},
            )
        assert_safe_artifact(resolved)
        config_file = self._require_config(resolved.with_name(CONFIG_FILE_NAME))
        return _LocatedArtifact(path=resolved, model_file=resolved, config_file=config_file)

    def _locate_weights(self, path: Path | str) -> _LocatedWeights:
        resolved = self._resolve(path)
        if resolved.is_dir():
            model_file = self._require_model_file(resolved / MODEL_FILE_NAME)
            return _LocatedWeights(path=resolved, model_file=model_file)
        if not resolved.is_file():
            raise ModelLoadError(
                "model path is neither a directory nor a regular file",
                {"path": str(resolved), "reason": "PATH_NOT_FILE"},
            )
        assert_safe_artifact(resolved)
        return _LocatedWeights(path=resolved, model_file=resolved)


def _reject_unsafe_weight_sibling(directory: Path) -> None:
    for suffix in sorted(UNSAFE_EXTENSIONS):
        candidate = directory / f"model{suffix}"
        if candidate.exists():
            raise UnsafeArtifactError(
                "model directory ships an unsafe (non-safetensors) weights artifact",
                {
                    "path": str(candidate),
                    "suffix": suffix,
                    "reason": "UNSAFE_EXTENSION",
                    "rejected_extensions": sorted(UNSAFE_EXTENSIONS),
                },
            )


def _require_shape(
    header: SafetensorsHeader, name: str, expected: tuple[int, ...], consequence: str
) -> None:
    actual = header.tensors[name][1]
    if actual != expected:
        raise ModelContractViolationError(
            f"tensor {name!r} shape {list(actual)} violates the declared {consequence} shape "
            f"{list(expected)}",
            {
                "tensor": name,
                "actual_shape": list(actual),
                "expected_shape": list(expected),
                "contract": consequence,
                "reason": "SHAPE_CONTRACT_VIOLATION",
            },
        )


def _derive_head_dim(architecture: ArchitectureSummary, hidden: int, heads: int) -> int:
    if architecture.head_dim is not None:
        return architecture.head_dim
    if hidden % heads != 0:
        raise ModelContractViolationError(
            "hidden_size is not divisible by num_attention_heads and head_dim is absent",
            {
                "hidden_size": hidden,
                "num_attention_heads": heads,
                "reason": "CONTRACT_CONFIG_INVALID",
            },
        )
    return hidden // heads


def _check_dtype_contract(inspection: ArtifactInspection) -> None:
    declared = inspection.architecture.dtype
    if declared is None:
        return
    actual = inspection.header.model_dtype
    if declared != actual:
        raise ModelContractViolationError(
            "declared config dtype disagrees with the safetensors tensor dtype",
            {
                "declared_dtype": declared,
                "tensor_dtype": actual,
                "reason": "DTYPE_CONTRACT_VIOLATION",
            },
        )


def _check_layer_depth(inspection: ArtifactInspection) -> None:
    declared_layers = inspection.architecture.num_hidden_layers
    if declared_layers is None:
        return
    for name in inspection.header.tensors:
        match = _LAYER_TENSOR_PATTERN.match(name)
        if match is None:
            continue
        layer_index = int(match.group(1))
        if layer_index >= declared_layers:
            raise ModelContractViolationError(
                "tensor references a layer index beyond the declared depth",
                {
                    "tensor": name,
                    "layer_index": layer_index,
                    "num_hidden_layers": declared_layers,
                    "reason": "LAYER_INDEX_OUT_OF_RANGE",
                },
            )


def _check_embeddings(inspection: ArtifactInspection) -> None:
    architecture = inspection.architecture
    header = inspection.header
    hidden = architecture.hidden_size
    vocab = architecture.vocab_size
    if hidden is None or vocab is None:
        return
    for name in _EMBEDDING_NAMES:
        if name in header.tensors:
            _require_shape(header, name, (vocab, hidden), "embedding")
    if "lm_head.weight" in header.tensors and architecture.tie_word_embeddings is not True:
        _require_shape(header, "lm_head.weight", (vocab, hidden), "language-model head")


def _check_norms(inspection: ArtifactInspection) -> None:
    architecture = inspection.architecture
    header = inspection.header
    hidden = architecture.hidden_size
    if hidden is None:
        return
    for name in header.tensors:
        if _NORM_WEIGHT_PATTERN.fullmatch(name):
            _require_shape(header, name, (hidden,), "normalization")


def _check_attention(inspection: ArtifactInspection) -> None:
    architecture = inspection.architecture
    header = inspection.header
    hidden = architecture.hidden_size
    heads = architecture.num_attention_heads
    if hidden is None or heads is None:
        return
    head_dim = _derive_head_dim(architecture, hidden, heads)
    query_out = heads * head_dim
    kv_heads = architecture.num_key_value_heads or heads
    key_value_out = kv_heads * head_dim
    expected_by_projection: dict[str, tuple[int, int]] = {
        "q_proj": (query_out, hidden),
        "k_proj": (key_value_out, hidden),
        "v_proj": (key_value_out, hidden),
        "o_proj": (hidden, query_out),
    }
    for name in header.tensors:
        match = _ATTENTION_WEIGHT_PATTERN.fullmatch(name)
        if match is None:
            continue
        projection = match.group(1)
        _require_shape(header, name, expected_by_projection[projection], "attention projection")


def _check_router(inspection: ArtifactInspection) -> None:
    architecture = inspection.architecture
    header = inspection.header
    hidden = architecture.hidden_size
    num_experts = architecture.num_experts
    if hidden is None or num_experts is None:
        return
    for name in header.tensors:
        if _ROUTER_WEIGHT_PATTERN.fullmatch(name):
            _require_shape(header, name, (num_experts, hidden), "mixture-of-experts router")


def _enforce_architecture_contract(inspection: ArtifactInspection) -> None:
    if inspection.header.tensor_count == 0:
        raise ModelContractViolationError(
            "model artifact declares no tensors",
            {"path": str(inspection.path), "reason": "EMPTY_MODEL"},
        )
    _check_dtype_contract(inspection)
    _check_layer_depth(inspection)
    _check_embeddings(inspection)
    _check_norms(inspection)
    _check_attention(inspection)
    _check_router(inspection)


def load_tensor_names(
    path: Path | str,
    limits: LoadLimits | None = None,
    *,
    allowed_root: Path | str | None = None,
) -> tuple[str, ...]:
    """Return the sorted tensor names declared by a model's header.

    Only the header is read: no config and no tensor data are required, which makes this safe for
    pre-flight checks before a registry transaction exists.
    """
    loader = SafeModelLoader(limits, allowed_root=allowed_root)
    located = loader._locate_weights(path)
    header = parse_safetensors_header(located.model_file, loader.limits)
    return tuple(sorted(header.tensors))


__all__ = [
    "CONFIG_FILE_NAME",
    "MODEL_FILE_NAME",
    "MalformedArtifactError",
    "MissingModelConfigError",
    "ModelContractViolationError",
    "ModelLoadError",
    "SafeModelLoader",
    "TensorDosGuardError",
    "UnsafeArtifactError",
    "load_tensor_names",
]
