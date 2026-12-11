"""Safetensors-only loader, header guards and fingerprint tests (JC-015).

Covers SPEC REQ-06/REQ-08/REQ-09 and AC-08 locally: header-only bounds are enforced before any
allocation, unsafe formats are rejected by extension and magic bytes, and declared-vs-actual shape
disagreement fails atomically. The real subject models are never touched here; the synthetic
checkpoint fixture is the only model-shaped input.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import pytest

from john_connor.core.errors import ResourceLimitError, SecurityViolation, ValidationFailure
from john_connor.models.fingerprint import (
    UNSAFE_EXTENSIONS,
    LoadLimits,
    MalformedArtifactError,
    MissingModelConfigError,
    ModelContractViolationError,
    ModelLoadError,
    TensorDosGuardError,
    UnsafeArtifactError,
    assert_safe_artifact,
    fingerprint_artifact,
    parse_safetensors_header,
)
from john_connor.models.loader import SafeModelLoader, load_tensor_names

pytestmark = pytest.mark.unit

_EXPECTED_TENSORS = (
    "model.embed_tokens.weight",
    "model.layers.0.mlp.gate.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.1.self_attn.q_proj.weight",
    "model.norm.weight",
)
_EXPECTED_PARAMS = 16 * 8 + 8 * 8 + 2 * 8 + 8 * 8 + 8


def _write_raw_header(path: Path, header: dict[str, object], data: bytes = b"") -> Path:
    """Write a safetensors-shaped file with an arbitrary (possibly hostile) header."""
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    return path


def _tensor(dtype: str, shape: list[int], start: int, end: int) -> dict[str, object]:
    return {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}


def _copy_checkpoint(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination)
    return destination


def test_happy_path_inspection_and_fingerprint(synthetic_checkpoint: Path) -> None:
    loader = SafeModelLoader()
    model_file = synthetic_checkpoint / "model.safetensors"
    raw = model_file.read_bytes()

    inspection = loader.inspect(synthetic_checkpoint)

    assert inspection.path.name == "model.safetensors"
    assert inspection.size == len(raw)
    assert inspection.sha256 == hashlib.sha256(raw).hexdigest()
    assert inspection.header.tensor_count == 5
    assert tuple(sorted(inspection.header.tensors)) == _EXPECTED_TENSORS
    assert inspection.header.tensors["model.embed_tokens.weight"][1] == (16, 8)
    assert inspection.architecture.model_type == "qwen2_moe"
    assert inspection.architecture.architecture == "Qwen2MoeForCausalLM"
    assert inspection.architecture.hidden_size == 8
    assert inspection.architecture.num_hidden_layers == 2
    assert inspection.architecture.vocab_size == 16
    assert inspection.architecture.num_attention_heads == 2
    assert inspection.architecture.num_key_value_heads == 2
    assert inspection.architecture.num_experts == 2
    assert inspection.architecture.num_experts_per_tok == 1
    assert inspection.architecture.dtype == "float32"
    assert inspection.architecture.tie_word_embeddings is False

    fingerprint = loader.fingerprint(synthetic_checkpoint)

    assert fingerprint.param_count == _EXPECTED_PARAMS == 280
    assert fingerprint.tensor_count == 5
    assert fingerprint.file_size_bytes == len(raw)
    assert fingerprint.dtype == "float32"
    assert fingerprint.weights_digest == inspection.sha256
    assert len(fingerprint.config_digest) == 64
    assert fingerprint.architecture["hidden_size"] == 8
    assert fingerprint.architecture["num_hidden_layers"] == 2
    assert fingerprint.architecture["vocab_size"] == 16
    assert fingerprint.tensor_names == _EXPECTED_TENSORS
    assert load_tensor_names(synthetic_checkpoint) == _EXPECTED_TENSORS


def test_fingerprint_is_deterministic_and_config_canonical(synthetic_checkpoint: Path) -> None:
    loader = SafeModelLoader()
    first = fingerprint_artifact(synthetic_checkpoint / "model.safetensors", LoadLimits())
    second = loader.fingerprint(synthetic_checkpoint)
    assert first == second

    config_path = synthetic_checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    reordered = {key: config[key] for key in reversed(list(config))}
    config_path.write_text(json.dumps(reordered, indent=4), encoding="utf-8")

    after_reformat = loader.fingerprint(synthetic_checkpoint)
    assert after_reformat.config_digest == first.config_digest
    assert after_reformat.weights_digest == first.weights_digest
    assert after_reformat.param_count == first.param_count


def test_zero_header_length_rejected(tmp_path: Path) -> None:
    path = tmp_path / "zero.safetensors"
    path.write_bytes(struct.pack("<Q", 0))
    with pytest.raises(MalformedArtifactError) as caught:
        parse_safetensors_header(path, LoadLimits())
    assert caught.value.code == "jc.artifact.malformed"
    assert caught.value.details["reason"] == "HEADER_LENGTH_INVALID"


def test_oversized_header_length_rejected(tmp_path: Path) -> None:
    path = tmp_path / "huge.safetensors"
    path.write_bytes(struct.pack("<Q", 32 * 1024 * 1024) + b"{}")
    with pytest.raises(MalformedArtifactError) as caught:
        parse_safetensors_header(path, LoadLimits())
    assert caught.value.details["reason"] == "HEADER_LENGTH_INVALID"


def test_truncated_file_rejected(synthetic_checkpoint: Path, tmp_path: Path) -> None:
    source = (synthetic_checkpoint / "model.safetensors").read_bytes()
    path = tmp_path / "truncated.safetensors"
    path.write_bytes(source[:-16])
    with pytest.raises(MalformedArtifactError) as caught:
        parse_safetensors_header(path, LoadLimits())
    assert caught.value.code == "jc.artifact.malformed"
    assert caught.value.details["reason"] == "OFFSET_OUT_OF_RANGE"

    too_short = tmp_path / "too_short.safetensors"
    too_short.write_bytes(b"\x00\x00")
    with pytest.raises(MalformedArtifactError) as short:
        parse_safetensors_header(too_short, LoadLimits())
    assert short.value.details["reason"] == "TRUNCATED_HEADER"


def test_bad_dtype_rejected_before_allocation(tmp_path: Path) -> None:
    path = _write_raw_header(
        tmp_path / "bad_dtype.safetensors",
        {"weight": _tensor("I64", [1], 0, 8)},
        b"\x00" * 8,
    )
    with pytest.raises(UnsafeArtifactError) as caught:
        parse_safetensors_header(path, LoadLimits())
    assert caught.value.code == "jc.artifact.unsafe_format"
    assert caught.value.details["reason"] == "UNSUPPORTED_DTYPE"


def test_duplicate_header_keys_rejected(tmp_path: Path) -> None:
    duplicate = (
        b'{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
        b'"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    path = tmp_path / "duplicate.safetensors"
    path.write_bytes(struct.pack("<Q", len(duplicate)) + duplicate + b"\x00" * 4)
    with pytest.raises(MalformedArtifactError) as caught:
        parse_safetensors_header(path, LoadLimits())
    assert caught.value.details["reason"] == "DUPLICATE_KEYS"


def test_rank_five_rejected(tmp_path: Path) -> None:
    path = _write_raw_header(
        tmp_path / "rank5.safetensors",
        {"weight": _tensor("F32", [1, 1, 1, 1, 1], 0, 4)},
        b"\x00" * 4,
    )
    with pytest.raises(TensorDosGuardError) as caught:
        parse_safetensors_header(path, LoadLimits())
    assert isinstance(caught.value, ResourceLimitError)
    assert caught.value.code == "jc.resource.tensor_dos_guard"
    assert caught.value.details["reason"] == "RANK_EXCEEDED"


def test_zero_dimension_rejected(tmp_path: Path) -> None:
    path = _write_raw_header(
        tmp_path / "zero_dim.safetensors",
        {"weight": _tensor("F32", [0], 0, 4)},
        b"\x00" * 4,
    )
    with pytest.raises(TensorDosGuardError) as caught:
        parse_safetensors_header(path, LoadLimits())
    assert caught.value.details["reason"] == "INVALID_DIMENSION"


def test_overlapping_offsets_rejected(tmp_path: Path) -> None:
    path = _write_raw_header(
        tmp_path / "overlap.safetensors",
        {"a": _tensor("F32", [1], 0, 4), "b": _tensor("F32", [1], 2, 6)},
        b"\x00" * 6,
    )
    with pytest.raises(MalformedArtifactError) as caught:
        parse_safetensors_header(path, LoadLimits())
    assert caught.value.details["reason"] == "OVERLAPPING_OFFSETS"


def test_declared_tensor_bytes_over_limit_rejected(synthetic_checkpoint: Path) -> None:
    path = synthetic_checkpoint / "model.safetensors"
    with pytest.raises(TensorDosGuardError) as caught:
        parse_safetensors_header(path, LoadLimits(max_tensor_bytes=16))
    assert caught.value.details["reason"] == "TENSOR_BYTES_EXCEEDED"


def test_too_many_tensors_rejected(synthetic_checkpoint: Path) -> None:
    path = synthetic_checkpoint / "model.safetensors"
    with pytest.raises(TensorDosGuardError) as caught:
        parse_safetensors_header(path, LoadLimits(max_tensors=2))
    assert caught.value.details["reason"] == "TOO_MANY_TENSORS"


def test_total_declared_bytes_over_limit_rejected(synthetic_checkpoint: Path) -> None:
    path = synthetic_checkpoint / "model.safetensors"
    with pytest.raises(TensorDosGuardError) as caught:
        parse_safetensors_header(path, LoadLimits(max_total_bytes=256))
    assert caught.value.details["reason"] == "TOTAL_BYTES_EXCEEDED"


def test_missing_config_rejected(synthetic_checkpoint: Path) -> None:
    (synthetic_checkpoint / "config.json").unlink()
    with pytest.raises(MissingModelConfigError) as caught:
        SafeModelLoader().inspect(synthetic_checkpoint)
    assert caught.value.code == "jc.model.config_missing"
    assert isinstance(caught.value, ValidationFailure)
    assert caught.value.reason == "CONFIG_MISSING"


def test_missing_weights_rejected(synthetic_checkpoint: Path) -> None:
    (synthetic_checkpoint / "model.safetensors").unlink()
    with pytest.raises(ModelLoadError) as caught:
        SafeModelLoader().inspect(synthetic_checkpoint)
    assert caught.value.reason == "WEIGHTS_MISSING"


@pytest.mark.parametrize("suffix", sorted(UNSAFE_EXTENSIONS))
def test_unsafe_extensions_rejected(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"model{suffix}"
    path.write_bytes(b"\x80\x04\x95not-a-safetensors-file")
    with pytest.raises(UnsafeArtifactError) as caught:
        assert_safe_artifact(path)
    assert caught.value.code == "jc.artifact.unsafe_format"
    assert caught.value.details["reason"] == "UNSAFE_EXTENSION"


def test_directory_with_bin_weights_rejected(synthetic_checkpoint: Path) -> None:
    (synthetic_checkpoint / "model.safetensors").rename(synthetic_checkpoint / "model.bin")
    with pytest.raises(UnsafeArtifactError) as caught:
        SafeModelLoader().inspect(synthetic_checkpoint)
    assert caught.value.code == "jc.artifact.unsafe_format"
    assert caught.value.details["reason"] == "UNSAFE_EXTENSION"


def test_single_pt_file_rejected(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(b"\x80\x04\x95\x00\x00\x00\x00")
    with pytest.raises(UnsafeArtifactError):
        SafeModelLoader().inspect(path)


def test_pickle_magic_in_safetensors_extension_rejected(synthetic_checkpoint: Path) -> None:
    model_file = synthetic_checkpoint / "model.safetensors"
    model_file.write_bytes(b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00\x00")
    with pytest.raises(UnsafeArtifactError) as caught:
        SafeModelLoader().inspect(synthetic_checkpoint)
    assert caught.value.code == "jc.artifact.unsafe_format"
    assert caught.value.details["reason"] == "PICKLE_MAGIC"


def test_symbolic_link_escape_rejected_by_allowed_root(
    synthetic_checkpoint: Path, tmp_path: Path
) -> None:
    root = tmp_path / "allowed_root"
    root.mkdir()
    outside = _copy_checkpoint(synthetic_checkpoint, tmp_path / "outside_model")
    link = root / "model.safetensors"
    try:
        os.symlink(outside / "model.safetensors", link)
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem cannot create symbolic links (exFAT); POSIX guard untested")
    (root / "config.json").write_text(
        (synthetic_checkpoint / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    loader = SafeModelLoader(allowed_root=root)
    with pytest.raises(SecurityViolation) as caught:
        loader.inspect(root)
    assert caught.value.code == "jc.security.violation"
    assert caught.value.severity == "HIGH"
    assert caught.value.details["allowed_root"] == str(root.resolve())


def test_shape_mismatch_rejected_atomically(synthetic_checkpoint: Path) -> None:
    config_path = synthetic_checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["hidden_size"] = 64
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    before = sorted(item.name for item in synthetic_checkpoint.iterdir())

    with pytest.raises(ModelContractViolationError) as caught:
        SafeModelLoader().validate(synthetic_checkpoint)

    assert caught.value.code == "jc.model.contract_violation"
    assert caught.value.reason == "SHAPE_CONTRACT_VIOLATION"
    assert caught.value.http_status == 422
    assert caught.value.details["tensor"] == "model.embed_tokens.weight"
    assert sorted(item.name for item in synthetic_checkpoint.iterdir()) == before

    # Inspection is header/config-only; the contract gate is what refuses the mismatch.
    inspection = SafeModelLoader().inspect(synthetic_checkpoint)
    assert inspection.architecture.hidden_size == 64


def test_validate_accepts_synthetic_checkpoint(synthetic_checkpoint: Path) -> None:
    inspection = SafeModelLoader().validate(synthetic_checkpoint)
    assert inspection.header.tensor_count == 5


def test_load_tensor_names_is_header_only(synthetic_checkpoint: Path) -> None:
    (synthetic_checkpoint / "config.json").unlink()
    names = load_tensor_names(synthetic_checkpoint / "model.safetensors")
    assert names == _EXPECTED_TENSORS


def test_single_file_input_requires_sibling_config(synthetic_checkpoint: Path) -> None:
    model_file = synthetic_checkpoint / "model.safetensors"
    assert SafeModelLoader().fingerprint(model_file).tensor_count == 5
    (synthetic_checkpoint / "config.json").unlink()
    with pytest.raises(MissingModelConfigError):
        SafeModelLoader().inspect(model_file)


def test_allowed_root_allows_contained_model(synthetic_checkpoint: Path) -> None:
    loader = SafeModelLoader(allowed_root=synthetic_checkpoint.parent)
    assert loader.inspect(synthetic_checkpoint).header.tensor_count == 5
    assert loader.allowed_root == synthetic_checkpoint.parent.resolve()
