"""Unit tests for pairwise compatibility verdicts (JC-016, REQ-10, threat ``T-05``).

The subject pair is the real Stage-1 configuration: two ``qwen2_moe`` checkpoints with
``hidden_size = 64``, ``num_layers = 2``, ``vocab_size = 256`` that differ in expert count (8 vs 9)
and therefore in parameter count. Their weights cannot be swapped, so transfer must be
representational - which is exactly what the verdict must say. The remaining cases pin each row of
the truth table: identical bytes, a wider hidden state, a depth/vocabulary difference, and a
cross-architecture pair at equal width.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from typing import Any

import pytest

from john_connor.models.compatibility import (
    DIMENSION_KEYS,
    CompatibilityReason,
    CompatibilityVerdict,
    assess_compatibility,
)
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)

pytestmark = pytest.mark.unit

CREATED_AT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
MODEL_ROOT = "/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints"
WEIGHTS_V7 = "abae5528c4467d53a1183fe2a37c75e7b6f1ff7af954b38fc4d1023ad0f4dbba"
WEIGHTS_V8 = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
CONFIG_DIGEST = "c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2"
MANIFEST_HASH = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
MODEL_ID = "00000000-0000-0000-0000-000000000001"
SECOND_MODEL_ID = "00000000-0000-0000-0000-000000000002"
THIRD_MODEL_ID = "00000000-0000-0000-0000-000000000003"
FOURTH_MODEL_ID = "00000000-0000-0000-0000-000000000004"


def architecture(**overrides: Any) -> ArchitectureSpec:
    payload: dict[str, Any] = {
        "architecture": "Qwen2MoeForCausalLM",
        "family": "qwen2_moe",
        "hidden_size": 64,
        "num_layers": 2,
        "vocab_size": 256,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "intermediate_size": 128,
        "dtype": DType.FLOAT32,
        "num_experts": 8,
        "experts_per_tok": 2,
        "model_type": "qwen2_moe",
    }
    payload.update(overrides)
    return ArchitectureSpec.model_validate(payload)


def dense_architecture(**overrides: Any) -> ArchitectureSpec:
    payload: dict[str, Any] = {
        "architecture": "Qwen2ForCausalLM",
        "family": "qwen2",
        "model_type": "qwen2",
        "num_experts": None,
        "experts_per_tok": None,
    }
    payload.update(overrides)
    return architecture(**payload)


def model_record(
    *,
    identifier: str,
    name: str,
    weights_digest: str,
    spec: ArchitectureSpec,
    provenance: ProvenanceStatus = ProvenanceStatus.EXPERIMENTAL,
    manifest_id: str | None = None,
    param_count: int = 2_623_296,
) -> ModelRecord:
    fingerprint = ModelFingerprint(
        weights_digest=weights_digest,
        config_digest=CONFIG_DIGEST,
        param_count=param_count,
        tensor_count=79,
        file_size_bytes=10_497_184,
        architecture=spec,
    )
    return ModelRecord(
        id=identifier,
        name=name,
        architecture=spec,
        fingerprint=fingerprint,
        source_path=f"{MODEL_ROOT}/{name}",
        source_kind=SourceKind.LOCAL_DIR,
        provenance_status=provenance,
        provenance_manifest_id=manifest_id,
        created_at=CREATED_AT,
    )


def moe_v7() -> ModelRecord:
    return model_record(
        identifier=MODEL_ID,
        name="moe_v7",
        weights_digest=WEIGHTS_V7,
        spec=architecture(),
    )


def moe_v8() -> ModelRecord:
    return model_record(
        identifier=SECOND_MODEL_ID,
        name="moe_v8",
        weights_digest=WEIGHTS_V8,
        spec=architecture(num_experts=9),
        param_count=2_672_576,
    )


def test_identical_weights_are_swappable() -> None:
    copy = model_record(
        identifier=SECOND_MODEL_ID,
        name="moe_v7_copy",
        weights_digest=WEIGHTS_V7,
        spec=architecture(),
    )
    report = assess_compatibility(moe_v7(), copy)
    assert report.verdict is CompatibilityVerdict.IDENTICAL
    assert report.weight_swappable is True
    assert report.compatible_for_representation is True
    assert set(report.reasons) == {
        CompatibilityReason.SAME_WEIGHTS,
        CompatibilityReason.PROVENANCE_UNVERIFIED,
    }


def test_identical_weights_with_verified_provenance_have_no_caveat() -> None:
    left = model_record(
        identifier=MODEL_ID,
        name="moe_v7",
        weights_digest=WEIGHTS_V7,
        spec=architecture(),
        provenance=ProvenanceStatus.VERIFIED,
        manifest_id=MANIFEST_HASH,
    )
    right = model_record(
        identifier=SECOND_MODEL_ID,
        name="moe_v7_copy",
        weights_digest=WEIGHTS_V7,
        spec=architecture(),
        provenance=ProvenanceStatus.VERIFIED,
        manifest_id=MANIFEST_HASH,
    )
    report = assess_compatibility(left, right)
    assert report.reasons == (CompatibilityReason.SAME_WEIGHTS,)


def test_expert_count_difference_is_representation_only() -> None:
    report = assess_compatibility(moe_v7(), moe_v8())
    assert report.verdict is CompatibilityVerdict.REPRESENTATION_ONLY
    assert report.compatible_for_representation is True
    assert report.weight_swappable is False
    assert CompatibilityReason.EXPERT_COUNT_DIFFERS in report.reasons
    assert CompatibilityReason.SAME_FAMILY in report.reasons
    assert CompatibilityReason.SAME_ARCHITECTURE in report.reasons
    assert CompatibilityReason.PROVENANCE_UNVERIFIED in report.reasons
    assert CompatibilityReason.HIDDEN_SIZE_DIFFERS not in report.reasons


@pytest.mark.parametrize(
    ("spec_overrides", "expected_reason"),
    [
        ({"num_experts": 9}, CompatibilityReason.EXPERT_COUNT_DIFFERS),
        ({"num_layers": 3}, CompatibilityReason.LAYER_COUNT_DIFFERS),
        ({"vocab_size": 512}, CompatibilityReason.VOCAB_SIZE_DIFFERS),
    ],
)
def test_any_shape_difference_is_representation_only(
    spec_overrides: dict[str, Any],
    expected_reason: CompatibilityReason,
) -> None:
    dst = model_record(
        identifier=SECOND_MODEL_ID,
        name="moe_v8",
        weights_digest=WEIGHTS_V8,
        spec=architecture(**spec_overrides),
    )
    report = assess_compatibility(moe_v7(), dst)
    assert report.verdict is CompatibilityVerdict.REPRESENTATION_ONLY
    assert report.compatible_for_representation is True
    assert report.weight_swappable is False
    assert expected_reason in report.reasons


def test_matching_shapes_in_one_family_are_same_family_compatible() -> None:
    dst = model_record(
        identifier=SECOND_MODEL_ID,
        name="moe_v8",
        weights_digest=WEIGHTS_V8,
        spec=architecture(),
    )
    report = assess_compatibility(moe_v7(), dst)
    assert report.verdict is CompatibilityVerdict.SAME_FAMILY_COMPATIBLE
    assert report.compatible_for_representation is True
    assert report.weight_swappable is False
    assert report.reasons == (
        CompatibilityReason.SAME_FAMILY,
        CompatibilityReason.SAME_ARCHITECTURE,
        CompatibilityReason.PROVENANCE_UNVERIFIED,
    )


def test_wider_hidden_state_is_incompatible() -> None:
    dst = model_record(
        identifier=SECOND_MODEL_ID,
        name="moe_wide",
        weights_digest=WEIGHTS_V8,
        spec=architecture(hidden_size=128, intermediate_size=256),
    )
    report = assess_compatibility(moe_v7(), dst)
    assert report.verdict is CompatibilityVerdict.INCOMPATIBLE
    assert report.compatible_for_representation is False
    assert report.weight_swappable is False
    assert report.reasons == (
        CompatibilityReason.HIDDEN_SIZE_DIFFERS,
        CompatibilityReason.ADAPTER_REQUIRED,
        CompatibilityReason.PROVENANCE_UNVERIFIED,
    )


def test_cross_architecture_at_equal_width_is_representation_only() -> None:
    dst = model_record(
        identifier=SECOND_MODEL_ID,
        name="qwen_dense",
        weights_digest=WEIGHTS_V8,
        spec=dense_architecture(),
    )
    report = assess_compatibility(moe_v7(), dst)
    assert report.verdict is CompatibilityVerdict.REPRESENTATION_ONLY
    assert report.compatible_for_representation is True
    assert report.weight_swappable is False
    assert report.reasons == (
        CompatibilityReason.EXPERT_COUNT_DIFFERS,
        CompatibilityReason.CROSS_ARCHITECTURE,
        CompatibilityReason.ADAPTER_REQUIRED,
        CompatibilityReason.PROVENANCE_UNVERIFIED,
    )


def test_family_difference_alone_is_cross_architecture() -> None:
    dst = model_record(
        identifier=SECOND_MODEL_ID,
        name="same_class_other_family",
        weights_digest=WEIGHTS_V8,
        spec=architecture(family="mixtral"),
    )
    report = assess_compatibility(moe_v7(), dst)
    assert report.verdict is CompatibilityVerdict.REPRESENTATION_ONLY
    assert CompatibilityReason.CROSS_ARCHITECTURE in report.reasons
    assert CompatibilityReason.ADAPTER_REQUIRED in report.reasons


def test_dense_models_without_experts_are_same_family_compatible() -> None:
    left = model_record(
        identifier=THIRD_MODEL_ID,
        name="qwen_a",
        weights_digest=WEIGHTS_V7,
        spec=dense_architecture(),
    )
    right = model_record(
        identifier=FOURTH_MODEL_ID,
        name="qwen_b",
        weights_digest=WEIGHTS_V8,
        spec=dense_architecture(),
    )
    report = assess_compatibility(left, right)
    assert report.verdict is CompatibilityVerdict.SAME_FAMILY_COMPATIBLE
    assert CompatibilityReason.EXPERT_COUNT_DIFFERS not in report.reasons
    assert report.dimensions["src_num_experts"] is None
    assert report.dimensions["dst_num_experts"] is None


def test_report_carries_every_dimension() -> None:
    report = assess_compatibility(moe_v7(), moe_v8())
    assert set(report.dimensions) == set(DIMENSION_KEYS)
    assert dict(report.dimensions) == {
        "src_hidden_size": 64,
        "dst_hidden_size": 64,
        "src_num_layers": 2,
        "dst_num_layers": 2,
        "src_vocab_size": 256,
        "dst_vocab_size": 256,
        "src_num_experts": 8,
        "dst_num_experts": 9,
    }


def test_declared_provenance_on_both_sides_removes_the_caveat() -> None:
    left = model_record(
        identifier=MODEL_ID,
        name="moe_v7",
        weights_digest=WEIGHTS_V7,
        spec=architecture(),
        provenance=ProvenanceStatus.VERIFIED,
        manifest_id=MANIFEST_HASH,
    )
    right = model_record(
        identifier=SECOND_MODEL_ID,
        name="moe_v8",
        weights_digest=WEIGHTS_V8,
        spec=architecture(num_experts=9),
        provenance=ProvenanceStatus.DECLARED,
    )
    report = assess_compatibility(left, right)
    assert CompatibilityReason.PROVENANCE_UNVERIFIED not in report.reasons


def test_unknown_provenance_adds_the_caveat() -> None:
    left = model_record(
        identifier=MODEL_ID,
        name="moe_v7",
        weights_digest=WEIGHTS_V7,
        spec=architecture(),
        provenance=ProvenanceStatus.UNKNOWN,
    )
    report = assess_compatibility(left, moe_v8())
    assert CompatibilityReason.PROVENANCE_UNVERIFIED in report.reasons
    assert report.compatible_for_representation is True


def test_reasons_follow_canonical_order() -> None:
    report = assess_compatibility(moe_v7(), moe_v8())
    canonical = list(CompatibilityReason)
    assert report.reasons
    assert list(report.reasons) == sorted(report.reasons, key=canonical.index)


def test_report_is_frozen() -> None:
    report = assess_compatibility(moe_v7(), moe_v8())
    with pytest.raises(FrozenInstanceError):
        report.verdict = CompatibilityVerdict.IDENTICAL  # type: ignore[misc]
