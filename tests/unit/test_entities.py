"""Unit tests for the domain entities and invariants (JC-011).

Every entity in this module is a contract: the registry, protocol, defense engine, adapter store
and experiment runner all trust these objects to be valid by construction. The tests therefore pin
the happy path, each validator failure, frozen immutability, digest/name/UUID grammar, freshness
windows, deny-by-default semantics and JSON round-tripping.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from john_connor.adapters.entity import (
    MAX_ADAPTER_PARAMETERS,
    AdapterRecord,
    AdapterStatus,
    AdapterType,
)
from john_connor.core.errors import ConflictError, ValidationFailure
from john_connor.core.hashing import canonical_digest, canonical_json_bytes
from john_connor.defense.decision import (
    ALLOW_REASON_CODES,
    BLOCKING_REASON_CODES,
    DENY_BY_DEFAULT_REASON,
    Decision,
    DecisionEffect,
    ReasonCode,
)
from john_connor.experiments.definition import (
    ExperimentDefinition,
    ExperimentStatus,
    Stage,
)
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFamily,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)
from john_connor.protocol.envelope import (
    MAX_ENVELOPE_TTL_SECONDS,
    MAX_METADATA_ENTRIES,
    MAX_PROVENANCE_CHAIN_LENGTH,
    AuthorizationScope,
    JCLPEnvelope,
    TensorSchema,
)
from john_connor.representations.entity import (
    MAX_TENSOR_ELEMENTS,
    PositionStrategy,
    RepresentationRecord,
    RepresentationStats,
)

pytestmark = pytest.mark.unit

CREATED_AT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
WEIGHTS_DIGEST = "abae5528c4467d53a1183fe2a37c75e7b6f1ff7af954b38fc4d1023ad0f4dbba"
CONFIG_DIGEST = "c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2"
ASSET_HASH = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
MANIFEST_HASH = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
MODEL_ID = "00000000-0000-0000-0000-000000000001"
SECOND_MODEL_ID = "00000000-0000-0000-0000-000000000002"
RUN_ID = "00000000-0000-0000-0000-000000000003"
ADAPTER_ID = "00000000-0000-0000-0000-000000000004"
REPRESENTATION_ID = "00000000-0000-0000-0000-000000000005"
EXPERIMENT_ID = "00000000-0000-0000-0000-000000000006"
MESSAGE_ID = "00000000-0000-0000-0000-000000000007"
CONTEXT_ID = "00000000-0000-0000-0000-000000000008"
NONCE = "0123456789abcdef0123456789abcdef"
SIGNATURE = "a" * 128
MODEL_ROOT = "/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints"


def _architecture_payload() -> dict[str, Any]:
    return {
        "architecture": "Qwen2MoeForCausalLM",
        "family": "qwen2_moe",
        "hidden_size": 64,
        "num_layers": 2,
        "vocab_size": 256,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "intermediate_size": 256,
        "dtype": DType.FLOAT32,
        "num_experts": 8,
        "experts_per_tok": 2,
        "model_type": "qwen2_moe",
    }


def architecture(**overrides: Any) -> ArchitectureSpec:
    payload = _architecture_payload()
    payload.update(overrides)
    return ArchitectureSpec.model_validate(payload)


def _fingerprint_payload() -> dict[str, Any]:
    return {
        "weights_digest": WEIGHTS_DIGEST,
        "config_digest": CONFIG_DIGEST,
        "param_count": 2_623_296,
        "tensor_count": 79,
        "file_size_bytes": 10_497_184,
        "architecture": architecture(),
    }


def fingerprint(**overrides: Any) -> ModelFingerprint:
    payload = _fingerprint_payload()
    payload.update(overrides)
    return ModelFingerprint.model_validate(payload)


def _model_payload() -> dict[str, Any]:
    return {
        "id": MODEL_ID,
        "name": "moe_v7",
        "architecture": architecture(),
        "fingerprint": fingerprint(),
        "source_path": f"{MODEL_ROOT}/moe_v7",
        "source_kind": SourceKind.LOCAL_DIR,
        "provenance_status": ProvenanceStatus.EXPERIMENTAL,
        "provenance_manifest_id": None,
        "notes": "Untrained provenance: evidence is experimental only.",
        "created_at": CREATED_AT,
    }


def model_record(**overrides: Any) -> ModelRecord:
    payload = _model_payload()
    payload.update(overrides)
    return ModelRecord.model_validate(payload)


def _stats_payload() -> dict[str, Any]:
    return {
        "mean": 0.125,
        "std": 0.75,
        "norm": 8.0,
        "min": -1.0,
        "max": 1.0,
        "finite_fraction": 1.0,
    }


def stats(**overrides: Any) -> RepresentationStats:
    payload = _stats_payload()
    payload.update(overrides)
    return RepresentationStats.model_validate(payload)


def _representation_payload() -> dict[str, Any]:
    return {
        "id": REPRESENTATION_ID,
        "model_id": MODEL_ID,
        "run_id": RUN_ID,
        "layer_index": 2,
        "position_strategy": PositionStrategy.MEAN,
        "shape": (11, 64),
        "dtype": "float32",
        "stats": stats(),
        "artifact_hash": ASSET_HASH,
        "created_at": CREATED_AT,
    }


def representation(**overrides: Any) -> RepresentationRecord:
    payload = _representation_payload()
    payload.update(overrides)
    return RepresentationRecord.model_validate(payload)


def _adapter_payload() -> dict[str, Any]:
    return {
        "id": ADAPTER_ID,
        "name": "affine-v7-v8-s1",
        "adapter_type": AdapterType.AFFINE,
        "src_model_id": MODEL_ID,
        "dst_model_id": SECOND_MODEL_ID,
        "src_dim": 64,
        "dst_dim": 64,
        "parameter_count": 4_160,
        "artifact_hash": ASSET_HASH,
        "manifest_hash": MANIFEST_HASH,
        "train_run_id": RUN_ID,
        "r2_score": 0.97,
        "baseline_delta": 0.42,
        "status": AdapterStatus.FITTED,
        "created_at": CREATED_AT,
    }


def adapter(**overrides: Any) -> AdapterRecord:
    payload = _adapter_payload()
    payload.update(overrides)
    return AdapterRecord.model_validate(payload)


def _envelope_payload() -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "message_id": MESSAGE_ID,
        "sender_identity": "researcher:alpha",
        "recipient_identity": "system:beta",
        "sender_model_id": MODEL_ID,
        "recipient_model_id": SECOND_MODEL_ID,
        "adapter_id": ADAPTER_ID,
        "representation_type": "hidden_state",
        "tensor_schema": {"dtype": "float32", "shape": [11, 64], "encoding": "safetensors"},
        "semantic_task": "probe.recall",
        "context_id": CONTEXT_ID,
        "timestamp": CREATED_AT,
        "expires_at": CREATED_AT + timedelta(seconds=300),
        "nonce": NONCE,
        "payload_hash": ASSET_HASH,
        "signed_digest": None,
        "signature": None,
        "signer_key_id": None,
        "authorization_scope": {
            "capabilities": ["latent:read"],
            "max_uses": 1,
            "issued_by": "researcher:alpha",
        },
        "provenance_chain": [MANIFEST_HASH],
        "metadata": {"trace": "t-0001"},
    }


def envelope(**overrides: Any) -> JCLPEnvelope:
    payload = _envelope_payload()
    payload.update(overrides)
    return JCLPEnvelope.model_validate(payload)


def _definition_payload() -> dict[str, Any]:
    return {
        "id": EXPERIMENT_ID,
        "slug": "EXP-S1-001",
        "title": "Same-family latent transfer on moe_v7 to moe_v8",
        "stage": Stage.STAGE_1,
        "hypothesis_refs": ("H1", "H3"),
        "design": {
            "models": ["moe_v7", "moe_v8"],
            "datasets": ["SPS-1", "ByteCorp-1"],
            "seeds": [11, 23, 37],
            "tolerance": 0.01,
        },
        "tolerance": 0.01,
        "status": ExperimentStatus.DRAFT,
        "created_at": CREATED_AT,
    }


def definition(**overrides: Any) -> ExperimentDefinition:
    payload = _definition_payload()
    payload.update(overrides)
    return ExperimentDefinition.model_validate(payload)


# ---------------------------------------------------------------------------
# ArchitectureSpec
# ---------------------------------------------------------------------------


def test_architecture_accepts_moe_v7_shape() -> None:
    spec = architecture()

    assert spec.architecture == "Qwen2MoeForCausalLM"
    assert spec.family == ModelFamily.QWEN2_MOE
    assert spec.hidden_size == 64
    assert spec.num_layers == 2
    assert spec.vocab_size == 256
    assert spec.num_attention_heads == 16
    assert spec.num_key_value_heads == 16
    assert spec.intermediate_size == 256
    assert spec.dtype is DType.FLOAT32
    assert spec.num_experts == 8
    assert spec.experts_per_tok == 2
    assert spec.model_type == "qwen2_moe"


def test_model_family_is_open_data_not_a_closed_enum() -> None:
    spec = architecture(family="future_family")

    assert spec.family == "future_family"
    assert ModelFamily.is_known(spec.family) is False
    assert ModelFamily.is_known(ModelFamily.QWEN2_MOE) is True
    assert ModelFamily.QWEN2_MOE in ModelFamily.KNOWN_FAMILIES


@pytest.mark.parametrize(
    "field",
    [
        "hidden_size",
        "num_layers",
        "vocab_size",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
    ],
)
def test_architecture_rejects_non_positive_dimensions(field: str) -> None:
    with pytest.raises(ValidationError):
        architecture(**{field: 0})


def test_architecture_rejects_experts_per_tok_above_total_experts() -> None:
    with pytest.raises(ValidationFailure, match="experts_per_tok"):
        architecture(experts_per_tok=9)


def test_architecture_allows_dense_model_without_experts() -> None:
    spec = architecture(num_experts=None, experts_per_tok=None)

    assert spec.num_experts is None
    assert spec.experts_per_tok is None


def test_architecture_rejects_attention_heads_not_multiple_of_kv_heads() -> None:
    with pytest.raises(ValidationFailure, match="multiple"):
        architecture(num_attention_heads=12, num_key_value_heads=8)


def test_architecture_rejects_kv_heads_above_attention_heads() -> None:
    with pytest.raises(ValidationFailure, match="num_key_value_heads"):
        architecture(num_attention_heads=8, num_key_value_heads=16)


def test_architecture_rejects_hidden_size_not_divisible_by_heads() -> None:
    with pytest.raises(ValidationFailure, match="hidden_size"):
        architecture(hidden_size=65)


def test_architecture_rejects_uppercase_family() -> None:
    with pytest.raises(ValidationFailure, match="family"):
        architecture(family="Qwen2_MoE")


def test_architecture_rejects_unknown_extra_field() -> None:
    payload = _architecture_payload()
    payload["mystery"] = True

    with pytest.raises(ValidationError):
        ArchitectureSpec.model_validate(payload)


# ---------------------------------------------------------------------------
# ModelFingerprint and ModelRecord
# ---------------------------------------------------------------------------


def test_fingerprint_short_is_twelve_characters() -> None:
    assert fingerprint().short() == WEIGHTS_DIGEST[:12]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("weights_digest", WEIGHTS_DIGEST.upper()),
        ("weights_digest", "abc"),
        ("config_digest", "z" * 64),
        ("config_digest", CONFIG_DIGEST[:-1]),
    ],
)
def test_fingerprint_rejects_malformed_digests(field: str, value: str) -> None:
    with pytest.raises(ValidationFailure, match=field):
        fingerprint(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [("param_count", 0), ("tensor_count", 0), ("file_size_bytes", 0)],
)
def test_fingerprint_rejects_non_positive_counts(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        fingerprint(**{field: value})


def test_fingerprint_is_frozen() -> None:
    record = fingerprint()

    with pytest.raises(ValidationError):
        record.tensor_count = 1


def test_model_record_accepts_a_complete_row() -> None:
    record = model_record()

    assert record.name == "moe_v7"
    assert record.source_kind is SourceKind.LOCAL_DIR
    assert record.provenance_status is ProvenanceStatus.EXPERIMENTAL
    assert record.created_at == CREATED_AT
    assert record.created_at.tzinfo is UTC


@pytest.mark.parametrize("name", ["Moe_v7", "moe v7", "-moe_v7", "", "moe/v7", "a" * 65])
def test_model_record_rejects_invalid_slugs(name: str) -> None:
    with pytest.raises(ValidationFailure, match="name"):
        model_record(name=name)


@pytest.mark.parametrize(
    "source_path",
    [
        "checkpoints/moe_v7",
        f"{MODEL_ROOT}/moe_v7/",
        f"{MODEL_ROOT}/../moe_v7",
        f"{MODEL_ROOT}//moe_v7",
        "",
    ],
)
def test_model_record_rejects_non_absolute_or_unnormalised_paths(source_path: str) -> None:
    with pytest.raises(ValidationFailure, match="source_path"):
        model_record(source_path=source_path)


def test_model_record_rejects_nul_in_source_path() -> None:
    with pytest.raises(ValidationFailure, match="source_path"):
        model_record(source_path=f"{MODEL_ROOT}/moe_v7\x00")


@pytest.mark.parametrize(
    "identifier",
    [
        "ABCDEF00-0000-0000-0000-000000000001",
        "not-a-uuid",
        MODEL_ID.replace("-", ""),
        "00000000-0000-0000-0000-00000000000",
    ],
)
def test_model_record_rejects_non_canonical_uuids(identifier: str) -> None:
    with pytest.raises(ValidationFailure, match="id"):
        model_record(id=identifier)


def test_model_record_rejects_naive_created_at() -> None:
    with pytest.raises(ValidationFailure, match="created_at"):
        model_record(created_at=datetime.fromisoformat("2026-12-11T12:00:00"))


def test_model_record_rejects_non_utc_created_at() -> None:
    offset_instant = datetime.fromisoformat("2026-12-11T12:00:00+02:00")

    with pytest.raises(ValidationFailure, match="created_at"):
        model_record(created_at=offset_instant)


def test_model_record_rejects_architecture_fingerprint_mismatch() -> None:
    with pytest.raises(ValidationFailure, match="architecture"):
        model_record(architecture=architecture(hidden_size=128))


def test_model_record_requires_manifest_for_verified_provenance() -> None:
    with pytest.raises(ValidationFailure, match="VERIFIED"):
        model_record(provenance_status=ProvenanceStatus.VERIFIED)


def test_model_record_rejects_uppercase_manifest_hash() -> None:
    with pytest.raises(ValidationFailure, match="provenance_manifest_id"):
        model_record(provenance_manifest_id=MANIFEST_HASH.upper())


def test_model_record_rejects_control_characters_in_notes() -> None:
    with pytest.raises(ValidationFailure, match="notes"):
        model_record(notes="bad\x01note")


def test_model_record_with_provenance_returns_a_new_validated_copy() -> None:
    original = model_record()

    promoted = original.with_provenance(ProvenanceStatus.VERIFIED, MANIFEST_HASH)

    assert promoted is not original
    assert original.provenance_status is ProvenanceStatus.EXPERIMENTAL
    assert original.provenance_manifest_id is None
    assert promoted.provenance_status is ProvenanceStatus.VERIFIED
    assert promoted.provenance_manifest_id == MANIFEST_HASH
    assert promoted.created_at == original.created_at


def test_model_record_with_provenance_revalidates_the_combination() -> None:
    with pytest.raises(ValidationFailure, match="VERIFIED"):
        model_record().with_provenance(ProvenanceStatus.VERIFIED)


def test_model_record_is_frozen() -> None:
    record = model_record()

    with pytest.raises(ValidationError):
        record.name = "other"


def test_model_record_rejects_extra_fields() -> None:
    payload = _model_payload()
    payload["surprise"] = "value"

    with pytest.raises(ValidationError):
        ModelRecord.model_validate(payload)


def test_model_record_json_round_trip() -> None:
    record = model_record()
    encoded = record.model_dump_json()
    decoded = json.loads(encoded)

    assert decoded["created_at"] == "2026-12-11T12:00:00Z"
    assert decoded["source_kind"] == "local_dir"
    assert ModelRecord.model_validate_json(encoded) == record


# ---------------------------------------------------------------------------
# RepresentationStats and RepresentationRecord
# ---------------------------------------------------------------------------


def test_representation_stats_accepts_finite_values() -> None:
    measured = stats()

    assert measured.mean == 0.125
    assert measured.finite_fraction == 1.0


def test_representation_stats_rejects_non_finite_values() -> None:
    for field in ("mean", "std", "norm", "min", "max", "finite_fraction"):
        with pytest.raises(ValidationError):
            stats(**{field: math.nan})
        with pytest.raises(ValidationError):
            stats(**{field: math.inf})


def test_representation_stats_rejects_negative_dispersion() -> None:
    with pytest.raises(ValidationError):
        stats(std=-0.5)
    with pytest.raises(ValidationError):
        stats(norm=-1.0)


def test_representation_stats_rejects_inverted_bounds() -> None:
    with pytest.raises(ValidationFailure, match="min"):
        stats(min=2.0, max=1.0)


def test_representation_stats_rejects_fraction_above_one() -> None:
    with pytest.raises(ValidationError):
        stats(finite_fraction=1.5)


def test_representation_record_accepts_capture_metadata() -> None:
    record = representation()

    assert record.layer_index == 2
    assert record.position_strategy is PositionStrategy.MEAN
    assert record.shape == (11, 64)
    assert record.dtype == "float32"


def test_representation_record_accepts_rank_one_shape() -> None:
    assert representation(shape=(64,)).shape == (64,)


@pytest.mark.parametrize("shape", [(), (1, 2, 3, 4, 5)])
def test_representation_record_rejects_rank_outside_bounds(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError):
        representation(shape=shape)


def test_representation_record_rejects_non_positive_dimensions() -> None:
    with pytest.raises(ValidationFailure, match="positive"):
        representation(shape=(0, 64))


def test_representation_record_rejects_shape_over_the_element_bound() -> None:
    with pytest.raises(ValidationFailure, match="element bound"):
        representation(shape=(MAX_TENSOR_ELEMENTS + 1,))


def test_representation_record_accepts_shape_at_the_element_bound() -> None:
    assert representation(shape=(MAX_TENSOR_ELEMENTS,)).shape == (MAX_TENSOR_ELEMENTS,)


def test_representation_record_rejects_layer_outside_schema() -> None:
    with pytest.raises(ValidationError):
        representation(layer_index=65)
    with pytest.raises(ValidationError):
        representation(layer_index=-1)


def test_representation_record_rejects_unsupported_dtype() -> None:
    with pytest.raises(ValidationFailure, match="dtype"):
        representation(dtype="int8")


def test_representation_record_rejects_malformed_artifact_hash() -> None:
    with pytest.raises(ValidationFailure, match="artifact_hash"):
        representation(artifact_hash=ASSET_HASH.upper())


def test_representation_record_rejects_invalid_ids() -> None:
    with pytest.raises(ValidationFailure, match="model_id"):
        representation(model_id="not-a-uuid")
    with pytest.raises(ValidationFailure, match="run_id"):
        representation(run_id="not-a-uuid")


def test_representation_record_allows_ad_hoc_capture_without_run() -> None:
    assert representation(run_id=None).run_id is None


def test_representation_record_rejects_naive_created_at() -> None:
    with pytest.raises(ValidationFailure, match="created_at"):
        representation(created_at=datetime.fromisoformat("2026-12-11T12:00:00"))


def test_representation_record_is_frozen() -> None:
    record = representation()

    with pytest.raises(ValidationError):
        record.layer_index = 3


# ---------------------------------------------------------------------------
# AdapterRecord
# ---------------------------------------------------------------------------


def test_adapter_record_accepts_fitted_adapter() -> None:
    record = adapter()

    assert record.adapter_type is AdapterType.AFFINE
    assert record.parameter_count == 4_160
    assert record.r2_score == 0.97
    assert record.status is AdapterStatus.FITTED


def test_identity_adapter_has_zero_parameters_and_equal_dimensions() -> None:
    record = adapter(
        adapter_type=AdapterType.IDENTITY,
        parameter_count=0,
        src_dim=64,
        dst_dim=64,
        r2_score=1.0,
        baseline_delta=0.0,
    )

    assert record.parameter_count == 0
    assert record.src_dim == record.dst_dim


def test_identity_adapter_rejects_parameters() -> None:
    with pytest.raises(ValidationFailure, match="parameter_count"):
        adapter(adapter_type=AdapterType.IDENTITY, parameter_count=1)


def test_identity_adapter_rejects_dimension_change() -> None:
    with pytest.raises(ValidationFailure, match="dst_dim"):
        adapter(adapter_type=AdapterType.IDENTITY, parameter_count=0, dst_dim=128)


def test_parameter_budget_is_a_schema_constraint() -> None:
    assert MAX_ADAPTER_PARAMETERS == 200_000
    with pytest.raises(ValidationError):
        adapter(parameter_count=MAX_ADAPTER_PARAMETERS + 1)
    assert adapter(parameter_count=MAX_ADAPTER_PARAMETERS).parameter_count == MAX_ADAPTER_PARAMETERS


def test_active_adapter_requires_held_out_r2() -> None:
    with pytest.raises(ValidationFailure, match="r2_score"):
        adapter(status=AdapterStatus.ACTIVE, r2_score=None)


def test_active_adapter_requires_positive_baseline_delta() -> None:
    with pytest.raises(ValidationFailure, match="baseline_delta"):
        adapter(status=AdapterStatus.ACTIVE, baseline_delta=None)
    with pytest.raises(ValidationFailure, match="baseline_delta"):
        adapter(status=AdapterStatus.ACTIVE, baseline_delta=0.0)


def test_active_adapter_with_evidence_is_accepted() -> None:
    record = adapter(status=AdapterStatus.ACTIVE, r2_score=0.95, baseline_delta=0.3)

    assert record.status is AdapterStatus.ACTIVE


def test_no_gain_adapter_is_a_first_class_outcome() -> None:
    record = adapter(status=AdapterStatus.NO_GAIN, baseline_delta=-0.1)

    assert record.status is AdapterStatus.NO_GAIN


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_adapter_rejects_non_finite_metrics(value: float) -> None:
    with pytest.raises(ValidationError):
        adapter(r2_score=value)
    with pytest.raises(ValidationError):
        adapter(baseline_delta=value)


def test_adapter_rejects_malformed_manifest_hash() -> None:
    with pytest.raises(ValidationFailure, match="manifest_hash"):
        adapter(manifest_hash="manifest")


def test_adapter_rejects_invalid_name() -> None:
    with pytest.raises(ValidationFailure, match="name"):
        adapter(name="Affine V7")


def test_adapter_record_is_frozen() -> None:
    record = adapter()

    with pytest.raises(ValidationError):
        record.status = AdapterStatus.ACTIVE


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


def test_allow_factory_builds_an_allowed_decision() -> None:
    decision = Decision.allow(explanation="schema and signature verified", decided_at=CREATED_AT)

    assert decision.effect is DecisionEffect.ALLOW
    assert decision.reason_code is ReasonCode.POLICY_ALLOW
    assert decision.is_allowed is True
    assert decision.decided_at == CREATED_AT


def test_allow_factory_refuses_blocking_reason() -> None:
    with pytest.raises(ValidationFailure, match="blocking"):
        Decision.allow(
            explanation="looks fine",
            decided_at=CREATED_AT,
            reason_code=ReasonCode.SIGNATURE_INVALID,
        )


def test_direct_construction_enforces_the_allow_invariant() -> None:
    with pytest.raises(ValidationFailure, match="ALLOW"):
        Decision(
            effect=DecisionEffect.ALLOW,
            reason_code=ReasonCode.ANOMALY_HIGH,
            explanation="anomaly but allow",
            decided_at=CREATED_AT,
        )


def test_deny_is_the_default_and_uses_the_deny_by_default_reason() -> None:
    decision = Decision.deny(explanation="no matching allow rule", decided_at=CREATED_AT)

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is DENY_BY_DEFAULT_REASON
    assert decision.reason_code is ReasonCode.NO_MATCHING_POLICY
    assert decision.is_allowed is False


def test_deny_factory_refuses_allow_reason() -> None:
    with pytest.raises(ValidationFailure, match="allow reason"):
        Decision.deny(
            explanation="denied for the wrong reason",
            decided_at=CREATED_AT,
            reason_code=ReasonCode.POLICY_ALLOW,
        )


def test_non_allow_decision_cannot_carry_an_allow_reason() -> None:
    with pytest.raises(ValidationFailure, match="non-allow"):
        Decision(
            effect=DecisionEffect.DENY,
            reason_code=ReasonCode.SCHEMA_VALID,
            explanation="contradictory denial",
            decided_at=CREATED_AT,
        )


def test_review_factory_fails_closed_with_a_blocking_reason() -> None:
    decision = Decision.review(explanation="anomaly score above threshold", decided_at=CREATED_AT)

    assert decision.effect is DecisionEffect.REVIEW
    assert decision.reason_code is ReasonCode.ANOMALY_HIGH
    assert decision.is_allowed is False


def test_review_factory_refuses_allow_reason() -> None:
    with pytest.raises(ValidationFailure, match="allow reason"):
        Decision.review(
            explanation="nothing to review",
            decided_at=CREATED_AT,
            reason_code=ReasonCode.SCHEMA_VALID,
        )


@pytest.mark.parametrize(
    "reason_code",
    [
        ReasonCode.SCHEMA_VALID,
        ReasonCode.SIGNATURE_VALID,
        ReasonCode.SIGNATURE_INVALID,
        ReasonCode.REPLAY_DETECTED,
        ReasonCode.EXPIRED,
        ReasonCode.VERSION_UNSUPPORTED,
        ReasonCode.MODEL_INCOMPATIBLE,
        ReasonCode.ANOMALY_HIGH,
        ReasonCode.POLICY_ALLOW,
        ReasonCode.POLICY_DENY,
        ReasonCode.TRUST_QUARANTINED,
        ReasonCode.AUTHORITY_MISSING,
    ],
)
def test_reason_code_catalogue_contains_the_required_codes(reason_code: ReasonCode) -> None:
    decision = Decision(
        effect=DecisionEffect.ALLOW if reason_code in ALLOW_REASON_CODES else DecisionEffect.DENY,
        reason_code=reason_code,
        explanation="catalogue check",
        decided_at=CREATED_AT,
    )

    assert decision.reason_code is reason_code


def test_allow_and_blocking_reason_sets_partition_the_catalogue() -> None:
    assert ALLOW_REASON_CODES.isdisjoint(BLOCKING_REASON_CODES)
    assert frozenset(ReasonCode) == ALLOW_REASON_CODES | BLOCKING_REASON_CODES


def test_decision_rejects_out_of_range_score() -> None:
    with pytest.raises(ValidationError):
        Decision.allow(explanation="score too high", decided_at=CREATED_AT, score=1.5)
    with pytest.raises(ValidationError):
        Decision.allow(explanation="not a number", decided_at=CREATED_AT, score=math.nan)


def test_decision_rejects_blank_rule_id() -> None:
    with pytest.raises(ValidationFailure, match="matched_rule_id"):
        Decision.allow(
            explanation="rule is blank",
            decided_at=CREATED_AT,
            matched_rule_id="   ",
        )


def test_decision_rejects_oversized_explanation() -> None:
    with pytest.raises(ValidationError):
        Decision.deny(explanation="x" * 513, decided_at=CREATED_AT)


def test_decision_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationFailure, match="decided_at"):
        Decision.allow(
            explanation="naive clock",
            decided_at=datetime.fromisoformat("2026-12-11T12:00:00"),
        )


def test_decision_is_frozen() -> None:
    decision = Decision.deny(explanation="denied", decided_at=CREATED_AT)

    with pytest.raises(ValidationError):
        decision.effect = DecisionEffect.ALLOW


# ---------------------------------------------------------------------------
# JCLPEnvelope and nested protocol value objects
# ---------------------------------------------------------------------------


def test_envelope_accepts_a_v1_message() -> None:
    message = envelope()

    assert message.protocol_version == 1
    assert message.message_id == uuid.UUID(MESSAGE_ID)
    assert message.sender_identity == "researcher:alpha"
    assert message.sender_model_id == uuid.UUID(MODEL_ID)
    assert message.representation_type == "hidden_state"
    assert message.is_signed is False
    assert message.ttl_seconds == 300
    assert message.issued_at == message.timestamp


def test_envelope_reports_expiry_at_and_after_the_deadline() -> None:
    message = envelope()

    assert message.is_expired(CREATED_AT) is False
    assert message.is_expired(CREATED_AT + timedelta(seconds=299)) is False
    assert message.is_expired(CREATED_AT + timedelta(seconds=300)) is True
    assert message.is_expired(CREATED_AT + timedelta(days=1)) is True


def test_envelope_rejects_naive_now_when_checking_expiry() -> None:
    with pytest.raises(ValidationFailure, match="now"):
        envelope().is_expired(datetime.fromisoformat("2026-12-11T12:00:00"))


def test_envelope_rejects_non_positive_lifetime() -> None:
    with pytest.raises(ValidationFailure, match="expires_at"):
        envelope(expires_at=CREATED_AT)


def test_envelope_rejects_lifetime_above_the_schema_ceiling() -> None:
    with pytest.raises(ValidationFailure, match=str(MAX_ENVELOPE_TTL_SECONDS)):
        envelope(expires_at=CREATED_AT + timedelta(seconds=MAX_ENVELOPE_TTL_SECONDS + 1))


def test_envelope_accepts_lifetime_at_the_schema_ceiling() -> None:
    message = envelope(expires_at=CREATED_AT + timedelta(seconds=MAX_ENVELOPE_TTL_SECONDS))

    assert message.ttl_seconds == MAX_ENVELOPE_TTL_SECONDS


def test_envelope_rejects_unknown_protocol_version() -> None:
    with pytest.raises(ValidationError):
        envelope(protocol_version=2)


def test_envelope_rejects_non_canonical_nonce() -> None:
    with pytest.raises(ValidationFailure, match="nonce"):
        envelope(nonce=NONCE.upper())
    with pytest.raises(ValidationFailure, match="nonce"):
        envelope(nonce="0" * 31)


def test_envelope_rejects_non_canonical_payload_hash() -> None:
    with pytest.raises(ValidationFailure, match="payload_hash"):
        envelope(payload_hash=ASSET_HASH.upper())


def test_envelope_rejects_invalid_identities() -> None:
    with pytest.raises(ValidationFailure, match="sender_identity"):
        envelope(sender_identity="Researcher:Alpha")
    with pytest.raises(ValidationFailure, match="recipient_identity"):
        envelope(recipient_identity="system beta")


def test_envelope_rejects_invalid_semantic_task() -> None:
    with pytest.raises(ValidationFailure, match="semantic_task"):
        envelope(semantic_task="Probe Recall")


def test_envelope_requires_digest_and_key_when_signed() -> None:
    with pytest.raises(ValidationFailure, match="signed_digest"):
        envelope(signature=SIGNATURE)
    with pytest.raises(ValidationFailure, match="signer_key_id"):
        envelope(signature=SIGNATURE, signed_digest=MANIFEST_HASH)


def test_envelope_rejects_malformed_signature() -> None:
    with pytest.raises(ValidationFailure, match="signature"):
        envelope(signature="a" * 127, signed_digest=MANIFEST_HASH, signer_key_id="key:alpha")


def test_signed_envelope_exposes_signature_state() -> None:
    message = envelope(
        signature=SIGNATURE,
        signed_digest=MANIFEST_HASH,
        signer_key_id="key:alpha",
    )

    assert message.is_signed is True
    assert message.signature == SIGNATURE


def test_envelope_allows_digest_without_signature() -> None:
    message = envelope(signed_digest=MANIFEST_HASH)

    assert message.is_signed is False
    assert message.signed_digest == MANIFEST_HASH


def test_canonical_claims_exclude_the_signature_envelope() -> None:
    message = envelope(
        signature=SIGNATURE,
        signed_digest=MANIFEST_HASH,
        signer_key_id="key:alpha",
    )

    claims = message.canonical_claims()

    assert "signature" not in claims
    assert "signed_digest" not in claims
    assert "signer_key_id" not in claims
    assert claims["message_id"] == MESSAGE_ID
    assert claims["timestamp"] == "2026-12-11T12:00:00.000000Z"
    assert claims["tensor_schema"] == {
        "dtype": "float32",
        "shape": [11, 64],
        "encoding": "safetensors",
    }


def test_canonical_claims_contain_no_floats_and_encode_deterministically() -> None:
    claims = envelope().canonical_claims()

    _assert_no_floats(claims)
    encoded = canonical_json_bytes(claims)
    assert encoded == canonical_json_bytes(envelope().canonical_claims())
    assert b"." in encoded  # the canonical encoder is the one used for signing


def test_canonical_digest_changes_only_with_claims() -> None:
    baseline = canonical_digest(envelope().canonical_claims())
    reordered = canonical_digest(dict(reversed(list(envelope().canonical_claims().items()))))
    different_nonce = canonical_digest(envelope(nonce="f" * 32).canonical_claims())

    assert baseline == reordered
    assert baseline != different_nonce


def test_envelope_rejects_metadata_over_budget() -> None:
    too_many = {f"k{index}": "v" for index in range(MAX_METADATA_ENTRIES + 1)}

    with pytest.raises(ValidationFailure, match="metadata"):
        envelope(metadata=too_many)


def test_envelope_rejects_invalid_metadata_key_and_value() -> None:
    with pytest.raises(ValidationFailure, match="metadata"):
        envelope(metadata={"Bad Key": "v"})
    with pytest.raises(ValidationFailure, match="metadata"):
        envelope(metadata={"trace": "v" * 513})


def test_envelope_rejects_provenance_chain_over_budget() -> None:
    chain = tuple(f"{index:064x}" for index in range(MAX_PROVENANCE_CHAIN_LENGTH + 1))

    with pytest.raises(ValidationError):
        envelope(provenance_chain=chain)


def test_envelope_rejects_malformed_provenance_entry() -> None:
    with pytest.raises(ValidationFailure, match="provenance_chain"):
        envelope(provenance_chain=("not-a-digest",))


def test_tensor_schema_rejects_element_bound_and_rank() -> None:
    with pytest.raises(ValidationFailure, match="element bound"):
        envelope(tensor_schema={"dtype": "float32", "shape": [2_000_001], "encoding": "raw_le"})
    with pytest.raises(ValidationError):
        envelope(
            tensor_schema={"dtype": "float32", "shape": [1, 1, 1, 1, 1], "encoding": "safetensors"}
        )


def test_tensor_schema_enumerates_admissible_dtype_and_encoding() -> None:
    schema = TensorSchema.model_validate({"dtype": "int8", "shape": [4, 4], "encoding": "raw_le"})

    assert schema.dtype == "int8"
    assert schema.encoding == "raw_le"


def test_authorization_scope_requires_unique_capabilities() -> None:
    with pytest.raises(ValidationFailure, match="unique"):
        AuthorizationScope(capabilities=("latent:read", "latent:read"), max_uses=1, issued_by="a")


def test_authorization_scope_rejects_invalid_issuer() -> None:
    with pytest.raises(ValidationFailure, match="issued_by"):
        AuthorizationScope(capabilities=("latent:read",), max_uses=1, issued_by="Issuer")


def test_envelope_is_frozen() -> None:
    message = envelope()

    with pytest.raises(ValidationError):
        message.nonce = "f" * 32


def test_envelope_json_round_trip() -> None:
    message = envelope(signature=SIGNATURE, signed_digest=MANIFEST_HASH, signer_key_id="key:alpha")
    encoded = message.model_dump_json()
    decoded = json.loads(encoded)

    assert decoded["message_id"] == MESSAGE_ID
    assert decoded["tensor_schema"]["shape"] == [11, 64]
    assert JCLPEnvelope.model_validate_json(encoded) == message


# ---------------------------------------------------------------------------
# ExperimentDefinition
# ---------------------------------------------------------------------------


def test_experiment_definition_accepts_a_stage_one_design() -> None:
    experiment = definition()

    assert experiment.slug == "EXP-S1-001"
    assert experiment.stage is Stage.STAGE_1
    assert experiment.status is ExperimentStatus.DRAFT
    assert experiment.hypothesis_refs == ("H1", "H3")
    assert experiment.tolerance == 0.01


def test_experiment_slug_stage_must_match_declared_stage() -> None:
    with pytest.raises(ValidationFailure, match="stage"):
        definition(slug="EXP-S2-001", stage=Stage.STAGE_1)


@pytest.mark.parametrize("slug", ["EXP-S1-01", "EXP-S4-001", "exp-s1-001", "EXP-S1-0011", ""])
def test_experiment_slug_rejects_invalid_format(slug: str) -> None:
    with pytest.raises(ValidationFailure, match="slug"):
        definition(slug=slug)


def test_experiment_rejects_empty_hypothesis_refs() -> None:
    with pytest.raises(ValidationError):
        definition(hypothesis_refs=())


@pytest.mark.parametrize("reference", ["H10", "H0", "h1", "H1,H2", ""])
def test_experiment_rejects_invalid_hypothesis_ref(reference: str) -> None:
    with pytest.raises(ValidationFailure, match="hypothesis"):
        definition(hypothesis_refs=(reference,))


def test_experiment_rejects_duplicate_hypothesis_refs() -> None:
    with pytest.raises(ValidationFailure, match="unique"):
        definition(hypothesis_refs=("H1", "H1"))


def test_experiment_rejects_empty_design() -> None:
    with pytest.raises(ValidationError):
        definition(design={})


def test_experiment_design_rejects_non_finite_floats() -> None:
    with pytest.raises(ValidationFailure, match="non-finite"):
        definition(design={"tolerance": math.nan})
    with pytest.raises(ValidationFailure, match="non-finite"):
        definition(design={"nested": [{"value": math.inf}]})


def test_experiment_design_rejects_non_json_values() -> None:
    with pytest.raises(ValidationFailure, match="JSON-serialisable"):
        definition(design={"callback": object()})


def test_experiment_design_rejects_excessive_node_count() -> None:
    with pytest.raises(ValidationFailure, match="node budget"):
        definition(design={"items": list(range(3_000))})


def test_experiment_design_rejects_excessive_nesting() -> None:
    nested: dict[str, Any] = {"leaf": 1}
    for _ in range(10):
        nested = {"nested": nested}

    with pytest.raises(ValidationFailure, match="nesting"):
        definition(design=nested)


def test_experiment_design_rejects_invalid_keys() -> None:
    with pytest.raises(ValidationFailure, match="keys"):
        definition(design={"bad key": 1})


def test_experiment_design_is_defensively_copied() -> None:
    source: dict[str, Any] = {"seeds": [11]}
    experiment = definition(design=source)
    source["seeds"].append(23)

    assert experiment.design == {"seeds": [11]}


def test_experiment_tolerance_is_bounded() -> None:
    with pytest.raises(ValidationError):
        definition(tolerance=1.5)
    with pytest.raises(ValidationError):
        definition(tolerance=-0.1)
    with pytest.raises(ValidationError):
        definition(tolerance=math.nan)


def test_experiment_rejects_naive_created_at() -> None:
    with pytest.raises(ValidationFailure, match="created_at"):
        definition(created_at=datetime.fromisoformat("2026-12-11T12:00:00"))


def test_lock_returns_a_locked_copy_and_leaves_the_draft_untouched() -> None:
    draft = definition()

    locked = draft.lock()

    assert locked is not draft
    assert locked.status is ExperimentStatus.LOCKED
    assert draft.status is ExperimentStatus.DRAFT
    assert locked.lock().status is ExperimentStatus.LOCKED


def test_archived_experiment_cannot_be_locked() -> None:
    archived = definition(status=ExperimentStatus.ARCHIVED)

    with pytest.raises(ConflictError, match="archived"):
        archived.lock()


def test_ensure_runnable_requires_a_locked_definition() -> None:
    with pytest.raises(ConflictError, match="LOCKED"):
        definition().ensure_runnable()

    assert definition(status=ExperimentStatus.LOCKED).ensure_runnable() is None

    with pytest.raises(ConflictError, match="LOCKED"):
        definition(status=ExperimentStatus.ARCHIVED).ensure_runnable()


def test_experiment_definition_is_frozen() -> None:
    experiment = definition()

    with pytest.raises(ValidationError):
        experiment.status = ExperimentStatus.LOCKED


def test_experiment_definition_json_round_trip() -> None:
    experiment = definition()
    encoded = experiment.model_dump_json()
    decoded = json.loads(encoded)

    assert decoded["stage"] == 1
    assert decoded["status"] == "DRAFT"
    assert decoded["design"]["tolerance"] == 0.01
    assert ExperimentDefinition.model_validate_json(encoded) == experiment


def _assert_no_floats(value: object, path: str = "$") -> None:
    """Assert that a canonical-payload tree contains no float values."""
    assert not isinstance(value, float), path
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str), path
            _assert_no_floats(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_no_floats(item, f"{path}[{index}]")
    else:
        assert value is None or isinstance(value, (str, int, bool)), path
