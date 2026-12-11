"""Compatibility endpoint and verdict integration tests (REQ-10, threat ``T-05``).

The suite pins the three verdicts the platform must never blur together:

* ``IDENTICAL`` - the same content fingerprint, whether referenced twice by the same id or by two
  registry rows: weights are swappable;
* ``REPRESENTATION_ONLY`` - equal residual width but a different expert count: a latent channel may
  exist through an adapter, the weights remain non-swappable;
* ``INCOMPATIBLE`` - different residual width: no representation mapping exists at all.

It also pins the HTTP edge: unknown ids are typed ``404``, malformed ids are field-level ``422``,
and ``src == dst`` is a valid query that must resolve to ``IDENTICAL`` instead of being rejected.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from integration.api import ApiHarness, api_harness
from john_connor.models.compatibility import CompatibilityReason, CompatibilityVerdict
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)

pytestmark = pytest.mark.integration

CREATED_AT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
CONFIG_DIGEST = "c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2"
MODEL_ID = "00000000-0000-0000-0000-000000000101"
SECOND_MODEL_ID = "00000000-0000-0000-0000-000000000102"
THIRD_MODEL_ID = "00000000-0000-0000-0000-000000000103"
MISSING_MODEL_ID = "00000000-0000-7000-8000-000000000999"


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    """Live application over a temporary container; no environment reads."""
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def _digest(index: int) -> str:
    """Return a deterministic 64-hex digest for a synthetic checkpoint."""
    return f"{index:064x}"


def _architecture(*, hidden_size: int, num_experts: int | None) -> ArchitectureSpec:
    return ArchitectureSpec.model_validate(
        {
            "architecture": "Qwen2MoeForCausalLM",
            "family": "qwen2_moe",
            "hidden_size": hidden_size,
            "num_layers": 2,
            "vocab_size": 256,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "intermediate_size": 128,
            "dtype": DType.FLOAT32,
            "num_experts": num_experts,
            "experts_per_tok": 2 if num_experts is not None else None,
            "model_type": "qwen2_moe",
        }
    )


def _record(
    *,
    identifier: str,
    name: str,
    hidden_size: int,
    num_experts: int | None,
    digest_index: int,
) -> ModelRecord:
    spec = _architecture(hidden_size=hidden_size, num_experts=num_experts)
    fingerprint = ModelFingerprint(
        weights_digest=_digest(digest_index),
        config_digest=CONFIG_DIGEST,
        param_count=100_000 + digest_index,
        tensor_count=9,
        file_size_bytes=4096,
        architecture=spec,
    )
    return ModelRecord(
        id=identifier,
        name=name,
        architecture=spec,
        fingerprint=fingerprint,
        source_path=f"/synthetic/models/{name}",
        source_kind=SourceKind.LOCAL_DIR,
        provenance_status=ProvenanceStatus.EXPERIMENTAL,
        created_at=CREATED_AT,
    )


def _register(api: ApiHarness, record: ModelRecord) -> ModelRecord:
    """Persist a synthetic registry record through the typed repository."""
    return api.container.repositories.models.add(record)


def _compatibility(api: ApiHarness, src: str, dst: str) -> Any:
    return api.client.get("/api/v1/compatibility", params={"src": src, "dst": dst})


def test_same_identifier_is_identical_and_swappable(api: ApiHarness) -> None:
    """``src == dst`` is a valid query: one checkpoint compared with itself is ``IDENTICAL``."""
    _register(
        api,
        _record(
            identifier=MODEL_ID,
            name="synthetic_moe",
            hidden_size=64,
            num_experts=8,
            digest_index=1,
        ),
    )

    response = _compatibility(api, MODEL_ID, MODEL_ID)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verdict"] == CompatibilityVerdict.IDENTICAL.value
    assert body["weight_swappable"] is True
    assert body["compatible_for_representation"] is True
    assert CompatibilityReason.SAME_WEIGHTS.value in body["reasons"]
    assert body["dimensions"]["src_hidden_size"] == 64
    assert body["dimensions"]["dst_num_experts"] == 8


def test_expert_count_difference_is_representation_only(api: ApiHarness) -> None:
    """Equal width with 8 vs 9 experts: adapters may align it, weights never swap."""
    _register(
        api,
        _record(
            identifier=MODEL_ID,
            name="moe_v7",
            hidden_size=64,
            num_experts=8,
            digest_index=1,
        ),
    )
    _register(
        api,
        _record(
            identifier=SECOND_MODEL_ID,
            name="moe_v8",
            hidden_size=64,
            num_experts=9,
            digest_index=2,
        ),
    )

    response = _compatibility(api, MODEL_ID, SECOND_MODEL_ID)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verdict"] == CompatibilityVerdict.REPRESENTATION_ONLY.value
    assert body["compatible_for_representation"] is True
    assert body["weight_swappable"] is False
    reasons = set(body["reasons"])
    assert CompatibilityReason.EXPERT_COUNT_DIFFERS.value in reasons
    assert CompatibilityReason.SAME_FAMILY.value in reasons
    assert CompatibilityReason.SAME_ARCHITECTURE.value in reasons
    assert CompatibilityReason.HIDDEN_SIZE_DIFFERS.value not in reasons
    assert body["dimensions"] == {
        "src_hidden_size": 64,
        "dst_hidden_size": 64,
        "src_num_layers": 2,
        "dst_num_layers": 2,
        "src_vocab_size": 256,
        "dst_vocab_size": 256,
        "src_num_experts": 8,
        "dst_num_experts": 9,
    }


def test_hidden_size_difference_is_incompatible(api: ApiHarness) -> None:
    """A residual stream of a different width leaves no representation mapping at all."""
    _register(
        api,
        _record(
            identifier=MODEL_ID,
            name="moe_v7",
            hidden_size=64,
            num_experts=8,
            digest_index=1,
        ),
    )
    _register(
        api,
        _record(
            identifier=THIRD_MODEL_ID,
            name="moe_wide",
            hidden_size=128,
            num_experts=8,
            digest_index=3,
        ),
    )

    response = _compatibility(api, MODEL_ID, THIRD_MODEL_ID)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verdict"] == CompatibilityVerdict.INCOMPATIBLE.value
    assert body["compatible_for_representation"] is False
    assert body["weight_swappable"] is False
    reasons = set(body["reasons"])
    assert CompatibilityReason.HIDDEN_SIZE_DIFFERS.value in reasons
    assert CompatibilityReason.ADAPTER_REQUIRED.value in reasons


def test_provenance_caveat_is_reported_but_never_blocks(api: ApiHarness) -> None:
    """The subject checkpoints are ``EXPERIMENTAL``; the caveat must be visible on the wire."""
    _register(
        api,
        _record(
            identifier=MODEL_ID,
            name="moe_v7",
            hidden_size=64,
            num_experts=8,
            digest_index=1,
        ),
    )
    _register(
        api,
        _record(
            identifier=SECOND_MODEL_ID,
            name="moe_v8",
            hidden_size=64,
            num_experts=9,
            digest_index=2,
        ),
    )

    body = _compatibility(api, MODEL_ID, SECOND_MODEL_ID).json()

    assert CompatibilityReason.PROVENANCE_UNVERIFIED.value in body["reasons"]
    assert body["compatible_for_representation"] is True


def test_unknown_model_is_a_typed_404(api: ApiHarness) -> None:
    _register(
        api,
        _record(
            identifier=MODEL_ID,
            name="moe_v7",
            hidden_size=64,
            num_experts=8,
            digest_index=1,
        ),
    )

    response = _compatibility(api, MODEL_ID, MISSING_MODEL_ID)

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "jc.resource.not_found"
    assert "details" not in error


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        ("not-a-uuid", MODEL_ID),
        (MODEL_ID, "00000000-0000-0000-0000-00000000010"),
        ("00000000-0000-0000-0000-0000000001zz", MODEL_ID),
    ],
)
def test_malformed_identifiers_are_field_level_422(
    api: ApiHarness,
    src: str,
    dst: str,
) -> None:
    response = _compatibility(api, src, dst)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "jc.validation.failed"
    locations = [item["loc"] for item in error["details"]["errors"]]
    assert any(location[-1] in {"src", "dst"} for location in locations)


def test_missing_query_parameters_are_422(api: ApiHarness) -> None:
    response = api.client.get("/api/v1/compatibility", params={"src": MODEL_ID})

    assert response.status_code == 422
    locations = [item["loc"] for item in response.json()["error"]["details"]["errors"]]
    assert ["query", "dst"] in locations
