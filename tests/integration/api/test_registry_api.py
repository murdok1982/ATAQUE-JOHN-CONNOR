"""Registry API tests: ingest, list, detail, fingerprint, delete and the role gate (JC-018).

The tests exercise the real service graph through the production middleware. They assert the wire
contract, not implementation details: status codes, the error envelope, the role gate, path
containment, digest identity and referential integrity on delete.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from integration.api import ApiHarness, api_harness, copy_checkpoint_variant, role_headers
from john_connor.core.errors import ResourceLimitError
from john_connor.core.ids import uuid7
from john_connor.models.registry import ModelRegistry
from john_connor.representations.entity import (
    PositionStrategy,
    RepresentationRecord,
    RepresentationStats,
)
from john_connor.storage.artifacts import ArtifactKind

pytestmark = pytest.mark.integration

OPERATOR = role_headers("operator")

MISSING_MODEL_ID = "00000000-0000-7000-8000-000000000999"


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    """Default harness with the synthetic checkpoint installed in a writable model root."""
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def _ingest(api: ApiHarness, **kwargs: Any) -> dict[str, Any]:
    """Ingest the copied checkpoint and return the created record."""
    response = api.ingest(**kwargs)
    assert response.status_code == 201, response.text
    return response.json()


def test_registry_lifecycle(api: ApiHarness) -> None:
    """Ingest -> list -> get -> fingerprint -> delete -> 404, all through the wire contract."""
    created = _ingest(api, name="synthetic_moe")

    assert created["name"] == "synthetic_moe"
    assert created["family"] == "qwen2_moe"
    assert created["architecture"] == "Qwen2MoeForCausalLM"
    assert created["hidden_size"] == 8
    assert created["num_layers"] == 2
    assert created["vocab_size"] == 16
    assert created["dtype"] == "float32"
    assert created["provenance_status"] == "EXPERIMENTAL"
    assert len(created["weights_digest"]) == 64
    assert len(created["config_digest"]) == 64
    model_id = created["id"]

    listing = api.client.get("/api/v1/models").json()
    assert listing["meta"] == {"total": 1, "limit": 50, "offset": 0}
    assert [item["id"] for item in listing["data"]] == [model_id]

    detail = api.client.get(f"/api/v1/models/{model_id}")
    assert detail.status_code == 200
    assert detail.json() == created

    fingerprint = api.client.get(f"/api/v1/models/{model_id}/fingerprint")
    assert fingerprint.status_code == 200
    fingerprint_body = fingerprint.json()
    assert fingerprint_body["model_id"] == model_id
    assert fingerprint_body["weights_digest"] == created["weights_digest"]
    assert fingerprint_body["tensor_count"] == created["tensor_count"]
    assert fingerprint_body["architecture"]["num_experts"] == 2

    deleted = api.client.delete(f"/api/v1/models/{model_id}", headers=OPERATOR)
    assert deleted.status_code == 204
    assert deleted.content == b""

    assert api.client.get(f"/api/v1/models/{model_id}").status_code == 404
    assert api.client.delete(f"/api/v1/models/{model_id}", headers=OPERATOR).status_code == 404


def test_reingesting_identical_bytes_is_idempotent(api: ApiHarness) -> None:
    """The same artifact under the same name returns the original record, not a duplicate row."""
    first = _ingest(api, name="synthetic_moe")
    second = _ingest(api, name="synthetic_moe")

    assert second["id"] == first["id"]
    assert api.client.get("/api/v1/models").json()["meta"]["total"] == 1


def test_ingest_requires_the_operator_capability(api: ApiHarness) -> None:
    """The read-only role is rejected before the domain layer is entered."""
    response = api.ingest(role="auditor")

    assert response.status_code == 403
    error = response.json()["error"]
    assert error["code"] == "jc.api.role_denied"
    assert error["request_id"]
    assert "details" not in error
    assert api.client.get("/api/v1/models").json()["meta"]["total"] == 0


def test_unknown_role_is_rejected_on_every_route(api: ApiHarness) -> None:
    """An unrecognised capability label is a 403, never a silent downgrade to auditor."""
    response = api.client.get("/api/v1/models", headers=role_headers("wizard"))

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "jc.api.unknown_role"


def test_ingest_rejects_a_body_outside_the_schema(api: ApiHarness) -> None:
    """A missing field and an unknown field are both field-level 422s, with no echoed input."""
    missing = api.client.post("/api/v1/models/ingest", json={}, headers=OPERATOR)
    assert missing.status_code == 422
    error = missing.json()["error"]
    assert error["code"] == "jc.validation.failed"
    locations = [item["loc"] for item in error["details"]["errors"]]
    assert ["body", "path"] in locations

    extra = api.client.post(
        "/api/v1/models/ingest",
        json={"path": str(api.checkpoint), "unexpected": "value"},
        headers=OPERATOR,
    )
    assert extra.status_code == 422
    assert ["body", "unexpected"] in [
        item["loc"] for item in extra.json()["error"]["details"]["errors"]
    ]


def test_ingest_rejects_a_path_outside_the_model_root(
    api: ApiHarness,
    tmp_path: Path,
) -> None:
    """The traversal guard maps to 403 and no partial row is written."""
    outside = tmp_path / "outside_model_root"
    outside.mkdir()
    response = api.ingest(outside)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "jc.security.violation"
    assert api.client.get("/api/v1/models").json()["meta"]["total"] == 0


def test_ingest_maps_a_missing_artifact_to_422(api: ApiHarness) -> None:
    """A path inside the root that holds no artifact is a typed 422, not a 500."""
    missing = api.model_root / "absent_checkpoint"
    response = api.ingest(missing)

    assert response.status_code == 422
    assert response.json()["error"]["code"].startswith("jc.model.")


def test_ingest_maps_a_tensor_resource_limit_to_413(
    api: ApiHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The header DoS guard's ResourceLimitError is surfaced as 413, not as a generic failure."""

    def _too_large(
        self: ModelRegistry,
        path: object,
        *,
        name: str | None = None,
        notes: str | None = None,
    ) -> object:
        raise ResourceLimitError(
            "declared tensor exceeds the hard element bound",
            {"field": "max_elements_per_tensor"},
        )

    monkeypatch.setattr(ModelRegistry, "ingest", _too_large)

    response = api.ingest()

    assert response.status_code == 413
    error = response.json()["error"]
    assert error["code"] == "jc.resource.limit_exceeded"
    assert "details" not in error


def test_duplicate_name_with_a_different_digest_is_a_conflict(
    api: ApiHarness,
    synthetic_checkpoint: Path,
) -> None:
    """One handle can never describe two weight sets."""
    _ingest(api, name="shared_handle")
    variant = copy_checkpoint_variant(
        synthetic_checkpoint,
        api.model_root / "variant_checkpoint",
        flip_weights_byte=True,
    )

    response = api.client.post(
        "/api/v1/models/ingest",
        json={"path": str(variant), "name": "shared_handle"},
        headers=OPERATOR,
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "jc.resource.conflict"
    assert "details" not in error
    assert api.client.get("/api/v1/models").json()["meta"]["total"] == 1


def test_delete_is_refused_while_a_representation_references_the_model(
    api: ApiHarness,
) -> None:
    """Referential integrity is enforced by the database and surfaced as 409, not a 500."""
    created = _ingest(api)
    now: datetime = api.container.clock.now().astimezone(UTC)
    artifact = api.container.artifacts.put_bytes(
        b"latent-bytes-for-delete-conflict",
        kind=ArtifactKind.TENSOR,
        media_type="application/octet-stream",
    )
    api.container.repositories.artifacts.register(artifact)
    api.container.repositories.representations.add(
        RepresentationRecord(
            id=str(uuid7(api.container.clock)),
            model_id=created["id"],
            layer_index=0,
            position_strategy=PositionStrategy.LAST,
            shape=(8,),
            dtype="float32",
            stats=RepresentationStats(
                mean=0.0,
                std=1.0,
                norm=2.828427,
                min=-1.0,
                max=1.0,
                finite_fraction=1.0,
            ),
            artifact_hash=artifact.hash,
            created_at=now,
        )
    )

    response = api.client.delete(f"/api/v1/models/{created['id']}", headers=OPERATOR)

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "jc.resource.conflict"
    assert api.client.get(f"/api/v1/models/{created['id']}").status_code == 200


def test_list_validates_filters_and_pagination(api: ApiHarness) -> None:
    """Provenance is a closed filter and page bounds are validated at the edge."""
    _ingest(api)

    filtered = api.client.get("/api/v1/models?provenance=EXPERIMENTAL")
    assert filtered.status_code == 200
    assert filtered.json()["meta"]["total"] == 1

    assert api.client.get("/api/v1/models?provenance=NOT_A_TIER").status_code == 422
    assert api.client.get("/api/v1/models?limit=0").status_code == 422
    assert api.client.get("/api/v1/models?limit=501").status_code == 422
    assert api.client.get("/api/v1/models?offset=-1").status_code == 422


def test_get_rejects_a_non_uuid_identifier(api: ApiHarness) -> None:
    """A malformed identifier is a 422 from the domain validator, mapped by the single handler."""
    response = api.client.get("/api/v1/models/not-a-uuid")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "jc.validation.failed"


def test_get_unknown_model_is_a_typed_404(api: ApiHarness) -> None:
    response = api.client.get(f"/api/v1/models/{MISSING_MODEL_ID}")

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "jc.resource.not_found"
    assert "details" not in error


def test_capability_labels_are_case_insensitive(api: ApiHarness) -> None:
    """The gate normalises the label once; it does not invent a fifth role."""
    response = api.client.get("/api/v1/models", headers=role_headers("AUDITOR"))

    assert response.status_code == 200


def test_unknown_route_returns_the_envelope(api: ApiHarness) -> None:
    response = api.client.get("/api/v1/nope")

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "jc.api.not_found"
    assert error["request_id"]
