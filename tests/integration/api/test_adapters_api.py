"""Adapter API integration tests (REQ-20..REQ-23, AC-17/AC-18, threat ``T-05``).

The suite exercises the real service graph through the production middleware. It asserts the
contracts an operator depends on:

* a fit is deterministic given the same paired arrays, seed and split;
* the 200,000-parameter budget is refused *before* training with ``413`` and no row is written;
* an adapter that ties the identity baseline is persisted as ``NO_GAIN`` and cannot be activated;
* activation needs the ``operator`` capability, positive held-out evidence and a manifest that
  still verifies against the *current* model fingerprints (a re-ingested checkpoint is ``409``);
* every fit and activation appends exactly one audit entry to an intact hash chain;
* the request schema refuses non-rectangular, non-finite or oversized arrays at the edge.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from integration.api import ApiHarness, api_harness, copy_checkpoint_variant, role_headers
from john_connor.adapters.entity import AdapterStatus
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)

pytestmark = [pytest.mark.integration, pytest.mark.api]

FIXED_SEED = 20261211
CREATED_AT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
CONFIG_DIGEST = "c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2"
SYNTHETIC_HIDDEN = 8

RESEARCHER = role_headers("researcher")
OPERATOR = role_headers("operator")
AUDITOR = role_headers("auditor")


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    """Default harness with the synthetic checkpoint installed in a writable model root."""
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def _signing_key(api: ApiHarness) -> str:
    """Create (or reuse) one Ed25519 key and return its 64-hex key id."""
    from john_connor.provenance.keys import KeyManager

    manager = KeyManager(api.settings.resolved_key_dir, api.container.clock)
    existing = manager.list()
    if existing:
        return existing[0].key_id
    return manager.init("adapter-signer").key_id


def _ingest_pair(api: ApiHarness) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ingest the synthetic checkpoint and a weight-variant copy as two registry rows."""
    first = api.ingest(name="synthetic_moe")
    assert first.status_code == 201, first.text
    variant = copy_checkpoint_variant(
        api.checkpoint,
        api.model_root / "synthetic_variant",
        flip_weights_byte=True,
    )
    second = api.client.post(
        "/api/v1/models/ingest",
        json={"path": str(variant), "name": "synthetic_variant"},
        headers=OPERATOR,
    )
    assert second.status_code == 201, second.text
    return first.json(), second.json()


def _pair(
    rows: int = 80, dim: int = SYNTHETIC_HIDDEN
) -> tuple[list[list[float]], list[list[float]]]:
    """Return a deterministic paired dataset with a learnable rotation plus intercept."""
    rng = np.random.default_rng(FIXED_SEED)
    source = rng.standard_normal((rows, dim))
    rotation = np.linalg.qr(rng.standard_normal((dim, dim)))[0]
    target = source @ rotation + 0.1
    return source.tolist(), target.tolist()


def _fit_body(
    source_model_id: str,
    destination_model_id: str,
    signing_key_id: str | None,
    *,
    adapter_type: str = "affine",
    name: str | None = None,
    seed: int = 7,
    test_fraction: float = 0.25,
    source_values: list[list[float]] | None = None,
    target_values: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Build one valid fit request body."""
    source, target = _pair()
    body: dict[str, Any] = {
        "src_model_id": source_model_id,
        "dst_model_id": destination_model_id,
        "adapter_type": adapter_type,
        "seed": seed,
        "test_fraction": test_fraction,
        "source_values": source if source_values is None else source_values,
        "target_values": target if target_values is None else target_values,
    }
    if signing_key_id is not None:
        body["signing_key_id"] = signing_key_id
    if name is not None:
        body["name"] = name
    return body


def _post_fit(
    api: ApiHarness,
    body: dict[str, Any],
    *,
    role: str = "researcher",
) -> Any:
    return api.client.post("/api/v1/adapters/fit", json=body, headers=role_headers(role))


def _register_model(
    api: ApiHarness,
    *,
    identifier: str,
    name: str,
    hidden_size: int,
    digest_index: int,
) -> ModelRecord:
    """Persist a synthetic registry record with an explicit hidden width."""
    spec = ArchitectureSpec.model_validate(
        {
            "architecture": "Qwen2MoeForCausalLM",
            "family": "qwen2_moe",
            "hidden_size": hidden_size,
            "num_layers": 2,
            "vocab_size": 256,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "intermediate_size": 2 * hidden_size,
            "dtype": DType.FLOAT32,
            "num_experts": 2,
            "experts_per_tok": 1,
            "model_type": "qwen2_moe",
        }
    )
    fingerprint = ModelFingerprint(
        weights_digest=f"{digest_index:064x}",
        config_digest=CONFIG_DIGEST,
        param_count=10_000 + digest_index,
        tensor_count=9,
        file_size_bytes=4096,
        architecture=spec,
    )
    return api.container.repositories.models.add(
        ModelRecord(
            id=identifier,
            name=name,
            architecture=spec,
            fingerprint=fingerprint,
            source_path=str(api.model_root / name),
            source_kind=SourceKind.LOCAL_DIR,
            provenance_status=ProvenanceStatus.EXPERIMENTAL,
            created_at=CREATED_AT,
        )
    )


def _adapter_audit_actions(api: ApiHarness) -> list[str]:
    """Return only adapter audit actions (ingest records its own model entries)."""
    return [
        entry.action
        for entry in api.container.repositories.audit.list_entries()
        if entry.action in {"ADAPTER_FITTED", "ADAPTER_ACTIVATED"}
    ]


# --------------------------------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------------------------------


def test_fit_persists_fitted_adapter_with_held_out_evidence(api: ApiHarness) -> None:
    source_model, destination_model = _ingest_pair(api)
    body = _fit_body(
        source_model["id"],
        destination_model["id"],
        _signing_key(api),
        name="affine-v7-v8",
    )

    response = _post_fit(api, body)

    assert response.status_code == 201, response.text
    payload = response.json()
    adapter = payload["adapter"]
    assert adapter["name"] == "affine-v7-v8"
    assert adapter["adapter_type"] == "affine"
    assert adapter["src_dim"] == SYNTHETIC_HIDDEN
    assert adapter["dst_dim"] == SYNTHETIC_HIDDEN
    assert adapter["parameter_count"] == SYNTHETIC_HIDDEN**2 + SYNTHETIC_HIDDEN
    assert adapter["status"] == AdapterStatus.FITTED.value
    assert len(adapter["artifact_hash"]) == 64
    assert len(adapter["manifest_hash"]) == 64
    assert payload["r2_test"] > 0.99
    assert payload["baseline_delta"] > 0.0
    assert payload["no_gain"] is False
    assert payload["n_train"] + payload["n_test"] == len(body["source_values"])

    listing = api.client.get("/api/v1/adapters").json()
    assert listing["meta"] == {"total": 1, "limit": 50, "offset": 0}
    assert listing["data"] == [adapter]

    entries = [
        entry
        for entry in api.container.repositories.audit.list_entries()
        if entry.action.startswith("ADAPTER_")
    ]
    assert [entry.action for entry in entries] == ["ADAPTER_FITTED"]
    assert entries[0].actor == "researcher:api"
    assert entries[0].subject == adapter["id"]
    assert api.container.repositories.audit.verify_chain().valid is True


def test_fit_is_deterministic_for_the_same_arrays_and_seed(api: ApiHarness) -> None:
    source_model, destination_model = _ingest_pair(api)
    signing = _signing_key(api)
    first = _post_fit(
        api,
        _fit_body(
            source_model["id"],
            destination_model["id"],
            signing,
            name="deterministic-a",
        ),
    )
    second = _post_fit(
        api,
        _fit_body(
            source_model["id"],
            destination_model["id"],
            signing,
            name="deterministic-b",
        ),
    )

    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text
    left = first.json()
    right = second.json()
    for field in (
        "adapter_type",
        "r2_train",
        "r2_test",
        "mse_test",
        "cosine_test",
        "baseline_identity_r2",
        "baseline_delta",
        "parameter_count",
        "n_train",
        "n_test",
        "seed",
        "no_gain",
    ):
        assert left[field] == right[field], field
    # Identical fitted arrays produce the same content-addressed artifact...
    assert left["adapter"]["artifact_hash"] == right["adapter"]["artifact_hash"]
    # ...while the signed manifests differ because each names a different adapter.
    assert left["adapter"]["manifest_hash"] != right["adapter"]["manifest_hash"]


def test_no_gain_adapter_is_recorded_but_not_activatable(api: ApiHarness) -> None:
    """Identity on unrelated data ties the identity baseline: ``NO_GAIN`` blocks activation."""
    source_model, destination_model = _ingest_pair(api)
    body = _fit_body(
        source_model["id"],
        destination_model["id"],
        _signing_key(api),
        adapter_type="identity",
        name="identity-control",
    )

    fitted = _post_fit(api, body)

    assert fitted.status_code == 201, fitted.text
    payload = fitted.json()
    assert payload["adapter"]["status"] == AdapterStatus.NO_GAIN.value
    assert payload["no_gain"] is True
    assert payload["baseline_delta"] == 0.0
    assert payload["parameter_count"] == 0

    activation = api.client.post(
        f"/api/v1/adapters/{payload['adapter']['id']}/activate",
        headers=OPERATOR,
    )

    assert activation.status_code == 409
    assert activation.json()["error"]["code"] == "jc.adapters.not_activatable"
    stored = api.container.repositories.adapters.get(payload["adapter"]["id"])
    assert stored.status is AdapterStatus.NO_GAIN
    assert _adapter_audit_actions(api) == ["ADAPTER_FITTED"]


def test_fit_refuses_an_incompatible_model_pair(api: ApiHarness) -> None:
    """A hidden-width mismatch is refused before fitting, with ``409`` and no row."""
    narrow = _register_model(
        api,
        identifier="00000000-0000-0000-0000-000000000201",
        name="narrow",
        hidden_size=8,
        digest_index=21,
    )
    wide = _register_model(
        api,
        identifier="00000000-0000-0000-0000-000000000202",
        name="wide",
        hidden_size=16,
        digest_index=22,
    )
    source_values = np.zeros((30, 8), dtype=np.float64).tolist()
    target_values = np.zeros((30, 16), dtype=np.float64).tolist()

    response = _post_fit(
        api,
        _fit_body(
            narrow.id,
            wide.id,
            _signing_key(api),
            source_values=source_values,
            target_values=target_values,
        ),
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "jc.resource.conflict"
    assert api.client.get("/api/v1/adapters").json()["meta"]["total"] == 0


def test_fit_refuses_arrays_that_disagree_with_the_registered_width(api: ApiHarness) -> None:
    """AC-17: an 8-wide model with a 7-wide operand is a typed ``DIM_MISMATCH``."""
    source_model, destination_model = _ingest_pair(api)
    source_values = np.zeros((30, SYNTHETIC_HIDDEN), dtype=np.float64).tolist()
    target_values = np.zeros((30, SYNTHETIC_HIDDEN - 1), dtype=np.float64).tolist()

    response = _post_fit(
        api,
        _fit_body(
            source_model["id"],
            destination_model["id"],
            _signing_key(api),
            source_values=source_values,
            target_values=target_values,
        ),
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "jc.compatibility.incompatible"
    assert api.client.get("/api/v1/adapters").json()["meta"]["total"] == 0


def test_parameter_budget_is_refused_before_training(api: ApiHarness) -> None:
    """AC-18: a 512x512 affine layout is 262,656 parameters, refused with ``413``."""
    source = _register_model(
        api,
        identifier="00000000-0000-0000-0000-000000000203",
        name="budget_source",
        hidden_size=512,
        digest_index=23,
    )
    destination = _register_model(
        api,
        identifier="00000000-0000-0000-0000-000000000204",
        name="budget_destination",
        hidden_size=512,
        digest_index=24,
    )
    source_values = [[0.5] * 512 for _ in range(512)]
    target_values = [[0.25] * 512 for _ in range(512)]

    response = _post_fit(
        api,
        _fit_body(
            source.id,
            destination.id,
            _signing_key(api),
            source_values=source_values,
            target_values=target_values,
        ),
    )

    assert response.status_code == 413, response.text
    error = response.json()["error"]
    assert error["code"] == "jc.adapters.budget_exceeded"
    assert "details" not in error
    assert api.client.get("/api/v1/adapters").json()["meta"]["total"] == 0
    assert _adapter_audit_actions(api) == []


# --------------------------------------------------------------------------------------------------
# Activation
# --------------------------------------------------------------------------------------------------


def test_activation_requires_operator_and_positive_baseline(api: ApiHarness) -> None:
    source_model, destination_model = _ingest_pair(api)
    fitted = _post_fit(
        api,
        _fit_body(
            source_model["id"],
            destination_model["id"],
            _signing_key(api),
            name="activate-me",
        ),
    )
    assert fitted.status_code == 201, fitted.text
    adapter_id = fitted.json()["adapter"]["id"]

    denied = api.client.post(
        f"/api/v1/adapters/{adapter_id}/activate",
        headers=RESEARCHER,
    )
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "jc.api.role_denied"
    assert api.container.repositories.adapters.get(adapter_id).status is AdapterStatus.FITTED

    activated = api.client.post(
        f"/api/v1/adapters/{adapter_id}/activate",
        headers=OPERATOR,
    )
    assert activated.status_code == 200, activated.text
    body = activated.json()
    assert body["status"] == AdapterStatus.ACTIVE.value
    assert body["r2_score"] is not None
    assert body["r2_score"] > 0.99
    assert body["baseline_delta"] is not None
    assert body["baseline_delta"] > 0.0

    entries = [
        entry
        for entry in api.container.repositories.audit.list_entries()
        if entry.action.startswith("ADAPTER_")
    ]
    assert [entry.action for entry in entries] == ["ADAPTER_FITTED", "ADAPTER_ACTIVATED"]
    assert entries[-1].actor == "operator:api"
    assert entries[-1].subject == adapter_id
    assert api.container.repositories.audit.verify_chain().valid is True

    # Idempotent re-activation: no transition means no second audit entry.
    repeated = api.client.post(
        f"/api/v1/adapters/{adapter_id}/activate",
        headers=OPERATOR,
    )
    assert repeated.status_code == 200
    assert repeated.json()["status"] == AdapterStatus.ACTIVE.value
    assert len(_adapter_audit_actions(api)) == 2


def test_activation_refuses_a_missing_manifest_artifact(api: ApiHarness) -> None:
    source_model, destination_model = _ingest_pair(api)
    fitted = _post_fit(
        api,
        _fit_body(
            source_model["id"],
            destination_model["id"],
            _signing_key(api),
            name="manifest-missing",
        ),
    )
    assert fitted.status_code == 201, fitted.text
    adapter = fitted.json()["adapter"]
    api.container.artifacts.resolve(adapter["manifest_hash"]).unlink()

    response = api.client.post(
        f"/api/v1/adapters/{adapter['id']}/activate",
        headers=OPERATOR,
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "jc.adapters.not_activatable"
    assert api.container.repositories.adapters.get(adapter["id"]).status is AdapterStatus.FITTED


def test_activation_refuses_fingerprint_drift(api: ApiHarness) -> None:
    """T-05: a checkpoint re-ingested under new weights invalidates the fitted adapter."""
    source_model, destination_model = _ingest_pair(api)
    fitted = _post_fit(
        api,
        _fit_body(
            source_model["id"],
            destination_model["id"],
            _signing_key(api),
            name="drift-me",
        ),
    )
    assert fitted.status_code == 201, fitted.text
    adapter = fitted.json()["adapter"]

    with api.container.database.transaction(write=True) as connection:
        connection.exec_driver_sql(
            "UPDATE models SET weights_digest = ? WHERE id = ?",
            ("0" * 64, source_model["id"]),
        )

    response = api.client.post(
        f"/api/v1/adapters/{adapter['id']}/activate",
        headers=OPERATOR,
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "jc.adapters.not_activatable"
    assert api.container.repositories.adapters.get(adapter["id"]).status is AdapterStatus.FITTED
    assert _adapter_audit_actions(api) == ["ADAPTER_FITTED"]


def test_activation_of_an_unknown_adapter_is_404(api: ApiHarness) -> None:
    response = api.client.post(
        "/api/v1/adapters/00000000-0000-7000-8000-000000000999/activate",
        headers=OPERATOR,
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "jc.resource.not_found"


# --------------------------------------------------------------------------------------------------
# Capabilities and input validation
# --------------------------------------------------------------------------------------------------


def test_fit_requires_the_researcher_capability(api: ApiHarness) -> None:
    source_model, destination_model = _ingest_pair(api)

    response = _post_fit(
        api,
        _fit_body(source_model["id"], destination_model["id"], _signing_key(api)),
        role="auditor",
    )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "jc.api.role_denied"
    assert api.client.get("/api/v1/adapters").json()["meta"]["total"] == 0
    assert _adapter_audit_actions(api) == []


def test_unknown_role_is_rejected_on_adapter_routes(api: ApiHarness) -> None:
    response = api.client.get("/api/v1/adapters", headers=role_headers("wizard"))

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "jc.api.unknown_role"


def test_fit_requires_an_available_signing_key(api: ApiHarness) -> None:
    source_model, destination_model = _ingest_pair(api)
    missing = _fit_body(source_model["id"], destination_model["id"], None)

    absent = _post_fit(api, missing)
    assert absent.status_code == 409
    assert absent.json()["error"]["code"] == "jc.adapters.signing_key_required"

    unknown = _fit_body(source_model["id"], destination_model["id"], "f" * 32)
    unavailable = _post_fit(api, unknown)
    assert unavailable.status_code == 409
    assert unavailable.json()["error"]["code"] == "jc.adapters.signing_key_required"
    assert api.client.get("/api/v1/adapters").json()["meta"]["total"] == 0


def test_fit_unknown_model_is_a_typed_404(api: ApiHarness) -> None:
    source_model, _ = _ingest_pair(api)
    body = _fit_body(
        source_model["id"],
        "00000000-0000-7000-8000-000000000999",
        _signing_key(api),
    )

    response = _post_fit(api, body)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "jc.resource.not_found"


@pytest.mark.parametrize(
    "mutation",
    [
        "single_row",
        "ragged_rows",
        "too_wide",
        "non_numeric",
        "boolean",
        "non_finite",
    ],
)
def test_fit_rejects_malformed_arrays(api: ApiHarness, mutation: str) -> None:
    source_model, destination_model = _ingest_pair(api)
    source, target = _pair(rows=6)
    if mutation == "single_row":
        source, target = source[:1], target[:1]
    elif mutation == "ragged_rows":
        target = [target[0][:3], *target[1:]]
    elif mutation == "too_wide":
        source = [[0.0] * 513 for _ in range(2)]
        target = [[0.0] * SYNTHETIC_HIDDEN for _ in range(2)]
    elif mutation == "non_numeric":
        source = [[*source[0][:-1], "not-a-number"], *source[1:]]
    elif mutation == "boolean":
        source = [[*source[0][:-1], True], *source[1:]]
    else:
        target = [[*target[0][:1], float("inf")], *target[1:]]

    body = _fit_body(
        source_model["id"],
        destination_model["id"],
        _signing_key(api),
        source_values=source,
        target_values=target,
    )

    response = (
        api.client.post(
            "/api/v1/adapters/fit",
            content=json.dumps(body),
            headers={**RESEARCHER, "Content-Type": "application/json"},
        )
        if mutation == "non_finite"
        else _post_fit(api, body)
    )

    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "jc.validation.failed"
    assert error["details"]["errors"]
    assert api.client.get("/api/v1/adapters").json()["meta"]["total"] == 0


# --------------------------------------------------------------------------------------------------
# Listing
# --------------------------------------------------------------------------------------------------


def test_adapter_listing_paginates_filters_and_validates(api: ApiHarness) -> None:
    source_model, destination_model = _ingest_pair(api)
    signing = _signing_key(api)
    for name in ("listing-a", "listing-b"):
        response = _post_fit(
            api,
            _fit_body(
                source_model["id"],
                destination_model["id"],
                signing,
                name=name,
            ),
        )
        assert response.status_code == 201, response.text

    page = api.client.get("/api/v1/adapters", params={"limit": 1, "offset": 0})
    assert page.status_code == 200
    body = page.json()
    assert body["meta"] == {"total": 2, "limit": 1, "offset": 0}
    assert len(body["data"]) == 1

    filtered = api.client.get("/api/v1/adapters", params={"status": AdapterStatus.FITTED.value})
    assert filtered.status_code == 200
    assert filtered.json()["meta"]["total"] == 2

    assert api.client.get("/api/v1/adapters", params={"status": "BROKEN"}).status_code == 422
    assert api.client.get("/api/v1/adapters", params={"limit": 0}).status_code == 422
    assert api.client.get("/api/v1/adapters", params={"limit": 501}).status_code == 422

    read_only = api.client.get("/api/v1/adapters", headers=AUDITOR)
    assert read_only.status_code == 200
