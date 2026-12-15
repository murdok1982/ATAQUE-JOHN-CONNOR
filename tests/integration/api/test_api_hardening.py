"""API hardening tests: OpenAPI 3.1 completeness, 422 field errors, no-leak 500 (AC-32/34)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from integration.api import ApiHarness, api_harness, role_headers
from john_connor.storage.db import Database

pytestmark = [pytest.mark.integration, pytest.mark.api]

OPERATOR = role_headers("operator")


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def test_openapi_complete_and_validation_422(api: ApiHarness) -> None:
    """AC-32: OpenAPI 3.1 with responses on every operation; invalid body yields field-level 422."""
    response = api.client.get("/api/v1/openapi.json")
    assert response.status_code == 200
    document: dict[str, Any] = response.json()
    assert document["openapi"].startswith("3.1")
    expected_paths = {
        "/api/v1/health",
        "/api/v1/system",
        "/api/v1/config",
        "/api/v1/models",
        "/api/v1/compatibility",
        "/api/v1/latent/capture",
        "/api/v1/decoding/decode",
        "/api/v1/protocol/messages",
        "/api/v1/defense/events",
        "/api/v1/defense/trust",
        "/api/v1/defense/policies",
        "/api/v1/defense/policies/evaluate",
        "/api/v1/forensics/export",
        "/api/v1/forensics/verify",
        "/api/v1/benchmarks/run",
        "/api/v1/experiments",
        "/api/v1/experiments/{experiment_id}/runs",
        "/api/v1/reports/{run_id}",
        "/api/v1/reports/{run_id}/manifest",
    }
    assert expected_paths <= set(document["paths"])
    for path, operations in document["paths"].items():
        for method, operation in operations.items():
            if method in {"parameters", "summary", "description"}:
                continue
            assert operation.get("responses"), f"{method.upper()} {path} has no responses"

    invalid = api.client.post(
        "/api/v1/models/ingest",
        json={"path": "x", "unexpected": 1},
        headers=OPERATOR,
    )
    assert invalid.status_code == 422
    error = invalid.json()["error"]
    assert error["code"] == "jc.validation.failed"
    assert isinstance(error["details"]["errors"], list)
    assert any("unexpected" in item["loc"] for item in error["details"]["errors"])


def test_internal_error_leaks_nothing(
    tmp_path: Path,
    synthetic_checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-34: internal failure returns only the envelope, never traceback/path/message."""
    secret = "/home/researcher/private/jc.db exploded"

    def _explode(self: Database) -> bool:
        raise RuntimeError(secret)

    monkeypatch.setattr(Database, "is_healthy", _explode)
    with api_harness(
        tmp_path,
        synthetic_checkpoint,
        raise_server_exceptions=False,
    ) as broken:
        response = broken.client.get("/api/v1/system")

    assert response.status_code == 500
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == "jc.internal"
    assert body["error"]["message"] == "internal error"
    assert body["error"]["request_id"] == response.headers["x-request-id"]
    lowered = response.text.lower()
    for forbidden in ("traceback", "/home/", "runtimeerror", "python", "exploded"):
        assert forbidden not in lowered


def test_host_origin_and_body_guards(api: ApiHarness) -> None:
    """DNS rebinding, cross-site Origin and oversized bodies are refused at the edge."""
    rebinding = api.client.get("/api/v1/health", headers={"Host": "evil.example"})
    assert rebinding.status_code == 403
    assert rebinding.json()["error"]["code"] == "jc.api.host_rejected"

    origin = api.client.post(
        "/api/v1/defense/policies",
        json={},
        headers={**OPERATOR, "Origin": "https://evil.example"},
    )
    assert origin.status_code == 403
    assert origin.json()["error"]["code"] == "jc.api.origin_rejected"

    local_origin = api.client.get(
        "/api/v1/health",
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert local_origin.status_code == 200

    oversized = api.client.post(
        "/api/v1/defense/policies/evaluate",
        content=b"{}",
        headers={**OPERATOR, "Content-Length": str(9 * 1024 * 1024)},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error"]["code"] == "jc.api.payload_too_large"
