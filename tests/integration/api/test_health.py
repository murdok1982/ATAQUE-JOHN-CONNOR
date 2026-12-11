"""Health-probe and OpenAPI contract tests for JC-018.

Evidence covered:

* ``SPEC.md REQ-39`` / ``AC-32`` - the generated document is served at ``/api/v1/openapi.json`` and
  describes every JC-018 operation.
* the probe distinguishes "database reachable" from "registry usable" and reports 503 when the
  evidence store cannot answer, without turning a storage failure into an opaque 500.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from integration.api import ApiHarness, api_harness
from john_connor import __version__
from john_connor.storage.repositories import ModelsRepository, RepositoryError

pytestmark = pytest.mark.integration


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    """Default harness: loopback guard relaxed, request budget effectively unlimited."""
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def test_health_reports_a_fully_ready_store(api: ApiHarness) -> None:
    """A fresh, migrated database yields 200 and the complete health document."""
    response = api.client.get("/api/v1/health")

    assert response.status_code == 200
    payload: dict[str, Any] = response.json()
    assert payload["status"] == "ok"
    assert payload["version"] == __version__
    assert payload["database"] == "healthy"
    assert payload["models"] == 0
    assert payload["migration"] == {
        "current": api.settings.schema_version,
        "latest": api.settings.schema_version,
        "up_to_date": True,
    }
    assert response.headers["content-type"].startswith("application/json")


def test_health_returns_503_when_the_registry_cannot_answer(
    api: ApiHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typed storage failure degrades the probe to 503 instead of escalating to 500."""

    def _unavailable(
        self: ModelsRepository,
        limit: int = 50,
        offset: int = 0,
        provenance: object = None,
    ) -> tuple[list[object], int]:
        raise RepositoryError("database unavailable", {"unit": "models.list"})

    monkeypatch.setattr(ModelsRepository, "list", _unavailable)

    response = api.client.get("/api/v1/health")

    assert response.status_code == 503
    payload: dict[str, Any] = response.json()
    assert payload["status"] == "degraded"
    assert payload["models"] == 0
    assert payload["migration"]["up_to_date"] is False
    assert payload["migration"]["latest"] == api.settings.schema_version


def test_openapi_document_is_served_and_complete(api: ApiHarness) -> None:
    """The machine-readable contract is versioned at /api/v1 and lists every JC-018 route."""
    response = api.client.get("/api/v1/openapi.json")

    assert response.status_code == 200
    document: dict[str, Any] = response.json()
    assert document["info"]["version"] == __version__
    paths = document["paths"]
    for path in (
        "/api/v1/health",
        "/api/v1/config",
        "/api/v1/models",
        "/api/v1/models/ingest",
        "/api/v1/models/{model_id}",
        "/api/v1/models/{model_id}/fingerprint",
    ):
        assert path in paths, f"missing OpenAPI path {path}"
        for operation in paths[path].values():
            assert operation["responses"], f"{path} documents no responses"

    assert paths["/api/v1/models"]["get"]["responses"].keys() >= {"200", "422"}
    assert "204" in paths["/api/v1/models/{model_id}"]["delete"]["responses"]


def test_docs_are_enabled_for_the_cpu_profile(api: ApiHarness) -> None:
    """The interactive documentation page exists for the only v1 profile; redoc never does."""
    assert api.client.get("/docs").status_code == 200
    assert api.client.get("/redoc").status_code == 404


def test_docs_are_disabled_for_the_low_memory_profile(
    tmp_path: Path,
    synthetic_checkpoint: Path,
) -> None:
    """The constrained profile serves no HTML documentation, but keeps the OpenAPI contract."""
    with api_harness(
        tmp_path,
        synthetic_checkpoint,
        profile="low-memory",
    ) as constrained:
        assert constrained.client.get("/docs").status_code == 404
        assert constrained.client.get("/api/v1/openapi.json").status_code == 200
