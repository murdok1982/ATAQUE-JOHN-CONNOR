"""Config and system endpoint tests (JC-080)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from integration.api import ApiHarness, api_harness

pytestmark = [pytest.mark.integration, pytest.mark.api]


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def test_system_reports_runtime_without_paths_or_secrets(api: ApiHarness) -> None:
    response = api.client.get("/api/v1/system")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["offline_mode"] is True
    assert body["profile"] == "cpu"
    assert body["database"] == "healthy"
    assert body["models_registered"] == 0
    raw = response.text.lower()
    assert "/tmp/" not in raw
    assert "secret" not in raw
    assert "private" not in raw


def test_config_is_redacted_and_readable_by_auditor(api: ApiHarness) -> None:
    response = api.client.get("/api/v1/config")
    assert response.status_code == 200
    body = response.json()
    assert body["settings"]["offline_mode"] is True
    assert body["limits"]["max_tensor_bytes"] > 0
    assert "api_key" not in response.text.lower()
