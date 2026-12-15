"""Report endpoint tests (JC-080)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from integration.api import ApiHarness, api_harness, role_headers

pytestmark = [pytest.mark.integration, pytest.mark.api]

AUDITOR = role_headers("auditor")


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def test_unknown_report_and_manifest_are_404(api: ApiHarness) -> None:
    run_id = "00000000-0000-7000-8000-0000000000aa"
    report = api.client.get(f"/api/v1/reports/{run_id}", headers=AUDITOR)
    assert report.status_code == 404
    manifest = api.client.get(f"/api/v1/reports/{run_id}/manifest", headers=AUDITOR)
    assert manifest.status_code == 404


def test_malformed_run_id_is_422(api: ApiHarness) -> None:
    response = api.client.get("/api/v1/reports/../../etc/passwd", headers=AUDITOR)
    assert response.status_code in {404, 422}
    response = api.client.get("/api/v1/reports/not-a-uuid", headers=AUDITOR)
    assert response.status_code == 422
