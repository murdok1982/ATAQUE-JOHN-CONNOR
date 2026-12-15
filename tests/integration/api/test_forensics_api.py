"""Forensics API tests: export, inspect and offline verification by bundle id (JC-080)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from integration.api import ApiHarness, api_harness, role_headers

pytestmark = [pytest.mark.integration, pytest.mark.api]

AUDITOR = role_headers("auditor")
OPERATOR = role_headers("operator")


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def test_export_inspect_and_verify_bundle(api: ApiHarness) -> None:
    # Produce at least one audit entry via an operator mutation.
    api.client.patch(
        "/api/v1/defense/trust/sender_model",
        json={"status": "trusted", "score": 0.9},
        headers=OPERATOR,
    )
    exported = api.client.post("/api/v1/forensics/export", json={}, headers=OPERATOR)
    assert exported.status_code == 202, exported.text
    body = exported.json()
    bundle_id = body["bundle_id"]
    assert len(body["manifest_hash"]) == 64
    assert body["audit_count"] >= 1

    metadata = api.client.get(f"/api/v1/forensics/bundles/{bundle_id}", headers=AUDITOR)
    assert metadata.status_code == 200, metadata.text
    assert metadata.json()["manifest_hash"] == body["manifest_hash"]

    verified = api.client.post(
        "/api/v1/forensics/verify",
        json={"bundle_id": bundle_id},
        headers=AUDITOR,
    )
    assert verified.status_code == 200, verified.text
    assert verified.json()["valid"] is True
    assert verified.json()["reason"] == "OK"


def test_tampered_bundle_fails_verification(api: ApiHarness) -> None:
    exported = api.client.post("/api/v1/forensics/export", json={}, headers=OPERATOR)
    assert exported.status_code == 202
    bundle_id = exported.json()["bundle_id"]
    payload_path = api.container.settings.data_dir / "bundles" / bundle_id / "payload.json"
    payload_path.write_text(payload_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    verified = api.client.post(
        "/api/v1/forensics/verify",
        json={"bundle_id": bundle_id},
        headers=AUDITOR,
    )
    assert verified.status_code == 200
    assert verified.json()["valid"] is False
    assert verified.json()["reason"] == "PAYLOAD_HASH_MISMATCH"


def test_unknown_bundle_is_404_and_bad_id_is_422(api: ApiHarness) -> None:
    unknown = "00000000-0000-7000-8000-0000000000aa"
    assert (
        api.client.get(f"/api/v1/forensics/bundles/{unknown}", headers=AUDITOR).status_code == 404
    )
    bad = api.client.post(
        "/api/v1/forensics/verify",
        json={"bundle_id": "../../etc/passwd"},
        headers=AUDITOR,
    )
    assert bad.status_code == 422
