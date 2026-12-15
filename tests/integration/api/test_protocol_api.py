"""Protocol monitor endpoint tests (JC-080)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from integration.api import ApiHarness, api_harness, role_headers
from john_connor.provenance.keys import KeyManager

pytestmark = [pytest.mark.integration, pytest.mark.api]

AUDITOR = role_headers("auditor")


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def test_protocol_list_is_empty_and_paginated(api: ApiHarness) -> None:
    response = api.client.get("/api/v1/protocol/messages", headers=AUDITOR)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["data"] == []
    assert body["meta"]["total"] == 0


def test_protocol_unknown_message_is_404(api: ApiHarness) -> None:
    identifier = "00000000-0000-7000-8000-0000000000aa"
    response = api.client.get(f"/api/v1/protocol/messages/{identifier}", headers=AUDITOR)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "jc.resource.not_found"


def test_protocol_submit_requires_operator_and_valid_body(api: ApiHarness) -> None:
    forbidden = api.client.post(
        "/api/v1/protocol/messages",
        json={"envelope": {}, "payload_b64": "AA=="},
        headers=AUDITOR,
    )
    assert forbidden.status_code == 403
    KeyManager(api.settings.resolved_key_dir, api.container.clock).init("protocol-test")
    invalid = api.client.post(
        "/api/v1/protocol/messages",
        json={"envelope": {}, "payload_b64": "AA==", "extra": 1},
        headers=role_headers("operator"),
    )
    assert invalid.status_code == 422
    errors = invalid.json()["error"]["details"]["errors"]
    assert any("extra" in entry["loc"] for entry in errors)
