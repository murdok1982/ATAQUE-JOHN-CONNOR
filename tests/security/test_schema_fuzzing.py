"""Schema fuzzing: hostile/unknown fields never produce 500 (JC-081, AC-32)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.integration.api import api_harness, role_headers

pytestmark = pytest.mark.security

OPERATOR = role_headers("operator")
RESEARCHER = role_headers("researcher")


@pytest.mark.security
@pytest.mark.parametrize(
    ("path", "headers"),
    [
        ("/api/v1/models/ingest", OPERATOR),
        ("/api/v1/defense/policies", OPERATOR),
        ("/api/v1/experiments", RESEARCHER),
        ("/api/v1/forensics/verify", role_headers("auditor")),
        ("/api/v1/decoding/decode", RESEARCHER),
    ],
)
def test_unknown_and_hostile_fields_are_422_not_500(
    tmp_path: Path,
    synthetic_checkpoint: Path,
    path: str,
    headers: dict[str, str],
) -> None:
    body = {
        "extra": True,
        "path": "../../etc/passwd",
        "slug": "EXP-S9-999",
        "bundle_id": "../../etc/passwd",
        "representation_id": "not-a-uuid",
        "__proto__": {"polluted": True},
    }
    with api_harness(tmp_path, synthetic_checkpoint) as api:
        response = api.client.post(path, json=body, headers=headers)
    assert response.status_code == 422, (path, response.status_code, response.text)
    payload = response.json()
    assert set(payload) == {"error"}
    assert payload["error"]["code"] == "jc.validation.failed"
    assert isinstance(payload["error"]["details"]["errors"], list)


@pytest.mark.security
@pytest.mark.parametrize("raw", [b"not-json", b"[]", b"null", b'{"a": NaN}', b"\xff\xfe"])
def test_malformed_json_bodies_are_422(
    tmp_path: Path,
    synthetic_checkpoint: Path,
    raw: bytes,
) -> None:
    with api_harness(tmp_path, synthetic_checkpoint) as api:
        response = api.client.post(
            "/api/v1/defense/policies/evaluate",
            content=raw,
            headers={**OPERATOR, "Content-Type": "application/json"},
        )
    assert response.status_code == 422, (raw, response.status_code, response.text)
    body = response.json()
    assert body["error"]["code"] in {"jc.validation.failed"}
    assert json.dumps(body)  # JSON serialisable envelope
