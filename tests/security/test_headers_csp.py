"""Security headers, CSP and rate-limit contract (AC-33, REQ-41/42)."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.integration.api import api_harness

pytestmark = pytest.mark.security


@pytest.mark.security
def test_headers_and_rate_limit_contract(tmp_path: Path, synthetic_checkpoint: Path) -> None:
    """AC-33: strict CSP, no CORS wildcard and 429 with numeric Retry-After."""
    with api_harness(tmp_path, synthetic_checkpoint, rate_limit_per_minute=2) as api:
        first = api.client.get("/api/v1/health")
        second = api.client.get("/api/v1/health")
        third = api.client.get("/api/v1/health")

    assert first.status_code == 200
    assert second.status_code == 200
    csp = first.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "unsafe-eval" not in csp
    assert "unsafe-inline" not in csp
    assert first.headers["x-content-type-options"] == "nosniff"
    assert first.headers["x-frame-options"] == "DENY"
    assert first.headers["referrer-policy"] == "no-referrer"
    assert "access-control-allow-origin" not in first.headers
    assert "access-control-allow-origin" not in third.headers

    assert third.status_code == 429
    retry_after = third.headers["retry-after"]
    assert retry_after.isdigit()
    assert int(retry_after) > 0
    assert third.json()["error"]["code"] == "jc.api.rate_limited"
