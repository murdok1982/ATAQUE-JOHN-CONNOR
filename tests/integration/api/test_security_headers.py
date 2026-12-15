"""Edge-hardening tests: security headers, loopback guard, rate limit and the error envelope.

Evidence covered:

* ``SPEC.md REQ-41`` / ``AC-33`` (partial) - every response, including framework 4xx and an internal
  5xx, carries the hardened header set; CORS is absent; the limiter answers 429 with a numeric
  ``Retry-After``.
* ``SPEC.md REQ-42`` / ``AC-34`` - an internal failure returns exactly the error envelope with a
  server-generated ``request_id`` and no traceback, path, interpreter or exception text.
* ``GET /api/v1/config`` is redacted: it carries paths and bounds, never key material.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from integration.api import ApiHarness, api_harness, role_headers
from john_connor.storage.db import Database

pytestmark = pytest.mark.integration

EXPECTED_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
    "require-trusted-types-for 'script'"
)
EXPECTED_PERMISSIONS = "camera=(), microphone=(), geolocation=()"
FORBIDDEN_SECRET_MARKERS = (
    "-----begin",
    "private_key",
    "api_key",
    "password",
    "secret",
    "token",
)


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    """Default harness: loopback guard relaxed for the synthetic test client."""
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def _assert_security_headers(response: Any) -> None:
    """Assert the complete header contract on one response."""
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["content-security-policy"] == EXPECTED_CSP
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["permissions-policy"] == EXPECTED_PERMISSIONS
    assert response.headers["x-request-id"]
    assert "access-control-allow-origin" not in response.headers


def test_security_headers_on_success_and_framework_errors(api: ApiHarness) -> None:
    """A 200, a 404 and a role rejection all carry the same hardened header set."""
    for response in (
        api.client.get("/api/v1/health"),
        api.client.get("/api/v1/does-not-exist"),
        api.client.get("/api/v1/models", headers=role_headers("wizard")),
    ):
        _assert_security_headers(response)

    assert api.client.get("/api/v1/health").status_code == 200
    assert api.client.get("/api/v1/does-not-exist").status_code == 404


def test_loopback_guard_blocks_a_remote_peer(
    tmp_path: Path,
    synthetic_checkpoint: Path,
) -> None:
    """Without the explicit opt-in, a non-loopback peer is refused with 403 jc.api.non_loopback."""
    remote = ("203.0.113.5", 12_345)
    with api_harness(
        tmp_path,
        synthetic_checkpoint,
        client_address=remote,
        allow_non_loopback=False,
    ) as blocked:
        response = blocked.client.get("/api/v1/health")

    assert response.status_code == 403
    error = response.json()["error"]
    assert error["code"] == "jc.api.non_loopback"
    assert error["request_id"]


def test_loopback_guard_can_be_relaxed_explicitly(
    tmp_path: Path,
    synthetic_checkpoint: Path,
) -> None:
    """The explicit opt-in admits a non-loopback peer; nothing else about the stack changes."""
    remote = ("203.0.113.5", 12_345)
    with api_harness(
        tmp_path,
        synthetic_checkpoint,
        client_address=remote,
        allow_non_loopback=True,
    ) as allowed:
        response = allowed.client.get("/api/v1/health")

    assert response.status_code == 200


def test_rate_limiter_answers_429_with_retry_after(
    tmp_path: Path,
    synthetic_checkpoint: Path,
) -> None:
    """A burst above the configured budget yields 429 and a numeric Retry-After."""
    with api_harness(
        tmp_path,
        synthetic_checkpoint,
        rate_limit_per_minute=2,
    ) as limited:
        first = limited.client.get("/api/v1/health")
        second = limited.client.get("/api/v1/health")
        third = limited.client.get("/api/v1/health")

    assert (first.status_code, second.status_code) == (200, 200)
    assert third.status_code == 429
    assert third.headers["retry-after"] == "60"
    error = third.json()["error"]
    assert error["code"] == "jc.api.rate_limited"
    assert error["request_id"]
    _assert_security_headers(third)


def test_internal_error_returns_only_the_envelope(
    tmp_path: Path,
    synthetic_checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unhandled exception leaks nothing: no traceback, path, interpreter or message."""
    secret = "/home/researcher/private/jc.db exploded"

    def _explode(self: Database) -> bool:
        raise RuntimeError(secret)

    monkeypatch.setattr(Database, "is_healthy", _explode)

    with api_harness(
        tmp_path,
        synthetic_checkpoint,
        raise_server_exceptions=False,
    ) as broken:
        response = broken.client.get("/api/v1/health")

    assert response.status_code == 500
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"code", "message", "request_id"}
    assert error["code"] == "jc.internal"
    assert error["message"] == "internal error"
    assert error["request_id"]
    assert error["request_id"] == response.headers["x-request-id"]

    raw = response.text
    lowered = raw.lower()
    for forbidden in ("traceback", "/home/", "runtimeerror", "python", "exploded"):
        assert forbidden not in lowered
    _assert_security_headers(response)


def test_config_redacts_settings_and_reports_limits(api: ApiHarness) -> None:
    """``/config`` exposes paths and bounds but no key, token or credential field."""
    response = api.client.get("/api/v1/config")

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["schema_version"] == api.settings.schema_version

    settings: dict[str, Any] = body["settings"]
    limits: dict[str, Any] = body["limits"]
    assert settings["profile"] == "cpu"
    assert settings["offline_mode"] is True
    assert settings["api_host"] == "127.0.0.1"
    assert settings["database_url"].startswith("sqlite:///")
    assert settings["rate_limit_per_minute"] == api.settings.rate_limit_per_minute

    assert limits["rate_limit_per_minute"] == api.settings.rate_limit_per_minute
    assert limits["max_artifact_bytes"] == api.settings.max_artifact_bytes
    assert limits["max_tensors"] >= 1
    assert limits["max_rank"] >= 1
    assert limits["allowed_dtypes"]

    for container in (settings, limits):
        for key in container:
            lowered = key.lower()
            assert not any(marker in lowered for marker in FORBIDDEN_SECRET_MARKERS), key
    raw = response.text.lower()
    assert "-----begin" not in raw
    assert "api_key" not in raw
    assert "password" not in raw
