"""Offline dashboard load: shell and every static asset are served with zero sockets (JC-100)."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest
from tests.integration.api import api_harness

pytestmark = pytest.mark.offline


@pytest.mark.offline
def test_dashboard_loads_without_network(
    tmp_path: Path,
    synthetic_checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[str] = []

    def _deny(kind: str):
        def blocked(*_args: object, **_kwargs: object) -> None:
            attempts.append(kind)
            raise RuntimeError(f"outbound network attempt denied: {kind}")

        return blocked

    _original_socket = socket.socket

    class _GuardedSocket(_original_socket):  # type: ignore[misc, valid-type]
        def __init__(self, family: int = -1, type: int = -1, proto: int = -1, fileno=None):  # type: ignore[no-untyped-def]  # noqa: A002
            if family in (socket.AF_INET, socket.AF_INET6):
                attempts.append("socket.inet")
                raise RuntimeError("outbound network attempt denied: inet socket")
            super().__init__(family, type, proto, fileno)

    monkeypatch.setattr(socket, "socket", _GuardedSocket)
    monkeypatch.setattr(socket, "create_connection", _deny("socket.create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", _deny("socket.getaddrinfo"))
    monkeypatch.setattr(socket, "gethostbyname", _deny("socket.gethostbyname"))

    with api_harness(tmp_path, synthetic_checkpoint) as api:
        shell = api.client.get("/")
        assert shell.status_code == 200
        assert "ATAQUE JOHN CONNOR" in shell.text
        assert "default-src 'self'" in shell.headers["content-security-policy"]
        for path in (
            "/app.js",
            "/router.js",
            "/api.js",
            "/charts.js",
            "/views.js",
            "/styles/tokens.css",
            "/styles/base.css",
            "/styles/layout.css",
            "/styles/components.css",
            "/components/dom.js",
            "/components/badge.js",
            "/components/state.js",
            "/components/table.js",
            "/components/json-viewer.js",
        ):
            response = api.client.get(path)
            assert response.status_code == 200, path
            assert response.headers["x-content-type-options"] == "nosniff"
    assert attempts == []
