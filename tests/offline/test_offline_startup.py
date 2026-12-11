"""Offline contract: importing the platform must never open a network connection.

The test hard-denies every socket constructor and DNS resolution for the duration of a fresh
interpreter, then imports the package and asserts that startup succeeded. It is intentionally
executed in a subprocess so that already-open sockets from the pytest process cannot mask a
regression.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_GUARDED_BOOTSTRAP = textwrap.dedent(
    """
    import ipaddress
    import socket
    import sys

    attempts = []

    class _Denied(RuntimeError):
        pass

    def _deny(kind):
        def _blocked(*args, **kwargs):
            attempts.append((kind, args[:2]))
            raise _Denied(f"network access denied by offline contract: {kind}")

        return _blocked

    socket.socket = _deny("socket.socket")
    socket.create_connection = _deny("socket.create_connection")
    socket.getaddrinfo = _deny("socket.getaddrinfo")
    socket.gethostbyname = _deny("socket.gethostbyname")

    import john_connor

    assert john_connor.PROJECT_CODENAME == "BEYOND THE PROMPT"
    assert john_connor.__version__
    assert not attempts, f"unexpected network attempts during import: {attempts}"
    print("OFFLINE_STARTUP_OK")
    """
)


@pytest.mark.offline
def test_package_import_performs_no_network_io() -> None:
    completed = subprocess.run(
        [sys.executable, "-c", _GUARDED_BOOTSTRAP],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "OFFLINE_STARTUP_OK" in completed.stdout


@pytest.mark.offline
def test_library_code_has_no_network_clients() -> None:
    forbidden = ("import requests", "import httpx", "urllib.request", "http.client", "aiohttp")
    violations: list[str] = []
    for path in (ROOT / "src" / "john_connor").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in source:
                violations.append(f"{path.relative_to(ROOT)}: {token}")
    assert not violations, f"network client usage in library code: {violations}"


@pytest.mark.offline
def test_no_remote_download_helpers_enabled() -> None:
    banned_calls = {"snapshot_download", "hf_hub_download", "load_dataset"}
    violations: list[str] = []
    for path in (ROOT / "src" / "john_connor").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if name in banned_calls:
                violations.append(f"{path.relative_to(ROOT)}: {name}()")
            if name == "from_pretrained":
                keywords = {kw.arg: kw.value for kw in node.keywords}
                local_only = keywords.get("local_files_only")
                if not (isinstance(local_only, ast.Constant) and local_only.value is True):
                    violations.append(
                        f"{path.relative_to(ROOT)}: from_pretrained() without local_files_only=True"
                    )
    assert not violations, f"remote download helpers in library code: {violations}"
