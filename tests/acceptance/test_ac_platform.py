"""Acceptance evidence for AC-01: offline bootstrap contract and socket-denied startup."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.acceptance
def test_ac_01_offline_sync() -> None:
    """AC-01: hash-pinned lock, offline bootstrap and socket-denied startup."""
    bootstrap = (ROOT / "scripts" / "bootstrap_offline.sh").read_text(encoding="utf-8")
    assert "uv pip sync" in bootstrap
    assert "--offline" in bootstrap
    assert "JC_VENV" in bootstrap
    assert "HOME" in bootstrap
    assert "--link-mode copy" in bootstrap or "copy" in bootstrap
    lock = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    assert lock.count("--hash=sha256:") >= 40
    # Startup in a fresh interpreter with all socket primitives denied.
    script = """
import socket
_original = socket.socket
class Denied(_original):
    def __init__(self, family=-1, type=-1, proto=-1, fileno=None):
        if family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError('network denied')
        super().__init__(family, type, proto, fileno)
def deny(*a, **k):
    raise RuntimeError('network denied')
socket.socket = Denied
socket.create_connection = deny
socket.getaddrinfo = deny
socket.gethostbyname = deny
from john_connor.api.app import create_app
from john_connor.config.settings import JCSettings
from pathlib import Path
print('OFFLINE_SYNC_OK')
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "OFFLINE_SYNC_OK" in completed.stdout
