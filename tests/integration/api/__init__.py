"""Shared harness for the local API integration tests (JC-018).

The harness builds the real stack - validated settings, a migrated file-backed SQLite database, the
real registry and a real content-addressed artifact store - and injects that container into
``create_app`` so no test reads the process environment or the researcher's model directory. The
deterministic ``synthetic_checkpoint`` fixture is copied into a temporary model root, because the
registry binds every ingest path to the configured root at construction time.

Nothing here is a mock: every request exercises the production middleware stack, exception handlers
and routes.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from john_connor.api.app import create_app
from john_connor.bootstrap import ServiceContainer, build_container
from john_connor.config.settings import JCSettings

#: Directory name the checkpoint is copied under inside the temporary model root.
CHECKPOINT_NAME = "synthetic_moe"

#: Request budget high enough that ordinary tests never trip the limiter.
DEFAULT_RATE_LIMIT = 6_000

#: Peer address the default TestClient presents.
DEFAULT_CLIENT = ("testclient", 50_000)


@dataclass(frozen=True, slots=True)
class ApiHarness:
    """Live application, its injected container and the paths the test may need."""

    client: TestClient
    container: ServiceContainer
    settings: JCSettings
    model_root: Path

    @property
    def checkpoint(self) -> Path:
        """Path of the copied synthetic checkpoint inside the temporary model root."""
        return self.model_root / CHECKPOINT_NAME

    def ingest(
        self,
        path: Path | str | None = None,
        *,
        name: str | None = None,
        role: str = "operator",
        notes: str | None = None,
    ) -> httpx.Response:
        """POST one ingest request with the requested capability label."""
        payload: dict[str, Any] = {"path": str(self.checkpoint if path is None else path)}
        if name is not None:
            payload["name"] = name
        if notes is not None:
            payload["notes"] = notes
        return self.client.post(
            "/api/v1/models/ingest",
            json=payload,
            headers=role_headers(role),
        )


def role_headers(role: str) -> dict[str, str]:
    """Return the capability header for ``role``."""
    return {"X-JC-Role": role}


def build_test_settings(tmp_path: Path, model_root: Path, **overrides: Any) -> JCSettings:
    """Build deterministic, isolated settings from explicit values only."""
    values: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "artifact_dir": tmp_path / "artifacts",
        "key_dir": tmp_path / "keys",
        "model_root": model_root,
        "allow_non_loopback": True,
        "rate_limit_per_minute": DEFAULT_RATE_LIMIT,
    }
    values.update(overrides)
    return JCSettings.load(**values)


@contextmanager
def api_harness(
    tmp_path: Path,
    synthetic_checkpoint: Path,
    *,
    client_address: tuple[str, int] = DEFAULT_CLIENT,
    raise_server_exceptions: bool = True,
    **settings_overrides: Any,
) -> Iterator[ApiHarness]:
    """Start the application against a temporary container and stop it on exit."""
    model_root = tmp_path / "model_root"
    model_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(synthetic_checkpoint, model_root / CHECKPOINT_NAME)

    settings = build_test_settings(tmp_path, model_root, **settings_overrides)
    container = build_container(settings)
    app = create_app(settings=settings, container=container)
    with TestClient(
        app,
        client=client_address,
        raise_server_exceptions=raise_server_exceptions,
    ) as client:
        yield ApiHarness(
            client=client,
            container=container,
            settings=settings,
            model_root=model_root,
        )


def copy_checkpoint_variant(
    source: Path,
    destination: Path,
    *,
    flip_weights_byte: bool = False,
) -> Path:
    """Copy the synthetic checkpoint, optionally changing only its content digest."""
    shutil.copytree(source, destination)
    if flip_weights_byte:
        flip_last_byte(destination / "model.safetensors")
    return destination


def flip_last_byte(weights_file: Path) -> None:
    """Flip the final byte of a safetensors file, changing its digest but not its header."""
    with weights_file.open("r+b") as handle:
        handle.seek(-1, os.SEEK_END)
        original = handle.read(1)
        handle.seek(-1, os.SEEK_END)
        handle.write(bytes([original[0] ^ 0xFF]))
