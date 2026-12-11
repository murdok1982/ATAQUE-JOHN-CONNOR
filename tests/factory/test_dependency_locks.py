"""Offline reproducibility contracts for the dependency locks.

The platform must be installable with zero network access. These tests assert that the committed
lockfiles are hash-pinned, complete, and consistent with the declared project dependencies.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _requirements(name: str) -> dict[str, str]:
    path = ROOT / name
    assert path.is_file(), f"missing lockfile: {name}"
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", line)
        if match:
            entries[match.group(1).lower()] = match.group(2)
    return entries


@pytest.mark.unit
def test_runtime_lock_is_hash_pinned() -> None:
    text = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    packages = _requirements("requirements.lock")
    assert len(packages) >= 40, f"runtime lock resolved only {len(packages)} packages"
    assert text.count("--hash=sha256:") >= len(packages), "every package must carry a sha256 hash"


@pytest.mark.unit
def test_dev_lock_contains_toolchain() -> None:
    packages = _requirements("requirements-dev.lock")
    for required in ("pytest", "hypothesis", "mypy", "ruff", "bandit", "pip-audit", "hatchling"):
        assert required in packages, f"dev lock missing {required}"


@pytest.mark.unit
def test_lock_versions_match_pyproject_pins() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    runtime = _requirements("requirements.lock")
    dev = _requirements("requirements-dev.lock")

    def split(pins: list[str]) -> dict[str, str]:
        parsed: dict[str, str] = {}
        for pin in pins:
            name, version = pin.split("==", 1)
            parsed[name.lower()] = version
        return parsed

    for name, version in split(data["project"]["dependencies"]).items():
        assert runtime.get(name) == version, (
            f"runtime lock drift for {name}: pyproject={version} lock={runtime.get(name)}"
        )
    for name, version in split(data["dependency-groups"]["dev"]).items():
        assert dev.get(name) == version, (
            f"dev lock drift for {name}: pyproject={version} lock={dev.get(name)}"
        )


@pytest.mark.unit
def test_torch_and_transformers_are_pinned_exactly() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for dependency in ('"torch==2.15.0"', '"transformers==5.25.0"', '"numpy==2.5.5"'):
        assert dependency in pyproject, f"critical runtime dependency not pinned: {dependency}"


@pytest.mark.unit
def test_no_forbidden_dependency_in_lockfiles() -> None:
    forbidden = ("scikit-learn", "matplotlib", "plotly", "umap-learn", "pandas")
    for lock in ("requirements.lock", "requirements-dev.lock"):
        packages = _requirements(lock)
        present = sorted(set(packages) & set(forbidden))
        assert not present, f"{lock} pulled forbidden offline-unavailable packages: {present}"
