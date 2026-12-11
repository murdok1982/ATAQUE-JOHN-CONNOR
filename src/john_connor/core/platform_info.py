"""Environment manifest capture for reproducibility evidence (NFR-05).

This module is deliberately dependency-free: it imports only the standard library, never
``torch``/``transformers``, and performs no network access. That keeps ``jc env`` fast enough
to run before any model is loaded and safe to execute under the offline guard.

A manifest is a frozen value object. Collection reads host facts (``/proc``, ``platform``,
``sys``), the pinned lockfile digest and the installed package inventory, and can be turned
into a canonical dictionary plus a SHA-256 digest for evidence bundles.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil

# Bandit B404: subprocess is required to read `uv --version`; the call is a fixed argv list.
import subprocess  # nosec B404
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

__all__ = [
    "CpuInfo",
    "EnvironmentManifest",
    "MemoryInfo",
    "PackageInfo",
    "PythonInfo",
    "collect_environment",
    "default_project_root",
    "installed_packages",
    "lockfile_sha256",
    "manifest_digest",
    "manifest_to_dict",
    "parse_proc_cpuinfo",
    "parse_proc_meminfo",
    "python_info",
    "read_cpu_info",
    "read_memory_info",
    "utc_now_iso8601",
    "uv_version",
]

UNKNOWN = "unknown"
LOCKFILE_NAME = "requirements.lock"
STREAM_CHUNK_BYTES = 1024 * 1024
UV_VERSION_TIMEOUT_SECONDS = 2.0
UV_VERSION_MIN_TOKENS = 2
CPUINFO_PATH = Path("/proc/cpuinfo")
MEMINFO_PATH = Path("/proc/meminfo")


@dataclass(frozen=True, slots=True)
class CpuInfo:
    """CPU identity; a zero core count means the host did not expose the information."""

    model: str
    physical_cores: int
    logical_cores: int


@dataclass(frozen=True, slots=True)
class MemoryInfo:
    """Memory in bytes; ``available_bytes`` is zero when the kernel does not report it."""

    total_bytes: int
    available_bytes: int


@dataclass(frozen=True, slots=True)
class PythonInfo:
    """Interpreter identity used for the run."""

    version: str
    implementation: str
    executable: str


@dataclass(frozen=True, slots=True)
class PackageInfo:
    """A single installed distribution."""

    name: str
    version: str


@dataclass(frozen=True, slots=True)
class EnvironmentManifest:
    """Immutable, deterministic description of the host and the installed environment."""

    os_name: str
    os_version: str
    kernel: str
    machine: str
    cpu: CpuInfo
    memory: MemoryInfo
    python: PythonInfo
    uv_version: str | None
    lockfile_sha256: str | None
    packages: tuple[PackageInfo, ...]
    captured_at: str
    offline_verified: bool


def parse_proc_cpuinfo(text: str, logical_cores: int | None = None) -> CpuInfo:
    """Parse ``/proc/cpuinfo`` content.

    ``model name`` supplies the model string, ``(physical id, core id)`` pairs supply the
    physical core count (falling back to the ``cpu cores`` field), and logical cores default to
    ``os.cpu_count()`` before falling back to the number of ``processor`` entries. Missing fields
    degrade to ``unknown`` and zero instead of raising.
    """
    model = ""
    physical_pairs: set[tuple[str, str]] = set()
    declared_cores: list[int] = []
    processor_entries = 0
    physical_id = ""
    core_id = ""

    for raw_line in text.splitlines():
        key, separator, raw_value = raw_line.partition(":")
        if not separator:
            continue
        field = key.strip()
        value = raw_value.strip()
        if field == "processor":
            processor_entries += 1
            physical_id = ""
            core_id = ""
        elif field == "model name" and not model:
            model = value
        elif field == "physical id":
            physical_id = value
        elif field == "core id":
            core_id = value
            physical_pairs.add((physical_id, core_id))
        elif field == "cpu cores" and value.isdigit():
            declared_cores.append(int(value))

    if logical_cores is None:
        detected = os.cpu_count()
        logical = detected if detected else max(processor_entries, 1)
    else:
        logical = logical_cores

    if physical_pairs:
        physical = len(physical_pairs)
    elif declared_cores:
        physical = max(declared_cores)
    else:
        physical = 0

    return CpuInfo(
        model=model or UNKNOWN,
        physical_cores=max(physical, 0),
        logical_cores=max(logical, 0),
    )


def read_cpu_info() -> CpuInfo:
    """Read CPU facts without ever raising on unsupported hosts."""
    if sys.platform.startswith("linux"):
        try:
            text = CPUINFO_PATH.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        if text:
            return parse_proc_cpuinfo(text)

    model = platform.processor().strip() or platform.machine().strip() or UNKNOWN
    return CpuInfo(
        model=model,
        physical_cores=0,
        logical_cores=max(os.cpu_count() or 0, 0),
    )


def parse_proc_meminfo(text: str) -> MemoryInfo:
    """Parse ``/proc/meminfo`` content, honouring the ``kB`` unit; missing keys map to zero."""
    values: dict[str, int] = {}
    for raw_line in text.splitlines():
        key, separator, raw_value = raw_line.partition(":")
        if not separator:
            continue
        parts = raw_value.split()
        if not parts or not parts[0].isdigit():
            continue
        multiplier = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
        values[key.strip()] = int(parts[0]) * multiplier

    return MemoryInfo(
        total_bytes=values.get("MemTotal", 0),
        available_bytes=values.get("MemAvailable", 0),
    )


def read_memory_info() -> MemoryInfo:
    """Read memory facts, falling back to ``sysconf`` and finally to zeros."""
    if sys.platform.startswith("linux"):
        try:
            text = MEMINFO_PATH.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        if text:
            return parse_proc_meminfo(text)

    total_bytes = 0
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        physical_pages = int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        total_bytes = 0
    else:
        total_bytes = max(page_size * physical_pages, 0)
    return MemoryInfo(total_bytes=total_bytes, available_bytes=0)


def python_info() -> PythonInfo:
    """Describe the interpreter currently executing this code."""
    return PythonInfo(
        version=platform.python_version(),
        implementation=platform.python_implementation(),
        executable=sys.executable,
    )


def uv_version() -> str | None:
    """Return the ``uv`` version, or ``None`` when ``uv`` is absent or unresponsive.

    The call is a fixed argv list built from an absolute path, never a shell, and is bounded to
    two seconds so environment capture cannot hang.
    """
    executable = shutil.which("uv")
    if executable is None:
        return None
    completed: subprocess.CompletedProcess[str] | None = None
    try:
        # Ruff S603 / Bandit B603: fixed argv built from an absolute path; shell is never used.
        completed = subprocess.run(  # noqa: S603  # nosec B603
            [executable, "--version"],
            capture_output=True,
            text=True,
            timeout=UV_VERSION_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        completed = None
    if completed is None or completed.returncode != 0:
        return None
    return _parse_uv_version(completed.stdout)


def _parse_uv_version(stdout: str) -> str | None:
    """Extract ``X.Y.Z`` from ``uv --version`` output (``uv 0.13.9 (target)``)."""
    lines = stdout.strip().splitlines()
    if not lines:
        return None
    first_line = lines[0].strip()
    if not first_line:
        return None
    parts = first_line.split()
    if len(parts) >= UV_VERSION_MIN_TOKENS and parts[0] == "uv":
        return parts[1]
    return first_line


def lockfile_sha256(root: Path) -> str | None:
    """Stream-hash ``requirements.lock`` under ``root``; ``None`` when it is not readable."""
    lockfile = root / LOCKFILE_NAME
    digest = hashlib.sha256()
    try:
        with lockfile.open("rb") as handle:
            for chunk in iter(lambda: handle.read(STREAM_CHUNK_BYTES), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def installed_packages() -> tuple[PackageInfo, ...]:
    """Return every installed distribution, sorted by case-insensitive name then version.

    Nothing is filtered out: the import inventory includes the project itself and transitive
    dependencies, which is what makes the manifest a complete reproduction record.
    """
    unique: dict[tuple[str, str], PackageInfo] = {}
    for distribution in metadata.distributions():
        name = distribution.metadata["Name"]
        version_value = distribution.version
        if not name or not version_value:
            continue
        key = (name.lower(), version_value)
        unique.setdefault(key, PackageInfo(name=name, version=version_value))
    return tuple(
        sorted(unique.values(), key=lambda package: (package.name.lower(), package.version))
    )


def default_project_root() -> Path:
    """Repository root derived from this module's location (``src/john_connor/core``)."""
    return Path(__file__).resolve().parents[3]


def utc_now_iso8601() -> str:
    """Current UTC timestamp in ISO-8601, second precision, timezone-aware."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _os_identity() -> tuple[str, str, str, str]:
    """Return ``(os_name, os_version, kernel, machine)`` without raising on odd hosts."""
    try:
        release = platform.freedesktop_os_release()
    except OSError:
        release = {}

    os_name = release.get("NAME", "").strip() or platform.system().strip() or UNKNOWN
    os_version = (
        release.get("VERSION", "").strip()
        or release.get("VERSION_ID", "").strip()
        or platform.version().strip()
        or UNKNOWN
    )
    kernel = platform.release().strip() or UNKNOWN
    machine = platform.machine().strip() or UNKNOWN
    return os_name, os_version, kernel, machine


def collect_environment(
    root: Path | None = None,
    offline_verified: bool = False,
    *,
    captured_at: str | None = None,
) -> EnvironmentManifest:
    """Capture the full environment manifest in a deterministic field order.

    ``captured_at`` is injectable so reproducibility tests can produce byte-identical manifests.
    """
    project_root = root if root is not None else default_project_root()
    os_name, os_version, kernel, machine = _os_identity()
    return EnvironmentManifest(
        os_name=os_name,
        os_version=os_version,
        kernel=kernel,
        machine=machine,
        cpu=read_cpu_info(),
        memory=read_memory_info(),
        python=python_info(),
        uv_version=uv_version(),
        lockfile_sha256=lockfile_sha256(project_root),
        packages=installed_packages(),
        captured_at=captured_at if captured_at is not None else utc_now_iso8601(),
        offline_verified=offline_verified,
    )


def manifest_to_dict(manifest: EnvironmentManifest) -> dict[str, Any]:
    """Convert a manifest into a JSON-serializable dictionary with stable key order."""
    return {
        "os_name": manifest.os_name,
        "os_version": manifest.os_version,
        "kernel": manifest.kernel,
        "machine": manifest.machine,
        "cpu": {
            "model": manifest.cpu.model,
            "physical_cores": manifest.cpu.physical_cores,
            "logical_cores": manifest.cpu.logical_cores,
        },
        "memory": {
            "total_bytes": manifest.memory.total_bytes,
            "available_bytes": manifest.memory.available_bytes,
        },
        "python": {
            "version": manifest.python.version,
            "implementation": manifest.python.implementation,
            "executable": manifest.python.executable,
        },
        "uv_version": manifest.uv_version,
        "lockfile_sha256": manifest.lockfile_sha256,
        "packages": [
            {"name": package.name, "version": package.version} for package in manifest.packages
        ],
        "captured_at": manifest.captured_at,
        "offline_verified": manifest.offline_verified,
    }


def manifest_digest(manifest: EnvironmentManifest) -> str:
    """SHA-256 over the canonical JSON representation of the manifest."""
    payload = json.dumps(manifest_to_dict(manifest), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
