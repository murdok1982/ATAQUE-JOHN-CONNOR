"""Unit tests for the environment manifest capture (JC-004)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from john_connor.core import platform_info
from john_connor.core.platform_info import (
    CpuInfo,
    EnvironmentManifest,
    MemoryInfo,
    PackageInfo,
    collect_environment,
    installed_packages,
    lockfile_sha256,
    manifest_digest,
    manifest_to_dict,
    parse_proc_cpuinfo,
    parse_proc_meminfo,
    python_info,
)

pytestmark = pytest.mark.unit

MODEL_NAME = "Intel(R) Core(TM) i5-8250U CPU @ 1.60GHz"


def build_cpuinfo(core_ids: tuple[int, ...] = (0, 1, 2, 3, 0, 1, 2, 3)) -> str:
    blocks: list[str] = []
    for processor, core_id in enumerate(core_ids):
        blocks.append(
            "\n".join(
                (
                    f"processor\t: {processor}",
                    "vendor_id\t: GenuineIntel",
                    "cpu family\t: 6",
                    "model\t\t: 142",
                    f"model name\t: {MODEL_NAME}",
                    "stepping\t: 10",
                    "cpu MHz\t\t: 1600.000",
                    "cache size\t: 6144 KB",
                    "physical id\t: 0",
                    "siblings\t: 8",
                    f"core id\t\t: {core_id}",
                    "cpu cores\t: 4",
                    "",
                )
            )
        )
    return "\n".join(blocks)


MEMINFO_FIXTURE = """\
MemTotal:       16316312 kB
MemFree:         1234567 kB
MemAvailable:    9712348 kB
Buffers:          123456 kB
Cached:          4567890 kB
"""


def test_parse_proc_cpuinfo_extracts_model_and_cores() -> None:
    parsed = parse_proc_cpuinfo(build_cpuinfo(), logical_cores=8)

    assert parsed.model == MODEL_NAME
    assert parsed.physical_cores == 4
    assert parsed.logical_cores == 8


def test_parse_proc_cpuinfo_defaults_logical_cores_to_os_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform_info.os, "cpu_count", lambda: 6)

    parsed = parse_proc_cpuinfo(build_cpuinfo())

    assert parsed.logical_cores == 6


def test_parse_proc_cpuinfo_falls_back_to_processor_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform_info.os, "cpu_count", lambda: None)

    parsed = parse_proc_cpuinfo(build_cpuinfo(core_ids=(0, 1)))

    assert parsed.logical_cores == 2
    assert parsed.physical_cores == 2


def test_parse_proc_cpuinfo_degrades_without_core_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform_info.os, "cpu_count", lambda: None)

    parsed = parse_proc_cpuinfo("processor\t: 0\nmodel name\t: ARMv8 Processor\n")

    assert parsed.model == "ARMv8 Processor"
    assert parsed.logical_cores == 1
    assert parsed.physical_cores == 0


def test_parse_proc_cpuinfo_empty_text_is_safe() -> None:
    parsed = parse_proc_cpuinfo("", logical_cores=0)

    assert parsed == CpuInfo(model="unknown", physical_cores=0, logical_cores=0)


def test_read_cpu_info_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform_info.sys, "platform", "win32")
    monkeypatch.setattr(platform_info.platform, "processor", lambda: "Intel64")
    monkeypatch.setattr(platform_info.os, "cpu_count", lambda: 4)

    assert platform_info.read_cpu_info() == CpuInfo(
        model="Intel64", physical_cores=0, logical_cores=4
    )


def test_parse_proc_meminfo_converts_kilobytes() -> None:
    parsed = parse_proc_meminfo(MEMINFO_FIXTURE)

    assert parsed == MemoryInfo(
        total_bytes=16316312 * 1024,
        available_bytes=9712348 * 1024,
    )


def test_parse_proc_meminfo_missing_keys_are_zero() -> None:
    assert parse_proc_meminfo("") == MemoryInfo(total_bytes=0, available_bytes=0)


def test_read_memory_info_reports_positive_total() -> None:
    parsed = platform_info.read_memory_info()

    assert parsed.total_bytes > 0
    assert parsed.available_bytes >= 0


def test_python_info_matches_running_interpreter() -> None:
    info = python_info()

    assert info.version == platform_info.platform.python_version()
    assert info.implementation
    assert info.executable


def test_lockfile_sha256_matches_hashlib(tmp_path: Path) -> None:
    payload = b"torch==2.15.0 --hash=sha256:deadbeef\n"
    (tmp_path / "requirements.lock").write_bytes(payload)

    assert lockfile_sha256(tmp_path) == hashlib.sha256(payload).hexdigest()


def test_lockfile_sha256_is_none_when_absent(tmp_path: Path) -> None:
    assert lockfile_sha256(tmp_path) is None


def test_installed_packages_contains_pytest_sorted_by_name() -> None:
    packages = installed_packages()

    names = [package.name.lower() for package in packages]
    assert "pytest" in names
    assert names == sorted(names)
    assert all(isinstance(package, PackageInfo) for package in packages)


def test_manifest_digest_is_stable_for_fixed_capture_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_at = "2026-01-01T00:00:00+00:00"
    fixed_memory = MemoryInfo(total_bytes=16 * 1024**3, available_bytes=8 * 1024**3)
    monkeypatch.setattr(platform_info, "read_memory_info", lambda: fixed_memory)

    first = collect_environment(root=tmp_path, offline_verified=True, captured_at=captured_at)
    second = collect_environment(root=tmp_path, offline_verified=True, captured_at=captured_at)

    assert first == second
    assert manifest_digest(first) == manifest_digest(second)
    assert len(manifest_digest(first)) == 64


def test_manifest_to_dict_is_json_serializable_with_required_shape(tmp_path: Path) -> None:
    manifest: EnvironmentManifest = collect_environment(
        root=tmp_path,
        offline_verified=False,
        captured_at="2026-01-01T00:00:00+00:00",
    )

    payload = manifest_to_dict(manifest)

    assert list(payload) == [
        "os_name",
        "os_version",
        "kernel",
        "machine",
        "cpu",
        "memory",
        "python",
        "uv_version",
        "lockfile_sha256",
        "packages",
        "captured_at",
        "offline_verified",
    ]
    assert set(payload["cpu"]) == {"model", "physical_cores", "logical_cores"}
    assert set(payload["memory"]) == {"total_bytes", "available_bytes"}
    assert set(payload["python"]) == {"version", "implementation", "executable"}
    assert isinstance(payload["packages"], list)
    assert json.loads(json.dumps(payload)) == payload


def test_collect_environment_uses_injected_root_for_lockfile(tmp_path: Path) -> None:
    payload = b"pinned\n"
    (tmp_path / "requirements.lock").write_bytes(payload)

    manifest = collect_environment(root=tmp_path, captured_at="2026-01-01T00:00:00+00:00")

    assert manifest.lockfile_sha256 == hashlib.sha256(payload).hexdigest()
    assert manifest.offline_verified is False
    assert manifest.captured_at == "2026-01-01T00:00:00+00:00"
