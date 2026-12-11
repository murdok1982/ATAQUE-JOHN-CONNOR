"""Unit tests for the ``jc env`` CLI surface (JC-004)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from john_connor.cli.main import run

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
VERIFY_ENV = ROOT / "scripts" / "verify_env.py"

REQUIRED_KEYS = {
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
}


def test_env_json_returns_zero_and_emits_parseable_manifest(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = run(["env", "--json"])

    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    assert REQUIRED_KEYS.issubset(payload)
    assert payload["python"]["version"].startswith("3.12")
    package_names = {package["name"].lower() for package in payload["packages"]}
    assert "pytest" in package_names


def test_env_human_output_is_not_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = run(["env"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "environment manifest" in captured.out
    assert "Manifest sha256" in captured.out
    with pytest.raises(json.JSONDecodeError):
        json.loads(captured.out)


def test_env_out_writes_valid_json_and_creates_parents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "nested" / "deeper" / "manifest.json"

    exit_code = run(["env", "--out", str(destination)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert destination.is_file()
    assert str(destination) in captured.out
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert REQUIRED_KEYS.issubset(payload)


def test_env_json_with_out_keeps_stdout_pure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "manifest.json"

    exit_code = run(["env", "--json", "--out", str(destination)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out)["captured_at"]
    assert json.loads(destination.read_text(encoding="utf-8"))["captured_at"]
    assert str(destination) in captured.err


@pytest.mark.parametrize(
    "argv",
    [["--offline", "env", "--json"], ["env", "--offline", "--json"]],
)
def test_env_offline_marks_manifest_verified(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = run(argv)

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["offline_verified"] is True


def test_env_without_offline_flag_is_not_marked_verified(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = run(["env", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["offline_verified"] is False


def test_env_rejects_missing_root(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = run(["env", "--root", "/definitely/not/a/john-connor/root"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "--root is not a directory" in captured.err


def test_unknown_command_returns_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = run(["bogus-command"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.err


def test_missing_command_returns_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = run([])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "a command is required" in captured.err


def test_help_and_version_return_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["--help"]) == 0
    assert run(["--version"]) == 0

    capsys.readouterr()


def test_verify_env_script_exits_zero_via_subprocess() -> None:
    completed = subprocess.run(
        [sys.executable, str(VERIFY_ENV), "--offline"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "[verify_env] OK" in completed.stdout
    assert "network_attempts=0" in completed.stdout
