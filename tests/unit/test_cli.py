"""Unit tests for the CLI skeleton and the key manager (JC-017).

Covered contracts:

* argparse rejects unknown commands and a missing command with exit code ``2``;
* ``--json`` is accepted before the command, between the command and its action, and after the
  action, and emits exactly one JSON document on stdout;
* :func:`exit_code_for` implements the documented error table and :func:`error_to_dict` produces
  the stable ``{"code", "message", "details"}`` envelope;
* a key name is validated before any path join, so traversal attempts never create a file;
* ``jc keys`` never prints private key material, and the private file is ``0600`` on POSIX.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest

from john_connor.cli.context import CliContext, error_to_dict
from john_connor.cli.main import exit_code_for, run
from john_connor.config.settings import JCSettings
from john_connor.core.clock import FixedClock
from john_connor.core.errors import (
    ConfigurationError,
    ConflictError,
    NotFoundError,
    SecurityViolation,
    ValidationFailure,
)
from john_connor.provenance.keys import KeyManager

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)

BAD_KEY_NAMES: tuple[str, ...] = (
    "../escape",
    "..",
    "a/b",
    "a\\b",
    "",
    "Researcher",
    "-leading",
    "a.b",
    "na me",
    "a" * 65,
    "keys/../escape",
)


@pytest.fixture
def cli_context(tmp_path: Path) -> CliContext:
    """Context over an isolated data root and an existing model root."""
    model_root = tmp_path / "model_root"
    model_root.mkdir()
    settings = JCSettings.load(
        data_dir=tmp_path / "data",
        model_root=model_root,
        key_dir=None,
    )
    context = CliContext(settings, clock=FixedClock(NOW))
    try:
        yield context
    finally:
        context.close()


# --------------------------------------------------------------------------------------------------
# Parser surface and exit codes
# --------------------------------------------------------------------------------------------------


def test_unknown_command_returns_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["bogus-command"]) == 2

    captured = capsys.readouterr()
    assert "invalid choice" in captured.err
    assert captured.out == ""


def test_missing_command_returns_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert run([]) == 2

    captured = capsys.readouterr()
    assert "a command is required" in captured.err


def test_unknown_command_in_json_mode_emits_the_error_envelope(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run(["--json", "bogus-command"]) == 2

    payload = json.loads(capsys.readouterr().err)
    assert payload["error"]["code"] == "jc.cli.usage"
    assert "bogus-command" in payload["error"]["message"]
    assert payload["error"]["details"] == {}


@pytest.mark.parametrize(
    "argv",
    [
        ["db", "status", "--json"],
        ["db", "--json", "status"],
        ["--json", "db", "status"],
    ],
)
def test_json_flag_positions_are_equivalent(
    argv: list[str],
    cli_context: CliContext,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run(argv, context=cli_context) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["current"] == 0
    assert payload["latest"] == 1
    assert captured.err == ""


def test_human_mode_is_not_json(
    cli_context: CliContext,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run(["db", "status"], context=cli_context) == 0

    captured = capsys.readouterr()
    assert "schema" in captured.out
    with pytest.raises(json.JSONDecodeError):
        json.loads(captured.out)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (NotFoundError("missing"), 3),
        (ConflictError("duplicate"), 4),
        (SecurityViolation("denied"), 5),
        (ValidationFailure("bad input"), 1),
        (ConfigurationError("bad config"), 1),
        (RuntimeError("boom"), 70),
    ],
)
def test_exit_code_mapping(error: BaseException, expected: int) -> None:
    assert exit_code_for(error) == expected


def test_error_to_dict_uses_the_stable_envelope() -> None:
    payload = error_to_dict(NotFoundError("model not found", {"model_id": "abc"}))

    assert payload == {
        "code": "jc.resource.not_found",
        "message": "model not found",
        "details": {"model_id": "abc"},
    }


def test_error_to_dict_hides_unexpected_internals() -> None:
    payload = error_to_dict(RuntimeError("boom"))

    assert payload["code"] == "jc.error.unexpected"
    assert payload["message"] == "boom"
    assert payload["details"] == {"type": "RuntimeError"}


def test_unknown_model_returns_not_found_exit_code(
    cli_context: CliContext,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run(["models", "show", "ghost-model", "--json"], context=cli_context) == 3

    payload = json.loads(capsys.readouterr().err)
    assert payload["error"]["code"] == "jc.resource.not_found"
    assert payload["error"]["details"]["name"] == "ghost-model"


# --------------------------------------------------------------------------------------------------
# Key manager: validation, persistence and modes
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", BAD_KEY_NAMES)
def test_key_name_validation_happens_before_any_path_join(tmp_path: Path, name: str) -> None:
    manager = KeyManager(tmp_path / "keys", FixedClock(NOW))

    with pytest.raises(ValidationFailure):
        manager.init(name)

    assert not (tmp_path / "keys").exists(), "a rejected name must not create the key directory"


def test_key_init_persists_a_usable_pair(tmp_path: Path) -> None:
    manager = KeyManager(tmp_path / "keys", FixedClock(NOW))

    metadata = manager.init("researcher")

    assert metadata.name == "researcher"
    assert len(metadata.key_id) == 64
    assert metadata.public_pem_path.is_file()
    assert metadata.private_pem_path.is_file()
    public_raw = manager.load_public("researcher")
    private_raw = manager.load_private("researcher")
    assert len(public_raw) == 32
    assert len(private_raw) == 32
    assert metadata.key_id == hashlib.sha256(public_raw).hexdigest()
    assert metadata.created_at == NOW


@pytest.mark.posix_only
@pytest.mark.skipif(os.name != "posix", reason="POSIX mode semantics only")
def test_key_files_and_directory_have_restrictive_modes(tmp_path: Path) -> None:
    manager = KeyManager(tmp_path / "keys", FixedClock(NOW))

    metadata = manager.init("researcher")

    assert stat.S_IMODE(metadata.private_pem_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(metadata.public_pem_path.stat().st_mode) == 0o644
    assert stat.S_IMODE((tmp_path / "keys").stat().st_mode) == 0o700


@pytest.mark.posix_only
@pytest.mark.skipif(os.name != "posix", reason="POSIX mode semantics only")
def test_load_private_refuses_a_group_readable_file(tmp_path: Path) -> None:
    manager = KeyManager(tmp_path / "keys", FixedClock(NOW))
    metadata = manager.init("researcher")
    os.chmod(metadata.private_pem_path, 0o644)

    with pytest.raises(SecurityViolation):
        manager.load_private("researcher")


def test_key_init_refuses_to_overwrite_and_list_is_stable(tmp_path: Path) -> None:
    manager = KeyManager(tmp_path / "keys", FixedClock(NOW))
    metadata = manager.init("researcher")

    with pytest.raises(ConflictError):
        manager.init("researcher")

    first = manager.list()
    second = manager.list()
    assert [entry.name for entry in first] == ["researcher"]
    assert first[0].key_id == metadata.key_id
    assert second[0].key_id == metadata.key_id


def test_missing_private_key_is_not_found(tmp_path: Path) -> None:
    manager = KeyManager(tmp_path / "keys", FixedClock(NOW))

    with pytest.raises(NotFoundError):
        manager.load_private("absent")


def test_empty_listing_for_a_missing_directory(tmp_path: Path) -> None:
    manager = KeyManager(tmp_path / "does-not-exist", FixedClock(NOW))

    assert manager.list() == []
    assert not (tmp_path / "does-not-exist").exists()


# --------------------------------------------------------------------------------------------------
# ``jc keys`` output discipline
# --------------------------------------------------------------------------------------------------


def test_keys_cli_never_emits_private_material(
    cli_context: CliContext,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run(["keys", "init", "researcher", "--json"], context=cli_context) == 0
    created = json.loads(capsys.readouterr().out)

    private_path = Path(created["private_pem_path"])
    private_text = private_path.read_text(encoding="utf-8")
    assert "PRIVATE KEY" in private_text

    assert run(["keys", "list", "--json"], context=cli_context) == 0
    listed_output = capsys.readouterr().out
    assert "PRIVATE KEY" not in listed_output
    assert private_text.splitlines()[1] not in listed_output
    assert created["key_id"] in listed_output
