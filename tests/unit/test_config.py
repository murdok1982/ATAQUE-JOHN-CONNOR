"""Unit tests for the configuration boundary (JC-010 / AC-02).

The suite is hermetic: every ``JC_*`` environment variable is removed so defaults are exactly the
locked constants, no ``.env`` file is read, and no directory or database is created outside
``tmp_path``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from john_connor.config.defaults import (
    DEFAULT_API_HOST,
    DEFAULT_API_PORT,
    MAX_ARTIFACT_BYTES,
    MAX_TENSOR_BYTES,
    SCHEMA_VERSION,
)
from john_connor.config.paths import (
    default_artifact_dir,
    default_data_dir,
    default_key_dir,
    ensure_parent,
    ensure_private_dir,
    resolve_repo_root,
)
from john_connor.config.settings import JCSettings, load_config_file
from john_connor.core.errors import ConfigurationError

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_CONFIG = REPO_ROOT / "config" / "jc.toml"

SENSITIVE_FIELD_NAMES = frozenset(
    {"password", "secret", "token", "api_key", "authorization", "private_key"}
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every ``JC_*`` variable so assertions see the locked defaults."""
    for name in list(os.environ):
        if name.startswith("JC_") and name != "JC_VENV":
            monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
# Defaults and validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_defaults_bind_loopback_and_stay_offline() -> None:
    settings = JCSettings.load()

    assert settings.api_host == DEFAULT_API_HOST == "127.0.0.1"
    assert settings.api_port == DEFAULT_API_PORT == 8765
    assert settings.offline_mode is True
    assert settings.allow_non_loopback is False
    assert settings.profile == "cpu"
    assert settings.log_level == "INFO"
    assert settings.torch_threads == 4
    assert settings.max_tensor_bytes == MAX_TENSOR_BYTES
    assert settings.max_artifact_bytes == MAX_ARTIFACT_BYTES
    assert settings.data_dir.is_absolute()
    assert settings.model_root.is_absolute()


@pytest.mark.unit
def test_settings_are_frozen() -> None:
    settings = JCSettings.load()

    with pytest.raises(ValidationError):
        settings.api_port = 9999  # type: ignore[misc]


@pytest.mark.unit
@pytest.mark.parametrize("port", [0, -1, 65_536])
def test_invalid_port_names_the_dotted_field(port: int) -> None:
    with pytest.raises(ConfigurationError) as captured:
        JCSettings.load(api_port=port)

    assert captured.value.code == "jc.config.invalid"
    assert captured.value.details["field"] == "api_port"
    assert "api_port" in captured.value.message


@pytest.mark.unit
def test_non_loopback_bind_is_rejected_with_the_host_field() -> None:
    with pytest.raises(ConfigurationError) as captured:
        JCSettings.load(api_host="0.0.0.0")

    assert captured.value.details["field"] == "api_host"
    assert "allow_non_loopback" in captured.value.message


@pytest.mark.unit
def test_non_loopback_bind_is_accepted_only_when_explicitly_allowed() -> None:
    with pytest.raises(ConfigurationError):
        JCSettings.load(api_host="192.168.1.10")

    settings = JCSettings.load(api_host="192.168.1.10", allow_non_loopback=True)

    assert settings.api_host == "192.168.1.10"
    assert settings.allow_non_loopback is True


@pytest.mark.unit
def test_offline_mode_cannot_be_disabled() -> None:
    with pytest.raises(ConfigurationError) as captured:
        JCSettings.load(offline_mode=False)

    assert captured.value.details["field"] == "offline_mode"


@pytest.mark.unit
@pytest.mark.parametrize(
    "url",
    [
        "postgresql://localhost:5432/john_connor",
        "sqlite://",
        "sqlite:////tmp/jc.db?uri=true",
        "sqlite:////tmp/jc.db;mode=ro",
        "sqlite:////tmp/jc.db#fragment",
        "sqlite:///:memory:",
    ],
)
def test_non_sqlite_database_url_is_rejected(url: str) -> None:
    with pytest.raises(ConfigurationError) as captured:
        JCSettings.load(database_url=url)

    assert captured.value.details["field"] == "database_url"


@pytest.mark.unit
def test_paths_are_normalized_to_absolute_locations(tmp_path: Path) -> None:
    settings = JCSettings.load(
        data_dir=tmp_path,
        artifact_dir=tmp_path / "custom-artifacts",
        key_dir=tmp_path / "custom-keys",
    )

    assert settings.data_dir == tmp_path.resolve()
    assert settings.resolved_artifact_dir == (tmp_path / "custom-artifacts").resolve()
    assert settings.resolved_key_dir == (tmp_path / "custom-keys").resolve()


@pytest.mark.unit
def test_default_artifact_and_key_dirs_derive_from_the_data_dir(tmp_path: Path) -> None:
    settings = JCSettings.load(data_dir=tmp_path)

    assert settings.artifact_dir is None
    assert settings.key_dir is None
    assert settings.resolved_artifact_dir == (tmp_path / "artifacts").resolve()
    assert settings.resolved_key_dir == (tmp_path / "keys").resolve()


# ---------------------------------------------------------------------------
# Database URL resolution
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_db_path_is_derived_from_the_data_dir(tmp_path: Path) -> None:
    settings = JCSettings.load(data_dir=tmp_path)

    expected = tmp_path.resolve() / "jc.db"
    assert settings.db_path == expected
    assert settings.resolved_database_url == f"sqlite:///{expected}"
    assert settings.resolved_database_url.startswith("sqlite:////")
    assert not expected.exists()


@pytest.mark.unit
def test_explicit_sqlite_url_wins_over_the_derived_path(tmp_path: Path) -> None:
    database_file = tmp_path / "explicit.sqlite3"
    settings = JCSettings.load(database_url=f"sqlite:///{database_file}")

    assert settings.database_url is not None
    assert settings.db_path == database_file.resolve()
    assert settings.resolved_database_url == f"sqlite:///{database_file}"


@pytest.mark.unit
def test_relative_sqlite_url_is_resolved_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    settings = JCSettings.load(database_url="sqlite:///./data/jc.db")

    assert settings.db_path == (tmp_path / "data" / "jc.db").resolve()
    assert settings.resolved_database_url == f"sqlite:///{settings.db_path}"


# ---------------------------------------------------------------------------
# Redacted snapshot
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_redacted_dict_is_json_serializable_and_secret_free(tmp_path: Path) -> None:
    settings = JCSettings.load(data_dir=tmp_path)

    payload = settings.redacted_dict()
    serialized = json.dumps(payload)

    assert serialized
    assert all(isinstance(key, str) for key in payload)
    assert not SENSITIVE_FIELD_NAMES & set(payload)
    assert all(not isinstance(value, Path) for value in payload.values())
    assert payload["data_dir"] == str(settings.data_dir)
    assert payload["artifact_dir"] is None
    assert payload["db_path"] == str(settings.db_path)
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["offline_mode"] is True


# ---------------------------------------------------------------------------
# TOML loader (AC-02)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_invalid_config_reports_dotted_field(tmp_path: Path) -> None:
    """AC-02: an invalid TOML value names exactly ``storage.max_payload_bytes``."""
    config_file = tmp_path / "jc.toml"
    config_file.write_text("[storage]\nmax_payload_bytes = -1\n", encoding="utf-8")

    with pytest.raises(ConfigurationError) as captured:
        load_config_file(config_file, env_file=None)

    assert captured.value.details["field"] == "storage.max_payload_bytes"
    assert "storage.max_payload_bytes" in captured.value.message
    assert "pydantic" not in captured.value.message.lower()
    assert not (tmp_path / "jc.db").exists()
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.unit
def test_oversized_config_file_is_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "jc.toml"
    config_file.write_text("# " + "x" * (1024 * 1024) + "\n", encoding="utf-8")

    with pytest.raises(ConfigurationError) as captured:
        load_config_file(config_file, env_file=None)

    assert captured.value.details["field"] == "config_file"


@pytest.mark.unit
def test_unknown_config_key_is_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "jc.toml"
    config_file.write_text(
        "[storage]\nmax_payload_bytes = 1024\nmax_typo_bytes = 12\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError) as captured:
        load_config_file(config_file, env_file=None)

    assert captured.value.details["field"] == "storage.max_typo_bytes"


@pytest.mark.unit
def test_unsupported_schema_version_is_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "jc.toml"
    config_file.write_text("schema_version = 99\n", encoding="utf-8")

    with pytest.raises(ConfigurationError) as captured:
        load_config_file(config_file, env_file=None)

    assert captured.value.details["field"] == "schema_version"


@pytest.mark.unit
def test_environment_overrides_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file = tmp_path / "jc.toml"
    config_file.write_text("[api]\nport = 9999\n", encoding="utf-8")
    monkeypatch.setenv("JC_API_PORT", "9123")

    settings = load_config_file(config_file, env_file=None)

    assert settings.api_port == 9123


@pytest.mark.unit
def test_reference_config_matches_the_locked_cpu_profile(tmp_path: Path) -> None:
    settings = load_config_file(REFERENCE_CONFIG, env_file=None, data_dir=tmp_path)

    assert settings.profile == "cpu"
    assert settings.offline_mode is True
    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == DEFAULT_API_PORT
    assert settings.rate_limit_per_minute == 120
    assert settings.sqlite_timeout == pytest.approx(5.0)
    assert settings.torch_threads == 4
    assert settings.max_tensor_bytes == MAX_TENSOR_BYTES
    assert settings.max_artifact_bytes == MAX_ARTIFACT_BYTES
    assert settings.max_sequence_length == 512
    assert settings.max_batch_size == 8
    assert settings.data_dir == tmp_path.resolve()
    assert settings.db_path == tmp_path.resolve() / "jc.db"


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_default_data_dir_follows_xdg_data_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xdg_root = tmp_path / "xdg"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_root))

    resolved = default_data_dir()

    assert resolved == (xdg_root / "john-connor").resolve()
    assert resolved.is_absolute()


@pytest.mark.unit
def test_default_data_dir_falls_back_to_local_share(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    resolved = default_data_dir()

    assert resolved == (tmp_path / "home" / ".local" / "share" / "john-connor").resolve()


@pytest.mark.unit
def test_default_data_dir_ignores_a_relative_xdg_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", "relative/xdg")

    resolved = default_data_dir()

    assert resolved == (Path.home() / ".local" / "share" / "john-connor").resolve()


@pytest.mark.unit
def test_default_artifact_and_key_dir_helpers(tmp_path: Path) -> None:
    assert default_artifact_dir(tmp_path) == (tmp_path / "artifacts").resolve()
    assert default_key_dir(tmp_path) == (tmp_path / "keys").resolve()


@pytest.mark.unit
def test_resolve_repo_root_walks_up_to_pyproject() -> None:
    assert resolve_repo_root(REPO_ROOT) == REPO_ROOT.resolve()
    assert resolve_repo_root(REPO_ROOT / "src" / "john_connor" / "config") == REPO_ROOT.resolve()
    assert resolve_repo_root(REFERENCE_CONFIG) == REPO_ROOT.resolve()


@pytest.mark.unit
def test_resolve_repo_root_rejects_a_detached_directory(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as captured:
        resolve_repo_root(tmp_path)

    assert captured.value.details["marker"] == "pyproject.toml"


@pytest.mark.unit
def test_ensure_private_dir_creates_a_private_directory(tmp_path: Path) -> None:
    target = ensure_private_dir(tmp_path / "keys")

    assert target.is_dir()
    assert target == (tmp_path / "keys").resolve()
    if os.name == "posix":
        assert target.stat().st_mode & 0o777 == 0o700
    assert ensure_private_dir(target) == target


@pytest.mark.unit
def test_ensure_private_dir_rejects_a_file(tmp_path: Path) -> None:
    existing = tmp_path / "not-a-directory"
    existing.write_text("x", encoding="utf-8")

    with pytest.raises(ConfigurationError) as captured:
        ensure_private_dir(existing)

    assert captured.value.details["path"] == str(existing.resolve())


@pytest.mark.unit
def test_ensure_parent_creates_only_the_parent(tmp_path: Path) -> None:
    database_file = tmp_path / "data" / "nested" / "jc.db"

    parent = ensure_parent(database_file)

    assert parent.is_dir()
    assert parent == database_file.resolve().parent
    assert not database_file.exists()
    if os.name == "posix":
        assert parent.stat().st_mode & 0o777 == 0o700
