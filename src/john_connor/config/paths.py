"""Filesystem path resolution.

The host facts in ``ARCHITECTURE.md §1.2`` are binding: the repository lives on an exFAT volume
without POSIX modes or symlinks, while the mutable state (SQLite WAL database, signing keys) must
live on a POSIX filesystem below ``$HOME``. This module owns every path convention so that no
other layer has to guess where ``jc.db``, ``keys/`` or ``artifacts/`` belong.

Design rules:

* resolution is pure: :func:`default_data_dir` never creates, touches or downloads anything;
* every returned path is expanded (``~``) and absolute;
* directory creation is opt-in through :func:`ensure_private_dir`, which applies ``0700`` and
  never pretends the mode exists on a filesystem that cannot express it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from john_connor.config.defaults import (
    APP_DIR_NAME,
    ARTIFACT_DIR_NAME,
    CONFIG_FILE_NAME,
    KEY_DIR_NAME,
)
from john_connor.core.errors import ConfigurationError

_PRIVATE_DIR_MODE: Final[int] = 0o700
_GROUP_OTHER_BITS: Final[int] = 0o077
_REPOSITORY_MARKER: Final[str] = "pyproject.toml"


def _absolute(path: Path | str) -> Path:
    """Expand ``~`` and make ``path`` absolute without requiring it to exist."""
    candidate = Path(path).expanduser()
    try:
        return candidate.resolve()
    except OSError as exc:
        raise ConfigurationError(
            "path cannot be resolved to an absolute location",
            {"path": str(candidate), "reason": str(exc)},
        ) from exc


def default_data_dir() -> Path:
    """Return the data root that holds the database, keys and run evidence.

    ``$XDG_DATA_HOME/john-connor`` when ``XDG_DATA_HOME`` is set to an absolute path, otherwise
    ``~/.local/share/john-connor``. The path is expanded and absolute, and is **not** created
    here: creating it is an explicit, auditable operation (:func:`ensure_private_dir`).
    """
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    if xdg_data_home:
        candidate = Path(xdg_data_home).expanduser()
        if candidate.is_absolute():
            return _absolute(candidate / APP_DIR_NAME)
    return _absolute(Path.home() / ".local" / "share" / APP_DIR_NAME)


def default_artifact_dir(data_dir: Path | str) -> Path:
    """Return the artifact store root below ``data_dir`` (``<data_dir>/artifacts``)."""
    return _absolute(Path(data_dir) / ARTIFACT_DIR_NAME)


def default_key_dir(data_dir: Path | str) -> Path:
    """Return the signing-key directory below ``data_dir`` (``<data_dir>/keys``)."""
    return _absolute(Path(data_dir) / KEY_DIR_NAME)


def resolve_repo_root(start: Path | str | None = None) -> Path:
    """Walk upwards from ``start`` until the directory that contains ``pyproject.toml``.

    Args:
        start: File or directory to start from. Defaults to the current working directory.

    Raises:
        ConfigurationError: When no ``pyproject.toml`` exists between ``start`` and the filesystem
            root, which means the caller is outside a source checkout.
    """
    candidate = Path.cwd() if start is None else Path(start).expanduser()
    candidate = _absolute(candidate)
    current = candidate if candidate.is_dir() else candidate.parent
    for directory in (current, *current.parents):
        if (directory / _REPOSITORY_MARKER).is_file():
            return directory
    raise ConfigurationError(
        f"could not locate the repository root: no {_REPOSITORY_MARKER} found above {candidate}",
        {"start": str(candidate), "marker": _REPOSITORY_MARKER},
    )


def default_config_path(repo_root: Path | str | None = None) -> Path:
    """Return the reference configuration file inside a checkout (``config/jc.toml``)."""
    root = resolve_repo_root() if repo_root is None else _absolute(repo_root)
    return root / "config" / CONFIG_FILE_NAME


def ensure_private_dir(path: Path | str) -> Path:
    """Create ``path`` (and any missing parent) with mode ``0700`` and return the absolute path.

    On POSIX the mode is applied to every directory this call creates and then verified; a
    filesystem that cannot store modes (for example exFAT) makes the verification fail closed
    instead of pretending the control applies (``ARCHITECTURE.md §6``). Directories that already
    exist are left untouched - this helper never silently changes the mode of a directory it did
    not create.

    Raises:
        ConfigurationError: When the path exists and is not a directory, when creation fails, or
            when a created directory is not actually private.
    """
    target = _absolute(path)
    if target.exists():
        if not target.is_dir():
            raise ConfigurationError(
                "expected a directory but a non-directory entry exists at this path",
                {"path": str(target)},
            )
        return target

    missing: list[Path] = []
    cursor = target
    while not cursor.exists():
        missing.append(cursor)
        if cursor.parent == cursor:  # pragma: no cover - unreachable for a non-existent path
            break
        cursor = cursor.parent

    for directory in reversed(missing):
        try:
            directory.mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)
        except OSError as exc:
            raise ConfigurationError(
                "directory cannot be created",
                {"path": str(directory), "reason": str(exc)},
            ) from exc
        if os.name == "posix":
            os.chmod(directory, _PRIVATE_DIR_MODE)

    if os.name == "posix":
        _verify_private_mode(target)
    return target


def ensure_parent(path: Path | str) -> Path:
    """Create the parent directory of ``path`` with mode ``0700`` and return it."""
    target = _absolute(path)
    if target.parent == target:
        raise ConfigurationError(
            "path has no parent directory to create",
            {"path": str(target)},
        )
    return ensure_private_dir(target.parent)


def _verify_private_mode(directory: Path) -> None:
    """Fail closed when a just-created directory is group/world accessible."""
    try:
        mode = directory.stat().st_mode & 0o777
    except OSError as exc:  # pragma: no cover - defensive: stat after a successful mkdir
        raise ConfigurationError(
            "cannot inspect directory permissions",
            {"path": str(directory), "reason": str(exc)},
        ) from exc
    if mode & _GROUP_OTHER_BITS:
        raise ConfigurationError(
            "directory is group/world accessible; the filesystem cannot enforce private storage",
            {"path": str(directory), "mode": oct(mode)},
        )
