"""Ed25519 signing-key material: safe creation, listing and loading.

The platform signs provenance manifests with Ed25519 keys that never leave the local data root.
This module owns the on-disk contract for that material and nothing else:

* **Atomic creation.** ``init`` generates a key pair, writes the private PKCS#8 PEM and the public
  SubjectPublicKeyInfo PEM to sibling temporary files, fsyncs them and moves each into place with
  ``os.replace``. A reader therefore observes either no key or a complete key, never a truncated
  PEM. If the public write fails, the private file of that attempt is removed so no orphaned half
  pair is left behind.
* **Fail closed on permissions.** On POSIX the key directory is ``0700`` and the private file is
  ``0600``; both are applied with ``chmod`` and then *read back*. A filesystem that silently
  discards the mode (an exFAT mount reports success and keeps a different mode) is a
  :class:`~john_connor.core.errors.ConfigurationError`, exactly as ``ARCHITECTURE.md §6``
  requires. Non-POSIX hosts skip the mode checks instead of pretending they passed.
* **Path-traversal proof by construction.** A key name is validated against one lowercase slug
  grammar *before* any path is joined, and the joined parent is re-checked against the key
  directory. A name such as ``../escape`` never reaches the filesystem.
* **Private material never leaves this module.** ``load_private`` returns raw bytes to the caller
  that needs to sign; nothing here prints, logs or serialises a private key.

The key id is the SHA-256 of the raw 32-byte public key, so it is stable across PEM re-encodings and
safe to publish next to a manifest (``signer_key_id``).
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from john_connor.core.clock import Clock
from john_connor.core.errors import (
    ConfigurationError,
    ConflictError,
    IntegrityError,
    NotFoundError,
    SecurityViolation,
    ValidationFailure,
)

__all__ = [
    "KEY_NAME_PATTERN",
    "KeyManager",
    "KeyMetadata",
    "validate_key_name",
]

#: Filename suffixes owned by this module. Neither is a directory, so a key name can never expand
#: into a path segment.
PRIVATE_SUFFIX: Final[str] = ".key.pem"
PUBLIC_SUFFIX: Final[str] = ".pub.pem"

#: Lowercase slug grammar for a key name, validated before any path is joined.
KEY_NAME_PATTERN: Final[str] = r"[a-z0-9][a-z0-9_-]{0,63}"

_PRIVATE_MODE: Final[int] = 0o600
_PUBLIC_MODE: Final[int] = 0o644
_DIRECTORY_MODE: Final[int] = 0o700
_MODE_MASK: Final[int] = 0o777
_GROUP_OTHER_BITS: Final[int] = 0o077
_PREVIEW_CHARS: Final[int] = 64

_KEY_NAME_RE: Final[re.Pattern[str]] = re.compile(KEY_NAME_PATTERN)

#: Raw Ed25519 key length in bytes (RFC 8032).
_RAW_KEY_BYTES: Final[int] = 32


@dataclass(frozen=True, slots=True)
class KeyMetadata:
    """Public description of one key pair. Contains no secret material.

    Attributes:
        name: Validated key name (also the filename stem).
        key_id: Lowercase SHA-256 hex of the raw public key (``signer_key_id`` in manifests).
        public_pem_path: Absolute path of the public SubjectPublicKeyInfo PEM.
        private_pem_path: Absolute path of the private PKCS#8 PEM. The path is recorded so the
            operator can audit its mode; the file contents are never exposed.
        created_at: Instant the metadata was read; for :meth:`KeyManager.list` this is the public
            PEM's modification time in UTC, which is stable for an untouched key.
    """

    name: str
    key_id: str
    public_pem_path: Path
    private_pem_path: Path
    created_at: datetime

    def to_dict(self, *, include_private_path: bool = True) -> dict[str, str]:
        """Return a JSON-serializable projection without any private key bytes."""
        payload = {
            "name": self.name,
            "key_id": self.key_id,
            "public_pem_path": str(self.public_pem_path),
            "created_at": self.created_at.isoformat(),
        }
        if include_private_path:
            payload["private_pem_path"] = str(self.private_pem_path)
        return payload


def validate_key_name(name: str) -> str:
    """Return ``name`` when it is a valid key slug, otherwise raise ``ValidationFailure``.

    The grammar is deliberately narrower than a filesystem name: lowercase ASCII, digits,
    underscore and hyphen, starting with a letter or digit, at most 64 characters. Dots, slashes,
    backslashes, NULs and uppercase letters are rejected before any path is built.

    Raises:
        ValidationFailure: ``name`` is not a string or does not match the slug grammar.
    """
    if not isinstance(name, str):
        raise ValidationFailure(
            "key name must be a string",
            {"field": "name", "value_type": type(name).__name__},
        )
    if _KEY_NAME_RE.fullmatch(name) is None:
        preview = name if len(name) <= _PREVIEW_CHARS else f"{name[:_PREVIEW_CHARS]}..."
        raise ValidationFailure(
            "key name must be 1-64 lowercase characters (a-z, 0-9, '_' or '-') starting with a "
            "letter or digit; path separators are not allowed",
            {"field": "name", "value": preview},
        )
    return name


class KeyManager:
    """Create, list and load Ed25519 key pairs inside one private directory.

    Args:
        directory: Key directory. It is created with mode ``0700`` on first write; reads tolerate
            a missing directory and return an empty listing.
        clock: Injected UTC clock used for ``created_at`` on newly created metadata.

    Raises:
        TypeError: ``directory`` is not a path or ``clock`` does not implement
            :class:`~john_connor.core.clock.Clock`.
        ConfigurationError: ``directory`` is empty or cannot be resolved.
    """

    __slots__ = ("_clock", "_directory")

    def __init__(self, directory: Path | str, clock: Clock) -> None:
        if not isinstance(directory, (str, Path)):
            raise TypeError("directory must be a filesystem path")
        if not isinstance(clock, Clock):
            raise TypeError("clock must implement the Clock protocol")
        text = str(directory).strip()
        if not text:
            raise ConfigurationError("key directory must be a non-empty path")
        candidate = Path(directory).expanduser()
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError) as exc:
            raise ConfigurationError(
                "key directory cannot be resolved",
                {"path": str(candidate), "reason": str(exc)},
            ) from exc
        self._directory = resolved
        self._clock = clock

    @property
    def directory(self) -> Path:
        """The resolved key directory (not necessarily created yet)."""
        return self._directory

    # ---------------------------------------------------------------------------------------------
    # Creation
    # ---------------------------------------------------------------------------------------------

    def init(self, name: str) -> KeyMetadata:
        """Generate one Ed25519 key pair and persist it atomically.

        Args:
            name: Key name validated by :func:`validate_key_name`.

        Returns:
            Metadata for the created pair.

        Raises:
            ValidationFailure: ``name`` is not a valid slug (checked before any path join).
            ConflictError: A key with this name already exists; existing material is never
                overwritten.
            ConfigurationError: The directory cannot be created or is not private, or the
                filesystem silently ignored a POSIX mode.
        """
        slug = validate_key_name(name)
        directory = self._ensure_directory()
        private_path = directory / f"{slug}{PRIVATE_SUFFIX}"
        public_path = directory / f"{slug}{PUBLIC_SUFFIX}"
        for existing in (private_path, public_path):
            if existing.exists() or existing.is_symlink():
                raise ConflictError(
                    "a key with this name already exists",
                    {"name": slug, "path": str(existing)},
                )

        private_key = Ed25519PrivateKey.generate()
        public_key = private_key.public_key()
        private_pem = private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        public_pem = public_key.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        public_raw = public_key.public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        )

        _write_atomic(private_path, private_pem, mode=_PRIVATE_MODE)
        try:
            _write_atomic(public_path, public_pem, mode=_PUBLIC_MODE)
        except BaseException:
            private_path.unlink(missing_ok=True)
            raise
        self._verify_private_mode(private_path)
        return KeyMetadata(
            name=slug,
            key_id=hashlib.sha256(public_raw).hexdigest(),
            public_pem_path=public_path,
            private_pem_path=private_path,
            created_at=self._clock.now(),
        )

    # ---------------------------------------------------------------------------------------------
    # Listing and loading
    # ---------------------------------------------------------------------------------------------

    def list(self) -> list[KeyMetadata]:
        """Return metadata for every public key in the directory, sorted by name.

        Only public PEMs are parsed; private files are never opened. A public PEM that is not a
        valid Ed25519 SubjectPublicKeyInfo is an :class:`IntegrityError`, never a silently skipped
        entry: a corrupted key director is evidence of a problem, not noise.

        Raises:
            IntegrityError: A public key file cannot be parsed as an Ed25519 public key.
            ConfigurationError: A public key file cannot be read or inspected.
        """
        directory = self._directory
        if not directory.is_dir():
            return []
        metadata: list[KeyMetadata] = []
        try:
            entries = sorted(directory.iterdir(), key=lambda path: path.name)
        except OSError as exc:
            raise ConfigurationError(
                "key directory cannot be listed",
                {"path": str(directory), "reason": str(exc)},
            ) from exc
        for entry in entries:
            if not entry.name.endswith(PUBLIC_SUFFIX):
                continue
            name = entry.name[: -len(PUBLIC_SUFFIX)]
            if _KEY_NAME_RE.fullmatch(name) is None:
                continue
            if not entry.is_file():
                continue
            raw = self._read_public_raw(entry, name=name)
            try:
                modified = entry.stat().st_mtime
            except OSError as exc:
                raise ConfigurationError(
                    "public key file cannot be inspected",
                    {"path": str(entry), "reason": str(exc)},
                ) from exc
            metadata.append(
                KeyMetadata(
                    name=name,
                    key_id=hashlib.sha256(raw).hexdigest(),
                    public_pem_path=entry,
                    private_pem_path=directory / f"{name}{PRIVATE_SUFFIX}",
                    created_at=datetime.fromtimestamp(modified, tz=UTC),
                )
            )
        return metadata

    def load_private(self, name: str) -> bytes:
        """Return the raw 32-byte Ed25519 private key for ``name``.

        The POSIX mode is verified immediately before the file is read, so a private key that was
        made group/world accessible is refused with a ``HIGH`` security violation.

        Raises:
            ValidationFailure: ``name`` is not a valid slug.
            NotFoundError: No private key exists for ``name``.
            SecurityViolation: On POSIX, the file mode is not ``0600``.
            IntegrityError: The PEM is not an unencrypted Ed25519 PKCS#8 key.
            ConfigurationError: The file cannot be read.
        """
        path = self._path_for(name, PRIVATE_SUFFIX)
        self._require_regular_file(path, name=name)
        self._verify_private_mode(path)
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise ConfigurationError(
                "private key file cannot be read",
                {"name": name, "reason": str(exc)},
            ) from exc
        try:
            loaded = serialization.load_pem_private_key(payload, password=None)
        except (TypeError, ValueError) as exc:
            raise IntegrityError(
                "private key file is not a valid unencrypted PEM key",
                {"name": name, "reason": type(exc).__name__},
            ) from exc
        if not isinstance(loaded, Ed25519PrivateKey):
            raise IntegrityError(
                "private key file is not an Ed25519 key",
                {"name": name, "key_type": type(loaded).__name__},
            )
        return loaded.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )

    def load_public(self, name: str) -> bytes:
        """Return the raw 32-byte Ed25519 public key for ``name``.

        Raises:
            ValidationFailure: ``name`` is not a valid slug.
            NotFoundError: No public key exists for ``name``.
            IntegrityError: The PEM is not an Ed25519 SubjectPublicKeyInfo.
            ConfigurationError: The file cannot be read.
        """
        path = self._path_for(name, PUBLIC_SUFFIX)
        self._require_regular_file(path, name=name)
        return self._read_public_raw(path, name=name)

    # ---------------------------------------------------------------------------------------------
    # Internals
    # ---------------------------------------------------------------------------------------------

    def _path_for(self, name: str, suffix: str) -> Path:
        """Validate the name, join it and prove the result stays inside the key directory."""
        slug = validate_key_name(name)
        path = self._directory / f"{slug}{suffix}"
        try:
            parent = path.parent.resolve()
        except (OSError, RuntimeError) as exc:  # pragma: no cover - defensive
            raise ConfigurationError(
                "key path cannot be resolved",
                {"name": slug, "reason": str(exc)},
            ) from exc
        if parent != self._directory:
            raise SecurityViolation(
                "key path resolves outside the configured key directory (path traversal guard)",
                {"name": slug, "parent": str(parent), "directory": str(self._directory)},
                severity="HIGH",
            )
        return path

    def _require_regular_file(self, path: Path, *, name: str) -> None:
        if not path.is_file():
            raise NotFoundError(
                "key not found",
                {"name": name, "path": str(path)},
            )

    @staticmethod
    def _read_public_raw(path: Path, *, name: str) -> bytes:
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise ConfigurationError(
                "public key file cannot be read",
                {"name": name, "reason": str(exc)},
            ) from exc
        try:
            loaded = serialization.load_pem_public_key(payload)
        except (TypeError, ValueError) as exc:
            raise IntegrityError(
                "public key file is not a valid PEM public key",
                {"name": name, "path": str(path), "reason": type(exc).__name__},
            ) from exc
        if not isinstance(loaded, Ed25519PublicKey):
            raise IntegrityError(
                "public key file is not an Ed25519 key",
                {"name": name, "path": str(path), "key_type": type(loaded).__name__},
            )
        raw = loaded.public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        )
        if len(raw) != _RAW_KEY_BYTES:  # pragma: no cover - cryptography guarantees the width
            raise IntegrityError(
                "public key has an unexpected width",
                {"name": name, "length": len(raw)},
            )
        return raw

    def _ensure_directory(self) -> Path:
        """Create (if needed) and verify a private key directory."""
        directory = self._directory
        missing: list[Path] = []
        cursor = directory
        while not cursor.exists():
            missing.append(cursor)
            if cursor.parent == cursor:  # pragma: no cover - unreachable for a resolved path
                break
            cursor = cursor.parent
        for parent in reversed(missing):
            try:
                parent.mkdir(mode=_DIRECTORY_MODE, exist_ok=True)
            except OSError as exc:
                raise ConfigurationError(
                    "key directory cannot be created",
                    {"path": str(parent), "reason": str(exc)},
                ) from exc
            _apply_mode(parent, _DIRECTORY_MODE)
        if not directory.is_dir():
            raise ConfigurationError(
                "key directory path is not a directory",
                {"path": str(directory)},
            )
        _apply_mode(directory, _DIRECTORY_MODE)
        self._verify_directory_mode(directory)
        return directory

    @staticmethod
    def _verify_directory_mode(directory: Path) -> None:
        if os.name != "posix":
            return
        try:
            mode = directory.stat().st_mode & _MODE_MASK
        except OSError as exc:  # pragma: no cover - defensive: stat after a successful create
            raise ConfigurationError(
                "key directory permissions cannot be inspected",
                {"path": str(directory), "reason": str(exc)},
            ) from exc
        if mode & _GROUP_OTHER_BITS:
            raise ConfigurationError(
                "key directory is group/world accessible; the filesystem cannot enforce private "
                "key storage",
                {"path": str(directory), "mode": oct(mode)},
            )

    @staticmethod
    def _verify_private_mode(path: Path) -> None:
        if os.name != "posix":
            return
        try:
            mode = path.stat().st_mode & _MODE_MASK
        except OSError as exc:
            raise ConfigurationError(
                "private key permissions cannot be inspected",
                {"path": str(path), "reason": str(exc)},
            ) from exc
        if mode != _PRIVATE_MODE:
            raise SecurityViolation(
                "private key file permissions are not 0600",
                {"path": str(path), "mode": oct(mode)},
                severity="HIGH",
            )


def _apply_mode(path: Path, mode: int) -> None:
    """Apply ``mode`` on POSIX and fail closed when the filesystem discards it.

    On non-POSIX hosts the call is a no-op: there is no mode to apply and pretending otherwise
    would be a false security claim.

    Raises:
        ConfigurationError: ``chmod`` failed or the mode read back does not match.
    """
    if os.name != "posix":
        return
    try:
        os.chmod(path, mode)
    except OSError as exc:
        raise ConfigurationError(
            "filesystem permissions cannot be set",
            {"path": str(path), "expected_mode": oct(mode), "reason": str(exc)},
        ) from exc
    try:
        actual = path.stat().st_mode & _MODE_MASK
    except OSError as exc:  # pragma: no cover - defensive: stat after a successful chmod
        raise ConfigurationError(
            "filesystem permissions cannot be inspected",
            {"path": str(path), "expected_mode": oct(mode), "reason": str(exc)},
        ) from exc
    if actual != mode:
        raise ConfigurationError(
            "the filesystem ignored the requested POSIX mode; key material cannot be stored "
            "securely here",
            {"path": str(path), "expected_mode": oct(mode), "actual_mode": oct(actual)},
        )


def _write_atomic(path: Path, payload: bytes, *, mode: int) -> None:
    """Write ``payload`` to ``path`` atomically with an explicit POSIX mode.

    The bytes go to a sibling temporary file that is flushed and fsynced, then moved with
    ``os.replace``. The mode is applied and verified on the temporary file *before* the move, so a
    filesystem that ignores ``chmod`` never receives the final name.

    Raises:
        ConfigurationError: The write, the mode application or the final verification failed.
    """
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _apply_mode(temporary_path, mode)
        os.replace(temporary_path, path)
        try:
            _apply_mode(path, mode)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    finally:
        if temporary_path.exists():
            temporary_path.unlink(missing_ok=True)
