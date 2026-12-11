"""Content-addressed, write-once artifact storage.

Identity is the SHA-256 digest of the bytes, never a caller-supplied name: a reference is a
64-character lowercase hex digest, and the on-disk location is derived from that digest alone
(``ab/cd/<sha256>``, two shard levels). Nothing a caller sends can become a path component, so a
reference such as ``../../etc/passwd`` or an absolute path is rejected before any filesystem call.

Guarantees enforced here (REQ-05, AC-05, AC-06, ``SECURITY_MODEL.md`` T-02):

* **Streamed hashing.** Bytes are read in bounded chunks; the digest and the byte count are the
  only state accumulated, so memory use does not grow with artifact size.
* **Write-once.** A final path is created with an atomic :func:`os.replace`. If the destination
  already exists the store never rewrites it: it returns the existing reference when the stored
  bytes still match, and raises :class:`ConflictError` when they do not. A mutated artifact is
  evidence of tampering, so it is preserved rather than silently repaired.
* **Size cap.** ``max_bytes`` is enforced incrementally while streaming and can only be lowered
  from :data:`MAX_ARTIFACT_BYTES`; an over-limit upload leaves no temporary and no final file.
* **Private files.** Temporary files are created ``0o600`` inside ``<root>/.tmp`` and shard
  directories ``0o700``. The store refuses a symlinked root, and every read opens with
  ``O_NOFOLLOW`` where the platform supports it.
* **Integrity on read.** :meth:`ArtifactStore.open` streams the digest again before returning the
  handle; a mismatch raises :class:`ArtifactIntegrityError` carrying the
  ``ARTIFACT_CORRUPTION`` / ``HIGH`` classification that the forensics layer records as a
  security event.

There is deliberately **no delete method**. Content addressing plus write-once means removal is a
maintenance operation over orphaned blobs, driven from the database, and never exposed on this
class; a caller cannot destroy evidence through the storage API.

The store persists no metadata: ``kind`` and ``media_type`` travel with the reference and are
recorded in the ``artifacts`` table, which keeps the blob layer free of mutable state.

Concurrency model: writers are serialized by the single-writer discipline described in
``ARCHITECTURE.md`` section 2.5. Atomic replacement still makes a race between two writers of the
same content harmless (both write byte-identical payloads to the same digest-named path).
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import os
import re
import stat as stat_module
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, BinaryIO, ClassVar, Final

from john_connor.core.clock import Clock, SystemClock
from john_connor.core.errors import (
    ConflictError,
    IntegrityError,
    NotFoundError,
    ResourceLimitError,
    ValidationFailure,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "MAX_ARTIFACT_BYTES",
    "ArtifactIntegrityError",
    "ArtifactKind",
    "ArtifactRef",
    "ArtifactStore",
    "PathResolutionError",
]

#: Hard ceiling from `SPEC.md` section 6.5. A store may be configured lower, never higher.
MAX_ARTIFACT_BYTES: Final[int] = 512 * 1024 * 1024

#: Default streaming chunk (1 MiB); bounded memory regardless of artifact size.
DEFAULT_CHUNK_SIZE: Final[int] = 1024 * 1024

_HASH_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_MEDIA_TYPE_MAX_LENGTH: Final[int] = 64
_MEDIA_TYPE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[a-z0-9][a-z0-9!#$&^_.+-]{0,62}/[a-z0-9][a-z0-9!#$&^_.+-]{0,62}"
)
_NOFOLLOW_FLAG: Final[int] = getattr(os, "O_NOFOLLOW", 0)
_CLOEXEC_FLAG: Final[int] = getattr(os, "O_CLOEXEC", 0)
_SYMLINK_ERRNOS: Final[frozenset[int]] = frozenset({errno.ELOOP, errno.EMLINK})
_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)


class ArtifactKind(StrEnum):
    """The closed set of artifact categories recorded in the ``artifacts.kind`` column."""

    WEIGHTS = "weights"
    TENSOR = "tensor"
    ADAPTER = "adapter"
    MANIFEST = "manifest"
    REPORT = "report"
    FIGURE = "figure"
    BUNDLE = "bundle"
    PUBLIC_KEY = "public_key"
    DATASET = "dataset"


class ArtifactIntegrityError(IntegrityError):
    """Stored bytes do not match their content digest.

    The classification is carried on the error so a single exception handler can append exactly
    one ``HIGH``/``ARTIFACT_CORRUPTION`` security event (AC-05) without the storage layer depending
    on the forensics module.
    """

    code = "jc.integrity.artifact_corrupted"
    http_status = 422
    title = "Artifact Integrity Mismatch"
    category: ClassVar[str] = "ARTIFACT_CORRUPTION"
    severity: ClassVar[str] = "HIGH"

    def __init__(self, message: str, details: Mapping[str, Any] | None = None) -> None:
        merged: dict[str, Any] = dict(details or {})
        merged.setdefault("category", self.category)
        merged.setdefault("severity", self.severity)
        super().__init__(message, merged)


class PathResolutionError(ValidationFailure):
    """An artifact reference is not a bare digest or resolves outside the store root.

    Mapped to HTTP 400, the status the edge-case matrix in `SPEC.md` section 5 assigns to path
    traversal attempts.
    """

    code = "jc.artifact.path_rejected"
    http_status = 400
    title = "Artifact Path Rejected"


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """Immutable reference to one stored blob.

    Attributes:
        hash: Lowercase SHA-256 hex digest; the artifact identity.
        kind: One of :class:`ArtifactKind`.
        media_type: Lowercase RFC 6838 media type (``application/x-safetensors``).
        size_bytes: Exact byte count, ``1 <= size_bytes <= MAX_ARTIFACT_BYTES``.
        path: POSIX path relative to the store root (``ab/cd/<sha256>``), never absolute.
        created_at: Timezone-aware UTC instant derived from the stored file's mtime.
    """

    hash: str
    kind: ArtifactKind
    media_type: str
    size_bytes: int
    path: str
    created_at: datetime

    def __post_init__(self) -> None:
        digest = _require_digest(self.hash, field="hash")
        kind = _coerce_kind(self.kind)
        media_type = _validate_media_type(self.media_type)
        size = self.size_bytes
        if isinstance(size, bool) or not isinstance(size, int):
            raise ValidationFailure(
                "artifact size must be an integer number of bytes",
                {"field": "size_bytes", "value_type": type(size).__name__},
            )
        if size < 1 or size > MAX_ARTIFACT_BYTES:
            raise ValidationFailure(
                "artifact size is outside the permitted range",
                {"field": "size_bytes", "size_bytes": size, "limit_bytes": MAX_ARTIFACT_BYTES},
            )
        expected_path = _sharded_path(digest)
        if self.path != expected_path:
            raise ValidationFailure(
                "artifact path must be the sharded relative path for its digest",
                {"field": "path", "expected": expected_path},
            )
        created_at = self.created_at
        if (
            not isinstance(created_at, datetime)
            or created_at.tzinfo is None
            or created_at.utcoffset() is None
        ):
            raise ValidationFailure(
                "artifact creation timestamp must be timezone-aware",
                {"field": "created_at"},
            )
        object.__setattr__(self, "hash", digest)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "media_type", media_type)
        object.__setattr__(self, "created_at", created_at.astimezone(UTC))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready representation (enum and timestamp flattened to strings)."""
        return {
            "hash": self.hash,
            "kind": self.kind.value,
            "media_type": self.media_type,
            "size_bytes": self.size_bytes,
            "path": self.path,
            "created_at": self.created_at.isoformat(),
        }


class ArtifactStore:
    """Write-once, content-addressed blob store rooted at a real directory.

    Args:
        root: Absolute, already-normalized directory. It must not be a symlink and is created
            (mode ``0o700``) when absent.
        max_bytes: Per-artifact size ceiling; must be in ``(0, MAX_ARTIFACT_BYTES]``.
        chunk_size: Streaming chunk in bytes; must be positive.
        clock: Injected clock used to stamp the stored file's mtime (see
            :attr:`ArtifactRef.created_at`).

    The store holds no open handles, so instances are cheap and safe to share.
    """

    __slots__ = ("_chunk_size", "_clock", "_max_bytes", "_root", "_tmp_dir")

    def __init__(
        self,
        root: Path,
        *,
        max_bytes: int = MAX_ARTIFACT_BYTES,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        clock: Clock | None = None,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise ValidationFailure(
                "max_bytes must be an integer",
                {"field": "max_bytes", "value_type": type(max_bytes).__name__},
            )
        if max_bytes < 1 or max_bytes > MAX_ARTIFACT_BYTES:
            raise ValidationFailure(
                "max_bytes must be positive and may only lower the hard limit",
                {
                    "field": "max_bytes",
                    "max_bytes": max_bytes,
                    "hard_limit_bytes": MAX_ARTIFACT_BYTES,
                },
            )
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise ValidationFailure(
                "chunk_size must be an integer",
                {"field": "chunk_size", "value_type": type(chunk_size).__name__},
            )
        if chunk_size < 1:
            raise ValidationFailure(
                "chunk_size must be a positive number of bytes",
                {"field": "chunk_size", "chunk_size": chunk_size},
            )
        self._root = _prepare_root(root)
        self._tmp_dir = self._root / ".tmp"
        _ensure_private_dir(self._tmp_dir)
        self._max_bytes = max_bytes
        self._chunk_size = chunk_size
        self._clock: Clock = SystemClock() if clock is None else clock

    @property
    def root(self) -> Path:
        """Resolved store root."""
        return self._root

    @property
    def max_bytes(self) -> int:
        """Effective per-artifact size ceiling."""
        return self._max_bytes

    @property
    def chunk_size(self) -> int:
        """Streaming chunk size in bytes."""
        return self._chunk_size

    def put_stream(
        self,
        stream: BinaryIO,
        *,
        kind: ArtifactKind | str,
        media_type: str,
        expected_hash: str | None = None,
    ) -> ArtifactRef:
        """Store the bytes read from ``stream`` and return their reference.

        Args:
            stream: Readable binary stream; consumed exactly once from its current position.
            kind: Artifact category.
            media_type: Lowercase media type recorded alongside the blob.
            expected_hash: Optional digest the producer already computed. A mismatch aborts the
                write, removes the temporary file and leaves no artifact.

        Returns:
            The committed (or pre-existing, when content is identical) reference.

        Raises:
            ValidationFailure: Empty content, malformed kind/media type/expected hash, or a stream
                that does not yield bytes.
            ResourceLimitError: The stream exceeds ``max_bytes``.
            ArtifactIntegrityError: ``expected_hash`` does not match the streamed digest.
            ConflictError: The digest path is occupied by different bytes (write-once).
            PathResolutionError: The destination path is a symlink or a non-regular file.
        """
        resolved_kind = _coerce_kind(kind)
        resolved_media_type = _validate_media_type(media_type)
        expected = (
            None if expected_hash is None else _require_digest(expected_hash, field="expected_hash")
        )
        if not callable(getattr(stream, "read", None)):
            raise ValidationFailure(
                "artifact source must be a readable binary stream",
                {"stream_type": type(stream).__name__},
            )

        descriptor, temp_name = tempfile.mkstemp(prefix="put-", suffix=".part", dir=self._tmp_dir)
        temp_path = Path(temp_name)
        try:
            with os.fdopen(descriptor, "wb") as sink:
                digest, size = self._drain(stream, sink)
                sink.flush()
                os.fsync(sink.fileno())
            if size == 0:
                raise ValidationFailure("artifact content is empty", {"kind": resolved_kind.value})
            if expected is not None and digest != expected:
                raise ArtifactIntegrityError(
                    "streamed content does not match the declared digest",
                    {
                        "expected_hash": expected,
                        "actual_hash": digest,
                        "size_bytes": size,
                    },
                )
            return self._commit(temp_path, digest, size, resolved_kind, resolved_media_type)
        finally:
            with contextlib.suppress(FileNotFoundError):
                temp_path.unlink()

    def put_bytes(
        self,
        data: bytes,
        *,
        kind: ArtifactKind | str,
        media_type: str,
        expected_hash: str | None = None,
    ) -> ArtifactRef:
        """Store an in-memory payload; identical to :meth:`put_stream` over a byte buffer."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ValidationFailure(
                "artifact payload must be bytes-like",
                {"field": "data", "value_type": type(data).__name__},
            )
        return self.put_stream(
            io.BytesIO(bytes(data)),
            kind=kind,
            media_type=media_type,
            expected_hash=expected_hash,
        )

    def open(self, ref_or_hash: ArtifactRef | str, *, verify: bool = True) -> BinaryIO:
        """Open a stored artifact for reading, optionally re-verifying its digest.

        The file is opened with ``O_NOFOLLOW`` when available, so a symlink planted at the shard
        path is rejected instead of followed. With ``verify=True`` the content is streamed once,
        compared against the reference digest, and the handle rewound; corruption therefore raises
        before any byte reaches the caller.

        Raises:
            PathResolutionError: Invalid reference, escape attempt or symlinked artifact.
            NotFoundError: No file exists for the digest.
            ArtifactIntegrityError: Stored bytes no longer match the digest.
        """
        digest = _digest_from_reference(ref_or_hash)
        path = self._resolve_digest(digest)
        handle = _open_nofollow(path, digest)
        try:
            if verify:
                actual = _digest_stream(handle, self._chunk_size)
                if actual != digest:
                    raise ArtifactIntegrityError(
                        "stored artifact bytes do not match their content digest",
                        {
                            "hash": digest,
                            "actual_hash": actual,
                            "relative_path": _sharded_path(digest),
                        },
                    )
                handle.seek(0)
            return handle
        except BaseException:
            handle.close()
            raise

    def read_bytes(self, ref_or_hash: ArtifactRef | str, *, verify: bool = True) -> bytes:
        """Read a whole artifact into memory after the same checks as :meth:`open`."""
        with self.open(ref_or_hash, verify=verify) as handle:
            return handle.read()

    def verify(self, hash: str) -> bool:  # noqa: A002 - public API name
        """Return whether the stored bytes still hash to ``hash``.

        Raises:
            PathResolutionError: Malformed reference or symlinked artifact.
            NotFoundError: No file exists for the digest.
        """
        digest = _validate_reference(hash)
        path = self._resolve_digest(digest)
        with _open_nofollow(path, digest) as handle:
            return _digest_stream(handle, self._chunk_size) == digest

    def exists(self, hash: str) -> bool:  # noqa: A002 - public API name
        """Return whether a regular, non-symlinked file exists for ``hash``.

        Raises:
            PathResolutionError: Malformed reference or symlinked artifact.
        """
        digest = _validate_reference(hash)
        try:
            self._resolve_digest(digest)
        except NotFoundError:
            return False
        return True

    def size(self, hash: str) -> int:  # noqa: A002 - public API name
        """Return the stored byte count.

        Raises:
            PathResolutionError: Malformed reference or symlinked artifact.
            NotFoundError: No file exists for the digest.
        """
        digest = _validate_reference(hash)
        path = self._resolve_digest(digest)
        return _stat_regular_file(path, reference=digest).st_size

    def relative_path(self, hash: str) -> str:  # noqa: A002 - public API name
        """Return the sharded POSIX path (``ab/cd/<sha256>``) for ``hash``.

        Raises:
            PathResolutionError: Malformed reference.
        """
        return _sharded_path(_validate_reference(hash))

    def resolve(self, hash: str) -> Path:  # noqa: A002 - public API name
        """Return the absolute path of a stored artifact, traversal-proof.

        The digest is validated *before* any filesystem access, the path is built only from the
        digest, and the result is checked to sit strictly below the store root and to be a regular
        file, not a symlink.

        Raises:
            PathResolutionError: Malformed reference, symlink component, or escape.
            NotFoundError: No file exists for the digest.
            ValidationFailure: The path exists but is not a regular file.
        """
        return self._resolve_digest(_validate_reference(hash))

    def _resolve_digest(self, digest: str) -> Path:
        """Resolve a reference that has *already* passed :func:`_validate_reference`."""
        relative = _sharded_path(digest)
        current = self._root
        for part in relative.split("/"):
            current = current / part
            if current.is_symlink():
                raise PathResolutionError(
                    "artifact path components must not be symlinks",
                    {"hash": digest, "component": part},
                )
        try:
            resolved = current.resolve(strict=True)
        except FileNotFoundError as exc:
            raise NotFoundError("artifact not found", {"hash": digest}) from exc
        except OSError as exc:
            raise PathResolutionError(
                "artifact path could not be resolved", {"hash": digest}
            ) from exc
        if self._root not in resolved.parents:
            raise PathResolutionError("artifact path escapes the store root", {"hash": digest})
        if resolved.is_symlink():
            raise PathResolutionError("artifact must not be a symlink", {"hash": digest})
        if not resolved.is_file():
            raise ValidationFailure("artifact path is not a regular file", {"hash": digest})
        return resolved

    def _drain(self, stream: BinaryIO, sink: BinaryIO) -> tuple[str, int]:
        """Stream ``stream`` into ``sink``, returning ``(sha256_hex, bytes_written)``."""
        digest = hashlib.sha256()
        total = 0
        while True:
            chunk = stream.read(self._chunk_size)
            if not chunk:
                break
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise ValidationFailure(
                    "artifact source returned non-bytes data",
                    {"chunk_type": type(chunk).__name__},
                )
            total += len(chunk)
            if total > self._max_bytes:
                raise ResourceLimitError(
                    "artifact exceeds the configured size limit",
                    {"limit_bytes": self._max_bytes, "written_bytes": total},
                )
            view = bytes(chunk)
            digest.update(view)
            sink.write(view)
        return digest.hexdigest(), total

    def _commit(
        self,
        temp_path: Path,
        digest: str,
        size: int,
        kind: ArtifactKind,
        media_type: str,
    ) -> ArtifactRef:
        """Atomically move a verified temporary file to its digest-named destination."""
        relative = _sharded_path(digest)
        final_path = self._root.joinpath(*relative.split("/"))
        _ensure_private_dir(final_path.parent)
        if final_path.exists() or final_path.is_symlink():
            if final_path.is_symlink() or not final_path.is_file():
                raise ConflictError(
                    "artifact destination is occupied by a non-regular entry",
                    {"hash": digest, "relative_path": relative},
                )
            existing = _stat_regular_file(final_path, reference=digest)
            existing_hash = _digest_file(final_path, digest, self._chunk_size)
            if existing.st_size == size and existing_hash == digest:
                # Write-once + content addressing: identical content is the same artifact.
                return self._build_ref(digest, kind, media_type, existing.st_size, final_path)
            raise ConflictError(
                "artifact already exists with different content",
                {
                    "hash": digest,
                    "existing_size_bytes": existing.st_size,
                    "existing_hash": existing_hash,
                    "declared_size_bytes": size,
                },
            )
        os.replace(temp_path, final_path)
        _sync_directory(final_path.parent)
        _stamp_mtime(final_path, self._clock.now())
        return self._build_ref(digest, kind, media_type, size, final_path)

    def _build_ref(
        self,
        digest: str,
        kind: ArtifactKind,
        media_type: str,
        size: int,
        path: Path,
    ) -> ArtifactRef:
        stored = _stat_regular_file(path, reference=digest)
        return ArtifactRef(
            hash=digest,
            kind=kind,
            media_type=media_type,
            size_bytes=size,
            path=_sharded_path(digest),
            created_at=_instant_from_ns(stored.st_mtime_ns),
        )


def _prepare_root(root: Path) -> Path:
    """Validate, create and return the real store root."""
    if not isinstance(root, Path):
        raise ValidationFailure(
            "artifact store root must be a pathlib.Path",
            {"root_type": type(root).__name__},
        )
    if not root.is_absolute():
        raise ValidationFailure("artifact store root must be an absolute path", {"root": str(root)})
    if root.is_symlink():
        raise PathResolutionError("artifact store root must not be a symlink", {"root": str(root)})
    normalized = Path(os.path.abspath(str(root)))
    resolved = root.resolve(strict=False)
    if resolved != normalized:
        raise PathResolutionError(
            "artifact store root must resolve to its normalized absolute path",
            {"root": str(root), "resolved": str(resolved)},
        )
    if resolved.exists() and not resolved.is_dir():
        raise ValidationFailure(
            "artifact store root exists and is not a directory", {"root": str(resolved)}
        )
    _ensure_private_dir(resolved)
    return resolved


def _ensure_private_dir(path: Path) -> None:
    """Create ``path`` as ``0o700``; mode is best-effort on filesystems without POSIX modes."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        path.chmod(0o700)


def _sharded_path(digest: str) -> str:
    """Return ``ab/cd/<sha256>`` for an already-validated digest."""
    return f"{digest[:2]}/{digest[2:4]}/{digest}"


def _require_digest(value: object, *, field: str) -> str:
    """Return ``value`` when it is exactly 64 lowercase hex characters."""
    if not isinstance(value, str):
        raise ValidationFailure(
            f"{field} must be a 64-character lowercase hexadecimal string",
            {"field": field, "value_type": type(value).__name__},
        )
    if _HASH_PATTERN.fullmatch(value) is None:
        raise ValidationFailure(
            f"{field} must be exactly 64 lowercase hexadecimal characters",
            {"field": field, "value": _redact(value)},
        )
    return value


def _validate_reference(value: object) -> str:
    """Validate an external artifact reference, rejecting anything that is not a bare digest."""
    if isinstance(value, ArtifactRef):
        return _require_digest(value.hash, field="hash")
    if not isinstance(value, str) or _HASH_PATTERN.fullmatch(value) is None:
        raise PathResolutionError(
            "artifact reference must be exactly 64 lowercase hexadecimal characters",
            {"reference": _redact(value)},
        )
    return value


def _digest_from_reference(value: ArtifactRef | str) -> str:
    return _validate_reference(value)


def _redact(value: object) -> str:
    """Bound and escape untrusted input before it enters an error payload."""
    if isinstance(value, str):
        return value[:64].encode("ascii", "backslashreplace").decode("ascii")
    return type(value).__name__


def _coerce_kind(value: object) -> ArtifactKind:
    """Accept an :class:`ArtifactKind` or its string value, rejecting anything else."""
    if isinstance(value, ArtifactKind):
        return value
    if isinstance(value, str):
        try:
            return ArtifactKind(value)
        except ValueError as exc:
            raise ValidationFailure(
                "unknown artifact kind",
                {"kind": _redact(value), "allowed": [member.value for member in ArtifactKind]},
            ) from exc
    raise ValidationFailure(
        "artifact kind must be an ArtifactKind or its string value",
        {"value_type": type(value).__name__},
    )


def _validate_media_type(value: object) -> str:
    """Validate a lowercase RFC 6838 media type against the ``artifacts.media_type`` width."""
    if not isinstance(value, str) or not value:
        raise ValidationFailure(
            "media_type must be a non-empty lowercase media type",
            {"field": "media_type", "value_type": type(value).__name__},
        )
    if len(value) > _MEDIA_TYPE_MAX_LENGTH:
        raise ValidationFailure(
            "media_type exceeds the 64-character column width",
            {"field": "media_type", "length": len(value), "max_length": _MEDIA_TYPE_MAX_LENGTH},
        )
    if _MEDIA_TYPE_PATTERN.fullmatch(value) is None:
        raise ValidationFailure(
            "media_type must be a lowercase type/subtype token",
            {"field": "media_type", "value": _redact(value)},
        )
    return value


def _open_nofollow(path: Path, digest: str) -> BinaryIO:
    """Open ``path`` read-only without following a symlink where the platform allows it."""
    flags = os.O_RDONLY | _CLOEXEC_FLAG | _NOFOLLOW_FLAG
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError as exc:
        raise NotFoundError("artifact not found", {"hash": digest}) from exc
    except OSError as exc:
        if exc.errno in _SYMLINK_ERRNOS:
            raise PathResolutionError("artifact must not be a symlink", {"hash": digest}) from exc
        raise ValidationFailure(
            "artifact could not be opened", {"hash": digest, "errno": exc.errno}
        ) from exc
    try:
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def _digest_stream(stream: BinaryIO, chunk_size: int) -> str:
    """Return the SHA-256 hex digest of a binary stream without loading it fully."""
    digest = hashlib.sha256()
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def _digest_file(path: Path, digest: str, chunk_size: int) -> str:
    """Hash a stored file without following symlinks."""
    with _open_nofollow(path, digest) as handle:
        return _digest_stream(handle, chunk_size)


def _stat_regular_file(path: Path, *, reference: str) -> os.stat_result:
    """``stat`` without following symlinks, requiring a regular file."""
    try:
        info = os.stat(path, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise NotFoundError("artifact not found", {"hash": reference}) from exc
    except OSError as exc:
        raise ValidationFailure(
            "artifact could not be inspected", {"hash": reference, "errno": exc.errno}
        ) from exc
    if stat_module.S_ISLNK(info.st_mode):
        raise PathResolutionError("artifact must not be a symlink", {"hash": reference})
    if not stat_module.S_ISREG(info.st_mode):
        raise ValidationFailure("artifact path is not a regular file", {"hash": reference})
    return info


def _instant_from_ns(nanoseconds: int) -> datetime:
    """Convert a filesystem ``st_mtime_ns`` value to a timezone-aware UTC instant."""
    seconds, remainder = divmod(nanoseconds, 1_000_000_000)
    return datetime.fromtimestamp(seconds, tz=UTC).replace(microsecond=remainder // 1000)


def _stamp_mtime(path: Path, instant: datetime) -> None:
    """Set the stored file's mtime to ``instant`` so references are reproducible.

    Best-effort: filesystems with coarse or read-only timestamps keep their own value, and the
    reference is always derived from the file that is actually on disk.
    """
    delta = instant.astimezone(UTC) - _EPOCH
    total_ns = (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000
    with contextlib.suppress(OSError):
        os.utime(path, ns=(total_ns, total_ns))


def _sync_directory(directory: Path) -> None:
    """Best-effort directory fsync so an atomic replace survives a crash."""
    flags = os.O_RDONLY | _CLOEXEC_FLAG
    with contextlib.suppress(OSError):
        descriptor = os.open(directory, flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
