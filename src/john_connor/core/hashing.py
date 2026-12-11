"""Deterministic hashing and canonical JSON encoding.

Identity, integrity and audit records are all derived from these helpers, so they must be stable
across processes, hosts and Python versions: digests are lowercase SHA-256 hex, and the canonical
JSON encoding fixes key order, separators and UTF-8 encoding.

Floating point values are rejected outright. A binary float has no single portable textual form,
so an identity payload that cannot be reproduced byte-for-byte on another machine is not an
identity payload. Use integers or strings for every field that participates in a digest.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any, Final

from john_connor.core.errors import NotFoundError, ValidationFailure

DEFAULT_CHUNK_SIZE: Final[int] = 1 << 20
_SHA256_HEX_PATTERN: Final[str] = r"[0-9a-fA-F]{64}"


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return the lowercase SHA-256 hex digest of ``text`` encoded as UTF-8."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_stream(stream: IO[bytes], chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Return the SHA-256 hex digest of a binary stream, read in bounded chunks."""
    _validate_chunk_size(chunk_size)
    digest = hashlib.sha256()
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Return the SHA-256 hex digest of a file without loading it into memory.

    Raises:
        NotFoundError: When ``path`` does not exist.
        ValidationFailure: When ``chunk_size`` is not positive or ``path`` is a directory.
    """
    _validate_chunk_size(chunk_size)
    try:
        with path.open("rb") as handle:
            return sha256_stream(handle, chunk_size=chunk_size)
    except FileNotFoundError as exc:
        raise NotFoundError("file not found for hashing", {"path": str(path)}) from exc
    except IsADirectoryError as exc:
        raise ValidationFailure("path is a directory, not a file", {"path": str(path)}) from exc


def canonical_json_bytes(value: Any) -> bytes:
    """Encode ``value`` as canonical UTF-8 JSON with sorted keys and no whitespace.

    Raises:
        ValidationFailure: When ``value`` contains a float, a non-string mapping key, or a type
            outside ``dict``/``list``/``str``/``int``/``bool``/``None``.
    """
    normalized = _canonical_value(value, path="$")
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return encoded.encode("utf-8")


def canonical_digest(value: Any) -> str:
    """Return the SHA-256 hex digest of the canonical JSON encoding of ``value``."""
    return sha256_bytes(canonical_json_bytes(value))


def verify_digest(value: Any, expected: str) -> bool:
    """Constant-time check that ``value`` hashes to ``expected``.

    Malformed expectations (not 64 hex characters) are rejected as a failed verification rather
    than raising, so a verifier can never be tricked into accepting a non-digest.
    """
    if re.fullmatch(_SHA256_HEX_PATTERN, expected) is None:
        return False
    return hmac.compare_digest(canonical_digest(value), expected.lower())


def _validate_chunk_size(chunk_size: int) -> None:
    if chunk_size < 1:
        raise ValidationFailure(
            "chunk_size must be a positive number of bytes",
            {"chunk_size": chunk_size},
        )


def _canonical_value(value: Any, path: str) -> Any:
    """Validate ``value`` and return a JSON-primitive-only copy of it."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        raise ValidationFailure(
            "floating point values are forbidden in canonical identity payloads",
            {"path": path, "value_type": "float"},
        )
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValidationFailure(
                    "canonical JSON object keys must be strings",
                    {"path": path, "key_type": type(key).__name__},
                )
            normalized[key] = _canonical_value(item, path=f"{path}.{key}")
        return normalized
    if isinstance(value, list):
        return [_canonical_value(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    raise ValidationFailure(
        "unsupported value type in canonical payload",
        {"path": path, "value_type": type(value).__name__},
    )
