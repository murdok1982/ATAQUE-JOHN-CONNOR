"""Local model registry, fingerprints, architecture detection and safe artifact loading."""

from __future__ import annotations

from typing import TYPE_CHECKING

from john_connor.models.entities import (
    ARCHITECTURE_NAME_PATTERN,
    MAX_MODEL_FILE_BYTES,
    SHA256_HEX_PATTERN,
    SLUG_PATTERN,
    ArchitectureSpec,
    DType,
    ModelFamily,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
    require_canonical_uuid,
    require_sha256_hex,
    require_slug,
    require_utc_datetime,
)

if TYPE_CHECKING:
    from john_connor.models.registry import ModelRegistry

__all__ = [
    "ARCHITECTURE_NAME_PATTERN",
    "MAX_MODEL_FILE_BYTES",
    "SHA256_HEX_PATTERN",
    "SLUG_PATTERN",
    "ArchitectureSpec",
    "DType",
    "ModelFamily",
    "ModelFingerprint",
    "ModelRecord",
    "ModelRegistry",
    "ProvenanceStatus",
    "SourceKind",
    "require_canonical_uuid",
    "require_sha256_hex",
    "require_slug",
    "require_utc_datetime",
]


def __getattr__(name: str) -> object:
    """Resolve the lazily exported registry service.

    ``ModelRegistry`` is imported on first access rather than at package import time: the registry
    service depends on the storage layer, which itself depends on the domain entities in this
    package. A module-level import here would make ``john_connor.storage.repositories`` the entry
    point of a circular import. The annotation-only import above keeps the name typed for callers
    and for static analysis.
    """
    if name == "ModelRegistry":
        from john_connor.models.registry import ModelRegistry  # noqa: PLC0415

        return ModelRegistry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
