"""Forensics wire schemas: export requests, bundle metadata and offline verification."""

from __future__ import annotations

from datetime import datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "BUNDLE_ID_PATTERN",
    "BundleExportRequest",
    "BundleExportResponse",
    "BundleMetadataResponse",
    "BundleVerifyRequest",
    "BundleVerifyResponse",
]

BUNDLE_ID_PATTERN: Final[str] = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"


def _closed() -> ConfigDict:
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class BundleExportRequest(BaseModel):
    """Optional inclusive time window for the exported audit entries."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    since: datetime | None = None
    until: datetime | None = None


class BundleExportResponse(BaseModel):
    """Result of writing one immutable evidence bundle."""

    model_config = _closed()

    bundle_id: str = Field(pattern=BUNDLE_ID_PATTERN)
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    audit_count: int = Field(ge=0)
    event_count: int = Field(ge=0)
    created_at: datetime


class BundleMetadataResponse(BaseModel):
    """Manifest metadata returned by ``GET /forensics/bundles/{bundle_id}``."""

    model_config = _closed()

    bundle_id: str = Field(pattern=BUNDLE_ID_PATTERN)
    bundle_version: str
    created_at: datetime
    exported_by: str
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    audit_count: int = Field(ge=0)
    event_count: int = Field(ge=0)
    audit_first_seq: int | None = None
    limitation: str


class BundleVerifyRequest(BaseModel):
    """Verify one locally exported bundle by id (never by arbitrary filesystem path)."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    bundle_id: str = Field(pattern=BUNDLE_ID_PATTERN)


class BundleVerifyResponse(BaseModel):
    """Offline bundle verification result."""

    model_config = _closed()

    bundle_id: str = Field(pattern=BUNDLE_ID_PATTERN)
    valid: bool
    reason: str
    first_invalid_seq: int | None = None
    audit_count: int = Field(ge=0)
    event_count: int = Field(ge=0)
    manifest_hash: str | None = None
    payload_hash: str | None = None
