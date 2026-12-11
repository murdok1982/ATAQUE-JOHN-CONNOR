"""Registry schemas: model list/detail projections, fingerprints and ingest requests.

The response models are pure projections of :class:`john_connor.models.entities.ModelRecord`; they
add no facts and invent none. ``ModelResponse.from_record`` is the only mapping, so a new column can
never appear on the wire without an explicit schema change (``SPEC.md REQ-40``: handlers contain no
business logic).

``IngestRequest`` is validated at the HTTP boundary before the registry is entered: the path is
bounded, the optional name must already be a registry slug, and notes are bounded and free of
control characters. The registry re-validates the same facts - defence in depth, not duplication of
policy, because the registry is also called from the CLI.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from john_connor.api.schemas.common import Meta, PaginationQuery
from john_connor.models.entities import (
    MAX_NOTES_LENGTH,
    MAX_SOURCE_PATH_LENGTH,
    SLUG_PATTERN,
    ModelRecord,
)

__all__ = [
    "FingerprintResponse",
    "IngestRequest",
    "ModelListResponse",
    "ModelResponse",
    "ModelsQuery",
]

#: Anchored slug pattern: an unanchored ``pattern`` in Pydantic uses search semantics and would
#: accept ``abcDEF`` by matching its lowercase prefix.
_SLUG_FULL: Final[re.Pattern[str]] = re.compile(f"^{SLUG_PATTERN}$")
_SLUG_PATTERN_FULL: Final[str] = f"^{SLUG_PATTERN}$"

#: Control characters other than newline and tab are refused in free-form notes.
_PRINTABLE_MIN_CODE_POINT: Final[int] = 32


def _closed() -> ConfigDict:
    """Return the shared read-only configuration for response value objects."""
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class ModelResponse(BaseModel):
    """Wire projection of one registered checkpoint."""

    model_config = _closed()

    id: str
    name: str
    family: str
    architecture: str
    param_count: int = Field(ge=1)
    tensor_count: int = Field(ge=1)
    hidden_size: int = Field(ge=1)
    num_layers: int = Field(ge=1)
    vocab_size: int = Field(ge=1)
    dtype: str
    provenance_status: str
    weights_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime

    @classmethod
    def from_record(cls, record: ModelRecord) -> ModelResponse:
        """Project a domain record; this is the only conversion used by the routes."""
        return cls(
            id=record.id,
            name=record.name,
            family=record.architecture.family,
            architecture=record.architecture.architecture,
            param_count=record.fingerprint.param_count,
            tensor_count=record.fingerprint.tensor_count,
            hidden_size=record.architecture.hidden_size,
            num_layers=record.architecture.num_layers,
            vocab_size=record.architecture.vocab_size,
            dtype=record.architecture.dtype.value,
            provenance_status=record.provenance_status.value,
            weights_digest=record.fingerprint.weights_digest,
            config_digest=record.fingerprint.config_digest,
            created_at=record.created_at,
        )


class ModelsQuery(PaginationQuery):
    """Query parameters of ``GET /api/v1/models``: the shared page bounds plus the filter.

    ``PaginationQuery`` is closed (``extra="forbid"``), so the optional provenance filter must be a
    declared field of the model the route binds: FastAPI passes the whole query string to it, and an
    undeclared parameter must be rejected rather than ignored.
    """

    provenance: str | None = Field(default=None, min_length=1, max_length=16)


class ModelListResponse(BaseModel):
    """One page of registry records plus its pagination metadata."""

    model_config = _closed()

    data: list[ModelResponse]
    meta: Meta


class FingerprintResponse(BaseModel):
    """Content identity and measured architecture facts of one registered checkpoint."""

    model_config = _closed()

    model_id: str
    weights_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    param_count: int = Field(ge=1)
    tensor_count: int = Field(ge=1)
    file_size_bytes: int = Field(ge=1)
    architecture: dict[str, Any]

    @classmethod
    def from_record(cls, record: ModelRecord) -> FingerprintResponse:
        """Project the fingerprint carried by a domain record."""
        return cls(
            model_id=record.id,
            weights_digest=record.fingerprint.weights_digest,
            config_digest=record.fingerprint.config_digest,
            param_count=record.fingerprint.param_count,
            tensor_count=record.fingerprint.tensor_count,
            file_size_bytes=record.fingerprint.file_size_bytes,
            architecture=record.architecture.model_dump(mode="json"),
        )


class IngestRequest(BaseModel):
    """Request body for ``POST /api/v1/models/ingest``."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    path: str = Field(min_length=1, max_length=MAX_SOURCE_PATH_LENGTH)
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=_SLUG_PATTERN_FULL,
    )
    notes: str | None = Field(default=None, max_length=MAX_NOTES_LENGTH)

    @field_validator("path")
    @classmethod
    def _check_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("path must not be blank")
        if "\x00" in value:
            raise ValueError("path must not contain NUL characters")
        if any(
            ord(character) < _PRINTABLE_MIN_CODE_POINT and character not in "\n\t"
            for character in value
        ):
            raise ValueError("path must not contain control characters")
        return value

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str | None) -> str | None:
        if value is not None and _SLUG_FULL.fullmatch(value) is None:
            raise ValueError(f"name must match {SLUG_PATTERN}")
        return value

    @field_validator("notes")
    @classmethod
    def _check_notes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value:
            raise ValueError("notes must not contain NUL characters")
        if any(
            ord(character) < _PRINTABLE_MIN_CODE_POINT and character not in "\n\t"
            for character in value
        ):
            raise ValueError("notes must not contain control characters other than newline and tab")
        return value
