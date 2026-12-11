"""Cross-cutting Pydantic v2 schemas: pagination, page metadata and the error envelope.

Every model here is a *closed* schema (``extra="forbid"``): an unknown field in a request body is a
422, never a silently dropped value, and the generated OpenAPI document therefore describes the
complete contract. Read-only value objects are frozen so a handler cannot mutate a response that
has already been validated.

The error envelope is the single wire shape of every failure (``SPEC.md REQ-42``)::

    {"error": {"code": "...", "message": "...", "request_id": "...", "details": {...}?}}

``details`` is only emitted for 400/422, where it carries field-level context an operator can act
on. It is never emitted for 403/404/409/5xx, so an error cannot be used as an oracle for paths,
SQL, versions or secret material.
"""

from __future__ import annotations

from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "DEFAULT_PAGE_LIMIT",
    "MAX_PAGE_LIMIT",
    "ErrorDetail",
    "ErrorEnvelope",
    "Meta",
    "PaginationQuery",
]

#: Page size used when the client omits ``limit`` (``ARCHITECTURE.md §4``).
DEFAULT_PAGE_LIMIT: Final[int] = 50

#: Hard page-size ceiling; the repositories enforce the same bound.
MAX_PAGE_LIMIT: Final[int] = 500


def _closed() -> ConfigDict:
    """Return the shared read-only configuration for response value objects."""
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class PaginationQuery(BaseModel):
    """Validated ``limit``/``offset`` query pair shared by every paginated endpoint."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    limit: int = Field(default=DEFAULT_PAGE_LIMIT, ge=1, le=MAX_PAGE_LIMIT)
    offset: int = Field(default=0, ge=0)


class Meta(BaseModel):
    """Page metadata returned alongside a ``data`` array."""

    model_config = _closed()

    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=MAX_PAGE_LIMIT)
    offset: int = Field(ge=0)


class ErrorDetail(BaseModel):
    """The body of one error envelope."""

    model_config = _closed()

    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=512)
    request_id: str = Field(min_length=1, max_length=64)
    details: dict[str, Any] | None = None


class ErrorEnvelope(BaseModel):
    """The single error document returned by every non-2xx response."""

    model_config = _closed()

    error: ErrorDetail
