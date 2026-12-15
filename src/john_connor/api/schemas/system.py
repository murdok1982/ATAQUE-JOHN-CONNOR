"""System introspection schema (``GET /api/v1/system``)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["SystemResponse"]


def _closed() -> ConfigDict:
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class SystemResponse(BaseModel):
    """Read-only host and runtime summary (no secrets, no filesystem paths)."""

    model_config = _closed()

    version: str
    profile: Literal["cpu", "low-memory"]
    offline_mode: bool
    os: str = Field(min_length=1, max_length=64)
    kernel: str = Field(min_length=1, max_length=128)
    machine: str = Field(min_length=1, max_length=64)
    python_version: str = Field(min_length=1, max_length=32)
    database: Literal["healthy", "unavailable"]
    models_registered: int = Field(ge=0)
    schema_version: int = Field(ge=1)
    captured_at: datetime
