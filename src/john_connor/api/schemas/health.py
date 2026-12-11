"""Health probe schemas (``GET /api/v1/health``).

The probe is deliberately explicit about *what* succeeded: a single boolean would let an operator
believe the evidence store is usable when only the SQLite handle answered. ``database``,
``models`` and ``migration`` are therefore separate facts, and the endpoint answers 503 when any of
them is not usable.
"""

from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["DatabaseHealth", "HealthResponse", "MigrationHealth", "StatusHealth"]

DatabaseHealth = Literal["healthy", "unavailable"]
StatusHealth = Literal["ok", "degraded"]

#: ``database`` value when a round trip to SQLite succeeded.
DATABASE_HEALTHY: Final[DatabaseHealth] = "healthy"

#: ``database`` value when the evidence store could not be reached.
DATABASE_UNAVAILABLE: Final[DatabaseHealth] = "unavailable"


class MigrationHealth(BaseModel):
    """Forward-only schema version currently applied versus the version this build expects."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    current: int = Field(ge=0)
    latest: int = Field(ge=0)
    up_to_date: bool


class HealthResponse(BaseModel):
    """Health document: version, database reachability, registry size and schema version."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    status: StatusHealth
    version: str = Field(min_length=1, max_length=32)
    database: DatabaseHealth
    models: int = Field(ge=0)
    migration: MigrationHealth
