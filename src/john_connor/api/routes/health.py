"""``GET /api/v1/health``: database reachability, registry size and schema version.

The probe answers 200 only when all three facts hold: SQLite answers a round trip, the registry
can count its rows, and the applied schema version is the one this build expects. Anything else
is a 503 with the same JSON shape, so a supervisor sees a truthful ``degraded`` state instead of
a green light on an unusable evidence store.

The handler performs no business logic: it asks the injected database, registry and migration runner
for their state and projects the answer. ``GET /health`` requires the ``auditor`` capability like
every read, and is rate limited like every other path.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from john_connor import __version__
from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.common import ErrorEnvelope
from john_connor.api.schemas.health import (
    DATABASE_HEALTHY,
    DATABASE_UNAVAILABLE,
    HealthResponse,
    MigrationHealth,
)
from john_connor.bootstrap import ServiceContainer
from john_connor.core.errors import JCError
from john_connor.storage.migrations import MigrationRunner

__all__ = ["router"]

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorEnvelope,
            "description": "The evidence store is unreachable or the schema is not current.",
        }
    },
    summary="Liveness and readiness of the local evidence store.",
)
def health(
    response: Response,
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> HealthResponse:
    """Report database reachability, registered model count and schema version."""
    settings = container.settings
    database_ok = container.database.is_healthy()
    models_total = 0
    registry_ok = False
    migration = MigrationHealth(
        current=0,
        latest=settings.schema_version,
        up_to_date=False,
    )

    if database_ok:
        try:
            _, models_total = container.registry.list_models(limit=1, offset=0)
            migration_status = MigrationRunner(container.database).status()
            migration = MigrationHealth(
                current=migration_status.current,
                latest=migration_status.latest,
                up_to_date=migration_status.is_up_to_date,
            )
            registry_ok = True
        except JCError:
            # A typed storage failure is a readiness failure, not an internal error: the probe must
            # report it as 503 instead of escalating it to the catch-all 500 envelope.
            registry_ok = False

    ready = database_ok and registry_ok and migration.up_to_date
    payload = HealthResponse(
        status="ok" if ready else "degraded",
        version=__version__,
        database=DATABASE_HEALTHY if database_ok else DATABASE_UNAVAILABLE,
        models=models_total,
        migration=migration,
    )
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return payload
