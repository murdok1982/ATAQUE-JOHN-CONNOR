"""``GET /api/v1/system``: compact host/runtime summary without filesystem paths."""

from __future__ import annotations

import platform
import sys
from typing import Annotated

from fastapi import APIRouter, Depends

from john_connor import __version__
from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.system import SystemResponse
from john_connor.bootstrap import ServiceContainer

__all__ = ["router"]

router = APIRouter(tags=["system"])


@router.get(
    "/system",
    response_model=SystemResponse,
    summary="Host, runtime and storage summary (auditor).",
)
def system(
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> SystemResponse:
    """Project host facts and live storage readiness; no path or secret is exposed."""
    settings = container.settings
    healthy = container.database.is_healthy()
    models_total = 0
    if healthy:
        _, models_total = container.registry.list_models(limit=1, offset=0)
    return SystemResponse(
        version=__version__,
        profile=settings.profile,
        offline_mode=settings.offline_mode,
        os=f"{platform.system()} {platform.release()}".strip() or "unknown",
        kernel=platform.version()[:128] or "unknown",
        machine=platform.machine() or "unknown",
        python_version=platform.python_version() or sys.version.split()[0],
        database="healthy" if healthy else "unavailable",
        models_registered=models_total,
        schema_version=settings.schema_version,
        captured_at=container.clock.now(),
    )
