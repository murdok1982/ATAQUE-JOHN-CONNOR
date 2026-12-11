"""``GET /api/v1/config``: the redacted configuration this process is actually using.

The document is assembled from ``JCSettings.redacted_dict()`` and the injected loader's limits, so
it answers the operator's real question ("what is enforced right now?") without a second
configuration source. Paths are rendered as strings, a database URL's userinfo is masked defensively
by the settings object, and no key, token or credential field exists to leak.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.config import CONFIG_SCHEMA_VERSION, ConfigResponse, ResourceLimits
from john_connor.bootstrap import ServiceContainer

__all__ = ["router"]

router = APIRouter(tags=["config"])


@router.get(
    "/config",
    response_model=ConfigResponse,
    summary="Redacted runtime configuration and enforced resource limits.",
)
def config(
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> ConfigResponse:
    """Return the redacted settings snapshot plus the loader's hard header bounds."""
    settings = container.settings
    limits = container.loader.limits
    return ConfigResponse(
        schema_version=CONFIG_SCHEMA_VERSION,
        settings=settings.redacted_dict(),
        limits=ResourceLimits.from_values(
            rate_limit_per_minute=settings.rate_limit_per_minute,
            max_artifact_bytes=settings.max_artifact_bytes,
            max_tensor_bytes=limits.max_tensor_bytes,
            max_sequence_length=settings.max_sequence_length,
            max_batch_size=settings.max_batch_size,
            max_tensors=limits.max_tensors,
            max_rank=limits.max_rank,
            max_elements_per_tensor=limits.max_elements_per_tensor,
            allowed_dtypes=limits.allowed_dtypes,
            limits_version=limits.limits_version,
        ),
    )
