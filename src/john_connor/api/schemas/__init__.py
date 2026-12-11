"""Public schema surface of the local API.

Importing this package exposes the request/response models without importing the routes, so a test
or an external client can validate documents without constructing the application.
"""

from __future__ import annotations

from john_connor.api.schemas.common import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    ErrorDetail,
    ErrorEnvelope,
    Meta,
    PaginationQuery,
)
from john_connor.api.schemas.config import (
    CONFIG_SCHEMA_VERSION,
    ConfigResponse,
    ResourceLimits,
)
from john_connor.api.schemas.health import HealthResponse, MigrationHealth
from john_connor.api.schemas.models import (
    FingerprintResponse,
    IngestRequest,
    ModelListResponse,
    ModelResponse,
)

__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "DEFAULT_PAGE_LIMIT",
    "MAX_PAGE_LIMIT",
    "ConfigResponse",
    "ErrorDetail",
    "ErrorEnvelope",
    "FingerprintResponse",
    "HealthResponse",
    "IngestRequest",
    "Meta",
    "MigrationHealth",
    "ModelListResponse",
    "ModelResponse",
    "PaginationQuery",
    "ResourceLimits",
]
