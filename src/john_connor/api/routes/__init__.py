"""API router assembly: one versioned prefix and every route module.

The application mounts exactly one router at ``/api/v1``. Keeping the prefix here (instead of in
each module) means a new route module cannot drift to a second version or an unversioned path.
"""

from __future__ import annotations

from fastapi import APIRouter

from john_connor.api.routes import adapters, benchmarks, config, health, latent, protocol, registry

__all__ = ["API_PREFIX", "build_api_router"]

#: The only public API prefix (``ARCHITECTURE.md §4``).
API_PREFIX = "/api/v1"


def build_api_router() -> APIRouter:
    """Return the versioned router with every route module included."""
    router = APIRouter(prefix=API_PREFIX)
    router.include_router(health.router)
    router.include_router(config.router)
    router.include_router(registry.router)
    router.include_router(adapters.router)
    router.include_router(latent.router)
    router.include_router(protocol.router)
    router.include_router(benchmarks.router)
    return router
