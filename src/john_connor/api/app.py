"""Application factory for the local API (``ARCHITECTURE.md §4``, ``ARCHITECTURE.md §6``).

The factory is the only place the HTTP adapter is wired:

* it **does not** read the environment when a container or settings are injected, so tests and
  embedding callers are deterministic;
* it builds the service graph exactly once, inside the ASGI lifespan, and disposes the database
  engine on shutdown - there is no module-level container and no hidden global state;
* it installs the single error boundary, the security-header stack, the request-id binder, the
  loopback guard and the rate limiter in a documented order;
* it exposes OpenAPI at ``/api/v1/openapi.json`` and mounts every route under ``/api/v1``.

Interactive documentation
-------------------------
FastAPI's ``/docs`` and ``/redoc`` pages are *not* part of an offline instrument's contract; they
are enabled only for the plain ``cpu`` profile with offline mode on (the only admissible
combination in v1), and disabled for the constrained ``low-memory`` profile. The document at
``/api/v1/openapi.json`` is always served, because it is the machine-readable contract consumed by
tests and tooling, while the HTML pages are a convenience. ``redoc`` is disabled unconditionally:
it loads a script from a CDN, which an offline runtime must never do.

Running it::

    uvicorn --factory john_connor.api.app:create_app --host 127.0.0.1 --port 8765

Middleware order (outermost first)
----------------------------------
``SecurityHeadersMiddleware`` -> ``RequestIdMiddleware`` -> ``ErrorBoundaryMiddleware`` ->
``RateLimitMiddleware`` -> ``LoopbackGuardMiddleware`` -> routes.

Headers are outermost so *every* response, including a 500 built by the error boundary, carries
the hardened header set. The request id is bound before the error boundary so a failure can be
correlated in the log and echoed in the envelope.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from john_connor import PROJECT_NAME, __version__
from john_connor.api.errors import ErrorBoundaryMiddleware, install_exception_handlers
from john_connor.api.routes import build_api_router
from john_connor.api.security import (
    HostOriginGuardMiddleware,
    LoopbackGuardMiddleware,
    RateLimitMiddleware,
    RequestIdMiddleware,
    SecurityHeadersMiddleware,
)
from john_connor.bootstrap import ServiceContainer, build_container
from john_connor.config.settings import JCSettings
from john_connor.core.errors import ConfigurationError

__all__ = ["DOCS_PROFILE", "OPENAPI_PATH", "create_app"]

#: OpenAPI document location, always served (machine-readable contract).
OPENAPI_PATH = "/api/v1/openapi.json"

#: Profile for which the interactive HTML documentation pages are enabled.
DOCS_PROFILE = "cpu"


def _resolve_settings(
    settings: JCSettings | None,
    container: ServiceContainer | None,
) -> JCSettings:
    """Return the settings to bind, refusing a container/settings mismatch.

    Raises:
        ConfigurationError: An injected container disagrees with explicitly injected settings, or
            settings cannot be loaded.
    """
    if container is not None:
        if settings is not None and container.settings != settings:
            raise ConfigurationError(
                "injected settings must be the settings the injected container was built with",
                {
                    "field": "settings",
                    "container_profile": container.settings.profile,
                    "settings_profile": settings.profile,
                },
            )
        return container.settings
    if settings is not None:
        return settings
    return JCSettings.load()


def _docs_enabled(settings: JCSettings) -> bool:
    """Return whether the interactive HTML documentation pages may be served."""
    return settings.profile == DOCS_PROFILE and settings.offline_mode


def create_app(
    *,
    settings: JCSettings | None = None,
    container: ServiceContainer | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Resolved configuration. When omitted, the injected container's settings are used;
            when both are omitted, :meth:`JCSettings.load` reads the environment once, here.
        container: Optional pre-built service graph (tests inject one to avoid environment reads).
            Its lifespan is still owned by the application: shutdown disposes it.

    Returns:
        A configured :class:`fastapi.FastAPI` instance. The container is created during startup and
        published on ``app.state.container`` for the dependency layer.

    Raises:
        ConfigurationError: Injected settings and container disagree.
    """
    resolved = _resolve_settings(settings, container)
    docs_enabled = _docs_enabled(resolved)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active = getattr(application.state, "container", None)
        if not isinstance(active, ServiceContainer):
            active = build_container(resolved)
            application.state.container = active
        try:
            yield
        finally:
            active.close()
            application.state.container = None

    app = FastAPI(
        title=PROJECT_NAME,
        version=__version__,
        lifespan=lifespan,
        openapi_url=OPENAPI_PATH,
        docs_url="/docs" if docs_enabled else None,
        redoc_url=None,
    )
    # Published eagerly for injected containers so a request works even if a caller forgets to run
    # the lifespan; an application-built container is assigned inside the lifespan instead.
    app.state.container = container

    # --- middleware (added innermost first; the last one added is the outermost) ---------------
    app.add_middleware(
        LoopbackGuardMiddleware,
        allow_non_loopback=resolved.allow_non_loopback,
    )
    app.add_middleware(
        RateLimitMiddleware,
        limit=resolved.rate_limit_per_minute,
    )
    app.add_middleware(HostOriginGuardMiddleware)
    app.add_middleware(ErrorBoundaryMiddleware)
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    install_exception_handlers(app)
    app.include_router(build_api_router())
    dashboard_dir = Path(__file__).resolve().parent.parent / "dashboard_static"
    app.mount("/", StaticFiles(directory=dashboard_dir, html=True), name="dashboard")
    return app
