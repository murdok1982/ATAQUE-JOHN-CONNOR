"""HTTP edge hardening: security headers, request ids, loopback guard and rate limiting.

The local instrument has no authentication by design (``ARCHITECTURE.md §6``): the boundary is the
loopback interface, the OS permission bits on the data root, and the capability headers resolved
server-side. These four ASGI middlewares implement the parts of that boundary the process itself can
enforce:

``SecurityHeadersMiddleware``
    Every HTTP response - including 4xx/5xx and framework errors - carries ``nosniff``,
    ``X-Frame-Options: DENY``, ``Referrer-Policy: no-referrer``, a deny-all CSP, ``no-store`` and a
    closed ``Permissions-Policy``. The API serves JSON only, so ``default-src 'none'`` is both the
    strictest possible policy and the correct one. (The dashboard milestone serves its own document
    and will declare its own policy; see ``ARCHITECTURE.md §5``.)

``RequestIdMiddleware``
    Generates a server-side correlation id per request, binds it for structured logging and returns
    it as ``X-Request-ID``. A client-supplied header is never trusted or echoed, so a caller cannot
    forge audit correlation.

``LoopbackGuardMiddleware``
    Denies requests whose peer address is not ``127.0.0.1``/``::1`` unless the operator explicitly
    set ``JC_ALLOW_NON_LOOPBACK=1``. This is the runtime half of the loopback-only contract: the
    settings validator refuses a non-loopback bind without the opt-in, and this guard refuses a
    non-loopback peer even when the process is reachable. There is no header or proxy header that
    can widen it.

``RateLimitMiddleware``
    A per-client sliding window over ``rate_limit_per_minute`` requests. It is in-process and
    thread-safe (handlers run in a worker pool), applies uniformly to every path - including
    ``/health``, so the probe cannot be used to bypass the budget - and answers 429 with a numeric
    ``Retry-After``.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Mapping
from typing import Final

from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from john_connor.api.errors import (
    NonLoopbackError,
    RateLimitExceededError,
    build_error_payload,
    request_id_of,
)
from john_connor.core.logging import new_request_id, request_id_var

__all__ = [
    "LOOPBACK_PEERS",
    "RETRY_AFTER_SECONDS",
    "LoopbackGuardMiddleware",
    "RateLimitMiddleware",
    "RequestIdMiddleware",
    "SecurityHeadersMiddleware",
]

#: Peer addresses considered local. ``localhost`` is a name, never a peer address, so it is absent.
LOOPBACK_PEERS: Final[frozenset[str]] = frozenset({"127.0.0.1", "::1"})

#: ``Retry-After`` advertised with a 429; equals the sliding-window width in whole seconds.
RETRY_AFTER_SECONDS: Final[int] = 60

_WINDOW_SECONDS: Final[float] = 60.0

#: Header applied to every response (name, value), in a deterministic order.
_SECURITY_HEADERS: Final[tuple[tuple[str, str], ...]] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"),
    ("Cache-Control", "no-store"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
)

#: Bounded number of distinct clients kept in the limiter before stale buckets are pruned.
_MAX_TRACKED_CLIENTS: Final[int] = 4_096


def _client_key(scope: Scope) -> str:
    """Return a stable per-client key for rate limiting (the resolved peer address)."""
    client = scope.get("client")
    if isinstance(client, (tuple, list)) and client and isinstance(client[0], str) and client[0]:
        return client[0]
    return "unknown"


def _peer_host(scope: Scope) -> str | None:
    """Return the peer address of an ASGI scope, or ``None`` when it is absent."""
    client = scope.get("client")
    if isinstance(client, (tuple, list)) and client and isinstance(client[0], str) and client[0]:
        return client[0]
    return None


class SecurityHeadersMiddleware:
    """Attach the hardened header set to every HTTP response."""

    __slots__ = ("_app",)

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in _SECURITY_HEADERS:
                    headers[name] = value
            await send(message)

        await self._app(scope, receive, send_with_headers)


class RequestIdMiddleware:
    """Assign a server-generated correlation id to the request and the response."""

    __slots__ = ("_app",)

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        request_id = new_request_id()
        state = scope.get("state")
        if not isinstance(state, dict):
            state = {}
            scope["state"] = state
        state["request_id"] = request_id
        token = request_id_var.set(request_id)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            await self._app(scope, receive, send_with_request_id)
        finally:
            request_id_var.reset(token)


class LoopbackGuardMiddleware:
    """Reject requests whose peer is not a loopback address unless explicitly allowed."""

    __slots__ = ("_allow_non_loopback", "_app")

    def __init__(self, app: ASGIApp, *, allow_non_loopback: bool) -> None:
        self._app = app
        self._allow_non_loopback = allow_non_loopback

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._allow_non_loopback:
            await self._app(scope, receive, send)
            return

        if _peer_host(scope) in LOOPBACK_PEERS:
            await self._app(scope, receive, send)
            return

        rejection = NonLoopbackError(
            "request rejected: the API only accepts loopback clients",
            {"client": _peer_host(scope)},
            severity="HIGH",
        )
        response = JSONResponse(
            status_code=rejection.http_status,
            content=build_error_payload(
                rejection.code,
                rejection.message,
                request_id_of(scope),
            ),
        )
        await response(scope, receive, send)


class RateLimitMiddleware:
    """Per-client sliding-window limiter with a numeric ``Retry-After`` on rejection."""

    __slots__ = ("_app", "_hits", "_limit", "_lock", "_window_seconds")

    def __init__(
        self,
        app: ASGIApp,
        *,
        limit: int,
        window_seconds: float = _WINDOW_SECONDS,
    ) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("rate limit must be a positive integer")
        if window_seconds <= 0:
            raise ValueError("rate-limit window must be positive")
        self._app = app
        self._limit = limit
        self._window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _admit(self, client: str, now: float) -> bool:
        """Record one hit for ``client`` and return whether it is within budget."""
        cutoff = now - self._window_seconds
        with self._lock:
            if len(self._hits) > _MAX_TRACKED_CLIENTS:
                self._prune(cutoff)
            hits = self._hits.get(client)
            if hits is None:
                hits = deque()
                self._hits[client] = hits
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self._limit:
                return False
            hits.append(now)
            return True

    def _prune(self, cutoff: float) -> None:
        """Drop buckets whose last hit is outside the window (caller holds the lock)."""
        stale = [client for client, hits in self._hits.items() if not hits or hits[-1] <= cutoff]
        for client in stale:
            del self._hits[client]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        if self._admit(_client_key(scope), time.monotonic()):
            await self._app(scope, receive, send)
            return

        rejection = RateLimitExceededError(
            "rate limit exceeded; retry after the advertised interval",
            {"window_seconds": int(self._window_seconds), "limit": self._limit},
        )
        response = JSONResponse(
            status_code=rejection.http_status,
            content=build_error_payload(
                rejection.code,
                rejection.message,
                request_id_of(scope),
            ),
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )
        await response(scope, receive, send)


def header_map() -> Mapping[str, str]:
    """Expose the enforced headers read-only, for documentation and contract tests."""
    return dict(_SECURITY_HEADERS)
