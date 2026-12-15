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
from urllib.parse import urlsplit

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
    "ALLOWED_HOSTS",
    "LOOPBACK_PEERS",
    "MAX_REQUEST_BODY_BYTES",
    "RETRY_AFTER_SECONDS",
    "HostOriginGuardMiddleware",
    "LoopbackGuardMiddleware",
    "RateLimitMiddleware",
    "RequestIdMiddleware",
    "SecurityHeadersMiddleware",
]

#: Peer addresses considered local. ``localhost`` is a name, never a peer address, so it is absent.
LOOPBACK_PEERS: Final[frozenset[str]] = frozenset({"127.0.0.1", "::1"})

#: ``Retry-After`` advertised with a 429; equals the sliding-window width in whole seconds.
RETRY_AFTER_SECONDS: Final[int] = 60

#: Hard request-body ceiling (SPEC section 6.5: 8 MiB).
MAX_REQUEST_BODY_BYTES: Final[int] = 8 * 1024 * 1024

#: Hostnames accepted in the Host and Origin headers (loopback plus Starlette TestClient).
ALLOWED_HOSTS: Final[frozenset[str]] = frozenset(
    {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
)

_WINDOW_SECONDS: Final[float] = 60.0

#: Header applied to every response (name, value), in a deterministic order.
_SECURITY_HEADERS: Final[tuple[tuple[str, str], ...]] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    (
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
        "require-trusted-types-for 'script'",
    ),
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


def _split_host(value: str) -> str | None:  # noqa: PLR0911 - parser branches
    """Return the lower-cased hostname of a Host header value, or ``None`` when malformed."""
    candidate = value.strip().lower()
    if not candidate or "/" in candidate or "@" in candidate:
        return None
    if candidate.startswith("["):
        end = candidate.find("]")
        if end == -1:
            return None
        host = candidate[: end + 1]
        remainder = candidate[end + 1 :]
        if remainder and not (remainder.startswith(":") and remainder[1:].isdigit()):
            return None
        return host
    if candidate.count(":") == 1:
        host, port = candidate.split(":", 1)
        if not port.isdigit():
            return None
        return host or None
    if ":" in candidate:
        return None
    return candidate


def _origin_host(value: str) -> str | None:
    """Return the hostname of an Origin header value, or ``None`` when malformed/opaque."""
    candidate = value.strip()
    if candidate.lower() == "null":
        return None
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return None
    if (
        parts.scheme not in {"http", "https"}
        or not parts.netloc
        or parts.username
        or parts.password
    ):
        return None
    if parts.path not in {"", "/"} or parts.query or parts.fragment:
        return None
    host = parts.hostname
    if host is None:
        return None
    return f"[{host}]" if ":" in host else host.lower()


class HostOriginGuardMiddleware:
    """Reject DNS-rebinding Host headers, cross-site Origins and oversized declared bodies.

    The API is same-origin and local: only loopback hostnames (plus the in-process TestClient
    hostname) are accepted, an ``Origin`` header must name the same loopback origin, and a
    declared body above :data:`MAX_REQUEST_BODY_BYTES` is refused with ``413`` before parsing.
    There is no CORS header on any response, so browsers cannot make cross-origin reads.
    """

    __slots__ = ("_app",)

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        host = headers.get("host")
        if host is not None and _split_host(host) not in ALLOWED_HOSTS:
            await self._reject(
                scope, receive, send, 403, "jc.api.host_rejected", "host not allowed"
            )
            return
        origin = headers.get("origin")
        if origin is not None and _origin_host(origin) not in {
            item.strip("[]") for item in ALLOWED_HOSTS
        }:
            await self._reject(
                scope, receive, send, 403, "jc.api.origin_rejected", "origin not allowed"
            )
            return
        declared = headers.get("content-length")
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                await self._reject(
                    scope, receive, send, 400, "jc.api.bad_request", "invalid content-length"
                )
                return
            if length < 0 or length > MAX_REQUEST_BODY_BYTES:
                await self._reject(
                    scope,
                    receive,
                    send,
                    413,
                    "jc.api.payload_too_large",
                    "payload too large",
                )
                return
        await self._app(scope, receive, send)

    async def _reject(  # noqa: PLR0917 - ASGI helper mirrors send arguments
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        code: str,
        message: str,
    ) -> None:
        response = JSONResponse(
            status_code=status_code,
            content=build_error_payload(code, message, request_id_of(scope)),
        )
        await response(scope, receive, send)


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
