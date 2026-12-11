"""Single error boundary: typed domain errors, validation failures and no-leak 5xx responses.

Every failure that leaves the process has exactly one wire shape (``SPEC.md REQ-42``,
``ARCHITECTURE.md §4``)::

    {"error": {"code": "...", "message": "...", "request_id": "...", "details": {...}?}}

Mapping rules
-------------
* :class:`john_connor.core.errors.JCError` -> ``exc.http_status`` and ``exc.code``. ``details`` is
  attached only for 400/422, where field-level context is actionable; 403/404/409 and 5xx are
  opaque so an error cannot be used as an oracle.
* 5xx raised as a ``JCError`` is reported with the generic message ``internal error`` while the real
  message is logged locally with the request id.
* :class:`fastapi.exceptions.RequestValidationError` -> 422 with one entry per offending field,
  carrying only ``loc``, ``type`` and ``msg``. The rejected *input* is never echoed, so a secret in
  a malformed body cannot be reflected back.
* Unknown route / method -> the same envelope, with a stable code per status.
* Any other exception -> 500 ``jc.internal`` with a server-generated request id; the traceback stays
  in the local log.

The catch-all is enforced twice on purpose: :class:`ErrorBoundaryMiddleware` converts an escaping
exception into a response *inside* the header middleware stack (so even a 500 carries the security
headers), and :func:`install_exception_handlers` registers the equivalent ASGI-level handlers for
errors raised outside that boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any, Final

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from john_connor.core.errors import JCError, PolicyDenied, SecurityViolation, ValidationFailure
from john_connor.core.logging import get_logger, new_request_id

__all__ = [
    "DETAIL_STATUSES",
    "HTTP_ERROR_CODE",
    "INTERNAL_ERROR_CODE",
    "INTERNAL_ERROR_MESSAGE",
    "NON_LOOPBACK_CODE",
    "RATE_LIMITED_CODE",
    "ROLE_DENIED_CODE",
    "UNKNOWN_ROLE_CODE",
    "ErrorBoundaryMiddleware",
    "NonLoopbackError",
    "RateLimitExceededError",
    "RoleDeniedError",
    "UnknownRoleError",
    "build_error_payload",
    "install_exception_handlers",
    "request_id_of",
]

_LOGGER = get_logger("john_connor.api.errors")

#: Stable code for an unexpected internal failure (never a domain error code).
INTERNAL_ERROR_CODE: Final[str] = "jc.internal"

#: Client-facing message for every 5xx; the real message stays in the local log.
INTERNAL_ERROR_MESSAGE: Final[str] = "internal error"

#: Stable code for a request rejected by the loopback guard.
NON_LOOPBACK_CODE: Final[str] = "jc.api.non_loopback"

#: Stable code for a request rejected by the sliding-window rate limiter.
RATE_LIMITED_CODE: Final[str] = "jc.api.rate_limited"

#: Stable code for an unrecognised ``X-JC-Role`` header value.
UNKNOWN_ROLE_CODE: Final[str] = "jc.api.unknown_role"

#: Stable code for an authenticated role that is below the required capability.
ROLE_DENIED_CODE: Final[str] = "jc.api.role_denied"

#: Fallback code for a framework-level HTTP error (unknown route, method, ...).
HTTP_ERROR_CODE: Final[str] = "jc.api.http_error"

#: Statuses whose response may carry structured ``details``.
DETAIL_STATUSES: Final[frozenset[int]] = frozenset({400, 422})

#: First status in the 5xx family; a JCError at or above it is reported generically.
_SERVER_ERROR_STATUS: Final[int] = 500

#: Bounded client-facing message length (the envelope schema declares the same width).
_MAX_MESSAGE_LENGTH: Final[int] = 512

_HTTP_STATUS_CODES: Final[Mapping[int, str]] = {
    400: "jc.api.bad_request",
    404: "jc.api.not_found",
    405: "jc.api.method_not_allowed",
    413: "jc.api.payload_too_large",
    415: "jc.api.unsupported_media_type",
}

_HTTP_STATUS_MESSAGES: Final[Mapping[int, str]] = {
    400: "bad request",
    404: "not found",
    405: "method not allowed",
    413: "payload too large",
    415: "unsupported media type",
}


class NonLoopbackError(SecurityViolation):
    """The request arrived from a non-loopback address without an explicit opt-in."""

    code = NON_LOOPBACK_CODE
    http_status = 403
    title = "Non-Loopback Request Rejected"


class UnknownRoleError(JCError):
    """The ``X-JC-Role`` header carries a role outside the documented allowlist."""

    code = UNKNOWN_ROLE_CODE
    http_status = 403
    title = "Unknown Role"


class RoleDeniedError(PolicyDenied):
    """The resolved role is below the capability the endpoint requires."""

    code = ROLE_DENIED_CODE
    http_status = 403
    title = "Role Denied"


class RateLimitExceededError(JCError):
    """The client exceeded the configured request budget for the sliding window."""

    code = RATE_LIMITED_CODE
    http_status = 429
    title = "Rate Limit Exceeded"


def build_error_payload(
    code: str,
    message: str,
    request_id: str,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the envelope body shared by handlers and middleware."""
    error: dict[str, Any] = {
        "code": code,
        "message": message[:_MAX_MESSAGE_LENGTH],
        "request_id": request_id,
    }
    if details is not None:
        error["details"] = jsonable_encoder(dict(details))
    return {"error": error}


def request_id_of(scope: Scope) -> str:
    """Return the request id bound to ``scope``, generating one when absent."""
    state = scope.get("state")
    if isinstance(state, dict):
        candidate = state.get("request_id")
        if isinstance(candidate, str) and candidate:
            return candidate
    return new_request_id()


def _request_id(request: Request) -> str:
    """Return the request id of a Starlette request (bound by the request-id middleware)."""
    candidate = getattr(request.state, "request_id", None)
    if isinstance(candidate, str) and candidate:
        return candidate
    generated = new_request_id()
    request.state.request_id = generated
    return generated


def _error_response(
    request_id: str,
    status_code: int,
    code: str,
    message: str,
    details: Mapping[str, Any] | None = None,
) -> JSONResponse:
    """Build the JSON envelope response for one failure."""
    return JSONResponse(
        status_code=status_code,
        content=build_error_payload(code, message, request_id, details),
    )


async def jc_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Map any :class:`JCError` to its declared HTTP status and stable code."""
    request_id = _request_id(request)
    if not isinstance(exc, JCError):
        return _internal_error_response(request_id, exc)
    status_code = int(exc.http_status)
    if status_code >= _SERVER_ERROR_STATUS:
        _LOGGER.error(
            "request failed with an internal service error",
            extra={
                "request_id": request_id,
                "error_code": exc.code,
                "error_message": exc.message,
            },
        )
        return _error_response(request_id, status_code, exc.code, INTERNAL_ERROR_MESSAGE)
    details = exc.to_problem(request_id)["details"] if status_code in DETAIL_STATUSES else None
    return _error_response(request_id, status_code, exc.code, exc.message, details)


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Map a request-validation failure to a field-level 422 without echoing the input."""
    request_id = _request_id(request)
    assert isinstance(exc, RequestValidationError)
    errors = [
        {
            "loc": [str(part) for part in error["loc"]],
            "type": str(error["type"]),
            "msg": str(error["msg"]),
        }
        for error in exc.errors()
    ]
    return _error_response(
        request_id,
        422,
        ValidationFailure.code,
        "request validation failed",
        {"errors": errors},
    )


async def http_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Map a framework-level HTTP error (unknown route, method, ...) to the envelope."""
    request_id = _request_id(request)
    assert isinstance(exc, StarletteHTTPException)
    status_code = int(exc.status_code)
    code = _HTTP_STATUS_CODES.get(status_code, HTTP_ERROR_CODE)
    message = _HTTP_STATUS_MESSAGES.get(status_code, _status_phrase(status_code))
    return _error_response(request_id, status_code, code, message)


async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Last-resort ASGI handler for any exception that escapes the middleware boundary."""
    return _internal_error_response(_request_id(request), exc)


def _internal_error_response(request_id: str, exc: BaseException) -> JSONResponse:
    """Log the failure locally and return the opaque 500 envelope."""
    _LOGGER.error(
        "unhandled exception while processing request",
        exc_info=exc,
        extra={"request_id": request_id, "error_type": type(exc).__name__},
    )
    return _error_response(request_id, 500, INTERNAL_ERROR_CODE, INTERNAL_ERROR_MESSAGE)


def _status_phrase(status_code: int) -> str:
    """Return the standard reason phrase for a status, or a stable generic label."""
    try:
        return HTTPStatus(status_code).phrase.lower()
    except ValueError:
        return "request rejected"


def install_exception_handlers(app: FastAPI) -> None:
    """Register the four handlers above on ``app`` (one per failure family)."""
    app.add_exception_handler(JCError, jc_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(Exception, internal_error_handler)


class ErrorBoundaryMiddleware:
    """Convert an escaping exception into the opaque envelope, inside the header stack.

    Starlette's own ``ServerErrorMiddleware`` sits *outside* user middleware, so a response it
    produces would bypass the header and request-id middlewares. Handling the exception here keeps
    the invariant "every response carries the security headers" true for 500s as well. A failure
    after the response started cannot be repaired, so it is re-raised untouched.
    """

    __slots__ = ("_app",)

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self._app(scope, receive, tracking_send)
        except Exception as exc:
            if started:
                raise
            response = _internal_error_response(request_id_of(scope), exc)
            await response(scope, receive, send)
