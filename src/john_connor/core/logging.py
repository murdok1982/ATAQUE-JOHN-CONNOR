"""Structured JSON logging facade with redaction and correlation ids.

Every line emitted through this module is a single JSON object, so the logger output is machine
readable (``jq``, log shippers, audit tooling) and never needs a parser written twice. The contract
comes from ``SPEC.md REQ-03`` and ``AC-03``:

* one object per line with ``timestamp``, ``level``, ``logger``, ``message``, ``request_id``,
  ``service`` and ``module``; ``run_id`` and arbitrary structured extras are carried alongside;
* secrets, signatures, tensor payloads and raw ``bytes`` are masked before serialization;
* an exception is rendered as ``{type, message}`` only - a traceback is a local debugging aid, so
  it is emitted exclusively when ``JC_LOG_TRACEBACKS=1``;
* the logger tree is configured once and idempotently, and third-party loggers are never touched.

Correlation ids live in :mod:`contextvars`, which makes them request-local and task-local without
threading a parameter through every function call.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Final, TextIO

from john_connor.core.clock import Clock, SystemClock
from john_connor.core.errors import ConfigurationError, ValidationFailure
from john_connor.core.ids import uuid7

#: Service name attached to every line; the entry points pass their own when they need to.
DEFAULT_SERVICE_NAME: Final[str] = "john-connor"

# ---------------------------------------------------------------------------
# Correlation ids
# ---------------------------------------------------------------------------

#: Request-scoped correlation id; set through :func:`bind_request_id`.
request_id_var: ContextVar[str | None] = ContextVar("jc_request_id", default=None)

#: Experiment-run correlation id; set through :func:`bind_run_id`.
run_id_var: ContextVar[str | None] = ContextVar("jc_run_id", default=None)


def new_request_id(clock: Clock | None = None) -> str:
    """Return a fresh correlation id derived from a UUIDv7 value."""
    return str(uuid7(SystemClock() if clock is None else clock))


def current_request_id() -> str | None:
    """Return the request id bound to the current context, if any."""
    return request_id_var.get()


def current_run_id() -> str | None:
    """Return the experiment run id bound to the current context, if any."""
    return run_id_var.get()


@contextmanager
def bind_request_id(value: str) -> Iterator[str]:
    """Bind ``value`` as the request id for the duration of the ``with`` block."""
    identifier = _validated_identifier(value, "request_id")
    token = request_id_var.set(identifier)
    try:
        yield identifier
    finally:
        request_id_var.reset(token)


@contextmanager
def bind_run_id(value: str) -> Iterator[str]:
    """Bind ``value`` as the experiment run id for the duration of the ``with`` block."""
    identifier = _validated_identifier(value, "run_id")
    token = run_id_var.set(identifier)
    try:
        yield identifier
    finally:
        run_id_var.reset(token)


def _validated_identifier(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationFailure(
            f"{field} must be a non-empty string",
            {"field": field, "value_type": type(value).__name__},
        )
    return value.strip()


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------

MASK: Final[str] = "***REDACTED***"
MAX_STRING_LENGTH: Final[int] = 512
MAX_ITEMS: Final[int] = 50
MAX_DEPTH: Final[int] = 6

#: Keys whose value is never loggable (``AC-03``: no secret or tensor payload keys).
_SENSITIVE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "password",
        "secret",
        "token",
        "api_key",
        "authorization",
        "private_key",
        "payload",
        "tensor",
        "weights",
    }
)

#: Credential-bearing name segments; ``access_token`` or ``db_password`` are masked too, while
#: ``weights_digest`` (a hash, not weights) stays readable for forensics.
_CREDENTIAL_SEGMENTS: Final[frozenset[str]] = frozenset(
    {"password", "secret", "token", "authorization", "privatekey", "apikey"}
)

_SEGMENT_PATTERN: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")


def _truncate(text: str) -> str:
    if len(text) <= MAX_STRING_LENGTH:
        return text
    return f"{text[:MAX_STRING_LENGTH]}...[truncated]"


def _is_sensitive_key(name: str) -> bool:
    normalized = name.strip().lower()
    if normalized in _SENSITIVE_KEYS:
        return True
    segments = [segment for segment in _SEGMENT_PATTERN.split(normalized) if segment]
    return any(segment in _CREDENTIAL_SEGMENTS for segment in segments)


def redact(value: Any, *, depth: int = 0) -> Any:
    """Return a JSON-safe, redacted copy of ``value``.

    Rules: sensitive keys are masked, ``bytes``/``memoryview`` never survive, strings are capped at
    :data:`MAX_STRING_LENGTH`, sequences at :data:`MAX_ITEMS` and nesting at :data:`MAX_DEPTH`.
    Non-finite floats become their string representation so the result always serializes.
    """
    if depth > MAX_DEPTH:
        return "<max-depth>"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<redacted bytes: {len(bytes(value))}>"
    if isinstance(value, Mapping):
        return {
            str(key): MASK if _is_sensitive_key(str(key)) else redact(item, depth=depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return _redact_sequence(value, depth)
    return _redact_scalar(value)


def _redact_sequence(
    value: list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any], depth: int
) -> list[Any]:
    """Render a sequence with its length cap and truncation marker."""
    items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else list(value)
    rendered = [redact(item, depth=depth + 1) for item in items[:MAX_ITEMS]]
    if len(items) > MAX_ITEMS:
        rendered.append(f"<{len(items) - MAX_ITEMS} more items truncated>")
    return rendered


def _redact_scalar(value: Any) -> Any:
    """Render a non-container value, keeping only JSON-safe primitives."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _truncate(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return _redact_float(value)
    return _truncate(str(value))


def _redact_float(value: float) -> float | str:
    """Return a finite float, or a JSON-safe spelling of NaN/Infinity."""
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


# ---------------------------------------------------------------------------
# JSON formatter
# ---------------------------------------------------------------------------

#: Fields the formatter itself owns; structured extras can never overwrite them.
_BASE_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "timestamp",
        "level",
        "logger",
        "message",
        "request_id",
        "service",
        "module",
        "exception",
    }
)

#: Attributes present on every :class:`logging.LogRecord`; anything else is a structured extra.
_STANDARD_RECORD_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "stacklevel",
        "taskName",
        "thread",
        "threadName",
    }
)

_SERVICE_NAME: Final[str] = DEFAULT_SERVICE_NAME
_LOGGER_NAME: Final[str] = "john_connor"
_CONFIG_LOCK: Final[threading.Lock] = threading.Lock()


def _tracebacks_enabled() -> bool:
    """Return whether tracebacks are allowed in log output (``JC_LOG_TRACEBACKS=1``)."""
    return os.environ.get("JC_LOG_TRACEBACKS", "").strip() == "1"


def _utc_timestamp(created: float) -> str:
    """Render a log record timestamp as an ISO-8601 UTC instant with microseconds."""
    return datetime.fromtimestamp(created, tz=UTC).isoformat(timespec="microseconds")


class _ContextFilter(logging.Filter):
    """Attach correlation ids to every record before it is formatted."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.__dict__.setdefault("request_id", current_request_id())
        record.__dict__.setdefault("run_id", current_run_id())
        return True


class JsonFormatter(logging.Formatter):
    """Render a :class:`logging.LogRecord` as a single JSON line."""

    def __init__(
        self,
        *,
        service: str = _SERVICE_NAME,
        include_traceback: bool | None = None,
    ) -> None:
        super().__init__()
        self._service = service
        self._include_traceback = (
            _tracebacks_enabled() if include_traceback is None else include_traceback
        )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": _utc_timestamp(record.created),
            "level": record.levelname,
            "logger": record.name,
            "message": _truncate(record.getMessage()),
            "request_id": getattr(record, "request_id", None) or current_request_id(),
            "service": self._service,
            "module": record.module,
        }

        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_RECORD_ATTRS and key not in _BASE_FIELDS
        }
        rendered_extras = redact(extras)
        if isinstance(rendered_extras, Mapping):
            for key, value in rendered_extras.items():
                if key not in _BASE_FIELDS:
                    payload[str(key)] = value

        if record.exc_info is not None and record.exc_info[0] is not None:
            exception: dict[str, Any] = {
                "type": record.exc_info[0].__name__,
                "message": _truncate(str(record.exc_info[1])),
            }
            if self._include_traceback:
                exception["traceback"] = self.formatException(record.exc_info)
            payload["exception"] = exception

        return json.dumps(payload, ensure_ascii=False, allow_nan=False, default=str)


# ---------------------------------------------------------------------------
# Configuration and access
# ---------------------------------------------------------------------------


def _resolve_level(level: str) -> int:
    if not isinstance(level, str) or not level.strip():
        raise ConfigurationError(
            "invalid configuration value for log_level: a level name is required",
            {"field": "log_level", "reason": "empty level"},
        )
    resolved = logging.getLevelNamesMapping().get(level.strip().upper())
    if resolved is None:
        raise ConfigurationError(
            f"invalid configuration value for log_level: unknown level {level!r}",
            {"field": "log_level", "reason": "unknown level", "value": level},
        )
    return resolved


def configure_logging(
    level: str = "INFO",
    service: str = _SERVICE_NAME,
    stream: TextIO | None = None,
) -> None:
    """Install the JSON handler on the ``john_connor`` logger tree, idempotently.

    Existing handlers of that logger are removed (so calling this twice never duplicates output),
    propagation to the root logger is disabled (so third-party and pytest handlers are untouched),
    and only the package logger is reconfigured.
    """
    resolved_level = _resolve_level(level)
    target: TextIO = sys.stderr if stream is None else stream
    with _CONFIG_LOCK:
        logger = logging.getLogger(_LOGGER_NAME)
        logger.setLevel(resolved_level)
        logger.propagate = False
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        handler = logging.StreamHandler(target)
        handler.setLevel(resolved_level)
        handler.setFormatter(JsonFormatter(service=service))
        handler.addFilter(_ContextFilter())
        logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return the named logger; configuration is inherited from the ``john_connor`` tree."""
    if not isinstance(name, str) or not name.strip():
        raise ValidationFailure(
            "logger name must be a non-empty string",
            {"logger": repr(name)},
        )
    return logging.getLogger(name.strip())
