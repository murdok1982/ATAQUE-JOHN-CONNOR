"""Typed domain errors with stable, namespaced error codes.

Every expected failure inside John Connor is expressed as a :class:`JCError`. The ``code`` is a
stable public contract: it appears in API problem documents, CLI output and audit records, so it
must never be renamed silently. The human-facing ``message`` may change freely.

Details are defensively copied and deeply frozen on construction, so an error cannot be mutated
after it has been raised, and ``__str__`` never exposes a traceback (stack traces are a server-side
concern, not a client-facing one).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal, TypeGuard

Severity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]

SEVERITIES: Final[tuple[Severity, ...]] = ("LOW", "MEDIUM", "HIGH", "CRITICAL")

_ERROR_TYPE_URN_PREFIX: Final[str] = "urn:john-connor:error:"


def _freeze(value: Any) -> Any:
    """Return a deeply immutable copy of ``value`` (mappings, sequences, sets)."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    """Return a JSON-friendly, mutable copy of a frozen details payload."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_thaw(item) for item in sorted(value, key=repr)]
    return value


class JCError(Exception):
    """Base class for every typed John Connor failure.

    Attributes:
        code: Stable, namespaced identifier (``jc.validation.failed``).
        http_status: HTTP status used when the error crosses the API boundary.
        title: Short human-readable title for problem documents.
        message: Human-readable explanation of this occurrence.
        details: Immutable, defensive copy of structured context.
    """

    code: ClassVar[str] = "jc.error.internal"
    http_status: ClassVar[int] = 500
    title: ClassVar[str] = "Internal Error"

    def __init__(self, message: str, details: Mapping[str, Any] | None = None) -> None:
        if not message or not message.strip():
            raise ValueError("error message must be a non-empty string")
        super().__init__(message)
        self.message = message
        self._details: Mapping[str, Any] = _freeze(dict(details) if details else {})

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declared = cls.__dict__.get("code")
        if declared is None:
            return
        if not isinstance(declared, str):
            raise TypeError(f"{cls.__name__}.code must be a string")
        existing = _ERROR_REGISTRY.get(declared)
        if existing is not None and existing is not cls:
            raise ValueError(f"duplicate JC error code {declared!r} on {cls.__name__}")
        _ERROR_REGISTRY[declared] = cls

    @property
    def details(self) -> Mapping[str, Any]:
        """Immutable structured context attached to this failure."""
        return self._details

    def _detail_extras(self) -> Mapping[str, Any]:
        """Additional problem-document details supplied by a subclass."""
        return {}

    def to_problem(self, request_id: str | None = None) -> dict[str, Any]:
        """Return an RFC 7807-style problem document for this failure."""
        details = _thaw(self._details)
        details.update(self._detail_extras())
        return {
            "type": f"{_ERROR_TYPE_URN_PREFIX}{self.code}",
            "title": self.title,
            "status": self.http_status,
            "code": self.code,
            "detail": self.message,
            "request_id": request_id,
            "details": details,
        }

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(code={self.code!r}, message={self.message!r}, "
            f"details={_thaw(self._details)!r})"
        )


_ERROR_REGISTRY: dict[str, type[JCError]] = {JCError.code: JCError}


class ConfigurationError(JCError):
    """Invalid or missing operator configuration."""

    code = "jc.config.invalid"
    http_status = 500
    title = "Configuration Error"


class ValidationFailure(JCError):  # noqa: N818 - name is part of the public error contract
    """External input failed strict schema or invariant validation."""

    code = "jc.validation.failed"
    http_status = 422
    title = "Validation Failed"


class NotFoundError(JCError):
    """A referenced resource does not exist."""

    code = "jc.resource.not_found"
    http_status = 404
    title = "Not Found"


class ConflictError(JCError):
    """The request conflicts with the current state of a resource."""

    code = "jc.resource.conflict"
    http_status = 409
    title = "Conflict"


class SecurityViolation(JCError):  # noqa: N818 - name is part of the public error contract
    """A security control detected a policy or integrity violation."""

    code = "jc.security.violation"
    http_status = 403
    title = "Security Violation"

    def __init__(
        self,
        message: str,
        details: Mapping[str, Any] | None = None,
        *,
        severity: Severity = "MEDIUM",
    ) -> None:
        if severity not in SEVERITIES:
            raise ValidationFailure(
                "security violation severity must be one of LOW, MEDIUM, HIGH, CRITICAL",
                {"severity": severity},
            )
        super().__init__(message, details)
        self.severity: Severity = severity

    def _detail_extras(self) -> Mapping[str, Any]:
        return {"severity": self.severity}


class PolicyDenied(JCError):  # noqa: N818 - name is part of the public error contract
    """The policy engine denied the action (deny by default)."""

    code = "jc.policy.denied"
    http_status = 403
    title = "Policy Denied"


class IntegrityError(JCError):
    """Content addressing, signature or chain integrity verification failed."""

    code = "jc.integrity.mismatch"
    http_status = 422
    title = "Integrity Mismatch"


class CompatibilityError(JCError):
    """Artifacts or representations are dimensionally or semantically incompatible."""

    code = "jc.compatibility.incompatible"
    http_status = 422
    title = "Incompatible Artifacts"


class ResourceLimitError(JCError):
    """A declared size, shape, budget or quota bound was exceeded."""

    code = "jc.resource.limit_exceeded"
    http_status = 413
    title = "Resource Limit Exceeded"


class ArtifactRejected(JCError):  # noqa: N818 - name is part of the public error contract
    """An artifact was refused by provenance or format policy."""

    code = "jc.artifact.rejected"
    http_status = 422
    title = "Artifact Rejected"


class ProtocolError(JCError):
    """A protocol envelope or message violated the JCLP contract."""

    code = "jc.protocol.invalid"
    http_status = 400
    title = "Protocol Error"


def error_class_for(code: str) -> type[JCError] | None:
    """Return the registered error class for a stable code, or ``None`` when unknown."""
    return _ERROR_REGISTRY.get(code)


def error_from_code(
    code: str,
    message: str | None = None,
    *,
    details: Mapping[str, Any] | None = None,
) -> JCError:
    """Build the registered error instance for ``code``.

    Raises:
        KeyError: When ``code`` is not part of the stable catalogue.
    """
    error_class = _ERROR_REGISTRY.get(code)
    if error_class is None:
        raise KeyError(f"unknown JC error code: {code}")
    return error_class(error_class.title if message is None else message, details)


def known_error_codes() -> frozenset[str]:
    """Return every stable error code registered in this process."""
    return frozenset(_ERROR_REGISTRY)


def is_jc_error(exc: object) -> TypeGuard[JCError]:
    """Narrow ``exc`` to :class:`JCError` when it is one of ours."""
    return isinstance(exc, JCError)
