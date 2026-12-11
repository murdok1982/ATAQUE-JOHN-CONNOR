"""A small, fully typed result container for expected failures.

:class:`Result` models an operation that either produced a value or failed with a typed
:class:`~john_connor.core.errors.JCError`. It is frozen, so a result cannot be rewritten after it
is returned, and it never hides a failure behind a bare ``None`` the way an optional return would.

An ``ok`` result may legitimately carry ``None``; the success flag (not the payload) decides the
state, so ``Result.ok(None)`` and ``Result.fail(error)`` are unambiguous.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

from john_connor.core.errors import JCError


@dataclass(frozen=True, slots=True)
class Result[T]:
    """An immutable success-or-typed-failure value."""

    _is_ok: bool
    _value: T | None = field(default=None, repr=False)
    _error: JCError | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._is_ok and self._error is not None:
            raise ValueError("a successful Result cannot carry an error")
        if not self._is_ok and self._error is None:
            raise ValueError("a failed Result must carry a JCError")

    @classmethod
    def ok(cls, value: T) -> Result[T]:
        """Wrap a successful value."""
        return cls(_is_ok=True, _value=value)

    @classmethod
    def fail(cls, error: JCError) -> Result[T]:
        """Wrap a typed failure."""
        return cls(_is_ok=False, _error=error)

    @property
    def is_ok(self) -> bool:
        """Whether the operation succeeded."""
        return self._is_ok

    @property
    def is_err(self) -> bool:
        """Whether the operation failed."""
        return not self._is_ok

    @property
    def value(self) -> T | None:
        """The successful value, or ``None`` when the result failed."""
        return self._value

    @property
    def err(self) -> JCError | None:
        """The failure, or ``None`` when the result succeeded."""
        return self._error

    def unwrap(self) -> T:
        """Return the value, or raise the typed failure."""
        if self._error is not None:
            raise self._error
        return cast(T, self._value)

    def unwrap_err(self) -> JCError:
        """Return the failure, or raise ``ValueError`` when the result succeeded."""
        if self._error is not None:
            return self._error
        raise ValueError("called unwrap_err on an ok Result")

    def unwrap_or(self, default: T) -> T:
        """Return the value, or ``default`` when the result failed."""
        if self._error is not None:
            return default
        return cast(T, self._value)

    def map[U](self, function: Callable[[T], U]) -> Result[U]:
        """Transform a successful value; a failure is propagated untouched."""
        if self._error is not None:
            return Result(_is_ok=False, _error=self._error)
        return Result(_is_ok=True, _value=function(cast(T, self._value)))

    def map_err(self, function: Callable[[JCError], JCError]) -> Result[T]:
        """Transform a failure; a successful value is propagated untouched."""
        if self._error is not None:
            return Result(_is_ok=False, _error=function(self._error))
        return Result(_is_ok=True, _value=self._value)

    def to_tuple(self) -> tuple[T | None, JCError | None]:
        """Return ``(value, error)``; exactly one element is ``None``."""
        return (self._value, self._error)

    def __repr__(self) -> str:
        if self._is_ok:
            return f"Result.ok({self._value!r})"
        return f"Result.fail({self._error!r})"
