"""Injectable UTC clock primitives.

Nothing in the domain or application layers calls :func:`datetime.now` directly: a
:class:`Clock` is passed in, which makes every time-dependent behaviour (identifier generation,
freshness windows, trust decay) deterministic under test. :class:`SystemClock` is the production
implementation; :class:`FixedClock` is a manually advanced clock for tests.
"""

from __future__ import annotations

import math
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

from john_connor.core.errors import ValidationFailure

_EPOCH: datetime = datetime(1970, 1, 1, tzinfo=UTC)


@runtime_checkable
class Clock(Protocol):
    """A source of wall-clock and monotonic time."""

    def now(self) -> datetime:
        """Return the current timezone-aware UTC instant."""
        ...

    def monotonic_ns(self) -> int:
        """Return a non-decreasing monotonic timestamp in nanoseconds."""
        ...


class SystemClock:
    """Production clock backed by the operating system."""

    __slots__ = ()

    def now(self) -> datetime:
        """Return the current timezone-aware UTC instant."""
        return datetime.now(tz=UTC)

    def monotonic_ns(self) -> int:
        """Return :func:`time.monotonic_ns` unchanged."""
        return time.monotonic_ns()


class FixedClock:
    """Deterministic, manually advanced clock for tests.

    The clock is thread-safe and never reads the operating system, so id generation and time
    window assertions are fully reproducible.
    """

    __slots__ = ("_instant", "_lock", "_monotonic_ns")

    def __init__(self, instant: datetime | None = None, *, start_monotonic_ns: int = 0) -> None:
        resolved = _EPOCH if instant is None else instant
        if resolved.tzinfo is None or resolved.utcoffset() is None:
            raise ValidationFailure(
                "fixed clock requires a timezone-aware instant",
                {"instant": resolved.isoformat()},
            )
        if start_monotonic_ns < 0:
            raise ValidationFailure(
                "fixed clock monotonic origin must be non-negative",
                {"start_monotonic_ns": start_monotonic_ns},
            )
        self._lock = threading.Lock()
        self._instant = resolved.astimezone(UTC)
        self._monotonic_ns = start_monotonic_ns

    def now(self) -> datetime:
        """Return the frozen UTC instant."""
        with self._lock:
            return self._instant

    def monotonic_ns(self) -> int:
        """Return the internal monotonic counter."""
        with self._lock:
            return self._monotonic_ns

    def tick(self, seconds: float = 1.0) -> datetime:
        """Advance the clock by ``seconds`` and return the new instant.

        Raises:
            ValidationFailure: When ``seconds`` is negative, NaN or infinite.
        """
        if not math.isfinite(seconds) or seconds < 0:
            raise ValidationFailure(
                "clock tick must be a finite, non-negative number of seconds",
                {"seconds": seconds},
            )
        with self._lock:
            self._instant += timedelta(seconds=seconds)
            increment_ns = round(seconds * 1_000_000_000)
            if seconds > 0:
                increment_ns = max(1, increment_ns)
            self._monotonic_ns += increment_ns
            return self._instant
