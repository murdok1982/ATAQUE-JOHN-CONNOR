"""Freshness window and nonce replay protection for inbound JCLP messages.

The inbound verification order is fixed and observable::

    structure (pydantic model) -> freshness (this module) -> integrity (payload digest)
    -> signature (Ed25519)

Nothing in this module loads a payload, opens an artifact or touches a tensor. It answers exactly
two pre-tensor questions: *is the envelope inside its declared, bounded time window?* and *has this
nonce already been consumed?*.

Time window
-----------
``FreshnessPolicy`` rejects a version this runtime does not implement, an already expired envelope,
a lifetime above the configured ceiling (never above the schema's 900 s), and an ``issued_at`` more
than ``max_skew_seconds`` in the past or the future. The boundary is inclusive: exactly +/- 300 s is
accepted, 301 s is rejected. Every failure is a typed :class:`ProtocolError` subclass carrying a
``rejection_code`` from :class:`~john_connor.protocol.codes.RejectionCode`.

Replay
------
``NonceCache`` keeps a process-local TTL map for O(1) duplicate detection and hydrates it once from
the persisted ``jclp_messages`` rows through ``repositories.messages``. The database remains the
authoritative replay oracle (``nonce`` is ``UNIQUE`` there), which is why ``NonceCache`` never
invents its own table: the eleven-table schema of ``ARCHITECTURE.md`` section 3 is preserved, and
the in-memory layer only short-circuits the same check before the write.

The cache is safe to share between threads. A reservation is accepted only if the nonce is neither
in the TTL map nor in the hydrated database view; a second attempt raises :class:`ReplayDetected`
(``jc.protocol.nonce_replay`` / wire code ``REPLAY_DETECTED``, severity ``MEDIUM``) before any
payload can be loaded. ``check_and_reserve`` does not write a row itself: persisting the signed
envelope through ``MessagesRepository.add`` is the durable reservation, and the ``UNIQUE(nonce)``
constraint there is what makes the oracle authoritative across processes.

Limits of the in-process cache
------------------------------
If the database is lost, replay protection is bounded by ``expires_at``: the ADR-006 accepted
residual. If a second process inserts a nonce after this process hydrated its cache, the database
``UNIQUE`` constraint still rejects the duplicate at persistence time; the cache never weakens the
database guarantee, it only makes the common case cheap and pre-load.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, ClassVar, Final, Protocol

from john_connor.core.clock import Clock
from john_connor.core.errors import (
    ProtocolError,
    SecurityViolation,
    ValidationFailure,
)
from john_connor.models.entities import require_utc_datetime
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.envelope import (
    MAX_ENVELOPE_TTL_SECONDS,
    PROTOCOL_VERSION,
    JCLPEnvelope,
)

__all__ = [
    "DEFAULT_MAX_SKEW_SECONDS",
    "DEFAULT_MAX_TTL_SECONDS",
    "VERIFICATION_ORDER",
    "EnvelopeExpired",
    "FreshnessPolicy",
    "FreshnessViolation",
    "InvalidWindow",
    "LifetimeTooLong",
    "MessageNonceSource",
    "NonceCache",
    "NonceReservation",
    "ReplayDetected",
    "TimestampSkew",
    "UnsupportedProtocolVersion",
    "new_nonce",
]

#: Default symmetric clock-skew tolerance for ``issued_at`` (SPEC section 3.7).
DEFAULT_MAX_SKEW_SECONDS: Final[int] = 300

#: Default maximum envelope lifetime; also the schema ceiling.
DEFAULT_MAX_TTL_SECONDS: Final[int] = 900

#: The immutable inbound verification order (structure before any payload work).
VERIFICATION_ORDER: Final[tuple[str, ...]] = (
    "structure",
    "freshness",
    "integrity",
    "signature",
)

_NONCE_HEX_LENGTH: Final[int] = 32
_NONCE_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{32}")
_HYDRATION_PAGE_SIZE: Final[int] = 500


class FreshnessViolation(ProtocolError):  # noqa: N818 - public error family name
    """Base class for a pre-tensor freshness or version rejection."""

    rejection_code: ClassVar[RejectionCode]

    def __init__(self, message: str, details: Mapping[str, Any] | None = None) -> None:
        merged: dict[str, Any] = dict(details or {})
        merged.setdefault("rejection_code", self.rejection_code.value)
        super().__init__(message, merged)

    def _detail_extras(self) -> Mapping[str, Any]:
        return {"rejection_code": self.rejection_code.value}


class UnsupportedProtocolVersion(FreshnessViolation):
    """The envelope declares a JCLP version this runtime does not implement."""

    code = "jc.protocol.version_unsupported"
    http_status = 422
    title = "Unsupported Protocol Version"
    rejection_code = RejectionCode.VERSION_UNSUPPORTED


class EnvelopeExpired(FreshnessViolation):
    """``now`` is at or past ``expires_at`` (or the window is internally impossible)."""

    code = "jc.protocol.expired"
    http_status = 409
    title = "Envelope Expired"
    rejection_code = RejectionCode.EXPIRED


class TimestampSkew(FreshnessViolation):
    """``issued_at`` lies outside the accepted symmetric clock-skew window."""

    code = "jc.protocol.timestamp_skew"
    http_status = 409
    title = "Timestamp Outside Window"
    rejection_code = RejectionCode.TIMESTAMP_SKEW


class LifetimeTooLong(FreshnessViolation):
    """The envelope's declared lifetime exceeds the configured (or schema) ceiling."""

    code = "jc.protocol.lifetime_exceeded"
    http_status = 422
    title = "Envelope Lifetime Too Long"
    rejection_code = RejectionCode.SCHEMA_INVALID


class InvalidWindow(FreshnessViolation):
    """The declared window is internally inconsistent (``expires_at <= timestamp``)."""

    code = "jc.protocol.window_invalid"
    http_status = 422
    title = "Invalid Envelope Window"
    rejection_code = RejectionCode.SCHEMA_INVALID


class ReplayDetected(SecurityViolation):
    """The nonce was already reserved by an accepted (or in-flight) message."""

    code = "jc.protocol.nonce_replay"
    http_status = 409
    title = "Replay Detected"

    def __init__(self, message: str, details: Mapping[str, Any] | None = None) -> None:
        merged: dict[str, Any] = dict(details or {})
        merged.setdefault("rejection_code", RejectionCode.NONCE_REPLAY.value)
        super().__init__(message, merged)

    def _detail_extras(self) -> Mapping[str, Any]:
        extras = dict(super()._detail_extras())
        extras["rejection_code"] = RejectionCode.NONCE_REPLAY.value
        return extras


def new_nonce() -> str:
    """Return a fresh 128-bit nonce as 32 lowercase hexadecimal characters.

    Randomness comes from :func:`os.urandom`, never from the experiment PRNG (``ADR-006``).
    """
    return os.urandom(16).hex()


@dataclass(frozen=True, slots=True)
class NonceReservation:
    """An accepted nonce reservation and the window it protects."""

    nonce: str
    issued_at: datetime
    expires_at: datetime
    reserved_at: datetime

    def __post_init__(self) -> None:
        nonce = _require_nonce(self.nonce)
        issued = require_utc_datetime(self.issued_at, field="issued_at")
        expires = require_utc_datetime(self.expires_at, field="expires_at")
        reserved = require_utc_datetime(self.reserved_at, field="reserved_at")
        if expires <= issued:
            raise ValidationFailure(
                "nonce reservation expires_at must be strictly after issued_at",
                {"field": "expires_at"},
            )
        object.__setattr__(self, "nonce", nonce)
        object.__setattr__(self, "issued_at", issued)
        object.__setattr__(self, "expires_at", expires)
        object.__setattr__(self, "reserved_at", reserved)


class _MessageNonceRow(Protocol):
    """A persisted message row, as far as the replay cache needs it."""

    @property
    def nonce(self) -> str:
        """The 128-bit nonce as 32 hexadecimal characters."""
        ...

    @property
    def issued_at(self) -> datetime:
        """The envelope ``timestamp``/``issued_at`` instant."""
        ...

    @property
    def expires_at(self) -> datetime:
        """The envelope expiry instant."""
        ...


class MessageNonceSource(Protocol):
    """The persisted-message query surface used to hydrate the replay cache.

    :class:`john_connor.storage.repositories.MessagesRepository` satisfies this protocol; tests use
    a deterministic in-memory double. Keeping it structural means the protocol layer does not import
    the storage package.
    """

    def list(
        self,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[Sequence[_MessageNonceRow], int]:
        """Return one page of messages plus the total count."""
        ...


@dataclass(frozen=True, slots=True)
class _Window:
    """The internal TTL entry for one reserved nonce."""

    issued_at: datetime
    expires_at: datetime


class NonceCache:
    """Process-local TTL cache backed by the persisted message nonces.

    Args:
        messages: Optional repository exposing ``list(status, limit, offset)``. When provided, the
            cache hydrates once on first use so nonces consumed by a previous process are still
            rejected. When omitted (unit tests, ephemeral runtimes) only the TTL map protects.
    """

    __slots__ = ("_entries", "_hydrated", "_lock", "_messages")

    def __init__(self, *, messages: MessageNonceSource | None = None) -> None:
        self._messages = messages
        self._lock = threading.RLock()
        self._hydrated = False
        self._entries: dict[str, _Window] = {}

    def check_and_reserve(
        self,
        nonce: str,
        *,
        issued_at: datetime,
        expires_at: datetime,
        now: datetime,
    ) -> NonceReservation:
        """Reserve ``nonce`` for the declared window or raise :class:`ReplayDetected`.

        Args:
            nonce: 32 lowercase hexadecimal characters (128 bits).
            issued_at: The envelope issue instant (UTC).
            expires_at: The envelope expiry instant (UTC), strictly after ``issued_at``.
            now: The verification instant (UTC).

        Returns:
            The accepted :class:`NonceReservation`.

        Raises:
            ValidationFailure: When an argument is malformed or the window is impossible.
            EnvelopeExpired: When ``now`` is at or past ``expires_at``.
            ReplayDetected: When the nonce was already reserved or persisted.
        """
        nonce_value = _require_nonce(nonce)
        issued = require_utc_datetime(issued_at, field="issued_at")
        expires = require_utc_datetime(expires_at, field="expires_at")
        instant = require_utc_datetime(now, field="now")
        if expires <= issued:
            raise ValidationFailure(
                "nonce reservation expires_at must be strictly after issued_at",
                {"field": "expires_at"},
            )
        if instant >= expires:
            raise EnvelopeExpired(
                "envelope is already expired",
                {
                    "nonce": nonce_value,
                    "issued_at": issued.isoformat(),
                    "expires_at": expires.isoformat(),
                    "now": instant.isoformat(),
                },
            )
        with self._lock:
            self._purge_locked(instant)
            self._hydrate_locked(instant)
            existing = self._entries.get(nonce_value)
            if existing is not None:
                raise ReplayDetected(
                    "nonce has already been consumed",
                    {
                        "nonce": nonce_value,
                        "issued_at": existing.issued_at.isoformat(),
                        "expires_at": existing.expires_at.isoformat(),
                        "now": instant.isoformat(),
                    },
                )
            self._entries[nonce_value] = _Window(issued_at=issued, expires_at=expires)
        return NonceReservation(
            nonce=nonce_value,
            issued_at=issued,
            expires_at=expires,
            reserved_at=instant,
        )

    def purge_expired(self, now: datetime) -> int:
        """Drop every entry whose ``expires_at`` is at or before ``now`` and return the count.

        Raises:
            ValidationFailure: When ``now`` is naive or not UTC.
        """
        instant = require_utc_datetime(now, field="now")
        with self._lock:
            return self._purge_locked(instant)

    def __len__(self) -> int:
        """Return the number of currently reserved nonces (including expired, un-purged entries)."""
        with self._lock:
            return len(self._entries)

    def _purge_locked(self, now: datetime) -> int:
        expired = [nonce for nonce, window in self._entries.items() if window.expires_at <= now]
        for nonce in expired:
            del self._entries[nonce]
        return len(expired)

    def _hydrate_locked(self, now: datetime) -> None:
        """Merge persisted nonces into the TTL map exactly once (caller holds the lock).

        The hydrated flag is set only after the whole scan succeeds. A repository or row-validation
        failure therefore leaves the cache unhydrated and propagates: the next check retries instead
        of silently accepting a nonce against an empty database view.
        """
        if self._hydrated:
            return
        if self._messages is None:
            self._hydrated = True
            return
        offset = 0
        while True:
            rows, total = self._messages.list(limit=_HYDRATION_PAGE_SIZE, offset=offset)
            for row in rows:
                nonce = _require_nonce(row.nonce)
                expires = require_utc_datetime(row.expires_at, field="expires_at")
                issued = require_utc_datetime(row.issued_at, field="issued_at")
                if expires > now:
                    self._entries.setdefault(
                        nonce,
                        _Window(issued_at=issued, expires_at=expires),
                    )
            offset += len(rows)
            if not rows or offset >= total:
                self._hydrated = True
                return


class FreshnessPolicy:
    """The pre-tensor freshness gate: version, bounded TTL and a symmetric skew window."""

    __slots__ = ("_clock", "_max_skew_seconds", "_max_ttl_seconds")

    def __init__(
        self,
        clock: Clock,
        *,
        max_skew_seconds: int = DEFAULT_MAX_SKEW_SECONDS,
        max_ttl_seconds: int = DEFAULT_MAX_TTL_SECONDS,
    ) -> None:
        self._clock = clock
        self._max_skew_seconds = _require_seconds(
            max_skew_seconds,
            field="max_skew_seconds",
            minimum=0,
            maximum=MAX_ENVELOPE_TTL_SECONDS,
        )
        self._max_ttl_seconds = _require_seconds(
            max_ttl_seconds,
            field="max_ttl_seconds",
            minimum=1,
            maximum=MAX_ENVELOPE_TTL_SECONDS,
        )

    @property
    def max_skew_seconds(self) -> int:
        """The accepted symmetric ``issued_at`` skew, in seconds."""
        return self._max_skew_seconds

    @property
    def max_ttl_seconds(self) -> int:
        """The accepted maximum envelope lifetime, in seconds."""
        return self._max_ttl_seconds

    def validate_window(self, envelope: JCLPEnvelope) -> None:
        """Validate version and freshness for ``envelope``; return ``None`` when acceptable.

        The checks run in a fixed order and stop at the first failure: protocol version, window
        consistency, lifetime ceiling, expiry, then clock skew. This method never touches a payload.

        Raises:
            ValidationFailure: When ``envelope`` is not a :class:`JCLPEnvelope` or its timestamps
                are not UTC.
            UnsupportedProtocolVersion: When the version is not the one this runtime implements.
            InvalidWindow: When ``expires_at <= timestamp``.
            LifetimeTooLong: When the declared lifetime exceeds ``max_ttl_seconds``.
            EnvelopeExpired: When ``now >= expires_at``.
            TimestampSkew: When ``issued_at`` lies more than ``max_skew_seconds`` from ``now``.
        """
        if not isinstance(envelope, JCLPEnvelope):
            raise ValidationFailure(
                "validate_window requires a JCLPEnvelope",
                {"field": "envelope", "value_type": type(envelope).__name__},
            )
        if (
            isinstance(envelope.protocol_version, bool)
            or not isinstance(envelope.protocol_version, int)
            or envelope.protocol_version != PROTOCOL_VERSION
        ):
            raise UnsupportedProtocolVersion(
                f"unsupported JCLP protocol version; this runtime implements {PROTOCOL_VERSION}",
                {
                    "received": envelope.protocol_version,
                    "supported": PROTOCOL_VERSION,
                },
            )
        now = require_utc_datetime(self._clock.now(), field="now")
        issued = require_utc_datetime(envelope.timestamp, field="timestamp")
        expires = require_utc_datetime(envelope.expires_at, field="expires_at")
        lifetime = expires - issued
        if lifetime <= timedelta(0):
            raise InvalidWindow(
                "expires_at must be strictly after timestamp",
                {
                    "timestamp": issued.isoformat(),
                    "expires_at": expires.isoformat(),
                },
            )
        if lifetime > timedelta(seconds=self._max_ttl_seconds):
            raise LifetimeTooLong(
                f"envelope lifetime exceeds the {self._max_ttl_seconds}-second ceiling",
                {
                    "lifetime_seconds": lifetime.total_seconds(),
                    "max_ttl_seconds": self._max_ttl_seconds,
                },
            )
        if now >= expires:
            raise EnvelopeExpired(
                "envelope is expired",
                {
                    "expires_at": expires.isoformat(),
                    "now": now.isoformat(),
                },
            )
        skew = timedelta(seconds=self._max_skew_seconds)
        if now - issued > skew:
            raise TimestampSkew(
                "issued_at is older than the accepted clock-skew window",
                {
                    "issued_at": issued.isoformat(),
                    "now": now.isoformat(),
                    "max_skew_seconds": self._max_skew_seconds,
                },
            )
        if issued - now > skew:
            raise TimestampSkew(
                "issued_at is further in the future than the accepted clock-skew window",
                {
                    "issued_at": issued.isoformat(),
                    "now": now.isoformat(),
                    "max_skew_seconds": self._max_skew_seconds,
                },
            )


def _require_nonce(value: object) -> str:
    """Return ``value`` if it is 32 lowercase hexadecimal characters.

    Raises:
        ValidationFailure: When the nonce does not have the required 128-bit hex form.
    """
    if not isinstance(value, str) or _NONCE_RE.fullmatch(value) is None:
        raise ValidationFailure(
            "nonce must be 32 lowercase hexadecimal characters (128 bits)",
            {"field": "nonce"},
        )
    return value


def _require_seconds(
    value: object,
    *,
    field: str,
    minimum: int,
    maximum: int,
) -> int:
    """Return a bounded integer number of seconds.

    Raises:
        ValidationFailure: When the value is not an integer inside ``[minimum, maximum]``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    if value < minimum or value > maximum:
        raise ValidationFailure(
            f"{field} must lie in [{minimum}, {maximum}]",
            {"field": field, "value": value, "minimum": minimum, "maximum": maximum},
        )
    return value
