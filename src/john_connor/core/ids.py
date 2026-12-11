"""UUID version 7 identifiers (RFC 9562) and prefixed resource ids.

A UUIDv7 value is laid out as::

    unix_ts_ms (48 bits) | ver (4 bits = 0b0111) | rand_a (12 bits)
    | var (2 bits = 0b10) | rand_b (62 bits)

The generator keeps the last issued millisecond in process memory. When the millisecond advances it
draws a fresh random 74-bit counter (12 + 62 bits); every further call inside the same millisecond
increments that counter by one. Because the timestamp occupies the most significant 48 bits and the
counter occupies all remaining random bits, identifiers issued at the same millisecond are strictly
increasing, and identifiers issued at a later millisecond are always larger. If the wall clock moves
backwards the generator clamps to the last issued millisecond instead of emitting a regressing id.
"""

from __future__ import annotations

import re
import secrets
import threading
import uuid
from datetime import UTC, datetime, timedelta
from typing import Final

from john_connor.core.clock import Clock
from john_connor.core.errors import ResourceLimitError, ValidationFailure

MESSAGE_ID_PREFIX: Final[str] = "msg"
EXPERIMENT_ID_PREFIX: Final[str] = "exp"
SUPPORTED_ID_PREFIXES: Final[tuple[str, ...]] = (MESSAGE_ID_PREFIX, EXPERIMENT_ID_PREFIX)

_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_MILLISECOND: Final[timedelta] = timedelta(milliseconds=1)
_MAX_TIMESTAMP_MS: Final[int] = (1 << 48) - 1
_RANDOM_BITS: Final[int] = 74
_MAX_COUNTER: Final[int] = (1 << _RANDOM_BITS) - 1
_LOW_62_BITS_MASK: Final[int] = (1 << 62) - 1
_UUID_VERSION: Final[int] = 7
_VERSION_7_BITS: Final[int] = _UUID_VERSION << 76
_VARIANT_RFC_4122_BITS: Final[int] = 0b10 << 62

_PREFIX_PATTERN: Final[str] = r"[a-z][a-z0-9]{0,15}"
_HEX_32_PATTERN: Final[str] = r"[0-9a-f]{32}"


def _timestamp_ms(clock: Clock) -> int:
    """Return the clock instant as 48-bit-capable Unix milliseconds."""
    instant = clock.now()
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValidationFailure(
            "clock returned a naive datetime; a timezone-aware UTC clock is required",
            {"instant": instant.isoformat()},
        )
    milliseconds = (instant.astimezone(UTC) - _EPOCH) // _MILLISECOND
    if milliseconds < 0 or milliseconds > _MAX_TIMESTAMP_MS:
        raise ValidationFailure(
            "timestamp outside the UUIDv7 48-bit millisecond range",
            {"timestamp_ms": milliseconds},
        )
    return milliseconds


class _UUID7Generator:
    """Process-wide, thread-safe monotonic UUIDv7 generator."""

    __slots__ = ("_counter", "_last_ms", "_lock")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_ms = -1
        self._counter = 0

    def next_uuid(self, timestamp_ms: int) -> uuid.UUID:
        with self._lock:
            if timestamp_ms > self._last_ms:
                self._last_ms = timestamp_ms
                self._counter = secrets.randbits(_RANDOM_BITS)
            else:
                if self._counter >= _MAX_COUNTER:
                    raise ResourceLimitError(
                        "UUIDv7 monotonic counter exhausted for the current millisecond",
                        {"timestamp_ms": self._last_ms},
                    )
                self._counter += 1
            timestamp = self._last_ms
            counter = self._counter
        int_value = (
            (timestamp << 80)
            | _VERSION_7_BITS
            | ((counter >> 62) << 64)
            | _VARIANT_RFC_4122_BITS
            | (counter & _LOW_62_BITS_MASK)
        )
        return uuid.UUID(int=int_value)


_GENERATOR: Final[_UUID7Generator] = _UUID7Generator()


def uuid7(clock: Clock) -> uuid.UUID:
    """Return a monotonically increasing UUID version 7 for the clock instant."""
    return _GENERATOR.next_uuid(_timestamp_ms(clock))


def new_message_id(clock: Clock) -> str:
    """Return a ``msg_<32 lowercase hex>`` identifier derived from a UUIDv7."""
    return f"{MESSAGE_ID_PREFIX}_{uuid7(clock).hex}"


def new_experiment_id(clock: Clock) -> str:
    """Return an ``exp_<32 lowercase hex>`` identifier derived from a UUIDv7."""
    return f"{EXPERIMENT_ID_PREFIX}_{uuid7(clock).hex}"


def parse_prefixed_id(value: str, prefix: str) -> uuid.UUID:
    """Parse a prefixed UUIDv7 identifier, rejecting anything malformed.

    Raises:
        ValidationFailure: When the prefix is malformed, does not match ``value``, the payload is
            not 32 lowercase hex characters, or the embedded UUID is not version 7 / RFC 4122.
    """
    if re.fullmatch(_PREFIX_PATTERN, prefix) is None:
        raise ValidationFailure(
            "id prefix must be 1-16 lowercase alphanumeric characters starting with a letter",
            {"prefix": prefix},
        )
    expected_prefix = f"{prefix}_"
    if not value.startswith(expected_prefix):
        raise ValidationFailure(
            "id does not carry the expected prefix",
            {"prefix": prefix, "value": value},
        )
    payload = value[len(expected_prefix) :]
    if re.fullmatch(_HEX_32_PATTERN, payload) is None:
        raise ValidationFailure(
            "id payload must be exactly 32 lowercase hexadecimal characters",
            {"prefix": prefix, "payload": payload},
        )
    parsed = uuid.UUID(hex=payload)
    if parsed.version != _UUID_VERSION:
        raise ValidationFailure(
            "id payload is not a UUID version 7 value",
            {"prefix": prefix, "version": parsed.version},
        )
    if parsed.variant != uuid.RFC_4122:
        raise ValidationFailure(
            "id payload does not use the RFC 4122 variant",
            {"prefix": prefix, "variant": parsed.variant},
        )
    return parsed
