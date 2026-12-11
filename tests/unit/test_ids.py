"""Unit tests for UUIDv7 generation, prefixed ids and the injectable clocks.

The UUIDv7 generator is process-wide and monotonic, so the timestamp-sensitive assertions use an
instant that is later than every other instant in this module: clamping can only move identifiers
forward, never backward.
"""

from __future__ import annotations

import itertools
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from john_connor.core.clock import Clock, FixedClock, SystemClock
from john_connor.core.errors import ValidationFailure
from john_connor.core.ids import (
    EXPERIMENT_ID_PREFIX,
    MESSAGE_ID_PREFIX,
    SUPPORTED_ID_PREFIXES,
    new_experiment_id,
    new_message_id,
    parse_prefixed_id,
    uuid7,
)

BASE = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
FUTURE = datetime(8888, 1, 1, tzinfo=UTC)
MILLISECOND = timedelta(milliseconds=1)


def _ms_since_epoch(instant: datetime) -> int:
    return (instant - EPOCH) // MILLISECOND


class _MutableClock:
    """Minimal clock whose instant can be moved in any direction."""

    def __init__(self, instant: datetime) -> None:
        self._instant = instant

    def now(self) -> datetime:
        return self._instant

    def monotonic_ns(self) -> int:
        return 0

    def set(self, instant: datetime) -> None:
        self._instant = instant


class _NaiveClock:
    """Clock that violates the UTC contract on purpose."""

    def now(self) -> datetime:
        return datetime(2026, 1, 1, tzinfo=UTC).replace(tzinfo=None)

    def monotonic_ns(self) -> int:
        return 0


@pytest.mark.unit
def test_uuid7_has_version_and_rfc4122_variant() -> None:
    value = uuid7(FixedClock(BASE))

    assert value.version == 7
    assert value.variant == uuid.RFC_4122


@pytest.mark.unit
def test_uuid7_embeds_the_clock_milliseconds() -> None:
    instant = FUTURE + timedelta(seconds=7, milliseconds=234)
    value = uuid7(FixedClock(instant))

    assert value.int >> 80 == _ms_since_epoch(instant)


@pytest.mark.unit
def test_uuid7_is_unique_and_ordered_across_increasing_milliseconds() -> None:
    clock = FixedClock(BASE)
    values = []
    for _ in range(1000):
        values.append(uuid7(clock))
        clock.tick(0.001)

    assert len(set(values)) == 1000
    assert all(previous.int < current.int for previous, current in itertools.pairwise(values))

    timestamps = [value.int >> 80 for value in values]
    assert all(previous <= current for previous, current in itertools.pairwise(timestamps))


@pytest.mark.unit
def test_uuid7_is_strictly_increasing_within_one_millisecond() -> None:
    clock = FixedClock(BASE)
    values = [uuid7(clock) for _ in range(100)]

    assert all(previous.int < current.int for previous, current in itertools.pairwise(values))
    assert len({value.int >> 80 for value in values}) == 1


@pytest.mark.unit
def test_uuid7_clamps_when_the_wall_clock_moves_backwards() -> None:
    clock = _MutableClock(BASE)
    before = uuid7(clock)

    clock.set(BASE - timedelta(hours=1))
    after = uuid7(clock)

    assert after.int > before.int
    assert after.int >> 80 == before.int >> 80


@pytest.mark.unit
def test_uuid7_rejects_a_naive_clock() -> None:
    with pytest.raises(ValidationFailure, match="timezone-aware"):
        uuid7(_NaiveClock())


@pytest.mark.unit
def test_uuid7_rejects_timestamps_before_the_unix_epoch() -> None:
    with pytest.raises(ValidationFailure, match="48-bit"):
        uuid7(FixedClock(datetime(1969, 12, 31, tzinfo=UTC)))


@pytest.mark.unit
def test_message_and_experiment_ids_carry_their_prefix() -> None:
    clock = FixedClock(BASE)

    message_id = new_message_id(clock)
    experiment_id = new_experiment_id(clock)

    assert message_id.startswith(f"{MESSAGE_ID_PREFIX}_")
    assert experiment_id.startswith(f"{EXPERIMENT_ID_PREFIX}_")
    assert len(message_id) == len(MESSAGE_ID_PREFIX) + 1 + 32
    assert len(experiment_id) == len(EXPERIMENT_ID_PREFIX) + 1 + 32
    assert SUPPORTED_ID_PREFIXES == (MESSAGE_ID_PREFIX, EXPERIMENT_ID_PREFIX)


@pytest.mark.unit
def test_prefixed_ids_round_trip_to_uuid7() -> None:
    clock = FixedClock(BASE)

    parsed_message = parse_prefixed_id(new_message_id(clock), MESSAGE_ID_PREFIX)
    parsed_experiment = parse_prefixed_id(new_experiment_id(clock), EXPERIMENT_ID_PREFIX)

    assert parsed_message.version == 7
    assert parsed_experiment.version == 7
    assert parsed_message.variant == uuid.RFC_4122


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "prefix", "expected_message"),
    [
        ("not-an-id", "msg", "expected prefix"),
        ("msg_abc", "msg", "32 lowercase hexadecimal"),
        (f"msg_{'A' * 32}", "msg", "32 lowercase hexadecimal"),
        (f"msg_{'z' * 32}", "msg", "32 lowercase hexadecimal"),
        (f"msg_{'0' * 12}7{'0' * 3}8{'0' * 15}", "exp", "expected prefix"),
        (f"msg_{uuid.uuid4().hex}", "msg", "version 7"),
        (f"msg_{'0' * 31}", "msg", "32 lowercase hexadecimal"),
        (f"msg_{'0' * 33}", "msg", "32 lowercase hexadecimal"),
        (new_message_id(FixedClock(BASE)), "Msg", "id prefix"),
        (new_message_id(FixedClock(BASE)), "", "id prefix"),
        (new_message_id(FixedClock(BASE)), "message", "expected prefix"),
    ],
)
def test_parse_prefixed_id_rejects_malformed_values(
    value: str,
    prefix: str,
    expected_message: str,
) -> None:
    with pytest.raises(ValidationFailure, match=expected_message):
        parse_prefixed_id(value, prefix)


@pytest.mark.unit
def test_parse_prefixed_id_rejects_non_v7_uuid_payload() -> None:
    payload = uuid.uuid4().hex
    assert uuid.UUID(hex=payload).version == 4
    with pytest.raises(ValidationFailure, match="version 7"):
        parse_prefixed_id(f"msg_{payload}", "msg")


@pytest.mark.unit
def test_fixed_clock_requires_a_timezone() -> None:
    naive = datetime(2026, 1, 1, tzinfo=UTC).replace(tzinfo=None)
    with pytest.raises(ValidationFailure, match="timezone-aware"):
        FixedClock(naive)


@pytest.mark.unit
def test_fixed_clock_requires_non_negative_monotonic_origin() -> None:
    with pytest.raises(ValidationFailure, match="non-negative"):
        FixedClock(BASE, start_monotonic_ns=-1)


@pytest.mark.unit
def test_fixed_clock_tick_advances_time_and_monotonic_counter() -> None:
    clock = FixedClock(BASE, start_monotonic_ns=10)

    advanced = clock.tick(1.5)

    assert advanced == BASE + timedelta(seconds=1.5)
    assert clock.now() == advanced
    assert clock.monotonic_ns() == 10 + 1_500_000_000


@pytest.mark.unit
def test_fixed_clock_zero_tick_keeps_the_instant() -> None:
    clock = FixedClock(BASE)

    advanced = clock.tick(0)

    assert advanced == BASE
    assert clock.monotonic_ns() == 0


@pytest.mark.unit
def test_fixed_clock_sub_nanosecond_tick_still_advances_the_counter() -> None:
    clock = FixedClock(BASE)

    clock.tick(1e-12)

    assert clock.monotonic_ns() == 1


@pytest.mark.unit
@pytest.mark.parametrize("seconds", [-0.001, float("nan"), float("inf"), float("-inf")])
def test_fixed_clock_rejects_invalid_ticks(seconds: float) -> None:
    with pytest.raises(ValidationFailure, match="non-negative"):
        FixedClock(BASE).tick(seconds)


@pytest.mark.unit
def test_system_clock_satisfies_the_protocol() -> None:
    clock = SystemClock()

    assert isinstance(clock, Clock)
    assert clock.now().tzinfo is UTC
    assert clock.monotonic_ns() > 0
