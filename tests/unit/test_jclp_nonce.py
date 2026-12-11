"""Unit tests for the nonce replay cache (JC-063, AC-23, T-03).

The cache must accept a nonce once, reject a second attempt with the stable ``REPLAY_DETECTED``
code, forget entries only after they expire, hydrate persisted nonces from the message repository,
and remain correct under concurrent reservations.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from john_connor.core.errors import ValidationFailure
from john_connor.protocol import nonce as nonce_module
from john_connor.protocol.codes import RejectionCode, rejection_http_status
from john_connor.protocol.nonce import (
    EnvelopeExpired,
    NonceCache,
    NonceReservation,
    ReplayDetected,
    new_nonce,
)

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
NONCE = "0f" * 16


@dataclass(frozen=True, slots=True)
class _StoredNonce:
    nonce: str
    issued_at: datetime
    expires_at: datetime


class _FakeMessages:
    """Deterministic stand-in for ``MessagesRepository.list``."""

    def __init__(self, rows: list[_StoredNonce]) -> None:
        self.rows = rows
        self.calls: list[tuple[int, int]] = []

    def list(
        self,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[_StoredNonce], int]:
        self.calls.append((limit, offset))
        return self.rows[offset : offset + limit], len(self.rows)


def _reserve(cache: NonceCache, nonce: str = NONCE, *, now: datetime = NOW) -> NonceReservation:
    return cache.check_and_reserve(
        nonce,
        issued_at=now - timedelta(seconds=1),
        expires_at=now + timedelta(seconds=60),
        now=now,
    )


def test_new_nonce_is_128_bits_of_lowercase_hex() -> None:
    nonce = new_nonce()

    assert re.fullmatch(r"[0-9a-f]{32}", nonce) is not None
    assert new_nonce() != nonce


def test_error_problem_documents_carry_the_wire_rejection_code() -> None:
    cache = NonceCache()
    _reserve(cache)

    with pytest.raises(ReplayDetected) as excinfo:
        _reserve(cache)

    problem = excinfo.value.to_problem(request_id="req-1")
    assert problem["details"]["rejection_code"] == "REPLAY_DETECTED"
    assert problem["details"]["severity"] == "MEDIUM"
    assert problem["status"] == 409


def test_expired_error_problem_document_carries_the_wire_code() -> None:
    with pytest.raises(EnvelopeExpired) as excinfo:
        NonceCache().check_and_reserve(
            NONCE,
            issued_at=NOW - timedelta(seconds=2),
            expires_at=NOW - timedelta(seconds=1),
            now=NOW,
        )

    assert excinfo.value.to_problem()["details"]["rejection_code"] == "EXPIRED_ENVELOPE"


def test_reservation_value_object_rejects_an_impossible_window() -> None:
    with pytest.raises(ValidationFailure, match="expires_at"):
        NonceReservation(
            nonce=NONCE,
            issued_at=NOW,
            expires_at=NOW,
            reserved_at=NOW,
        )
    with pytest.raises(ValidationFailure, match="nonce"):
        NonceReservation(
            nonce="bad",
            issued_at=NOW,
            expires_at=NOW + timedelta(seconds=1),
            reserved_at=NOW,
        )


def test_first_reservation_is_accepted_and_second_is_a_replay() -> None:
    cache = NonceCache()

    reservation = _reserve(cache)

    assert reservation.nonce == NONCE
    assert reservation.issued_at == NOW - timedelta(seconds=1)
    assert reservation.expires_at == NOW + timedelta(seconds=60)
    assert reservation.reserved_at == NOW
    assert len(cache) == 1

    with pytest.raises(ReplayDetected) as excinfo:
        _reserve(cache)

    assert excinfo.value.code == "jc.protocol.nonce_replay"
    assert excinfo.value.http_status == 409
    assert excinfo.value.severity == "MEDIUM"
    assert excinfo.value.details["rejection_code"] == RejectionCode.NONCE_REPLAY.value
    assert rejection_http_status(RejectionCode.NONCE_REPLAY) == 409
    assert len(cache) == 1


def test_expired_entries_are_purged_and_the_nonce_can_be_reserved_again() -> None:
    cache = NonceCache()
    _reserve(cache, now=NOW)

    later = NOW + timedelta(seconds=61)
    assert cache.purge_expired(later) == 1
    assert len(cache) == 0

    renewed = cache.check_and_reserve(
        NONCE,
        issued_at=later,
        expires_at=later + timedelta(seconds=60),
        now=later,
    )
    assert renewed.reserved_at == later


def test_purge_keeps_unexpired_entries() -> None:
    cache = NonceCache()
    _reserve(cache, now=NOW)

    assert cache.purge_expired(NOW + timedelta(seconds=1)) == 0
    assert len(cache) == 1


def test_already_expired_window_is_rejected_before_reservation() -> None:
    cache = NonceCache()

    with pytest.raises(EnvelopeExpired, match="expired") as excinfo:
        cache.check_and_reserve(
            NONCE,
            issued_at=NOW - timedelta(seconds=120),
            expires_at=NOW,
            now=NOW,
        )

    assert excinfo.value.details["rejection_code"] == RejectionCode.EXPIRED.value
    assert len(cache) == 0


def test_invalid_window_and_nonce_are_rejected() -> None:
    cache = NonceCache()

    with pytest.raises(ValidationFailure, match="expires_at"):
        cache.check_and_reserve(
            NONCE,
            issued_at=NOW,
            expires_at=NOW,
            now=NOW,
        )
    with pytest.raises(ValidationFailure, match="nonce"):
        cache.check_and_reserve(
            "0f" * 15,
            issued_at=NOW,
            expires_at=NOW + timedelta(seconds=1),
            now=NOW,
        )


def test_hydration_rejects_a_nonce_persisted_by_a_previous_process() -> None:
    stored = _StoredNonce(
        nonce=NONCE,
        issued_at=NOW - timedelta(seconds=10),
        expires_at=NOW + timedelta(seconds=600),
    )
    messages = _FakeMessages([stored])
    cache = NonceCache(messages=messages)

    with pytest.raises(ReplayDetected):
        _reserve(cache)

    assert messages.calls == [(500, 0)]


def test_hydration_ignores_expired_rows_and_pages_through_the_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nonce_module, "_HYDRATION_PAGE_SIZE", 2)
    rows = [
        _StoredNonce(
            nonce=f"{index:032x}",
            issued_at=NOW - timedelta(seconds=10),
            expires_at=NOW - timedelta(seconds=1),
        )
        for index in range(1, 4)
    ]
    messages = _FakeMessages(rows)
    cache = NonceCache(messages=messages)

    reservation = _reserve(cache, nonce="f" * 32)

    assert reservation.nonce == "f" * 32
    assert messages.calls == [(2, 0), (2, 2)]


def test_hydration_rejects_a_malformed_persisted_nonce() -> None:
    messages = _FakeMessages(
        [
            _StoredNonce(
                nonce="not-a-nonce",
                issued_at=NOW - timedelta(seconds=1),
                expires_at=NOW + timedelta(seconds=60),
            )
        ]
    )
    cache = NonceCache(messages=messages)

    with pytest.raises(ValidationFailure, match="nonce"):
        _reserve(cache)


def test_hydration_failure_does_not_mark_the_cache_as_loaded() -> None:
    class _FlakyMessages(_FakeMessages):
        def __init__(self) -> None:
            super().__init__([])
            self.failures = 1

        def list(
            self,
            status: str | None = None,
            limit: int = 50,
            offset: int = 0,
        ) -> tuple[list[_StoredNonce], int]:
            if self.failures:
                self.failures -= 1
                raise RuntimeError("database temporarily unavailable")
            return super().list(status=status, limit=limit, offset=offset)

    messages = _FlakyMessages()
    cache = NonceCache(messages=messages)

    with pytest.raises(RuntimeError, match="temporarily unavailable"):
        _reserve(cache)

    # The first attempt failed closed; the second retries hydration instead of trusting an empty
    # in-memory view, and only then reserves the nonce.
    assert _reserve(cache).nonce == NONCE


def test_concurrent_reservations_accept_exactly_one() -> None:
    cache = NonceCache()

    def attempt(_: int) -> bool:
        try:
            _reserve(cache)
        except ReplayDetected:
            return False
        return True

    with ThreadPoolExecutor(max_workers=16) as pool:
        outcomes = list(pool.map(attempt, range(64)))

    assert outcomes.count(True) == 1
    assert len(cache) == 1
