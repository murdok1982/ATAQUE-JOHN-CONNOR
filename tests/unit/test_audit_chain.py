"""Append-only audit chain: twenty linked entries, trigger refusal and tamper detection.

This suite is the executable evidence for ``SPEC.md`` AC-31 and REQ-36:

* twenty entries appended through :class:`~john_connor.forensics.audit.AuditService` form one chain:
  the first ``prev_entry_hash`` is the 64-zero genesis, every later entry links to the previous
  ``entry_hash``, and :meth:`AuditService.verify` reports the chain valid;
* a direct SQL ``UPDATE`` or ``DELETE`` is refused by the database trigger
  (``audit_chain is append-only``), so an operator cannot rewrite history through the normal SQL
  surface;
* an edit made *out of band* (trigger dropped, or a forged row inserted, which no trigger blocks) is
  detected by the verifier, which names the first invalid ``seq``;
* :meth:`AuditService.verify` and the exported dictionaries both carry ``prev_entry_hash`` and
  ``entry_hash``, so a consumer can re-verify a slice of evidence without the database;
* the export is a read-only projection: it never mutates, reorders or drops entries, and an inverted
  window is a validation failure rather than a silent empty result.

Everything is real: a migrated SQLite database on a temporary path, the real repository and the real
triggers. No network, no model, no pickle.
"""

from __future__ import annotations

import itertools
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

# Import-order guard: ``storage.repositories`` imports ``experiments.definition``, whose package
# ``__init__`` imports ``experiments.runner``, which imports ``storage.repositories`` again. The
# composition root imports ``experiments`` first; this suite mirrors that order. The cycle itself is
# outside this task's scope.
import john_connor.experiments  # noqa: F401
from john_connor.core.clock import FixedClock
from john_connor.core.errors import ValidationFailure
from john_connor.forensics.audit import EXPORT_FIELDS, AuditService
from john_connor.forensics.events import EVENT_GENESIS_HASH
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import AUDIT_GENESIS_HASH, Repositories

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
ACTOR = "system:audit-test"
ACTION = "MESSAGE_DECIDED"
ENTRY_COUNT = 20


@dataclass(frozen=True, slots=True)
class AuditStack:
    """A migrated database, the repository and the audited service."""

    repositories: Repositories
    service: AuditService
    clock: FixedClock
    database_path: Path


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[AuditStack]:
    path = tmp_path / "jc.db"
    database = Database(path)
    MigrationRunner(database).migrate()
    clock = FixedClock(NOW)
    repositories = Repositories(database, clock=clock)
    try:
        yield AuditStack(
            repositories=repositories,
            service=AuditService(repositories, clock),
            clock=clock,
            database_path=path,
        )
    finally:
        database.dispose()


def _record_entries(stack: AuditStack, count: int = ENTRY_COUNT) -> list[str]:
    """Append ``count`` entries, one per second, and return their payload digests."""
    digests: list[str] = []
    for index in range(count):
        digest = f"{index:064x}"
        stack.service.record(ACTOR, ACTION, f"message-{index}", digest)
        digests.append(digest)
        stack.clock.tick(1)
    return digests


def _raw_connection(path: Path) -> sqlite3.Connection:
    """Open an out-of-band connection that bypasses the repository contract."""
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA busy_timeout=5000")
    return connection


def test_twenty_entries_form_one_valid_chain(stack: AuditStack) -> None:
    """Twenty appends produce twenty linked entries and a valid chain."""
    digests = _record_entries(stack)

    verification = stack.service.verify()

    assert verification.valid is True
    assert verification.entries == ENTRY_COUNT
    assert verification.first_invalid_seq is None

    entries = stack.repositories.audit.list_entries(limit=ENTRY_COUNT, offset=0)
    assert len(entries) == ENTRY_COUNT
    assert [entry.seq for entry in entries] == list(range(1, ENTRY_COUNT + 1))
    assert [entry.payload_hash for entry in entries] == digests
    assert entries[0].prev_entry_hash == AUDIT_GENESIS_HASH
    assert entries[0].prev_entry_hash == EVENT_GENESIS_HASH
    for previous, current in itertools.pairwise(entries):
        assert current.prev_entry_hash == previous.entry_hash
    assert len({entry.entry_hash for entry in entries}) == ENTRY_COUNT
    installed = [entry.occurred_at for entry in entries]
    assert installed == sorted(installed)
    assert all(instant >= NOW for instant in installed)


def test_export_carries_both_hashes_and_filters_by_window(stack: AuditStack) -> None:
    """The export is a JSON-ready, hash-bearing projection in sequence order."""
    _record_entries(stack)
    entries = stack.repositories.audit.list_entries(limit=ENTRY_COUNT, offset=0)

    exported = stack.service.export_entries()

    assert len(exported) == ENTRY_COUNT
    assert [document["seq"] for document in exported] == list(range(1, ENTRY_COUNT + 1))
    for document, entry in zip(exported, entries, strict=True):
        assert tuple(document) == EXPORT_FIELDS
        assert document["entry_hash"] == entry.entry_hash
        assert document["prev_entry_hash"] == entry.prev_entry_hash
        assert document["payload_hash"] == entry.payload_hash
        assert document["actor"] == ACTOR
        assert document["action"] == ACTION
        assert document["subject"] == f"message-{entry.seq - 1}"
        assert document["signature"] is None
        assert document["occurred_at"] == entry.occurred_at.isoformat(timespec="microseconds")

    windowed = stack.service.export_entries(
        since=NOW + timedelta(seconds=5),
        until=NOW + timedelta(seconds=10),
    )
    assert [document["seq"] for document in windowed] == [6, 7, 8, 9, 10, 11]

    with pytest.raises(ValidationFailure):
        stack.service.export_entries(
            since=NOW + timedelta(seconds=10),
            until=NOW + timedelta(seconds=5),
        )


def test_update_is_refused_by_the_append_only_trigger(stack: AuditStack) -> None:
    """The normal SQL surface cannot rewrite a recorded decision."""
    _record_entries(stack, count=3)
    connection = _raw_connection(stack.database_path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            connection.execute(
                "UPDATE audit_chain SET payload_hash = ? WHERE seq = 2",
                ("f" * 64,),
            )
        connection.rollback()
    finally:
        connection.close()

    assert stack.service.verify().valid is True


def test_delete_is_refused_by_the_append_only_trigger(stack: AuditStack) -> None:
    """An inconvenient decision cannot be deleted from the evidence."""
    _record_entries(stack, count=3)
    connection = _raw_connection(stack.database_path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            connection.execute("DELETE FROM audit_chain WHERE seq = 3")
        connection.rollback()
    finally:
        connection.close()

    assert stack.service.verify().valid is True
    assert len(stack.service.export_entries()) == 3


def test_out_of_band_update_is_detected_at_the_first_invalid_seq(stack: AuditStack) -> None:
    """Dropping the trigger and editing history is detected, naming the edited ``seq``."""
    _record_entries(stack)
    connection = _raw_connection(stack.database_path)
    try:
        connection.execute("DROP TRIGGER audit_chain_no_update")
        connection.execute(
            "UPDATE audit_chain SET payload_hash = ? WHERE seq = 7",
            ("e" * 64,),
        )
        connection.commit()
    finally:
        connection.close()

    verification = stack.service.verify()

    assert verification.valid is False
    assert verification.entries == ENTRY_COUNT
    assert verification.first_invalid_seq == 7

    exported = stack.service.export_entries()
    assert [document["seq"] for document in exported] == list(range(1, ENTRY_COUNT + 1))
    assert exported[6]["payload_hash"] == "e" * 64
    stored = stack.repositories.audit.list_entries(limit=ENTRY_COUNT, offset=0)[6]
    assert exported[6]["entry_hash"] == stored.entry_hash


def test_out_of_band_forged_row_is_detected_at_the_first_invalid_seq(stack: AuditStack) -> None:
    """A forged append (no trigger covers INSERT) is rejected by the recomputation."""
    _record_entries(stack, count=4)
    tail = stack.repositories.audit.list_entries(limit=4, offset=0)[-1]
    forged_at = NOW + timedelta(seconds=4)
    connection = _raw_connection(stack.database_path)
    try:
        connection.execute(
            "INSERT INTO audit_chain (seq, occurred_at, actor, action, subject, payload_hash,"
            " prev_entry_hash, entry_hash, signature)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            (
                5,
                forged_at.isoformat(timespec="microseconds"),
                ACTOR,
                ACTION,
                "forged-subject",
                "d" * 64,
                tail.entry_hash,
                "f" * 64,
            ),
        )
        connection.commit()
    finally:
        connection.close()

    verification = stack.service.verify()

    assert verification.valid is False
    assert verification.first_invalid_seq == 5
    assert len(stack.service.export_entries()) == 5
    assert stack.service.export_entries()[-1]["subject"] == "forged-subject"


def test_missing_seq_gap_is_detected(stack: AuditStack) -> None:
    """A deleted middle row is detectable even when every remaining hash is self-consistent."""
    _record_entries(stack, count=4)
    connection = _raw_connection(stack.database_path)
    try:
        connection.execute("DROP TRIGGER audit_chain_no_delete")
        connection.execute("DELETE FROM audit_chain WHERE seq = 3")
        connection.commit()
    finally:
        connection.close()

    verification = stack.service.verify()

    assert verification.valid is False
    assert verification.first_invalid_seq == 4


def test_record_rejects_a_malformed_digest_and_actor(stack: AuditStack) -> None:
    """The service does not invent evidence from malformed input."""
    with pytest.raises(ValidationFailure):
        stack.service.record(ACTOR, ACTION, "subject", "not-a-digest")
    with pytest.raises(ValidationFailure):
        stack.service.record("SYSTEM:AUDIT", ACTION, "subject", "a" * 64)
    with pytest.raises(ValidationFailure):
        stack.service.record(ACTOR, "not-an-action", "subject", "a" * 64)

    assert stack.service.export_entries() == []
    assert stack.service.verify().entries == 0
    assert stack.service.verify().valid is True


def test_service_rejects_malformed_collaborators(tmp_path: Path) -> None:
    """Wiring errors are caught at construction, not on the first audit write."""
    database = Database(tmp_path / "jc.db")
    MigrationRunner(database).migrate()
    try:
        repositories = Repositories(database, clock=FixedClock(NOW))
        with pytest.raises(ValidationFailure):
            AuditService(repositories, "not-a-clock")  # type: ignore[arg-type]
        with pytest.raises(ValidationFailure):
            AuditService(object(), FixedClock(NOW))  # type: ignore[arg-type]
    finally:
        database.dispose()


@pytest.mark.unit
def test_append_only_and_tamper_detection(stack: AuditStack) -> None:
    """AC-31: triggers refuse updates; out-of-band rewriting breaks the chain at the first seq."""
    _record_entries(stack, count=4)
    connection = _raw_connection(stack.database_path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            connection.execute("UPDATE audit_chain SET payload_hash = ? WHERE seq = 2", ("f" * 64,))
        connection.rollback()
        connection.execute("DROP TRIGGER audit_chain_no_update")
        connection.execute("UPDATE audit_chain SET payload_hash = ? WHERE seq = 2", ("e" * 64,))
        connection.commit()
    finally:
        connection.close()
    verification = stack.service.verify()
    assert verification.valid is False
    assert verification.first_invalid_seq == 2
