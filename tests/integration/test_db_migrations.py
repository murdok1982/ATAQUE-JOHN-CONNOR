"""Integration tests for the SQLite layer: pragmas, the 11-table schema and migrations.

This module is the executable evidence for:

* ``SPEC.md`` AC-04 -> ``test_migrations_idempotent_and_wal``: migrations run twice, all eleven
  tables exist, ``PRAGMA journal_mode`` is ``wal`` and the second run reports ``applied=0``.
* ``ARCHITECTURE.md §3``: foreign keys are enforced, every documented ``CHECK`` rejects an unknown
  enum value or an out-of-budget number, ``audit_chain``/``security_events`` are append-only and
  ``artifacts`` is write-once.
* ``ARCHITECTURE.md §3`` + REQ-04: the migration ledger is forward-only, tamper-evident
  (checksum), contiguous (no gaps) and transactional (a failing migration rolls back and leaves
  the database at the previous version).

Every row inserted here satisfies the declared foreign keys: helpers create the parent models,
run and artifact first, so a constraint failure can only mean the constraint under test.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError as SqlIntegrityError

from john_connor.core.errors import IntegrityError
from john_connor.storage.db import Database, StorageConfigurationError
from john_connor.storage.migrations import (
    MIGRATION,
    Migration,
    MigrationError,
    MigrationRunner,
    MigrationStatus,
)
from john_connor.storage.tables import INDEX_DDL, TABLE_DDL, TABLE_NAMES, TRIGGER_DDL

pytestmark = pytest.mark.integration

NOW = "2026-12-11T00:00:00.000000+00:00"
LATER = "2026-12-11T00:15:00.000000+00:00"
ZERO_HASH = "0" * 64


# --------------------------------------------------------------------------------------------------
# Helpers: deterministic identifiers plus the minimum FK-satisfying rows.
# --------------------------------------------------------------------------------------------------


def _uuid(value: int) -> str:
    """Return a deterministic, 36-character UUIDv7-shaped identifier."""
    return f"00000000-0000-7000-8000-{value:012d}"


def _digest(label: str) -> str:
    """Return a deterministic 64-hex SHA-256 digest for content-addressed columns."""
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _insert_experiment(connection: Connection, *, experiment_id: str, slug: str) -> None:
    connection.exec_driver_sql(
        "INSERT INTO experiments (id, slug, title, stage, hypothesis_refs, design_json, status,"
        " created_at) VALUES (?, ?, 'Latent transfer at layer 2', 1, 'H1,H3', '{}', 'LOCKED', ?)",
        (experiment_id, slug, NOW),
    )


def _insert_run(
    connection: Connection,
    *,
    run_id: str,
    experiment_id: str,
    seed: int = 0,
) -> None:
    connection.exec_driver_sql(
        "INSERT INTO runs (id, experiment_id, seed, config_json, env_json, manifest_hash, status,"
        " error, started_at, finished_at)"
        " VALUES (?, ?, ?, '{}', '{}', ?, 'RUNNING', NULL, ?, NULL)",
        (run_id, experiment_id, seed, _digest(f"manifest:{run_id}"), NOW),
    )


def _insert_artifact(
    connection: Connection,
    *,
    digest: str,
    path: str,
    producer_run_id: str | None = None,
    size_bytes: int = 4096,
    kind: str = "tensor",
) -> None:
    connection.exec_driver_sql(
        "INSERT INTO artifacts (hash, kind, media_type, size_bytes, path, producer_run_id,"
        " created_at) VALUES (?, ?, 'application/x-safetensors', ?, ?, ?, ?)",
        (digest, kind, size_bytes, path, producer_run_id, NOW),
    )


def _insert_model(
    connection: Connection,
    *,
    model_id: str,
    name: str,
    provenance_status: str = "EXPERIMENTAL",
) -> None:
    connection.exec_driver_sql(
        "INSERT INTO models (id, name, family, architecture, source_path, source_kind,"
        " config_digest, weights_digest, param_count, tensor_count, hidden_size, num_layers,"
        " vocab_size, dtype, provenance_status, provenance_manifest_id, notes, created_at)"
        " VALUES (?, ?, 'qwen2_moe', 'Qwen2MoeForCausalLM', ?, 'local_dir', ?, ?, 2623296, 79,"
        " 64, 2, 256, 'float32', ?, NULL, NULL, ?)",
        (
            model_id,
            name,
            f"/models/{name}",
            _digest(f"config:{name}"),
            _digest(f"weights:{name}"),
            provenance_status,
            NOW,
        ),
    )


def _insert_representation(
    connection: Connection,
    *,
    representation_id: str,
    model_id: str,
    artifact_hash: str,
    run_id: str | None = None,
) -> None:
    connection.exec_driver_sql(
        "INSERT INTO representations (id, model_id, run_id, layer_index, position_strategy,"
        " shape, dtype, stats_json, artifact_hash, created_at)"
        " VALUES (?, ?, ?, 2, 'mean', '[11,64]', 'float32', '{}', ?, ?)",
        (representation_id, model_id, run_id, artifact_hash, NOW),
    )


def _insert_adapter(
    connection: Connection,
    *,
    adapter_id: str,
    name: str,
    src_model_id: str,
    dst_model_id: str,
    artifact_hash: str,
    parameter_count: int,
) -> None:
    connection.exec_driver_sql(
        "INSERT INTO adapters (id, name, adapter_type, src_model_id, dst_model_id, src_dim,"
        " dst_dim, parameter_count, artifact_hash, manifest_hash, train_run_id, r2_score,"
        " baseline_delta, status, created_at)"
        " VALUES (?, ?, 'affine', ?, ?, 64, 64, ?, ?, ?, NULL, NULL, NULL, 'FITTED', ?)",
        (
            adapter_id,
            name,
            src_model_id,
            dst_model_id,
            parameter_count,
            artifact_hash,
            _digest(f"adapter-manifest:{name}"),
            NOW,
        ),
    )


def _insert_message(
    connection: Connection,
    *,
    row_id: str,
    sender_model_id: str,
    recipient_model_id: str,
    payload_hash: str,
    nonce: str,
) -> None:
    connection.exec_driver_sql(
        "INSERT INTO jclp_messages (id, message_id, protocol_version, sender_id, recipient_id,"
        " sender_model_id, recipient_model_id, adapter_id, payload_hash, payload_shape,"
        " payload_dtype, latent_stats_json, nonce, issued_at, expires_at, signed_digest,"
        " signature, signer_key_id, status, rejection_code, created_at)"
        " VALUES (?, ?, 1, 'sender-a', 'sender-b', ?, ?, NULL, ?, '[11,64]', 'float32', '{}', ?,"
        " ?, ?, ?, ?, 'key-a', 'QUEUED', NULL, ?)",
        (
            row_id,
            _uuid(500),
            sender_model_id,
            recipient_model_id,
            payload_hash,
            nonce,
            NOW,
            LATER,
            _digest(f"signed:{row_id}"),
            "ab" * 64,
            NOW,
        ),
    )


def _insert_security_event(
    connection: Connection,
    *,
    event_id: str,
    severity: str = "HIGH",
    entry_hash: str | None = None,
) -> None:
    connection.exec_driver_sql(
        "INSERT INTO security_events (id, occurred_at, severity, category, source, message_id,"
        " policy_id, model_id, actor_role, request_id, detail_json, prev_hash, entry_hash)"
        " VALUES (?, ?, ?, 'POLICY_DENY', 'policy', NULL, NULL, NULL, 'system', ?, '{}', ?, ?)",
        (
            event_id,
            NOW,
            severity,
            _uuid(700),
            ZERO_HASH,
            entry_hash if entry_hash is not None else _digest(f"event:{event_id}"),
        ),
    )


def _insert_audit_entry(connection: Connection, *, entry_hash: str) -> None:
    connection.exec_driver_sql(
        "INSERT INTO audit_chain (occurred_at, actor, action, subject, payload_hash,"
        " prev_entry_hash, entry_hash, signature)"
        " VALUES (?, 'system:pipeline', 'MESSAGE_DECIDED', ?, ?, ?, ?, NULL)",
        (NOW, _uuid(900), _digest("decision"), ZERO_HASH, entry_hash),
    )


# --------------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    """A file-backed database under the test's temporary directory."""
    instance = Database(tmp_path / "jc.db")
    try:
        yield instance
    finally:
        instance.dispose()


@pytest.fixture
def migrated(database: Database) -> Database:
    """An empty database with the initial migration applied."""
    MigrationRunner(database).migrate()
    return database


@pytest.fixture
def seeded(migrated: Database) -> Database:
    """Migrated database plus the minimum rows needed to insert children legally."""
    with migrated.transaction(write=True) as connection:
        _insert_experiment(connection, experiment_id=_uuid(1), slug="EXP-S1-001")
        _insert_run(connection, run_id=_uuid(2), experiment_id=_uuid(1))
        _insert_artifact(
            connection,
            digest=_digest("payload:tensor"),
            path="tensor/payload.npy",
            producer_run_id=_uuid(2),
        )
        _insert_model(connection, model_id=_uuid(3), name="moe_v7")
        _insert_model(connection, model_id=_uuid(4), name="moe_v8")
    return migrated


# --------------------------------------------------------------------------------------------------
# AC-04: idempotency, WAL and the full schema
# --------------------------------------------------------------------------------------------------


def test_migrations_idempotent_and_wal(database: Database) -> None:
    """AC-04: two consecutive runs leave 11 tables, WAL mode and ``applied=0`` the second time."""
    runner = MigrationRunner(database)
    assert runner.status().current == 0
    assert runner.status().pending == (1,)

    first = runner.migrate()
    assert first.applied == 1
    assert first.skipped == 0
    assert first.current == 1
    assert first.applied_versions == (1,)

    with database.connect() as connection:
        rows = connection.exec_driver_sql(
            "SELECT type, name FROM sqlite_master WHERE type IN ('table', 'index', 'trigger')"
        ).all()
        journal_mode = connection.exec_driver_sql("PRAGMA journal_mode").scalar_one()
        foreign_keys = connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one()
        busy_timeout = connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one()
        synchronous = connection.exec_driver_sql("PRAGMA synchronous").scalar_one()
        trusted_schema = connection.exec_driver_sql("PRAGMA trusted_schema").scalar_one()
        recursive_triggers = connection.exec_driver_sql("PRAGMA recursive_triggers").scalar_one()
        ledger_rows = connection.exec_driver_sql(
            "SELECT version, applied_at FROM schema_migrations"
        ).all()

    tables = {name for kind, name in rows if kind == "table"}
    user_tables = {name for name in tables if not name.startswith("sqlite_")}
    indexes = {name for kind, name in rows if kind == "index"}
    triggers = {name for kind, name in rows if kind == "trigger"}

    assert user_tables == TABLE_NAMES | {"schema_migrations"}
    assert len(TABLE_NAMES) == 11
    assert indexes >= {statement.split()[2] for statement in INDEX_DDL}
    assert triggers == {statement.split()[2] for statement in TRIGGER_DDL}
    assert journal_mode == "wal"
    assert foreign_keys == 1
    assert busy_timeout == 5000
    assert synchronous == 1
    assert trusted_schema == 0
    assert recursive_triggers == 1
    assert [row[0] for row in ledger_rows] == [1]

    second = runner.migrate()
    assert second.applied == 0
    assert second.skipped == 1
    assert second.current == 1
    assert second.applied_versions == ()
    assert runner.status().is_up_to_date

    with database.connect() as connection:
        entries_after = connection.exec_driver_sql(
            "SELECT version, applied_at FROM schema_migrations"
        ).all()
    # The second run must not rewrite the ledger: same version, same applied_at timestamp.
    assert entries_after == ledger_rows


def test_pragmas_hold_on_every_pooled_connection(migrated: Database) -> None:
    """Pragmas are per connection; three checkouts must all report the verified contract."""
    for _ in range(3):
        with migrated.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA journal_mode").scalar_one() == "wal"
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            assert connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one() == 5000
            assert connection.exec_driver_sql("PRAGMA trusted_schema").scalar_one() == 0
            assert connection.exec_driver_sql("PRAGMA recursive_triggers").scalar_one() == 1


def test_status_is_read_only_before_migrating(database: Database) -> None:
    """``status()`` reports the empty schema without creating the ledger."""
    status = MigrationRunner(database).status()
    assert isinstance(status, MigrationStatus)
    assert status.current == 0
    assert status.latest == 1
    assert status.pending == (1,)
    assert status.applied == ()
    assert not status.is_up_to_date
    with database.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
            ).first()
            is None
        )
    assert status.to_dict()["current"] == 0


def test_schema_version_report_and_health(database: Database) -> None:
    """After migrating, the report and the health probe agree with the file on disk."""
    assert database.is_healthy() is True
    assert database.path is not None
    assert database.path.is_absolute()
    assert database.is_memory is False

    report = MigrationRunner(database).migrate()
    status = MigrationRunner(database).status()

    assert report.to_dict() == {
        "applied": 1,
        "skipped": 0,
        "current": 1,
        "applied_versions": [1],
    }
    assert status.current == 1
    assert status.latest == 1
    assert status.pending == ()
    assert [record.version for record in status.applied] == [1]
    assert status.applied[0].name == "initial"
    assert status.applied[0].checksum == MIGRATION.checksum
    assert status.applied[0].applied_at.endswith("+00:00")
    assert database.is_healthy() is True


def test_migration_checksum_is_derived_from_statements() -> None:
    """The ledger identity is the SHA-256 of the joined statements, not a hand-written constant."""
    expected = hashlib.sha256(
        "\n".join(TABLE_DDL + INDEX_DDL + TRIGGER_DDL).encode("utf-8")
    ).hexdigest()
    assert MIGRATION.checksum == expected
    assert len(MIGRATION.statements) == len(TABLE_DDL) + len(INDEX_DDL) + len(TRIGGER_DDL)


# --------------------------------------------------------------------------------------------------
# Foreign keys
# --------------------------------------------------------------------------------------------------


def test_foreign_key_violation_is_rejected(seeded: Database) -> None:
    """A representation pointing at an unregistered model is refused and nothing is committed."""
    payload_hash = _digest("payload:tensor")
    with (
        pytest.raises(SqlIntegrityError, match="FOREIGN KEY"),
        seeded.transaction(write=True) as connection,
    ):
        _insert_representation(
            connection,
            representation_id=_uuid(20),
            model_id=_uuid(999),  # unknown model
            artifact_hash=payload_hash,
        )
    with seeded.connect() as connection:
        assert connection.exec_driver_sql("SELECT COUNT(*) FROM representations").scalar_one() == 0


def test_model_with_representations_cannot_be_deleted(seeded: Database) -> None:
    """``ON DELETE RESTRICT`` protects scientific data from a cascade."""
    payload_hash = _digest("payload:tensor")
    with seeded.transaction(write=True) as connection:
        _insert_representation(
            connection,
            representation_id=_uuid(21),
            model_id=_uuid(3),
            artifact_hash=payload_hash,
            run_id=_uuid(2),
        )
    with (
        pytest.raises(SqlIntegrityError, match="FOREIGN KEY"),
        seeded.transaction(write=True) as connection,
    ):
        connection.exec_driver_sql("DELETE FROM models WHERE id = ?", (_uuid(3),))
    with seeded.connect() as connection:
        assert connection.exec_driver_sql("SELECT COUNT(*) FROM representations").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT COUNT(*) FROM models").scalar_one() == 2


# --------------------------------------------------------------------------------------------------
# CHECK constraints
# --------------------------------------------------------------------------------------------------


def test_invalid_provenance_status_is_rejected(migrated: Database) -> None:
    """Provenance is a closed enum; ``TRUSTED`` is not a state this platform can store."""
    with (
        pytest.raises(SqlIntegrityError, match="CHECK constraint failed"),
        migrated.transaction(write=True) as connection,
    ):
        _insert_model(
            connection,
            model_id=_uuid(30),
            name="moe_unverified",
            provenance_status="TRUSTED",
        )
    with migrated.connect() as connection:
        assert connection.exec_driver_sql("SELECT COUNT(*) FROM models").scalar_one() == 0


def test_invalid_severity_is_rejected(migrated: Database) -> None:
    """Security event severity mirrors the audit severity enum exactly."""
    with (
        pytest.raises(SqlIntegrityError, match="CHECK constraint failed"),
        migrated.transaction(write=True) as connection,
    ):
        _insert_security_event(connection, event_id=_uuid(31), severity="SEVERE")


def test_adapter_parameter_budget_is_a_schema_constraint(seeded: Database) -> None:
    """201_000 parameters exceed the 200_000 budget the schema enforces, not merely a convention."""
    payload_hash = _digest("payload:tensor")
    with seeded.transaction(write=True) as connection:
        _insert_adapter(
            connection,
            adapter_id=_uuid(32),
            name="affine-within-budget",
            src_model_id=_uuid(3),
            dst_model_id=_uuid(4),
            artifact_hash=payload_hash,
            parameter_count=200_000,
        )
    with (
        pytest.raises(SqlIntegrityError, match="CHECK constraint failed"),
        seeded.transaction(write=True) as connection,
    ):
        _insert_adapter(
            connection,
            adapter_id=_uuid(33),
            name="affine-over-budget",
            src_model_id=_uuid(3),
            dst_model_id=_uuid(4),
            artifact_hash=payload_hash,
            parameter_count=200_001,
        )
    with seeded.connect() as connection:
        assert connection.exec_driver_sql("SELECT COUNT(*) FROM adapters").scalar_one() == 1


# --------------------------------------------------------------------------------------------------
# Append-only / write-once triggers
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE audit_chain SET actor = 'operator:attacker'",
        "DELETE FROM audit_chain",
    ],
)
def test_audit_chain_is_append_only(migrated: Database, statement: str) -> None:
    """REQ-36: neither an update nor a delete can rewrite the hash chain."""
    entry_hash = _digest("audit:entry")
    with migrated.transaction(write=True) as connection:
        _insert_audit_entry(connection, entry_hash=entry_hash)

    with (
        pytest.raises(SqlIntegrityError, match="audit_chain is append-only"),
        migrated.transaction(write=True) as connection,
    ):
        connection.exec_driver_sql(statement)

    with migrated.connect() as connection:
        row = connection.exec_driver_sql("SELECT seq, actor, entry_hash FROM audit_chain").one()
    assert row[0] == 1
    assert row[1] == "system:pipeline"
    assert row[2] == entry_hash


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE security_events SET severity = 'LOW'",
        "DELETE FROM security_events",
    ],
)
def test_security_events_are_append_only(migrated: Database, statement: str) -> None:
    """Evidence rows are hash-chained, so they cannot be rewritten or removed either."""
    with migrated.transaction(write=True) as connection:
        _insert_security_event(connection, event_id=_uuid(40), severity="CRITICAL")

    with (
        pytest.raises(SqlIntegrityError, match="security_events is append-only"),
        migrated.transaction(write=True) as connection,
    ):
        connection.exec_driver_sql(statement)

    with migrated.connect() as connection:
        assert (
            connection.exec_driver_sql("SELECT severity FROM security_events").scalar_one()
            == "CRITICAL"
        )


@pytest.mark.parametrize(
    ("statement", "parameters"),
    [
        ("UPDATE artifacts SET size_bytes = size_bytes + 1", ()),
        ("UPDATE artifacts SET path = 'tensor/other.npy'", ()),
        ("UPDATE artifacts SET hash = ?", (_digest("forged-identity"),)),
    ],
)
def test_artifacts_are_write_once(
    seeded: Database,
    statement: str,
    parameters: tuple[str, ...],
) -> None:
    """REQ-05: content address, location and size are immutable once written."""
    payload_hash = _digest("payload:tensor")
    with (
        pytest.raises(SqlIntegrityError, match="artifacts are write-once"),
        seeded.transaction(write=True) as connection,
    ):
        connection.exec_driver_sql(statement, parameters)
    with seeded.connect() as connection:
        row = connection.exec_driver_sql(
            "SELECT hash, path, size_bytes FROM artifacts WHERE hash = ?", (payload_hash,)
        ).one()
    assert row[0] == payload_hash
    assert row[1] == "tensor/payload.npy"
    assert row[2] == 4096


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE jclp_messages SET nonce = 'ff' || substr(nonce, 3)",
        "UPDATE jclp_messages SET signature = 'cd' || substr(signature, 3)",
        "UPDATE jclp_messages SET signed_digest = 'ef' || substr(signed_digest, 3)",
        "UPDATE jclp_messages SET payload_hash = 'aa' || substr(payload_hash, 3)",
    ],
)
def test_message_integrity_fields_are_immutable(seeded: Database, statement: str) -> None:
    """Nonce, signature, signed digest and payload hash are identity: an update would launder it."""
    payload_hash = _digest("payload:tensor")
    nonce = "ab" * 16
    with seeded.transaction(write=True) as connection:
        _insert_message(
            connection,
            row_id=_uuid(50),
            sender_model_id=_uuid(3),
            recipient_model_id=_uuid(4),
            payload_hash=payload_hash,
            nonce=nonce,
        )
    with (
        pytest.raises(SqlIntegrityError, match="message integrity fields are immutable"),
        seeded.transaction(write=True) as connection,
    ):
        connection.exec_driver_sql(statement)
    with seeded.connect() as connection:
        row = connection.exec_driver_sql(
            "SELECT nonce, payload_hash FROM jclp_messages WHERE id = ?", (_uuid(50),)
        ).one()
    assert row[0] == nonce
    assert row[1] == payload_hash


def test_status_transition_update_is_allowed(seeded: Database) -> None:
    """The triggers are surgical: a legitimate status transition still succeeds."""
    payload_hash = _digest("payload:tensor")
    with seeded.transaction(write=True) as connection:
        _insert_message(
            connection,
            row_id=_uuid(51),
            sender_model_id=_uuid(3),
            recipient_model_id=_uuid(4),
            payload_hash=payload_hash,
            nonce="cd" * 16,
        )
    with seeded.transaction(write=True) as connection:
        connection.exec_driver_sql(
            "UPDATE jclp_messages SET status = 'REJECTED', rejection_code = 'REPLAY_DETECTED'"
            " WHERE id = ?",
            (_uuid(51),),
        )
    with seeded.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT status FROM jclp_messages WHERE id = ?", (_uuid(51),)
            ).scalar_one()
            == "REJECTED"
        )


# --------------------------------------------------------------------------------------------------
# Migration ledger integrity
# --------------------------------------------------------------------------------------------------


def test_checksum_tamper_is_detected(migrated: Database) -> None:
    """An edited ledger row is refused before any pending migration is applied."""
    with migrated.transaction(write=True) as connection:
        connection.exec_driver_sql(
            "UPDATE schema_migrations SET checksum = ? WHERE version = 1",
            (ZERO_HASH,),
        )
    with pytest.raises(IntegrityError) as excinfo:
        MigrationRunner(migrated).migrate()
    assert excinfo.value.code == "jc.integrity.mismatch"
    assert excinfo.value.details["version"] == 1


def test_failing_migration_rolls_back_and_reports_version(database: Database) -> None:
    """A migration is all-or-nothing: DDL and ledger row roll back together."""
    broken = Migration(
        version=2,
        name="broken_probe",
        statements=(
            "CREATE TABLE broken_probe (id INTEGER NOT NULL PRIMARY KEY)",
            "INSERT INTO broken_probe (id) VALUES ('not-an-integer')",
        ),
    )
    runner = MigrationRunner(database, migrations=(MIGRATION, broken))
    with pytest.raises(MigrationError) as excinfo:
        runner.migrate()
    assert excinfo.value.details["version"] == 2
    assert excinfo.value.details["name"] == "broken_probe"

    status = MigrationRunner(database).status()
    assert status.current == 1
    assert status.pending == ()
    with database.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'broken_probe'"
            ).first()
            is None
        )
        assert (
            connection.exec_driver_sql(
                "SELECT COUNT(*) FROM schema_migrations WHERE version = 2"
            ).scalar_one()
            == 0
        )


def test_applied_gap_is_rejected(migrated: Database) -> None:
    """A ledger that skips a version is tampering, not a warning."""
    extra = Migration(
        version=2,
        name="extra_probe",
        statements=("CREATE TABLE extra_probe (id INTEGER NOT NULL PRIMARY KEY)",),
    )
    runner = MigrationRunner(migrated, migrations=(MIGRATION, extra))
    assert runner.migrate().current == 2

    with migrated.transaction(write=True) as connection:
        connection.exec_driver_sql("DELETE FROM schema_migrations WHERE version = 1")

    with pytest.raises(IntegrityError, match="contiguous"):
        runner.verify()


def test_migration_set_with_a_gap_is_refused(database: Database) -> None:
    """The runner refuses to start on a non-contiguous registry."""
    with pytest.raises(MigrationError, match="contiguous"):
        MigrationRunner(
            database,
            migrations=(MIGRATION, Migration(version=3, name="orphan", statements=("SELECT 1",))),
        )


# --------------------------------------------------------------------------------------------------
# Target validation and the test-only in-memory profile
# --------------------------------------------------------------------------------------------------


def test_in_memory_database_requires_explicit_opt_in() -> None:
    """``:memory:`` is a test affordance, never a production default."""
    with pytest.raises(StorageConfigurationError, match="allow_memory"):
        Database(":memory:")
    with pytest.raises(StorageConfigurationError, match="allow_memory"):
        Database("sqlite:///:memory:")


def test_in_memory_database_runs_the_migration() -> None:
    """The test profile is fully functional; only WAL is skipped (in-memory has no journal file)."""
    instance = Database(":memory:", allow_memory=True)
    try:
        assert instance.is_memory is True
        assert instance.path is None
        assert MigrationRunner(instance).migrate().current == 1
        with instance.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA journal_mode").scalar_one() == "memory"
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            tables = {
                row[0]
                for row in connection.exec_driver_sql(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).all()
            }
        assert {name for name in tables if not name.startswith("sqlite_")} == TABLE_NAMES | {
            "schema_migrations"
        }
    finally:
        instance.dispose()


@pytest.mark.parametrize(
    "target",
    [
        "postgresql://localhost/jc",
        "sqlite:///jc.db?mode=ro",
        "",
        "   ",
    ],
)
def test_invalid_targets_are_rejected(target: str, tmp_path: Path) -> None:
    """Non-sqlite, parameterised, empty and non-string targets never reach the engine."""
    with pytest.raises(StorageConfigurationError):
        Database(target)


def test_directory_target_is_rejected(tmp_path: Path) -> None:
    """A directory is not a database file."""
    with pytest.raises(StorageConfigurationError, match="directory"):
        Database(tmp_path)
