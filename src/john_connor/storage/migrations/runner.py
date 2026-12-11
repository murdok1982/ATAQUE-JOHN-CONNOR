"""Forward-only, transactional, idempotent schema migrations.

Design rules (``ARCHITECTURE.md §3``, ``SPEC.md`` REQ-04 / AC-04):

* **Forward only.** There is no ``downgrade``: a migration that has shipped is immutable, so a
  rollback would have to be a new forward migration. The absence of the method is the contract.
* **One transaction per migration.** Each migration's DDL and its ledger row commit together. On
  failure the transaction rolls back and the database stays at the previous version - SQLite DDL is
  transactional, so a half-applied schema is impossible.
* **Idempotent.** Pending versions are computed from ``schema_migrations``; a second run applies
  nothing and writes nothing (the ledger is only created when it is genuinely missing). Two
  processes bootstrapping the same fresh database are serialized by SQLite's write lock; the loser
  fails loudly with a :class:`MigrationError` instead of corrupting the schema.
* **Tamper-evident.** Every ledger row records the SHA-256 of the migration's joined statements.
  Before applying anything, the applied rows are compared against the registered migrations: a
  checksum or name mismatch, a gap, or a version the code does not know raises
  :class:`john_connor.core.errors.IntegrityError` instead of silently continuing on a schema whose
  provenance is unknown.
* **Contiguous.** The registered set must be ``1..N`` with no gaps, and the applied rows must be a
  contiguous prefix of it. A gap is a broken deployment, not a warning.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

from sqlalchemy.engine import Connection

from john_connor.core.errors import IntegrityError, JCError
from john_connor.storage.db import Database

_LEDGER_TABLE: Final[str] = "schema_migrations"

_LEDGER_DDL: Final[str] = """\
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    checksum TEXT NOT NULL,
    applied_at TEXT NOT NULL
)
"""

_LEDGER_INSERT: Final[str] = (
    "INSERT INTO schema_migrations (version, name, checksum, applied_at) VALUES (?, ?, ?, ?)"
)

_LEDGER_SELECT: Final[str] = (
    "SELECT version, name, checksum, applied_at FROM schema_migrations ORDER BY version"
)

_LEDGER_EXISTS: Final[str] = (
    "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
)

_MIGRATION_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_]{0,63}")


class MigrationError(JCError):
    """A migration could not be applied, or the declared migration set is invalid."""

    code = "jc.storage.migration_failed"
    http_status = 500
    title = "Migration Failed"


def default_migrations() -> tuple[Migration, ...]:
    """Return the migrations shipped with this build.

    Imported lazily: the registry lives in the package ``__init__`` (which imports this module for
    its public names), so a module-level import here would be circular.
    """
    from john_connor.storage.migrations import MIGRATIONS  # noqa: PLC0415

    return MIGRATIONS


@dataclass(frozen=True, slots=True)
class Migration:
    """One immutable, ordered schema change.

    The ``checksum`` is derived, never stored by hand: it is the SHA-256 of the statements joined
    with ``\\n``, so any edit to an already-shipped migration changes its identity and is detected
    by the next ``migrate()``.
    """

    version: int
    name: str
    statements: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.version < 1:
            raise MigrationError(
                "migration version must be a positive integer",
                {"version": self.version},
            )
        if _MIGRATION_NAME_PATTERN.fullmatch(self.name) is None:
            raise MigrationError(
                "migration name must be 1-64 lowercase characters, digits or underscores",
                {"name": self.name},
            )
        if not self.statements:
            raise MigrationError(
                "migration must declare at least one statement",
                {"version": self.version, "name": self.name},
            )
        for statement in self.statements:
            if not statement.strip():
                raise MigrationError(
                    "migration statements must not be blank",
                    {"version": self.version, "name": self.name},
                )

    @property
    def checksum(self) -> str:
        """SHA-256 over the newline-joined statements, hex encoded."""
        joined = "\n".join(self.statements).encode("utf-8")
        return hashlib.sha256(joined).hexdigest()


@dataclass(frozen=True, slots=True)
class AppliedMigration:
    """A row of the ``schema_migrations`` ledger."""

    version: int
    name: str
    checksum: str
    applied_at: str


@dataclass(frozen=True, slots=True)
class MigrationStatus:
    """Read-only view of the schema version and the work that remains."""

    current: int
    latest: int
    pending: tuple[int, ...]
    applied: tuple[AppliedMigration, ...]

    @property
    def is_up_to_date(self) -> bool:
        """Whether every registered migration is already applied."""
        return self.current == self.latest and not self.pending

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly projection for the CLI and ``GET /health``."""
        return {
            "current": self.current,
            "latest": self.latest,
            "pending": list(self.pending),
            "up_to_date": self.is_up_to_date,
            "applied": [
                {
                    "version": record.version,
                    "name": record.name,
                    "checksum": record.checksum,
                    "applied_at": record.applied_at,
                }
                for record in self.applied
            ],
        }


@dataclass(frozen=True, slots=True)
class MigrationReport:
    """Result of one ``migrate()`` call: how many were applied, skipped, and where we ended."""

    applied: int
    skipped: int
    current: int
    applied_versions: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly projection for the CLI."""
        return {
            "applied": self.applied,
            "skipped": self.skipped,
            "current": self.current,
            "applied_versions": list(self.applied_versions),
        }


def _utc_timestamp() -> str:
    """UTC ISO-8601 timestamp with microseconds, matching every other timestamp column."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


class MigrationRunner:
    """Apply the registered migrations to one database, transactionally and at most once.

    Args:
        database: The database to migrate. The runner never creates a second engine.
        migrations: Explicit migration set (tests use this to inject a failing migration). Defaults
            to the migrations shipped in :mod:`john_connor.storage.migrations`.

    Raises:
        MigrationError: The declared set is not contiguous from version 1, or a migration failed.
        IntegrityError: The ledger disagrees with the code (checksum/name mismatch, gap, or an
            unknown applied version), i.e. tamper or a corrupted deployment.
    """

    __slots__ = ("_database", "_migrations")

    _database: Database
    _migrations: tuple[Migration, ...]

    def __init__(
        self,
        database: Database,
        migrations: Sequence[Migration] | None = None,
    ) -> None:
        declared = default_migrations() if migrations is None else tuple(migrations)
        ordered = tuple(sorted(declared, key=lambda migration: migration.version))
        versions = tuple(migration.version for migration in ordered)
        expected = tuple(range(1, len(ordered) + 1))
        if versions != expected:
            raise MigrationError(
                "migration set must be contiguous and start at version 1",
                {"versions": list(versions)},
            )
        self._database = database
        self._migrations = ordered

    @property
    def migrations(self) -> tuple[Migration, ...]:
        """The registered migration set, ascending."""
        return self._migrations

    def _ensure_ledger(self) -> None:
        """Create the ledger table if it is absent. The only idempotent DDL in the package."""
        with self._database.transaction() as connection:
            if self._ledger_exists(connection):
                return
        with self._database.transaction(write=True) as connection:
            # ``IF NOT EXISTS`` closes the race with a second process bootstrapping concurrently.
            connection.exec_driver_sql(_LEDGER_DDL)

    def _ledger_exists(self, connection: Connection) -> bool:
        return connection.exec_driver_sql(_LEDGER_EXISTS).first() is not None

    def _read_applied(self) -> tuple[AppliedMigration, ...]:
        """Read the ledger without creating it: ``status()`` must never write."""
        with self._database.transaction() as connection:
            if not self._ledger_exists(connection):
                return ()
            rows = connection.exec_driver_sql(_LEDGER_SELECT).all()
        return tuple(
            AppliedMigration(
                version=int(row[0]),
                name=str(row[1]),
                checksum=str(row[2]),
                applied_at=str(row[3]),
            )
            for row in rows
        )

    def _verify(self, applied: Sequence[AppliedMigration]) -> None:
        """Refuse to operate on a ledger that does not match the registered migrations."""
        registered_versions = tuple(migration.version for migration in self._migrations)
        applied_versions = tuple(record.version for record in applied)
        if applied_versions != registered_versions[: len(applied_versions)]:
            raise IntegrityError(
                "schema_migrations is not a contiguous prefix of the registered migrations",
                {
                    "applied": list(applied_versions),
                    "registered": list(registered_versions),
                },
            )
        known = {migration.version: migration for migration in self._migrations}
        for record in applied:
            expected = known[record.version]
            if record.checksum != expected.checksum:
                raise IntegrityError(
                    "applied migration checksum does not match the registered migration",
                    {
                        "version": record.version,
                        "name": record.name,
                        "recorded_checksum": record.checksum,
                        "expected_checksum": expected.checksum,
                    },
                )
            if record.name != expected.name:
                raise IntegrityError(
                    "applied migration name does not match the registered migration",
                    {
                        "version": record.version,
                        "recorded_name": record.name,
                        "expected_name": expected.name,
                    },
                )

    def verify(self) -> tuple[AppliedMigration, ...]:
        """Validate the ledger against the code and return the applied records.

        Raises:
            IntegrityError: On any checksum, name, gap or unknown-version mismatch.
        """
        applied = self._read_applied()
        self._verify(applied)
        return applied

    def status(self) -> MigrationStatus:
        """Report the current version, the applied records and the pending versions."""
        applied = self._read_applied()
        current = applied[-1].version if applied else 0
        latest = self._migrations[-1].version if self._migrations else 0
        applied_versions = {record.version for record in applied}
        pending = tuple(
            migration.version
            for migration in self._migrations
            if migration.version not in applied_versions
        )
        return MigrationStatus(
            current=current,
            latest=latest,
            pending=pending,
            applied=applied,
        )

    def _apply(self, migration: Migration) -> None:
        """Apply one migration and record it in the same transaction, or roll both back."""
        try:
            with self._database.transaction(write=True) as connection:
                for statement in migration.statements:
                    connection.exec_driver_sql(statement)
                connection.exec_driver_sql(
                    _LEDGER_INSERT,
                    (
                        migration.version,
                        migration.name,
                        migration.checksum,
                        _utc_timestamp(),
                    ),
                )
        except Exception as exc:
            raise MigrationError(
                "migration failed and was rolled back; the database remains at the previous "
                "version",
                {
                    "version": migration.version,
                    "name": migration.name,
                    "reason": type(exc).__name__,
                },
            ) from exc

    def migrate(self) -> MigrationReport:
        """Apply every pending migration, ascending, one transaction each.

        Returns:
            A report with the number of migrations applied by this call (``0`` on a repeat run),
            the number of already-applied migrations skipped, and the resulting schema version.
        """
        self._ensure_ledger()
        applied = self._read_applied()
        self._verify(applied)
        applied_versions = {record.version for record in applied}
        pending = tuple(
            migration for migration in self._migrations if migration.version not in applied_versions
        )
        newly_applied: list[int] = []
        for migration in pending:
            self._apply(migration)
            newly_applied.append(migration.version)
        if newly_applied:
            current = newly_applied[-1]
        elif applied:
            current = applied[-1].version
        else:
            current = 0
        return MigrationReport(
            applied=len(newly_applied),
            skipped=len(applied),
            current=current,
            applied_versions=tuple(newly_applied),
        )
