"""Forward-only schema migrations and the registry of migrations shipped by this build."""

from __future__ import annotations

from typing import Final

from john_connor.storage.migrations.m0001_initial import MIGRATION
from john_connor.storage.migrations.runner import (
    AppliedMigration,
    Migration,
    MigrationError,
    MigrationReport,
    MigrationRunner,
    MigrationStatus,
)

#: Every migration this build knows about, ascending by version. A new schema change appends a
#: module and one entry here; existing entries are never edited (their checksum is their identity).
MIGRATIONS: Final[tuple[Migration, ...]] = (MIGRATION,)

#: The schema version the current code expects.
LATEST_SCHEMA_VERSION: Final[int] = MIGRATIONS[-1].version

__all__ = [
    "LATEST_SCHEMA_VERSION",
    "MIGRATION",
    "MIGRATIONS",
    "AppliedMigration",
    "Migration",
    "MigrationError",
    "MigrationReport",
    "MigrationRunner",
    "MigrationStatus",
]
