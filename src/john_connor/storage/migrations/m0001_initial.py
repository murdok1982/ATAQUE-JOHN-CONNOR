"""The first migration: eleven tables, their indexes and the append-only triggers.

The statement lists come from :mod:`john_connor.storage.tables` unchanged. This module only fixes
the ordering (tables, then indexes, then triggers) and the migration identity, so the SQL that the
schema tests assert is byte-identical to the SQL that ships.
"""

from __future__ import annotations

from typing import Final

from john_connor.storage.migrations.runner import Migration
from john_connor.storage.tables import INDEX_DDL, TABLE_DDL, TRIGGER_DDL

MIGRATION: Final[Migration] = Migration(
    version=1,
    name="initial",
    statements=TABLE_DDL + INDEX_DDL + TRIGGER_DDL,
)
