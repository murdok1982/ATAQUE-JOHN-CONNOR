"""SQLite engine wrapper with hardened connection pragmas and explicit transaction boundaries.

The database is the authoritative, transactional, evidence-bearing state of the platform, so the
connection contract is deliberately strict:

* only ``sqlite`` targets are accepted - a filesystem path, ``sqlite:///relative.db``,
  ``sqlite:////absolute.db`` or, for tests only and behind ``allow_memory=True``, ``:memory:``.
  A remote URL is rejected because the runtime is offline by contract.
* every new DBAPI connection is configured with ``journal_mode=WAL`` (file databases only),
  ``foreign_keys=ON``, ``busy_timeout=5000``, ``synchronous=NORMAL``, ``trusted_schema=OFF`` and
  ``recursive_triggers=ON``, and the values are then *read back*: a pragma silently ignored by the
  driver or the filesystem is a hard failure instead of a latent integrity bug.
* a file database that cannot enter WAL mode fails loudly. WAL depends on working shared-memory
  locking, which is why ``ARCHITECTURE.md §1.2`` places ``jc.db`` on a POSIX filesystem and never
  on the exFAT project volume.
* every unit of work runs inside a transaction emitted here, and write transactions take the write
  lock up front (``BEGIN IMMEDIATE``) so a concurrent writer waits at most ``busy_timeout`` and then
  fails with ``SQLITE_BUSY``, instead of deadlocking on a deferred read-to-write upgrade.
* there is no module-level engine. An engine is owned by exactly one :class:`Database` instance and
  released by ``dispose()``; hidden global mutable state is forbidden (``AGENTS.md §5``).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL, Connection, Engine, make_url
from sqlalchemy.exc import ArgumentError, SQLAlchemyError
from sqlalchemy.pool import StaticPool

from john_connor.core.errors import JCError

_BUSY_TIMEOUT_MS: Final[int] = 5000
_WRITE_TRANSACTION_KEY: Final[str] = "jc.storage.write_transaction"

# Applied to every connection, in this order, before the connection is handed to a caller.
# ``busy_timeout`` comes first so that a momentarily locked database waits instead of failing the
# WAL switch, and ``journal_mode`` is set before the per-connection pragmas it interacts with.
_BUSY_TIMEOUT_PRAGMA: Final[str] = f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}"

_CONNECTION_PRAGMAS: Final[tuple[str, ...]] = (
    "PRAGMA foreign_keys=ON",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA trusted_schema=OFF",
    "PRAGMA recursive_triggers=ON",
)

# Read back after configuration; ``synchronous`` reports 1 for NORMAL, ``trusted_schema`` reports
# 0 for OFF, and the two ``ON`` pragmas report 1.
_REQUIRED_PRAGMAS: Final[tuple[tuple[str, int], ...]] = (
    ("foreign_keys", 1),
    ("busy_timeout", _BUSY_TIMEOUT_MS),
    ("synchronous", 1),
    ("trusted_schema", 0),
    ("recursive_triggers", 1),
)


class StorageError(JCError):
    """The storage layer cannot guarantee its documented invariants."""

    code = "jc.storage.error"
    http_status = 503
    title = "Storage Error"


class StorageConfigurationError(StorageError):
    """The requested database target is not an admissible storage location."""

    code = "jc.storage.configuration"
    http_status = 500
    title = "Storage Configuration Error"


def _pragma_value(cursor: Any, statement: str) -> str | int | None:
    """Execute a pragma query and return its first scalar value (``None`` when it yields no row)."""
    cursor.execute(statement)
    row = cursor.fetchone()
    if row is None:
        return None
    value = row[0]
    if isinstance(value, (int, str)):
        return value
    return str(value)


def _configure_connection(dbapi_connection: Any, *, file_backed: bool) -> None:
    """Apply and verify the pragma contract on a freshly opened DBAPI connection.

    The listener runs outside any SQLAlchemy transaction, which is mandatory: ``synchronous`` and
    ``journal_mode`` cannot be changed inside a transaction.
    """
    # Disable pysqlite's implicit ``BEGIN`` so ``Database`` decides the lock mode explicitly via
    # the engine-level ``begin`` listener (deferred for reads, ``BEGIN IMMEDIATE`` for writes).
    dbapi_connection.isolation_level = None
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute(_BUSY_TIMEOUT_PRAGMA)
        if file_backed:
            mode = _pragma_value(cursor, "PRAGMA journal_mode=WAL")
            normalised = str(mode).lower()
            if normalised != "wal":
                raise StorageError(
                    "WAL journal mode is unavailable for this database file; place jc.db on a "
                    "filesystem with working locking and shared memory",
                    {"journal_mode": normalised},
                )
        for statement in _CONNECTION_PRAGMAS:
            cursor.execute(statement)
        for name, expected in _REQUIRED_PRAGMAS:
            actual = _pragma_value(cursor, f"PRAGMA {name}")
            if actual != expected:
                raise StorageError(
                    "SQLite did not accept a mandatory connection pragma",
                    {"pragma": name, "expected": expected, "actual": actual},
                )
    finally:
        cursor.close()


def _make_connect_listener(*, file_backed: bool) -> Callable[[Any, Any], None]:
    """Build the per-engine ``connect`` listener bound to a concrete storage kind."""

    def _listener(dbapi_connection: Any, _connection_record: Any) -> None:
        _configure_connection(dbapi_connection, file_backed=file_backed)

    return _listener


def _on_begin(connection: Connection) -> None:
    """Emit the explicit ``BEGIN`` that pysqlite no longer performs for us."""
    # ``info`` lives on the pooled connection record, so a stale flag must never leak into the
    # next transaction: the value is consumed exactly once, here.
    if connection.info.get(_WRITE_TRANSACTION_KEY, False):
        connection.info[_WRITE_TRANSACTION_KEY] = False
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    else:
        connection.exec_driver_sql("BEGIN")


def _require_memory(allow_memory: bool) -> bool:
    """Return ``True`` for an in-memory target, refusing it unless the caller opted in."""
    if not allow_memory:
        raise StorageConfigurationError(
            "in-memory SQLite databases are only allowed with allow_memory=True (tests)",
        )
    return True


def _resolve_path(path: Path) -> Path:
    """Resolve a filesystem target, rejecting directories and preparing the parent directory."""
    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = Path.cwd() / expanded
    resolved = expanded.resolve()
    if resolved.is_dir():
        raise StorageConfigurationError(
            "database path points at a directory, not at a database file",
            {"path": str(resolved)},
        )
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StorageConfigurationError(
            "database directory could not be created",
            {"path": str(resolved.parent), "reason": type(exc).__name__},
        ) from exc
    return resolved


def _resolve_url(text: str, *, allow_memory: bool) -> tuple[Path | None, bool]:
    """Validate a SQLAlchemy URL, accepting only a local sqlite database."""
    try:
        url = make_url(text)
    except ArgumentError as exc:
        raise StorageConfigurationError(
            "database URL could not be parsed",
            {"reason": "MALFORMED_URL"},
        ) from exc
    backend = url.get_backend_name()
    if backend != "sqlite":
        raise StorageConfigurationError(
            "only sqlite databases are supported; a remote backend would violate the offline "
            "invariant",
            {"backend": backend},
        )
    if url.query:
        raise StorageConfigurationError(
            "sqlite database URLs must not carry query parameters",
            {"parameters": sorted(url.query)},
        )
    if url.username is not None or url.password is not None or url.host is not None:
        raise StorageConfigurationError(
            "sqlite database URLs must not carry network authority",
            {"host": url.host},
        )
    database = url.database
    if database is None or database in {"", ":memory:"}:
        return None, _require_memory(allow_memory)
    return _resolve_path(Path(database)), False


def _resolve_target(target: str | Path, *, allow_memory: bool) -> tuple[Path | None, bool]:
    """Normalise a constructor argument into ``(filesystem path | None, is_memory)``."""
    text = str(target) if isinstance(target, Path) else target.strip()
    if not text:
        raise StorageConfigurationError("database target must not be empty")
    if text == ":memory:":
        return None, _require_memory(allow_memory)
    if "://" in text or text.startswith("sqlite:"):
        return _resolve_url(text, allow_memory=allow_memory)
    return _resolve_path(Path(text)), False


class Database:
    """An owned SQLite engine with the platform's connection and transaction contract.

    Args:
        target: Filesystem path, ``sqlite:`` URL, or ``:memory:`` (the latter only with
            ``allow_memory=True``).
        allow_memory: Permit an in-memory database. Production code never sets this; tests do, to
            get a disposable database without touching the filesystem.
        echo: Echo SQL to ``stderr`` (debugging only; never enabled in production).
    """

    __slots__ = ("_engine", "_memory", "_path")

    _engine: Engine
    _memory: bool
    _path: Path | None

    def __init__(
        self,
        target: str | Path,
        *,
        allow_memory: bool = False,
        echo: bool = False,
    ) -> None:
        path, memory = _resolve_target(target, allow_memory=allow_memory)
        if memory:
            # A shared in-memory database needs one pinned connection; without StaticPool every
            # checkout would silently see an empty database.
            engine = create_engine(
                "sqlite://",
                echo=echo,
                poolclass=StaticPool,
                connect_args={"check_same_thread": False},
            )
        else:
            if path is None:
                raise StorageConfigurationError(
                    "a file-backed database target must resolve to a filesystem path",
                )
            engine = create_engine(
                URL.create("sqlite", database=str(path)),
                echo=echo,
                # Connections are pooled and may be checked out by another thread (the API runs
                # handlers in a thread pool). Safety comes from the single-writer transaction
                # discipline below, not from pysqlite's per-thread guard.
                connect_args={"check_same_thread": False},
            )
        event.listen(engine, "connect", _make_connect_listener(file_backed=not memory))
        event.listen(engine, "begin", _on_begin)
        self._engine = engine
        self._memory = memory
        self._path = path

    @property
    def path(self) -> Path | None:
        """Resolved database file, or ``None`` for an in-memory database."""
        return self._path

    @property
    def is_memory(self) -> bool:
        """Whether this instance is backed by an in-memory database."""
        return self._memory

    @property
    def url(self) -> str:
        """The engine URL with any secret component redacted (there is none for sqlite)."""
        return self._engine.url.render_as_string(hide_password=True)

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[Connection]:
        """Open one explicit transaction and yield its :class:`Connection`.

        ``write=True`` issues ``BEGIN IMMEDIATE`` so the write lock is taken before the first
        statement. Committing happens on normal exit, rollback on any exception. A transaction is
        never left open: closing the connection returns it to the pool clean.
        """
        connection = self._engine.connect()
        try:
            connection.info[_WRITE_TRANSACTION_KEY] = write
            with connection.begin():
                yield connection
        finally:
            connection.close()

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        """Read transaction. Writes inside it upgrade to the lock on first mutation."""
        with self.transaction(write=False) as connection:
            yield connection

    def is_healthy(self) -> bool:
        """Return ``True`` when a round trip to the database succeeds."""
        try:
            with self.connect() as connection:
                value = connection.exec_driver_sql("SELECT 1").scalar_one()
        except (JCError, SQLAlchemyError, sqlite3.Error):
            return False
        return bool(value == 1)

    def dispose(self) -> None:
        """Close pooled connections. The instance must not be used afterwards."""
        self._engine.dispose()

    def __repr__(self) -> str:
        return f"Database(url={self.url!r}, is_memory={self._memory!r})"
