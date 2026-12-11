"""Execution context shared by every CLI command.

The CLI is an interface adapter: it parses arguments, calls one application or infrastructure
service and renders the result. This module owns the two pieces of plumbing every command needs:

* :class:`CliContext` lazily builds the composition root (:class:`ServiceContainer`) from
  :meth:`JCSettings.load` unless an explicit settings object is supplied, closes it exactly once,
  and exposes the migration runner and the key manager without duplicating wiring. Commands that
  need the schema (``models``) ask the context to apply pending forward-only migrations; ``db
  status`` never mutates because it uses :meth:`CliContext.migration_runner` directly.
* :func:`error_to_dict` renders any exception as the stable CLI error envelope
  ``{"code", "message", "details"}``. ``JCError`` details are thawed from their frozen, immutable
  form into plain JSON types; an unexpected exception never leaks a traceback or a domain class.

:class:`UsageError` is raised by the argparse subclass in :mod:`john_connor.cli.main` and by
command handlers when an action is missing, so usage failures share one exit path instead of
calling ``sys.exit`` deep inside a parser.
"""

from __future__ import annotations

from typing import Any

from john_connor.bootstrap import ServiceContainer, build_container
from john_connor.config.settings import JCSettings
from john_connor.core.clock import Clock, SystemClock
from john_connor.core.errors import JCError
from john_connor.provenance.keys import KeyManager
from john_connor.storage.migrations.runner import MigrationReport, MigrationRunner

__all__ = ["CliContext", "UsageError", "error_to_dict"]

#: Stable code for command-line usage failures (unknown command, missing action, bad flag).
USAGE_ERROR_CODE = "jc.cli.usage"

#: Stable code for an exception that is not a typed ``JCError``.
UNEXPECTED_ERROR_CODE = "jc.error.unexpected"


class UsageError(Exception):
    """A command-line usage failure: bad invocation, never a domain error.

    The message is a single human sentence without a traceback; :mod:`john_connor.cli.main`
    renders it as the JSON error envelope in ``--json`` mode and as one stderr line otherwise.
    """


def error_to_dict(exc: BaseException) -> dict[str, Any]:
    """Return the CLI error envelope ``{"code", "message", "details"}`` for ``exc``.

    Typed :class:`JCError` instances contribute their stable code, their human message and thawed
    details (a ``SecurityViolation`` also carries its severity in the details, exactly as the
    problem document does). Any other exception is reported as ``jc.error.unexpected`` with only
    its type and message: stack traces and internal paths stay out of the payload.
    """
    if isinstance(exc, JCError):
        problem = exc.to_problem()
        return {
            "code": problem["code"],
            "message": problem["detail"],
            "details": problem["details"],
        }
    message = str(exc).strip() or type(exc).__name__
    return {
        "code": UNEXPECTED_ERROR_CODE,
        "message": message,
        "details": {"type": type(exc).__name__},
    }


class CliContext:
    """Lazy composition root plus the services the CLI commands share.

    Args:
        settings: Resolved configuration. When omitted, :meth:`JCSettings.load` reads the ``JC_*``
            environment exactly as the server does.
        clock: Injectable clock. Defaults to :class:`SystemClock`; tests pass ``FixedClock``.

    The container is created on first access with ``migrate=False``: opening the database must not
    silently change the schema. Commands that need tables call :meth:`ensure_schema`, which applies
    the pending forward-only migrations once per context.
    """

    __slots__ = ("_clock", "_closed", "_container", "_key_manager", "_settings")

    def __init__(
        self,
        settings: JCSettings | None = None,
        *,
        clock: Clock | None = None,
    ) -> None:
        self._settings = JCSettings.load() if settings is None else settings
        self._clock = SystemClock() if clock is None else clock
        self._container: ServiceContainer | None = None
        self._key_manager: KeyManager | None = None
        self._closed = False

    @property
    def settings(self) -> JCSettings:
        """The immutable settings this context was built with."""
        return self._settings

    @property
    def clock(self) -> Clock:
        """The clock injected into every service."""
        return self._clock

    @property
    def container(self) -> ServiceContainer:
        """The lazily built service graph.

        Raises:
            RuntimeError: The context was already closed.
            ConfigurationError: The configured roots are unusable.
        """
        if self._closed:
            raise RuntimeError("CLI context is closed")
        if self._container is None:
            self._container = build_container(self._settings, clock=self._clock, migrate=False)
        return self._container

    @property
    def key_manager(self) -> KeyManager:
        """The key manager bound to ``settings.resolved_key_dir``.

        It does not need the database: ``jc keys`` never opens SQLite.
        """
        if self._closed:
            raise RuntimeError("CLI context is closed")
        if self._key_manager is None:
            self._key_manager = KeyManager(self._settings.resolved_key_dir, self._clock)
        return self._key_manager

    def migration_runner(self) -> MigrationRunner:
        """Return a runner over the context database without applying anything."""
        return MigrationRunner(self.container.database)

    def ensure_schema(self) -> MigrationReport:
        """Apply pending migrations (idempotent) and return the report of this call."""
        return self.migration_runner().migrate()

    def close(self) -> None:
        """Dispose the database engine and forget the cached services. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._key_manager = None
        container = self._container
        self._container = None
        if container is not None:
            container.close()
