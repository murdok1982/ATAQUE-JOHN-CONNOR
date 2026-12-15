"""Composition root for the local platform.

This module is the single place where infrastructure is wired to application services. Interface
adapters (CLI, HTTP) depend on the container; they never construct engines, repositories or the
registry themselves. Domain and research modules stay free of infrastructure imports.

The container is explicit and disposable: :func:`build_container` opens the database, applies
forward-only migrations and returns immutable handles; :meth:`ServiceContainer.close` disposes the
engine. No global state is created.
"""

from __future__ import annotations

from dataclasses import dataclass

from john_connor.config.paths import ensure_private_dir
from john_connor.config.settings import JCSettings
from john_connor.core.clock import Clock, SystemClock
from john_connor.models.fingerprint import LoadLimits
from john_connor.models.loader import SafeModelLoader
from john_connor.models.registry import ModelRegistry
from john_connor.storage.artifacts import ArtifactStore
from john_connor.storage.db import Database
from john_connor.storage.migrations.runner import MigrationReport, MigrationRunner
from john_connor.storage.repositories import Repositories

__all__ = ["ServiceContainer", "build_container"]


@dataclass(slots=True)
class ServiceContainer:
    """Immutable graph of initialized services for one process lifetime."""

    settings: JCSettings
    clock: Clock
    database: Database
    migration_report: MigrationReport
    repositories: Repositories
    artifacts: ArtifactStore
    loader: SafeModelLoader
    registry: ModelRegistry

    def close(self) -> None:
        """Release the database engine. Safe to call once per container."""
        self.database.dispose()


def build_container(
    settings: JCSettings | None = None,
    *,
    clock: Clock | None = None,
    migrate: bool = True,
) -> ServiceContainer:
    """Create the service graph, creating private directories and migrating the database.

    Args:
        settings: Resolved configuration. When omitted, :meth:`JCSettings.load` is used.
        clock: Injectable clock for deterministic tests.
        migrate: Apply pending forward-only migrations before returning. Tests may pass ``False``
            only when they migrate explicitly.

    Raises:
        ConfigurationError: When model or data roots are unusable.
        MigrationError: When a migration fails; the database stays at its previous version.
    """
    resolved = JCSettings.load() if settings is None else settings
    resolved_clock = SystemClock() if clock is None else clock

    ensure_private_dir(resolved.data_dir)
    ensure_private_dir(resolved.resolved_artifact_dir)
    ensure_private_dir(resolved.resolved_key_dir)
    resolved.db_path.parent.mkdir(parents=True, exist_ok=True)

    database = Database(resolved.db_path)
    try:
        runner = MigrationRunner(database)
        if migrate:
            report = runner.migrate()
        else:
            report = MigrationReport(
                applied=0,
                skipped=0,
                current=runner.status().current,
            )
        repositories = Repositories(database, clock=resolved_clock)
        artifacts = ArtifactStore(
            resolved.resolved_artifact_dir,
            max_bytes=resolved.max_artifact_bytes,
            clock=resolved_clock,
        )
        limits = LoadLimits(
            max_tensor_bytes=min(resolved.max_tensor_bytes, LoadLimits.max_tensor_bytes),
            max_total_bytes=min(resolved.max_artifact_bytes, LoadLimits.max_total_bytes),
        )
        loader = SafeModelLoader(limits, allowed_root=resolved.model_root)
        registry = ModelRegistry(
            loader=loader,
            repositories=repositories,
            artifacts=artifacts,
            clock=resolved_clock,
            model_root=resolved.model_root,
        )
    except BaseException:
        database.dispose()
        raise

    return ServiceContainer(
        settings=resolved,
        clock=resolved_clock,
        database=database,
        migration_report=report,
        repositories=repositories,
        artifacts=artifacts,
        loader=loader,
        registry=registry,
    )
