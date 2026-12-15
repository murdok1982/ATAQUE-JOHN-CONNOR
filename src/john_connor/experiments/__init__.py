"""Reproducible experiment definitions, runners and manifests.

The module-level exports are split by dependency direction: definitions and manifests are pure
(they import only ``core`` and ``models`` entities), while the runner imports the storage layer.
``john_connor.storage.repositories`` imports :mod:`john_connor.experiments.definition`, so importing
the package ``__init__`` must never pull the runner in eagerly without closing that cycle. The
runner symbols are therefore re-exported lazily (PEP 562): static type checkers see them through the
``TYPE_CHECKING`` re-exports, and ``from john_connor.experiments import LocalExperimentRunner``
resolves them at first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from john_connor.experiments.definition import (
    DESIGN_MAX_BYTES,
    DESIGN_MAX_DEPTH,
    DESIGN_MAX_NODES,
    EXP_MAX_TITLE_LENGTH,
    ExperimentDefinition,
    ExperimentStatus,
    Stage,
)
from john_connor.experiments.manifest import (
    GIT_COMMIT_NO_GIT,
    MANIFEST_MAX_BYTES,
    MANIFEST_VERSION,
    METRIC_DIGEST_PRECISION,
    ExperimentManifestBuilder,
    ManifestBuilder,
    ManifestIdentity,
    ManifestModelFingerprint,
    ManifestPreRegistration,
    ReproducibilityManifest,
    RerunVerification,
    build_manifest,
    config_digest,
    manifest_from_json,
    manifest_to_json,
    normalise_config,
    normalise_metrics,
    verify_rerun,
)

if TYPE_CHECKING:
    from john_connor.experiments.runner import (
        DEFAULT_MAX_SECONDS as DEFAULT_MAX_SECONDS,
    )
    from john_connor.experiments.runner import (
        ExperimentRunner as ExperimentRunner,
    )
    from john_connor.experiments.runner import (
        LocalExperimentRunner as LocalExperimentRunner,
    )
    from john_connor.experiments.runner import (
        RunContext as RunContext,
    )
    from john_connor.experiments.runner import (
        RunFunction as RunFunction,
    )

__all__ = [
    "DEFAULT_MAX_SECONDS",
    "DESIGN_MAX_BYTES",
    "DESIGN_MAX_DEPTH",
    "DESIGN_MAX_NODES",
    "EXP_MAX_TITLE_LENGTH",
    "GIT_COMMIT_NO_GIT",
    "MANIFEST_MAX_BYTES",
    "MANIFEST_VERSION",
    "METRIC_DIGEST_PRECISION",
    "ExperimentDefinition",
    "ExperimentManifestBuilder",
    "ExperimentRunner",
    "ExperimentStatus",
    "LocalExperimentRunner",
    "ManifestBuilder",
    "ManifestIdentity",
    "ManifestModelFingerprint",
    "ManifestPreRegistration",
    "ReproducibilityManifest",
    "RerunVerification",
    "RunContext",
    "RunFunction",
    "Stage",
    "build_manifest",
    "config_digest",
    "manifest_from_json",
    "manifest_to_json",
    "normalise_config",
    "normalise_metrics",
    "verify_rerun",
]

_RUNNER_EXPORTS: Final[frozenset[str]] = frozenset(
    {
        "DEFAULT_MAX_SECONDS",
        "ExperimentRunner",
        "LocalExperimentRunner",
        "RunContext",
        "RunFunction",
    }
)


def __getattr__(name: str) -> Any:
    """Resolve a runner export on first access, breaking the storage import cycle."""
    if name in _RUNNER_EXPORTS:
        from john_connor.experiments import runner  # noqa: PLC0415 - lazy to avoid the cycle

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
