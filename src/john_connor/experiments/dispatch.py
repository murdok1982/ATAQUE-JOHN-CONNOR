"""Closed dispatch table from a pre-registered experiment slug to its implementation.

Only slugs implemented in this package can run. There is no dynamic import from user input, no
callable stored in the database and no arbitrary code execution from an experiment design: the
slug is matched against a literal table and the corresponding module is imported statically.
"""

from __future__ import annotations

from typing import Any

from john_connor.core.errors import ConflictError
from john_connor.experiments.definition import ExperimentDefinition

__all__ = ["run_registered_experiment"]


def run_registered_experiment(
    container: Any,
    definition: ExperimentDefinition,
    *,
    seed: int,
    config: dict[str, Any],
) -> Any:
    """Execute the registered implementation for ``definition.slug``.

    Raises:
        ConflictError: When the slug has no implementation in this build.
    """
    if definition.slug == "EXP-S1-001":
        try:
            from john_connor.experiments import exp_s1_001  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - guarded until JC-092 lands
            raise ConflictError(
                "experiment implementation is not available in this build",
                {"slug": definition.slug, "reason": "RUNNER_NOT_REGISTERED"},
            ) from exc
        return exp_s1_001.run_stage1_experiment(
            container,
            definition,
            seed=seed,
            config=config,
        )
    raise ConflictError(
        "no registered implementation exists for this experiment slug",
        {"slug": definition.slug, "reason": "RUNNER_NOT_REGISTERED"},
    )
