"""Synchronous, single-slot experiment runner (``SPEC.md REQ-43``, ``ARCHITECTURE.md §2.5``).

The runner is the only component allowed to move a run through its lifecycle. It enforces the
architectural invariants of ``ARCHITECTURE.md §2.3`` mechanically:

* the reproducibility manifest identity is computed and written to the ``QUEUED`` row **before** the
  run function is allowed to touch a model or a dataset (nothing measured can influence which
  manifest was pre-registered);
* a started run is immutable: only the append-only status machine of
  :class:`~john_connor.storage.repositories.RunsRepository` is used, and the completed manifest's
  identity digest must equal the pre-registered one before ``SUCCEEDED`` is granted;
* exactly one run is active per process (single-slot scheduler): a concurrent or reentrant call is
  refused with :class:`~john_connor.core.errors.ConflictError` instead of interleaving global state;
* a failing run records the exception type and message (never a stack trace) and leaves its row in
  ``FAILED`` with ``finished_at`` stamped, so failures are reproducible evidence too.

Execution is synchronous on purpose. ``max_seconds`` is a post-hoc wall-clock budget: a function
that blocks the interpreter for minutes cannot be preempted in-process, so the runner measures the
elapsed monotonic time after ``fn`` returns (or raises) and fails the run when the budget was
exceeded. A real hard kill requires a child process, which is the M10 server's responsibility; this
class never pretends to have cancelled anything it did not observe.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Protocol, runtime_checkable

from john_connor.core.clock import Clock
from john_connor.core.errors import ConflictError, IntegrityError, ValidationFailure
from john_connor.experiments.definition import ExperimentDefinition
from john_connor.experiments.manifest import (
    ManifestBuilder,
    ReproducibilityManifest,
    normalise_config,
    normalise_metrics,
)
from john_connor.models.entities import require_utc_datetime
from john_connor.storage.repositories import Repositories, RunRecord, RunStatus

__all__ = [
    "DEFAULT_MAX_SECONDS",
    "ExperimentRunner",
    "LocalExperimentRunner",
    "RunContext",
    "RunFunction",
]

#: Default wall-clock budget of one run, in seconds (``ARCHITECTURE.md §6.1``).
DEFAULT_MAX_SECONDS: Final[float] = 300.0

#: Column width of ``runs.error`` (``storage/tables.py``); longer descriptions are truncated.
_ERROR_MAX_LENGTH: Final[int] = 4_096
_MAX_SEED: Final[int] = 2**63 - 1
_NANOSECONDS_PER_SECOND: Final[int] = 1_000_000_000
_ASCII_DEL: Final[int] = 127
_PRINTABLE_MIN_CODE_POINT: Final[int] = 32


@dataclass(frozen=True, slots=True)
class RunContext:
    """Everything a run function is allowed to read.

    ``config`` is a deep-frozen defensive copy of the normalised config snapshot: the function can
    read it but cannot mutate the bytes that the database already persisted or the manifest will
    later hash. ``clock`` is the injected clock (the run may measure its own phases), never the
    system clock.
    """

    definition: ExperimentDefinition
    seed: int
    config: Mapping[str, Any]
    run_id: str
    clock: Clock


#: A pure run function: it returns measured metrics, not framework objects.
RunFunction = Callable[[RunContext], Mapping[str, Any]]


@runtime_checkable
class ExperimentRunner(Protocol):
    """The injectable experiment runner contract."""

    def run(
        self,
        definition: ExperimentDefinition,
        fn: RunFunction,
        *,
        seed: int,
        config: Mapping[str, Any],
    ) -> RunRecord:
        """Execute exactly one run of ``definition`` and return its terminal record."""
        ...

    def status(self, run_id: str) -> RunRecord:
        """Return the current projection of one run."""
        ...


class LocalExperimentRunner:
    """The local single-slot implementation of :class:`ExperimentRunner`.

    Args:
        repositories: The repository container; ``runs`` is the only repository used, and the
            container's clock must be the runner's clock (one source of time per run).
        clock: Injectable clock used for the manifest timestamps and the wall-clock budget.
        manifest_builder: Bound :class:`~john_connor.experiments.manifest.ManifestBuilder` that
            supplies the measured facts (dataset hashes, model fingerprints, environment, code
            version) of the experiment.
        max_seconds: Wall-clock budget of one run in seconds; must be finite and positive.

    Raises:
        ValidationFailure: When a collaborator is malformed or the clocks disagree.
    """

    __slots__ = (
        "_active_run_id",
        "_clock",
        "_manifest_builder",
        "_max_seconds",
        "_repositories",
        "_slot_lock",
    )

    _active_run_id: str | None
    _clock: Clock
    _manifest_builder: ManifestBuilder
    _max_seconds: float
    _repositories: Repositories
    _slot_lock: threading.Lock

    def __init__(
        self,
        *,
        repositories: Repositories,
        clock: Clock,
        manifest_builder: ManifestBuilder,
        max_seconds: float = DEFAULT_MAX_SECONDS,
    ) -> None:
        if not isinstance(repositories, Repositories):
            raise ValidationFailure(
                "LocalExperimentRunner requires a Repositories container",
                {"value_type": type(repositories).__name__},
            )
        if not isinstance(clock, Clock):
            raise ValidationFailure(
                "LocalExperimentRunner requires a Clock",
                {"value_type": type(clock).__name__},
            )
        if repositories.clock is not clock:
            raise ValidationFailure(
                "the runner and the repository container must share one clock instance",
                {"field": "clock"},
            )
        if not isinstance(manifest_builder, ManifestBuilder):
            raise ValidationFailure(
                "manifest_builder must implement pre_register() and build()",
                {"value_type": type(manifest_builder).__name__},
            )
        self._repositories = repositories
        self._clock = clock
        self._manifest_builder = manifest_builder
        self._max_seconds = _require_max_seconds(max_seconds)
        self._active_run_id = None
        self._slot_lock = threading.Lock()

    @property
    def active_run_id(self) -> str | None:
        """The id of the run holding the single slot, or ``None`` when the runner is idle."""
        return self._active_run_id or None

    @property
    def max_seconds(self) -> float:
        """The wall-clock budget applied to one run, in seconds."""
        return self._max_seconds

    def run(
        self,
        definition: ExperimentDefinition,
        fn: RunFunction,
        *,
        seed: int,
        config: Mapping[str, Any],
    ) -> RunRecord:
        """Execute exactly one run of ``definition``.

        Steps, in order: claim the single slot, validate the inputs, pre-register the manifest
        identity, insert the ``QUEUED`` row with that hash, transition to ``RUNNING``, call
        ``fn(context)``, enforce the wall-clock budget, build the completed manifest, verify that
        its identity matches the pre-registered hash, and finally mark the run ``SUCCEEDED``.

        Raises:
            ConflictError: When another run is active, or the definition is not ``LOCKED``, or the
                storage layer refuses the pre-registered manifest (an identical manifest was
                already queued for this experiment and seed).
            ValidationFailure: When an input, the config snapshot or the run function's return
                value is malformed.
            NotFoundError: When the definition row does not exist.
            IntegrityError: When the storage layer or the completed manifest is inconsistent.
        """
        self._claim_slot()
        try:
            checked_definition = _require_definition(definition)
            _require_run_function(fn)
            normalised_seed = _require_seed(seed)
            normalised_config = normalise_config(config)
            pre_registration = self._manifest_builder.pre_register(
                experiment=checked_definition,
                seed=normalised_seed,
                config=normalised_config,
            )
            queued = self._repositories.runs.create(
                checked_definition.id,
                normalised_seed,
                normalised_config,
                dict(pre_registration.identity.environment),
                pre_registration.identity.identity_digest,
            )
            self._active_run_id = queued.id
            context = RunContext(
                definition=checked_definition,
                seed=normalised_seed,
                config=_freeze_json(normalised_config),
                run_id=queued.id,
                clock=self._clock,
            )
            return self._execute(
                queued=queued,
                definition=checked_definition,
                config=normalised_config,
                context=context,
                fn=fn,
            )
        finally:
            self._release_slot()

    def status(self, run_id: str) -> RunRecord:
        """Return the repository projection of one run.

        Raises:
            NotFoundError: When the run does not exist.
        """
        return self._repositories.runs.get(run_id)

    def _execute(
        self,
        *,
        queued: RunRecord,
        definition: ExperimentDefinition,
        config: dict[str, Any],
        context: RunContext,
        fn: RunFunction,
    ) -> RunRecord:
        started = self._repositories.runs.start(queued.id)
        started_at = started.started_at
        if started_at is None:
            raise IntegrityError(
                "a RUNNING run must have started_at",
                {"run_id": queued.id},
            )
        started_monotonic_ns = self._clock.monotonic_ns()
        try:
            metrics = normalise_metrics(fn(context))
            self._enforce_budget(started_monotonic_ns)
            finished_at = require_utc_datetime(self._clock.now(), field="finished_at")
            manifest = self._manifest_builder.build(
                experiment=definition,
                run_id=queued.id,
                seed=context.seed,
                config=config,
                metrics=metrics,
                started_at=started_at,
                finished_at=finished_at,
            )
            _verify_pre_registration(manifest, queued)
        except Exception as exc:
            return self._repositories.runs.finish(
                queued.id,
                RunStatus.FAILED,
                error=_describe_failure(exc),
            )
        return self._repositories.runs.finish(queued.id, RunStatus.SUCCEEDED)

    def _enforce_budget(self, started_monotonic_ns: int) -> None:
        elapsed_ns = self._clock.monotonic_ns() - started_monotonic_ns
        if elapsed_ns <= 0:
            return
        elapsed = elapsed_ns / _NANOSECONDS_PER_SECOND
        if elapsed > self._max_seconds:
            raise TimeoutError(
                f"run exceeded the {self._max_seconds:g}s wall-clock budget after completion"
                f" (elapsed {elapsed:.3f}s); a runaway CPU-bound function is not preempted"
                " in-process"
            )

    def _claim_slot(self) -> None:
        with self._slot_lock:
            if self._active_run_id is not None:
                raise ConflictError(
                    "an experiment run is already active (single-slot runner)",
                    {"active_run_id": self._active_run_id or None},
                )
            self._active_run_id = ""

    def _release_slot(self) -> None:
        with self._slot_lock:
            self._active_run_id = None


def _verify_pre_registration(manifest: ReproducibilityManifest, queued: RunRecord) -> None:
    if manifest.identity_digest != queued.manifest_hash:
        raise IntegrityError(
            "the completed manifest does not match its pre-registered identity",
            {
                "run_id": queued.id,
                "pre_registered": queued.manifest_hash,
                "completed": manifest.identity_digest,
            },
        )
    if manifest.run_id != queued.id:
        raise IntegrityError(
            "the completed manifest belongs to a different run",
            {"run_id": queued.id, "manifest_run_id": manifest.run_id},
        )


def _require_definition(value: object) -> ExperimentDefinition:
    if not isinstance(value, ExperimentDefinition):
        raise ValidationFailure(
            "run requires an ExperimentDefinition",
            {"value_type": type(value).__name__},
        )
    value.ensure_runnable()
    return value


def _require_run_function(value: object) -> None:
    if not callable(value):
        raise ValidationFailure(
            "fn must be callable",
            {"value_type": type(value).__name__},
        )


def _require_seed(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure("seed must be an integer", {"field": "seed"})
    if value < 0 or value > _MAX_SEED:
        raise ValidationFailure(
            f"seed must be between 0 and {_MAX_SEED}",
            {"field": "seed", "value": value},
        )
    return value


def _require_max_seconds(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure("max_seconds must be a number", {"field": "max_seconds"})
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValidationFailure(
            "max_seconds must be a finite, positive number of seconds",
            {"field": "max_seconds", "value": seconds},
        )
    return seconds


def _freeze_json(value: Any) -> Any:
    """Return a deep, read-only view of a normalised JSON value."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _describe_failure(exc: BaseException) -> str:
    """Return ``Type: message`` with control characters removed and the column width respected.

    A stack trace is a server-side diagnostic; the database stores only what happened, so a
    client or a report can show the failure without leaking filesystem paths or frame locals.
    """
    try:
        message = str(exc)
    except Exception:  # pragma: no cover - a broken __str__ must not mask the failure
        message = "<unprintable exception>"
    name = type(exc).__name__
    raw = f"{name}: {message.strip()}" if message.strip() else f"{name}: no message"
    cleaned = "".join(
        " "
        if (ord(character) < _PRINTABLE_MIN_CODE_POINT or ord(character) == _ASCII_DEL)
        else character
        for character in raw
    )
    collapsed = " ".join(cleaned.split())
    if not collapsed:  # pragma: no cover - both branches above always yield text
        collapsed = f"{name}: no message"
    if len(collapsed) > _ERROR_MAX_LENGTH:
        collapsed = f"{collapsed[: _ERROR_MAX_LENGTH - 3]}..."
    return collapsed
