"""Contract tests for the single-slot experiment runner (JC-090, REQ-43).

These tests pin the interface and the invariants of ``ARCHITECTURE.md §2.3`` and ``§2.5`` with a
real migrated SQLite database, a frozen clock and the real manifest builder:

* the runner and the manifest builder satisfy their runtime-checkable protocols;
* a successful run pre-registers the manifest identity, persists it in the ``QUEUED`` row *before*
  the run function executes, and ends in ``SUCCEEDED`` with both timestamps;
* the single slot refuses a concurrent (here: reentrant) run with ``ConflictError`` and releases
  the slot on success, failure and validation errors;
* a failing run ends in ``FAILED`` with ``Type: message`` (no stack trace) and never persists
  metrics;
* the wall-clock budget is a post-hoc measurement, reported as ``TimeoutError``;
* a completed manifest whose identity differs from the pre-registered hash is an integrity
  failure, not a success;
* the run state machine stays append-only: terminal runs reject further transitions.

No network is touched and no model is loaded: the run function is a pure in-process callable.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from john_connor.core.clock import FixedClock
from john_connor.core.errors import ConflictError, NotFoundError, ValidationFailure
from john_connor.core.hashing import sha256_text
from john_connor.experiments.definition import (
    ExperimentDefinition,
    ExperimentStatus,
    Stage,
)
from john_connor.experiments.manifest import (
    ExperimentManifestBuilder,
    ManifestBuilder,
    ManifestPreRegistration,
    ReproducibilityManifest,
)
from john_connor.experiments.runner import (
    DEFAULT_MAX_SECONDS,
    ExperimentRunner,
    LocalExperimentRunner,
    RunContext,
)
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories, RunRecord, RunStatus

pytestmark = pytest.mark.contract

CREATED_AT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
EXPERIMENT_ID = "00000000-0000-7000-8000-000000000040"
UNKNOWN_RUN_ID = "00000000-0000-7000-8000-0000000000ff"

CONFIG: dict[str, Any] = {"dataset": "SPS-1", "layer": 2, "temperature": 0.5}


def _digest(label: str) -> str:
    return sha256_text(label)


def _environment() -> dict[str, str]:
    return {
        "python": "3.12.16",
        "platform": "Linux-6.8.0-x86_64",
        "torch_threads": "4",
        "lockfile_sha256": _digest("requirements.lock"),
    }


def _definition(
    *,
    experiment_id: str = EXPERIMENT_ID,
    slug: str = "EXP-S1-901",
    stage: Stage = Stage.STAGE_1,
) -> ExperimentDefinition:
    return ExperimentDefinition(
        id=experiment_id,
        slug=slug,
        title="Runner contract experiment",
        stage=stage,
        hypothesis_refs=("H1",),
        design={"datasets": ["SPS-1"], "seed": 0, "layer": 2},
        tolerance=0.01,
        created_at=CREATED_AT,
    )


def _builder() -> ExperimentManifestBuilder:
    return ExperimentManifestBuilder(
        dataset_hashes={"SPS-1": _digest("dataset:SPS-1")},
        model_fingerprints={
            "moe_v7": {
                "weights_digest": _digest("weights:moe_v7"),
                "config_digest": _digest("config:moe_v7"),
                "param_count": 2_623_296,
            }
        },
        environment=_environment(),
        code_version="0.1.0",
        git_commit=None,
    )


class _RecordingBuilder:
    """A :class:`ManifestBuilder` that records every call and delegates to the real builder."""

    def __init__(self, inner: ExperimentManifestBuilder) -> None:
        self.inner = inner
        self.pre_registrations: list[ManifestPreRegistration] = []
        self.builds: list[ReproducibilityManifest] = []

    def pre_register(
        self,
        *,
        experiment: ExperimentDefinition,
        seed: int,
        config: Mapping[str, Any],
    ) -> ManifestPreRegistration:
        result = self.inner.pre_register(experiment=experiment, seed=seed, config=config)
        self.pre_registrations.append(result)
        return result

    def build(
        self,
        *,
        experiment: ExperimentDefinition,
        run_id: str,
        seed: int,
        config: Mapping[str, Any],
        metrics: Mapping[str, float],
        started_at: datetime,
        finished_at: datetime,
    ) -> ReproducibilityManifest:
        result = self.inner.build(
            experiment=experiment,
            run_id=run_id,
            seed=seed,
            config=config,
            metrics=metrics,
            started_at=started_at,
            finished_at=finished_at,
        )
        self.builds.append(result)
        return result


class _TamperingBuilder:
    """Returns a manifest whose measured environment differs from the pre-registered one."""

    def __init__(self, inner: ExperimentManifestBuilder) -> None:
        self.inner = inner

    def pre_register(
        self,
        *,
        experiment: ExperimentDefinition,
        seed: int,
        config: Mapping[str, Any],
    ) -> ManifestPreRegistration:
        return self.inner.pre_register(experiment=experiment, seed=seed, config=config)

    def build(
        self,
        *,
        experiment: ExperimentDefinition,
        run_id: str,
        seed: int,
        config: Mapping[str, Any],
        metrics: Mapping[str, float],
        started_at: datetime,
        finished_at: datetime,
    ) -> ReproducibilityManifest:
        manifest = self.inner.build(
            experiment=experiment,
            run_id=run_id,
            seed=seed,
            config=config,
            metrics=metrics,
            started_at=started_at,
            finished_at=finished_at,
        )
        return manifest.model_copy(update={"environment": {"python": "3.12.16", "tampered": "YES"}})


class _RunIdBuilder:
    """Returns a manifest built for a different run id than the row that requested it."""

    def __init__(self, inner: ExperimentManifestBuilder, run_id: str) -> None:
        self.inner = inner
        self.run_id = run_id

    def pre_register(
        self,
        *,
        experiment: ExperimentDefinition,
        seed: int,
        config: Mapping[str, Any],
    ) -> ManifestPreRegistration:
        return self.inner.pre_register(experiment=experiment, seed=seed, config=config)

    def build(
        self,
        *,
        experiment: ExperimentDefinition,
        run_id: str,
        seed: int,
        config: Mapping[str, Any],
        metrics: Mapping[str, float],
        started_at: datetime,
        finished_at: datetime,
    ) -> ReproducibilityManifest:
        return self.inner.build(
            experiment=experiment,
            run_id=self.run_id,
            seed=seed,
            config=config,
            metrics=metrics,
            started_at=started_at,
            finished_at=finished_at,
        )


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(CREATED_AT)


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    instance = Database(tmp_path / "jc-runner.db")
    try:
        yield instance
    finally:
        instance.dispose()


@pytest.fixture
def repos(database: Database, clock: FixedClock) -> Repositories:
    MigrationRunner(database).migrate()
    return Repositories(database, clock=clock)


def _locked_definition(repos: Repositories) -> ExperimentDefinition:
    registered = repos.experiments.add(_definition())
    return repos.experiments.lock(registered.id)


def _runner(
    repos: Repositories,
    clock: FixedClock,
    builder: ManifestBuilder,
    *,
    max_seconds: float = DEFAULT_MAX_SECONDS,
) -> LocalExperimentRunner:
    return LocalExperimentRunner(
        repositories=repos,
        clock=clock,
        manifest_builder=builder,
        max_seconds=max_seconds,
    )


def test_runner_and_builder_satisfy_their_protocols(repos: Repositories, clock: FixedClock) -> None:
    builder = _builder()
    runner = _runner(repos, clock, builder)

    assert isinstance(builder, ManifestBuilder)
    assert isinstance(runner, ExperimentRunner)
    assert runner.max_seconds == DEFAULT_MAX_SECONDS
    assert runner.active_run_id is None


def test_successful_run_persists_the_pre_registered_manifest_hash(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    builder = _RecordingBuilder(_builder())
    runner = _runner(repos, clock, builder)

    seen: dict[str, object] = {}

    def fn(context: RunContext) -> dict[str, float]:
        seen["run_id"] = context.run_id
        seen["seed"] = context.seed
        seen["config"] = dict(context.config)
        seen["active_during_run"] = runner.active_run_id
        return {"accuracy": 0.75, "loss": 0.5}

    record = runner.run(definition, fn, seed=0, config=CONFIG)

    assert record.status is RunStatus.SUCCEEDED
    assert record.error is None
    assert record.started_at == CREATED_AT
    assert record.finished_at == CREATED_AT
    assert record.seed == 0
    assert json.loads(record.config_json) == CONFIG
    assert json.loads(record.env_json) == _environment()

    # The row was pre-registered with the identity digest, before any metric was computed.
    assert len(builder.pre_registrations) == 1
    assert record.manifest_hash == builder.pre_registrations[0].identity.identity_digest
    assert len(builder.builds) == 1
    assert record.manifest_hash == builder.builds[0].identity_digest
    assert builder.builds[0].metrics == {"accuracy": 0.75, "loss": 0.5}

    # The context carries the row id, the injected clock and a frozen config copy.
    assert seen == {
        "run_id": record.id,
        "seed": 0,
        "config": CONFIG,
        "active_during_run": record.id,
    }
    assert runner.status(record.id) == record
    assert repos.runs.get(record.id) == record
    assert runner.active_run_id is None


def test_run_context_config_is_immutable(repos: Repositories, clock: FixedClock) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _builder())

    def fn(context: RunContext) -> dict[str, float]:
        with pytest.raises(TypeError):
            context.config["layer"] = 9  # type: ignore[index]
        return {"ok": 1.0}

    record = runner.run(definition, fn, seed=0, config=CONFIG)
    assert record.status is RunStatus.SUCCEEDED
    assert json.loads(record.config_json) == CONFIG


def test_nested_run_is_rejected_by_the_single_slot_guard(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _builder())
    captured: dict[str, object] = {}

    def fn(context: RunContext) -> dict[str, float]:
        with pytest.raises(ConflictError) as info:
            runner.run(definition, lambda _context: {"x": 1.0}, seed=0, config=CONFIG)
        captured["details"] = dict(info.value.details)
        return {"x": 1.0}

    record = runner.run(definition, fn, seed=0, config=CONFIG)

    assert record.status is RunStatus.SUCCEEDED
    assert captured["details"] == {"active_run_id": record.id}
    # The refused nested call created no row.
    assert [run.id for run in repos.runs.list_for_experiment(definition.id)] == [record.id]
    # After the outer run released the slot, a second run is accepted.
    second = runner.run(definition, lambda _context: {"x": 1.0}, seed=1, config=CONFIG)
    assert second.status is RunStatus.SUCCEEDED
    assert second.id != record.id


def test_uncaught_nested_run_fails_the_outer_run(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _builder())

    def fn(_context: RunContext) -> dict[str, float]:
        runner.run(definition, lambda inner: {"x": 1.0}, seed=0, config=CONFIG)
        return {"x": 1.0}

    record = runner.run(definition, fn, seed=0, config=CONFIG)

    assert record.status is RunStatus.FAILED
    assert record.error is not None
    assert record.error.startswith("ConflictError: ")
    assert len(repos.runs.list_for_experiment(definition.id)) == 1


def test_failure_records_type_and_message_without_metrics(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    builder = _RecordingBuilder(_builder())
    runner = _runner(repos, clock, builder)

    def fn(_context: RunContext) -> dict[str, float]:
        raise ValueError("synthetic failure\nsecond line")

    record = runner.run(definition, fn, seed=0, config=CONFIG)

    assert record.status is RunStatus.FAILED
    assert record.error == "ValueError: synthetic failure second line"
    assert "Traceback" not in (record.error or "")
    assert record.started_at == CREATED_AT
    assert record.finished_at == CREATED_AT
    # The pre-registered identity survives; no metric was ever measured.
    assert len(builder.pre_registrations) == 1
    assert record.manifest_hash == builder.pre_registrations[0].identity.identity_digest
    assert builder.builds == []
    assert repos.runs.get(record.id) == record


def test_invalid_metric_payload_fails_the_run(repos: Repositories, clock: FixedClock) -> None:
    definition = _locked_definition(repos)
    builder = _RecordingBuilder(_builder())
    runner = _runner(repos, clock, builder)

    not_a_mapping = runner.run(
        definition,
        lambda _context: [("accuracy", 1.0)],  # type: ignore[return-value]
        seed=0,
        config=CONFIG,
    )
    assert not_a_mapping.status is RunStatus.FAILED
    assert (not_a_mapping.error or "").startswith("ValidationFailure: ")

    non_finite = runner.run(
        definition,
        lambda _context: {"accuracy": float("nan")},
        seed=1,
        config=CONFIG,
    )
    assert non_finite.status is RunStatus.FAILED
    assert (non_finite.error or "").startswith("ValidationFailure: ")
    assert builder.builds == []


def test_wall_clock_budget_is_enforced_after_completion(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    builder = _RecordingBuilder(_builder())
    runner = _runner(repos, clock, builder, max_seconds=5.0)

    def fn(context: RunContext) -> dict[str, float]:
        context.clock.tick(6.0)
        return {"accuracy": 1.0}

    record = runner.run(definition, fn, seed=0, config=CONFIG)

    assert record.status is RunStatus.FAILED
    assert (record.error or "").startswith("TimeoutError: ")
    assert "wall-clock budget" in (record.error or "")
    assert builder.builds == []
    assert runner.active_run_id is None


def test_manifest_identity_mismatch_is_an_integrity_failure(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _TamperingBuilder(_builder()))

    record = runner.run(definition, lambda _context: {"accuracy": 1.0}, seed=0, config=CONFIG)

    assert record.status is RunStatus.FAILED
    assert (record.error or "").startswith("IntegrityError: ")
    assert "pre-registered identity" in (record.error or "")


def test_locked_definition_is_required_and_the_slot_is_released(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    draft = repos.experiments.add(_definition())
    runner = _runner(repos, clock, _builder())

    with pytest.raises(ConflictError):
        runner.run(draft, lambda _context: {"x": 1.0}, seed=0, config=CONFIG)
    assert runner.active_run_id is None
    assert repos.runs.list_for_experiment(draft.id) == []

    locked = repos.experiments.lock(draft.id)
    assert locked.status is ExperimentStatus.LOCKED
    record = runner.run(locked, lambda _context: {"x": 1.0}, seed=0, config=CONFIG)
    assert record.status is RunStatus.SUCCEEDED


def test_input_validation_releases_the_slot(repos: Repositories, clock: FixedClock) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _builder())

    with pytest.raises(ValidationFailure):
        runner.run("EXP-S1-901", lambda _context: {"x": 1.0}, seed=0, config={})  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        runner.run(definition, "not-callable", seed=0, config={})  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        runner.run(definition, lambda _context: {"x": 1.0}, seed=-1, config={})
    with pytest.raises(ValidationFailure):
        runner.run(definition, lambda _context: {"x": 1.0}, seed=0, config=["not", "an", "object"])  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        runner.run(definition, lambda _context: {"x": 1.0}, seed=0, config={"bad": float("inf")})
    assert runner.active_run_id is None
    assert repos.runs.list_for_experiment(definition.id) == []

    record = runner.run(definition, lambda _context: {"x": 1.0}, seed=0, config={})
    assert record.status is RunStatus.SUCCEEDED


def test_constructor_validation(repos: Repositories, clock: FixedClock) -> None:
    builder = _builder()
    other_clock = FixedClock(CREATED_AT)

    with pytest.raises(ValidationFailure):
        LocalExperimentRunner(
            repositories=repos,
            clock=other_clock,
            manifest_builder=builder,
        )
    for invalid in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValidationFailure):
            LocalExperimentRunner(
                repositories=repos,
                clock=clock,
                manifest_builder=builder,
                max_seconds=invalid,
            )
    with pytest.raises(ValidationFailure):
        LocalExperimentRunner(
            repositories=repos,
            clock=clock,
            manifest_builder=object(),  # type: ignore[arg-type]
        )


def test_terminal_runs_reject_further_transitions(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _builder())
    record: RunRecord = runner.run(definition, lambda _context: {"x": 1.0}, seed=0, config={})

    with pytest.raises(ConflictError):
        repos.runs.start(record.id)
    with pytest.raises(ConflictError):
        repos.runs.finish(record.id, RunStatus.SUCCEEDED)
    with pytest.raises(ConflictError):
        repos.runs.finish(record.id, RunStatus.FAILED, error="late failure")
    with pytest.raises(NotFoundError):
        runner.status(UNKNOWN_RUN_ID)
    assert repos.runs.get(record.id).status is RunStatus.SUCCEEDED


def test_identical_manifest_is_refused_by_the_storage_preregistration_guard(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _builder())

    first = runner.run(definition, lambda _context: {"x": 1.0}, seed=0, config=CONFIG)
    assert first.status is RunStatus.SUCCEEDED

    # ``UNIQUE(experiment_id, seed, manifest_hash)`` is the double-submission guard: the exact
    # same pre-registered manifest cannot be queued twice for the same experiment and seed.
    with pytest.raises(ConflictError):
        runner.run(definition, lambda _context: {"x": 1.0}, seed=0, config=CONFIG)
    assert runner.active_run_id is None
    assert len(repos.runs.list_for_experiment(definition.id)) == 1


def test_config_with_nested_lists_is_frozen_in_the_context(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _builder())
    nested: dict[str, Any] = {"layers": [1, 2, 3], "nested": {"values": [0.5, None, True]}}

    def fn(context: RunContext) -> dict[str, float]:
        with pytest.raises(TypeError):
            context.config["layers"] = (9,)  # type: ignore[index]
        assert context.config["layers"] == (1, 2, 3)
        assert context.config["nested"]["values"] == (0.5, None, True)
        return {"ok": 1.0}

    record = runner.run(definition, fn, seed=0, config=nested)

    assert record.status is RunStatus.SUCCEEDED
    assert json.loads(record.config_json) == nested


def test_error_descriptions_are_canonicalised(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _builder())

    def empty(_context: RunContext) -> dict[str, float]:
        raise RuntimeError

    def oversized(_context: RunContext) -> dict[str, float]:
        raise RuntimeError("x" * 5_000)

    empty_record = runner.run(definition, empty, seed=0, config=CONFIG)
    assert empty_record.status is RunStatus.FAILED
    assert empty_record.error == "RuntimeError: no message"

    long_record = runner.run(definition, oversized, seed=1, config=CONFIG)
    assert long_record.status is RunStatus.FAILED
    assert long_record.error is not None
    assert len(long_record.error) == 4_096
    assert long_record.error.endswith("...")


def test_seed_type_is_validated(repos: Repositories, clock: FixedClock) -> None:
    definition = _locked_definition(repos)
    runner = _runner(repos, clock, _builder())

    for invalid in (True, 1.0, "1"):
        with pytest.raises(ValidationFailure):
            runner.run(
                definition,
                lambda _context: {"x": 1.0},
                seed=invalid,  # type: ignore[arg-type]
                config={},
            )
    assert runner.active_run_id is None
    assert repos.runs.list_for_experiment(definition.id) == []


def test_manifest_for_a_different_run_is_an_integrity_failure(
    repos: Repositories,
    clock: FixedClock,
) -> None:
    definition = _locked_definition(repos)
    runner = _runner(
        repos,
        clock,
        _RunIdBuilder(_builder(), "00000000-0000-7000-8000-000000000099"),
    )

    record = runner.run(definition, lambda _context: {"x": 1.0}, seed=0, config=CONFIG)

    assert record.status is RunStatus.FAILED
    assert (record.error or "").startswith("IntegrityError: ")
    assert "different run" in (record.error or "")


def test_package_reexports_the_runner_without_an_import_cycle() -> None:
    from john_connor import experiments
    from john_connor.experiments import LocalExperimentRunner as ExportedRunner
    from john_connor.experiments import RunContext as ExportedContext

    assert ExportedRunner is LocalExperimentRunner
    assert ExportedContext is RunContext
    assert experiments.LocalExperimentRunner is LocalExperimentRunner
    assert experiments.DEFAULT_MAX_SECONDS == DEFAULT_MAX_SECONDS
    with pytest.raises(AttributeError):
        _ = experiments.does_not_exist
