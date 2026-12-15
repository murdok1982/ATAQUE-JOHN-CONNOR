"""Integration tests for the experiment runner and manifest evidence (JC-090 / JC-091).

The suite runs a trivial deterministic run function twice through the real runner, the real
SQLite schema and the real manifest builder, then verifies the evidence from the outside:

* both runs end ``SUCCEEDED`` with ``started_at``/``finished_at`` and a ``manifest_hash`` that is
  exactly the pre-registered manifest identity digest;
* identical seed/config/measures produce identical metric values, ``metric_results_hash`` and
  ``reproducibility_digest``, while the run ids differ;
* the completed manifest rebuilt from the stored row reproduces the stored hash;
* :func:`verify_rerun` reports equality for the pair, and every altered fact (metric, config,
  dataset hash, model fingerprint, seed) is reported as a mismatch;
* the tolerance window accepts a delta it covers and rejects one it does not, without claiming
  hash equality for measurements that differ.

Two experiment definitions are registered with the same design (``EXP-S1-901``/``EXP-S1-902``)
because ``runs`` enforces ``UNIQUE(experiment_id, seed, manifest_hash)``: the storage layer treats
an identical manifest as a double submission, so an in-database rerun is a fresh preregistration.
That
is also why the registration identity (``manifest_hash``) differs between the pair while the
reproducibility digest, which is registration-independent, does not.

No network and no model: the run function only evaluates ``math.sin`` over a fixed grid.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path

import pytest

from john_connor.core.clock import FixedClock
from john_connor.core.errors import ConflictError
from john_connor.core.hashing import sha256_text
from john_connor.experiments.definition import ExperimentDefinition, Stage
from john_connor.experiments.manifest import (
    ExperimentManifestBuilder,
    ReproducibilityManifest,
    build_manifest,
    config_digest,
    verify_rerun,
)
from john_connor.experiments.runner import LocalExperimentRunner, RunContext
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories, RunRecord, RunStatus

pytestmark = pytest.mark.integration

CREATED_AT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
EXPERIMENT_A_ID = "00000000-0000-7000-8000-000000000040"
EXPERIMENT_B_ID = "00000000-0000-7000-8000-000000000041"
CONFIG: dict[str, object] = {"layer": 2, "scale": 1.0}
SAMPLE_COUNT = 16


def _digest(label: str) -> str:
    return sha256_text(label)


def _environment() -> dict[str, str]:
    return {
        "python": "3.12.16",
        "platform": "Linux-6.8.0-x86_64",
        "torch_threads": "4",
        "lockfile_sha256": _digest("requirements.lock"),
    }


def _dataset_hashes() -> dict[str, str]:
    return {"SPS-1": _digest("dataset:SPS-1")}


def _model_fingerprints() -> dict[str, dict[str, object]]:
    return {
        "moe_v7": {
            "weights_digest": _digest("weights:moe_v7"),
            "config_digest": _digest("config:moe_v7"),
            "param_count": 2_623_296,
        }
    }


def _definition(experiment_id: str, slug: str) -> ExperimentDefinition:
    return ExperimentDefinition(
        id=experiment_id,
        slug=slug,
        title="Deterministic runner integration experiment",
        stage=Stage.STAGE_1,
        hypothesis_refs=("H1",),
        design={"datasets": ["SPS-1"], "seed": 0, "layer": 2},
        tolerance=0.01,
        created_at=CREATED_AT,
    )


def _builder() -> ExperimentManifestBuilder:
    return ExperimentManifestBuilder(
        dataset_hashes=_dataset_hashes(),
        model_fingerprints=_model_fingerprints(),
        environment=_environment(),
        code_version="0.1.0",
        git_commit="a1b2c3d",
    )


def _measure(seed: int, config: Mapping[str, object]) -> dict[str, float]:
    """A deterministic pure measurement: the same inputs always produce the same bits."""
    scale = float(config["scale"])  # type: ignore[arg-type]
    total = sum(math.sin(index + seed + len(config)) for index in range(SAMPLE_COUNT))
    return {"energy": abs(total) * scale, "score": total / SAMPLE_COUNT * scale}


def _run_function(context: RunContext) -> dict[str, float]:
    return _measure(context.seed, context.config)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(CREATED_AT)


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    instance = Database(tmp_path / "jc-runner-integration.db")
    try:
        yield instance
    finally:
        instance.dispose()


@pytest.fixture
def repos(database: Database, clock: FixedClock) -> Repositories:
    MigrationRunner(database).migrate()
    return Repositories(database, clock=clock)


@pytest.fixture
def runner(repos: Repositories, clock: FixedClock) -> LocalExperimentRunner:
    return LocalExperimentRunner(
        repositories=repos,
        clock=clock,
        manifest_builder=_builder(),
    )


def _locked(repos: Repositories, definition: ExperimentDefinition) -> ExperimentDefinition:
    return repos.experiments.lock(repos.experiments.add(definition).id)


def _rebuild(
    builder: ExperimentManifestBuilder,
    definition: ExperimentDefinition,
    record: RunRecord,
) -> ReproducibilityManifest:
    assert record.started_at is not None
    assert record.finished_at is not None
    return builder.build(
        experiment=definition,
        run_id=record.id,
        seed=record.seed,
        config=json.loads(record.config_json),
        metrics=_measure(record.seed, json.loads(record.config_json)),
        started_at=record.started_at,
        finished_at=record.finished_at,
    )


def test_two_runs_persist_stable_evidence(
    repos: Repositories,
    runner: LocalExperimentRunner,
) -> None:
    builder = _builder()
    first_definition = _locked(repos, _definition(EXPERIMENT_A_ID, "EXP-S1-901"))
    second_definition = _locked(repos, _definition(EXPERIMENT_B_ID, "EXP-S1-902"))

    first = runner.run(first_definition, _run_function, seed=0, config=CONFIG)
    second = runner.run(second_definition, _run_function, seed=0, config=CONFIG)

    # --- stored rows -------------------------------------------------------------------------
    for record, definition in ((first, first_definition), (second, second_definition)):
        assert record.status is RunStatus.SUCCEEDED
        assert record.error is None
        assert record.experiment_id == definition.id
        assert record.seed == 0
        assert json.loads(record.config_json) == CONFIG
        assert json.loads(record.env_json) == _environment()
        assert record.started_at == CREATED_AT
        assert record.finished_at == CREATED_AT
        assert repos.runs.get(record.id) == record
        assert [run.id for run in repos.runs.list_for_experiment(definition.id)] == [record.id]

    assert first.id != second.id
    assert first.config_json == second.config_json
    assert first.env_json == second.env_json

    # --- manifests rebuilt from the stored rows ----------------------------------------------
    first_manifest = _rebuild(builder, first_definition, first)
    second_manifest = _rebuild(builder, second_definition, second)

    for record, manifest in ((first, first_manifest), (second, second_manifest)):
        assert manifest.run_id == record.id
        assert manifest.metrics == _measure(0, CONFIG)
        # The stored hash is exactly the pre-registered identity digest of the completed manifest.
        assert manifest.identity_digest == record.manifest_hash
        assert manifest.config_hash == config_digest(CONFIG)

    assert first_manifest.metrics == second_manifest.metrics
    assert first_manifest.config_hash == second_manifest.config_hash
    assert first_manifest.dataset_hashes == second_manifest.dataset_hashes
    assert first_manifest.model_fingerprints == second_manifest.model_fingerprints
    assert first_manifest.metric_results_hash == second_manifest.metric_results_hash
    assert first_manifest.reproducibility_digest == second_manifest.reproducibility_digest
    # Registration is part of the identity (and of the full document), not of reproducibility.
    assert first_manifest.identity_digest != second_manifest.identity_digest
    assert first_manifest.digest != second_manifest.digest

    verification = verify_rerun(first_manifest, second_manifest)
    assert verification.equal is True
    assert verification.mismatched_fields == ()
    assert verification.metric_deltas == {"energy": 0.0, "score": 0.0}


def test_rerun_with_an_altered_metric_is_a_mismatch(
    repos: Repositories,
    runner: LocalExperimentRunner,
) -> None:
    builder = _builder()
    definition = _locked(repos, _definition(EXPERIMENT_A_ID, "EXP-S1-901"))
    record = runner.run(definition, _run_function, seed=0, config=CONFIG)
    original = _rebuild(builder, definition, record)
    metrics = _measure(0, CONFIG)

    altered = build_manifest(
        experiment=definition,
        run_id=record.id,
        seed=0,
        config=CONFIG,
        dataset_hashes=_dataset_hashes(),
        model_fingerprints=_model_fingerprints(),
        metrics={**metrics, "energy": metrics["energy"] + 0.01},
        started_at=original.started_at,
        finished_at=original.finished_at,
        environment=_environment(),
        git_commit="a1b2c3d",
        code_version="0.1.0",
    )

    strict = verify_rerun(original, altered)
    assert strict.equal is False
    assert strict.mismatched_fields == ("metrics.energy",)
    assert strict.metric_deltas["energy"] == pytest.approx(0.01)
    assert strict.metric_deltas["score"] == 0.0
    assert strict.tolerance == 0.0
    assert altered.metric_results_hash != original.metric_results_hash

    within_window = verify_rerun(original, altered, tolerance=0.011)
    assert within_window.equal is True
    assert within_window.mismatched_fields == ()
    assert within_window.metric_deltas["energy"] == pytest.approx(0.01)

    outside_window = verify_rerun(original, altered, tolerance=0.001)
    assert outside_window.equal is False
    assert outside_window.mismatched_fields == ("metrics.energy",)


def test_rerun_with_an_altered_config_is_a_mismatch(
    repos: Repositories,
    runner: LocalExperimentRunner,
) -> None:
    builder = _builder()
    definition = _locked(repos, _definition(EXPERIMENT_A_ID, "EXP-S1-901"))
    record = runner.run(definition, _run_function, seed=0, config=CONFIG)
    original = _rebuild(builder, definition, record)

    altered_config: dict[str, object] = {**CONFIG, "scale": 2.0}
    altered = build_manifest(
        experiment=definition,
        run_id=record.id,
        seed=0,
        config=altered_config,
        dataset_hashes=_dataset_hashes(),
        model_fingerprints=_model_fingerprints(),
        metrics=_measure(0, altered_config),
        started_at=original.started_at,
        finished_at=original.finished_at,
        environment=_environment(),
        git_commit="a1b2c3d",
        code_version="0.1.0",
    )

    verification = verify_rerun(original, altered)
    assert verification.equal is False
    assert "config_hash" in verification.mismatched_fields
    assert "metrics.energy" in verification.mismatched_fields
    assert altered.config_hash != original.config_hash


def test_rerun_with_altered_provenance_is_a_mismatch(
    repos: Repositories,
    runner: LocalExperimentRunner,
) -> None:
    builder = _builder()
    definition = _locked(repos, _definition(EXPERIMENT_A_ID, "EXP-S1-901"))
    record = runner.run(definition, _run_function, seed=0, config=CONFIG)
    original = _rebuild(builder, definition, record)
    metrics = _measure(0, CONFIG)

    other_dataset = build_manifest(
        experiment=definition,
        run_id=record.id,
        seed=0,
        config=CONFIG,
        dataset_hashes={"SPS-1": _digest("dataset:tampered")},
        model_fingerprints=_model_fingerprints(),
        metrics=metrics,
        started_at=original.started_at,
        finished_at=original.finished_at,
        environment=_environment(),
        git_commit="a1b2c3d",
        code_version="0.1.0",
    )
    assert verify_rerun(original, other_dataset).mismatched_fields == ("dataset_hashes",)

    other_model = build_manifest(
        experiment=definition,
        run_id=record.id,
        seed=0,
        config=CONFIG,
        dataset_hashes=_dataset_hashes(),
        model_fingerprints={
            "moe_v7": {
                "weights_digest": _digest("weights:tampered"),
                "config_digest": _digest("config:moe_v7"),
                "param_count": 2_623_296,
            }
        },
        metrics=metrics,
        started_at=original.started_at,
        finished_at=original.finished_at,
        environment=_environment(),
        git_commit="a1b2c3d",
        code_version="0.1.0",
    )
    assert verify_rerun(original, other_model).mismatched_fields == ("model_fingerprints",)

    other_seed = build_manifest(
        experiment=definition,
        run_id=record.id,
        seed=1,
        config=CONFIG,
        dataset_hashes=_dataset_hashes(),
        model_fingerprints=_model_fingerprints(),
        metrics=metrics,
        started_at=original.started_at,
        finished_at=original.finished_at,
        environment=_environment(),
        git_commit="a1b2c3d",
        code_version="0.1.0",
    )
    assert verify_rerun(original, other_seed).mismatched_fields == ("seed",)


def test_same_experiment_rerun_is_refused_by_the_preregistration_guard(
    repos: Repositories,
    runner: LocalExperimentRunner,
) -> None:
    definition = _locked(repos, _definition(EXPERIMENT_A_ID, "EXP-S1-901"))
    first = runner.run(definition, _run_function, seed=0, config=CONFIG)
    assert first.status is RunStatus.SUCCEEDED

    with pytest.raises(ConflictError):
        runner.run(definition, _run_function, seed=0, config=CONFIG)
    assert runner.active_run_id is None
    assert len(repos.runs.list_for_experiment(definition.id)) == 1

    # A different seed is a different manifest identity, so the guard allows it.
    second = runner.run(definition, _run_function, seed=1, config=CONFIG)
    assert second.status is RunStatus.SUCCEEDED
    assert second.manifest_hash != first.manifest_hash
    assert second.id != first.id
