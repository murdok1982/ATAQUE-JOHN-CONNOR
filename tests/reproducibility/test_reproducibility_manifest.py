"""Reproducibility manifest tests: canonical identity, round trip, tamper rejection (JC-091).

The manifest is the evidence record of a run (``RESEARCH_PROTOCOL.md §11``, ``SPEC.md REQ-44`` and
``REQ-45``). These tests treat it as an external artifact:

* every identity field is canonical (no floats in the identity payload; metrics are folded in at
  the declared precision) and the document round-trips byte-for-byte with the same digests;
* a tampered metric, digest, tolerance or computed field is rejected instead of silently
  re-hashed, and a config that does not match its ``config_hash`` is refused by the schema;
* missing dataset hashes, model fingerprints, environment or computed fields are refused;
* :func:`verify_rerun` requires identical seed/config/datasets/models, compares every metric
  exactly by default, and never claims more than the declared tolerance allows.

Nothing here loads a model, touches the network or reads the clock: manifests are pure value
objects built from explicit, deterministic facts, so the digests asserted below are stable across
machines.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from john_connor.core.errors import IntegrityError, ValidationFailure
from john_connor.core.hashing import sha256_text
from john_connor.experiments.definition import ExperimentDefinition, Stage
from john_connor.experiments.manifest import (
    GIT_COMMIT_NO_GIT,
    MANIFEST_MAX_BYTES,
    MANIFEST_VERSION,
    METRIC_DIGEST_PRECISION,
    ExperimentManifestBuilder,
    ReproducibilityManifest,
    build_manifest,
    config_digest,
    manifest_from_json,
    manifest_to_json,
    normalise_config,
    verify_rerun,
)

pytestmark = pytest.mark.reproducibility

CREATED_AT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
FINISHED_AT = CREATED_AT + timedelta(seconds=42, microseconds=250_000)
RUN_A_ID = "00000000-0000-7000-8000-000000000010"
RUN_B_ID = "00000000-0000-7000-8000-000000000011"
EXPERIMENT_ID = "00000000-0000-7000-8000-000000000040"

CONFIG: dict[str, Any] = {"dataset": "SPS-1", "layer": 2, "scale": 1.0}
METRICS: dict[str, float] = {"accuracy": 0.625, "loss": 0.3535533905932738}


def _digest(label: str) -> str:
    return sha256_text(label)


def _definition(*, slug: str = "EXP-S1-001", stage: Stage = Stage.STAGE_1) -> ExperimentDefinition:
    return ExperimentDefinition(
        id=EXPERIMENT_ID,
        slug=slug,
        title="Manifest reproducibility experiment",
        stage=stage,
        hypothesis_refs=("H1", "H3"),
        design={"datasets": ["SPS-1"], "seed": 0, "layer": 2},
        tolerance=0.01,
        created_at=CREATED_AT,
    )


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


def _environment() -> dict[str, str]:
    return {
        "cpu_model": "Intel(R) Core(TM) i5-8250U",
        "python": "3.12.16",
        "torch_threads": "4",
    }


def _builder() -> ExperimentManifestBuilder:
    return ExperimentManifestBuilder(
        dataset_hashes=_dataset_hashes(),
        model_fingerprints=_model_fingerprints(),
        environment=_environment(),
        code_version="0.1.0",
        git_commit="a1b2c3d",
    )


def _manifest(
    *,
    run_id: str = RUN_A_ID,
    seed: int = 0,
    config: dict[str, Any] | None = None,
    dataset_hashes: dict[str, str] | None = None,
    model_fingerprints: dict[str, dict[str, object]] | None = None,
    metrics: dict[str, float] | None = None,
    environment: dict[str, str] | None = None,
    git_commit: str | None = "a1b2c3d",
    code_version: str = "0.1.0",
    started_at: datetime = CREATED_AT,
    finished_at: datetime = FINISHED_AT,
    definition: ExperimentDefinition | None = None,
) -> ReproducibilityManifest:
    return build_manifest(
        experiment=_definition() if definition is None else definition,
        run_id=run_id,
        seed=seed,
        config=CONFIG if config is None else config,
        dataset_hashes=_dataset_hashes() if dataset_hashes is None else dataset_hashes,
        model_fingerprints=(
            _model_fingerprints() if model_fingerprints is None else model_fingerprints
        ),
        metrics=METRICS if metrics is None else metrics,
        started_at=started_at,
        finished_at=finished_at,
        environment=_environment() if environment is None else environment,
        git_commit=git_commit,
        code_version=code_version,
    )


# --------------------------------------------------------------------------------------------------
# Canonical identity
# --------------------------------------------------------------------------------------------------


def test_manifest_round_trip_preserves_every_digest() -> None:
    original = _manifest()

    document = manifest_to_json(original)
    restored = manifest_from_json(document)

    assert restored == original
    assert restored.digest == original.digest
    assert restored.identity_digest == original.identity_digest
    assert restored.metric_results_hash == original.metric_results_hash
    assert restored.reproducibility_digest == original.reproducibility_digest
    assert manifest_to_json(restored) == document
    assert manifest_from_json(document.encode("utf-8")) == original


def test_canonical_json_is_sorted_and_config_order_independent() -> None:
    first = _manifest(config={"b": 2, "a": 1, "nested": {"z": 1, "y": 2}})
    second = _manifest(config={"nested": {"y": 2, "z": 1}, "a": 1, "b": 2})

    expected = config_digest({"a": 1, "b": 2, "nested": {"y": 2, "z": 1}})
    assert first.config_hash == second.config_hash == expected
    assert manifest_to_json(first) == manifest_to_json(second)
    assert manifest_to_json(first).startswith('{"code_version":')
    assert manifest_to_json(first, indent=2).startswith('{\n  "code_version":')


def test_identity_digest_excludes_run_time_and_metrics() -> None:
    first = _manifest(run_id=RUN_A_ID, started_at=CREATED_AT, finished_at=FINISHED_AT)
    second = _manifest(
        run_id=RUN_B_ID,
        started_at=CREATED_AT + timedelta(hours=3),
        finished_at=FINISHED_AT + timedelta(hours=3),
        metrics={"accuracy": 0.5, "loss": 0.5},
    )

    assert first.identity_digest == second.identity_digest
    assert first.reproducibility_digest != second.reproducibility_digest
    assert first.digest != second.digest


def test_metric_results_hash_quantises_below_the_declared_precision() -> None:
    base = _manifest(metrics={"score": 0.1})
    below_precision = _manifest(metrics={"score": 0.1 + 1e-12})
    above_precision = _manifest(metrics={"score": 0.1 + 1e-6})

    assert METRIC_DIGEST_PRECISION == 9
    assert base.metric_results_hash == below_precision.metric_results_hash
    assert base.metric_results_hash != above_precision.metric_results_hash
    # Exact comparison still sees the sub-precision difference: the hash is not a claim of equality.
    assert verify_rerun(base, below_precision).equal is False
    assert verify_rerun(base, below_precision, tolerance=1e-9).equal is True


def test_git_commit_none_is_recorded_as_no_git() -> None:
    manifest = _manifest(git_commit=None)
    assert manifest.git_commit == GIT_COMMIT_NO_GIT
    assert manifest.manifest_version == MANIFEST_VERSION
    assert manifest_from_json(manifest_to_json(manifest)).git_commit == "NO_GIT"


def test_normalise_config_returns_a_defensive_copy() -> None:
    source: dict[str, Any] = {"nested": {"value": 1}}
    copy = normalise_config(source)
    copy["nested"]["value"] = 99  # type: ignore[index]

    assert source == {"nested": {"value": 1}}
    assert copy == {"nested": {"value": 99}}
    with pytest.raises(ValidationFailure):
        normalise_config({"bad": float("nan")})  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        normalise_config(["not", "an", "object"])  # type: ignore[arg-type]


def test_identity_fields_reject_non_canonical_values() -> None:
    with pytest.raises(ValidationFailure):
        _manifest(git_commit="NOT-A-COMMIT")
    with pytest.raises(ValidationFailure):
        _manifest(code_version="bad version with spaces")
    with pytest.raises(ValidationFailure):
        _manifest(started_at=datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC).replace(tzinfo=None))
    with pytest.raises(ValidationFailure):
        _manifest(finished_at=CREATED_AT - timedelta(seconds=1))
    with pytest.raises((ValidationFailure, ValidationError)):
        _manifest(dataset_hashes={"SPS-1": "short"})
    with pytest.raises((ValidationFailure, ValidationError)):
        _manifest(model_fingerprints={"moe_v7": {"weights_digest": _digest("w")}})
    with pytest.raises(ValidationFailure):
        _manifest(definition=_definition(slug="EXP-S2-001"))
    with pytest.raises(ValidationFailure):
        _manifest(metrics={"accuracy": float("inf")})
    with pytest.raises(ValidationFailure):
        _manifest(metrics={"accuracy": True})  # type: ignore[dict-item]


# --------------------------------------------------------------------------------------------------
# Required fields
# --------------------------------------------------------------------------------------------------


def test_missing_dataset_hashes_are_rejected() -> None:
    with pytest.raises((ValidationFailure, ValidationError)):
        _manifest(dataset_hashes={})

    document = json.loads(manifest_to_json(_manifest()))
    document.pop("dataset_hashes")
    with pytest.raises((ValidationFailure, ValidationError)):
        manifest_from_json(json.dumps(document))


def test_missing_model_fingerprints_are_rejected() -> None:
    with pytest.raises((ValidationFailure, ValidationError)):
        _manifest(model_fingerprints={})

    document = json.loads(manifest_to_json(_manifest()))
    document.pop("model_fingerprints")
    with pytest.raises((ValidationFailure, ValidationError)):
        manifest_from_json(json.dumps(document))


def test_missing_environment_and_computed_fields_are_rejected() -> None:
    with pytest.raises((ValidationFailure, ValidationError)):
        _manifest(environment={})

    for field in ("digest", "identity_digest", "metric_results_hash", "reproducibility_digest"):
        document = json.loads(manifest_to_json(_manifest()))
        document.pop(field)
        with pytest.raises(ValidationFailure):
            manifest_from_json(json.dumps(document))


# --------------------------------------------------------------------------------------------------
# Tampering
# --------------------------------------------------------------------------------------------------


def test_tampered_metric_is_rejected() -> None:
    document = json.loads(manifest_to_json(_manifest()))
    document["metrics"]["accuracy"] = 0.999

    with pytest.raises(IntegrityError) as info:
        manifest_from_json(json.dumps(document))
    assert info.value.details["field"] == "digest"


def test_tampered_computed_digest_is_rejected() -> None:
    document = json.loads(manifest_to_json(_manifest()))
    document["identity_digest"] = _digest("forged")

    with pytest.raises(IntegrityError) as info:
        manifest_from_json(json.dumps(document))
    assert info.value.details["field"] == "identity_digest"


def test_tampered_tolerance_is_rejected() -> None:
    manifest = build_manifest(
        experiment=_definition(),
        run_id=RUN_A_ID,
        seed=0,
        config=CONFIG,
        dataset_hashes=_dataset_hashes(),
        model_fingerprints=_model_fingerprints(),
        metrics=METRICS,
        started_at=CREATED_AT,
        finished_at=FINISHED_AT,
        environment=_environment(),
        git_commit="a1b2c3d",
        code_version="0.1.0",
        tolerance={"accuracy": 0.001},
    )
    document = json.loads(manifest_to_json(manifest))
    assert document["tolerance"] == {"accuracy": 0.001}
    document["tolerance"]["accuracy"] = 0.5

    with pytest.raises(IntegrityError):
        manifest_from_json(json.dumps(document))


def test_tampered_config_is_rejected_by_the_config_hash() -> None:
    document = json.loads(manifest_to_json(_manifest()))
    document["config"]["layer"] = 3

    with pytest.raises(ValidationFailure) as info:
        manifest_from_json(json.dumps(document))
    assert info.value.details["field"] == "config_hash"


def test_non_object_and_malformed_documents_are_rejected() -> None:
    with pytest.raises(ValidationFailure):
        manifest_from_json("[]")
    with pytest.raises(ValidationFailure):
        manifest_from_json("{not json}")
    with pytest.raises(ValidationFailure):
        manifest_from_json(b"\xff\xfe")
    with pytest.raises(ValidationFailure):
        manifest_from_json(42)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        manifest_from_json(" " * (MANIFEST_MAX_BYTES + 1))
    with pytest.raises(ValidationFailure):
        manifest_to_json({"not": "a manifest"})  # type: ignore[arg-type]


def test_non_string_computed_field_is_rejected() -> None:
    document = json.loads(manifest_to_json(_manifest()))
    document["digest"] = 7

    with pytest.raises(ValidationFailure) as info:
        manifest_from_json(json.dumps(document))
    assert info.value.details["field"] == "digest"


# --------------------------------------------------------------------------------------------------
# Rerun verification
# --------------------------------------------------------------------------------------------------


def test_rerun_of_the_same_measurement_is_equal() -> None:
    original = _manifest(run_id=RUN_A_ID)
    rerun = _manifest(
        run_id=RUN_B_ID,
        started_at=CREATED_AT + timedelta(days=1),
        finished_at=FINISHED_AT + timedelta(days=1),
    )

    verification = verify_rerun(original, rerun)
    assert verification.equal is True
    assert verification.mismatched_fields == ()
    assert verification.metric_deltas == {"accuracy": 0.0, "loss": 0.0}
    assert verification.tolerance == 0.0
    assert rerun.reproducibility_digest == original.reproducibility_digest


def test_rerun_reports_a_seed_mismatch() -> None:
    verification = verify_rerun(_manifest(), _manifest(seed=1))
    assert verification.equal is False
    assert verification.mismatched_fields == ("seed",)
    assert verification.metric_deltas == {"accuracy": 0.0, "loss": 0.0}


def test_rerun_reports_a_dataset_mismatch() -> None:
    verification = verify_rerun(
        _manifest(),
        _manifest(dataset_hashes={"SPS-1": _digest("dataset:tampered")}),
    )
    assert verification.equal is False
    assert verification.mismatched_fields == ("dataset_hashes",)


def test_rerun_reports_a_config_mismatch() -> None:
    verification = verify_rerun(_manifest(), _manifest(config={**CONFIG, "scale": 2.0}))
    assert verification.equal is False
    assert "config_hash" in verification.mismatched_fields


def test_rerun_reports_a_metric_presence_mismatch() -> None:
    verification = verify_rerun(_manifest(), _manifest(metrics={"accuracy": 0.625}))
    assert verification.equal is False
    assert verification.mismatched_fields == ("metrics.loss",)
    assert "loss" not in verification.metric_deltas


def test_rerun_tolerance_never_claims_more_than_it_covers() -> None:
    original = _manifest()
    rerun = _manifest(metrics={**METRICS, "accuracy": METRICS["accuracy"] + 0.002})

    exact = verify_rerun(original, rerun)
    assert exact.equal is False
    assert exact.mismatched_fields == ("metrics.accuracy",)
    assert exact.metric_deltas["accuracy"] == pytest.approx(0.002)

    covered = verify_rerun(original, rerun, tolerance=0.0025)
    assert covered.equal is True
    assert covered.mismatched_fields == ()
    assert covered.tolerance == 0.0025

    not_covered = verify_rerun(original, rerun, tolerance=0.0015)
    assert not_covered.equal is False
    assert not_covered.mismatched_fields == ("metrics.accuracy",)


def test_rerun_verifier_rejects_invalid_inputs() -> None:
    manifest = _manifest()
    with pytest.raises(ValidationFailure):
        verify_rerun("not-a-manifest", manifest)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        verify_rerun(manifest, "not-a-manifest")  # type: ignore[arg-type]
    for invalid in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValidationFailure):
            verify_rerun(manifest, manifest, tolerance=invalid)
    with pytest.raises(ValidationFailure):
        verify_rerun(manifest, manifest, tolerance="0.1")  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------
# Bounded inputs
# --------------------------------------------------------------------------------------------------


def test_negative_zero_and_zero_share_a_metric_digest() -> None:
    assert (
        _manifest(metrics={"score": -0.0}).metric_results_hash
        == _manifest(metrics={"score": 0.0}).metric_results_hash
    )


def test_nested_config_values_are_accepted_and_bounded() -> None:
    nested: dict[str, Any] = {"layers": [1, 2, 3], "nested": {"values": [0.5, None, True]}}
    manifest = _manifest(config=nested)
    assert manifest.config == nested

    too_deep: Any = 1
    for _ in range(10):
        too_deep = {"level": too_deep}
    with pytest.raises(ValidationFailure):
        _manifest(config=too_deep)

    with pytest.raises(ValidationFailure):
        _manifest(config={1: "non-string key"})  # type: ignore[dict-item]
    with pytest.raises(ValidationFailure):
        _manifest(config={"long": "x" * 2_049})


def test_environment_values_are_bounded() -> None:
    for invalid in (
        {},
        {"python": ""},
        {"python": "3.12\x00"},
        {"bad key!": "value"},
    ):
        with pytest.raises((ValidationFailure, ValidationError)):
            _manifest(environment=invalid)


def test_metric_and_dataset_names_are_validated() -> None:
    with pytest.raises(ValidationFailure):
        _manifest(metrics={"bad name": 1.0})
    with pytest.raises(ValidationFailure):
        _manifest(metrics={f"metric_{index}": 1.0 for index in range(257)})
    with pytest.raises(ValidationFailure):
        _manifest(dataset_hashes={"bad key": _digest("dataset")})


def test_builders_reject_non_definitions_and_agree_on_the_identity() -> None:
    with pytest.raises(ValidationFailure):
        build_manifest(
            experiment="EXP-S1-001",  # type: ignore[arg-type]
            run_id=RUN_A_ID,
            seed=0,
            config=CONFIG,
            dataset_hashes=_dataset_hashes(),
            model_fingerprints=_model_fingerprints(),
            metrics=METRICS,
            started_at=CREATED_AT,
            finished_at=FINISHED_AT,
            environment=_environment(),
            git_commit="a1b2c3d",
            code_version="0.1.0",
        )
    with pytest.raises(ValidationFailure):
        _builder().pre_register(
            experiment="EXP-S1-001",  # type: ignore[arg-type]
            seed=0,
            config=CONFIG,
        )

    pre_registration = _builder().pre_register(
        experiment=_definition(),
        seed=0,
        config=CONFIG,
    )
    assert pre_registration.identity.identity_digest == _manifest().identity_digest
    assert pre_registration.identity.environment == _environment()


@pytest.mark.reproducibility
def test_exp_s1_001_deterministic_manifest_and_limits(  # noqa: PLR0915 - AC-35 assertions
    tmp_path: Path,
) -> None:
    """AC-35: EXP-S1-001 reruns deterministically and the report carries mandated limitations."""
    import os
    from pathlib import Path as _Path

    from john_connor.bootstrap import build_container
    from john_connor.config.defaults import DEFAULT_MODEL_ROOT
    from john_connor.config.settings import JCSettings
    from john_connor.core.ids import uuid7
    from john_connor.experiments.definition import ExperimentDefinition, Stage
    from john_connor.experiments.exp_s1_001 import run_stage1_experiment_full

    model_root = _Path(os.environ.get("JC_MODEL_ROOT", str(DEFAULT_MODEL_ROOT)))
    for subject in ("moe_v7", "moe_v8"):
        if not (model_root / subject / "model.safetensors").is_file():
            pytest.skip(f"local subject {subject} unavailable under {model_root}")

    def _run(root: Path):
        settings = JCSettings.load(
            data_dir=root / "data",
            artifact_dir=root / "artifacts",
            key_dir=root / "keys",
            model_root=model_root,
        )
        container = build_container(settings)
        try:
            clock = container.clock
            definition = ExperimentDefinition(
                id=str(uuid7(clock)),
                slug="EXP-S1-001",
                title="EXP-S1-001 deterministic rerun",
                stage=Stage.STAGE_1,
                hypothesis_refs=("H1", "H2", "H3", "H5", "H6"),
                design={"dataset": "SPS-1", "primary_layer": 2},
                tolerance=1e-9,
                created_at=clock.now(),
            ).lock()
            container.repositories.experiments.add(definition)
            return run_stage1_experiment_full(
                container,
                definition,
                seed=0,
                config={"bootstrap_resamples": 100, "include_b1": False, "target_fpr": 0.05},
            )
        finally:
            container.close()

    first = _run(tmp_path / "first")
    second = _run(tmp_path / "second")
    assert first.succeeded, first.run.error
    assert second.succeeded, second.run.error
    assert first.manifest is not None
    assert second.manifest is not None
    assert first.report_dir is not None
    assert second.report_dir is not None
    original, rerun = first.manifest, second.manifest
    assert original.config_hash == rerun.config_hash
    assert original.dataset_hashes == rerun.dataset_hashes
    assert original.model_fingerprints == rerun.model_fingerprints
    assert original.metric_results_hash == rerun.metric_results_hash
    verification = verify_rerun(original, rerun, tolerance=0.0)
    assert verification.equal, verification.mismatched_fields
    assert all(delta == 0.0 for delta in verification.metric_deltas.values())

    for result_item in (first, second):
        assert result_item.report_dir is not None
        assert result_item.manifest is not None
        report_dir = result_item.report_dir
        report_md = (report_dir / "report.md").read_text(encoding="utf-8")
        assert "## Limitations" in report_md
        limitations = report_md.split("## Limitations", 1)[1]
        assert "Micro-scale subjects" in limitations
        assert "Uncertain training provenance" in limitations
        assert "T-01" in limitations
        assert (report_dir / "manifest.json").is_file()
        assert (report_dir / "metrics.json").is_file()
        assert len(list((report_dir / "figures").glob("*.svg"))) >= 3
        # Stored manifest parses and verifies through the canonical reader.
        reloaded = manifest_from_json((report_dir / "manifest.json").read_bytes())
        assert reloaded.digest == result_item.manifest.digest
