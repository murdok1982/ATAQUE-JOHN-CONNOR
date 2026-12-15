"""Report generation tests (JC-093): mandatory limitations, figures and immutable files."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from john_connor.benchmarks.suite import BenchmarkConfig, run_benchmark
from john_connor.core.errors import ConflictError, ValidationFailure
from john_connor.experiments.definition import ExperimentDefinition, Stage
from john_connor.experiments.manifest import ExperimentManifestBuilder
from john_connor.experiments.reports import (
    MANDATED_LIMITATIONS,
    build_stage1_figures,
    render_stage1_markdown,
    write_report_bundle,
)

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
RUN_ID = "00000000-0000-7000-8000-0000000000aa"
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _benchmark():
    rng = np.random.default_rng(20261211)
    rows, width, classes = 384, 8, 12
    labels = [f"family_{index % classes}" for index in range(rows)]
    means = rng.normal(scale=2.5, size=(classes, width))
    features = np.asarray(
        [means[index % classes] + rng.normal(scale=0.2, size=width) for index in range(rows)]
    )
    return run_benchmark(
        features,
        labels,
        BenchmarkConfig(
            dataset_name="SPS-1",
            seed=20261211,
            bootstrap_resamples=100,
            confidence=0.95,
        ),
        clock=_FixedClock(),
    )


class _FixedClock:
    def now(self) -> datetime:
        return NOW

    def monotonic_ns(self) -> int:
        return 0


def _manifest():
    definition = ExperimentDefinition(
        id="00000000-0000-7000-8000-000000000001",
        slug="EXP-S1-001",
        title="Report unit fixture",
        stage=Stage.STAGE_1,
        hypothesis_refs=("H1", "H2", "H3"),
        design={"dataset": "SPS-1"},
        tolerance=1e-9,
        created_at=NOW,
    ).lock()
    builder = ExperimentManifestBuilder(
        dataset_hashes={"SPS-1": DIGEST_A},
        model_fingerprints={
            "moe_v7": {"weights_digest": DIGEST_A, "config_digest": DIGEST_B, "param_count": 100},
            "moe_v8": {"weights_digest": DIGEST_B, "config_digest": DIGEST_A, "param_count": 120},
        },
        environment={"python": "3.12.16", "platform": "test"},
        code_version="john-connor-test",
        git_commit=None,
    )
    return builder.build(
        experiment=definition,
        run_id=RUN_ID,
        seed=0,
        config={"bootstrap_resamples": 100},
        metrics={"m1": 0.5, "m2": 1.0},
        started_at=NOW,
        finished_at=NOW + timedelta(seconds=1),
    )


def _adapter_rows():
    return [
        {
            "adapter_type": name,
            "parameter_count": 100,
            "n_train": 10,
            "n_test": 5,
            "r2_internal": 0.8,
            "r2_instance": 0.75,
            "mse_instance": 0.1,
            "cosine_instance": 0.9,
            "n_family": 6,
            "r2_family": 0.6,
            "mse_family": 0.2,
        }
        for name in ("identity", "affine", "orthogonal", "cca_projection", "mlp_shallow")
    ]


def test_report_contains_mandated_limitations_and_figures(tmp_path: Path) -> None:
    benchmark = _benchmark()
    manifest = _manifest()
    adapters = _adapter_rows()
    similarity = {"cka_linear": 0.9, "svcca": 0.8, "cca": 0.85}
    controls = {"B1_random_init": {"value": 0.2, "n": 10}, "B4_identity": {"value": 0.1, "n": 10}}
    defense_metrics = {
        "defense_clean_fpr": 0.04,
        "defense_precision": 0.9,
        "defense_recall": 0.8,
        "defense_f1": 0.85,
        "defense_roc_auc": 0.93,
        "defense_tpr_mean_shift_2sigma": 0.9,
        "defense_tpr_mean_shift_4sigma": 1.0,
        "defense_fpr_benign_replay": 0.02,
        "defense_latency_ms_per_vector": 0.2,
        "defense_peak_rss_kb": 100000.0,
    }
    defense_details = {
        "h5_verdict": "SUPPORTED",
        "h6_verdict": "SUPPORTED_WITHIN_THREAT_MODEL",
        "threshold": 0.5,
        "limitation": (
            "T-01 residual: in-distribution manipulation is undetectable by construction."
        ),
    }
    report_md = render_stage1_markdown(
        run_id=RUN_ID,
        manifest=manifest,
        benchmark=benchmark,
        adapter_rows=adapters,
        similarity=similarity,
        verdicts={"H1": "DEMONSTRATED", "H2": "SUPPORTED", "H3": benchmark.verdict},
        defense_metrics=defense_metrics,
        defense_details=defense_details,
        controls=controls,
    )
    assert len(MANDATED_LIMITATIONS) == 8
    section = report_md.split("## Limitations", 1)[1]
    for limitation in MANDATED_LIMITATIONS:
        assert limitation.split(".")[0] in section
    assert "Micro-scale subjects" in section
    assert "Uncertain training provenance" in section

    figures = build_stage1_figures(
        benchmark=benchmark,
        adapter_rows=adapters,
        similarity=similarity,
    )
    assert {"retrieval-vs-baseline", "cka-heatmap", "reliability", "adapter-r2"} <= set(figures)
    for svg in figures.values():
        assert svg.startswith("<svg") or "<svg" in svg
        assert "<script" not in svg

    directory = write_report_bundle(
        reports_root=tmp_path / "reports",
        run_id=RUN_ID,
        report_md=report_md,
        metrics={"verdicts": {"H1": "DEMONSTRATED"}, "n": 1},
        manifest=manifest,
        figures=figures,
    )
    assert (directory / "report.md").is_file()
    assert (directory / "metrics.json").is_file()
    assert (directory / "manifest.json").is_file()
    assert len(list((directory / "figures").glob("*.svg"))) == len(figures)
    # Never overwrite an existing report directory.
    with pytest.raises(ConflictError):
        write_report_bundle(
            reports_root=tmp_path / "reports",
            run_id=RUN_ID,
            report_md=report_md,
            metrics={},
            manifest=manifest,
            figures=figures,
        )


def test_report_requires_limitations_section(tmp_path: Path) -> None:
    with pytest.raises(ValidationFailure):
        write_report_bundle(
            reports_root=tmp_path / "reports",
            run_id=RUN_ID,
            report_md="# Report without limitations",
            metrics={},
            manifest=_manifest(),
            figures={},
        )
