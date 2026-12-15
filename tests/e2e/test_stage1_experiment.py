"""End-to-end EXP-S1-001 execution on the real local subject pair (JC-092..094, AC-35).

Marked ``slow`` because it loads ``moe_v7`` and ``moe_v8`` and runs real forwards on CPU. Execute
with ``--runslow``. When the local checkpoints are unavailable the test skips honestly instead of
substituting synthetic subjects.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from john_connor.bootstrap import build_container
from john_connor.config.defaults import DEFAULT_MODEL_ROOT
from john_connor.config.settings import JCSettings
from john_connor.core.ids import uuid7
from john_connor.experiments.definition import ExperimentDefinition, Stage
from john_connor.experiments.exp_s1_001 import run_stage1_experiment_full

pytestmark = [pytest.mark.e2e, pytest.mark.slow]


def test_stage1_experiment_end_to_end(tmp_path: Path) -> None:
    model_root = Path(os.environ.get("JC_MODEL_ROOT", str(DEFAULT_MODEL_ROOT)))
    for subject in ("moe_v7", "moe_v8"):
        if not (model_root / subject / "model.safetensors").is_file():
            pytest.skip(f"local subject {subject} unavailable under {model_root}")
    settings = JCSettings.load(
        data_dir=tmp_path / "data",
        artifact_dir=tmp_path / "artifacts",
        key_dir=tmp_path / "keys",
        model_root=model_root,
    )
    container = build_container(settings)
    try:
        clock = container.clock
        definition = ExperimentDefinition(
            id=str(uuid7(clock)),
            slug="EXP-S1-001",
            title="EXP-S1-001 end-to-end",
            stage=Stage.STAGE_1,
            hypothesis_refs=("H1", "H2", "H3", "H5", "H6"),
            design={"dataset": "SPS-1", "primary_layer": 2, "position": "all/mean"},
            tolerance=1e-9,
            created_at=clock.now(),
        ).lock()
        container.repositories.experiments.add(definition)
        result = run_stage1_experiment_full(
            container,
            definition,
            seed=0,
            config={"bootstrap_resamples": 100, "include_b1": False, "target_fpr": 0.05},
        )
        assert result.succeeded, result.run.error
        assert result.manifest is not None
        assert result.report_dir is not None
        assert result.run.manifest_hash == result.manifest.identity_digest

        # Both split regimes and all five adapter families were evaluated.
        adapters = result.metrics["adapters"]
        assert {row["adapter_type"] for row in adapters} == {
            "identity",
            "affine",
            "orthogonal",
            "cca_projection",
            "mlp_shallow",
        }
        for row in adapters:
            assert row["n_test"] == 45 * 12  # 45 test sequences x 12 positions
            assert row["n_family"] == 96 * 12  # 96 family-holdout sequences x 12 positions
            assert isinstance(row["r2_instance"], float)
            assert isinstance(row["r2_family"], float)
        # Control B3 and B4 are present and derived from the same split.
        controls = result.metrics["controls"]
        assert controls["B3_dimension_permutation"]["n"] == 45
        assert controls["B4_pooled_identity"]["n"] == 45
        # Decoder benchmark, similarity and defense metrics are real numeric measurements.
        benchmark = result.metrics["benchmark"]
        assert benchmark["verdict"] in {"SUPPORTED", "REFUTED", "UNDERPOWERED"}
        assert benchmark["metrics"]["probe_top1"]["n"] >= 58
        assert set(result.metrics["similarity"]) == {"cka_linear", "svcca", "cca"}
        defense = result.metrics["defense"]
        assert 0.0 <= defense["metrics"]["defense_clean_fpr"] <= 1.0
        assert defense["details"]["h5_verdict"] in {"SUPPORTED", "NOT_SUPPORTED"}
        assert "T-01 residual" in defense["details"]["limitation"]
        assert defense["details"]["epistemic_claim"] == "EXPERIMENTAL"
        # Mandatory limitations are verbatim and figures are materialised.
        report_md = (result.report_dir / "report.md").read_text(encoding="utf-8")
        assert "Micro-scale subjects" in report_md
        assert "Uncertain training provenance" in report_md
        assert "JCByteTokenizer" in report_md
        assert "in-distribution" in report_md
        assert "undetectable by construction" in report_md
        assert "## Defenses" not in report_md
        assert len(list((result.report_dir / "figures").glob("*.svg"))) >= 4
        assert container.repositories.audit.verify_chain().valid
    finally:
        container.close()
