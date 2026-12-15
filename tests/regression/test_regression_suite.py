"""Regression suite: one test per fixed defect / corrected overclaim (JC-102).

Each case names the defect or ADR it protects so a future refactor cannot silently reintroduce it.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from john_connor.defense import Decision, DecisionEffect
from john_connor.experiments.exp_s1_001 import _verdicts
from john_connor.policy.engine import PolicyEngine

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]

pytestmark = [pytest.mark.regression, pytest.mark.unit]


def test_pca_large_scale_inputs_remain_finite_and_ordered() -> None:
    """Commit c2b82c0 regression: scaling before LAPACK keeps huge inputs numerically stable."""
    from john_connor.representations.metrics import pca

    rng = np.random.default_rng(20261211)
    base = rng.normal(size=(40, 4))
    scaled = base * 1e9
    analysis = pca(scaled)
    assert np.isfinite(analysis.explained_variance).all()
    assert np.isfinite(analysis.components).all()
    assert np.all(np.diff(analysis.explained_variance) <= 1e-6 * analysis.explained_variance[0])


def test_defense_decision_imports_without_cycle() -> None:
    """Lazy pipeline exports keep defense.decision importable from the policy layer."""
    assert DecisionEffect.ALLOW.value == "ALLOW"
    assert Decision is not None
    assert PolicyEngine is not None


def test_h1_is_refuted_when_b3_permutation_matches_affine() -> None:
    """Pre-registered falsification shortcut: B3 matching affine refutes H1, never upgrades it."""

    def _row(name: str, r2: float) -> dict[str, object]:
        return {"adapter_type": name, "r2_instance": r2, "r2_family": r2}

    rows = [_row("identity", 0.99), _row("affine", 0.999), _row("orthogonal", 0.998)]
    controls = {
        "B1_random_init": {"value": -0.2},
        "B3_dimension_permutation": {"value": 0.999},
    }
    benchmark = SimpleNamespace(verdict="REFUTED")
    verdicts = _verdicts(rows, controls, benchmark)  # type: ignore[arg-type]
    assert verdicts["H1_linear_alignability"] == "REFUTED"


def test_transformer_pin_reflects_vuln_001_fix() -> None:
    """ADR-011 / VULN-001: transformers stays pinned at the security-fixed 5.25.0."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"transformers==5.25.0"' in pyproject
    assert '"transformers==4.57.6"' not in pyproject
    assert "transformers==5.25.0" in (ROOT / "requirements.lock").read_text(encoding="utf-8")


def test_host_header_guard_blocks_dns_rebinding(tmp_path, synthetic_checkpoint) -> None:  # type: ignore[no-untyped-def]
    """JC-081 regression: a foreign Host header is 403 before any route executes."""
    from tests.integration.api import api_harness

    with api_harness(tmp_path, synthetic_checkpoint) as api:
        response = api.client.get("/api/v1/health", headers={"Host": "attacker.example"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "jc.api.host_rejected"
