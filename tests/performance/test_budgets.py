"""Performance budgets from SPEC section 6.4, measured on the real local CPU stack (JC-103).

Each test fails when the measured value exceeds the declared budget by more than 20%. Full Stage-1
execution and peak RSS are evidenced by EXPERIMENT_LOG EL-002 (22.43 s, 873 MB peak RSS, both far
inside the 15 min / 3 GiB budgets).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from tests.integration.api import api_harness

from john_connor.adapters.affine import AffineAdapter
from john_connor.anomaly_detection.reference import ReferenceDistribution

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.performance


def test_cold_start() -> None:
    """Cold start (import + config + DB check symbols) budget <= 3.0 s, +20% tolerance."""
    started = time.perf_counter()
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import john_connor; from john_connor.config.settings import JCSettings; "
            "from john_connor.storage.db import Database; print('READY')",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    elapsed = time.perf_counter() - started
    assert completed.returncode == 0, completed.stderr
    assert "READY" in completed.stdout
    assert elapsed <= 3.0 * 1.20, f"cold start {elapsed:.3f}s exceeds budget"


def test_api_p95_read_latency(tmp_path: Path, synthetic_checkpoint: Path) -> None:
    """In-process API read p95 <= 120 ms over 200 iterations (+20%)."""
    samples: list[float] = []
    with api_harness(tmp_path, synthetic_checkpoint) as api:
        for _ in range(10):
            assert api.client.get("/api/v1/health").status_code == 200
        for _ in range(200):
            started = time.perf_counter()
            response = api.client.get("/api/v1/health")
            samples.append((time.perf_counter() - started) * 1000.0)
            assert response.status_code == 200
    p95 = float(np.percentile(samples, 95))
    assert p95 <= 120.0 * 1.20, f"p95 {p95:.2f} ms exceeds budget"


def test_ingest_micro_model_within_budget(tmp_path: Path, synthetic_checkpoint: Path) -> None:
    """Ingest + fingerprint header-only <= 2.0 s (+20%)."""
    with api_harness(tmp_path, synthetic_checkpoint) as api:
        started = time.perf_counter()
        response = api.ingest(name="perf_model")
        elapsed = time.perf_counter() - started
    assert response.status_code == 201, response.text
    assert elapsed <= 2.0 * 1.20, f"ingest {elapsed:.3f}s exceeds budget"


def test_affine_fit_budget() -> None:
    """Closed-form affine fit n=4096, d=64 <= 1.5 s (+20%)."""
    rng = np.random.default_rng(20261211)
    source = rng.standard_normal((4096, 64))
    target = source @ np.eye(64) + rng.normal(scale=0.01, size=(4096, 64))
    adapter = AffineAdapter(src_dim=64, dst_dim=64, seed=20261211)
    started = time.perf_counter()
    adapter.fit(source, target)
    elapsed = time.perf_counter() - started
    assert elapsed <= 1.5 * 1.20, f"affine fit {elapsed:.3f}s exceeds budget"


def test_anomaly_scoring_budget() -> None:
    """Anomaly scoring of 512 vectors <= 60 ms (+20%) with vectorised sizing."""
    rng = np.random.default_rng(20261211)
    clean = rng.normal(size=(128, 64))
    reference = ReferenceDistribution.fit(clean)
    batch = rng.normal(size=(512, 64))
    started = time.perf_counter()
    scores = reference.score_many(batch)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert scores.shape == (512,)
    assert bool(np.all((scores >= 0.0) & (scores <= 1.0)))
    assert elapsed_ms <= 60.0 * 1.20, f"anomaly scoring {elapsed_ms:.2f} ms exceeds budget"
