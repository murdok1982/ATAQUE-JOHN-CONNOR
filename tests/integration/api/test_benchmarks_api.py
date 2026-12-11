"""API tests for the benchmark endpoints (JC-054).

The suite is exercised through the production middleware stack, the real role gate and a real
background worker. The tests assert the long-running contract (``202`` -> poll -> ``200``), strict
schema rejection (``422``), capability denial (``403``) and a missing result (``404``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from integration.api import ApiHarness, api_harness, role_headers
from john_connor.benchmarks.baselines import B2_NAME, B5_NAME, B6_NEAREST_CENTROID_NAME

pytestmark = [pytest.mark.integration, pytest.mark.api]

RESEARCHER = role_headers("researcher")
AUDITOR = role_headers("auditor")

DATASET_ITEMS = 384
FEATURES = 8
CLASSES = 12
BOOTSTRAP = 200
UNKNOWN_RUN = "0" * 32


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    """Default harness; the benchmark route does not touch the model registry."""
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def _payload(*, rows: int = DATASET_ITEMS, width: int = FEATURES) -> dict[str, object]:
    """Build a valid benchmark body with separable synthetic features."""
    rng = np.random.default_rng(20261211)
    labels = [f"class_{index % CLASSES}" for index in range(rows)]
    vocabulary = sorted(set(labels))
    means = rng.normal(scale=2.5, size=(len(vocabulary), width))
    index = {label: position for position, label in enumerate(vocabulary)}
    features = [
        (means[index[label]] + rng.normal(scale=0.15, size=width)).tolist() for label in labels
    ]
    return {
        "features": features,
        "labels": labels,
        "config": {
            "dataset_name": "SPS-1",
            "seed": 20261211,
            "bootstrap_resamples": BOOTSTRAP,
            "confidence": 0.95,
        },
    }


def _poll(api: ApiHarness, run_id: str) -> dict[str, object]:
    """Poll a queued run until it finishes, with a small bounded sleep."""
    deadline = time.monotonic() + 10.0
    last_status = 404
    while time.monotonic() < deadline:
        response = api.client.get(f"/api/v1/benchmarks/results/{run_id}", headers=AUDITOR)
        last_status = response.status_code
        if response.status_code == 200:
            return response.json()
        if response.status_code != 404:
            pytest.fail(f"unexpected polling status {response.status_code}: {response.text}")
        time.sleep(0.01)
    pytest.fail(f"benchmark did not finish before the deadline (last status {last_status})")


def test_run_is_accepted_then_observable_through_get(api: ApiHarness) -> None:
    """POST returns 202 with a run id; GET returns 404 until done and 200 afterwards."""
    accepted = api.client.post("/api/v1/benchmarks/run", json=_payload(), headers=RESEARCHER)
    assert accepted.status_code == 202, accepted.text
    accepted_body = accepted.json()
    run_id = accepted_body["run_id"]
    assert run_id
    assert accepted_body["status"] == "QUEUED"
    assert accepted_body["created_at"]

    # The run may finish between the 202 and the first poll; both 404 and 200 are valid here.
    first = api.client.get(f"/api/v1/benchmarks/results/{run_id}", headers=AUDITOR)
    assert first.status_code in {200, 404}

    result = _poll(api, run_id)
    assert result["run_id"] == run_id
    assert result["verdict"] in {"SUPPORTED", "REFUTED", "UNDERPOWERED"}
    assert len(result["dataset_hash"]) == 64

    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    assert "probe_top1" in metrics
    assert "transfer_accuracy_delta" in metrics
    for metric in metrics.values():
        assert isinstance(metric, dict)
        assert metric["n"] >= 1
        assert metric["ci_lower"] <= metric["value"] <= metric["ci_upper"]

    baselines = result["baselines"]
    assert isinstance(baselines, list)
    names = {row["name"] for row in baselines}
    assert {B2_NAME, B5_NAME, B6_NEAREST_CENTROID_NAME} <= names
    assert all(row["n_test"] == metrics["probe_top1"]["n"] for row in baselines)

    calibration = result["calibration"]
    assert isinstance(calibration, dict)
    assert calibration["total"] == metrics["probe_top1"]["n"]
    assert abs(calibration["ece"] - metrics["probe_ece"]["value"]) <= 1e-12
    assert len(calibration["bins"]) == calibration["n_bins"]

    adapter_results = result["adapter_results"]
    assert isinstance(adapter_results, list)
    assert adapter_results[0]["adapter_type"] == "identity"

    assert result["started_at"]
    assert result["finished_at"]


def test_run_requires_the_researcher_capability(api: ApiHarness) -> None:
    """The read-only role is rejected before a job is created."""
    response = api.client.post("/api/v1/benchmarks/run", json=_payload(), headers=AUDITOR)

    assert response.status_code == 403
    error = response.json()["error"]
    assert error["code"] == "jc.api.role_denied"
    assert "details" not in error


def test_invalid_features_are_rejected_at_the_boundary(api: ApiHarness) -> None:
    """Nested-list bounds, row width and label alignment are all 422s."""
    too_many_rows = _payload(rows=513)
    response = api.client.post("/api/v1/benchmarks/run", json=too_many_rows, headers=RESEARCHER)
    assert response.status_code == 422

    ragged = _payload()
    features = ragged["features"]
    assert isinstance(features, list)
    features[0] = features[0] + [0.0]
    response = api.client.post("/api/v1/benchmarks/run", json=ragged, headers=RESEARCHER)
    assert response.status_code == 422

    mismatched = _payload()
    labels = mismatched["labels"]
    assert isinstance(labels, list)
    mismatched["labels"] = labels[:-1]
    response = api.client.post("/api/v1/benchmarks/run", json=mismatched, headers=RESEARCHER)
    assert response.status_code == 422

    non_finite = _payload(rows=64, width=4)
    non_finite_features = non_finite["features"]
    assert isinstance(non_finite_features, list)
    non_finite_features[0][0] = float("nan")
    # httpx refuses to encode NaN itself; send the JSON text so the server-side schema must reject
    # the non-finite value rather than the transport silently substituting one.
    response = api.client.post(
        "/api/v1/benchmarks/run",
        content=json.dumps(non_finite),
        headers={**RESEARCHER, "Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_unknown_run_id_is_not_found(api: ApiHarness) -> None:
    """A well-formed but unknown run id is 404, never a fabricated result."""
    response = api.client.get(f"/api/v1/benchmarks/results/{UNKNOWN_RUN}", headers=AUDITOR)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "jc.resource.not_found"


def test_unknown_role_is_rejected_on_the_benchmark_routes(api: ApiHarness) -> None:
    """An unrecognised capability label is a 403 on POST and GET."""
    post = api.client.post(
        "/api/v1/benchmarks/run",
        json=_payload(),
        headers=role_headers("wizard"),
    )
    assert post.status_code == 403
    assert post.json()["error"]["code"] == "jc.api.unknown_role"

    get = api.client.get(
        f"/api/v1/benchmarks/results/{UNKNOWN_RUN}",
        headers=role_headers("wizard"),
    )
    assert get.status_code == 403
    assert get.json()["error"]["code"] == "jc.api.unknown_role"


def test_result_is_auditor_readable(api: ApiHarness) -> None:
    """An auditor can poll a run created by a researcher but cannot create one."""
    accepted = api.client.post("/api/v1/benchmarks/run", json=_payload(), headers=RESEARCHER)
    assert accepted.status_code == 202
    run_id = accepted.json()["run_id"]

    result = _poll(api, run_id)
    assert result["run_id"] == run_id
    assert (
        api.client.post("/api/v1/benchmarks/run", json=_payload(), headers=AUDITOR).status_code
        == 403
    )
