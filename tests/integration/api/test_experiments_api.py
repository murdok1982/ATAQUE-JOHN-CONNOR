"""Experiment API tests: create, lock, inspect and closed runner dispatch (JC-080)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from integration.api import ApiHarness, api_harness, role_headers

pytestmark = [pytest.mark.integration, pytest.mark.api]

AUDITOR = role_headers("auditor")
RESEARCHER = role_headers("researcher")


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def _body(slug: str = "EXP-S1-099") -> dict[str, object]:
    return {
        "slug": slug,
        "title": "API experiment lifecycle test",
        "stage": 1,
        "hypothesis_refs": ["H1"],
        "design": {"dataset": "SPS-1", "seed": 0},
        "tolerance": 1e-9,
    }


def test_experiment_create_lock_inspect_and_closed_dispatch(api: ApiHarness) -> None:
    forbidden = api.client.post("/api/v1/experiments", json=_body(), headers=AUDITOR)
    assert forbidden.status_code == 403

    created = api.client.post("/api/v1/experiments", json=_body(), headers=RESEARCHER)
    assert created.status_code == 201, created.text
    experiment = created.json()
    assert experiment["status"] == "DRAFT"

    got = api.client.get(f"/api/v1/experiments/{experiment['id']}", headers=AUDITOR)
    assert got.status_code == 200
    assert got.json()["experiment"]["slug"] == "EXP-S1-099"
    assert got.json()["runs"] == []

    locked = api.client.post(
        f"/api/v1/experiments/{experiment['id']}/lock",
        headers=RESEARCHER,
    )
    assert locked.status_code == 200
    assert locked.json()["status"] == "LOCKED"

    unsupported = api.client.post(
        f"/api/v1/experiments/{experiment['id']}/runs",
        json={"seed": 0, "config": {}},
        headers=RESEARCHER,
    )
    assert unsupported.status_code == 409
    assert unsupported.json()["error"]["code"] == "jc.resource.conflict"

    listed = api.client.get("/api/v1/experiments", headers=AUDITOR)
    assert listed.status_code == 200
    assert listed.json()["meta"]["total"] == 1
    assert api.container.repositories.audit.verify_chain().valid


def test_experiment_validation_and_duplicate_slug(api: ApiHarness) -> None:
    invalid = api.client.post(
        "/api/v1/experiments",
        json={**_body(), "unexpected": True},
        headers=RESEARCHER,
    )
    assert invalid.status_code == 422
    first = api.client.post("/api/v1/experiments", json=_body(), headers=RESEARCHER)
    assert first.status_code == 201
    duplicate = api.client.post("/api/v1/experiments", json=_body(), headers=RESEARCHER)
    assert duplicate.status_code == 409
