"""Defense API tests: events, trust transitions and deny-by-default policies (JC-080)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from integration.api import ApiHarness, api_harness, role_headers

pytestmark = [pytest.mark.integration, pytest.mark.api]

AUDITOR = role_headers("auditor")
OPERATOR = role_headers("operator")


@pytest.fixture
def api(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[ApiHarness]:
    with api_harness(tmp_path, synthetic_checkpoint) as harness:
        yield harness


def _policy_body(*, effect: str = "allow", priority: int = 10) -> dict[str, object]:
    return {
        "name": "allow-latent",
        "priority": priority,
        "effect": effect,
        "match": {"action": "latent.deliver"},
        "conditions": {},
        "version": 1,
        "enabled": True,
    }


def _evaluate(api: ApiHarness) -> dict[str, object]:
    response = api.client.post(
        "/api/v1/defense/policies/evaluate",
        json={
            "request": {
                "actor_role": "operator",
                "subject_id": "sender_model",
                "subject_kind": "sender",
                "action": "latent.deliver",
                "trust_status": "probation",
                "capabilities": [],
                "evaluated_at": datetime(2026, 12, 11, 12, 0, tzinfo=UTC).isoformat(),
            }
        },
        headers=OPERATOR,
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_empty_policy_table_denies_then_allow_rule_flips_without_code(api: ApiHarness) -> None:
    denied = _evaluate(api)
    assert denied["effect"] == "DENY"
    assert denied["reason_code"] == "NO_MATCHING_POLICY"

    created = api.client.post("/api/v1/defense/policies", json=_policy_body(), headers=OPERATOR)
    assert created.status_code == 201, created.text
    policy = created.json()
    assert policy["effect"] == "allow"
    assert _evaluate(api)["effect"] == "ALLOW"

    disabled = api.client.patch(
        f"/api/v1/defense/policies/{policy['id']}",
        json={"enabled": False},
        headers=OPERATOR,
    )
    assert disabled.status_code == 200
    assert disabled.json()["enabled"] is False
    assert _evaluate(api)["effect"] == "DENY"
    assert api.container.repositories.audit.verify_chain().valid


def test_auditor_cannot_mutate_policy_or_trust(api: ApiHarness) -> None:
    """T-07: the read-only role cannot create policies or install trust decisions."""
    denied = api.client.post("/api/v1/defense/policies", json=_policy_body(), headers=AUDITOR)
    assert denied.status_code == 403
    trust = api.client.patch(
        "/api/v1/defense/trust/sender_model",
        json={"status": "trusted", "score": 0.9},
        headers=AUDITOR,
    )
    assert trust.status_code == 403
    policies = api.client.get("/api/v1/defense/policies", headers=AUDITOR)
    assert policies.status_code == 200
    assert policies.json()["data"] == []


def test_operator_trust_change_is_audited_and_listed(api: ApiHarness) -> None:
    response = api.client.patch(
        "/api/v1/defense/trust/sender_model",
        json={"status": "quarantined", "score": 0.1},
        headers=OPERATOR,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "quarantined"
    assert body["subject_id"] == "sender_model"
    listed = api.client.get("/api/v1/defense/trust", headers=AUDITOR)
    assert listed.status_code == 200
    assert len(listed.json()["data"]) == 1
    entries = api.container.repositories.audit.list_entries()
    assert any(entry.action.startswith("TRUST_") or "TRUST" in entry.action for entry in entries)
    assert api.container.repositories.audit.verify_chain().valid


def test_invalid_policy_rule_is_422_and_events_endpoint_works(api: ApiHarness) -> None:
    invalid = api.client.post(
        "/api/v1/defense/policies",
        json={**_policy_body(), "conditions": {"anomaly_score": {"gte": 0.5}}},
        headers=OPERATOR,
    )
    assert invalid.status_code == 422
    events = api.client.get("/api/v1/defense/events", headers=AUDITOR)
    assert events.status_code == 200
    assert events.json()["data"] == []
