"""Contract tests for the policy seam (``ARCHITECTURE.md §2.3``, ``§3``).

These are the executable invariants of the authorization boundary, independent of any particular
rule set:

* an empty rule set denies with ``NO_MATCHING_POLICY``;
* the highest priority wins and an equal-priority tie resolves to ``DENY``;
* disabled rules are inert;
* a decision is a pure function of ``(request, rules)`` - no clock read, no I/O, no randomness - so
  replaying the same inputs reproduces the same decision;
* a decision names the rule that produced it, and that rule really matches;
* rule and request value objects are deeply immutable and serialise to stable JSON;
* a persisted ``policies`` row satisfies the engine's structural row protocol without the defense
  package importing the storage layer.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from john_connor.core.clock import FixedClock
from john_connor.defense.decision import DecisionEffect, ReasonCode
from john_connor.policy.defaults import allow_rule, baseline_rules, deny_all_rule, deny_rule
from john_connor.policy.engine import PolicyEngine, PolicyRowLike
from john_connor.policy.rules import PolicyRequest, PolicyRule, RuleEffect, matches
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories
from john_connor.trust.states import SubjectKind, TrustState

pytestmark = pytest.mark.contract

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)


def make_request(**overrides: Any) -> PolicyRequest:
    base: dict[str, Any] = {
        "actor_role": "researcher",
        "subject_id": "sender-alpha",
        "subject_kind": SubjectKind.SENDER,
        "action": "latent.capture",
        "context_id": "ctx-alpha",
        "trust_status": TrustState.PROBATION,
        "anomaly_score": None,
        "capabilities": ("latent.read",),
        "evaluated_at": NOW,
    }
    base.update(overrides)
    return PolicyRequest(**base)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(NOW)


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    instance = Database(tmp_path / "jc.db")
    MigrationRunner(instance).migrate()
    try:
        yield instance
    finally:
        instance.dispose()


@pytest.fixture
def repos(database: Database, clock: FixedClock) -> Repositories:
    return Repositories(database, clock=clock)


# --------------------------------------------------------------------------------------------------
# Decision invariants
# --------------------------------------------------------------------------------------------------


def test_empty_rule_set_denies_with_no_matching_policy() -> None:
    decision = PolicyEngine().evaluate(make_request())

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.NO_MATCHING_POLICY
    assert decision.matched_rule_id is None
    assert decision.is_allowed is False


def test_highest_priority_wins_and_ties_resolve_to_deny() -> None:
    request = make_request()
    winner = allow_rule("allow-high", priority=50, match={"action": "latent.capture"})
    loser = deny_rule("deny-low", priority=10, match={"action": "latent.capture"})

    assert PolicyEngine((loser, winner)).evaluate(request).effect is DecisionEffect.ALLOW

    tied_allow = allow_rule("allow-tied", priority=50, match={"action": "latent.capture"})
    tied = PolicyEngine((winner, tied_allow, loser)).evaluate(request)
    assert tied.effect is DecisionEffect.ALLOW

    tied_deny = deny_rule("deny-tied", priority=50, match={"action": "latent.capture"})
    denied = PolicyEngine((winner, tied_deny, loser)).evaluate(request)
    assert denied.effect is DecisionEffect.DENY
    assert denied.matched_rule_id == "deny-tied"


def test_disabled_rules_are_inert() -> None:
    request = make_request()
    engine = PolicyEngine(
        (
            allow_rule("allow-disabled", priority=10, match={}, enabled=False),
            deny_rule("deny-disabled", priority=20, match={}, enabled=False),
        )
    )

    decision = engine.evaluate(request)

    assert decision.reason_code is ReasonCode.NO_MATCHING_POLICY


def test_decision_is_a_pure_function_of_request_and_rules() -> None:
    request = make_request()
    rules = (
        deny_all_rule(),
        allow_rule("allow-capture", priority=5, match={"action": "latent.capture"}),
    )
    engine = PolicyEngine(rules)

    first = engine.evaluate(request)
    second = engine.evaluate(request, list(rules))

    assert first == second
    assert engine.rules == rules


def test_decision_ignores_the_wall_clock() -> None:
    request = make_request()
    later = make_request(evaluated_at=NOW + timedelta(hours=6))
    engine = PolicyEngine(baseline_rules())

    first = engine.evaluate(request)
    second = engine.evaluate(later)

    assert first.effect is second.effect
    assert first.reason_code is second.reason_code
    assert first.matched_rule_id == second.matched_rule_id
    assert first.decided_at == NOW
    assert second.decided_at == NOW + timedelta(hours=6)


@pytest.mark.parametrize("effect", ["allow", "deny"])
def test_matched_rule_id_identifies_a_matching_rule(effect: str) -> None:
    request = make_request()
    rule = PolicyRule(
        id=f"{effect}-contract",
        name=f"{effect}_contract",
        priority=10,
        effect=RuleEffect(effect),
        match={"action": "latent.capture"},
    )
    decision = PolicyEngine((rule,)).evaluate(request)

    assert decision.matched_rule_id == rule.id
    assert matches(rule, request) is True


def test_engine_snapshots_the_rule_sequence() -> None:
    rule = allow_rule("allow-capture", priority=10, match={})
    rules = [rule]
    engine = PolicyEngine(rules)

    rules.append(deny_rule("deny-late", priority=100, match={}))

    assert engine.rules == (rule,)
    assert engine.evaluate(make_request()).effect is DecisionEffect.ALLOW


def test_conflicting_allow_and_deny_at_the_same_priority_never_allows() -> None:
    request = make_request()
    rules = (
        allow_rule("allow-a", priority=7, match={"subject_id": "sender-alpha"}),
        allow_rule("allow-b", priority=7, match={"subject_id": "sender-alpha"}),
        deny_rule("deny-c", priority=7, match={"subject_id": "sender-alpha"}),
    )

    decision = PolicyEngine(rules).evaluate(request)

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.POLICY_DENY


# --------------------------------------------------------------------------------------------------
# Value-object contracts
# --------------------------------------------------------------------------------------------------


def test_policy_rule_is_deeply_immutable() -> None:
    rule = PolicyRule(
        id="allow-capture",
        name="allow_capture",
        priority=10,
        effect=RuleEffect.ALLOW,
        match={"action": ["latent.capture", "latent.project"]},
        conditions={},
    )

    with pytest.raises(ValidationError):
        rule.priority = 20  # type: ignore[misc]
    with pytest.raises(TypeError):
        rule.match["action"] = "x"  # type: ignore[index]
    with pytest.raises(AttributeError):
        rule.match["action"].append("latent.decode")  # type: ignore[union-attr,attr-defined]


def test_policy_request_is_deeply_immutable() -> None:
    request = make_request()

    with pytest.raises(ValidationError):
        request.action = "latent.project"  # type: ignore[misc]
    assert isinstance(request.capabilities, tuple)


def test_policy_rule_serialises_to_stable_json() -> None:
    rule = PolicyRule(
        id="deny-anomalous",
        name="deny_anomalous",
        version=3,
        priority=25,
        effect=RuleEffect.DENY,
        match={"trust_status": ["quarantined", "probation"], "context_id": "*"},
        conditions={"anomaly_score": {"gte": 0.5}},
    )

    document = rule.model_dump(mode="json")
    assert document["effect"] == "deny"
    assert document["match"] == {
        "trust_status": ["quarantined", "probation"],
        "context_id": "*",
    }
    assert document["conditions"] == {"anomaly_score": {"gte": 0.5}}

    payload = json.loads(rule.model_dump_json())
    assert payload == document
    assert PolicyRule.model_validate(document) == rule


def test_policy_request_serialises_to_stable_json() -> None:
    request = make_request(trust_status=TrustState.QUARANTINED, anomaly_score=0.25)

    document = request.model_dump(mode="json")

    assert document["subject_kind"] == "sender"
    assert document["trust_status"] == "quarantined"
    assert document["anomaly_score"] == 0.25
    assert document["capabilities"] == ["latent.read"]
    assert document["evaluated_at"].startswith("2026-12-11T12:00:00")
    assert PolicyRequest.model_validate(document) == request


def test_decision_serialises_to_stable_json() -> None:
    decision = PolicyEngine(baseline_rules()).evaluate(make_request())

    document = decision.model_dump(mode="json")

    assert document["effect"] == "DENY"
    assert document["reason_code"] == "POLICY_DENY"
    assert document["matched_rule_id"] == "baseline-deny-all"
    assert json.loads(decision.model_dump_json()) == document


def test_models_forbid_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        PolicyRule(
            id="allow-extra",
            name="allow_extra",
            priority=1,
            effect=RuleEffect.ALLOW,
            match={},
            unexpected=True,  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        make_request(unexpected_field="x")


# --------------------------------------------------------------------------------------------------
# Structural seam
# --------------------------------------------------------------------------------------------------


def test_persisted_policy_row_satisfies_the_engine_protocol(repos: Repositories) -> None:
    record = repos.policies.create(
        name="allow-capture",
        version=1,
        priority=10,
        effect="allow",
        match={"action": "latent.capture"},
    )

    assert isinstance(record, PolicyRowLike)
    engine = PolicyEngine.load_from_rows([record])
    assert engine.rules[0].id == record.id
    assert matches(engine.rules[0], make_request()) is True
