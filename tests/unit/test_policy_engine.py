"""Unit tests for the deny-by-default policy engine (JC-074 / AC-26 / REQ-32 / REQ-38).

The engine is the authorization boundary, so the suite pins its failure modes first: no rules is a
denial, unknown vocabulary is a denial, a tie is a denial, a disabled rule is inert, and the
anomaly score may only add refusals. Only then does it check that an explicit allow rule flips the
outcome - without a code change - and that the decision names the rule that produced it.

Every rule body is data. The tests therefore also prove that a string that *looks* like an
expression is compared literally, that nested structures are refused at construction, and that a
malformed persisted body is rejected when rows are loaded back into the engine.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from john_connor.core.clock import FixedClock
from john_connor.core.errors import ValidationFailure
from john_connor.defense.decision import DecisionEffect, ReasonCode
from john_connor.policy.defaults import (
    DENY_ALL_RULE_ID,
    allow_rule,
    baseline_rules,
    deny_all_rule,
    deny_rule,
)
from john_connor.policy.engine import PolicyEngine
from john_connor.policy.rules import PolicyRequest, PolicyRule, RuleEffect, matches
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories
from john_connor.trust.states import SubjectKind, TrustState

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)


def make_request(**overrides: Any) -> PolicyRequest:
    """Build a valid probation request; overrides replace individual evidence fields."""
    base: dict[str, Any] = {
        "actor_role": "researcher",
        "subject_id": "sender-alpha",
        "subject_kind": SubjectKind.SENDER,
        "action": "latent.capture",
        "context_id": "ctx-alpha",
        "adapter_id": None,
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
# Deny by default
# --------------------------------------------------------------------------------------------------


def test_deny_by_default_and_rule_flip() -> None:
    """AC-26: an empty rule set denies; one explicit allow at priority > 0 flips the decision."""
    request = make_request()

    empty = PolicyEngine().evaluate(request)
    assert empty.effect is DecisionEffect.DENY
    assert empty.reason_code is ReasonCode.NO_MATCHING_POLICY
    assert empty.matched_rule_id is None

    baseline = PolicyEngine(baseline_rules()).evaluate(request)
    assert baseline.effect is DecisionEffect.DENY
    assert baseline.reason_code is ReasonCode.POLICY_DENY
    assert baseline.matched_rule_id == DENY_ALL_RULE_ID

    engine = PolicyEngine(
        (
            *baseline_rules(),
            allow_rule("allow-researcher-capture", priority=10, match={"actor_role": "researcher"}),
        )
    )
    flipped = engine.evaluate(request)
    assert flipped.effect is DecisionEffect.ALLOW
    assert flipped.reason_code is ReasonCode.POLICY_ALLOW
    assert flipped.matched_rule_id == "allow-researcher-capture"
    assert "allow-researcher-capture" in flipped.explanation


def test_baseline_contains_no_allow_rule() -> None:
    rules = baseline_rules()

    assert len(rules) == 1
    assert rules[0].effect is RuleEffect.DENY
    assert rules[0].match == {}
    assert rules[0].priority == 0
    assert all(rule.effect is not RuleEffect.ALLOW for rule in rules)


def test_highest_priority_wins() -> None:
    request = make_request()
    rules = (
        deny_all_rule(),
        deny_rule("deny-researcher-capture", priority=10, match={"actor_role": "researcher"}),
        allow_rule("allow-high", priority=20, match={"action": "latent.capture"}),
    )

    decision = PolicyEngine(rules).evaluate(request)

    assert decision.effect is DecisionEffect.ALLOW
    assert decision.matched_rule_id == "allow-high"


def test_tie_resolves_to_deny() -> None:
    request = make_request()
    rules = (
        allow_rule("allow-tie", priority=10, match={"actor_role": "researcher"}),
        deny_rule("deny-tie", priority=10, match={"subject_id": "sender-alpha"}),
    )

    decision = PolicyEngine(rules).evaluate(request)

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.POLICY_DENY
    assert decision.matched_rule_id == "deny-tie"
    assert "tie" in decision.explanation


def test_rule_order_does_not_change_the_winner() -> None:
    request = make_request()
    deny = deny_rule("deny-tie", priority=10, match={"subject_id": "sender-alpha"})
    allow = allow_rule("allow-tie", priority=10, match={"actor_role": "researcher"})

    forward = PolicyEngine((deny, allow)).evaluate(request)
    reverse = PolicyEngine((allow, deny)).evaluate(request)

    assert forward == reverse


def test_disabled_rules_are_inert() -> None:
    request = make_request()
    rules = (
        allow_rule("allow-disabled", priority=100, match={}, enabled=False),
        deny_rule("deny-disabled", priority=100, match={}, enabled=False),
    )

    decision = PolicyEngine(rules).evaluate(request)

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.NO_MATCHING_POLICY
    assert decision.matched_rule_id is None


def test_duplicate_rule_ids_are_rejected() -> None:
    rule = allow_rule("allow-dup", priority=1, match={})
    with pytest.raises(ValidationFailure):
        PolicyEngine((rule, rule))


def test_evaluate_requires_a_request_model() -> None:
    with pytest.raises(ValidationFailure):
        PolicyEngine().evaluate({"action": "latent.capture"})  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------
# Declarative matching
# --------------------------------------------------------------------------------------------------


def test_equality_and_membership_match() -> None:
    request = make_request(actor_role="operator", subject_kind=SubjectKind.SENDER)
    rule = allow_rule(
        "allow-operators",
        priority=10,
        match={
            "actor_role": ["operator", "system"],
            "subject_kind": "sender",
            "trust_status": "probation",
        },
    )

    assert matches(rule, request) is True
    assert PolicyEngine((rule,)).evaluate(request).effect is DecisionEffect.ALLOW


def test_wildcard_ignores_the_field() -> None:
    request = make_request(context_id=None, adapter_id=None)
    rule = allow_rule("allow-any-context", priority=10, match={"context_id": "*"})

    assert matches(rule, request) is True


def test_unknown_match_field_fails_closed() -> None:
    request = make_request()
    rule = allow_rule("allow-provenance", priority=10, match={"provenance_status": "VERIFIED"})

    assert matches(rule, request) is False
    decision = PolicyEngine((rule,)).evaluate(request)
    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.NO_MATCHING_POLICY


def test_unknown_condition_key_fails_closed() -> None:
    request = make_request()
    rule = deny_rule("deny-inert-condition", priority=10, conditions={"max_uses": 3})

    assert matches(rule, request) is False


def test_capability_requirement_denies_when_missing() -> None:
    rule = allow_rule(
        "allow-latent-submit",
        priority=10,
        match={"capabilities": ["latent.read", "latent.submit"]},
    )
    without = make_request(capabilities=("latent.read",))
    with_it = make_request(capabilities=("latent.read", "latent.submit"))

    assert matches(rule, without) is False
    assert PolicyEngine((rule,)).evaluate(without).effect is DecisionEffect.DENY
    assert PolicyEngine((rule,)).evaluate(with_it).effect is DecisionEffect.ALLOW


def test_nested_match_value_is_rejected() -> None:
    with pytest.raises(ValidationFailure):
        PolicyRule(
            id="allow-nested",
            name="allow_nested",
            priority=10,
            effect=RuleEffect.ALLOW,
            match={"action": {"nested": 1}},
        )


def test_match_value_types_are_bounded() -> None:
    with pytest.raises(ValidationFailure):
        PolicyRule(
            id="allow-bytes",
            name="allow_bytes",
            priority=10,
            effect=RuleEffect.ALLOW,
            match={"action": b"bytes"},
        )
    with pytest.raises(ValidationFailure):
        PolicyRule(
            id="allow-empty-list",
            name="allow_empty_list",
            priority=10,
            effect=RuleEffect.ALLOW,
            match={"action": []},
        )
    with pytest.raises(ValidationFailure):
        PolicyRule(
            id="allow-bad-key",
            name="allow_bad_key",
            priority=10,
            effect=RuleEffect.ALLOW,
            match={"Bad Key": "x"},
        )


# --------------------------------------------------------------------------------------------------
# Anomaly monotonicity (REQ-38)
# --------------------------------------------------------------------------------------------------


def test_anomaly_score_cannot_widen_a_deny() -> None:
    rules = baseline_rules()
    engine = PolicyEngine(rules)

    for score in (0.0, 0.25, 0.9, 1.0):
        decision = engine.evaluate(make_request(anomaly_score=score))
        assert decision.effect is DecisionEffect.DENY
        assert decision.reason_code is ReasonCode.POLICY_DENY
        assert decision.score == score


def test_anomaly_deny_narrows_an_allow() -> None:
    allow = allow_rule("allow-capture", priority=10, match={"action": "latent.capture"})
    narrow = deny_rule(
        "deny-anomalous",
        priority=20,
        match={"action": "latent.capture"},
        conditions={"anomaly_score": {"gte": 0.5}},
    )
    engine = PolicyEngine((deny_all_rule(), allow, narrow))

    assert engine.evaluate(make_request(anomaly_score=None)).effect is DecisionEffect.ALLOW
    assert engine.evaluate(make_request(anomaly_score=0.49)).effect is DecisionEffect.ALLOW

    denied = engine.evaluate(make_request(anomaly_score=0.5))
    assert denied.effect is DecisionEffect.DENY
    assert denied.reason_code is ReasonCode.POLICY_DENY
    assert denied.matched_rule_id == "deny-anomalous"
    assert denied.score == 0.5


def test_allow_rule_may_not_reference_the_anomaly_score() -> None:
    with pytest.raises(ValidationFailure):
        allow_rule("allow-anomaly", priority=10, conditions={"anomaly_score": {"gte": 0.1}})
    with pytest.raises(ValidationFailure):
        allow_rule("allow-anomaly-equality", priority=10, match={"anomaly_score": 0.1})


def test_engine_rejects_an_upper_anomaly_bound_on_a_deny() -> None:
    rule = deny_rule("deny-low-anomaly", priority=10, conditions={"anomaly_score": {"lte": 0.1}})
    assert matches(rule, make_request(anomaly_score=0.05)) is True

    with pytest.raises(ValidationFailure):
        PolicyEngine((rule,))


def test_anomaly_condition_requires_a_measured_score() -> None:
    rule = deny_rule("deny-anomalous", priority=10, conditions={"anomaly_score": {"gte": 0.5}})

    assert matches(rule, make_request(anomaly_score=None)) is False


# --------------------------------------------------------------------------------------------------
# Trust posture and decisions
# --------------------------------------------------------------------------------------------------


def test_quarantined_subject_is_denied_before_rules() -> None:
    request = make_request(trust_status=TrustState.QUARANTINED)
    engine = PolicyEngine((allow_rule("allow-everything", priority=100, match={}),))

    decision = engine.evaluate(request)

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.TRUST_QUARANTINED
    assert decision.matched_rule_id is None
    assert "SUBJECT_QUARANTINED" in decision.explanation


def test_explanation_reports_rule_and_anomaly_context() -> None:
    request = make_request(anomaly_score=0.1)
    rule = allow_rule("allow-capture", priority=10, match={"action": "latent.capture"})

    decision = PolicyEngine((rule,)).evaluate(request)

    assert "allow rule 'allow-capture'" in decision.explanation
    assert "priority 10" in decision.explanation
    assert "anomaly_score=0.100000" in decision.explanation
    assert decision.score == 0.1


def test_dry_run_matches_evaluate() -> None:
    request = make_request()
    engine = PolicyEngine((deny_all_rule(),))

    assert engine.dry_run(request) == engine.evaluate(request)


def test_evaluation_is_deterministic() -> None:
    request = make_request()
    engine = PolicyEngine(
        (
            deny_all_rule(),
            allow_rule("allow-capture", priority=5, match={"action": "latent.capture"}),
        )
    )

    first = engine.evaluate(request)
    for _attempt in range(5):
        assert engine.evaluate(request) == first


def test_engine_rules_are_immutable() -> None:
    rule = allow_rule("allow-capture", priority=5, match={})
    engine = PolicyEngine([rule])

    assert isinstance(engine.rules, tuple)
    assert engine.rules == (rule,)


# --------------------------------------------------------------------------------------------------
# Persisted rule bodies
# --------------------------------------------------------------------------------------------------


def test_load_from_rows_builds_an_equivalent_engine(repos: Repositories) -> None:
    repos.policies.create(
        name="allow-capture",
        version=1,
        priority=10,
        effect="allow",
        match={"action": "latent.capture"},
    )
    repos.policies.create(
        name="deny-quarantined",
        version=1,
        priority=20,
        effect="deny",
        match={"trust_status": "quarantined"},
    )

    engine = PolicyEngine.load_from_rows(repos.policies.list_enabled())
    decision = engine.evaluate(make_request())

    assert decision.effect is DecisionEffect.ALLOW
    allow_names = {rule.id for rule in engine.rules if rule.name == "allow-capture"}
    assert decision.matched_rule_id in allow_names
    assert len(engine.rules) == 2


def test_load_from_rows_keeps_disabled_rows_inert(repos: Repositories) -> None:
    record = repos.policies.create(
        name="allow-capture",
        version=1,
        priority=10,
        effect="allow",
        match={"action": "latent.capture"},
    )
    repos.policies.set_enabled(record.id, False)

    engine = PolicyEngine.load_from_rows(repos.policies.list_enabled())

    assert engine.rules == ()
    assert engine.evaluate(make_request()).reason_code is ReasonCode.NO_MATCHING_POLICY


def test_load_from_rows_rejects_a_malformed_body(repos: Repositories) -> None:
    repos.policies.create(
        name="allow-nested",
        version=1,
        priority=10,
        effect="allow",
        match={"action": {"nested": 1}},
    )

    with pytest.raises(ValidationFailure):
        PolicyEngine.load_from_rows(repos.policies.list_enabled())


def test_load_from_rows_rejects_an_anomaly_allow_rule(repos: Repositories) -> None:
    repos.policies.create(
        name="allow-anomaly",
        version=1,
        priority=10,
        effect="allow",
        match={"action": "latent.capture"},
        conditions={"anomaly_score": {"gte": 0.1}},
    )

    with pytest.raises(ValidationFailure):
        PolicyEngine.load_from_rows(repos.policies.list_enabled())


def test_load_from_rows_rejects_non_rows() -> None:
    with pytest.raises(ValidationFailure):
        PolicyEngine.load_from_rows([object()])  # type: ignore[list-item]


# --------------------------------------------------------------------------------------------------
# Inert rule bodies
# --------------------------------------------------------------------------------------------------


def test_expression_looking_strings_are_compared_as_data(tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('pwned')"
    rule = allow_rule("allow-literal", priority=10, match={"subject_id": payload})

    assert matches(rule, make_request()) is False
    assert PolicyEngine((rule,)).evaluate(make_request()).effect is DecisionEffect.DENY
    assert marker.exists() is False


def test_condition_strings_are_not_evaluated(tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('pwned')"
    rule = deny_rule("deny-inert", priority=10, conditions={"eval": payload})

    assert matches(rule, make_request(anomaly_score=0.9)) is False
    assert marker.exists() is False
