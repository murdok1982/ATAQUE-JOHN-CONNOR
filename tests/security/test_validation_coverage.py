"""Negative-path validation tests for policy, trust and key-management contracts (JC-102)."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from john_connor.core.clock import FixedClock
from john_connor.core.errors import ConfigurationError, NotFoundError, ValidationFailure
from john_connor.policy.engine import PolicyEngine
from john_connor.policy.rules import PolicyRequest, PolicyRule, RuleEffect, matches
from john_connor.provenance.keys import KeyManager, validate_key_name
from john_connor.trust import TrustScorer as LazyTrustScorer
from john_connor.trust.states import (
    TrustReason,
    TrustState,
    can_transition,
    coerce_reason,
    coerce_state,
    normalize_score,
    operator_transition,
    quantize_score,
    state_for_score,
    transition,
)

pytestmark = pytest.mark.security

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
EXPECTED = (ValidationFailure, NotFoundError, ValueError, TypeError)


def _rule(**overrides: Any) -> PolicyRule:
    values: dict[str, Any] = {
        "id": "rule-1",
        "name": "rule-one",
        "version": 1,
        "priority": 1,
        "effect": RuleEffect.ALLOW,
        "match": {},
        "conditions": {},
        "enabled": True,
    }
    values.update(overrides)
    return PolicyRule(**values)


def test_policy_rule_rejects_malformed_declarations() -> None:
    invalid_cases = [
        {"id": ""},
        {"id": "bad id"},
        {"id": "r\n1"},
        {"id": "x" * 100},
        {"name": ""},
        {"name": "UPPER"},
        {"name": "bad\nname"},
        {"version": 0},
        {"priority": 2**40},
        {"effect": "maybe"},
        {"match": {"action": []}},
        {"match": {"action": [1, 2] * 30}},
        {"match": {"action": "x" * 200}},
        {"match": {"action": "bad\nvalue"}},
        {"match": {"action": {"nested": 1}}},
        {"match": {f"f{i}": "x" for i in range(40)}},
        {"conditions": {"anomaly_score": {}}},
        {"conditions": {"anomaly_score": {"gte": True}}},
        {"conditions": {"anomaly_score": {"gte": 2.0}}},
        {"conditions": {"anomaly_score": {"eq": 0.5}}},
        {"conditions": {"anomaly_score": {"gte": 0.5}}},  # allow must not reference anomaly
    ]
    for overrides in invalid_cases:
        with pytest.raises(EXPECTED):
            _rule(**overrides)
    with pytest.raises(EXPECTED):
        _rule(priority=-(2**40))
    # Valid deny rule with a lower anomaly bound and a valid allow rule construct fine.
    deny = _rule(
        id="deny-1",
        name="deny-one",
        effect=RuleEffect.DENY,
        conditions={"anomaly_score": {"gte": 0.5}},
    )
    assert deny.effect is RuleEffect.DENY
    assert matches(deny, _request(anomaly_score=0.9)) is True
    assert matches(deny, _request(anomaly_score=0.1)) is False
    assert matches(deny, _request(anomaly_score=None)) is False
    # Unknown vocabulary fails closed at evaluation time and non-monotone deny rules are rejected
    # by the engine boundary.
    assert matches(_rule(match={"unknown_field": 1}), _request()) is False
    assert matches(_rule(conditions={"unknown": {"gte": 0.5}}), _request()) is False
    with pytest.raises(EXPECTED):
        PolicyEngine(
            [
                _rule(
                    id="deny-lte",
                    name="deny-lte",
                    effect=RuleEffect.DENY,
                    conditions={"anomaly_score": {"lte": 0.5}},
                )
            ]
        )


def _request(**overrides: Any) -> PolicyRequest:
    values: dict[str, Any] = {
        "actor_role": "operator",
        "subject_id": "sender_model",
        "subject_kind": "sender",
        "action": "latent.deliver",
        "evaluated_at": NOW,
    }
    values.update(overrides)
    return PolicyRequest(**values)


def test_policy_request_rejects_hostile_field_values() -> None:
    cases = [
        {"actor_role": "UPPER"},
        {"actor_role": "bad role"},
        {"subject_id": "../etc"},
        {"subject_id": ""},
        {"action": "BAD ACTION"},
        {"context_id": "not a uuid"},
        {"adapter_id": "bad/id"},
        {"subject_kind": "robot"},
        {"trust_status": "unknown"},
        {"anomaly_score": 1.5},
        {"anomaly_score": -0.1},
        {"capabilities": ("bad cap",)},
        {"capabilities": ("latent.deliver", "latent.deliver")},
        {"capabilities": tuple(f"cap{k}" for k in range(40))},
        {"evaluated_at": datetime(2026, 1, 1, tzinfo=UTC).replace(tzinfo=None)},
    ]
    for overrides in cases:
        with pytest.raises(EXPECTED):
            _request(**overrides)
    assert _request().context_id is None


def test_policy_engine_rejects_non_rules_and_bad_rows() -> None:
    with pytest.raises(EXPECTED):
        PolicyEngine([object()])  # type: ignore[list-item]
    with pytest.raises(EXPECTED):
        PolicyEngine([_rule(), _rule()])
    engine = PolicyEngine([_rule()])
    with pytest.raises(ValidationFailure):
        engine.evaluate({"not": "a request"})  # type: ignore[arg-type]

    def _row(**overrides: Any) -> Any:
        values: dict[str, Any] = {
            "id": "a1b2c3d4-0000-7000-8000-000000000001",
            "name": "rule-one",
            "version": 1,
            "priority": 1,
            "effect": "allow",
            "match_json": "{}",
            "conditions_json": "{}",
            "enabled": True,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    assert PolicyEngine.load_from_rows([_row()]).rules[0].effect is RuleEffect.ALLOW
    for bad in (
        _row(match_json="not-json"),
        _row(match_json="[]"),
        _row(effect="maybe"),
        _row(id="bad id"),
        _row(name="UPPER"),
        _row(version=0),
        _row(conditions_json='{"anomaly_score":{"gte":0.5}}'),
    ):
        with pytest.raises(EXPECTED):
            PolicyEngine.load_from_rows([bad])
    with pytest.raises(EXPECTED):
        PolicyEngine.load_from_rows([object()])  # type: ignore[list-item]


def test_trust_state_and_reason_validators() -> None:
    with pytest.raises(EXPECTED):
        normalize_score(True)
    with pytest.raises(EXPECTED):
        normalize_score("0.5")
    with pytest.raises(EXPECTED):
        normalize_score(2.0)
    with pytest.raises(EXPECTED):
        normalize_score(math.nan)
    assert quantize_score(1.5) == 1.0
    assert quantize_score(-1.0) == 0.0
    assert coerce_state(None) is TrustState.PROBATION
    assert coerce_state(TrustState.TRUSTED) is TrustState.TRUSTED
    assert coerce_state("quarantined") is TrustState.QUARANTINED
    for bad in (123, "unknown", ""):
        with pytest.raises(EXPECTED):
            coerce_state(bad)  # type: ignore[arg-type]
    assert coerce_reason(TrustReason.DECAY) is TrustReason.DECAY
    assert coerce_reason("DECAY") is TrustReason.DECAY
    for bad in (123, "not-a-reason"):
        with pytest.raises(EXPECTED):
            coerce_reason(bad)  # type: ignore[arg-type]
    assert state_for_score(0.9) is TrustState.TRUSTED
    assert state_for_score(0.1) is TrustState.PROBATION
    assert can_transition("probation", "trusted") is True
    assert can_transition("quarantined", "trusted") is False
    assert transition("quarantined", TrustReason.DECAY, 0.5) is TrustState.QUARANTINED
    assert operator_transition("quarantined", "trusted", 0.9) is TrustState.TRUSTED
    with pytest.raises(EXPECTED):
        operator_transition("probation", "trusted", 0.1)
    with pytest.raises(EXPECTED):
        operator_transition("probation", "unknown", 0.5)
    with pytest.raises(EXPECTED):
        transition("probation", "unknown", 0.5)


def test_lazy_package_exports_and_key_manager_argument_validation(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import john_connor.defense as defense_pkg
    import john_connor.trust as trust_pkg

    assert LazyTrustScorer is not None
    assert trust_pkg.__getattr__("TrustScorer") is LazyTrustScorer
    assert defense_pkg.DefensePipeline is not None
    for module in (trust_pkg, defense_pkg):
        with pytest.raises(AttributeError):
            module.__getattr__("does_not_exist")

    clock = FixedClock(NOW)
    with pytest.raises(TypeError):
        KeyManager(123, clock)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        KeyManager(tmp_path, object())  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        KeyManager("   ", clock)
    manager = KeyManager(tmp_path / "keys2", clock)
    assert manager.directory.name == "keys2"
    metadata = manager.init("k1")
    assert "private_pem_path" not in metadata.to_dict(include_private_path=False)
    assert metadata.to_dict()["name"] == "k1"
    assert validate_key_name("valid-name_1") == "valid-name_1"
    with pytest.raises(EXPECTED):
        manager.load_public("missing")
