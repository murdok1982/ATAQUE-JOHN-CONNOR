"""Security tests: the authorization boundary denies by default (JC-074 / AC-26 / REQ-38).

These tests attack the policy seam from the outside. Each one starts from a request the platform
could plausibly see - an unknown subject, an action nobody wrote a rule for, an unseen context, a
missing capability, a quarantined sender, a privileged role - and asserts that no path exists to
``ALLOW`` without an explicit, enabled, higher-priority allow rule.

Two invariants are load-bearing:

* **No implicit allow.** An empty table, a disabled deny-all, an unknown trust posture and a
  privileged role all end in ``DENY``.
* **The rule vocabulary is closed.** A rule can only reference the externally derived request
  fields. A rule naming an envelope field (``payload_hash``, ``signature``, ``authorization_scope``)
  never matches, so a payload cannot write itself into the authorization language.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from john_connor.defense.decision import DecisionEffect, ReasonCode
from john_connor.policy.defaults import allow_rule, baseline_rules, deny_all_rule
from john_connor.policy.engine import PolicyEngine
from john_connor.policy.rules import PolicyRequest, matches
from john_connor.trust.states import SubjectKind, TrustState

pytestmark = pytest.mark.security

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)

ROLES = ("auditor", "researcher", "operator", "system")


def make_request(**overrides: Any) -> PolicyRequest:
    base: dict[str, Any] = {
        "actor_role": "researcher",
        "subject_id": "sender-alpha",
        "subject_kind": SubjectKind.SENDER,
        "action": "message.deliver",
        "context_id": "ctx-alpha",
        "adapter_id": None,
        "trust_status": TrustState.PROBATION,
        "anomaly_score": None,
        "capabilities": ("latent.read",),
        "evaluated_at": NOW,
    }
    base.update(overrides)
    return PolicyRequest(**base)


# --------------------------------------------------------------------------------------------------
# Unknown inputs are denied
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy_request",
    [
        pytest.param(make_request(subject_id="sender-never-seen"), id="unknown-subject"),
        pytest.param(make_request(action="latent.exfiltrate"), id="unknown-action"),
        pytest.param(make_request(context_id="ctx-never-seen"), id="unknown-context"),
        pytest.param(make_request(subject_kind=SubjectKind.MODEL), id="unknown-subject-kind"),
        pytest.param(
            make_request(capabilities=("latent.read",), action="latent.submit"),
            id="missing-capability",
        ),
    ],
)
def test_unknown_inputs_are_denied_by_an_empty_policy(policy_request: PolicyRequest) -> None:
    decision = PolicyEngine().evaluate(policy_request)

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.NO_MATCHING_POLICY
    assert decision.matched_rule_id is None
    assert decision.is_allowed is False


@pytest.mark.parametrize("role", ROLES)
def test_no_role_is_implicitly_authorized(role: str) -> None:
    decision = PolicyEngine(baseline_rules()).evaluate(make_request(actor_role=role))

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.POLICY_DENY


def test_a_rule_for_a_known_subject_does_not_admit_an_unknown_subject() -> None:
    rules = (
        allow_rule(
            "allow-sender-alpha-deliver",
            priority=10,
            match={
                "subject_id": "sender-alpha",
                "action": "message.deliver",
                "context_id": "ctx-alpha",
            },
        ),
    )
    engine = PolicyEngine(rules)

    assert engine.evaluate(make_request()).effect is DecisionEffect.ALLOW

    for request in (
        make_request(subject_id="sender-intruder"),
        make_request(action="message.publish"),
        make_request(context_id="ctx-other"),
    ):
        decision = engine.evaluate(request)
        assert decision.effect is DecisionEffect.DENY
        assert decision.reason_code is ReasonCode.NO_MATCHING_POLICY


def test_a_rule_requiring_a_capability_denies_a_request_without_it() -> None:
    rule = allow_rule(
        "allow-latent-submit",
        priority=10,
        match={"capabilities": ["latent.submit"]},
    )
    engine = PolicyEngine((rule,))

    denied = engine.evaluate(make_request(capabilities=("latent.read",)))
    assert denied.effect is DecisionEffect.DENY
    assert denied.reason_code is ReasonCode.NO_MATCHING_POLICY

    allowed = engine.evaluate(make_request(capabilities=("latent.read", "latent.submit")))
    assert allowed.effect is DecisionEffect.ALLOW


def test_disabling_the_baseline_rule_grants_nothing() -> None:
    disabled = deny_all_rule().model_copy(update={"enabled": False})
    engine = PolicyEngine((disabled,))

    decision = engine.evaluate(make_request())

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.NO_MATCHING_POLICY


def test_disabling_an_allow_rule_reverts_to_deny() -> None:
    enabled = allow_rule("allow-deliver", priority=10, match={"action": "message.deliver"})
    disabled = enabled.model_copy(update={"enabled": False})

    assert PolicyEngine((enabled,)).evaluate(make_request()).effect is DecisionEffect.ALLOW
    assert (
        PolicyEngine((disabled,)).evaluate(make_request()).reason_code
        is ReasonCode.NO_MATCHING_POLICY
    )


# --------------------------------------------------------------------------------------------------
# Quarantine and payload-derived signals cannot widen authorization
# --------------------------------------------------------------------------------------------------


def test_a_quarantined_subject_is_denied_even_with_an_allow_all_rule() -> None:
    engine = PolicyEngine((allow_rule("allow-everything", priority=100, match={}),))

    decision = engine.evaluate(make_request(trust_status=TrustState.QUARANTINED))

    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.TRUST_QUARANTINED
    assert "SUBJECT_QUARANTINED" in decision.explanation


def test_a_forged_trust_posture_is_rejected_at_the_schema() -> None:
    with pytest.raises(ValidationError):
        make_request(trust_status="trusted-by-self-declaration")
    with pytest.raises(ValidationError):
        make_request(anomaly_score=1.5)


def test_low_anomaly_cannot_widen_a_deny() -> None:
    engine = PolicyEngine(baseline_rules())

    for score in (0.0, 0.01, 0.2):
        decision = engine.evaluate(make_request(anomaly_score=score))
        assert decision.effect is DecisionEffect.DENY
        assert decision.reason_code is ReasonCode.POLICY_DENY


@pytest.mark.parametrize(
    "envelope_field",
    [
        "payload_hash",
        "signature",
        "authorization_scope",
        "provenance_chain",
        "latent_stats",
        "canonical_digest",
    ],
)
def test_envelope_fields_are_outside_the_policy_vocabulary(envelope_field: str) -> None:
    rule = allow_rule(
        f"allow-{envelope_field.replace('_', '-')}",
        priority=100,
        match={envelope_field: "*"},
    )
    request = make_request()

    assert matches(rule, request) is False
    decision = PolicyEngine((rule, *baseline_rules())).evaluate(request)
    assert decision.effect is DecisionEffect.DENY
    assert decision.matched_rule_id != rule.id


def test_payload_statistics_cannot_stand_in_for_evidence() -> None:
    rule = allow_rule(
        "allow-latent-stats",
        priority=100,
        match={"latent_mean": 0.0, "latent_norm": 1.0},
    )

    assert matches(rule, make_request()) is False
    assert PolicyEngine((rule,)).evaluate(make_request()).effect is DecisionEffect.DENY
