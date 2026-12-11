"""Deny-by-default authorization engine: a pure function of ``(request, rules)``.

The engine owns exactly one decision: given externally derived facts about a proposed action and a
set of inert declarative rules, may the action proceed? It reads no clock, no database and no
randomness - ``request.evaluated_at`` carries the instant - so the same inputs always produce the
same :class:`~john_connor.defense.decision.Decision`, which is what makes a decision replayable
during an audit.

Decision procedure
------------------
1. A ``quarantined`` subject is denied **before** any rule is considered. Quarantine is evidence
   about the subject, not a predicate an allow rule may outvote (``AC-30``, ``REQ-35``).
2. Every enabled rule is matched with :func:`john_connor.policy.rules.matches`. Rules referencing a
   field outside the closed request vocabulary never match.
3. No matching rule is a denial: ``DENY`` / ``NO_MATCHING_POLICY`` (``REQ-32``, ``AC-26``).
4. The highest ``priority`` among matching rules wins. If *any* matching rule at that priority has
   effect ``deny``, the decision is ``DENY``: a tie resolves towards refusal, never towards
   permission.
5. Only an unopposed ``allow`` at the winning priority produces ``ALLOW``, and it names the rule
   that granted it.

The anomaly score is a narrowing signal (``REQ-38``): ``allow`` rules may not reference it at all,
and a ``deny`` rule may only use a lower bound, so a higher risk score can add a denial but can
never remove one. Both constraints are enforced when a rule enters the engine (constructor and
``load_from_rows``), not merely documented.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import Protocol, runtime_checkable

from pydantic import ValidationError

from john_connor.core.errors import ValidationFailure
from john_connor.defense.decision import Decision, ReasonCode
from john_connor.policy.rules import PolicyRequest, PolicyRule, RuleEffect
from john_connor.policy.rules import matches as rule_matches
from john_connor.protocol.codes import RejectionCode
from john_connor.trust.states import TrustState

__all__ = ["PolicyEngine", "PolicyRowLike"]

_MAX_EXPLANATION_LENGTH = 512


@runtime_checkable
class PolicyRowLike(Protocol):
    """The structural shape of a persisted ``policies`` row.

    Declared locally instead of importing the storage layer: the defense package must not depend on
    infrastructure, and a dataclass with these attributes (including
    :class:`john_connor.storage.repositories.PolicyRecord`) satisfies the protocol structurally.
    The members are read-only so a narrower attribute type (an enum subclassing ``str``) still
    satisfies the protocol.
    """

    @property
    def id(self) -> str: ...

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> int: ...

    @property
    def priority(self) -> int: ...

    @property
    def effect(self) -> str: ...

    @property
    def match_json(self) -> str: ...

    @property
    def conditions_json(self) -> str: ...

    @property
    def enabled(self) -> bool: ...


def _require_monotone(rule: PolicyRule) -> PolicyRule:
    """Reject a rule whose anomaly dependency could widen authorization.

    Raises:
        ValidationFailure: When an ``allow`` rule references the anomaly score, or a ``deny`` rule
            uses an upper bound (which a higher score could satisfy less often).
    """
    if rule.effect is RuleEffect.ALLOW and rule.references_anomaly():
        raise ValidationFailure(
            "an allow rule must not reference the anomaly score",
            {"rule_id": rule.id},
        )
    if rule.effect is RuleEffect.DENY and not rule.uses_only_lower_anomaly_bound():
        raise ValidationFailure(
            "a deny rule may bound the anomaly score from below only; an upper bound would let a"
            " higher risk score relax the rule",
            {"rule_id": rule.id},
        )
    return rule


def _validated_rules(rules: Iterable[PolicyRule]) -> tuple[PolicyRule, ...]:
    """Return ``rules`` as an immutable tuple, rejecting duplicates and non-monotone bodies."""
    checked: list[PolicyRule] = []
    seen: set[str] = set()
    for rule in rules:
        if not isinstance(rule, PolicyRule):
            raise ValidationFailure(
                "policy rules must be PolicyRule instances",
                {"value_type": type(rule).__name__},
            )
        if rule.id in seen:
            raise ValidationFailure(
                "policy rule ids must be unique within an evaluation",
                {"rule_id": rule.id},
            )
        seen.add(rule.id)
        checked.append(_require_monotone(rule))
    return tuple(checked)


def _truncate(explanation: str) -> str:
    if len(explanation) <= _MAX_EXPLANATION_LENGTH:
        return explanation
    return f"{explanation[: _MAX_EXPLANATION_LENGTH - 3]}..."


class PolicyEngine:
    """Evaluate declarative rules over externally derived request facts.

    Args:
        rules: Rule set to evaluate when :meth:`evaluate` is called without an explicit override.
            The sequence is copied; the engine holds an immutable tuple.

    Raises:
        ValidationFailure: When a rule is malformed, duplicated or not monotone in the anomaly
            score.
    """

    __slots__ = ("_rules",)

    def __init__(self, rules: Iterable[PolicyRule] = ()) -> None:
        self._rules = _validated_rules(rules)

    @property
    def rules(self) -> tuple[PolicyRule, ...]:
        """The immutable rule set bound to this engine."""
        return self._rules

    @classmethod
    def load_from_rows(cls, rows: Iterable[PolicyRowLike]) -> PolicyEngine:
        """Build an engine from persisted ``policies`` rows.

        The stored rule body is data read back from the database, so it is parsed and validated
        again: a row edited outside the repository can make a rule inert or be rejected, but it can
        never smuggle behaviour the declarative schema does not describe.

        Raises:
            ValidationFailure: When a row is not a policy row, its JSON body is malformed, or the
                resulting rule is invalid.
        """
        loaded: list[PolicyRule] = []
        for row in rows:
            if not isinstance(row, PolicyRowLike):
                raise ValidationFailure(
                    "load_from_rows requires policy rows",
                    {"value_type": type(row).__name__},
                )
            identifier = str(row.id)
            try:
                match_body = json.loads(row.match_json)
                conditions_body = json.loads(row.conditions_json)
            except (TypeError, ValueError) as exc:
                raise ValidationFailure(
                    "stored policy rule body is not valid JSON",
                    {"policy_id": identifier},
                ) from exc
            if not isinstance(match_body, dict) or not isinstance(conditions_body, dict):
                raise ValidationFailure(
                    "stored policy rule body must encode JSON objects",
                    {"policy_id": identifier},
                )
            try:
                rule_effect = RuleEffect(str(row.effect))
            except ValueError as exc:
                raise ValidationFailure(
                    "stored policy rule carries an unknown effect",
                    {"policy_id": identifier},
                ) from exc
            try:
                rule = PolicyRule(
                    id=identifier,
                    name=str(row.name),
                    version=int(row.version),
                    priority=int(row.priority),
                    effect=rule_effect,
                    match=match_body,
                    conditions=conditions_body,
                    enabled=bool(row.enabled),
                )
            except ValidationFailure as exc:
                raise ValidationFailure(
                    "stored policy rule body violates the declarative schema",
                    {"policy_id": identifier, "reason": exc.message},
                ) from exc
            except ValidationError as exc:
                raise ValidationFailure(
                    "stored policy rule body violates the declarative schema",
                    {"policy_id": identifier, "error_count": exc.error_count()},
                ) from exc
            loaded.append(_require_monotone(rule))
        return cls(loaded)

    def evaluate(
        self,
        request: PolicyRequest,
        rules: Iterable[PolicyRule] | None = None,
    ) -> Decision:
        """Return the decision for ``request`` under ``rules`` (or the engine's rule set).

        Args:
            request: Externally derived facts about the proposed action.
            rules: Optional rule set overriding the constructor's set, for evaluation of a
                candidate policy before it is persisted.

        Raises:
            ValidationFailure: When ``request`` is not a :class:`PolicyRequest` or ``rules``
                contains an invalid rule.
        """
        if not isinstance(request, PolicyRequest):
            raise ValidationFailure(
                "policy evaluation requires a PolicyRequest",
                {"value_type": type(request).__name__},
            )
        effective = self._rules if rules is None else _validated_rules(rules)
        decided_at = request.evaluated_at
        anomaly = request.anomaly_score

        if request.trust_status is TrustState.QUARANTINED:
            return Decision.deny(
                explanation=_truncate(
                    f"subject '{request.subject_id}' is quarantined"
                    f" ({RejectionCode.TRUST_QUARANTINED.value}): the posture is evidence, so it is"
                    " denied before rule evaluation and no allow rule can override it"
                ),
                reason_code=ReasonCode.TRUST_QUARANTINED,
                decided_at=decided_at,
                score=anomaly,
            )

        matched = tuple(rule for rule in effective if rule_matches(rule, request))
        if not matched:
            return Decision.deny(
                explanation=_truncate(
                    f"deny by default: no enabled policy rule matched action '{request.action}'"
                    f" for subject '{request.subject_id}' ({request.subject_kind.value})"
                ),
                reason_code=ReasonCode.NO_MATCHING_POLICY,
                decided_at=decided_at,
                score=anomaly,
            )

        winning_priority = max(rule.priority for rule in matched)
        contenders = tuple(
            sorted(
                (rule for rule in matched if rule.priority == winning_priority),
                key=lambda rule: rule.id,
            )
        )
        denials = tuple(rule for rule in contenders if rule.effect is RuleEffect.DENY)
        if denials:
            winner = denials[0]
            return Decision.deny(
                explanation=_truncate(self._deny_explanation(winner, contenders, anomaly)),
                reason_code=ReasonCode.POLICY_DENY,
                matched_rule_id=winner.id,
                decided_at=decided_at,
                score=anomaly,
            )

        winner = contenders[0]
        return Decision.allow(
            explanation=_truncate(self._allow_explanation(winner, anomaly)),
            reason_code=ReasonCode.POLICY_ALLOW,
            matched_rule_id=winner.id,
            decided_at=decided_at,
            score=anomaly,
        )

    def dry_run(
        self,
        request: PolicyRequest,
        rules: Iterable[PolicyRule] | None = None,
    ) -> Decision:
        """Evaluate without any side effect; identical to :meth:`evaluate` by construction."""
        return self.evaluate(request, rules)

    @staticmethod
    def _deny_explanation(
        winner: PolicyRule,
        contenders: Sequence[PolicyRule],
        anomaly: float | None,
    ) -> str:
        allows = sum(1 for rule in contenders if rule.effect is RuleEffect.ALLOW)
        if allows:
            tail = f"; deny wins the priority tie against {allows} allow rule(s)"
        else:
            tail = "; deny is final"
        return (
            f"deny rule '{winner.id}' (name '{winner.name}', priority {winner.priority}) matched"
            f"{tail}{_anomaly_note(anomaly)}"
        )

    @staticmethod
    def _allow_explanation(winner: PolicyRule, anomaly: float | None) -> str:
        return (
            f"allow rule '{winner.id}' (name '{winner.name}', priority {winner.priority}) matched"
            f"{_anomaly_note(anomaly)}"
        )

    def __repr__(self) -> str:
        return f"PolicyEngine(rules={len(self._rules)})"


def _anomaly_note(anomaly: float | None) -> str:
    if anomaly is None:
        return "; anomaly score not evaluated"
    return f"; anomaly_score={anomaly:.6f} considered as a narrowing signal only"
