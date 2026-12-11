"""Baseline policy set: explicit deny, no implicit allow.

The platform ships exactly one default rule - a deny-all - so that "the policy table is empty" and
"the policy table denies everything" produce the same outcome for an operator: nothing is
authorized until someone writes an ``allow`` rule at a higher priority. There is no built-in allow
of any kind, not even for ``system``.

The helpers below exist so tests and fixtures can build explicit allow/deny rules without
duplicating the field vocabulary, and so the baseline rule set has exactly one definition.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from john_connor.policy.rules import MatchScalar, PolicyRule, RuleEffect

__all__ = [
    "BASELINE_PRIORITY",
    "DENY_ALL_RULE_ID",
    "DENY_ALL_RULE_NAME",
    "allow_rule",
    "baseline_rules",
    "deny_all_rule",
    "deny_rule",
]

#: Identifier of the shipped deny-all rule.
DENY_ALL_RULE_ID: Final[str] = "baseline-deny-all"

#: Name of the shipped deny-all rule (``policies.name`` grammar).
DENY_ALL_RULE_NAME: Final[str] = "baseline_deny_all"

#: Priority of the deny-all rule: the lowest useful value, so any explicit rule outranks it.
BASELINE_PRIORITY: Final[int] = 0


def deny_all_rule() -> PolicyRule:
    """Return the baseline deny-all rule.

    An empty ``match`` matches every request; the rule therefore turns "no rule matched" into an
    explicit, attributed denial while keeping the deny-by-default outcome identical.
    """
    return PolicyRule(
        id=DENY_ALL_RULE_ID,
        name=DENY_ALL_RULE_NAME,
        version=1,
        priority=BASELINE_PRIORITY,
        effect=RuleEffect.DENY,
        match={},
        conditions={},
        enabled=True,
    )


def baseline_rules() -> tuple[PolicyRule, ...]:
    """Return the shipped baseline rule set: one deny-all rule, no allow rule."""
    return (deny_all_rule(),)


def allow_rule(
    rule_id: str,
    *,
    priority: int,
    match: Mapping[str, MatchScalar | tuple[MatchScalar, ...]] | None = None,
    conditions: Mapping[str, Any] | None = None,
    name: str | None = None,
    version: int = 1,
    enabled: bool = True,
) -> PolicyRule:
    """Build an explicit ``allow`` rule.

    The anomaly score is rejected by :class:`~john_connor.policy.rules.PolicyRule` for ``allow``
    rules: a payload-derived signal may narrow a decision but can never widen one (``REQ-38``).

    Args:
        rule_id: Stable rule identifier.
        priority: Priority; must be above :data:`BASELINE_PRIORITY` to outrank the deny-all.
        match: Declarative field predicates (empty means "any request").
        conditions: Declarative numeric bounds (empty means unconditional).
        name: Database handle; defaults to a slug derived from ``rule_id``.
        version: Rule revision.
        enabled: Whether the engine may consider the rule.

    Raises:
        ValidationFailure: When the rule body violates the declarative schema.
    """
    return PolicyRule(
        id=rule_id,
        name=name if name is not None else _slug_for(rule_id),
        version=version,
        priority=priority,
        effect=RuleEffect.ALLOW,
        match={} if match is None else dict(match),
        conditions={} if conditions is None else dict(conditions),
        enabled=enabled,
    )


def deny_rule(
    rule_id: str,
    *,
    priority: int,
    match: Mapping[str, MatchScalar | tuple[MatchScalar, ...]] | None = None,
    conditions: Mapping[str, Any] | None = None,
    name: str | None = None,
    version: int = 1,
    enabled: bool = True,
) -> PolicyRule:
    """Build an explicit ``deny`` rule (narrowing rule).

    Args:
        rule_id: Stable rule identifier.
        priority: Priority; equal priorities already resolve to ``DENY``.
        match: Declarative field predicates (empty means "any request").
        conditions: Declarative numeric bounds (empty means unconditional).
        name: Database handle; defaults to a slug derived from ``rule_id``.
        version: Rule revision.
        enabled: Whether the engine may consider the rule.

    Raises:
        ValidationFailure: When the rule body violates the declarative schema.
    """
    return PolicyRule(
        id=rule_id,
        name=name if name is not None else _slug_for(rule_id),
        version=version,
        priority=priority,
        effect=RuleEffect.DENY,
        match={} if match is None else dict(match),
        conditions={} if conditions is None else dict(conditions),
        enabled=enabled,
    )


def _slug_for(rule_id: str) -> str:
    """Derive a valid ``policies.name`` handle from a rule id.

    Raises:
        ValidationFailure: When the id cannot produce a legal name (delegated to ``PolicyRule``).
    """
    slug = rule_id.lower().replace(":", ".").replace("/", ".").replace("_", "-")
    return slug[:64]
