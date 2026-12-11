"""Declarative policy rules and the pure predicate that matches them against a request.

A rule is **inert data**. ``match`` is a small equality/membership language over named request
fields, and ``conditions`` carries the numeric bounds (today only the anomaly score). Nothing here
is ever ``eval``-ed, ``exec``-ed, compiled or imported: an attacker who can insert a row into
``policies`` can change *which* rules exist, but cannot put code into the process. A string that
looks like an expression is just a string, and a field name that is not part of the closed request
vocabulary makes the rule **not match** instead of raising - the predicate fails closed.

Matching semantics
------------------
* ``match[field] == "*"`` - wildcard, the field is irrelevant to this rule.
* ``match[field] == value`` - equality after normalising enums to their wire strings.
* ``match[field] == [a, b]`` - the request value is one of the listed values.
* ``match["capabilities"] == [c1, c2]`` - the request must hold *every* listed capability.
* a field that is not part of :data:`REQUEST_FIELDS` makes the rule not match.
* ``conditions["anomaly_score"] = {"gte": x}`` / ``{"lte": x}`` - inclusive bounds. A rule with an
  anomaly condition only matches when a score was actually supplied: an unmeasured signal cannot
  satisfy a constraint.
* any other condition key makes the rule not match (fail closed).

Monotonicity (``REQ-38``)
-------------------------
The anomaly score is payload-derived, so it may only *narrow* authorization. The model therefore
forbids an ``allow`` rule from referencing the anomaly score at all, and the engine additionally
requires a ``deny`` rule to use only a lower bound (``gte``): a ``lte`` deny would let a *higher*
risk score relax a rule, which is the one direction the invariant forbids. :func:`matches` itself
implements both bounds; the restriction lives at the authorization boundary, not in the predicate.

Immutability
------------
``PolicyRule`` and ``PolicyRequest`` are frozen Pydantic models. Their containers are additionally
deep-frozen (mappings become read-only proxies, sequences become tuples) so ``model_copy`` is not
needed to obtain an immutable value, and serialisation returns plain JSON-compatible data.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from john_connor.core.errors import ValidationFailure
from john_connor.models.entities import require_utc_datetime
from john_connor.trust.states import SubjectKind, TrustState

__all__ = [
    "ANOMALY_CONDITION",
    "REQUEST_FIELDS",
    "MatchScalar",
    "PolicyRequest",
    "PolicyRule",
    "RuleEffect",
    "matches",
]

#: Scalar a declarative predicate may compare against.
MatchScalar = bool | int | float | str

#: Condition name carrying the anomaly bounds.
ANOMALY_CONDITION: Final[str] = "anomaly_score"

#: Inclusive operators accepted inside a condition body.
ANOMALY_OPERATORS: Final[frozenset[str]] = frozenset({"gte", "lte"})

#: The closed vocabulary of request fields a rule may reference.
REQUEST_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "actor_role",
        "subject_id",
        "subject_kind",
        "action",
        "context_id",
        "adapter_id",
        "trust_status",
        "anomaly_score",
        "capabilities",
    }
)

_WILDCARD: Final[str] = "*"
_MAX_MATCH_ENTRIES: Final[int] = 32
_MAX_LIST_LENGTH: Final[int] = 32
_MAX_SCALAR_LENGTH: Final[int] = 128
_MAX_CAPABILITIES: Final[int] = 32
_MAX_RULE_ID_LENGTH: Final[int] = 64

_RULE_ID: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
_RULE_NAME: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_FIELD_NAME: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_]{0,47}")
_ROLE: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_]{0,31}")
_ACTION: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_.:-]{0,63}")
_SUBJECT_ID: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,63}")
_CAPABILITY: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_.:-]{0,63}")
_PRINTABLE_MIN_CODE_POINT: Final[int] = 32


class RuleEffect(StrEnum):
    """What a matching rule proposes (``policies.effect``)."""

    ALLOW = "allow"
    DENY = "deny"


def _freeze(value: Any) -> Any:
    """Return a deeply immutable view of a JSON-compatible value."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    """Return a plain, JSON-serialisable copy of a frozen value."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def _require_text(value: object, *, field: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or not value:
        raise ValidationFailure(
            f"{field} must be a non-empty string",
            {"field": field, "value_type": type(value).__name__},
        )
    if pattern.fullmatch(value) is None:
        raise ValidationFailure(
            f"{field} does not match the required format",
            {"field": field, "length": len(value)},
        )
    if any(ord(character) < _PRINTABLE_MIN_CODE_POINT for character in value):
        raise ValidationFailure(
            f"{field} must not contain control characters",
            {"field": field},
        )
    return value


def _require_scalar(value: object, *, field: str) -> MatchScalar:
    if isinstance(value, (bool, str)):
        if isinstance(value, str) and len(value) > _MAX_SCALAR_LENGTH:
            raise ValidationFailure(
                f"{field} exceeds the {_MAX_SCALAR_LENGTH}-character value budget",
                {"field": field, "length": len(value)},
            )
        if isinstance(value, str) and any(
            ord(character) < _PRINTABLE_MIN_CODE_POINT for character in value
        ):
            raise ValidationFailure(
                f"{field} must not contain control characters",
                {"field": field},
            )
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationFailure(
                f"{field} must be a finite number",
                {"field": field},
            )
        return value
    raise ValidationFailure(
        f"{field} must be a string, boolean or finite number",
        {"field": field, "value_type": type(value).__name__},
    )


def _require_bound(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            f"{field} must be a finite number",
            {"field": field, "value_type": type(value).__name__},
        )
    bound = float(value)
    if not math.isfinite(bound) or bound < 0.0 or bound > 1.0:
        raise ValidationFailure(
            f"{field} must be a finite number between 0 and 1",
            {"field": field, "value": bound},
        )
    return bound


class PolicyRequest(BaseModel):
    """The externally derived facts a policy decision may depend on.

    Every field is *evidence about* the message, never a field *of* the message: the sender's
    declared values live in the envelope and cannot impersonate these inputs (``SECURITY_MODEL.md
    §0``). ``evaluated_at`` is supplied by the caller from the injected clock, which keeps
    :class:`john_connor.policy.engine.PolicyEngine` a pure function of ``(request, rules)``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    actor_role: str
    subject_id: str
    subject_kind: SubjectKind
    action: str
    context_id: str | None = None
    adapter_id: str | None = None
    trust_status: TrustState = TrustState.PROBATION
    anomaly_score: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    capabilities: tuple[str, ...] = ()
    evaluated_at: datetime

    @field_validator("actor_role")
    @classmethod
    def _check_actor_role(cls, value: str) -> str:
        return _require_text(value, field="actor_role", pattern=_ROLE)

    @field_validator("subject_id")
    @classmethod
    def _check_subject_id(cls, value: str) -> str:
        return _require_text(value, field="subject_id", pattern=_SUBJECT_ID)

    @field_validator("action")
    @classmethod
    def _check_action(cls, value: str) -> str:
        return _require_text(value, field="action", pattern=_ACTION)

    @field_validator("context_id", "adapter_id")
    @classmethod
    def _check_optional_id(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        return _require_text(str(value), field=str(info.field_name), pattern=_SUBJECT_ID)

    @field_validator("capabilities")
    @classmethod
    def _check_capabilities(cls, value: Sequence[str]) -> tuple[str, ...]:
        if len(value) > _MAX_CAPABILITIES:
            raise ValidationFailure(
                f"capabilities accepts at most {_MAX_CAPABILITIES} entries",
                {"field": "capabilities", "length": len(value)},
            )
        seen: set[str] = set()
        normalised: list[str] = []
        for capability in value:
            checked = _require_text(capability, field="capabilities", pattern=_CAPABILITY)
            if checked in seen:
                raise ValidationFailure(
                    "capabilities must not contain duplicates",
                    {"field": "capabilities", "value": checked},
                )
            seen.add(checked)
            normalised.append(checked)
        return tuple(normalised)

    @field_validator("evaluated_at")
    @classmethod
    def _check_evaluated_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="evaluated_at")

    @field_serializer("subject_kind", "trust_status")
    def _serialize_enum(self, value: StrEnum) -> str:
        return value.value

    @field_serializer("capabilities")
    def _serialize_capabilities(self, value: tuple[str, ...]) -> list[str]:
        return list(value)


class PolicyRule(BaseModel):
    """One inert, versioned authorization rule.

    Attributes:
        id: Stable identifier (slug or canonical UUID from ``policies.id``).
        name: Human handle; ``(name, version)`` is unique in the database.
        version: Rule revision, starting at ``1``.
        priority: Higher wins; equal priorities resolve to ``DENY``.
        effect: ``allow`` or ``deny``.
        match: Declarative equality/membership predicates over :data:`REQUEST_FIELDS`.
        conditions: Declarative numeric bounds; unknown keys make the rule inert.
        enabled: A disabled rule is never considered by the engine.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    version: int = Field(default=1, ge=1, le=2**31 - 1)
    priority: int = Field(default=0, ge=-(2**31), le=2**31 - 1)
    effect: RuleEffect
    match: Mapping[str, MatchScalar | tuple[MatchScalar, ...]] = Field(default_factory=dict)
    conditions: Mapping[str, Any] = Field(default_factory=dict)
    enabled: bool = True

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return _require_text(value, field="id", pattern=_RULE_ID)

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        return _require_text(value, field="name", pattern=_RULE_NAME)

    @field_validator("match", mode="before")
    @classmethod
    def _check_match(cls, value: object) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValidationFailure(
                "match must be a mapping of request field to predicate",
                {"field": "match", "value_type": type(value).__name__},
            )
        if len(value) > _MAX_MATCH_ENTRIES:
            raise ValidationFailure(
                f"match accepts at most {_MAX_MATCH_ENTRIES} predicates",
                {"field": "match", "length": len(value)},
            )
        checked: dict[str, Any] = {}
        for key, expected in value.items():
            if not isinstance(key, str) or _FIELD_NAME.fullmatch(key) is None:
                raise ValidationFailure(
                    "match keys must be lowercase field names",
                    {"field": "match.key", "value": repr(key)[:64]},
                )
            checked[key] = _check_predicate(key, expected)
        return checked

    @field_validator("conditions", mode="before")
    @classmethod
    def _check_conditions(cls, value: object) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValidationFailure(
                "conditions must be a mapping",
                {"field": "conditions", "value_type": type(value).__name__},
            )
        if len(value) > _MAX_MATCH_ENTRIES:
            raise ValidationFailure(
                f"conditions accepts at most {_MAX_MATCH_ENTRIES} entries",
                {"field": "conditions", "length": len(value)},
            )
        checked: dict[str, Any] = {}
        for key, condition in value.items():
            if not isinstance(key, str) or _FIELD_NAME.fullmatch(key) is None:
                raise ValidationFailure(
                    "condition keys must be lowercase names",
                    {"field": "conditions.key", "value": repr(key)[:64]},
                )
            checked[key] = _check_condition(key, condition)
        try:
            encoded = json.dumps(checked, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValidationFailure(
                "conditions must be JSON-serialisable without non-finite numbers",
                {"field": "conditions"},
            ) from exc
        if len(encoded) > _MAX_SCALAR_LENGTH * _MAX_MATCH_ENTRIES:
            raise ValidationFailure(
                "conditions exceed the rule body budget",
                {"field": "conditions", "length": len(encoded)},
            )
        return checked

    @model_validator(mode="after")
    def _freeze_and_check_monotonicity(self) -> Self:
        object.__setattr__(self, "match", _freeze(dict(self.match)))
        object.__setattr__(self, "conditions", _freeze(dict(self.conditions)))
        if self.effect is RuleEffect.ALLOW and self._references_anomaly():
            raise ValidationFailure(
                "an allow rule must not reference the anomaly score: a payload-derived signal may"
                " only narrow authorization, never widen it",
                {"field": "conditions", "rule_id": self.id},
            )
        return self

    @field_serializer("effect")
    def _serialize_effect(self, value: RuleEffect) -> str:
        return value.value

    @field_serializer("match", "conditions")
    def _serialize_body(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return cast(dict[str, Any], _thaw(value))

    def _references_anomaly(self) -> bool:
        return ANOMALY_CONDITION in self.match or ANOMALY_CONDITION in self.conditions

    def references_anomaly(self) -> bool:
        """Return whether this rule's decision depends on the anomaly score."""
        return self._references_anomaly()

    def uses_only_lower_anomaly_bound(self) -> bool:
        """Return whether every anomaly bound is a ``gte`` lower bound (monotone in risk)."""
        condition = self.conditions.get(ANOMALY_CONDITION)
        if condition is None:
            return True
        if not isinstance(condition, Mapping):
            return False
        return set(condition) <= {"gte"}


def _check_predicate(field: str, expected: object) -> Any:
    """Validate one ``match`` entry and return it in canonical (immutable-friendly) form."""
    if expected == _WILDCARD and isinstance(expected, str):
        return _WILDCARD
    if isinstance(expected, (list, tuple)):
        if not expected:
            raise ValidationFailure(
                "a match list must list at least one value",
                {"field": f"match.{field}"},
            )
        if len(expected) > _MAX_LIST_LENGTH:
            raise ValidationFailure(
                f"a match list accepts at most {_MAX_LIST_LENGTH} values",
                {"field": f"match.{field}", "length": len(expected)},
            )
        return tuple(_require_scalar(item, field=f"match.{field}[]") for item in expected)
    if isinstance(expected, Mapping):
        raise ValidationFailure(
            "a match predicate must be a scalar, a wildcard or a list of scalars; nested mappings"
            " are not part of the declarative language",
            {"field": f"match.{field}"},
        )
    return _require_scalar(expected, field=f"match.{field}")


def _check_condition(name: str, condition: object) -> Any:
    """Validate one ``conditions`` entry.

    ``anomaly_score`` is the only interpreted condition; every other name is inert data that makes
    the rule not match. Unknown names are accepted (so a rule body can be round-tripped) but they
    can never widen a decision.
    """
    if name != ANOMALY_CONDITION:
        if isinstance(condition, Mapping):
            return {str(key): _thaw(item) for key, item in condition.items()}
        if isinstance(condition, (list, tuple)):
            return [_thaw(item) for item in condition]
        return condition
    if not isinstance(condition, Mapping):
        raise ValidationFailure(
            "an anomaly_score condition must be a mapping of gte/lte bounds",
            {"field": "conditions.anomaly_score"},
        )
    if not condition:
        raise ValidationFailure(
            "an anomaly_score condition must declare at least one bound",
            {"field": "conditions.anomaly_score"},
        )
    bounds: dict[str, float] = {}
    for operator, bound in condition.items():
        if not isinstance(operator, str) or operator not in ANOMALY_OPERATORS:
            raise ValidationFailure(
                "an anomaly_score condition accepts only gte and lte",
                {"field": "conditions.anomaly_score", "operator": repr(operator)[:16]},
            )
        bounds[operator] = _require_bound(bound, field=f"conditions.anomaly_score.{operator}")
    if "gte" in bounds and "lte" in bounds and bounds["gte"] > bounds["lte"]:
        raise ValidationFailure(
            "an anomaly_score condition must not have gte greater than lte",
            {"field": "conditions.anomaly_score"},
        )
    return bounds


def _request_value(field: str, request: PolicyRequest) -> object:
    value: object = getattr(request, field)
    if isinstance(value, StrEnum):
        return value.value
    return value


def _scalars_equal(left: object, right: object) -> bool:
    """Return ``left == right`` without letting ``True`` equal ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    return left == right


def _field_matches(field: str, expected: Any, request: PolicyRequest) -> bool:
    value = _request_value(field, request)
    if expected == _WILDCARD and isinstance(expected, str):
        return True
    if field == "capabilities":
        held = set(request.capabilities)
        return isinstance(expected, tuple) and all(
            isinstance(item, str) and item in held for item in expected
        )
    if isinstance(expected, tuple):
        return (
            value is not None
            and not isinstance(value, (list, tuple))
            and any(_scalars_equal(value, item) for item in expected)
        )
    if value is None or isinstance(value, (list, tuple)):
        return False
    return _scalars_equal(value, expected)


def _anomaly_condition_holds(condition: object, anomaly_score: float | None) -> bool:
    if not isinstance(condition, Mapping) or not condition:
        return False
    if anomaly_score is None:
        return False
    for operator, bound in condition.items():
        if (
            operator not in ANOMALY_OPERATORS
            or isinstance(bound, bool)
            or not isinstance(bound, (int, float))
            or not math.isfinite(bound)
        ):
            return False
        if operator == "gte" and anomaly_score < bound:
            return False
        if operator == "lte" and anomaly_score > bound:
            return False
    return True


def matches(rule: PolicyRule, request: PolicyRequest) -> bool:
    """Return whether ``rule`` matches ``request``; unknown vocabulary fails closed.

    The function is total and side-effect free: a malformed rule body or an unknown request field
    simply yields ``False`` instead of raising, so one bad row can never abort an evaluation or be
    interpreted as permission.
    """
    if not rule.enabled:
        return False
    for field, expected in rule.match.items():
        if field not in REQUEST_FIELDS or not _field_matches(field, expected, request):
            return False
    for name, condition in rule.conditions.items():
        if name != ANOMALY_CONDITION:
            return False
        if not _anomaly_condition_holds(condition, request.anomaly_score):
            return False
    return True
