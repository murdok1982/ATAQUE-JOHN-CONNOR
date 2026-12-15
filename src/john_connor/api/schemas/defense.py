"""Defense engine wire schemas: events, trust postures and declarative policies."""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from john_connor.api.schemas.common import Meta
from john_connor.policy.rules import PolicyRequest, PolicyRule, RuleEffect
from john_connor.trust.states import TrustReason, TrustState

if TYPE_CHECKING:
    from john_connor.storage.repositories import PolicyRecord, SecurityEvent, TrustRecord

__all__ = [
    "EventListResponse",
    "EventQuery",
    "EventResponse",
    "PolicyCreateRequest",
    "PolicyDecisionResponse",
    "PolicyDryRunRequest",
    "PolicyListResponse",
    "PolicyResponse",
    "PolicyUpdateRequest",
    "TrustListResponse",
    "TrustQuery",
    "TrustResponse",
    "TrustUpdateRequest",
]

_SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
_STATUSES = ("trusted", "probation", "quarantined")
_CATEGORY_PATTERN: Final[str] = r"^[A-Z][A-Z0-9_]{0,47}$"
_POLICY_NAME_PATTERN: Final[str] = r"^[a-z0-9][a-z0-9_.-]{0,63}$"


def _closed() -> ConfigDict:
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class EventQuery(BaseModel):
    """Validated filters for ``GET /api/v1/defense/events``."""

    model_config = _closed()

    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] | None = None
    category: str | None = Field(
        default=None, min_length=1, max_length=48, pattern=_CATEGORY_PATTERN
    )
    since: datetime | None = None
    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class EventResponse(BaseModel):
    """A persisted append-only security event."""

    model_config = _closed()

    id: str
    occurred_at: datetime
    severity: str
    category: str
    source: str
    message_id: str | None = None
    policy_id: str | None = None
    model_id: str | None = None
    request_id: str
    detail_json: str
    prev_hash: str
    entry_hash: str

    @classmethod
    def from_event(cls, event: SecurityEvent) -> EventResponse:
        return cls(
            id=event.id,
            occurred_at=event.occurred_at,
            severity=event.severity.value,
            category=event.category,
            source=event.source.value,
            message_id=event.message_id,
            policy_id=event.policy_id,
            model_id=event.model_id,
            request_id=event.request_id,
            detail_json=event.detail_json,
            prev_hash=event.prev_hash,
            entry_hash=event.entry_hash,
        )


class EventListResponse(BaseModel):
    """One page of security events plus pagination metadata."""

    model_config = _closed()

    data: list[EventResponse]
    meta: Meta


class TrustQuery(BaseModel):
    """Filters for ``GET /api/v1/defense/trust``."""

    model_config = _closed()

    status: Literal["trusted", "probation", "quarantined"] | None = None
    limit: int = Field(default=100, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class TrustResponse(BaseModel):
    """Persisted trust posture of one subject."""

    model_config = _closed()

    id: str
    subject_id: str
    subject_kind: str
    trust_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    status: str
    reason: str
    version: int = Field(ge=1)
    updated_at: datetime

    @classmethod
    def from_record(cls, record: TrustRecord) -> TrustResponse:
        return cls(
            id=record.id,
            subject_id=record.subject_id,
            subject_kind=record.subject_kind.value,
            trust_score=float(record.trust_score),
            status=record.status.value,
            reason=record.reason,
            version=int(record.version),
            updated_at=record.updated_at,
        )


class TrustListResponse(BaseModel):
    """Trust posture listing (bounded page)."""

    model_config = _closed()

    data: list[TrustResponse]


class TrustUpdateRequest(BaseModel):
    """Explicit operator trust decision; reason defaults to the operation's operator code."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    score: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    status: Literal["trusted", "probation", "quarantined"] | None = None
    reason: Literal["operator_override", "operator_quarantine"] | None = None

    @model_validator(mode="after")
    def _requires_a_change(self) -> Self:
        if self.score is None and self.status is None:
            raise ValueError("at least one of score or status must be provided")
        return self


class PolicyResponse(BaseModel):
    """A persisted declarative policy row."""

    model_config = _closed()

    id: str
    name: str
    version: int = Field(ge=1)
    priority: int
    effect: Literal["allow", "deny"]
    match: dict[str, Any]
    conditions: dict[str, Any]
    enabled: bool
    created_at: datetime

    @classmethod
    def from_record(cls, record: PolicyRecord) -> PolicyResponse:
        return cls(
            id=record.id,
            name=record.name,
            version=int(record.version),
            priority=int(record.priority),
            effect=record.effect.value,
            match=json.loads(record.match_json),
            conditions=json.loads(record.conditions_json),
            enabled=bool(record.enabled),
            created_at=record.created_at,
        )


class PolicyListResponse(BaseModel):
    """All persisted policies (bounded page)."""

    model_config = _closed()

    data: list[PolicyResponse]


class PolicyCreateRequest(BaseModel):
    """Create one inert declarative rule (validated by :class:`PolicyRule` before persistence)."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    name: str = Field(min_length=1, max_length=64, pattern=_POLICY_NAME_PATTERN)
    priority: int = Field(ge=-(2**31), le=2**31 - 1)
    effect: Literal["allow", "deny"]
    match: dict[str, Any] = Field(default_factory=dict)
    conditions: dict[str, Any] = Field(default_factory=dict)
    version: int = Field(default=1, ge=1, le=2**31 - 1)
    enabled: bool = True

    def to_rule(self) -> PolicyRule:
        """Validate the rule body (including anomaly monotonicity) before persistence."""
        return PolicyRule(
            id=f"candidate:{self.name}",
            name=self.name,
            version=self.version,
            priority=self.priority,
            effect=RuleEffect(self.effect),
            match=self.match,
            conditions=self.conditions,
            enabled=self.enabled,
        )


class PolicyUpdateRequest(BaseModel):
    """Toggle one policy rule (operator)."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    enabled: bool


class PolicyDryRunRequest(BaseModel):
    """Evaluate a request against current rules without side effects."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    request: PolicyRequest


class PolicyDecisionResponse(BaseModel):
    """Pure policy decision projection."""

    model_config = _closed()

    effect: Literal["ALLOW", "DENY", "REVIEW"]
    reason_code: str
    explanation: str
    matched_rule: str | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    decided_at: datetime


# Re-exported for tests and callers that build requests directly.
_TRUST_STATES = tuple(state.value for state in TrustState)
_TRUST_REASONS = tuple(reason.value for reason in TrustReason)
