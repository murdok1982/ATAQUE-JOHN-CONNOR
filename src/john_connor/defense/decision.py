"""Defense decision value objects: deny by default, explain every non-allow.

A :class:`Decision` is the only thing the defense pipeline is allowed to act on. It is a value
object: it carries an effect, a stable machine-readable reason, a bounded human explanation, an
optional matched rule, an optional score and the instant it was taken. It never carries the payload
it judged, so a decision cannot be replayed to widen its own authority (REQ-38).

Deny by default
---------------
There is no implicit allow. :meth:`Decision.allow` is the *only* supported way to construct an
``ALLOW`` decision, and it refuses a blocking reason code. A bare ``Decision(effect=ALLOW, ...)``
with a blocking reason is rejected by the model validator even if a caller bypasses the factory.
``REVIEW`` is not a soft allow: it must also carry a non-allow reason, so a consumer that ignores
the distinction still fails closed.

The model never reads a clock: ``decided_at`` is supplied by the caller, which keeps decisions
reproducible in tests and in the audit chain.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import ClassVar, Final, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from john_connor.core.errors import ValidationFailure
from john_connor.models.entities import require_utc_datetime

__all__ = [
    "ALLOW_REASON_CODES",
    "BLOCKING_REASON_CODES",
    "DENY_BY_DEFAULT_REASON",
    "Decision",
    "DecisionEffect",
    "ReasonCode",
]

MAX_EXPLANATION_LENGTH: Final[int] = 512
MAX_RULE_ID_LENGTH: Final[int] = 64
_PRINTABLE_MIN_CODE_POINT: Final[int] = 32


class DecisionEffect(StrEnum):
    """The action a decision authorises."""

    ALLOW = "ALLOW"
    DENY = "DENY"
    REVIEW = "REVIEW"


class ReasonCode(StrEnum):
    """Stable decision reasons.

    These strings are persisted in ``security_events.category`` and in audit entries, so they are
    part of the public contract. New codes may be added; existing ones are never renamed.
    """

    # Verification succeeded.
    SCHEMA_VALID = "SCHEMA_VALID"
    SIGNATURE_VALID = "SIGNATURE_VALID"

    # Verification failed.
    SIGNATURE_INVALID = "SIGNATURE_INVALID"
    REPLAY_DETECTED = "REPLAY_DETECTED"
    EXPIRED = "EXPIRED"
    VERSION_UNSUPPORTED = "VERSION_UNSUPPORTED"
    MODEL_INCOMPATIBLE = "MODEL_INCOMPATIBLE"
    PAYLOAD_HASH_MISMATCH = "PAYLOAD_HASH_MISMATCH"

    # Signal-based narrowing.
    ANOMALY_HIGH = "ANOMALY_HIGH"

    # Authorization.
    POLICY_ALLOW = "POLICY_ALLOW"
    POLICY_DENY = "POLICY_DENY"
    TRUST_QUARANTINED = "TRUST_QUARANTINED"
    AUTHORITY_MISSING = "AUTHORITY_MISSING"
    NO_MATCHING_POLICY = "NO_MATCHING_POLICY"


#: Reasons that can appear on an ``ALLOW`` decision. Everything else is blocking or reviewable.
ALLOW_REASON_CODES: Final[frozenset[ReasonCode]] = frozenset(
    {
        ReasonCode.SCHEMA_VALID,
        ReasonCode.SIGNATURE_VALID,
        ReasonCode.POLICY_ALLOW,
    }
)

#: Reasons that cannot appear on an ``ALLOW`` decision.
BLOCKING_REASON_CODES: Final[frozenset[ReasonCode]] = frozenset(
    set(ReasonCode) - ALLOW_REASON_CODES
)

#: The reason a deny-by-default decision carries when no rule matched.
DENY_BY_DEFAULT_REASON: Final[ReasonCode] = ReasonCode.NO_MATCHING_POLICY


class _DecisionModel(BaseModel):
    """Frozen, closed-schema base for defense value objects."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=False,
    )


class Decision(_DecisionModel):
    """An immutable, externally derived authorization decision."""

    effect: DecisionEffect
    reason_code: ReasonCode
    explanation: str = Field(min_length=1, max_length=MAX_EXPLANATION_LENGTH)
    matched_rule_id: str | None = Field(default=None, max_length=MAX_RULE_ID_LENGTH)
    score: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    decided_at: datetime

    @field_validator("matched_rule_id")
    @classmethod
    def _check_matched_rule_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValidationFailure(
                "matched_rule_id must not be blank when present",
                {"field": "matched_rule_id"},
            )
        if any(ord(character) < _PRINTABLE_MIN_CODE_POINT for character in value):
            raise ValidationFailure(
                "matched_rule_id must not contain control characters",
                {"field": "matched_rule_id"},
            )
        return value

    @field_validator("decided_at")
    @classmethod
    def _check_decided_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="decided_at")

    @model_validator(mode="after")
    def _check_reason_matches_effect(self) -> Self:
        if self.effect is DecisionEffect.ALLOW:
            if self.reason_code not in ALLOW_REASON_CODES:
                raise ValidationFailure(
                    "an ALLOW decision cannot carry a blocking reason code",
                    {"field": "reason_code", "reason_code": self.reason_code.value},
                )
            return self
        if self.reason_code in ALLOW_REASON_CODES:
            raise ValidationFailure(
                "a non-ALLOW decision requires a non-allow reason code",
                {
                    "field": "reason_code",
                    "effect": self.effect.value,
                    "reason_code": self.reason_code.value,
                },
            )
        return self

    @property
    def is_allowed(self) -> bool:
        """Return whether this decision authorises the action."""
        return self.effect is DecisionEffect.ALLOW

    @classmethod
    def allow(
        cls,
        *,
        explanation: str,
        decided_at: datetime,
        reason_code: ReasonCode = ReasonCode.POLICY_ALLOW,
        matched_rule_id: str | None = None,
        score: float | None = None,
    ) -> Self:
        """Build an ``ALLOW`` decision.

        Raises:
            ValidationFailure: When ``reason_code`` is blocking, which would make the decision
                self-contradictory.
        """
        if reason_code not in ALLOW_REASON_CODES:
            raise ValidationFailure(
                "cannot construct an ALLOW decision from a blocking reason code",
                {"field": "reason_code", "reason_code": reason_code.value},
            )
        return cls(
            effect=DecisionEffect.ALLOW,
            reason_code=reason_code,
            explanation=explanation,
            matched_rule_id=matched_rule_id,
            score=score,
            decided_at=decided_at,
        )

    @classmethod
    def deny(
        cls,
        *,
        explanation: str,
        decided_at: datetime,
        reason_code: ReasonCode = DENY_BY_DEFAULT_REASON,
        matched_rule_id: str | None = None,
        score: float | None = None,
    ) -> Self:
        """Build a ``DENY`` decision, denying by default.

        The default reason is :data:`DENY_BY_DEFAULT_REASON` (``NO_MATCHING_POLICY``): absence of
        an allow rule is a denial, not an absence of a decision.

        Raises:
            ValidationFailure: When ``reason_code`` is an allow reason.
        """
        if reason_code in ALLOW_REASON_CODES:
            raise ValidationFailure(
                "cannot construct a DENY decision from an allow reason code",
                {"field": "reason_code", "reason_code": reason_code.value},
            )
        return cls(
            effect=DecisionEffect.DENY,
            reason_code=reason_code,
            explanation=explanation,
            matched_rule_id=matched_rule_id,
            score=score,
            decided_at=decided_at,
        )

    @classmethod
    def review(
        cls,
        *,
        explanation: str,
        decided_at: datetime,
        reason_code: ReasonCode = ReasonCode.ANOMALY_HIGH,
        matched_rule_id: str | None = None,
        score: float | None = None,
    ) -> Self:
        """Build a ``REVIEW`` decision, which still fails closed downstream.

        Raises:
            ValidationFailure: When ``reason_code`` is an allow reason.
        """
        if reason_code in ALLOW_REASON_CODES:
            raise ValidationFailure(
                "cannot construct a REVIEW decision from an allow reason code",
                {"field": "reason_code", "reason_code": reason_code.value},
            )
        return cls(
            effect=DecisionEffect.REVIEW,
            reason_code=reason_code,
            explanation=explanation,
            matched_rule_id=matched_rule_id,
            score=score,
            decided_at=decided_at,
        )
