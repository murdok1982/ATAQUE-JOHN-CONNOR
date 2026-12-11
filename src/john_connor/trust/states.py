"""Trust postures, the transition table and the score arithmetic that drives them.

The trust store answers one question for the defense engine: *how much evidence do we hold that
this subject behaves?* It is **external** to every message (``SECURITY_MODEL.md §0``): no envelope
field, tensor statistic or decoder output can write to it, and a subject can never move itself into
a more favourable posture.

Postures
--------
``probation`` is the posture of an unknown subject (``ARCHITECTURE.md §3``: default ``0.5`` /
``probation``). ``trusted`` is earned by accumulated successful behaviour. ``quarantined`` is the
punitive posture: it is reached **only** by explicit evidence - three HIGH-class violations inside
the rolling 30-day window - or by an operator decision. A low score by itself never quarantines a
subject, because a burst of LOW violations must not be able to remove a benign participant, and
because "quarantine" is an accusation that has to be justified by evidence, not by arithmetic.

Self-healing is impossible
--------------------------
:func:`transition` is the *automatic* door: it is a pure function of the current posture, a reason
code and the updated score. Once a subject is ``quarantined`` it stays ``quarantined`` for every
automatic reason, including a perfect score. Only :func:`operator_transition` - the explicit,
separately audited operator door - can restore it (``REQ-35``, threat ``T-07``).

Everything here is pure: no clock, no I/O, no randomness. The scorer in
:mod:`john_connor.trust.scoring` supplies the observed score and the reason code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from john_connor.core.errors import ValidationFailure

__all__ = [
    "DECAY_TARGET",
    "HIGH_VIOLATION_THRESHOLD",
    "SCORE_DECIMAL_PLACES",
    "SUBJECT_KINDS",
    "TRANSITIONS",
    "TRUSTED_SCORE_THRESHOLD",
    "TRUST_SCORE_INITIAL",
    "TRUST_SCORE_MAX",
    "TRUST_SCORE_MIN",
    "SubjectKind",
    "TrustReason",
    "TrustState",
    "can_transition",
    "coerce_reason",
    "coerce_state",
    "normalize_score",
    "operator_transition",
    "quantize_score",
    "state_for_score",
    "transition",
]

#: Score of a subject the platform has never seen (``ARCHITECTURE.md §3``).
TRUST_SCORE_INITIAL: Final[float] = 0.5

TRUST_SCORE_MIN: Final[float] = 0.0
TRUST_SCORE_MAX: Final[float] = 1.0

#: The neutral score that decay converges to; decay erodes confidence, never history.
DECAY_TARGET: Final[float] = TRUST_SCORE_INITIAL

#: A subject is ``trusted`` only at or above this score. The posture is earned, never assigned.
TRUSTED_SCORE_THRESHOLD: Final[float] = 0.75

#: Scores are quantised to microseconds so decay and increments are exactly reproducible.
SCORE_DECIMAL_PLACES: Final[int] = 6

#: HIGH-class violations inside the rolling window that force quarantine (``AC-30``).
HIGH_VIOLATION_THRESHOLD: Final[int] = 3

#: Every subject kind the trust store tracks (mirrors ``trust_policies.subject_kind``).
SUBJECT_KINDS: Final[frozenset[str]] = frozenset({"sender", "model", "adapter"})


class SubjectKind(StrEnum):
    """What a trust record is about (``trust_policies.subject_kind``)."""

    SENDER = "sender"
    MODEL = "model"
    ADAPTER = "adapter"


class TrustState(StrEnum):
    """Trust posture of a subject (``trust_policies.status``)."""

    TRUSTED = "trusted"
    PROBATION = "probation"
    QUARANTINED = "quarantined"


class TrustReason(StrEnum):
    """Stable reason codes persisted in ``trust_policies.reason``.

    These strings are evidence: they appear in the trust table, in audit entries and in the
    ``TRUST_TRANSITION`` security events, so existing values are never renamed.
    """

    INITIAL_STATE = "INITIAL_STATE"
    SUCCESS = "SUCCESS"
    LOW_VIOLATION = "LOW_VIOLATION"
    MEDIUM_VIOLATION = "MEDIUM_VIOLATION"
    HIGH_VIOLATION = "HIGH_VIOLATION"
    HIGH_VIOLATION_THRESHOLD = "HIGH_VIOLATION_THRESHOLD"
    DECAY = "DECAY"
    OPERATOR_OVERRIDE = "OPERATOR_OVERRIDE"
    OPERATOR_QUARANTINE = "OPERATOR_QUARANTINE"


#: Automatic transitions only. ``quarantined`` has no self-service exit: that is the point.
TRANSITIONS: Final[Mapping[TrustState, frozenset[TrustState]]] = MappingProxyType(
    {
        TrustState.TRUSTED: frozenset(
            {TrustState.TRUSTED, TrustState.PROBATION, TrustState.QUARANTINED}
        ),
        TrustState.PROBATION: frozenset(
            {TrustState.TRUSTED, TrustState.PROBATION, TrustState.QUARANTINED}
        ),
        TrustState.QUARANTINED: frozenset({TrustState.QUARANTINED}),
    }
)

#: Reasons an operator may use; they are the only path out of quarantine.
_OPERATOR_REASONS: Final[frozenset[TrustReason]] = frozenset(
    {TrustReason.OPERATOR_OVERRIDE, TrustReason.OPERATOR_QUARANTINE}
)

_STATE_VALUES: Final[frozenset[str]] = frozenset(member.value for member in TrustState)


def normalize_score(value: object, *, field: str = "trust_score") -> float:
    """Validate and return a trust score in ``[0, 1]``.

    Raises:
        ValidationFailure: When ``value`` is not a finite real number inside the closed interval.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            f"{field} must be a number",
            {"field": field, "value_type": type(value).__name__},
        )
    score = float(value)
    if not math.isfinite(score) or score < TRUST_SCORE_MIN or score > TRUST_SCORE_MAX:
        raise ValidationFailure(
            f"{field} must be a finite number between {TRUST_SCORE_MIN} and {TRUST_SCORE_MAX}",
            {"field": field, "value": score},
        )
    return score


def quantize_score(score: float) -> float:
    """Return ``score`` rounded to :data:`SCORE_DECIMAL_PLACES`, clamped to ``[0, 1]``."""
    rounded = round(float(score), SCORE_DECIMAL_PLACES)
    return min(TRUST_SCORE_MAX, max(TRUST_SCORE_MIN, rounded))


def coerce_state(value: TrustState | str | None) -> TrustState:
    """Return the posture a stored value denotes; an unknown subject is on ``probation``.

    Raises:
        ValidationFailure: When ``value`` is a string that is not a documented posture. A typo in
            evidence is a programming error, and guessing a posture would be worse than failing.
    """
    if value is None:
        return TrustState.PROBATION
    if isinstance(value, TrustState):
        return value
    if not isinstance(value, str):
        raise ValidationFailure(
            "trust state must be a string or TrustState",
            {"value_type": type(value).__name__},
        )
    if value not in _STATE_VALUES:
        raise ValidationFailure(
            "trust state is not one of the documented postures",
            {"allowed": sorted(_STATE_VALUES), "value": value},
        )
    return TrustState(value)


def coerce_reason(value: TrustReason | str) -> TrustReason:
    """Return the transition reason, rejecting an undocumented code.

    Raises:
        ValidationFailure: When ``value`` is not a :class:`TrustReason`.
    """
    if isinstance(value, TrustReason):
        return value
    if not isinstance(value, str):
        raise ValidationFailure(
            "trust reason must be a string or TrustReason",
            {"value_type": type(value).__name__},
        )
    try:
        return TrustReason(value)
    except ValueError as exc:
        raise ValidationFailure(
            "trust reason is not a documented reason code",
            {"value": value},
        ) from exc


def state_for_score(score: float) -> TrustState:
    """Return the non-punitive posture implied by ``score``.

    A score can distinguish ``trusted`` from ``probation``; it can never quarantine, which is
    reserved for violation evidence and operator decisions.
    """
    normalised = normalize_score(score)
    return TrustState.TRUSTED if normalised >= TRUSTED_SCORE_THRESHOLD else TrustState.PROBATION


def can_transition(current: TrustState | str, target: TrustState | str) -> bool:
    """Return whether an automatic transition from ``current`` to ``target`` is legal."""
    source = coerce_state(current)
    destination = coerce_state(target)
    return destination in TRANSITIONS[source]


def transition(
    current: TrustState | str | None,
    reason: TrustReason | str,
    score: float,
) -> TrustState:
    """Return the posture after an automatic (non-operator) update.

    Args:
        current: Posture before the update; ``None`` denotes an unknown subject (``probation``).
        reason: Stable reason code for the update.
        score: Score after the update, already bounded to ``[0, 1]``.

    Returns:
        The new posture. A quarantined subject stays quarantined for every automatic reason: the
        function cannot heal, no matter how favourable ``score`` looks.

    Raises:
        ValidationFailure: When the reason is not documented or the score is out of bounds.
    """
    reason_code = coerce_reason(reason)
    normalised = normalize_score(score)
    source = coerce_state(current)

    if source is TrustState.QUARANTINED:
        return TrustState.QUARANTINED
    if reason_code is TrustReason.HIGH_VIOLATION_THRESHOLD:
        return TrustState.QUARANTINED

    target = state_for_score(normalised)
    if not can_transition(source, target):
        return source
    return target


def operator_transition(
    current: TrustState | str | None,
    target: TrustState | str,
    score: float,
) -> TrustState:
    """Return the posture an explicit operator decision installs.

    This is the only door out of ``quarantine`` (``REQ-35``, ``T-07``). It is not reachable from
    message evaluation: the caller must already hold the operator role, and every call is audited
    by :class:`john_connor.trust.scoring.TrustScorer`.

    Args:
        current: Posture before the decision (``None`` for an unknown subject).
        target: Posture the operator requested.
        score: Score the operator recorded alongside the posture.

    Raises:
        ValidationFailure: When the score is out of bounds, or ``trusted`` is requested below
            :data:`TRUSTED_SCORE_THRESHOLD` (a posture unsupported by its own score is a lie).
    """
    coerce_state(current)
    destination = coerce_state(target)
    normalised = normalize_score(score)
    if destination is TrustState.TRUSTED and normalised < TRUSTED_SCORE_THRESHOLD:
        raise ValidationFailure(
            "a trusted posture requires a score at or above the trusted threshold",
            {
                "field": "score",
                "score": normalised,
                "trusted_threshold": TRUSTED_SCORE_THRESHOLD,
            },
        )
    return destination
