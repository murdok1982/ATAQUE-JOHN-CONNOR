"""Trust scoring, allowed pairs, decay, probation, quarantine and revocation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from john_connor.trust.states import (
    DECAY_TARGET,
    HIGH_VIOLATION_THRESHOLD,
    SCORE_DECIMAL_PLACES,
    SUBJECT_KINDS,
    TRANSITIONS,
    TRUST_SCORE_INITIAL,
    TRUST_SCORE_MAX,
    TRUST_SCORE_MIN,
    TRUSTED_SCORE_THRESHOLD,
    SubjectKind,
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

if TYPE_CHECKING:
    from john_connor.trust.scoring import TrustScorer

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
    "TrustScorer",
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


def __getattr__(name: str) -> object:
    """Resolve the lazily exported scorer.

    ``TrustScorer`` is imported on first access rather than at package import time: it depends on
    the storage layer, and the policy engine only needs the posture value objects. Keeping the
    import lazy means ``import john_connor.policy`` never drags the database stack in, and it keeps
    the package free of an import cycle through ``storage``.
    """
    if name == "TrustScorer":
        from john_connor.trust.scoring import TrustScorer  # noqa: PLC0415

        return TrustScorer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
