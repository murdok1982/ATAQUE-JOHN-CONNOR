"""Evidence-driven trust scoring with decay, violation budgets and audited transitions.

The scorer is the only component allowed to write ``trust_policies``. It reads its inputs from the
caller (a decision outcome, an observed violation) and from the injected clock; it never reads the
message it is judging. That is what makes REQ-38 auditable: a subject cannot raise its own score.

Model
-----
* A new subject starts at ``0.5`` on ``probation`` - unknown is not trustworthy.
* :meth:`TrustScorer.record_success` adds ``0.02 * weight`` (capped at ``1.0``), so sustained good
  behaviour earns ``trusted``.
* :meth:`TrustScorer.record_violation` subtracts a severity-priced delta (``LOW`` ``-0.02``,
  ``MEDIUM`` ``-0.08``, ``HIGH``/``CRITICAL`` ``-0.20``) and records the violation as a
  ``TRUST_VIOLATION`` security event. **Three HIGH-class violations inside the rolling 30-day
  window force quarantine** (``AC-30``); a low score alone never does (see
  :mod:`john_connor.trust.states`).
* :meth:`TrustScorer.apply_decay` moves a score toward the neutral ``0.5`` at ``0.01`` per elapsed
  day, so stale trust erodes instead of persisting forever. Writes apply the same decay lazily, so
  a subject that is never touched again cannot keep an inflated score.
* Every persisted mutation appends one ``TRUST_TRANSITION`` audit entry *inside the same
  transaction* as the score/status change (``SECURITY_MODEL.md §5, T-07``). Audit payloads are
  canonical JSON with scaled-integer scores, because identity payloads may not contain floats
  (``SECURITY_MODEL.md §8``).

Concurrency and durability
--------------------------
Writes are optimistic: the update carries the version that was read, and a stale writer gets a
conflict instead of overwriting a newer decision. Additive updates are safe to retry, so a conflict
re-reads and re-applies the delta up to :data:`MAX_WRITE_ATTEMPTS` times before propagating.

The rolling HIGH-violation ledger is derived from the append-only ``security_events`` timeline
rather than from process memory, so quarantine survives a restart. The scan is bounded per subject;
the bound is far above the three-event threshold, and it stops as soon as the threshold is reached.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from typing import Final

from john_connor.core.clock import Clock
from john_connor.core.errors import ConflictError, NotFoundError, ValidationFailure
from john_connor.core.hashing import canonical_digest
from john_connor.core.ids import uuid7
from john_connor.storage.repositories import (
    AUDIT_GENESIS_HASH,
    EventSource,
    Repositories,
    TrustRecord,
    compute_event_hash,
    format_utc_instant,
)
from john_connor.trust.states import (
    DECAY_TARGET,
    HIGH_VIOLATION_THRESHOLD,
    TRUST_SCORE_INITIAL,
    TRUST_SCORE_MAX,
    SubjectKind,
    TrustReason,
    TrustState,
    coerce_reason,
    coerce_state,
    normalize_score,
    operator_transition,
    quantize_score,
    state_for_score,
    transition,
)

__all__ = [
    "AUDIT_ACTION",
    "AUDIT_ACTOR",
    "DECAY_PER_DAY",
    "EVENT_CATEGORY",
    "HIGH_VIOLATION_WINDOW",
    "MAX_WRITE_ATTEMPTS",
    "SUCCESS_INCREMENT",
    "VIOLATION_DELTAS",
    "TrustScorer",
]

#: Score gained by one fully weighted success.
SUCCESS_INCREMENT: Final[float] = 0.02

#: Score lost per severity band. ``CRITICAL`` is priced as ``HIGH`` and also counts toward the
#: quarantine threshold: a critical violation is, by definition, at least as bad as a high one.
VIOLATION_DELTAS: Final[Mapping[str, float]] = {
    "LOW": -0.02,
    "MEDIUM": -0.08,
    "HIGH": -0.20,
    "CRITICAL": -0.20,
}

#: Severities that count toward the quarantine budget.
_HIGH_CLASS_SEVERITIES: Final[frozenset[str]] = frozenset({"HIGH", "CRITICAL"})

#: Score units reclaimed per elapsed day, toward the neutral score.
DECAY_PER_DAY: Final[float] = 0.01

#: Rolling window for the HIGH-violation budget.
HIGH_VIOLATION_WINDOW: Final[timedelta] = timedelta(days=30)

#: Bounded optimistic-concurrency retries for an additive, idempotent update.
MAX_WRITE_ATTEMPTS: Final[int] = 3

#: ``security_events.category`` for a recorded violation (evidence, not just a transition).
EVENT_CATEGORY: Final[str] = "TRUST_VIOLATION"

#: ``audit_chain`` action for a trust mutation.
AUDIT_ACTION: Final[str] = "TRUST_TRANSITION"

#: ``audit_chain`` actor prefix; the scorer runs as the internal ``system`` principal.
AUDIT_ACTOR: Final[str] = "system:trust"

_ACTOR_ROLE: Final[str] = "system"
_SECONDS_PER_DAY: Final[float] = 86_400.0
_MICRO: Final[int] = 10**6
_EVENT_PAGE_SIZE: Final[int] = 1000
_MAX_EVENT_PAGES: Final[int] = 10
_MAX_SUCCESS_WEIGHT: Final[float] = 100.0

_SEVERITIES: Final[frozenset[str]] = frozenset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})
_SUBJECT_ID: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,63}")
_VIOLATION_CODE: Final[re.Pattern[str]] = re.compile(r"[A-Z][A-Z0-9_]{0,47}")


def _require_subject_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValidationFailure(
            "subject_id must be a non-empty string",
            {"field": "subject_id", "value_type": type(value).__name__},
        )
    if _SUBJECT_ID.fullmatch(value) is None:
        raise ValidationFailure(
            "subject_id must be 1-64 characters of letters, digits, '_', '.', ':', '@' or '-'"
            " and start with a letter or digit",
            {"field": "subject_id", "length": len(value)},
        )
    return value


def _require_kind(value: SubjectKind | str) -> SubjectKind:
    if isinstance(value, SubjectKind):
        return value
    if not isinstance(value, str):
        raise ValidationFailure(
            "subject_kind must be a string or SubjectKind",
            {"field": "subject_kind", "value_type": type(value).__name__},
        )
    try:
        return SubjectKind(value)
    except ValueError as exc:
        raise ValidationFailure(
            "subject_kind must be one of sender, model or adapter",
            {"field": "subject_kind", "value": value},
        ) from exc


def _require_severity(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValidationFailure(
            "severity must be a non-empty string",
            {"field": "severity", "value_type": type(value).__name__},
        )
    normalised = value.upper()
    if normalised not in _SEVERITIES:
        raise ValidationFailure(
            "severity must be one of LOW, MEDIUM, HIGH or CRITICAL",
            {"field": "severity", "value": value},
        )
    return normalised


def _require_violation_code(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValidationFailure(
            "violation code must be a non-empty string",
            {"field": "code", "value_type": type(value).__name__},
        )
    if _VIOLATION_CODE.fullmatch(value) is None:
        raise ValidationFailure(
            "violation code must be an uppercase machine code of 1-48 characters",
            {"field": "code", "length": len(value)},
        )
    return value


def _require_weight(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            "weight must be a number",
            {"field": "weight", "value_type": type(value).__name__},
        )
    weight = float(value)
    if not math.isfinite(weight) or weight <= 0.0 or weight > _MAX_SUCCESS_WEIGHT:
        raise ValidationFailure(
            f"weight must be a finite number in (0, {_MAX_SUCCESS_WEIGHT:g}]",
            {"field": "weight", "value": weight},
        )
    return weight


def _score_micro(score: float) -> int:
    """Return ``score`` as scaled integer micro-units (identity payloads forbid floats)."""
    return round(score * _MICRO)


def _compact_json(value: object) -> str:
    """Return deterministic compact JSON, matching the event repository's normalisation."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _decayed_score(score: float, updated_at: datetime, now: datetime) -> float:
    """Return ``score`` moved toward :data:`DECAY_TARGET` by ``DECAY_PER_DAY`` per elapsed day."""
    elapsed_days = (now - updated_at).total_seconds() / _SECONDS_PER_DAY
    if elapsed_days <= 0.0:
        return score
    step = DECAY_PER_DAY * elapsed_days
    if score > DECAY_TARGET:
        return quantize_score(max(DECAY_TARGET, score - step))
    if score < DECAY_TARGET:
        return quantize_score(min(DECAY_TARGET, score + step))
    return score


class TrustScorer:
    """Score, posture and evidence for every trust subject.

    Args:
        repositories: Repository container owning the database and the audit/event chains.
        clock: Injectable UTC clock; every timestamp and identifier derives from it.
    """

    __slots__ = ("_clock", "_repos")

    def __init__(self, repositories: Repositories, clock: Clock) -> None:
        self._repos = repositories
        self._clock = clock

    # ----------------------------------------------------------------------------------------------
    # Read paths
    # ----------------------------------------------------------------------------------------------

    def get(self, subject_id: str, kind: SubjectKind | str) -> TrustRecord:
        """Return the stored trust record of one subject.

        Raises:
            NotFoundError: When the subject has no trust row. An unknown subject is *not* trusted:
                use :meth:`state_for` to read the posture a caller should assume for it.
        """
        return self._repos.trust.get(_require_subject_id(subject_id), _require_kind(kind).value)

    def state_for(self, subject_id: str, kind: SubjectKind | str) -> TrustState:
        """Return the posture of one subject, mapping an unknown subject to ``probation``."""
        try:
            record = self.get(subject_id, kind)
        except NotFoundError:
            return TrustState.PROBATION
        return coerce_state(record.status)

    def list(
        self,
        status: TrustState | str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrustRecord]:
        """Return one page of trust records, most recently updated first."""
        posture = None if status is None else coerce_state(status).value
        return self._repos.trust.list(status=posture, limit=limit, offset=offset)

    def high_violation_count(
        self,
        subject_id: str,
        kind: SubjectKind | str,
    ) -> int:
        """Return the HIGH-class violations recorded for one subject inside the rolling window."""
        subject = _require_subject_id(subject_id)
        subject_kind = _require_kind(kind)
        return self._count_high_violations(subject, subject_kind, self._clock.now())

    # ----------------------------------------------------------------------------------------------
    # Write paths
    # ----------------------------------------------------------------------------------------------

    def initial(self, subject_id: str, kind: SubjectKind | str) -> TrustRecord:
        """Create the ``0.5`` / ``probation`` record of a subject, or return the existing one.

        Creation is idempotent and never resets an existing record: re-initialising a subject is a
        silent amnesty, and only an operator decision may change an established posture.

        Raises:
            ValidationFailure: When ``subject_id`` or ``kind`` is malformed.
            ConflictError: When a concurrent writer created the subject first (retried internally).
        """
        subject = _require_subject_id(subject_id)
        subject_kind = _require_kind(kind)
        return self._retry(
            lambda: self._initial_once(subject, subject_kind),
        )

    def record_success(
        self,
        subject_id: str,
        kind: SubjectKind | str,
        weight: float = 1.0,
    ) -> TrustRecord:
        """Reward one successful interaction and return the updated record.

        Args:
            subject_id: Subject whose behaviour was observed.
            kind: Kind of subject.
            weight: Evidence weight in ``(0, 100]``; one unit adds :data:`SUCCESS_INCREMENT`.

        Raises:
            ValidationFailure: When an input is malformed.
            ConflictError: When the record kept changing under three consecutive attempts.
        """
        subject = _require_subject_id(subject_id)
        subject_kind = _require_kind(kind)
        evidence_weight = _require_weight(weight)
        return self._retry(
            lambda: self._success_once(subject, subject_kind, evidence_weight),
        )

    def record_violation(
        self,
        subject_id: str,
        kind: SubjectKind | str,
        severity: str,
        code: str,
    ) -> TrustRecord:
        """Price one violation, record its evidence and return the updated record.

        Three HIGH-class violations inside :data:`HIGH_VIOLATION_WINDOW` quarantine the subject.

        Args:
            subject_id: Subject that violated a control.
            kind: Kind of subject.
            severity: ``LOW``, ``MEDIUM``, ``HIGH`` or ``CRITICAL``.
            code: Stable machine code of the violation (for example ``REPLAY_DETECTED``).

        Raises:
            ValidationFailure: When an input is malformed.
            ConflictError: When the record kept changing under three consecutive attempts.
            IntegrityError: When the event chain cannot be extended consistently.
        """
        subject = _require_subject_id(subject_id)
        subject_kind = _require_kind(kind)
        priced = _require_severity(severity)
        violation_code = _require_violation_code(code)
        return self._retry(
            lambda: self._violation_once(subject, subject_kind, priced, violation_code),
        )

    def apply_decay(self, subject_id: str, kind: SubjectKind | str) -> TrustRecord:
        """Apply time decay toward the neutral score and return the record.

        A record that has not aged (or is already neutral) is returned unchanged without writing.

        Raises:
            NotFoundError: When the subject has no trust row.
            ConflictError: When the record kept changing under three consecutive attempts.
        """
        subject = _require_subject_id(subject_id)
        subject_kind = _require_kind(kind)
        return self._retry(lambda: self._decay_once(subject, subject_kind))

    def operator_set(
        self,
        subject_id: str,
        kind: SubjectKind | str,
        *,
        score: float | None = None,
        status: TrustState | str | None = None,
        reason: TrustReason | str = TrustReason.OPERATOR_OVERRIDE,
    ) -> TrustRecord:
        """Install an explicit operator decision; the only door out of quarantine.

        The caller must already be an authenticated ``operator`` (the API role gate enforces that
        before this method is reachable) and every call is audited.

        Args:
            subject_id: Subject the decision is about.
            kind: Kind of subject.
            score: Explicit score to record; defaults to the decayed current score.
            status: Explicit posture to install; defaults to the posture implied by the score.
            reason: Operator reason code (``OPERATOR_OVERRIDE`` or ``OPERATOR_QUARANTINE``).

        Raises:
            ValidationFailure: When a decision is empty, the reason is not an operator reason, or
                ``trusted`` is requested below the trusted threshold.
            NotFoundError: Never: an unknown subject is created at the neutral score first.
            ConflictError: When the record kept changing under three consecutive attempts.
        """
        subject = _require_subject_id(subject_id)
        subject_kind = _require_kind(kind)
        reason_code = coerce_reason(reason)
        if reason_code not in (TrustReason.OPERATOR_OVERRIDE, TrustReason.OPERATOR_QUARANTINE):
            raise ValidationFailure(
                "operator decisions must carry an operator reason code",
                {"field": "reason", "value": reason_code.value},
            )
        if score is None and status is None:
            raise ValidationFailure(
                "an operator decision must set a score, a status, or both",
                {"field": "score"},
            )
        requested_score = None if score is None else normalize_score(score, field="score")
        requested_state = None if status is None else coerce_state(status)
        return self._retry(
            lambda: self._operator_once(
                subject,
                subject_kind,
                requested_score,
                requested_state,
                reason_code,
            ),
        )

    # ----------------------------------------------------------------------------------------------
    # Single-shot mutations (called inside an optimistic retry loop)
    # ----------------------------------------------------------------------------------------------

    def _initial_once(self, subject: str, kind: SubjectKind) -> TrustRecord:
        now = self._clock.now()
        with self._repos.transaction():
            current = self._load(subject, kind)
            if current is not None:
                return current
            stored = self._repos.trust.upsert(
                subject_id=subject,
                subject_kind=kind.value,
                score=TRUST_SCORE_INITIAL,
                status=TrustState.PROBATION.value,
                reason=TrustReason.INITIAL_STATE.value,
            )
            self._audit(
                subject=subject,
                kind=kind,
                previous_state=None,
                state=TrustState.PROBATION,
                reason=TrustReason.INITIAL_STATE,
                previous_score=TRUST_SCORE_INITIAL,
                score=TRUST_SCORE_INITIAL,
                version=stored.version,
                occurred_at=now,
            )
            return stored

    def _success_once(self, subject: str, kind: SubjectKind, weight: float) -> TrustRecord:
        now = self._clock.now()
        with self._repos.transaction():
            current = self._load(subject, kind)
            previous_state, previous_score = self._baseline(current, now)
            decayed = self._decayed(current, now)
            updated = quantize_score(min(TRUST_SCORE_MAX, decayed + SUCCESS_INCREMENT * weight))
            target = transition(previous_state, TrustReason.SUCCESS, updated)
            stored = self._persist(
                current,
                subject,
                kind,
                score=updated,
                state=target,
                reason=TrustReason.SUCCESS,
            )
            self._audit(
                subject=subject,
                kind=kind,
                previous_state=None if current is None else previous_state,
                state=target,
                reason=TrustReason.SUCCESS,
                previous_score=previous_score,
                score=updated,
                version=stored.version,
                occurred_at=now,
            )
            return stored

    def _violation_once(
        self,
        subject: str,
        kind: SubjectKind,
        severity: str,
        code: str,
    ) -> TrustRecord:
        now = self._clock.now()
        with self._repos.transaction():
            current = self._load(subject, kind)
            previous_state, previous_score = self._baseline(current, now)
            decayed = self._decayed(current, now)
            self._append_violation_event(
                subject=subject,
                kind=kind,
                severity=severity,
                code=code,
                score=decayed,
                occurred_at=now,
            )
            high_class = self._count_high_violations(subject, kind, now)
            reason = self._violation_reason(severity, high_class)
            updated = quantize_score(max(0.0, decayed + VIOLATION_DELTAS[severity]))
            target = transition(previous_state, reason, updated)
            stored = self._persist(
                current,
                subject,
                kind,
                score=updated,
                state=target,
                reason=reason,
            )
            self._audit(
                subject=subject,
                kind=kind,
                previous_state=None if current is None else previous_state,
                state=target,
                reason=reason,
                previous_score=previous_score,
                score=updated,
                version=stored.version,
                occurred_at=now,
            )
            return stored

    def _decay_once(self, subject: str, kind: SubjectKind) -> TrustRecord:
        now = self._clock.now()
        with self._repos.transaction():
            current = self._load(subject, kind)
            if current is None:
                raise NotFoundError(
                    "trust state not found",
                    {"subject_id": subject, "subject_kind": kind.value},
                )
            previous_state = coerce_state(current.status)
            updated = _decayed_score(current.trust_score, current.updated_at, now)
            if updated == current.trust_score:
                return current
            target = transition(previous_state, TrustReason.DECAY, updated)
            stored = self._persist(
                current,
                subject,
                kind,
                score=updated,
                state=target,
                reason=TrustReason.DECAY,
            )
            self._audit(
                subject=subject,
                kind=kind,
                previous_state=previous_state,
                state=target,
                reason=TrustReason.DECAY,
                previous_score=current.trust_score,
                score=updated,
                version=stored.version,
                occurred_at=now,
            )
            return stored

    def _operator_once(
        self,
        subject: str,
        kind: SubjectKind,
        score: float | None,
        status: TrustState | None,
        reason: TrustReason,
    ) -> TrustRecord:
        now = self._clock.now()
        with self._repos.transaction():
            current = self._load(subject, kind)
            previous_state, previous_score = self._baseline(current, now)
            decayed = self._decayed(current, now)
            recorded = decayed if score is None else quantize_score(score)
            if status is None:
                target = operator_transition(
                    previous_state,
                    state_for_score(recorded),
                    recorded,
                )
            else:
                target = operator_transition(previous_state, status, recorded)
            stored = self._persist(
                current,
                subject,
                kind,
                score=recorded,
                state=target,
                reason=reason,
            )
            self._audit(
                subject=subject,
                kind=kind,
                previous_state=None if current is None else previous_state,
                state=target,
                reason=reason,
                previous_score=previous_score,
                score=recorded,
                version=stored.version,
                occurred_at=now,
            )
            return stored

    # ----------------------------------------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------------------------------------

    def _retry(self, operation: Callable[[], TrustRecord]) -> TrustRecord:
        """Run an additive mutation, retrying a bounded number of times on a version conflict."""
        for attempt in range(1, MAX_WRITE_ATTEMPTS + 1):
            try:
                return operation()
            except ConflictError:
                if attempt == MAX_WRITE_ATTEMPTS:
                    raise
        raise ConflictError(
            "trust update could not be applied",
            {"attempts": MAX_WRITE_ATTEMPTS},
        )

    def _load(self, subject: str, kind: SubjectKind) -> TrustRecord | None:
        try:
            return self._repos.trust.get(subject, kind.value)
        except NotFoundError:
            return None

    def _baseline(self, current: TrustRecord | None, now: datetime) -> tuple[TrustState, float]:
        if current is None:
            return TrustState.PROBATION, TRUST_SCORE_INITIAL
        return coerce_state(current.status), current.trust_score

    def _decayed(self, current: TrustRecord | None, now: datetime) -> float:
        if current is None:
            return TRUST_SCORE_INITIAL
        return _decayed_score(current.trust_score, current.updated_at, now)

    def _persist(
        self,
        current: TrustRecord | None,
        subject: str,
        kind: SubjectKind,
        *,
        score: float,
        state: TrustState,
        reason: TrustReason,
    ) -> TrustRecord:
        return self._repos.trust.upsert(
            subject_id=subject,
            subject_kind=kind.value,
            score=score,
            status=state.value,
            reason=reason.value,
            expected_version=None if current is None else current.version,
        )

    def _audit(
        self,
        *,
        subject: str,
        kind: SubjectKind,
        previous_state: TrustState | None,
        state: TrustState,
        reason: TrustReason,
        previous_score: float,
        score: float,
        version: int,
        occurred_at: datetime,
    ) -> None:
        document = {
            "subject_id": subject,
            "subject_kind": kind.value,
            "from_state": "unknown" if previous_state is None else previous_state.value,
            "to_state": state.value,
            "reason": reason.value,
            "previous_score_micro": _score_micro(previous_score),
            "score_micro": _score_micro(score),
            "version": version,
        }
        self._repos.audit.append(
            actor=AUDIT_ACTOR,
            action=AUDIT_ACTION,
            subject=subject,
            payload_hash=canonical_digest(document),
            occurred_at=occurred_at,
        )

    def _append_violation_event(
        self,
        *,
        subject: str,
        kind: SubjectKind,
        severity: str,
        code: str,
        score: float,
        occurred_at: datetime,
    ) -> None:
        request_id = str(uuid7(self._clock))
        detail = _compact_json(
            {
                "subject_id": subject,
                "subject_kind": kind.value,
                "severity": severity,
                "code": code,
                "score_micro": _score_micro(score),
            }
        )
        previous_hash = self._event_tail()
        fields: dict[str, object] = {
            "occurred_at": format_utc_instant(occurred_at),
            "severity": severity,
            "category": EVENT_CATEGORY,
            "source": EventSource.TRUST.value,
            "message_id": None,
            "policy_id": None,
            "model_id": None,
            "actor_role": _ACTOR_ROLE,
            "request_id": request_id,
            "detail_json": detail,
        }
        entry_hash = compute_event_hash(previous_hash, fields)
        self._repos.events.append(
            occurred_at=occurred_at,
            severity=severity,
            category=EVENT_CATEGORY,
            source=EventSource.TRUST,
            actor_role=_ACTOR_ROLE,
            request_id=request_id,
            detail_json=detail,
            prev_hash=previous_hash,
            entry_hash=entry_hash,
        )

    def _event_tail(self) -> str:
        events, _total = self._repos.events.list(limit=1)
        if not events:
            return AUDIT_GENESIS_HASH
        return events[0].entry_hash

    def _count_high_violations(
        self,
        subject: str,
        kind: SubjectKind,
        now: datetime,
    ) -> int:
        window_start = now - HIGH_VIOLATION_WINDOW
        found = 0
        offset = 0
        for _page in range(_MAX_EVENT_PAGES):
            events, total = self._repos.events.list(
                category=EVENT_CATEGORY,
                since=window_start,
                limit=_EVENT_PAGE_SIZE,
                offset=offset,
            )
            for event in events:
                if event.severity.value not in _HIGH_CLASS_SEVERITIES:
                    continue
                try:
                    detail = json.loads(event.detail_json)
                except ValueError:
                    continue
                if not isinstance(detail, dict):
                    continue
                if detail.get("subject_id") != subject:
                    continue
                if detail.get("subject_kind") != kind.value:
                    continue
                found += 1
                if found >= HIGH_VIOLATION_THRESHOLD:
                    return found
            offset += _EVENT_PAGE_SIZE
            if not events or offset >= total:
                break
        return found

    @staticmethod
    def _violation_reason(severity: str, high_class_count: int) -> TrustReason:
        if high_class_count >= HIGH_VIOLATION_THRESHOLD:
            return TrustReason.HIGH_VIOLATION_THRESHOLD
        if severity in _HIGH_CLASS_SEVERITIES:
            return TrustReason.HIGH_VIOLATION
        if severity == "MEDIUM":
            return TrustReason.MEDIUM_VIOLATION
        return TrustReason.LOW_VIOLATION
