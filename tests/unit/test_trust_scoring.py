"""Unit tests for trust scoring, transitions, decay and audited quarantine (JC-073 / AC-30).

The suite exercises the real scorer over a real migrated SQLite database and a frozen clock, so
every assertion is about persisted evidence rather than in-memory bookkeeping:

* a new subject is ``0.5`` / ``probation`` and re-initialising it never resets history;
* success accrues at ``0.02`` per unit and is capped at ``1.0``;
* each severity has a fixed price (``LOW`` ``-0.02``, ``MEDIUM`` ``-0.08``, ``HIGH`` ``-0.20``);
* three HIGH-class violations inside 30 days quarantine the subject, and the audit chain records
  every transition with a digest a verifier can recompute;
* time decay pulls the score toward ``0.5`` from both sides, and a quarantined subject cannot
  recover by behaving well - only an explicit operator decision restores it;
* a version conflict is retried a bounded number of times and then surfaced.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from john_connor.core.clock import FixedClock
from john_connor.core.errors import ConflictError, NotFoundError, ValidationFailure
from john_connor.core.hashing import canonical_digest
from john_connor.defense.decision import DecisionEffect, ReasonCode
from john_connor.policy.defaults import baseline_rules
from john_connor.policy.engine import PolicyEngine
from john_connor.policy.rules import PolicyRequest
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories, TrustRepository, TrustStatus
from john_connor.trust.scoring import (
    MAX_WRITE_ATTEMPTS,
    SUCCESS_INCREMENT,
    VIOLATION_DELTAS,
    TrustScorer,
)
from john_connor.trust.states import (
    HIGH_VIOLATION_THRESHOLD,
    TRUSTED_SCORE_THRESHOLD,
    TrustReason,
    TrustState,
)

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
SUBJECT = "sender-alpha"
KIND = "sender"


@pytest.fixture
def clock() -> FixedClock:
    """A frozen UTC clock: decay and timestamps are fully deterministic."""
    return FixedClock(NOW)


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    """A file-backed, migrated database under the test's temporary directory."""
    instance = Database(tmp_path / "jc.db")
    MigrationRunner(instance).migrate()
    try:
        yield instance
    finally:
        instance.dispose()


@pytest.fixture
def repos(database: Database, clock: FixedClock) -> Repositories:
    """The typed repository container shared with the scorer."""
    return Repositories(database, clock=clock)


@pytest.fixture
def scorer(repos: Repositories, clock: FixedClock) -> TrustScorer:
    """The production scorer over the real repositories."""
    return TrustScorer(repos, clock)


def _transition_document(
    *,
    from_state: str,
    to_state: str,
    reason: str,
    previous_score: float,
    score: float,
    version: int,
    subject: str = SUBJECT,
) -> dict[str, object]:
    return {
        "subject_id": subject,
        "subject_kind": KIND,
        "from_state": from_state,
        "to_state": to_state,
        "reason": reason,
        "previous_score_micro": round(previous_score * 1_000_000),
        "score_micro": round(score * 1_000_000),
        "version": version,
    }


def test_initial_is_probation_and_idempotent(scorer: TrustScorer, repos: Repositories) -> None:
    record = scorer.initial(SUBJECT, KIND)

    assert record.trust_score == 0.5
    assert record.status is TrustStatus.PROBATION
    assert record.version == 1
    assert record.reason == TrustReason.INITIAL_STATE.value

    again = scorer.initial(SUBJECT, KIND)
    assert again == record
    assert again.version == 1

    chain = repos.audit.verify_chain()
    assert chain.valid is True
    assert chain.entries == 1


def test_unknown_subject_reads_as_probation(scorer: TrustScorer) -> None:
    assert scorer.state_for("nobody", "sender") is TrustState.PROBATION
    with pytest.raises(NotFoundError):
        scorer.get("nobody", "sender")


def test_success_accrues_and_is_capped_at_one(scorer: TrustScorer) -> None:
    scorer.initial(SUBJECT, KIND)
    record = scorer.record_success(SUBJECT, KIND)

    assert record.trust_score == pytest.approx(0.5 + SUCCESS_INCREMENT)
    assert record.version == 2
    assert record.status is TrustStatus.PROBATION

    for _attempt in range(40):
        record = scorer.record_success(SUBJECT, KIND)

    assert record.trust_score == 1.0
    assert record.status is TrustStatus.TRUSTED
    assert record.trust_score >= TRUSTED_SCORE_THRESHOLD


@pytest.mark.parametrize(
    ("severity", "expected", "expected_reason"),
    [
        ("LOW", 0.5 + VIOLATION_DELTAS["LOW"], TrustReason.LOW_VIOLATION),
        ("MEDIUM", 0.5 + VIOLATION_DELTAS["MEDIUM"], TrustReason.MEDIUM_VIOLATION),
        ("HIGH", 0.5 + VIOLATION_DELTAS["HIGH"], TrustReason.HIGH_VIOLATION),
        ("CRITICAL", 0.5 + VIOLATION_DELTAS["CRITICAL"], TrustReason.HIGH_VIOLATION),
    ],
)
def test_violation_severity_deltas(
    scorer: TrustScorer,
    severity: str,
    expected: float,
    expected_reason: TrustReason,
) -> None:
    scorer.initial(SUBJECT, KIND)
    record = scorer.record_violation(SUBJECT, KIND, severity, "POLICY_BYPASS")

    assert record.trust_score == pytest.approx(expected)
    assert record.status is TrustStatus.PROBATION
    assert record.reason == expected_reason.value


def test_score_never_goes_negative(scorer: TrustScorer) -> None:
    scorer.initial(SUBJECT, KIND)
    for _attempt in range(5):
        record = scorer.record_violation(SUBJECT, KIND, "HIGH", "REPLAY_DETECTED")

    assert record.trust_score == 0.0
    assert record.status is TrustStatus.QUARANTINED


def test_three_violations_quarantine_and_audit(
    scorer: TrustScorer,
    repos: Repositories,
    clock: FixedClock,
) -> None:
    """AC-30: three HIGH violations quarantine, deny by policy, and audit every transition."""
    scorer.initial(SUBJECT, KIND)

    first = scorer.record_violation(SUBJECT, KIND, "HIGH", "REPLAY_DETECTED")
    assert first.status is TrustStatus.PROBATION
    assert first.trust_score == pytest.approx(0.30)

    second = scorer.record_violation(SUBJECT, KIND, "HIGH", "SIGNATURE_INVALID")
    assert second.status is TrustStatus.PROBATION
    assert second.trust_score == pytest.approx(0.10)

    third = scorer.record_violation(SUBJECT, KIND, "HIGH", "PAYLOAD_HASH_MISMATCH")
    assert third.status is TrustStatus.QUARANTINED
    assert third.reason == TrustReason.HIGH_VIOLATION_THRESHOLD.value
    assert third.trust_score == 0.0
    assert third.version == 4

    assert scorer.state_for(SUBJECT, KIND) is TrustState.QUARANTINED
    assert scorer.high_violation_count(SUBJECT, KIND) == HIGH_VIOLATION_THRESHOLD

    # The audit chain holds one entry per mutation, in causal order, and the quarantine entry is
    # reproducible: the stored payload digest matches the canonical transition document.
    entries = repos.audit.list_entries()
    assert [entry.seq for entry in entries] == [1, 2, 3, 4]
    assert all(entry.action == "TRUST_TRANSITION" for entry in entries)
    assert all(entry.subject == SUBJECT for entry in entries)
    assert repos.audit.verify_chain().valid is True

    expected = _transition_document(
        from_state=TrustState.PROBATION.value,
        to_state=TrustState.QUARANTINED.value,
        reason=TrustReason.HIGH_VIOLATION_THRESHOLD.value,
        previous_score=second.trust_score,
        score=third.trust_score,
        version=third.version,
    )
    assert entries[-1].payload_hash == canonical_digest(expected)

    # Quarantine is enforced by policy before any rule is consulted, allow rules included.
    engine = PolicyEngine(baseline_rules())
    request = PolicyRequest(
        actor_role="operator",
        subject_id=SUBJECT,
        subject_kind=KIND,
        action="message.deliver",
        trust_status=scorer.state_for(SUBJECT, KIND),
        evaluated_at=clock.now(),
    )
    decision = engine.evaluate(request)
    assert decision.effect is DecisionEffect.DENY
    assert decision.reason_code is ReasonCode.TRUST_QUARANTINED
    assert "SUBJECT_QUARANTINED" in decision.explanation

    assert clock.now() == NOW


def test_high_violations_outside_the_window_do_not_quarantine(
    scorer: TrustScorer,
    clock: FixedClock,
) -> None:
    scorer.initial(SUBJECT, KIND)
    scorer.record_violation(SUBJECT, KIND, "HIGH", "REPLAY_DETECTED")
    scorer.record_violation(SUBJECT, KIND, "HIGH", "REPLAY_DETECTED")

    clock.tick(timedelta(days=31).total_seconds())
    record = scorer.record_violation(SUBJECT, KIND, "HIGH", "REPLAY_DETECTED")

    assert record.status is TrustStatus.PROBATION
    assert record.reason == TrustReason.HIGH_VIOLATION.value
    assert scorer.high_violation_count(SUBJECT, KIND) == 1


def test_decay_converges_from_above_and_below(scorer: TrustScorer, clock: FixedClock) -> None:
    scorer.initial(SUBJECT, KIND)
    for _attempt in range(25):
        record = scorer.record_success(SUBJECT, KIND)
    assert record.trust_score == 1.0

    clock.tick(timedelta(days=20).total_seconds())
    decayed = scorer.apply_decay(SUBJECT, KIND)
    assert decayed.trust_score == pytest.approx(0.8)
    assert decayed.reason == TrustReason.DECAY.value
    assert decayed.status is TrustStatus.TRUSTED

    scorer.initial("sender-beta", KIND)
    scorer.record_violation("sender-beta", KIND, "MEDIUM", "POLICY_BYPASS")
    scorer.record_violation("sender-beta", KIND, "MEDIUM", "POLICY_BYPASS")
    clock.tick(timedelta(days=10).total_seconds())

    raised = scorer.apply_decay("sender-beta", KIND)
    assert raised.trust_score == pytest.approx(0.34 + 0.10)
    assert raised.status is TrustStatus.PROBATION


def test_decay_is_a_no_op_without_elapsed_time(scorer: TrustScorer) -> None:
    record = scorer.initial(SUBJECT, KIND)
    unchanged = scorer.apply_decay(SUBJECT, KIND)

    assert unchanged == record


def test_quarantined_subject_cannot_self_heal(scorer: TrustScorer, clock: FixedClock) -> None:
    scorer.initial(SUBJECT, KIND)
    for _attempt in range(HIGH_VIOLATION_THRESHOLD):
        scorer.record_violation(SUBJECT, KIND, "HIGH", "REPLAY_DETECTED")
    assert scorer.state_for(SUBJECT, KIND) is TrustState.QUARANTINED

    clock.tick(timedelta(days=365).total_seconds())
    rewarded = scorer.record_success(SUBJECT, KIND, weight=100.0)

    assert rewarded.trust_score == 1.0
    assert rewarded.status is TrustStatus.QUARANTINED
    assert scorer.apply_decay(SUBJECT, KIND).status is TrustStatus.QUARANTINED


def test_operator_decision_is_the_only_exit(scorer: TrustScorer) -> None:
    scorer.initial(SUBJECT, KIND)
    for _attempt in range(HIGH_VIOLATION_THRESHOLD):
        scorer.record_violation(SUBJECT, KIND, "HIGH", "REPLAY_DETECTED")
    assert scorer.state_for(SUBJECT, KIND) is TrustState.QUARANTINED

    with pytest.raises(ValidationFailure):
        scorer.operator_set(SUBJECT, KIND, status=TrustState.TRUSTED)

    restored = scorer.operator_set(SUBJECT, KIND, score=0.9, status=TrustState.TRUSTED)
    assert restored.status is TrustStatus.TRUSTED
    assert restored.trust_score == 0.9
    assert restored.reason == TrustReason.OPERATOR_OVERRIDE.value

    with pytest.raises(ValidationFailure):
        scorer.operator_set(SUBJECT, KIND)
    with pytest.raises(ValidationFailure):
        scorer.operator_set(SUBJECT, KIND, score=0.9, reason=TrustReason.SUCCESS)


def test_operator_can_quarantine_a_trusted_subject(scorer: TrustScorer) -> None:
    scorer.initial(SUBJECT, KIND)
    scorer.operator_set(SUBJECT, KIND, score=0.95, status=TrustState.TRUSTED)

    decision = scorer.operator_set(
        SUBJECT,
        KIND,
        status=TrustState.QUARANTINED,
        reason=TrustReason.OPERATOR_QUARANTINE,
    )

    assert decision.status is TrustStatus.QUARANTINED
    assert decision.reason == TrustReason.OPERATOR_QUARANTINE.value


def test_version_conflicts_are_retried_then_surfaced(
    scorer: TrustScorer,
    repos: Repositories,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scorer.initial(SUBJECT, KIND)
    calls: list[int] = []
    original = TrustRepository.upsert

    def conflict(*_args: object, **_kwargs: object) -> None:
        calls.append(len(calls) + 1)
        raise ConflictError("simulated concurrent writer")

    monkeypatch.setattr(TrustRepository, "upsert", conflict)
    try:
        with pytest.raises(ConflictError):
            scorer.record_success(SUBJECT, KIND)
    finally:
        monkeypatch.setattr(TrustRepository, "upsert", original)

    assert len(calls) == MAX_WRITE_ATTEMPTS
    assert repos.trust.get(SUBJECT, KIND).version == 1


def test_list_filters_by_posture(scorer: TrustScorer) -> None:
    scorer.initial("sender-alpha", "sender")
    scorer.initial("sender-beta", "sender")
    scorer.operator_set("sender-beta", "sender", score=0.9, status=TrustState.TRUSTED)
    scorer.initial("adapter-alpha", "adapter")

    trusted = scorer.list(status=TrustState.TRUSTED)
    assert [record.subject_id for record in trusted] == ["sender-beta"]

    all_records = scorer.list()
    assert {record.subject_id for record in all_records} == {
        "sender-alpha",
        "sender-beta",
        "adapter-alpha",
    }


@pytest.mark.parametrize(
    ("subject", "kind", "severity", "code"),
    [
        ("bad subject", KIND, "HIGH", "REPLAY_DETECTED"),
        (SUBJECT, "robot", "HIGH", "REPLAY_DETECTED"),
        (SUBJECT, KIND, "SEVERE", "REPLAY_DETECTED"),
        (SUBJECT, KIND, "HIGH", "bad code"),
    ],
)
def test_invalid_identifiers_and_severities_are_rejected(
    scorer: TrustScorer,
    subject: str,
    kind: str,
    severity: str,
    code: str,
) -> None:
    with pytest.raises(ValidationFailure):
        scorer.record_violation(subject, kind, severity, code)


@pytest.mark.parametrize("weight", [0.0, -1.0, float("nan"), float("inf"), 1_000.0])
def test_invalid_success_weight_is_rejected(scorer: TrustScorer, weight: float) -> None:
    scorer.initial(SUBJECT, KIND)
    with pytest.raises(ValidationFailure):
        scorer.record_success(SUBJECT, KIND, weight=weight)


def test_violation_evidence_is_hash_chained(scorer: TrustScorer, repos: Repositories) -> None:
    scorer.initial(SUBJECT, KIND)
    scorer.record_violation(SUBJECT, KIND, "MEDIUM", "POLICY_BYPASS")

    events, total = repos.events.list(category="TRUST_VIOLATION")
    assert total == 1
    event = events[0]
    assert event.severity.value == "MEDIUM"
    assert event.source.value == "trust"
    assert event.actor_role == "system"
    assert "POLICY_BYPASS" in event.detail_json
    assert event.prev_hash == "0" * 64
