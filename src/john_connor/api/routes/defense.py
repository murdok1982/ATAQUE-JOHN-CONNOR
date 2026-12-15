"""Defense engine endpoints: events, trust postures and declarative policies."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, status

from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.common import ErrorEnvelope, Meta
from john_connor.api.schemas.defense import (
    EventListResponse,
    EventQuery,
    EventResponse,
    PolicyCreateRequest,
    PolicyDecisionResponse,
    PolicyDryRunRequest,
    PolicyListResponse,
    PolicyResponse,
    PolicyUpdateRequest,
    TrustListResponse,
    TrustQuery,
    TrustResponse,
    TrustUpdateRequest,
)
from john_connor.bootstrap import ServiceContainer
from john_connor.core.hashing import sha256_text
from john_connor.policy.engine import PolicyEngine
from john_connor.trust.scoring import TrustScorer
from john_connor.trust.states import TrustReason

__all__ = ["router"]

router = APIRouter(tags=["defense"])

_FORBIDDEN = {
    "model": ErrorEnvelope,
    "description": "Capability label cannot perform this operation.",
}
_NOT_FOUND = {"model": ErrorEnvelope, "description": "No such policy."}
_UNPROCESSABLE = {"model": ErrorEnvelope, "description": "Invalid filters, rule body or decision."}


@router.get(
    "/defense/events",
    response_model=EventListResponse,
    responses={status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE},
    summary="List append-only security events, newest first (auditor).",
)
def list_events(
    container: Annotated[ServiceContainer, Depends(get_container)],
    query: Annotated[EventQuery, Query()],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> EventListResponse:
    records, total = container.repositories.events.list(
        severity=query.severity,
        category=query.category,
        since=query.since,
        limit=query.limit,
        offset=query.offset,
    )
    return EventListResponse(
        data=[EventResponse.from_event(record) for record in records],
        meta=Meta(total=total, limit=query.limit, offset=query.offset),
    )


@router.get(
    "/defense/trust",
    response_model=TrustListResponse,
    responses={status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE},
    summary="List trust postures (auditor).",
)
def list_trust(
    container: Annotated[ServiceContainer, Depends(get_container)],
    query: Annotated[TrustQuery, Query()],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> TrustListResponse:
    records = container.repositories.trust.list(
        status=query.status,
        limit=query.limit,
        offset=query.offset,
    )
    return TrustListResponse(data=[TrustResponse.from_record(record) for record in records])


@router.patch(
    "/defense/trust/{subject_id}",
    response_model=TrustResponse,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Install an explicit, audited operator trust decision (operator).",
)
def update_trust(
    subject_id: Annotated[
        str,
        Path(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@-]{0,63}$"),
    ],
    body: TrustUpdateRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.OPERATOR))],
) -> TrustResponse:
    scorer = TrustScorer(container.repositories, container.clock)
    reason_value: str = (
        body.reason
        if body.reason is not None
        else (
            TrustReason.OPERATOR_QUARANTINE.value
            if body.status == "quarantined"
            else TrustReason.OPERATOR_OVERRIDE.value
        )
    )
    record = scorer.operator_set(
        subject_id,
        "sender",
        score=body.score,
        status=body.status,
        reason=reason_value,
    )
    return TrustResponse.from_record(record)


@router.get(
    "/defense/policies",
    response_model=PolicyListResponse,
    summary="List all persisted declarative policy rules (auditor).",
)
def list_policies(
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> PolicyListResponse:
    records = container.repositories.policies.list_all()
    return PolicyListResponse(data=[PolicyResponse.from_record(record) for record in records])


@router.post(
    "/defense/policies",
    response_model=PolicyResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_409_CONFLICT: {
            "model": ErrorEnvelope,
            "description": "A policy with the same name and version already exists.",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Create one inert declarative policy rule (operator).",
)
def create_policy(
    body: PolicyCreateRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    role: Annotated[Role, Depends(require_role(Role.OPERATOR))],
) -> PolicyResponse:
    rule = body.to_rule()
    with container.repositories.transaction():
        record = container.repositories.policies.create(
            name=rule.name,
            version=rule.version,
            priority=rule.priority,
            effect=rule.effect.value,
            match=json.loads(json.dumps(dict(rule.match))),
            conditions=json.loads(json.dumps(dict(rule.conditions))),
            enabled=rule.enabled,
        )
        container.repositories.audit.append(
            actor=f"api.{role.value}",
            action="POLICY_CREATED",
            subject=record.id,
            payload_hash=sha256_text(f"{record.id}:{record.version}:{record.priority}"),
            occurred_at=container.clock.now(),
        )
    return PolicyResponse.from_record(record)


@router.patch(
    "/defense/policies/{policy_id}",
    response_model=PolicyResponse,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Enable or disable one policy rule (operator).",
)
def update_policy(
    policy_id: Annotated[str, Path(min_length=36, max_length=36)],
    body: PolicyUpdateRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    role: Annotated[Role, Depends(require_role(Role.OPERATOR))],
) -> PolicyResponse:
    with container.repositories.transaction():
        record = container.repositories.policies.set_enabled(policy_id, body.enabled)
        container.repositories.audit.append(
            actor=f"api.{role.value}",
            action="POLICY_UPDATED",
            subject=record.id,
            payload_hash=sha256_text(f"{record.id}:{record.enabled}:{record.version}"),
            occurred_at=container.clock.now(),
        )
    return PolicyResponse.from_record(record)


@router.post(
    "/defense/policies/evaluate",
    response_model=PolicyDecisionResponse,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Evaluate a candidate request against current rules without side effects (operator).",
)
def evaluate_policies(
    body: PolicyDryRunRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.OPERATOR))],
) -> PolicyDecisionResponse:
    engine = PolicyEngine.load_from_rows(container.repositories.policies.list_enabled())
    decision = engine.dry_run(body.request)
    return PolicyDecisionResponse(
        effect=decision.effect.value,
        reason_code=decision.reason_code.value,
        explanation=decision.explanation,
        matched_rule=decision.matched_rule_id,
        score=decision.score,
        decided_at=decision.decided_at,
    )
