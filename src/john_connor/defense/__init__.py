"""Protocol firewall, integrity verification and inbound message orchestration."""

from __future__ import annotations

from john_connor.defense.decision import (
    ALLOW_REASON_CODES,
    BLOCKING_REASON_CODES,
    DENY_BY_DEFAULT_REASON,
    Decision,
    DecisionEffect,
    ReasonCode,
)
from john_connor.defense.pipeline import (
    ACTION_PIPELINE_DECIDED,
    ACTOR_PIPELINE,
    DefenseOutcome,
    DefensePipeline,
    PayloadTensorError,
    decode_payload_tensor,
    validate_tensor_declaration,
)
from john_connor.defense.verifier import (
    ACTOR_VERIFIER,
    MAX_LATENT_PAYLOAD_BYTES,
    IntegrityVerifier,
    KeyResolver,
    NonceCacheLike,
    RejectionMeta,
    VerificationResult,
    VerificationStage,
    rejection_meta,
)

__all__ = [
    "ACTION_PIPELINE_DECIDED",
    "ACTOR_PIPELINE",
    "ACTOR_VERIFIER",
    "ALLOW_REASON_CODES",
    "BLOCKING_REASON_CODES",
    "DENY_BY_DEFAULT_REASON",
    "MAX_LATENT_PAYLOAD_BYTES",
    "Decision",
    "DecisionEffect",
    "DefenseOutcome",
    "DefensePipeline",
    "IntegrityVerifier",
    "KeyResolver",
    "NonceCacheLike",
    "PayloadTensorError",
    "ReasonCode",
    "RejectionMeta",
    "VerificationResult",
    "VerificationStage",
    "decode_payload_tensor",
    "rejection_meta",
    "validate_tensor_declaration",
]
