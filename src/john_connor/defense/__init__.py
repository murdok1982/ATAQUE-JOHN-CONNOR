"""Protocol firewall, integrity verification and inbound message orchestration.

Pipeline symbols are resolved lazily so importing :mod:`john_connor.defense.decision` from the
policy layer does not drag the pipeline (and its policy import) into a circular package init.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from john_connor.defense.decision import (
    ALLOW_REASON_CODES,
    BLOCKING_REASON_CODES,
    DENY_BY_DEFAULT_REASON,
    Decision,
    DecisionEffect,
    ReasonCode,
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

if TYPE_CHECKING:
    from john_connor.defense.pipeline import (
        ACTION_PIPELINE_DECIDED as ACTION_PIPELINE_DECIDED,
    )
    from john_connor.defense.pipeline import (
        ACTOR_PIPELINE as ACTOR_PIPELINE,
    )
    from john_connor.defense.pipeline import (
        DefenseOutcome as DefenseOutcome,
    )
    from john_connor.defense.pipeline import (
        DefensePipeline as DefensePipeline,
    )
    from john_connor.defense.pipeline import (
        PayloadTensorError as PayloadTensorError,
    )
    from john_connor.defense.pipeline import (
        decode_payload_tensor as decode_payload_tensor,
    )
    from john_connor.defense.pipeline import (
        validate_tensor_declaration as validate_tensor_declaration,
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

_PIPELINE_EXPORTS: Final[frozenset[str]] = frozenset(
    {
        "ACTION_PIPELINE_DECIDED",
        "ACTOR_PIPELINE",
        "DefenseOutcome",
        "DefensePipeline",
        "PayloadTensorError",
        "decode_payload_tensor",
        "validate_tensor_declaration",
    }
)


def __getattr__(name: str) -> Any:
    """Resolve pipeline exports lazily on first access."""
    if name in _PIPELINE_EXPORTS:
        from john_connor.defense import pipeline  # noqa: PLC0415 - lazy to avoid policy cycle

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
