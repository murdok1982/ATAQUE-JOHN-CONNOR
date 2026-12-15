"""Inbound JCLP defense pipeline (``ARCHITECTURE.md §2.4`` steps 11-24).

The pipeline is the only seam that composes verification, recipient binding, external
authorization, anomaly narrowing and evidence. It never mutates policy or trust rows: those are
governance state written by an operator surface, not by the component that judges a message
(``SECURITY_MODEL.md`` T-07). The pipeline writes exactly one ``audit_chain`` entry per outcome and,
for every post-verification denial, exactly one ``security_events`` row inside the same transaction.

Ordering is deterministic and fail-closed:

1. :class:`~john_connor.defense.verifier.IntegrityVerifier` runs structure -> freshness -> integrity
   -> signature. A denial stops here; no payload header or tensor is parsed.
2. Sender and recipient models must be registered and bound to the envelope identities; the models
   must be representation-compatible and a declared adapter must belong to the same pair.
3. The payload is decoded by a header-first parser that checks rank, dimensions, dtype, element
   count (int64 overflow and the 2,000,000-element cap), offsets and length against the signed
   schema *before* materialising the NumPy view.
4. Policy is evaluated once on externally derived facts (never on envelope claims) without the
   anomaly score. A denial never reaches the anomaly gate.
5. If allowed, the payload rows are scored against the recipient reference distribution; the
   bounded score is fed back as a **narrowing only** signal to the policy engine.
6. The final decision and its evidence are returned; the caller owns delivery/decoding.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final, Protocol

import numpy as np
import numpy.typing as npt

from john_connor.anomaly_detection.features import (
    FEATURE_NAMES,
    ReferenceModel,
    extract_features,
    raw_contributions,
)
from john_connor.anomaly_detection.reference import (
    ReferenceAnomalyDetector,
    score_against,
)
from john_connor.core.clock import Clock
from john_connor.core.errors import (
    JCError,
    Severity,
    ValidationFailure,
)
from john_connor.core.hashing import sha256_text
from john_connor.defense.decision import Decision, ReasonCode
from john_connor.defense.verifier import (
    MAX_LATENT_PAYLOAD_BYTES,
    IntegrityVerifier,
    VerificationResult,
)
from john_connor.forensics.events import (
    EventRepositories,
    SecurityEventDraft,
    append_event,
)
from john_connor.models.compatibility import assess_compatibility
from john_connor.models.entities import require_utc_datetime
from john_connor.models.fingerprint import TensorDosGuardError
from john_connor.policy.engine import PolicyEngine
from john_connor.policy.rules import PolicyRequest
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.envelope import (
    MAX_ENVELOPE_TENSOR_ELEMENTS,
    JCLPEnvelope,
    TensorSchema,
)
from john_connor.trust.states import SubjectKind, TrustState

__all__ = [
    "ACTION_PIPELINE_DECIDED",
    "ACTOR_PIPELINE",
    "DefenseOutcome",
    "DefensePipeline",
    "PayloadTensorError",
    "PipelineRepositories",
    "decode_payload_tensor",
    "validate_tensor_declaration",
]

ACTOR_PIPELINE: Final[str] = "system:pipeline"
ACTION_PIPELINE_DECIDED: Final[str] = "MESSAGE_DECIDED"

_HEADER_LENGTH_BYTES: Final[int] = 8
_MAX_HEADER_BYTES: Final[int] = 64 * 1024
_MIN_HEADER_BYTES: Final[int] = 2
_MAX_TENSOR_NAME_LENGTH: Final[int] = 128
_OFFSET_FIELD_COUNT: Final[int] = 2
_MAX_RANK: Final[int] = 4
_MAX_DIM: Final[int] = 1_000_000
_MAX_INT64: Final[int] = 2**63 - 1
_DTYPE_ITEMSIZE: Final[Mapping[str, int]] = {"float32": 4, "F32": 4}
_TENSOR_NAME: Final[str] = "values"


class PayloadTensorError(ValidationFailure):
    """The payload tensor failed pre-allocation validation."""

    code = "jc.pipeline.payload_tensor_invalid"
    http_status = 422
    title = "Invalid Payload Tensor"


class PipelineRepositories(EventRepositories, Protocol):
    """Repository surface used by :class:`DefensePipeline`."""

    @property
    def models(self) -> Any: ...

    @property
    def adapters(self) -> Any: ...

    @property
    def policies(self) -> Any: ...

    @property
    def trust(self) -> Any: ...

    @property
    def audit(self) -> Any: ...


@dataclass(frozen=True, slots=True)
class DefenseOutcome:
    """The complete, immutable result of one inbound pipeline evaluation."""

    decision: Decision
    request_id: str
    verification: VerificationResult
    trust_state: TrustState
    anomaly_score: float | None
    anomaly_attribution: tuple[tuple[str, float], ...]
    audit_seq: int
    audit_entry_hash: str
    event_ids: tuple[str, ...]
    tensor_shape: tuple[int, ...] | None

    @property
    def allowed(self) -> bool:
        """Whether the message passed every gate and may proceed to delivery."""
        return self.decision.is_allowed


def validate_tensor_declaration(
    shape: Sequence[object],
    dtype: object,
    *,
    payload_bytes: int | None = None,
) -> tuple[int, ...]:
    """Validate a tensor declaration before any allocation.

    Enforces rank <= 4, positive dimensions <= 1,000,000, no Python-int overflow, element count
    <= :data:`MAX_ENVELOPE_TENSOR_ELEMENTS` (2,000,000) and the 4 MiB payload ceiling.

    Raises:
        TensorDosGuardError: On a resource-bound violation (reason ``TENSOR_DOS_GUARD``).
        PayloadTensorError: On a malformed declaration.
    """
    if not isinstance(shape, Sequence) or isinstance(shape, (str, bytes, bytearray)):
        raise PayloadTensorError("tensor shape must be a sequence", {"field": "shape"})
    if not 1 <= len(shape) <= _MAX_RANK:
        _dos("tensor rank is outside [1, 4]", {"rank": len(shape), "max_rank": _MAX_RANK})
    dimensions: list[int] = []
    elements = 1
    for index, raw in enumerate(shape):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise PayloadTensorError(
                "tensor dimensions must be integers",
                {"field": "shape", "index": index},
            )
        if raw < 1 or raw > _MAX_DIM:
            _dos(
                "tensor dimension is outside the permitted range",
                {"index": index, "dimension": raw, "max_dim": _MAX_DIM},
            )
        if elements > _MAX_INT64 // raw:
            _dos(
                "tensor element count overflows int64",
                {"overflow": True, "index": index},
            )
        elements *= raw
        dimensions.append(raw)
    if elements > MAX_ENVELOPE_TENSOR_ELEMENTS:
        _dos(
            "tensor element count exceeds the pre-allocation cap",
            {"element_count": elements, "max_elements": MAX_ENVELOPE_TENSOR_ELEMENTS},
        )
    if dtype not in _DTYPE_ITEMSIZE:
        raise PayloadTensorError(
            "only float32 payload tensors are supported by the pipeline",
            {"field": "dtype", "dtype": str(dtype)[:32]},
        )
    required = elements * _DTYPE_ITEMSIZE[str(dtype)]
    if payload_bytes is not None:
        if (
            isinstance(payload_bytes, bool)
            or not isinstance(payload_bytes, int)
            or payload_bytes < 0
        ):
            raise PayloadTensorError("payload_bytes must be a non-negative integer")
        if payload_bytes > MAX_LATENT_PAYLOAD_BYTES:
            _dos(
                "payload exceeds the latent payload ceiling",
                {"payload_bytes": payload_bytes, "max_bytes": MAX_LATENT_PAYLOAD_BYTES},
            )
        if payload_bytes < required:
            raise PayloadTensorError(
                "payload is shorter than the declared tensor",
                {"payload_bytes": payload_bytes, "required_bytes": required},
            )
    return tuple(dimensions)


def _dos(message: str, details: Mapping[str, object]) -> None:
    raise TensorDosGuardError(
        message,
        {"reason": "TENSOR_DOS_GUARD", **details},
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PayloadTensorError(
                "safetensors header contains a duplicate key",
                {"key": key[:64]},
            )
        result[key] = value
    return result


def decode_payload_tensor(  # noqa: PLR0912, PLR0915 - header-first format gate
    payload: bytes,
    schema: TensorSchema,
    *,
    max_bytes: int = MAX_LATENT_PAYLOAD_BYTES,
) -> npt.NDArray[np.float32]:
    """Decode one float32 safetensors payload after header-first validation.

    Raises:
        TensorDosGuardError: On a declared or actual resource-bound violation.
        PayloadTensorError: On malformed container, unsupported dtype/encoding, non-finite data or
            schema mismatch.
    """
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise PayloadTensorError(
            "payload must be bytes-like",
            {"value_type": type(payload).__name__},
        )
    raw = bytes(payload)
    if len(raw) > max_bytes:
        _dos(
            "payload exceeds the configured ceiling",
            {"payload_bytes": len(raw), "max_bytes": max_bytes},
        )
    if schema.encoding != "safetensors":
        raise PayloadTensorError(
            "only safetensors payload encoding is accepted",
            {"encoding": schema.encoding},
        )
    if schema.dtype != "float32":
        raise PayloadTensorError(
            "only float32 payloads are accepted",
            {"dtype": schema.dtype},
        )
    expected_shape = validate_tensor_declaration(
        schema.shape,
        schema.dtype,
        payload_bytes=len(raw),
    )
    if len(raw) < _HEADER_LENGTH_BYTES:
        raise PayloadTensorError("payload is too short to contain a safetensors header")
    header_len = int.from_bytes(raw[:_HEADER_LENGTH_BYTES], "little")
    if header_len < _MIN_HEADER_BYTES or header_len > _MAX_HEADER_BYTES:
        _dos("safetensors header length exceeds the bound", {"header_bytes": header_len})
    if _HEADER_LENGTH_BYTES + header_len > len(raw):
        raise PayloadTensorError("safetensors header extends past the payload")
    try:
        header = json.loads(
            raw[_HEADER_LENGTH_BYTES : _HEADER_LENGTH_BYTES + header_len].decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except PayloadTensorError:
        raise
    except (UnicodeDecodeError, ValueError) as exc:
        raise PayloadTensorError("safetensors header is not valid UTF-8 JSON") from exc
    if not isinstance(header, dict):
        raise PayloadTensorError("safetensors header must be a JSON object")
    tensors = {name: value for name, value in header.items() if name != "__metadata__"}
    if len(tensors) != 1:
        raise PayloadTensorError(
            "payload must contain exactly one tensor",
            {"tensor_count": len(tensors)},
        )
    name, descriptor = next(iter(tensors.items()))
    if (
        not isinstance(name, str)
        or len(name) > _MAX_TENSOR_NAME_LENGTH
        or not isinstance(descriptor, dict)
    ):
        raise PayloadTensorError("malformed tensor descriptor")
    if descriptor.get("dtype") != "F32":
        raise PayloadTensorError(
            "payload tensor must use dtype F32",
            {"dtype": str(descriptor.get("dtype"))[:16]},
        )
    raw_shape = descriptor.get("shape")
    if not isinstance(raw_shape, list):
        raise PayloadTensorError("tensor descriptor has no shape array")
    actual_shape = validate_tensor_declaration(raw_shape, "float32")
    if actual_shape != expected_shape:
        raise PayloadTensorError(
            "payload tensor shape does not match the signed envelope",
            {"declared_shape": list(expected_shape), "actual_shape": list(actual_shape)},
        )
    offsets = descriptor.get("data_offsets")
    if (
        not isinstance(offsets, list)
        or len(offsets) != _OFFSET_FIELD_COUNT
        or any(isinstance(item, bool) or not isinstance(item, int) for item in offsets)
    ):
        raise PayloadTensorError("malformed data_offsets")
    start, end = offsets
    data_offset = _HEADER_LENGTH_BYTES + header_len
    data_length = len(raw) - data_offset
    expected_bytes = int(np.prod(expected_shape, dtype=np.int64)) * 4
    if start != 0 or end != expected_bytes or data_length != expected_bytes:
        raise PayloadTensorError(
            "tensor byte range does not match the declared shape",
            {"start": start, "end": end, "data_bytes": data_length},
        )
    values = np.frombuffer(raw, dtype="<f4", offset=data_offset, count=end // 4)
    tensor = values.reshape(expected_shape).astype(np.float32, copy=True)
    if not bool(np.isfinite(tensor).all()):
        raise PayloadTensorError("payload tensor contains non-finite values")
    return tensor


class DefensePipeline:
    """Compose verification, external policy, anomaly narrowing and evidence."""

    __slots__ = ("_clock", "_detector", "_max_payload_bytes", "_repositories", "_verifier")

    def __init__(
        self,
        *,
        repositories: PipelineRepositories,
        verifier: IntegrityVerifier,
        clock: Clock,
        detector: ReferenceAnomalyDetector | None = None,
        max_payload_bytes: int = MAX_LATENT_PAYLOAD_BYTES,
    ) -> None:
        if not isinstance(verifier, IntegrityVerifier):
            raise ValidationFailure("pipeline requires an IntegrityVerifier")
        if not isinstance(clock, Clock):
            raise ValidationFailure("pipeline requires a Clock")
        if isinstance(max_payload_bytes, bool) or not isinstance(max_payload_bytes, int):
            raise ValidationFailure("max_payload_bytes must be an integer")
        if not 1 <= max_payload_bytes <= MAX_LATENT_PAYLOAD_BYTES:
            raise ValidationFailure(
                "max_payload_bytes must lie in [1, MAX_LATENT_PAYLOAD_BYTES]",
                {"max_payload_bytes": max_payload_bytes},
            )
        for attr in ("models", "adapters", "policies", "trust", "events", "audit", "transaction"):
            if not hasattr(repositories, attr):
                raise ValidationFailure("pipeline repositories are incomplete", {"missing": attr})
        self._repositories = repositories
        self._verifier = verifier
        self._clock = clock
        self._detector = ReferenceAnomalyDetector() if detector is None else detector
        self._max_payload_bytes = max_payload_bytes

    def evaluate(  # noqa: PLR0911, PLR0912, PLR0915 - fail-closed gate sequence
        self,
        envelope: JCLPEnvelope | bytes | bytearray | memoryview,
        payload: bytes | bytearray | memoryview | None,
        *,
        actor_role: str = "operator",
        action: str = "latent.deliver",
        capabilities: Sequence[str] = (),
        reference: ReferenceModel | None = None,
        public_key: bytes | None = None,
    ) -> DefenseOutcome:
        """Evaluate one inbound message in the documented fail-closed order."""
        now = require_utc_datetime(self._clock.now(), field="now")
        verification = self._verifier.verify(envelope, payload, public_key=public_key)
        if not verification.allowed:
            envelope_value = verification.envelope
            audit = self._append_audit(
                envelope_value,
                verification.request_id,
                verification.payload_hash,
            )
            return DefenseOutcome(
                decision=verification.decision,
                request_id=verification.request_id,
                verification=verification,
                trust_state=TrustState.PROBATION,
                anomaly_score=None,
                anomaly_attribution=(),
                audit_seq=audit[0],
                audit_entry_hash=audit[1],
                event_ids=() if verification.event is None else (verification.event.id,),
                tensor_shape=None,
            )

        verified = verification.envelope
        assert verified is not None
        assert payload is not None
        raw_payload = bytes(payload)
        request_id = verification.request_id
        sender_identity = verified.sender_identity
        trust_state = self._trust_state(sender_identity)

        # Recipient/sender binding is an external registry fact, never a claim in the payload.
        try:
            self._check_models(verified)
        except _PipelineDenialError as caught:
            return self._deny_post(
                caught,
                verification=verification,
                envelope=verified,
                payload_hash=verified.payload_hash,
                request_id=request_id,
                trust_state=trust_state,
                actor_role=actor_role,
            )
        if verified.adapter_id is not None:
            try:
                self._check_adapter(verified)
            except _PipelineDenialError as caught:
                return self._deny_post(
                    caught,
                    verification=verification,
                    envelope=verified,
                    payload_hash=verified.payload_hash,
                    request_id=request_id,
                    trust_state=trust_state,
                    actor_role=actor_role,
                )

        engine = PolicyEngine.load_from_rows(self._repositories.policies.list_enabled())
        pre_request = self._policy_request(
            verified,
            actor_role=actor_role,
            action=action,
            capabilities=capabilities,
            trust_state=trust_state,
            anomaly_score=None,
            now=now,
        )
        pre_decision = engine.evaluate(pre_request)
        if not pre_decision.is_allowed:
            reason_code = pre_decision.reason_code
            category = (
                RejectionCode.TRUST_QUARANTINED.value
                if reason_code is ReasonCode.TRUST_QUARANTINED
                else RejectionCode.POLICY_DENY.value
            )
            pre_denial = _PipelineDenialError(
                stage="policy",
                category=category,
                severity="HIGH" if reason_code is ReasonCode.TRUST_QUARANTINED else "MEDIUM",
                reason_code=reason_code,
                explanation=pre_decision.explanation,
                decision=pre_decision,
                detail={"matched_rule_id": pre_decision.matched_rule_id},
            )
            return self._deny_post(
                pre_denial,
                verification=verification,
                envelope=verified,
                payload_hash=verified.payload_hash,
                request_id=request_id,
                trust_state=trust_state,
                actor_role=actor_role,
            )

        # Header-first payload validation happens only after structure/freshness/integrity/signature
        # AND policy have passed. A failure still leaves evidence and no partial state.
        try:
            tensor = decode_payload_tensor(
                raw_payload,
                verified.tensor_schema,
                max_bytes=self._max_payload_bytes,
            )
            if reference is None:
                raise _PipelineDenialError(
                    stage="anomaly",
                    category="ANOMALY_REFERENCE_MISSING",
                    severity="MEDIUM",
                    reason_code=ReasonCode.ANOMALY_HIGH,
                    explanation=(
                        "no recipient reference distribution is available;"
                        " anomaly gate fails closed"
                    ),
                )
            vector_rows = _as_rows(tensor)
            if vector_rows.shape[1] != int(reference.dimension):
                raise _PipelineDenialError(
                    stage="anomaly",
                    category=RejectionCode.MODEL_INCOMPATIBLE.value,
                    severity="MEDIUM",
                    reason_code=ReasonCode.MODEL_INCOMPATIBLE,
                    explanation="payload width does not match the recipient reference distribution",
                )
            score_many = getattr(reference, "score_many", None)
            if callable(score_many):
                scores = np.asarray(score_many(vector_rows), dtype=np.float64)
            else:
                scores = np.asarray([score_against(row, reference) for row in vector_rows])
            worst_index = int(np.argmax(scores))
            anomaly_score = float(scores[worst_index])
            features = extract_features(vector_rows[worst_index], reference)
            attribution = _attribution(features, reference)
        except _PipelineDenialError as caught:
            return self._deny_post(
                caught,
                verification=verification,
                envelope=verified,
                payload_hash=verified.payload_hash,
                request_id=request_id,
                trust_state=trust_state,
                actor_role=actor_role,
            )
        except TensorDosGuardError as exc:
            dos_denial = _PipelineDenialError(
                stage="payload",
                category=RejectionCode.SIZE_LIMIT.value,
                severity="HIGH",
                reason_code=ReasonCode.POLICY_DENY,
                explanation=(
                    "payload rejected by pre-allocation guard: "
                    f"{exc.details.get('reason', 'TENSOR_DOS_GUARD')}"
                ),
            )
            return self._deny_post(
                dos_denial,
                verification=verification,
                envelope=verified,
                payload_hash=verified.payload_hash,
                request_id=request_id,
                trust_state=trust_state,
                actor_role=actor_role,
            )
        except ValidationFailure as exc:
            shape_denial = _PipelineDenialError(
                stage="payload",
                category=RejectionCode.SHAPE_INVALID.value,
                severity="MEDIUM",
                reason_code=ReasonCode.POLICY_DENY,
                explanation=exc.message[:256],
            )
            return self._deny_post(
                shape_denial,
                verification=verification,
                envelope=verified,
                payload_hash=verified.payload_hash,
                request_id=request_id,
                trust_state=trust_state,
                actor_role=actor_role,
            )

        post_request = self._policy_request(
            verified,
            actor_role=actor_role,
            action=action,
            capabilities=capabilities,
            trust_state=trust_state,
            anomaly_score=anomaly_score,
            now=now,
        )
        final_decision = engine.evaluate(post_request)
        if not final_decision.is_allowed:
            final_denial = _PipelineDenialError(
                stage="anomaly",
                category=RejectionCode.ANOMALY_HIGH.value,
                severity="MEDIUM",
                reason_code=final_decision.reason_code,
                explanation=final_decision.explanation,
                decision=final_decision,
                detail={
                    "anomaly_score": anomaly_score,
                    "attribution": dict(attribution),
                    "matched_rule_id": final_decision.matched_rule_id,
                },
            )
            return self._deny_post(
                final_denial,
                verification=verification,
                envelope=verified,
                payload_hash=verified.payload_hash,
                request_id=request_id,
                trust_state=trust_state,
                actor_role=actor_role,
            )

        audit_seq, audit_hash = self._append_audit(
            verified,
            request_id,
            verified.payload_hash,
        )
        return DefenseOutcome(
            decision=final_decision,
            request_id=request_id,
            verification=verification,
            trust_state=trust_state,
            anomaly_score=anomaly_score,
            anomaly_attribution=attribution,
            audit_seq=audit_seq,
            audit_entry_hash=audit_hash,
            event_ids=(),
            tensor_shape=tuple(int(d) for d in tensor.shape),
        )

    # ------------------------------------------------------------------ internal checks
    def _check_models(self, envelope: JCLPEnvelope) -> None:
        try:
            sender = self._repositories.models.get(str(envelope.sender_model_id))
            recipient = self._repositories.models.get(str(envelope.recipient_model_id))
        except JCError as exc:
            raise _PipelineDenialError(
                stage="recipient",
                category=RejectionCode.MODEL_UNKNOWN.value,
                severity="MEDIUM",
                reason_code=ReasonCode.MODEL_INCOMPATIBLE,
                explanation="sender or recipient model is not registered",
            ) from exc
        if sender.name != envelope.sender_identity or recipient.name != envelope.recipient_identity:
            raise _PipelineDenialError(
                stage="recipient",
                category=RejectionCode.SCHEMA_INVALID.value,
                severity="MEDIUM",
                reason_code=ReasonCode.MODEL_INCOMPATIBLE,
                explanation="envelope identity does not match the registered models",
            )
        report = assess_compatibility(sender, recipient)
        if not report.compatible_for_representation:
            raise _PipelineDenialError(
                stage="recipient",
                category=RejectionCode.MODEL_INCOMPATIBLE.value,
                severity="MEDIUM",
                reason_code=ReasonCode.MODEL_INCOMPATIBLE,
                explanation="sender and recipient models are not representation-compatible",
            )

    def _check_adapter(self, envelope: JCLPEnvelope) -> None:
        assert envelope.adapter_id is not None
        try:
            adapter = self._repositories.adapters.get(str(envelope.adapter_id))
        except JCError as exc:
            raise _PipelineDenialError(
                stage="recipient",
                category=RejectionCode.ADAPTER_UNKNOWN.value,
                severity="MEDIUM",
                reason_code=ReasonCode.MODEL_INCOMPATIBLE,
                explanation="declared adapter is not registered",
            ) from exc
        if str(adapter.src_model_id) != str(envelope.sender_model_id) or str(
            adapter.dst_model_id
        ) != str(envelope.recipient_model_id):
            raise _PipelineDenialError(
                stage="recipient",
                category=RejectionCode.MODEL_INCOMPATIBLE.value,
                severity="MEDIUM",
                reason_code=ReasonCode.MODEL_INCOMPATIBLE,
                explanation="adapter does not connect the declared model pair",
            )
        if str(adapter.status) not in ("ACTIVE", "FITTED"):
            raise _PipelineDenialError(
                stage="recipient",
                category=RejectionCode.ADAPTER_UNKNOWN.value,
                severity="MEDIUM",
                reason_code=ReasonCode.MODEL_INCOMPATIBLE,
                explanation="adapter is not usable in its current status",
            )

    def _trust_state(self, subject_id: str) -> TrustState:
        try:
            record = self._repositories.trust.get(subject_id, "sender")
        except JCError:
            return TrustState.PROBATION
        return TrustState(str(record.status))

    def _policy_request(
        self,
        envelope: JCLPEnvelope,
        *,
        actor_role: str,
        action: str,
        capabilities: Sequence[str],
        trust_state: TrustState,
        anomaly_score: float | None,
        now: datetime,
    ) -> PolicyRequest:
        return PolicyRequest(
            actor_role=actor_role,
            subject_id=envelope.sender_identity,
            subject_kind=SubjectKind.SENDER,
            action=action,
            context_id=None if envelope.context_id is None else str(envelope.context_id),
            adapter_id=None if envelope.adapter_id is None else str(envelope.adapter_id),
            trust_status=trust_state,
            anomaly_score=anomaly_score,
            capabilities=tuple(capabilities),
            evaluated_at=now,
        )

    def _deny_post(
        self,
        denial: _PipelineDenialError,
        *,
        verification: VerificationResult,
        envelope: JCLPEnvelope,
        payload_hash: str,
        request_id: str,
        trust_state: TrustState,
        actor_role: str,
    ) -> DefenseOutcome:
        now = require_utc_datetime(self._clock.now(), field="now")
        decision = denial.decision or Decision.deny(
            explanation=denial.explanation[:512],
            decided_at=now,
            reason_code=denial.reason_code,
            matched_rule_id=denial.detail.get("matched_rule_id")
            if isinstance(denial.detail.get("matched_rule_id"), str)
            else None,
            score=denial.detail.get("anomaly_score")
            if isinstance(denial.detail.get("anomaly_score"), float)
            else None,
        )
        draft = SecurityEventDraft(
            severity=denial.severity,
            category=denial.category,
            detail={
                "stage": denial.stage,
                "reason_code": decision.reason_code.value,
                "message_id": str(envelope.message_id),
                "recipient_model_id": str(envelope.recipient_model_id),
                **denial.detail,
            },
            source="pipeline",
            actor_role=ACTOR_PIPELINE,
            request_id=request_id,
            message_id=None,
            model_id=str(envelope.recipient_model_id),
        )
        with self._repositories.transaction():
            event = append_event(self._repositories, draft, self._clock)
            audit_entry = self._repositories.audit.append(
                ACTOR_PIPELINE,
                ACTION_PIPELINE_DECIDED,
                str(envelope.message_id),
                payload_hash,
                now,
            )
        return DefenseOutcome(
            decision=decision,
            request_id=request_id,
            verification=verification,
            trust_state=trust_state,
            anomaly_score=decision.score,
            anomaly_attribution=tuple(
                sorted((str(k), float(v)) for k, v in denial.detail.get("attribution", {}).items())
            )
            if isinstance(denial.detail.get("attribution"), Mapping)
            else (),
            audit_seq=int(audit_entry.seq),
            audit_entry_hash=audit_entry.entry_hash,
            event_ids=(event.id,),
            tensor_shape=None,
        )

    def _append_audit(
        self,
        envelope: JCLPEnvelope | None,
        request_id: str,
        verified_payload_hash: str | None,
    ) -> tuple[int, str]:
        now = require_utc_datetime(self._clock.now(), field="now")
        subject = request_id if envelope is None else str(envelope.message_id)
        payload_hash = (
            verified_payload_hash
            if verified_payload_hash is not None
            else envelope.payload_hash
            if envelope is not None
            else sha256_text(request_id)
        )
        entry = self._repositories.audit.append(
            ACTOR_PIPELINE,
            ACTION_PIPELINE_DECIDED,
            subject,
            payload_hash,
            now,
        )
        return int(entry.seq), entry.entry_hash


# The verification result for a post-verification denial needs the original VerificationResult
# from the allowed verification step. We carry it via a tiny internal wrapper in evaluate below.
class _PipelineDenialError(Exception):
    def __init__(
        self,
        *,
        stage: str,
        category: str,
        severity: Severity,
        reason_code: ReasonCode,
        explanation: str,
        decision: Decision | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(explanation)
        self.stage = stage
        self.category = category
        self.severity = severity
        self.reason_code = reason_code
        self.explanation = explanation
        self.decision = decision
        self.detail: dict[str, Any] = dict(detail or {})


def _as_rows(tensor: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    array = np.asarray(tensor, dtype=np.float64)
    if array.ndim == 0:
        return array.reshape(1, 1)
    width = int(array.shape[-1])
    rows = array.reshape(-1, width)
    if rows.shape[0] == 0 or not bool(np.isfinite(rows).all()):
        raise PayloadTensorError("payload tensor has no finite rows")
    return rows


def _attribution(features: Any, reference: ReferenceModel) -> tuple[tuple[str, float], ...]:
    raw = raw_contributions(features, reference)
    total = math.fsum(raw)
    if total <= 0.0:
        return tuple((name, 0.0) for name in FEATURE_NAMES)
    return tuple(
        sorted(
            (
                (name, max(0.0, contribution) / total)
                for name, contribution in zip(FEATURE_NAMES, raw, strict=True)
            ),
            key=lambda item: (-item[1], item[0]),
        )
    )
