"""Integrity verification of an inbound JCLP envelope, in the fixed, fail-closed order.

The verifier is the gate that stands between "bytes arrived" and "anyone may read a tensor". Its
order is not an implementation detail; it is the security property (``ARCHITECTURE.md §2.4``, steps
12-17, and ``SECURITY_MODEL.md §5``):

1. **structure** - the value is a JCLP v1 envelope, its canonical claims fit the 256 KiB schema
   bound, and nothing is deserialised from the payload. A raw ``bytes`` envelope is parsed as strict
   UTF-8 JSON and validated by the frozen Pydantic model; a version this runtime does not implement
   is rejected here, before freshness.
2. **freshness** - protocol window, bounded lifetime, expiry and symmetric clock skew
   (:class:`~john_connor.protocol.nonce.FreshnessPolicy`); the nonce is then reserved in the replay
   cache. Still no payload access.
3. **integrity** - the payload digest, computed with :func:`sha256_bytes` over the raw bytes. The
   bytes are never parsed: a safetensors header is not opened, a tensor is not materialised, and a
   foreign object is rejected without invoking its ``__bytes__``. The step is skipped **only** when
   the caller resolved the artifact digest independently (``expected_payload_hash``) and the signed
   envelope declares exactly that digest; in that case the returned ``payload_hash`` is ``None``
   because no byte stream was hashed.
4. **signature** - the canonical claims digest is recomputed and compared with ``signed_digest``
   **before** Ed25519 runs, then the signature is verified against the key bound to the declared
   sender. A key id resolves to exactly one registered key, and that key must be the sender's
   currently registered key; the key id is recomputed from the key bytes, so a registry entry cannot
   lie about which key it holds.

Every failure is a typed :class:`VerificationResult` carrying a ``DENY`` :class:`Decision` and a
stable :class:`~john_connor.protocol.codes.RejectionCode` - never an exception. Each failure appends
exactly one ``security_events`` row through :func:`john_connor.forensics.events.append_event`, so a
refusal is evidence. The audit entry for the decision belongs to the pipeline (step 23); the event's
``entry_hash`` is exposed on the result so that entry can link to it.

Severity policy
---------------
``HIGH`` for signature and integrity failures, ``MEDIUM`` for replay and every freshness-window
failure, ``LOW`` for schema, version and declared-size failures. The severity is part of the
detection signal an operator triages, so it is a stable table (:func:`rejection_meta`), not an
inline literal.

Deliberate limits
-----------------
* A nonce presented at the freshness gate is consumed even if a later step rejects the message: the
  cache offers no read-only peek, and consuming it turns replay probing into a denial. A caller that
  retries must mint a fresh envelope.
* ``payload is None`` without ``expected_payload_hash`` is a rejection, not a pass: "unverifiable"
  is not "verified".
* Infrastructure failures (database unavailable, event chain unwritable) propagate as typed errors.
  A denial without evidence would hide the incident, so the failure is not swallowed.
"""

from __future__ import annotations

import hmac
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final, Literal, Protocol, runtime_checkable

from pydantic import ValidationError

from john_connor.core.clock import Clock
from john_connor.core.errors import (
    IntegrityError,
    NotFoundError,
    Severity,
    ValidationFailure,
)
from john_connor.core.hashing import sha256_bytes
from john_connor.core.ids import uuid7
from john_connor.defense.decision import Decision, ReasonCode
from john_connor.forensics.events import (
    EventRepositories,
    SecurityEventDraft,
    SecurityEventRecord,
    append_event,
)
from john_connor.models.entities import (
    require_canonical_uuid,
    require_sha256_hex,
    require_utc_datetime,
)
from john_connor.protocol.canonical import canonical_digest, canonical_json_bytes
from john_connor.protocol.codes import RejectionCode
from john_connor.protocol.envelope import (
    MAX_ENVELOPE_BYTES,
    PROTOCOL_VERSION,
    JCLPEnvelope,
)
from john_connor.protocol.nonce import (
    DEFAULT_MAX_SKEW_SECONDS,
    DEFAULT_MAX_TTL_SECONDS,
    EnvelopeExpired,
    FreshnessPolicy,
    FreshnessViolation,
    ReplayDetected,
)
from john_connor.protocol.signing import PUBLIC_KEY_BYTES, derive_key_id, verify_bytes

__all__ = [
    "ACTOR_VERIFIER",
    "MAX_LATENT_PAYLOAD_BYTES",
    "IntegrityVerifier",
    "KeyResolver",
    "NonceCacheLike",
    "RejectionMeta",
    "VerificationResult",
    "VerificationStage",
    "rejection_meta",
]

#: Attribution recorded on every event the verifier emits.
ACTOR_VERIFIER: Final[str] = "system:verifier"

#: Event source for verifier evidence (the defense pipeline owns steps 11-24).
_SOURCE: Final[Literal["pipeline"]] = "pipeline"

#: SPEC section 6.5: latent payload artifact ceiling.
MAX_LATENT_PAYLOAD_BYTES: Final[int] = 4 * 1024 * 1024

_SHA256_HEX: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")


class VerificationStage(StrEnum):
    """The four ordered gates plus the successful terminal state."""

    STRUCTURE = "structure"
    FRESHNESS = "freshness"
    INTEGRITY = "integrity"
    SIGNATURE = "signature"
    COMPLETE = "complete"


@runtime_checkable
class KeyResolver(Protocol):
    """Binds a key id and a subject identity to registered Ed25519 public keys.

    Both concrete registries of the protocol layer satisfy this contract
    (:class:`~john_connor.protocol.signing.InMemoryKeyRegistry` and
    :class:`~john_connor.protocol.signing.ArtifactKeyRegistry`).
    """

    def resolve(self, key_id: str) -> bytes:
        """Return the 32 raw public-key bytes registered under ``key_id``."""
        ...

    def resolve_subject(self, subject_id: str) -> bytes:
        """Return the newest public key registered for ``subject_id``."""
        ...


@runtime_checkable
class NonceCacheLike(Protocol):
    """The replay oracle surface used by the freshness gate."""

    def check_and_reserve(
        self,
        nonce: str,
        *,
        issued_at: datetime,
        expires_at: datetime,
        now: datetime,
    ) -> object:
        """Reserve ``nonce`` for the declared window or raise a typed rejection."""
        ...


@dataclass(frozen=True, slots=True)
class RejectionMeta:
    """The stable severity, decision reason and human explanation of one rejection code."""

    severity: Severity
    reason: ReasonCode
    explanation: str


#: Lossy map from the fine-grained protocol rejection code to the defense decision reason.
#:
#: ``Decision.reason_code`` is the coarse authorization vocabulary (``defense/decision.py``), while
#: ``RejectionCode`` is the precise protocol vocabulary. The precise code stays authoritative: it is
#: returned on the result, written to ``security_events.category`` and forwarded to
#: ``jclp_messages.rejection_code``. Several protocol codes necessarily collapse onto one decision
#: reason, and this table documents exactly how.
_REJECTION_META: Final[Mapping[RejectionCode, RejectionMeta]] = {
    RejectionCode.SCHEMA_INVALID: RejectionMeta(
        severity="LOW",
        reason=ReasonCode.VERSION_UNSUPPORTED,
        explanation="the envelope violates the JCLP v1 schema",
    ),
    RejectionCode.SIZE_LIMIT: RejectionMeta(
        severity="LOW",
        reason=ReasonCode.VERSION_UNSUPPORTED,
        explanation="the declared or presented size exceeds the protocol bound",
    ),
    RejectionCode.VERSION_UNSUPPORTED: RejectionMeta(
        severity="LOW",
        reason=ReasonCode.VERSION_UNSUPPORTED,
        explanation="the envelope declares a protocol version this runtime does not implement",
    ),
    RejectionCode.DTYPE_UNSUPPORTED: RejectionMeta(
        severity="LOW",
        reason=ReasonCode.VERSION_UNSUPPORTED,
        explanation="the declared payload dtype is not supported",
    ),
    RejectionCode.SHAPE_INVALID: RejectionMeta(
        severity="LOW",
        reason=ReasonCode.VERSION_UNSUPPORTED,
        explanation="the declared payload shape is invalid",
    ),
    RejectionCode.EXPIRED: RejectionMeta(
        severity="MEDIUM",
        reason=ReasonCode.EXPIRED,
        explanation="the envelope is outside its declared freshness window",
    ),
    RejectionCode.TIMESTAMP_SKEW: RejectionMeta(
        severity="MEDIUM",
        reason=ReasonCode.EXPIRED,
        explanation="the envelope timestamp is outside the accepted clock-skew window",
    ),
    RejectionCode.NONCE_REPLAY: RejectionMeta(
        severity="MEDIUM",
        reason=ReasonCode.REPLAY_DETECTED,
        explanation="the envelope nonce has already been consumed",
    ),
    RejectionCode.DIGEST_MISMATCH: RejectionMeta(
        severity="HIGH",
        reason=ReasonCode.PAYLOAD_HASH_MISMATCH,
        explanation="the payload or the canonical claims do not hash to the declared digest",
    ),
    RejectionCode.SIGNATURE_MISSING: RejectionMeta(
        severity="HIGH",
        reason=ReasonCode.SIGNATURE_INVALID,
        explanation="the envelope carries no signature",
    ),
    RejectionCode.SIGNATURE_INVALID: RejectionMeta(
        severity="HIGH",
        reason=ReasonCode.SIGNATURE_INVALID,
        explanation="the signature is not valid for the key bound to the declared sender",
    ),
    RejectionCode.CONTEXT_UNKNOWN: RejectionMeta(
        severity="MEDIUM",
        reason=ReasonCode.MODEL_INCOMPATIBLE,
        explanation="a referenced context is unknown",
    ),
    RejectionCode.MODEL_UNKNOWN: RejectionMeta(
        severity="MEDIUM",
        reason=ReasonCode.MODEL_INCOMPATIBLE,
        explanation="a referenced model is unknown",
    ),
    RejectionCode.MODEL_INCOMPATIBLE: RejectionMeta(
        severity="MEDIUM",
        reason=ReasonCode.MODEL_INCOMPATIBLE,
        explanation="the sender and recipient models are incompatible",
    ),
    RejectionCode.ADAPTER_UNKNOWN: RejectionMeta(
        severity="MEDIUM",
        reason=ReasonCode.MODEL_INCOMPATIBLE,
        explanation="the declared adapter is unknown",
    ),
    RejectionCode.ANOMALY_HIGH: RejectionMeta(
        severity="MEDIUM",
        reason=ReasonCode.ANOMALY_HIGH,
        explanation="the payload anomaly score exceeds the configured threshold",
    ),
    RejectionCode.POLICY_DENY: RejectionMeta(
        severity="MEDIUM",
        reason=ReasonCode.POLICY_DENY,
        explanation="no enabled policy rule allows this message",
    ),
    RejectionCode.TRUST_QUARANTINED: RejectionMeta(
        severity="HIGH",
        reason=ReasonCode.TRUST_QUARANTINED,
        explanation="the subject is quarantined",
    ),
    RejectionCode.AUTHORITY_MISSING: RejectionMeta(
        severity="HIGH",
        reason=ReasonCode.AUTHORITY_MISSING,
        explanation="the caller lacks the authority this message requires",
    ),
}


def rejection_meta(code: RejectionCode) -> RejectionMeta:
    """Return the severity/reason/explanation triple for ``code``.

    Raises:
        ValidationFailure: When ``code`` is not a member of :class:`RejectionCode`.
    """
    try:
        resolved = RejectionCode(code)
    except ValueError as exc:
        raise ValidationFailure(
            "unknown rejection code",
            {"field": "code", "value": str(code)},
        ) from exc
    return _REJECTION_META[resolved]


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """The typed outcome of one verification.

    Attributes:
        decision: An ``ALLOW`` decision only when every gate passed; otherwise ``DENY``.
        stage: The gate that produced the outcome (``COMPLETE`` on success).
        rejection_code: The stable protocol code of the failure, or ``None`` on success.
        envelope: The validated envelope, or ``None`` when the structure gate rejected the input.
        payload_hash: The digest actually computed over the payload bytes. ``None`` when integrity
            was skipped because the caller supplied an independently verified digest.
        request_id: Correlation id shared by the event and the structured logs.
        event: The one security event appended for this failure; ``None`` on success.
    """

    decision: Decision
    stage: VerificationStage
    rejection_code: RejectionCode | None
    envelope: JCLPEnvelope | None
    payload_hash: str | None
    request_id: str
    event: SecurityEventRecord | None

    def __post_init__(self) -> None:
        if not isinstance(self.decision, Decision):
            raise ValidationFailure(
                "verification result requires a Decision",
                {"field": "decision", "value_type": type(self.decision).__name__},
            )
        if not isinstance(self.stage, VerificationStage):
            raise ValidationFailure(
                "verification result requires a VerificationStage",
                {"field": "stage", "value_type": type(self.stage).__name__},
            )
        if self.rejection_code is not None and not isinstance(
            self.rejection_code,
            RejectionCode,
        ):
            raise ValidationFailure(
                "verification result rejection_code must be a RejectionCode",
                {"field": "rejection_code"},
            )
        if self.decision.is_allowed:
            if self.rejection_code is not None or self.stage is not VerificationStage.COMPLETE:
                raise ValidationFailure(
                    "an allowed result cannot carry a rejection code or a failing stage",
                    {"field": "stage", "stage": self.stage.value},
                )
            if self.event is not None:
                raise ValidationFailure(
                    "an allowed result must not carry a security event",
                    {"field": "event"},
                )
        else:
            if self.rejection_code is None or self.stage is VerificationStage.COMPLETE:
                raise ValidationFailure(
                    "a denied result requires a rejection code and a failing stage",
                    {"field": "stage", "stage": self.stage.value},
                )
            if self.event is None:
                raise ValidationFailure(
                    "a denied result requires its security event",
                    {"field": "event"},
                )
        if self.payload_hash is not None:
            require_sha256_hex(self.payload_hash, field="payload_hash")
        require_canonical_uuid(self.request_id, field="request_id")

    @property
    def allowed(self) -> bool:
        """Whether every gate passed and the message may proceed to authorization."""
        return self.decision.is_allowed


class _VerificationError(Exception):
    """Internal control-flow signal raised by one gate; never escapes :meth:`verify`."""

    __slots__ = ("code", "detail", "explanation", "stage")

    def __init__(
        self,
        stage: VerificationStage,
        code: RejectionCode,
        explanation: str,
        detail: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(explanation)
        self.stage = stage
        self.code = code
        self.explanation = explanation
        self.detail: dict[str, object] = dict(detail or {})


class IntegrityVerifier:
    """The fixed-order, fail-closed inbound integrity verifier.

    Args:
        repositories: Repository container exposing ``events`` and ``transaction``.
        keys: Key registry used to resolve a signer key id and to bind it to the sender identity.
        nonce_cache: Replay oracle (process cache plus the persisted nonce view).
        clock: Injected UTC clock; timestamps, request ids and event times derive from it.

    Raises:
        ValidationFailure: When an injected collaborator does not satisfy its contract.
    """

    __slots__ = ("_clock", "_freshness", "_keys", "_nonce_cache", "_repositories")

    def __init__(
        self,
        *,
        repositories: EventRepositories,
        keys: KeyResolver,
        nonce_cache: NonceCacheLike,
        clock: Clock,
    ) -> None:
        if not isinstance(clock, Clock):
            raise ValidationFailure(
                "IntegrityVerifier requires a Clock",
                {"field": "clock", "value_type": type(clock).__name__},
            )
        if not isinstance(keys, KeyResolver):
            raise ValidationFailure(
                "IntegrityVerifier requires a KeyResolver",
                {"field": "keys", "value_type": type(keys).__name__},
            )
        if not isinstance(nonce_cache, NonceCacheLike):
            raise ValidationFailure(
                "IntegrityVerifier requires a nonce cache",
                {"field": "nonce_cache", "value_type": type(nonce_cache).__name__},
            )
        for attribute in ("events", "transaction"):
            if not hasattr(repositories, attribute):
                raise ValidationFailure(
                    "IntegrityVerifier requires a repository container with events/transaction",
                    {"field": "repositories", "missing": attribute},
                )
        self._repositories = repositories
        self._keys = keys
        self._nonce_cache = nonce_cache
        self._clock = clock
        self._freshness = FreshnessPolicy(
            clock,
            max_skew_seconds=DEFAULT_MAX_SKEW_SECONDS,
            max_ttl_seconds=DEFAULT_MAX_TTL_SECONDS,
        )

    @property
    def verification_order(self) -> tuple[VerificationStage, ...]:
        """The immutable gate order, as executed by :meth:`verify`."""
        return (
            VerificationStage.STRUCTURE,
            VerificationStage.FRESHNESS,
            VerificationStage.INTEGRITY,
            VerificationStage.SIGNATURE,
        )

    # ------------------------------------------------------------------------------------ public
    def verify(
        self,
        envelope: JCLPEnvelope | bytes | bytearray | memoryview,
        payload: bytes | bytearray | memoryview | None = None,
        *,
        public_key: bytes | None = None,
        expected_payload_hash: str | None = None,
    ) -> VerificationResult:
        """Verify one envelope in the fixed structure/freshness/integrity/signature order.

        Args:
            envelope: A validated envelope, or its canonical JSON bytes. Anything else is rejected
                at the structure gate.
            payload: The exact payload bytes the envelope hashes. They are hashed, never parsed. May
                be ``None`` only when ``expected_payload_hash`` carries an independently verified
                digest that equals the signed ``payload_hash``.
            public_key: Optional 32 raw public-key bytes supplied by a trusted caller (for example a
                historical key kept for re-verification). When given it must derive the envelope's
                ``signer_key_id``.
            expected_payload_hash: Optional digest resolved independently (for example by the
                artifact store while reading the payload).

        Returns:
            A typed :class:`VerificationResult`; a rejection is a ``DENY`` decision with exactly one
            security event, never an exception.

        Raises:
            ValidationFailure: When the injected clock returns a naive instant before any gate runs.
            JCError: When appending the rejection evidence fails; the failure is not swallowed.
        """
        now = require_utc_datetime(self._clock.now(), field="now")
        request_id = str(uuid7(self._clock))
        verified: JCLPEnvelope | None = None
        try:
            verified = self._check_structure(envelope)
            self._check_freshness(verified, now)
            payload_hash = self._check_integrity(verified, payload, expected_payload_hash)
            self._check_signature(verified, public_key)
        except _VerificationError as rejection:
            return self._reject(
                rejection,
                envelope=verified,
                now=now,
                request_id=request_id,
            )
        return VerificationResult(
            decision=Decision.allow(
                explanation="structure, freshness, integrity and signature verified",
                decided_at=now,
                reason_code=ReasonCode.SIGNATURE_VALID,
            ),
            stage=VerificationStage.COMPLETE,
            rejection_code=None,
            envelope=verified,
            payload_hash=payload_hash,
            request_id=request_id,
            event=None,
        )

    # ------------------------------------------------------------------------------------- gates
    def _check_structure(self, envelope: object) -> JCLPEnvelope:
        """Gate 1: schema, version and canonical size. Never touches the payload."""
        if isinstance(envelope, JCLPEnvelope):
            candidate = envelope
            try:
                encoded = canonical_json_bytes(candidate.canonical_claims())
            except (ValidationFailure, TypeError, ValueError, AttributeError) as exc:
                raise _VerificationError(
                    VerificationStage.STRUCTURE,
                    RejectionCode.SCHEMA_INVALID,
                    "the envelope claims are not canonically encodable",
                    {"reason": "canonical_claims_rejected"},
                ) from exc
            if len(encoded) > MAX_ENVELOPE_BYTES:
                raise _VerificationError(
                    VerificationStage.STRUCTURE,
                    RejectionCode.SIZE_LIMIT,
                    "the canonical envelope exceeds the schema size bound",
                    {
                        "envelope_bytes": len(encoded),
                        "max_envelope_bytes": MAX_ENVELOPE_BYTES,
                    },
                )
        elif isinstance(envelope, (bytes, bytearray, memoryview)):
            raw = bytes(envelope)
            if len(raw) > MAX_ENVELOPE_BYTES:
                raise _VerificationError(
                    VerificationStage.STRUCTURE,
                    RejectionCode.SIZE_LIMIT,
                    "the serialized envelope exceeds the schema size bound",
                    {
                        "envelope_bytes": len(raw),
                        "max_envelope_bytes": MAX_ENVELOPE_BYTES,
                    },
                )
            try:
                document = json.loads(raw.decode("utf-8"))
            except (ValueError, RecursionError) as exc:
                raise _VerificationError(
                    VerificationStage.STRUCTURE,
                    RejectionCode.SCHEMA_INVALID,
                    "the envelope is not UTF-8 JSON",
                    {"envelope_bytes": len(raw)},
                ) from exc
            if not isinstance(document, dict):
                raise _VerificationError(
                    VerificationStage.STRUCTURE,
                    RejectionCode.SCHEMA_INVALID,
                    "the envelope JSON document is not an object",
                    {"envelope_bytes": len(raw)},
                )
            if "protocol_version" not in document:
                raise _VerificationError(
                    VerificationStage.STRUCTURE,
                    RejectionCode.SCHEMA_INVALID,
                    "the envelope does not declare a protocol version",
                    {"missing_field": "protocol_version"},
                )
            declared = document["protocol_version"]
            if isinstance(declared, bool) or declared != PROTOCOL_VERSION:
                raise _VerificationError(
                    VerificationStage.STRUCTURE,
                    RejectionCode.VERSION_UNSUPPORTED,
                    "the envelope declares a protocol version this runtime does not implement",
                    {
                        "declared_protocol_version": declared
                        if isinstance(declared, int) and not isinstance(declared, bool)
                        else None,
                        "supported_protocol_version": PROTOCOL_VERSION,
                    },
                )
            try:
                candidate = JCLPEnvelope.model_validate(document)
            except (ValidationError, ValidationFailure) as exc:
                raise _VerificationError(
                    VerificationStage.STRUCTURE,
                    RejectionCode.SCHEMA_INVALID,
                    "the envelope does not satisfy the JCLP v1 schema",
                    {"error_count": exc.error_count() if isinstance(exc, ValidationError) else 1},
                ) from exc
        else:
            raise _VerificationError(
                VerificationStage.STRUCTURE,
                RejectionCode.SCHEMA_INVALID,
                "the value is neither a JCLP envelope nor envelope bytes",
                {"value_type": type(envelope).__name__},
            )
        declared_version = candidate.protocol_version
        if (
            isinstance(declared_version, bool)
            or not isinstance(declared_version, int)
            or declared_version != PROTOCOL_VERSION
        ):
            raise _VerificationError(
                VerificationStage.STRUCTURE,
                RejectionCode.VERSION_UNSUPPORTED,
                "the envelope declares a protocol version this runtime does not implement",
                {
                    "declared_protocol_version": declared_version
                    if isinstance(declared_version, int) and not isinstance(declared_version, bool)
                    else None,
                    "supported_protocol_version": PROTOCOL_VERSION,
                },
            )
        return candidate

    def _check_freshness(self, envelope: JCLPEnvelope, now: datetime) -> None:
        """Gate 2: window, lifetime, expiry, skew and nonce uniqueness. Pre-payload."""
        try:
            self._freshness.validate_window(envelope)
        except FreshnessViolation as exc:
            raise _VerificationError(
                VerificationStage.FRESHNESS,
                exc.rejection_code,
                exc.message,
                _freshness_detail(envelope, now, self._freshness.max_skew_seconds),
            ) from exc
        except ValidationFailure as exc:
            raise _VerificationError(
                VerificationStage.FRESHNESS,
                RejectionCode.SCHEMA_INVALID,
                "the envelope timestamps are not valid UTC instants",
                {"reason": "invalid_window_encoding"},
            ) from exc
        try:
            self._nonce_cache.check_and_reserve(
                envelope.nonce,
                issued_at=envelope.timestamp,
                expires_at=envelope.expires_at,
                now=now,
            )
        except ReplayDetected as exc:
            raise _VerificationError(
                VerificationStage.FRESHNESS,
                RejectionCode.NONCE_REPLAY,
                "the envelope nonce has already been consumed",
                {**_freshness_detail(envelope, now, self._freshness.max_skew_seconds)},
            ) from exc
        except EnvelopeExpired as exc:
            raise _VerificationError(
                VerificationStage.FRESHNESS,
                RejectionCode.EXPIRED,
                "the envelope is expired",
                _freshness_detail(envelope, now, self._freshness.max_skew_seconds),
            ) from exc
        except ValidationFailure as exc:
            raise _VerificationError(
                VerificationStage.FRESHNESS,
                RejectionCode.SCHEMA_INVALID,
                "the nonce reservation window is invalid",
                {"reason": "invalid_nonce_window"},
            ) from exc

    def _check_integrity(
        self,
        envelope: JCLPEnvelope,
        payload: object,
        expected_payload_hash: object,
    ) -> str | None:
        """Gate 3: payload digest over raw bytes. Never parses or deserialises the payload."""
        declared = envelope.payload_hash
        expected: str | None = None
        if expected_payload_hash is not None:
            if (
                not isinstance(expected_payload_hash, str)
                or _SHA256_HEX.fullmatch(expected_payload_hash) is None
            ):
                raise _VerificationError(
                    VerificationStage.INTEGRITY,
                    RejectionCode.SCHEMA_INVALID,
                    "expected_payload_hash must be a lowercase SHA-256 digest",
                    {"field": "expected_payload_hash"},
                )
            expected = expected_payload_hash
            if not hmac.compare_digest(expected, declared):
                raise _VerificationError(
                    VerificationStage.INTEGRITY,
                    RejectionCode.DIGEST_MISMATCH,
                    "the independently resolved digest disagrees with the signed envelope",
                    {
                        "declared_payload_hash": declared,
                        "expected_payload_hash": expected,
                    },
                )
        if payload is None:
            if expected is not None:
                return None
            raise _VerificationError(
                VerificationStage.INTEGRITY,
                RejectionCode.SCHEMA_INVALID,
                "no payload bytes and no independently verified digest were supplied",
                {"reason": "payload_absent"},
            )
        if isinstance(payload, bytes):
            raw = payload
        elif isinstance(payload, bytearray):
            raw = bytes(payload)
        elif isinstance(payload, memoryview):
            raw = payload.tobytes()
        else:
            raise _VerificationError(
                VerificationStage.INTEGRITY,
                RejectionCode.SCHEMA_INVALID,
                "the payload is not a bytes-like object",
                {"payload_type": type(payload).__name__},
            )
        if len(raw) > MAX_LATENT_PAYLOAD_BYTES:
            raise _VerificationError(
                VerificationStage.INTEGRITY,
                RejectionCode.SIZE_LIMIT,
                "the payload exceeds the latent payload ceiling",
                {
                    "payload_bytes": len(raw),
                    "max_payload_bytes": MAX_LATENT_PAYLOAD_BYTES,
                },
            )
        observed = sha256_bytes(raw)
        if not hmac.compare_digest(observed, declared):
            raise _VerificationError(
                VerificationStage.INTEGRITY,
                RejectionCode.DIGEST_MISMATCH,
                "the payload digest does not match the signed envelope",
                {
                    "declared_payload_hash": declared,
                    "observed_payload_hash": observed,
                    "payload_bytes": len(raw),
                },
            )
        return observed

    def _check_signature(self, envelope: JCLPEnvelope, public_key: object) -> bytes:
        """Gate 4: canonical claims digest, key binding and Ed25519 verification."""
        if not envelope.is_signed:
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SIGNATURE_MISSING,
                "the envelope carries no signature",
                {"signed": False},
            )
        signed_digest = envelope.signed_digest
        signature = envelope.signature
        signer_key_id = envelope.signer_key_id
        if signed_digest is None or signature is None or signer_key_id is None:
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SIGNATURE_MISSING,
                "the envelope is missing one of signature, digest or signer key id",
                {
                    "has_signed_digest": signed_digest is not None,
                    "has_signature": signature is not None,
                    "has_signer_key_id": signer_key_id is not None,
                },
            )
        try:
            recomputed = canonical_digest(envelope.canonical_claims())
        except (ValidationFailure, TypeError, ValueError, AttributeError) as exc:
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SCHEMA_INVALID,
                "the canonical claims digest cannot be recomputed",
                {"reason": "canonical_claims_rejected"},
            ) from exc
        if not hmac.compare_digest(recomputed, signed_digest):
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.DIGEST_MISMATCH,
                "the recomputed canonical digest does not match signed_digest",
                {
                    "recomputed_digest": recomputed,
                    "signed_digest": signed_digest,
                },
            )
        raw_public = self._resolve_public_key(signer_key_id, public_key)
        self._check_signer_binding(envelope.sender_identity, signer_key_id, public_key)
        if not verify_bytes(raw_public, signature, bytes.fromhex(recomputed)):
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SIGNATURE_INVALID,
                "the Ed25519 signature is not valid for the resolved key",
                {"signer_key_id": signer_key_id},
            )
        return raw_public

    # ---------------------------------------------------------------------------------- helpers
    def _resolve_public_key(self, signer_key_id: str, public_key: object) -> bytes:
        """Return the 32 raw key bytes that must carry the signature.

        Raises:
            _VerificationError: When the key is missing, malformed, or does not derive the
                declared key id.
        """
        if public_key is not None:
            if not isinstance(public_key, (bytes, bytearray, memoryview)):
                raise _VerificationError(
                    VerificationStage.SIGNATURE,
                    RejectionCode.SIGNATURE_INVALID,
                    "the supplied public key is not raw bytes",
                    {"public_key_type": type(public_key).__name__},
                )
            raw = bytes(public_key)
        else:
            try:
                resolved = self._keys.resolve(signer_key_id)
            except (NotFoundError, IntegrityError, ValidationFailure) as exc:
                raise _VerificationError(
                    VerificationStage.SIGNATURE,
                    RejectionCode.SIGNATURE_INVALID,
                    "the signer key id is not resolvable",
                    {"signer_key_id": signer_key_id, "reason": "key_unresolved"},
                ) from exc
            if not isinstance(resolved, (bytes, bytearray, memoryview)):
                raise _VerificationError(
                    VerificationStage.SIGNATURE,
                    RejectionCode.SIGNATURE_INVALID,
                    "the resolved public key is not raw bytes",
                    {"signer_key_id": signer_key_id},
                )
            raw = bytes(resolved)
        if len(raw) != PUBLIC_KEY_BYTES:
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SIGNATURE_INVALID,
                "the public key is not a 32-byte Ed25519 key",
                {
                    "signer_key_id": signer_key_id,
                    "public_key_bytes": len(raw),
                },
            )
        derived = derive_key_id(raw)
        if not hmac.compare_digest(derived, signer_key_id):
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SIGNATURE_INVALID,
                "the public key does not derive the declared signer key id",
                {
                    "signer_key_id": signer_key_id,
                    "derived_key_id": derived,
                },
            )
        return raw

    def _check_signer_binding(
        self,
        sender_identity: str,
        signer_key_id: str,
        public_key: object,
    ) -> None:
        """Require the signing key to be the key registered for the declared sender.

        This is the registry path's spoofing control (``SECURITY_MODEL.md §4``): a key id that
        resolves to a registered key must also be the sender's currently bound key, otherwise one
        subject could authenticate as another. A registry that does not bind the sender at all is a
        spoofing attempt, so the rejection is ``SIGNATURE_INVALID`` with reason ``signer_unbound``.

        When the caller supplied the key explicitly, that key *is* the trust assertion: its key id
        was already recomputed from the supplied bytes and compared with the envelope, and the
        caller (the defense pipeline, from trusted local state) is the party that decided to trust
        it. This is what makes re-verification of a historical message survive key rotation, where
        the resolver has already moved the subject to its newest key.

        Raises:
            _VerificationError: When the key is not the sender's registered key.
        """
        if public_key is not None:
            return
        try:
            bound = self._keys.resolve_subject(sender_identity)
        except NotFoundError as exc:
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SIGNATURE_INVALID,
                "the declared sender has no registered signing key",
                {
                    "sender_identity": sender_identity,
                    "signer_key_id": signer_key_id,
                    "reason": "signer_unbound",
                },
            ) from exc
        except (IntegrityError, ValidationFailure) as exc:
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SIGNATURE_INVALID,
                "the sender key binding is unreadable or malformed",
                {
                    "sender_identity": sender_identity,
                    "reason": "signer_binding_unreadable",
                },
            ) from exc
        if not isinstance(bound, (bytes, bytearray, memoryview)) or len(bound) != PUBLIC_KEY_BYTES:
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SIGNATURE_INVALID,
                "the bound public key is not a 32-byte Ed25519 key",
                {"sender_identity": sender_identity},
            )
        derived = derive_key_id(bytes(bound))
        if not hmac.compare_digest(derived, signer_key_id):
            raise _VerificationError(
                VerificationStage.SIGNATURE,
                RejectionCode.SIGNATURE_INVALID,
                "the signing key is not bound to the declared sender",
                {
                    "sender_identity": sender_identity,
                    "signer_key_id": signer_key_id,
                    "bound_key_id": derived,
                },
            )

    def _reject(
        self,
        rejection: _VerificationError,
        *,
        envelope: JCLPEnvelope | None,
        now: datetime,
        request_id: str,
    ) -> VerificationResult:
        """Build the denied result and append its single security event."""
        meta = rejection_meta(rejection.code)
        decision = Decision.deny(
            explanation=f"{rejection.stage.value}: {rejection.explanation}",
            decided_at=now,
            reason_code=meta.reason,
        )
        draft = SecurityEventDraft(
            severity=meta.severity,
            category=rejection.code.value,
            detail=_event_detail(rejection, envelope, now),
            source=_SOURCE,
            actor_role=ACTOR_VERIFIER,
            request_id=request_id,
        )
        event = append_event(self._repositories, draft, self._clock)
        return VerificationResult(
            decision=decision,
            stage=rejection.stage,
            rejection_code=rejection.code,
            envelope=envelope,
            payload_hash=None,
            request_id=request_id,
            event=event,
        )


# --------------------------------------------------------------------------------------------------
# Detail builders (bounded, redacted, never payload contents)
# --------------------------------------------------------------------------------------------------


def _freshness_detail(
    envelope: JCLPEnvelope,
    now: datetime,
    max_skew_seconds: int,
) -> dict[str, object]:
    """Return the non-secret freshness facts attached to a freshness rejection."""
    return {
        "nonce": envelope.nonce,
        "issued_at": envelope.timestamp.isoformat(timespec="microseconds"),
        "expires_at": envelope.expires_at.isoformat(timespec="microseconds"),
        "now": now.isoformat(timespec="microseconds"),
        "ttl_seconds": envelope.ttl_seconds,
        "max_skew_seconds": max_skew_seconds,
    }


def _event_detail(
    rejection: _VerificationError,
    envelope: JCLPEnvelope | None,
    now: datetime,
) -> dict[str, object]:
    """Return the evidence detail for one rejection: identifiers, digests and bounds only."""
    detail: dict[str, object] = {
        "stage": rejection.stage.value,
        "rejection_code": rejection.code.value,
        "now": now.isoformat(timespec="microseconds"),
    }
    detail.update(rejection.detail)
    if envelope is not None:
        detail.update(
            {
                "envelope_message_id": str(envelope.message_id),
                "sender_identity": envelope.sender_identity,
                "recipient_identity": envelope.recipient_identity,
                "declared_payload_hash": envelope.payload_hash,
                "declared_payload_dtype": envelope.tensor_schema.dtype,
                "declared_payload_shape": list(envelope.tensor_schema.shape),
                "signer_key_id": envelope.signer_key_id,
            }
        )
    return detail
