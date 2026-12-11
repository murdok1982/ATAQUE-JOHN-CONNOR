"""Verification of provenance manifests against keys, artifact digests and freshness.

This module answers one question with evidence rather than opinion: *what tier does this manifest
actually support right now?* It performs no I/O except Ed25519 arithmetic; the artifact store is
reached through a duck-typed ``verify(digest) -> bool`` callable so the domain layer never imports
infrastructure (``ARCHITECTURE.md`` section 2.1).

Stable reason codes
-------------------
Every failure is reported as one of a closed set of codes, emitted in a fixed order so audit rows
and API responses are comparable across runs:

``MISSING_SIGNATURE``
    The manifest carries no signature.
``INVALID_SIGNATURE``
    A signature exists but did not verify, or no public key was supplied to check it against.
``ARTIFACT_MISSING``
    A declared artifact is not present in the supplied digest map (or not verifiable in the store).
``ARTIFACT_DIGEST_MISMATCH``
    A declared path maps to different bytes than the one the manifest names.
``EXPIRED``
    The manifest's ``expires_at`` is at or before the verification instant.
``DECLARED_STATUS_INVALID``
    The manifest claims a tier its evidence does not support, or declares a state that does not
    exist. The claim is recorded, never honoured.
``UNKNOWN_SUBJECT``
    No declared artifact could be matched, so the verifier knows nothing about this subject's bytes.

The status is always *derived* (see :func:`john_connor.provenance.status.derive_status`); an
expired manifest is additionally capped at ``DECLARED`` because a stale chain proves that a claim
was made, not that the bytes still are what was signed. ``VERIFIED`` requires a valid signature and
a complete digest match at the same instant.
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, Protocol

from john_connor.models.entities import ProvenanceStatus, require_utc_datetime
from john_connor.provenance.manifest import ProvenanceManifest, verify_manifest_signature
from john_connor.provenance.status import derive_status, normalize_declared_status

__all__ = [
    "ALL_REASON_CODES",
    "REASON_ARTIFACT_DIGEST_MISMATCH",
    "REASON_ARTIFACT_MISSING",
    "REASON_DECLARED_STATUS_INVALID",
    "REASON_EXPIRED",
    "REASON_INVALID_SIGNATURE",
    "REASON_MISSING_SIGNATURE",
    "REASON_UNKNOWN_SUBJECT",
    "ArtifactVerifier",
    "ProvenanceVerification",
    "verify_artifacts",
    "verify_manifest",
]

REASON_MISSING_SIGNATURE: Final[str] = "MISSING_SIGNATURE"
REASON_INVALID_SIGNATURE: Final[str] = "INVALID_SIGNATURE"
REASON_ARTIFACT_MISSING: Final[str] = "ARTIFACT_MISSING"
REASON_ARTIFACT_DIGEST_MISMATCH: Final[str] = "ARTIFACT_DIGEST_MISMATCH"
REASON_EXPIRED: Final[str] = "EXPIRED"
REASON_DECLARED_STATUS_INVALID: Final[str] = "DECLARED_STATUS_INVALID"
REASON_UNKNOWN_SUBJECT: Final[str] = "UNKNOWN_SUBJECT"

#: Canonical emission order. A reason tuple is always a subsequence of this tuple.
ALL_REASON_CODES: Final[tuple[str, ...]] = (
    REASON_MISSING_SIGNATURE,
    REASON_INVALID_SIGNATURE,
    REASON_ARTIFACT_MISSING,
    REASON_ARTIFACT_DIGEST_MISMATCH,
    REASON_EXPIRED,
    REASON_DECLARED_STATUS_INVALID,
    REASON_UNKNOWN_SUBJECT,
)


class ArtifactVerifier(Protocol):
    """The single method provenance verification needs from a content-addressed store."""

    def verify(self, digest: str) -> bool:
        """Return whether the store holds intact bytes for ``digest``."""
        ...  # pragma: no cover - protocol declaration only


@dataclass(frozen=True, slots=True)
class ProvenanceVerification:
    """The complete, immutable outcome of verifying one manifest.

    Attributes:
        valid: ``True`` only for a complete chain: a valid signature, every declared digest
            matched, and the manifest not expired.
        signature_valid: Whether an Ed25519 signature was present and verified.
        digests_matched: Whether every declared artifact digest was confirmed.
        expired: Whether the manifest is past its ``expires_at`` at the verification instant.
        status: The derived provenance tier. Never ``VERIFIED`` unless ``valid`` is true.
        reasons: Stable audit codes, in canonical order.
    """

    valid: bool
    signature_valid: bool
    digests_matched: bool
    expired: bool
    status: ProvenanceStatus
    reasons: tuple[str, ...]


def verify_manifest(
    manifest: ProvenanceManifest,
    public_key: bytes | None = None,
    artifact_hashes: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> ProvenanceVerification:
    """Verify a manifest's signature, artifact digests and freshness, then derive its status.

    Args:
        manifest: The manifest to verify. It is not modified.
        public_key: The 32-byte raw Ed25519 public key the caller resolved for
            ``manifest.signer_key_id``. ``None`` means no key is available, so a present signature
            cannot be confirmed and is reported as ``INVALID_SIGNATURE``.
        artifact_hashes: The digests the caller actually observed, keyed by the same relative paths
            the manifest names. ``None`` means the artifact chain was *not* checked: the status is
            then capped at ``DECLARED`` and no artifact reason is emitted, because absence of a
            check is not evidence of tampering.
        now: The verification instant (timezone-aware UTC). ``None`` falls back to the system clock
            and is only read when the manifest declares ``expires_at``; tests always pass it.

    Returns:
        A frozen :class:`ProvenanceVerification`.

    Raises:
        ValidationFailure: When ``now`` is naive or not expressed in UTC.
    """
    flags: set[str] = set()

    signature_valid = False
    if manifest.signature is None:
        flags.add(REASON_MISSING_SIGNATURE)
    elif public_key is None:
        flags.add(REASON_INVALID_SIGNATURE)
    else:
        signature_valid = verify_manifest_signature(manifest, public_key)
        if not signature_valid:
            flags.add(REASON_INVALID_SIGNATURE)

    digests_matched = False
    if artifact_hashes is not None:
        digests_matched, artifact_reasons = _match_artifact_hashes(manifest, artifact_hashes)
        flags.update(artifact_reasons)

    expired = _is_expired(manifest, now)
    if expired:
        flags.add(REASON_EXPIRED)

    declared = normalize_declared_status(manifest.declared_status)
    if declared is None:
        flags.add(REASON_DECLARED_STATUS_INVALID)

    status = derive_status(
        signed_manifest=manifest.signature is not None,
        manifest_valid=signature_valid,
        declared_status=manifest.declared_status if declared is not None else None,
        artifacts_matched=digests_matched,
    )
    if expired and status is ProvenanceStatus.VERIFIED:
        status = ProvenanceStatus.DECLARED
    claim_contradicted = (
        not signature_valid or expired or (artifact_hashes is not None and not digests_matched)
    )
    if declared is ProvenanceStatus.VERIFIED and claim_contradicted:
        flags.add(REASON_DECLARED_STATUS_INVALID)

    valid = signature_valid and digests_matched and not expired
    return ProvenanceVerification(
        valid=valid,
        signature_valid=signature_valid,
        digests_matched=digests_matched,
        expired=expired,
        status=status,
        reasons=_ordered_reasons(flags),
    )


def verify_artifacts(
    store: ArtifactVerifier,
    manifest: ProvenanceManifest,
) -> tuple[bool, tuple[str, ...]]:
    """Verify every artifact digest through a duck-typed content-addressed store.

    The store is addressed by digest, not by path: content addressing means identity *is* the hash,
    so a store that answers ``False`` for a digest either lacks the blob or holds corrupt bytes. The
    two cases are indistinguishable through this single boolean, and both break the chain, so the
    conservative code ``ARTIFACT_MISSING`` is reported. ``UNKNOWN_SUBJECT`` is added when not one
    declared artifact could be verified, which is the case where the verifier has no evidence about
    the subject at all.

    Args:
        store: Any object exposing ``verify(digest: str) -> bool`` (typically the artifact store).
        manifest: The manifest whose declared digests are checked.

    Returns:
        ``(all_matched, reasons)`` with reasons in canonical order.
    """
    flags: set[str] = set()
    matched = 0
    for _path, digest in sorted(manifest.artifacts.items()):
        if store.verify(digest):
            matched += 1
        else:
            flags.add(REASON_ARTIFACT_MISSING)
    if matched == 0:
        flags.add(REASON_UNKNOWN_SUBJECT)
    return matched == len(manifest.artifacts), _ordered_reasons(flags)


def _match_artifact_hashes(
    manifest: ProvenanceManifest,
    artifact_hashes: Mapping[str, str],
) -> tuple[bool, set[str]]:
    """Compare every declared artifact digest with the observed digest map.

    Returns:
        ``(all_matched, reasons)``; paths present in ``artifact_hashes`` but absent from the
        manifest are ignored, because a manifest describes its own subject and nothing more.
    """
    flags: set[str] = set()
    matched = 0
    for path, expected in manifest.artifacts.items():
        actual = artifact_hashes.get(path)
        if actual is None:
            flags.add(REASON_ARTIFACT_MISSING)
            continue
        if not _digests_equal(actual, expected):
            flags.add(REASON_ARTIFACT_DIGEST_MISMATCH)
            continue
        matched += 1
    if matched == 0:
        flags.add(REASON_UNKNOWN_SUBJECT)
    return (matched == len(manifest.artifacts), flags)


def _digests_equal(left: object, right: object) -> bool:
    """Compare two digests without leaking their common prefix.

    Digests are public (they are content identities), so constant-time comparison is a consistency
    measure rather than a secret-keeping one; it also makes the failure mode uniform for malformed
    input instead of raising on non-ASCII text.
    """
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    try:
        return hmac.compare_digest(left, right)
    except TypeError:
        return False


def _is_expired(manifest: ProvenanceManifest, now: datetime | None) -> bool:
    """Return whether ``now`` is at or past the manifest's ``expires_at``.

    Raises:
        ValidationFailure: When ``now`` is naive or not expressed in UTC.
    """
    if manifest.expires_at is None:
        return False
    instant = datetime.now(tz=UTC) if now is None else require_utc_datetime(now, field="now")
    return instant >= manifest.expires_at


def _ordered_reasons(flags: set[str]) -> tuple[str, ...]:
    """Return ``flags`` as a tuple in canonical :data:`ALL_REASON_CODES` order."""
    return tuple(code for code in ALL_REASON_CODES if code in flags)
