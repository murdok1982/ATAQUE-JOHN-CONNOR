"""Derivation of provenance status from verified evidence, never from a claim.

Threat ``T-04`` (spoofed provenance) states the rule this module exists to enforce: a provenance
manifest is *evidence*, not an authority. An artifact that says ``provenance_status = VERIFIED``
must not be believed because it says so; the status is recomputed from what the platform can
actually check - a signature over canonical claims, the digests of the artifacts it names, and the
freshness of the declaration.

The ladder
----------
``UNKNOWN < EXPERIMENTAL < DECLARED < VERIFIED``

* ``UNKNOWN`` - no usable evidence at all. A signed manifest whose signature does not verify is
  *worse* than no manifest: the claims cannot be attributed, so nothing in it is trusted.
* ``EXPERIMENTAL`` - bytes are present and hashed locally, but no declaration backs them. This is
  the true status of the subject checkpoints and the status every report must repeat.
* ``DECLARED`` - a signer attested the claim (or an unsigned manifest declares it). The signer's
  identity is bound, the content is still unverified against the artifact store.
* ``VERIFIED`` - a valid signature *and* every declared artifact digest matches. Only this
  conjunction reaches the top rung; no declared string can produce it.

A declared status can only *cap* the derived tier, never raise it: an unsigned manifest claiming
``VERIFIED`` derives ``DECLARED``, and a declaration of ``EXPERIMENTAL`` stays ``EXPERIMENTAL``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from john_connor.core.errors import ValidationFailure
from john_connor.models.entities import ProvenanceStatus

__all__ = [
    "DECLARED_STATUS_VALUES",
    "ProvenanceEvidence",
    "ProvenanceStatus",
    "derive_status",
    "normalize_declared_status",
    "transition_allowed",
]

#: The status values a manifest may *declare*. ``UNKNOWN`` is deliberately absent: it is the
#: absence of evidence, and a document cannot declare the absence of itself.
DECLARED_STATUS_VALUES: Final[tuple[str, ...]] = (
    ProvenanceStatus.EXPERIMENTAL.value,
    ProvenanceStatus.DECLARED.value,
    ProvenanceStatus.VERIFIED.value,
)

#: Forward transitions permitted by the ladder. Every transition to ``VERIFIED`` requires a prior
#: ``DECLARED`` state, which is what forces an explicit, auditable operator decision: there is no
#: path from ``UNKNOWN`` or ``EXPERIMENTAL`` straight to the top rung, because a single unchecked
#: manifest must never promote a subject in one step.
_TRANSITIONS: Final[dict[ProvenanceStatus, frozenset[ProvenanceStatus]]] = {
    ProvenanceStatus.UNKNOWN: frozenset(
        {
            ProvenanceStatus.UNKNOWN,
            ProvenanceStatus.EXPERIMENTAL,
            ProvenanceStatus.DECLARED,
        }
    ),
    ProvenanceStatus.EXPERIMENTAL: frozenset(
        {
            ProvenanceStatus.UNKNOWN,
            ProvenanceStatus.EXPERIMENTAL,
            ProvenanceStatus.DECLARED,
        }
    ),
    ProvenanceStatus.DECLARED: frozenset(
        {
            ProvenanceStatus.UNKNOWN,
            ProvenanceStatus.EXPERIMENTAL,
            ProvenanceStatus.DECLARED,
            ProvenanceStatus.VERIFIED,
        }
    ),
    ProvenanceStatus.VERIFIED: frozenset(
        {
            ProvenanceStatus.UNKNOWN,
            ProvenanceStatus.EXPERIMENTAL,
            ProvenanceStatus.DECLARED,
            ProvenanceStatus.VERIFIED,
        }
    ),
}


@dataclass(frozen=True, slots=True)
class ProvenanceEvidence:
    """The evidence a caller has gathered about one subject, before any tier is assigned.

    Attributes:
        signed_manifest: Whether a manifest carrying a signature exists.
        manifest_valid: Whether that signature verified against a trusted public key. Only
            meaningful when ``signed_manifest`` is true; a caller passing ``True`` without a
            signature is contradicted by the data and the flag is ignored.
        artifacts_matched: Whether every artifact digest named by the manifest matched the bytes
            the platform can read. Without a positive check here nothing can be ``VERIFIED``.
        declared_status: The status string the manifest asserts, if any. Recorded for audit; it
            never raises the derived tier.
        reasons: Opaque, stable audit codes supplied by the verifier. They live in
            :mod:`john_connor.provenance.verify`, which depends on this module, so they are typed
            as plain strings here to keep the dependency direction one-way.
    """

    signed_manifest: bool
    manifest_valid: bool
    artifacts_matched: bool
    declared_status: str | None = None
    reasons: tuple[str, ...] = ()

    def status(self) -> ProvenanceStatus:
        """Return the tier this evidence supports (see :func:`derive_status`)."""
        return derive_status(
            signed_manifest=self.signed_manifest,
            manifest_valid=self.manifest_valid,
            declared_status=self.declared_status,
            artifacts_matched=self.artifacts_matched,
        )


def normalize_declared_status(value: str | None) -> ProvenanceStatus | None:
    """Return the ladder state a declaration maps to, or ``None`` when it declares nothing.

    ``None``, a non-string, an unknown spelling and an explicit ``"UNKNOWN"`` all mean "no
    declaration". Callers that need to distinguish "absent" from "malformed" compare against this
    return value: a non-``None`` input that normalises to ``None`` is a malformed declaration and
    the verifier reports ``DECLARED_STATUS_INVALID``.

    Args:
        value: The declared status string as read from a manifest.

    Returns:
        ``EXPERIMENTAL``, ``DECLARED`` or ``VERIFIED`` when the declaration is legal, else ``None``.
    """
    if value is None or not isinstance(value, str):
        return None
    try:
        declared = ProvenanceStatus(value)
    except ValueError:
        return None
    if declared is ProvenanceStatus.UNKNOWN:
        return None
    return declared


def derive_status(
    *,
    signed_manifest: bool,
    manifest_valid: bool,
    declared_status: str | None,
    artifacts_matched: bool = False,
) -> ProvenanceStatus:
    """Derive the provenance tier from evidence; the declaration can only cap it.

    The four rules, in order:

    1. Signed and valid and every artifact matched -> ``VERIFIED``.
    2. Signed and valid but the artifact chain was not (or could not be) confirmed -> ``DECLARED``.
       A valid signature binds the *claim* to a key-holder; it says nothing about the bytes.
    3. Signed but the signature did not verify -> ``UNKNOWN``. Unattributable claims are discarded
       rather than downgraded to a declaration.
    4. Unsigned: the declaration decides, capped at ``DECLARED``; a declaration of
       ``EXPERIMENTAL`` stays ``EXPERIMENTAL``; no declaration means ``EXPERIMENTAL`` when local
       bytes were hashed and ``UNKNOWN`` when there is no evidence at all.

    Args:
        signed_manifest: Whether a manifest carrying a signature exists.
        manifest_valid: Whether the signature verified. Ignored when ``signed_manifest`` is false.
        declared_status: The status string the manifest asserts (``None`` when absent).
        artifacts_matched: Whether every declared artifact digest matched. Defaults to ``False``
            so an omitted check can never promote a subject.

    Returns:
        The derived :class:`ProvenanceStatus`.
    """
    if signed_manifest:
        if manifest_valid and artifacts_matched:
            return ProvenanceStatus.VERIFIED
        if manifest_valid:
            return ProvenanceStatus.DECLARED
        return ProvenanceStatus.UNKNOWN
    declared = normalize_declared_status(declared_status)
    if declared is None:
        return ProvenanceStatus.EXPERIMENTAL if artifacts_matched else ProvenanceStatus.UNKNOWN
    if declared is ProvenanceStatus.EXPERIMENTAL:
        return ProvenanceStatus.EXPERIMENTAL
    return ProvenanceStatus.DECLARED


def transition_allowed(current: ProvenanceStatus | str, target: ProvenanceStatus | str) -> bool:
    """Return whether the ladder permits ``current -> target``.

    This function encodes the *shape* of the ladder only; it holds no evidence and therefore cannot
    grant ``VERIFIED`` by itself. It exists so a service can reject an illegal state change before
    it writes anything:

    * No self-upgrade to ``VERIFIED``: the top rung is reachable only from ``DECLARED`` (or is a
      no-op when already there). A subject cannot jump from ``UNKNOWN``/``EXPERIMENTAL`` to
      ``VERIFIED`` in one step, which forces the declaration to be recorded first and keeps the
      promotion auditable.
    * Downgrades are always allowed. Evidence can be revoked (a tampered artifact, a rotated-away
      key, an expired manifest), and a system that cannot lower a status cannot react to
      compromise.
    * Every allowed transition is expected to be written to ``audit_chain`` by the caller; this
      module performs no I/O.

    Args:
        current: The recorded status (enum member or its exact string form).
        target: The requested status (enum member or its exact string form).

    Returns:
        ``True`` when the transition is legal.

    Raises:
        ValidationFailure: When either value is not a member of :class:`ProvenanceStatus`.
    """
    source_status = _require_status(current, field="current")
    target_status = _require_status(target, field="target")
    return target_status in _TRANSITIONS[source_status]


def _require_status(value: ProvenanceStatus | str, *, field: str) -> ProvenanceStatus:
    """Return ``value`` as a :class:`ProvenanceStatus` or reject it.

    Raises:
        ValidationFailure: When the value is not a member of :class:`ProvenanceStatus`.
    """
    if isinstance(value, ProvenanceStatus):
        return value
    try:
        return ProvenanceStatus(value)
    except ValueError as exc:
        raise ValidationFailure(
            f"{field} must be one of UNKNOWN, EXPERIMENTAL, DECLARED, VERIFIED",
            {"field": field, "value": str(value)[:128]},
        ) from exc
