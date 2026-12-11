"""Signed provenance manifests, derived status and artifact-chain verification.

Public surface of the provenance package: build and sign a manifest, verify it against a key and
an observed set of artifact digests, and derive the tier the evidence actually supports. Status is
always derived, never copied from the document (threat ``T-04``).
"""

from __future__ import annotations

from john_connor.models.entities import ProvenanceStatus
from john_connor.provenance.manifest import (
    ProvenanceManifest,
    manifest_digest,
    sign_manifest,
    verify_manifest_signature,
)
from john_connor.provenance.status import (
    DECLARED_STATUS_VALUES,
    ProvenanceEvidence,
    derive_status,
    normalize_declared_status,
    transition_allowed,
)
from john_connor.provenance.verify import (
    ALL_REASON_CODES,
    ArtifactVerifier,
    ProvenanceVerification,
    verify_artifacts,
    verify_manifest,
)

__all__ = [
    "ALL_REASON_CODES",
    "DECLARED_STATUS_VALUES",
    "ArtifactVerifier",
    "ProvenanceEvidence",
    "ProvenanceManifest",
    "ProvenanceStatus",
    "ProvenanceVerification",
    "derive_status",
    "manifest_digest",
    "normalize_declared_status",
    "sign_manifest",
    "transition_allowed",
    "verify_artifacts",
    "verify_manifest",
    "verify_manifest_signature",
]
