"""Adapter and compatibility endpoints (REQ-10, REQ-20..REQ-23, AC-17, threat ``T-05``).

This module is the interface layer for two resources:

``GET /compatibility``
    Resolves both registry records and delegates to
    :func:`john_connor.models.compatibility.assess_compatibility`. The handler itself contains no
    comparison logic: it projects the returned report. ``src == dst`` is admissible and yields the
    ``IDENTICAL`` verdict (the same registered checkpoint observed twice), not a malformed request.

``GET /adapters``, ``POST /adapters/fit``, ``POST /adapters/{id}/activate``
    Delegates to :class:`AdapterApplicationService`, the application seam for adapter fitting,
    persistence and the operator activation gate.

Fitting discipline
------------------
The endpoint never invents training data. The caller submits the exact paired matrices and the
models named in the body are resolved in the registry only for identity, fingerprints and declared
widths. The fitted adapter always carries held-out evidence: :func:`fit_adapter` splits the rows
once, fits on the training part and reports ``r2_test``/``baseline_delta`` on the untouched part.
An adapter that does not strictly beat the identity baseline is persisted as ``NO_GAIN`` and the
activation gate refuses it (REQ-23).

Signing is mandatory. An adapter manifest is only useful if it is signed, so a fit request must
name a key managed by :class:`~john_connor.provenance.keys.KeyManager` (a 32-hex key id or a local
key name). A missing or unavailable key is ``409 SIGNING_KEY_REQUIRED`` - never an unsigned
manifest, and never a fabricated signature.

Activation gate
---------------
Only a ``FITTED`` record with ``baseline_delta > 0`` may become ``ACTIVE``. Before the transition
the persisted signed manifest is read back, parsed, checked against the record's claims, and passed
through :meth:`AdapterStore.load`, which verifies the Ed25519 signature, the artifact digest, the
parameter budget, the declared widths and the *current* model fingerprints. A re-ingested
checkpoint (fingerprint drift, ``T-05``) therefore blocks activation with ``409``. Every fit and
activation appends exactly one ``audit_chain`` entry.

Application seam
----------------
:class:`AdapterApplicationService` lives in this module because the JC-044 target scope is the HTTP
surface; it contains orchestration only (resolves services, sequences the store/repositories and
maps errors) and no numerical work, which stays in ``latent_mapping``/``adapters``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Final, cast

import numpy as np
from fastapi import APIRouter, Depends, Path, Query, status
from numpy.typing import NDArray
from pydantic import ValidationError
from sqlalchemy import text

from john_connor.adapters import AdapterStore, default_adapter_registry
from john_connor.adapters.base import RepresentationAdapter
from john_connor.adapters.entity import AdapterManifest, AdapterRecord, AdapterStatus, AdapterType
from john_connor.adapters.store import ADAPTER_MEDIA_TYPE
from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.adapters import (
    AdapterFitRequest,
    AdapterFitResponse,
    AdapterListResponse,
    AdapterQuery,
    AdapterResponse,
    CompatibilityQuery,
    CompatibilityResponse,
)
from john_connor.api.schemas.common import ErrorEnvelope, Meta
from john_connor.bootstrap import ServiceContainer
from john_connor.core.clock import Clock
from john_connor.core.errors import (
    CompatibilityError,
    ConflictError,
    IntegrityError,
    JCError,
    NotFoundError,
    ValidationFailure,
)
from john_connor.core.hashing import canonical_digest, canonical_json_bytes
from john_connor.core.ids import uuid7
from john_connor.core.logging import current_request_id
from john_connor.latent_mapping.fitting import FittingReport, fit_adapter
from john_connor.models.compatibility import CompatibilityReport, assess_compatibility
from john_connor.models.entities import ModelRecord
from john_connor.models.registry import ModelRegistry
from john_connor.protocol.signing import derive_key_id
from john_connor.provenance.keys import KeyManager
from john_connor.storage.artifacts import ArtifactKind, ArtifactRef, ArtifactStore
from john_connor.storage.repositories import Repositories

__all__ = [
    "AdapterApplicationService",
    "AdapterNotActivatableError",
    "SigningKeyRequiredError",
    "get_adapter_service",
    "router",
]

router = APIRouter()

#: Media type of the persisted (canonical JSON) adapter manifest artifact.
_MANIFEST_MEDIA_TYPE: Final[str] = "application/json"

#: Audit action codes (``[A-Z][A-Z0-9_]{0,47}`` per the audit repository grammar).
_ADAPTER_ACTION_FITTED: Final[str] = "ADAPTER_FITTED"
_ADAPTER_ACTION_ACTIVATED: Final[str] = "ADAPTER_ACTIVATED"

#: Scale used to render floats as integers inside a canonical (float-free) audit payload.
_MICRO_UNITS: Final[int] = 1_000_000

#: Exact count for the paginated listing. Fixed SQL with one bind parameter; no interpolation.
_ADAPTER_COUNT_SQL: Final[str] = (
    "SELECT COUNT(*) FROM adapters WHERE (:status IS NULL OR status = :status)"
)

_ADAPTER_ID_PATH: Final[str] = "Canonical lowercase UUID of a persisted adapter."

_FORBIDDEN_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The resolved capability label cannot perform this operation.",
}
_NOT_FOUND_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "No such model or adapter.",
}
_CONFLICT_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The pair is incompatible, the adapter is not activatable, or no signing key "
    "is available.",
}
_UNPROCESSABLE_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "Invalid identifiers, arrays, split bounds or stored manifest.",
}
_TOO_LARGE_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The adapter family exceeds the hard 200,000-parameter budget.",
}


class SigningKeyRequiredError(ConflictError):
    """A fit request cannot obtain the mandatory Ed25519 signing key."""

    code = "jc.adapters.signing_key_required"
    title = "Adapter Signing Key Required"


class AdapterNotActivatableError(ConflictError):
    """The adapter is not eligible for the ``ACTIVE`` transition."""

    code = "jc.adapters.not_activatable"
    title = "Adapter Not Activatable"


@dataclass(frozen=True, slots=True)
class _SigningKey:
    """Resolved key material for one signing key (never serialised or logged)."""

    private_raw: bytes
    public_raw: bytes
    key_id: str


class AdapterApplicationService:
    """Orchestrates compatibility, fitting, persistence and the activation gate.

    Args:
        registry: Model registry used to resolve the pair and its current fingerprints.
        repositories: Typed repositories (adapters, artifacts, audit).
        artifacts: Content-addressed artifact store.
        clock: Injected UTC clock for identifiers and timestamps.
        key_manager: Ed25519 key material manager bound to the configured key directory.
    """

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        repositories: Repositories,
        artifacts: ArtifactStore,
        clock: Clock,
        key_manager: KeyManager,
    ) -> None:
        self._registry = registry
        self._repositories = repositories
        self._artifacts = artifacts
        self._clock = clock
        self._key_manager = key_manager
        self._store = AdapterStore(artifacts, clock)

    # ---------------------------------------------------------------------------------------------
    # Compatibility
    # ---------------------------------------------------------------------------------------------

    def compatibility(self, src_model_id: str, dst_model_id: str) -> CompatibilityReport:
        """Return the pairwise verdict for two registered checkpoints.

        Raises:
            ValidationFailure: An identifier is not canonical.
            NotFoundError: A checkpoint is not registered.
        """
        source = self._registry.get_model(src_model_id)
        destination = self._registry.get_model(dst_model_id)
        return assess_compatibility(source, destination)

    # ---------------------------------------------------------------------------------------------
    # Fit
    # ---------------------------------------------------------------------------------------------

    def fit(
        self,
        request: AdapterFitRequest,
        *,
        actor_role: Role,
    ) -> tuple[AdapterRecord, FittingReport]:
        """Fit, sign, persist and verify one adapter.

        Raises:
            ConflictError: The pair cannot exchange a representation.
            CompatibilityError: The submitted width disagrees with a registered model
                (``DIM_MISMATCH``).
            SigningKeyRequiredError: No managed signing key matches the request.
            AdapterBudgetError: The family exceeds the parameter budget (HTTP 413).
            ValidationFailure: The fit operands or key material are malformed.
        """
        source = self._registry.get_model(request.src_model_id)
        destination = self._registry.get_model(request.dst_model_id)
        report = assess_compatibility(source, destination)
        if not report.compatible_for_representation:
            raise ConflictError(
                "the model pair cannot exchange a latent representation",
                {
                    "verdict": report.verdict.value,
                    "reasons": [reason.value for reason in report.reasons],
                },
            )
        source_values = _as_matrix(request.source_values)
        target_values = _as_matrix(request.target_values)
        _require_declared_width(source_values, source, field="source_values")
        _require_declared_width(target_values, destination, field="target_values")
        signing = _resolve_signing_key(self._key_manager, request.signing_key_id)
        adapter, fitting = fit_adapter(
            request.adapter_type,
            source_values,
            target_values,
            seed=request.seed,
            test_fraction=request.test_fraction,
        )
        name = request.name or _generated_adapter_name(request.adapter_type, self._clock)
        manifest = self._store.save(
            cast(RepresentationAdapter, adapter),
            name=name,
            src_model=source,
            dst_model=destination,
            private_key_raw=signing.private_raw,
            signer_key_id=signing.key_id,
            fit_report=fitting.to_adapter_fit_report(),
        )
        # Verify what we are about to persist: signature, artifact digest, declared widths and the
        # two current fingerprints. A failure here aborts before any database row exists.
        self._store.load(
            manifest,
            public_key_raw=signing.public_raw,
            current_src_model=source,
            current_dst_model=destination,
            adapter_factory=default_adapter_registry(),
        )
        manifest_reference = self._artifacts.put_bytes(
            _manifest_bytes(manifest),
            kind=ArtifactKind.MANIFEST,
            media_type=_MANIFEST_MEDIA_TYPE,
        )
        created_at = self._clock.now()
        status = AdapterStatus.FITTED if fitting.beats_identity else AdapterStatus.NO_GAIN
        record = AdapterRecord(
            id=str(uuid7(self._clock)),
            name=name,
            adapter_type=request.adapter_type,
            src_model_id=source.id,
            dst_model_id=destination.id,
            src_dim=fitting.src_dim,
            dst_dim=fitting.dst_dim,
            parameter_count=fitting.parameter_count,
            artifact_hash=manifest.artifact_hash,
            manifest_hash=manifest_reference.hash,
            status=status,
            r2_score=fitting.r2_test,
            baseline_delta=fitting.baseline_delta,
            created_at=created_at,
        )
        actor = _actor(actor_role)
        weights_reference = _artifact_reference(
            self._artifacts,
            manifest.artifact_hash,
            kind=ArtifactKind.ADAPTER,
            media_type=ADAPTER_MEDIA_TYPE,
            created_at=created_at,
        )
        with self._repositories.transaction():
            self._repositories.artifacts.register(weights_reference)
            self._repositories.artifacts.register(manifest_reference)
            persisted = self._repositories.adapters.add(record)
            self._repositories.audit.append(
                actor=actor,
                action=_ADAPTER_ACTION_FITTED,
                subject=persisted.id,
                payload_hash=_fit_audit_digest(persisted, fitting, actor=actor),
                occurred_at=self._clock.now(),
            )
        return persisted, fitting

    # ---------------------------------------------------------------------------------------------
    # Activation
    # ---------------------------------------------------------------------------------------------

    def activate(self, adapter_id: str, *, actor_role: Role) -> AdapterRecord:
        """Promote a ``FITTED`` adapter to ``ACTIVE`` after full manifest verification.

        Activation of an already ``ACTIVE`` adapter is idempotent: the repository state is returned
        unchanged and no second audit entry is written, because no state transition occurred.

        Raises:
            NotFoundError: The adapter does not exist.
            AdapterNotActivatableError: The status, evidence, manifest, key or current model
                fingerprints do not satisfy the gate.
        """
        record = self._repositories.adapters.get(adapter_id)
        if record.status is AdapterStatus.ACTIVE:
            return record
        _require_activatable(record)
        self._verify_persisted_manifest(record)
        actor = _actor(actor_role)
        with self._repositories.transaction():
            activated = self._repositories.adapters.activate(record.id)
            self._repositories.audit.append(
                actor=actor,
                action=_ADAPTER_ACTION_ACTIVATED,
                subject=activated.id,
                payload_hash=_activation_audit_digest(record, activated, actor=actor),
                occurred_at=self._clock.now(),
            )
        return activated

    # ---------------------------------------------------------------------------------------------
    # Listing
    # ---------------------------------------------------------------------------------------------

    def list_adapters(
        self,
        *,
        status_filter: AdapterStatus | None,
        limit: int,
        offset: int,
    ) -> tuple[list[AdapterRecord], int]:
        """Return one page of adapters plus the exact total for the same filter."""
        records = self._repositories.adapters.list(
            status=status_filter,
            limit=limit,
            offset=offset,
        )
        return records, _count_adapters(self._repositories, status_filter)

    # ---------------------------------------------------------------------------------------------
    # Manifest verification
    # ---------------------------------------------------------------------------------------------

    def _verify_persisted_manifest(self, record: AdapterRecord) -> None:
        """Read, parse and cryptographically verify the record's signed manifest.

        Raises:
            AdapterNotActivatableError: Any part of the manifest, key or fingerprint binding fails.
        """
        manifest = self._read_manifest(record)
        _require_manifest_matches(manifest, record)
        public_key = _find_public_key(self._key_manager, manifest.signer_key_id)
        if public_key is None:
            raise AdapterNotActivatableError(
                "the adapter manifest signer key is not available in the local key directory",
                {"reason": "SIGNING_KEY_UNAVAILABLE", "adapter_id": record.id},
            )
        try:
            source = self._registry.get_model(record.src_model_id)
            destination = self._registry.get_model(record.dst_model_id)
        except NotFoundError as exc:
            raise AdapterNotActivatableError(
                "an adapter model is no longer registered",
                {"reason": "MODEL_MISSING", "adapter_id": record.id},
            ) from exc
        try:
            self._store.load(
                manifest,
                public_key_raw=public_key,
                current_src_model=source,
                current_dst_model=destination,
                adapter_factory=default_adapter_registry(),
            )
        except JCError as exc:
            raise AdapterNotActivatableError(
                "the persisted adapter manifest failed verification",
                {"reason": exc.code, "adapter_id": record.id},
            ) from exc

    def _read_manifest(self, record: AdapterRecord) -> AdapterManifest:
        """Read and parse the manifest artifact referenced by ``record``.

        Raises:
            AdapterNotActivatableError: The artifact is missing, corrupt or not a valid manifest.
        """
        try:
            payload = self._artifacts.read_bytes(record.manifest_hash)
        except JCError as exc:
            raise AdapterNotActivatableError(
                "the adapter manifest artifact is unavailable",
                {"reason": "MANIFEST_UNAVAILABLE", "adapter_id": record.id},
            ) from exc
        try:
            document: object = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AdapterNotActivatableError(
                "the adapter manifest artifact is not valid UTF-8 JSON",
                {"reason": "MANIFEST_MALFORMED", "adapter_id": record.id},
            ) from exc
        if not isinstance(document, dict):
            raise AdapterNotActivatableError(
                "the adapter manifest artifact is not a JSON object",
                {"reason": "MANIFEST_MALFORMED", "adapter_id": record.id},
            )
        try:
            return AdapterManifest.model_validate(document)
        except (ValidationError, JCError) as exc:
            raise AdapterNotActivatableError(
                "the adapter manifest artifact does not satisfy the manifest schema",
                {"reason": "MANIFEST_MALFORMED", "adapter_id": record.id},
            ) from exc


def get_adapter_service(
    container: Annotated[ServiceContainer, Depends(get_container)],
) -> AdapterApplicationService:
    """Compose the adapter application service from the container's singletons."""
    return AdapterApplicationService(
        registry=container.registry,
        repositories=container.repositories,
        artifacts=container.artifacts,
        clock=container.clock,
        key_manager=KeyManager(container.settings.resolved_key_dir, container.clock),
    )


# --------------------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------------------


@router.get(
    "/compatibility",
    response_model=CompatibilityResponse,
    tags=["compatibility"],
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Compare two registered checkpoints and return the exact verdict (auditor).",
)
def get_compatibility(
    query: Annotated[CompatibilityQuery, Query()],
    service: Annotated[AdapterApplicationService, Depends(get_adapter_service)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> CompatibilityResponse:
    """Delegate the verdict to the domain service and project the report.

    ``src == dst`` is valid and returns ``IDENTICAL``: the same registered checkpoint compared with
    itself has identical weights, so only weight swappability is asserted - never semantic
    equivalence.
    """
    return CompatibilityResponse.from_report(service.compatibility(query.src, query.dst))


@router.get(
    "/adapters",
    response_model=AdapterListResponse,
    tags=["adapters"],
    responses={status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE},
    summary="List persisted adapters, newest first (auditor).",
)
def list_adapters(
    query: Annotated[AdapterQuery, Query()],
    service: Annotated[AdapterApplicationService, Depends(get_adapter_service)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> AdapterListResponse:
    """Return one page of adapter records and the exact total for the filter."""
    records, total = service.list_adapters(
        status_filter=query.status,
        limit=query.limit,
        offset=query.offset,
    )
    return AdapterListResponse(
        data=[AdapterResponse.from_record(record) for record in records],
        meta=Meta(total=total, limit=query.limit, offset=query.offset),
    )


@router.post(
    "/adapters/fit",
    response_model=AdapterFitResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["adapters"],
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN_RESPONSE,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_409_CONFLICT: _CONFLICT_RESPONSE,
        status.HTTP_413_CONTENT_TOO_LARGE: _TOO_LARGE_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Fit, sign and persist one declarative adapter from paired arrays (researcher).",
)
def fit_adapter_endpoint(
    body: AdapterFitRequest,
    service: Annotated[AdapterApplicationService, Depends(get_adapter_service)],
    role: Annotated[Role, Depends(require_role(Role.RESEARCHER))],
) -> AdapterFitResponse:
    """Fit, sign and persist one adapter, returning its held-out evidence.

    ``source_values`` and ``target_values`` are mandatory: the endpoint never synthesises training
    data. Each matrix is a rectangular JSON array of finite numbers with at most 512 rows and 512
    columns. The named models are resolved in the registry and must share a residual width that
    admits a representation mapping.

    ``signing_key_id`` names an Ed25519 key managed by the local key directory (the 32-hex manifest
    key id, the full 64-hex key id printed by ``jc keys list``, or the key name). Signing is not
    optional: without an available key the request fails with ``409 SIGNING_KEY_REQUIRED`` and no
    adapter, artifact or audit entry is created - the platform never fabricates a signature.
    """
    record, report = service.fit(body, actor_role=role)
    return AdapterFitResponse.from_report(record, report)


@router.post(
    "/adapters/{adapter_id}/activate",
    response_model=AdapterResponse,
    tags=["adapters"],
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN_RESPONSE,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_409_CONFLICT: _CONFLICT_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Activate a fitted adapter that beats its identity baseline (operator).",
)
def activate_adapter(
    adapter_id: Annotated[str, Path(min_length=1, max_length=64, description=_ADAPTER_ID_PATH)],
    service: Annotated[AdapterApplicationService, Depends(get_adapter_service)],
    role: Annotated[Role, Depends(require_role(Role.OPERATOR))],
) -> AdapterResponse:
    """Delegate the gate to the application service and project the activated record."""
    return AdapterResponse.from_record(service.activate(adapter_id, actor_role=role))


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def _as_matrix(values: list[list[float]]) -> NDArray[np.float64]:
    """Return the validated JSON matrix as a contiguous ``float64`` array."""
    return np.asarray(values, dtype=np.float64)


def _require_declared_width(
    matrix: NDArray[np.float64],
    model: ModelRecord,
    *,
    field: str,
) -> None:
    """Enforce that the submitted width equals the model's declared hidden size.

    Raises:
        CompatibilityError: The widths differ (``DIM_MISMATCH``).
    """
    actual = int(matrix.shape[1])
    declared = model.architecture.hidden_size
    if actual != declared:
        raise CompatibilityError(
            "the submitted array width does not match the registered model",
            {
                "reason": "DIM_MISMATCH",
                "field": field,
                "declared": declared,
                "actual": actual,
                "model_id": model.id,
            },
        )


def _resolve_signing_key(key_manager: KeyManager, reference: str | None) -> _SigningKey:
    """Resolve the requested Ed25519 key from the managed key directory.

    A reference is a key id (the 32-hex ``sha256`` prefix used by manifests, or the full 64-hex
    digest exposed by ``jc keys list``) or a local key name. Key ids are preferred because they are
    content-derived. The manifest claim always receives the 32-hex form that
    :func:`~john_connor.protocol.signing.derive_key_id` defines.

    Raises:
        SigningKeyRequiredError: No reference was supplied, or no managed key matches it.
    """
    if reference is None:
        raise SigningKeyRequiredError(
            "adapter fitting requires a managed Ed25519 signing key",
            {"reason": "SIGNING_KEY_REQUIRED"},
        )
    for metadata in key_manager.list():
        if reference not in {metadata.name, metadata.key_id, metadata.key_id[:32]}:
            continue
        public_raw = key_manager.load_public(metadata.name)
        return _SigningKey(
            private_raw=key_manager.load_private(metadata.name),
            public_raw=public_raw,
            key_id=derive_key_id(public_raw),
        )
    try:
        public_raw = key_manager.load_public(reference)
        private_raw = key_manager.load_private(reference)
    except (NotFoundError, ValidationFailure) as exc:
        raise SigningKeyRequiredError(
            "adapter fitting requires a managed Ed25519 signing key",
            {"reason": "SIGNING_KEY_REQUIRED"},
        ) from exc
    return _SigningKey(
        private_raw=private_raw,
        public_raw=public_raw,
        key_id=derive_key_id(public_raw),
    )


def _find_public_key(key_manager: KeyManager, key_id: str | None) -> bytes | None:
    """Return the raw public key for a 32-hex manifest key id, or ``None`` when unavailable."""
    if key_id is None:
        return None
    for metadata in key_manager.list():
        if key_id not in {metadata.key_id, metadata.key_id[:32]}:
            continue
        try:
            return key_manager.load_public(metadata.name)
        except JCError:
            return None
    return None


def _require_activatable(record: AdapterRecord) -> None:
    """Require ``FITTED`` status and strictly positive held-out evidence.

    Raises:
        AdapterNotActivatableError: The status or evidence does not satisfy REQ-23.
    """
    if record.status is not AdapterStatus.FITTED:
        raise AdapterNotActivatableError(
            "only a FITTED adapter can be activated",
            {"reason": record.status.value, "adapter_id": record.id},
        )
    if record.r2_score is None or record.baseline_delta is None:
        raise AdapterNotActivatableError(
            "activation requires held-out evaluation evidence",
            {"reason": "EVIDENCE_MISSING", "adapter_id": record.id},
        )
    if record.baseline_delta <= 0.0:
        raise AdapterNotActivatableError(
            "adapter does not beat the identity baseline and cannot be activated",
            {"reason": "NO_GAIN", "adapter_id": record.id},
        )


def _require_manifest_matches(manifest: AdapterManifest, record: AdapterRecord) -> None:
    """Require the signed manifest and the registry row to describe the same adapter.

    Raises:
        AdapterNotActivatableError: Any identity, dimension or artifact claim differs.
    """
    mismatched = (
        manifest.name != record.name
        or manifest.adapter_type is not record.adapter_type
        or manifest.src_model_id != record.src_model_id
        or manifest.dst_model_id != record.dst_model_id
        or manifest.src_dim != record.src_dim
        or manifest.dst_dim != record.dst_dim
        or manifest.parameter_count != record.parameter_count
        or manifest.artifact_hash != record.artifact_hash
    )
    if mismatched:
        raise AdapterNotActivatableError(
            "the signed manifest does not match the persisted adapter row",
            {"reason": "MANIFEST_RECORD_MISMATCH", "adapter_id": record.id},
        )


def _manifest_bytes(manifest: AdapterManifest) -> bytes:
    """Serialize a signed manifest as canonical (float-free) JSON bytes.

    The signature covers :meth:`AdapterManifest.canonical_claims`, not this serialisation, so the
    document can be parsed and revalidated later without weakening verification.
    """
    return canonical_json_bytes(
        {
            "version": int(manifest.version),
            "name": manifest.name,
            "adapter_type": manifest.adapter_type.value,
            "src_model_id": manifest.src_model_id,
            "dst_model_id": manifest.dst_model_id,
            "src_model_fingerprint": manifest.src_model_fingerprint,
            "dst_model_fingerprint": manifest.dst_model_fingerprint,
            "src_dim": manifest.src_dim,
            "dst_dim": manifest.dst_dim,
            "parameter_count": manifest.parameter_count,
            "artifact_hash": manifest.artifact_hash,
            "created_at": manifest.created_at.isoformat(),
            "code_version": manifest.code_version,
            "signature": manifest.signature,
            "signer_key_id": manifest.signer_key_id,
        }
    )


def _artifact_reference(
    artifacts: ArtifactStore,
    digest: str,
    *,
    kind: ArtifactKind,
    media_type: str,
    created_at: datetime,
) -> ArtifactRef:
    """Rebuild the reference of an artifact the adapter store already wrote."""
    return ArtifactRef(
        hash=digest,
        kind=kind,
        media_type=media_type,
        size_bytes=artifacts.size(digest),
        path=artifacts.relative_path(digest),
        created_at=created_at,
    )


def _generated_adapter_name(adapter_type: AdapterType, clock: Clock) -> str:
    """Return a unique registry slug for a fit request that did not supply one."""
    return f"{adapter_type.value.replace('_', '-')}-{uuid7(clock).hex[:12]}"


def _actor(role: Role) -> str:
    """Return the ``role:subject`` actor string used by the audit chain."""
    return f"{role.value}:api"


def _micro(value: float) -> int:
    """Render a finite float as an integer millionth for a canonical audit payload."""
    return round(value * _MICRO_UNITS)


def _fit_audit_digest(record: AdapterRecord, report: FittingReport, *, actor: str) -> str:
    """Return the float-free audit payload digest for one persisted fit."""
    return canonical_digest(
        {
            "action": _ADAPTER_ACTION_FITTED,
            "actor": actor,
            "request_id": current_request_id() or "unbound",
            "adapter_id": record.id,
            "name": record.name,
            "adapter_type": record.adapter_type.value,
            "src_model_id": record.src_model_id,
            "dst_model_id": record.dst_model_id,
            "status": record.status.value,
            "parameter_count": record.parameter_count,
            "artifact_hash": record.artifact_hash,
            "manifest_hash": record.manifest_hash,
            "r2_test_micro": _micro(report.r2_test),
            "baseline_delta_micro": _micro(report.baseline_delta),
            "n_train": report.n_train,
            "n_test": report.n_test,
            "seed": report.seed,
        }
    )


def _activation_audit_digest(
    before: AdapterRecord,
    after: AdapterRecord,
    *,
    actor: str,
) -> str:
    """Return the float-free audit payload digest for one activation transition."""
    return canonical_digest(
        {
            "action": _ADAPTER_ACTION_ACTIVATED,
            "actor": actor,
            "request_id": current_request_id() or "unbound",
            "adapter_id": after.id,
            "name": after.name,
            "from_status": before.status.value,
            "to_status": after.status.value,
            "manifest_hash": after.manifest_hash,
            "artifact_hash": after.artifact_hash,
            "parameter_count": after.parameter_count,
            "baseline_delta_micro": _micro(after.baseline_delta or 0.0),
        }
    )


def _count_adapters(repositories: Repositories, status_filter: AdapterStatus | None) -> int:
    """Return the exact number of adapter rows matching ``status_filter``.

    The JC-013 repository surface exposes a page but no count, and the paginated contract requires
    an exact ``meta.total``. A fixed, parameter-bound ``COUNT`` is used here instead of a truncated
    page length; no caller-supplied text is interpolated into the statement.
    """
    with repositories.database.transaction(write=False) as connection:
        value = connection.execute(
            text(_ADAPTER_COUNT_SQL),
            {"status": None if status_filter is None else status_filter.value},
        ).scalar_one()
    if isinstance(value, bool) or not isinstance(value, int):
        raise IntegrityError(
            "adapter count query did not return an integer",
            {"value_type": type(value).__name__},
        )
    return value
