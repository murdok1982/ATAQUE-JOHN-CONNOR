"""Forensics endpoints: export a bundle, inspect its manifest, verify it offline."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Path, status

from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.common import ErrorEnvelope
from john_connor.api.schemas.forensics import (
    BUNDLE_ID_PATTERN,
    BundleExportRequest,
    BundleExportResponse,
    BundleMetadataResponse,
    BundleVerifyRequest,
    BundleVerifyResponse,
)
from john_connor.bootstrap import ServiceContainer
from john_connor.core.errors import NotFoundError, ValidationFailure
from john_connor.forensics.export import export_bundle, verify_bundle

__all__ = ["router"]

router = APIRouter(tags=["forensics"])
_MANIFEST_MAX_BYTES = 1_048_576

_FORBIDDEN = {
    "model": ErrorEnvelope,
    "description": "Capability label cannot perform this operation.",
}
_NOT_FOUND = {"model": ErrorEnvelope, "description": "No such bundle."}
_UNPROCESSABLE = {"model": ErrorEnvelope, "description": "Invalid bundle id, window or bundle."}


@router.post(
    "/forensics/export",
    response_model=BundleExportResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Write a self-contained evidence bundle with a SHA-256 manifest (operator).",
)
def export_forensics_bundle(
    body: BundleExportRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    role: Annotated[Role, Depends(require_role(Role.OPERATOR))],
) -> BundleExportResponse:
    exported = export_bundle(
        repositories=container.repositories,
        clock=container.clock,
        root=container.settings.data_dir / "bundles",
        artifacts=container.artifacts,
        since=body.since,
        until=body.until,
        exported_by=f"api.{role.value}",
    )
    return BundleExportResponse(
        bundle_id=exported.bundle_id,
        manifest_hash=exported.manifest_hash,
        payload_hash=exported.payload_hash,
        audit_count=exported.audit_count,
        event_count=exported.event_count,
        created_at=exported.created_at,
    )


@router.get(
    "/forensics/bundles/{bundle_id}",
    response_model=BundleMetadataResponse,
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Read one exported bundle manifest (auditor).",
)
def get_forensics_bundle(
    bundle_id: Annotated[str, Path(pattern=BUNDLE_ID_PATTERN)],
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> BundleMetadataResponse:
    directory = container.settings.data_dir / "bundles" / bundle_id
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise NotFoundError("evidence bundle not found", {"bundle_id": bundle_id})
    raw = manifest_path.read_bytes()
    if len(raw) > _MANIFEST_MAX_BYTES:
        raise ValidationFailure("bundle manifest exceeds the size ceiling")
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValidationFailure("bundle manifest is malformed") from exc
    if not isinstance(manifest, dict):
        raise ValidationFailure("bundle manifest must be a JSON object")
    verification = verify_bundle(directory)
    if verification.manifest_hash is None:
        raise NotFoundError("evidence bundle not found", {"bundle_id": bundle_id})
    return BundleMetadataResponse(
        bundle_id=bundle_id,
        bundle_version=str(manifest.get("bundle_version", "")),
        created_at=datetime.fromisoformat(str(manifest.get("created_at", ""))),
        exported_by=str(manifest.get("exported_by", "")),
        manifest_hash=str(manifest.get("manifest_hash", "")),
        payload_hash=str(manifest.get("payload_hash", "")),
        audit_count=int(manifest.get("audit_count", 0)),
        event_count=int(manifest.get("event_count", 0)),
        audit_first_seq=manifest.get("audit_first_seq"),
        limitation=str(manifest.get("limitation", "")),
    )


@router.post(
    "/forensics/verify",
    response_model=BundleVerifyResponse,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Verify an exported bundle offline, naming the first invalid audit sequence (auditor).",
)
def verify_forensics_bundle(
    body: BundleVerifyRequest,
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> BundleVerifyResponse:
    directory = container.settings.data_dir / "bundles" / body.bundle_id
    result = verify_bundle(directory)
    return BundleVerifyResponse(
        bundle_id=body.bundle_id,
        valid=result.valid,
        reason=result.reason,
        first_invalid_seq=result.first_invalid_seq,
        audit_count=result.audit_count,
        event_count=result.event_count,
        manifest_hash=result.manifest_hash,
        payload_hash=result.payload_hash,
    )
