"""Domain entities for declarative cross-model representation adapters.

An adapter is an artifact plus a contract: it maps width ``src_dim`` of one registered model into
width ``dst_dim`` of another, its parameter budget is a schema constraint, and it may only be
``ACTIVE`` when it carries held-out evidence that it beats the identity baseline. The entity never
loads weights; :mod:`john_connor.adapters.store` and :mod:`john_connor.adapters.base` own the bytes
and the maths.

Validation policy follows :mod:`john_connor.models.entities`: ranges are declarative fields, while
semantic invariants raise typed :class:`john_connor.core.errors.ValidationFailure`.
"""

from __future__ import annotations

import hmac
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from john_connor.core.errors import ValidationFailure
from john_connor.core.hashing import canonical_digest
from john_connor.models.entities import (
    require_canonical_uuid,
    require_sha256_hex,
    require_slug,
    require_utc_datetime,
)

__all__ = [
    "ADAPTER_MANIFEST_VERSION",
    "DST_FINGERPRINT_DRIFT",
    "MAX_ADAPTER_PARAMETERS",
    "SRC_FINGERPRINT_DRIFT",
    "AdapterManifest",
    "AdapterRecord",
    "AdapterStatus",
    "AdapterType",
    "manifest_digest",
    "require_adapter_type",
]

#: SPEC section 3.5 / AC-18: the budget is enforced at construction, before any training epoch.
MAX_ADAPTER_PARAMETERS: Final[int] = 200_000

#: The only adapter manifest schema version this runtime produces or accepts.
ADAPTER_MANIFEST_VERSION: Final[int] = 1

#: Stable reason codes returned by :meth:`AdapterManifest.fingerprint_drift`.
SRC_FINGERPRINT_DRIFT: Final[str] = "SRC_FINGERPRINT_DRIFT"
DST_FINGERPRINT_DRIFT: Final[str] = "DST_FINGERPRINT_DRIFT"

_SIGNATURE_HEX_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{128}")
_SIGNER_KEY_ID_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{32}")
_CODE_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:+-]{0,127}")
_MAX_PREVIEW_CHARS: Final[int] = 128


class AdapterType(StrEnum):
    """The five admissible adapter families. No other type is loadable."""

    IDENTITY = "identity"
    AFFINE = "affine"
    ORTHOGONAL = "orthogonal"
    CCA_PROJECTION = "cca_projection"
    MLP_SHALLOW = "mlp_shallow"


class AdapterStatus(StrEnum):
    """Lifecycle of an adapter artifact.

    ``NO_GAIN`` is a first-class outcome, not an error: an adapter that does not beat identity is
    recorded and retained as evidence (REQ-23). ``ACTIVE`` requires operator approval plus held-out
    metrics; it is never derived from training-set performance.
    """

    DRAFT = "DRAFT"
    FITTED = "FITTED"
    NO_GAIN = "NO_GAIN"
    ACTIVE = "ACTIVE"
    RETIRED = "RETIRED"


class _AdapterModel(BaseModel):
    """Frozen, closed-schema base for adapter value objects."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=False,
    )


class AdapterRecord(_AdapterModel):
    """Registry row for a fitted adapter artifact and its held-out evidence."""

    id: str
    name: str
    adapter_type: AdapterType
    src_model_id: str
    dst_model_id: str
    src_dim: int = Field(gt=0)
    dst_dim: int = Field(gt=0)
    parameter_count: int = Field(ge=0, le=MAX_ADAPTER_PARAMETERS)
    artifact_hash: str
    manifest_hash: str
    train_run_id: str | None = None
    r2_score: float | None = Field(default=None, allow_inf_nan=False)
    baseline_delta: float | None = Field(default=None, allow_inf_nan=False)
    status: AdapterStatus
    created_at: datetime

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="id")

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        return require_slug(value, field="name")

    @field_validator("src_model_id")
    @classmethod
    def _check_src_model_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="src_model_id")

    @field_validator("dst_model_id")
    @classmethod
    def _check_dst_model_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="dst_model_id")

    @field_validator("train_run_id")
    @classmethod
    def _check_train_run_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_canonical_uuid(value, field="train_run_id")

    @field_validator("artifact_hash")
    @classmethod
    def _check_artifact_hash(cls, value: str) -> str:
        return require_sha256_hex(value, field="artifact_hash")

    @field_validator("manifest_hash")
    @classmethod
    def _check_manifest_hash(cls, value: str) -> str:
        return require_sha256_hex(value, field="manifest_hash")

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="created_at")

    @model_validator(mode="after")
    def _check_type_and_status(self) -> Self:
        if self.adapter_type is AdapterType.IDENTITY:
            if self.parameter_count != 0:
                raise ValidationFailure(
                    "an identity adapter has no parameters (parameter_count must be 0)",
                    {"field": "parameter_count", "parameter_count": self.parameter_count},
                )
            if self.src_dim != self.dst_dim:
                raise ValidationFailure(
                    "an identity adapter requires src_dim == dst_dim",
                    {"field": "dst_dim", "src_dim": self.src_dim, "dst_dim": self.dst_dim},
                )
        if self.status is AdapterStatus.ACTIVE:
            if self.r2_score is None:
                raise ValidationFailure(
                    "ACTIVE requires a held-out r2_score",
                    {"field": "r2_score", "status": self.status.value},
                )
            if self.baseline_delta is None or self.baseline_delta <= 0:
                raise ValidationFailure(
                    "ACTIVE requires a positive baseline_delta against the identity baseline",
                    {"field": "baseline_delta", "baseline_delta": self.baseline_delta},
                )
        return self


def require_adapter_type(value: object, *, field: str = "adapter_type") -> AdapterType:
    """Return ``value`` as an :class:`AdapterType`, rejecting unknown families.

    Args:
        value: An :class:`AdapterType` member or one of its lowercase string values.
        field: Field name used in the error payload.

    Raises:
        ValidationFailure: When the value is neither a member nor a known string value. The closed
            enum is the only source of adapter behaviour, so an unknown value can never reach a
            factory lookup.
    """
    if isinstance(value, AdapterType):
        return value
    if isinstance(value, str):
        try:
            return AdapterType(value)
        except ValueError as exc:
            raise ValidationFailure(
                "unknown adapter type",
                {
                    "field": field,
                    "value": _preview(value),
                    "allowed": [member.value for member in AdapterType],
                },
            ) from exc
    raise ValidationFailure(
        "adapter type must be an AdapterType or its string value",
        {"field": field, "value_type": type(value).__name__},
    )


class AdapterManifest(_AdapterModel):
    """Version-1 signed manifest binding an adapter artifact to the models it was fitted on.

    The manifest is the adapter's identity claim. It records the *fingerprints* of the source and
    destination checkpoints (``T-05``), not just their registry ids, so a re-ingested model with new
    weights is detected as drift before any tensor is applied. The signature covers
    :meth:`canonical_claims` - every field except ``signature`` - with Ed25519 over the canonical
    JSON bytes, the same canonicalisation used by provenance manifests.

    ``signature`` may be absent while a manifest is being assembled; the store refuses to load an
    unsigned manifest. A ``signer_key_id`` without a signature is therefore allowed, but a signature
    without a key id is not.
    """

    version: Literal[1] = 1
    name: str
    adapter_type: AdapterType
    src_model_id: str
    dst_model_id: str
    src_model_fingerprint: str
    dst_model_fingerprint: str
    src_dim: int = Field(gt=0)
    dst_dim: int = Field(gt=0)
    parameter_count: int = Field(ge=0, le=MAX_ADAPTER_PARAMETERS)
    artifact_hash: str
    created_at: datetime
    code_version: str
    signature: str | None = None
    signer_key_id: str | None = None

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        return require_slug(value, field="name")

    @field_validator("adapter_type", mode="before")
    @classmethod
    def _check_adapter_type(cls, value: object) -> AdapterType:
        return require_adapter_type(value)

    @field_validator("src_model_id")
    @classmethod
    def _check_src_model_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="src_model_id")

    @field_validator("dst_model_id")
    @classmethod
    def _check_dst_model_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="dst_model_id")

    @field_validator("src_model_fingerprint")
    @classmethod
    def _check_src_model_fingerprint(cls, value: str) -> str:
        return require_sha256_hex(value, field="src_model_fingerprint")

    @field_validator("dst_model_fingerprint")
    @classmethod
    def _check_dst_model_fingerprint(cls, value: str) -> str:
        return require_sha256_hex(value, field="dst_model_fingerprint")

    @field_validator("artifact_hash")
    @classmethod
    def _check_artifact_hash(cls, value: str) -> str:
        return require_sha256_hex(value, field="artifact_hash")

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="created_at")

    @field_validator("code_version")
    @classmethod
    def _check_code_version(cls, value: str) -> str:
        if not isinstance(value, str) or _CODE_VERSION_RE.fullmatch(value) is None:
            raise ValidationFailure(
                "code_version must be a 1-128 character ASCII version token",
                {"field": "code_version", "value": _preview(value)},
            )
        return value

    @field_validator("signature")
    @classmethod
    def _check_signature(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _SIGNATURE_HEX_RE.fullmatch(value) is None:
            raise ValidationFailure(
                "signature must be 128 lowercase hexadecimal characters (Ed25519)",
                {"field": "signature"},
            )
        return value

    @field_validator("signer_key_id")
    @classmethod
    def _check_signer_key_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _SIGNER_KEY_ID_RE.fullmatch(value) is None:
            raise ValidationFailure(
                "signer_key_id must be 32 lowercase hexadecimal characters",
                {"field": "signer_key_id"},
            )
        return value

    @model_validator(mode="after")
    def _check_claims(self) -> Self:
        if self.signature is not None and self.signer_key_id is None:
            raise ValidationFailure(
                "a signed adapter manifest requires signer_key_id",
                {"field": "signer_key_id"},
            )
        if self.adapter_type is AdapterType.IDENTITY:
            if self.parameter_count != 0:
                raise ValidationFailure(
                    "an identity adapter has no parameters (parameter_count must be 0)",
                    {"field": "parameter_count", "parameter_count": self.parameter_count},
                )
            if self.src_dim != self.dst_dim:
                raise ValidationFailure(
                    "an identity adapter requires src_dim == dst_dim",
                    {"field": "dst_dim", "src_dim": self.src_dim, "dst_dim": self.dst_dim},
                )
        return self

    @property
    def is_signed(self) -> bool:
        """Return whether the manifest carries a signature."""
        return self.signature is not None

    def canonical_claims(self) -> dict[str, Any]:
        """Return the exact, float-free field set the signature covers.

        ``signature`` is excluded because a signature cannot cover itself. Every value is a JSON
        primitive; the timestamp is rendered as a fixed-width UTC instant so two processes encode
        identical bytes for the same claim.
        """
        return {
            "version": int(self.version),
            "name": self.name,
            "adapter_type": self.adapter_type.value,
            "src_model_id": self.src_model_id,
            "dst_model_id": self.dst_model_id,
            "src_model_fingerprint": self.src_model_fingerprint,
            "dst_model_fingerprint": self.dst_model_fingerprint,
            "src_dim": self.src_dim,
            "dst_dim": self.dst_dim,
            "parameter_count": self.parameter_count,
            "artifact_hash": self.artifact_hash,
            "created_at": _canonical_instant(self.created_at),
            "code_version": self.code_version,
            "signer_key_id": self.signer_key_id,
        }

    def fingerprint_drift(
        self,
        current_src_digest: str,
        current_dst_digest: str,
    ) -> tuple[str, ...]:
        """Return the fingerprint-drift reasons between this manifest and the current models.

        A drift check is the defence for ``T-05``: an adapter fitted on one set of weights is not
        valid for a checkpoint that has since been re-ingested under a different digest.

        Args:
            current_src_digest: Current ``weights_digest`` of the declared source model.
            current_dst_digest: Current ``weights_digest`` of the declared destination model.

        Returns:
            An empty tuple when both fingerprints still match; otherwise a deterministic tuple
            containing :data:`SRC_FINGERPRINT_DRIFT` and/or :data:`DST_FINGERPRINT_DRIFT`.

        Raises:
            ValidationFailure: When either digest is not 64 lowercase hexadecimal characters.
        """
        src = require_sha256_hex(current_src_digest, field="current_src_digest")
        dst = require_sha256_hex(current_dst_digest, field="current_dst_digest")
        reasons: list[str] = []
        if not hmac.compare_digest(src, self.src_model_fingerprint):
            reasons.append(SRC_FINGERPRINT_DRIFT)
        if not hmac.compare_digest(dst, self.dst_model_fingerprint):
            reasons.append(DST_FINGERPRINT_DRIFT)
        return tuple(reasons)


def manifest_digest(manifest: AdapterManifest) -> str:
    """Return the SHA-256 digest of an adapter manifest's canonical (unsigned) claims.

    The digest is stable across processes and serialisation order and ignores the signature, so
    the same claims produce the same identity whether or not they have been signed yet.
    """
    return canonical_digest(manifest.canonical_claims())


def _canonical_instant(value: datetime) -> str:
    """Return a fixed-width UTC instant string used in canonical claims."""
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _preview(value: object) -> str:
    """Return a bounded, log-safe preview of a rejected value."""
    rendered = value if isinstance(value, str) else repr(value)
    return rendered[:_MAX_PREVIEW_CHARS]
