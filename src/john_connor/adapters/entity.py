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

from datetime import datetime
from enum import StrEnum
from typing import ClassVar, Final, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from john_connor.core.errors import ValidationFailure
from john_connor.models.entities import (
    require_canonical_uuid,
    require_sha256_hex,
    require_slug,
    require_utc_datetime,
)

__all__ = [
    "MAX_ADAPTER_PARAMETERS",
    "AdapterRecord",
    "AdapterStatus",
    "AdapterType",
]

#: SPEC section 3.5 / AC-18: the budget is enforced at construction, before any training epoch.
MAX_ADAPTER_PARAMETERS: Final[int] = 200_000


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
