"""Domain value objects for captured latent representations.

A :class:`RepresentationRecord` describes what was captured (layer, position strategy, shape,
dtype), the measured statistics of the tensor, and the content-addressed artifact that holds the
bytes. It contains no tensor data and performs no I/O: the extractor produces the array, the
artifact store owns the bytes, and this record is the immutable metadata row that ties them
together.

Validation policy follows :mod:`john_connor.models.entities`: ranges are declarative fields, while
semantic invariants (digest/UUID grammar, UTC discipline, the element cap) raise typed
:class:`john_connor.core.errors.ValidationFailure`.
"""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import ClassVar, Final, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from john_connor.core.errors import ValidationFailure
from john_connor.models.entities import (
    require_canonical_uuid,
    require_sha256_hex,
    require_utc_datetime,
)

__all__ = [
    "LAYER_INDEX_MAX",
    "MAX_TENSOR_ELEMENTS",
    "MAX_TENSOR_RANK",
    "SUPPORTED_REPRESENTATION_DTYPES",
    "PositionStrategy",
    "RepresentationRecord",
    "RepresentationStats",
]

#: A tensor rank above four is not produced by any supported architecture; SPEC section 6.5.
MAX_TENSOR_RANK: Final[int] = 4

#: ``64 * 1024 * 1024 / 4`` bytes worth of float32 elements: the ad-hoc capture ceiling.
MAX_TENSOR_ELEMENTS: Final[int] = 64 * 1024 * 1024 // 4  # 16_777_216

#: ``reprs.layer_index`` is ``CHECK BETWEEN 0 AND 64`` (ARCHITECTURE section 3).
LAYER_INDEX_MAX: Final[int] = 64

#: The registry only ever records float tensors; int8/uint8 exist on the wire, not in captures.
SUPPORTED_REPRESENTATION_DTYPES: Final[frozenset[str]] = frozenset(
    {"float32", "float16", "bfloat16"}
)


class PositionStrategy(StrEnum):
    """How a hidden-state tensor was reduced to a representation.

    ``SLICE`` covers ``slice:start:end``; the concrete bounds are recorded with the artifact, not
    in this enum.
    """

    LAST = "last"
    MEAN = "mean"
    ALL = "all"
    SLICE = "slice"


class _RepresentationModel(BaseModel):
    """Frozen, closed-schema base for representation value objects."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=False,
    )


class RepresentationStats(_RepresentationModel):
    """Measured statistics of one captured tensor.

    ``finite_fraction`` is the share of elements that were finite at capture time. A value below
    ``1.0`` is evidence that must be preserved, never rounded away: the extractor is required to
    reject non-finite activations, so a persisted value below one indicates a legacy or foreign
    artifact and is a reportable caveat.
    """

    mean: float = Field(allow_inf_nan=False)
    std: float = Field(ge=0.0, allow_inf_nan=False)
    norm: float = Field(ge=0.0, allow_inf_nan=False)
    min: float = Field(allow_inf_nan=False)
    max: float = Field(allow_inf_nan=False)
    finite_fraction: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_ranges(self) -> Self:
        if self.min > self.max:
            raise ValidationFailure(
                "stats min cannot exceed stats max",
                {"field": "min", "min": self.min, "max": self.max},
            )
        return self


class RepresentationRecord(_RepresentationModel):
    """Immutable metadata row for one persisted representation artifact."""

    id: str
    model_id: str
    run_id: str | None = None
    layer_index: int = Field(ge=0, le=LAYER_INDEX_MAX)
    position_strategy: PositionStrategy
    shape: tuple[int, ...] = Field(min_length=1, max_length=MAX_TENSOR_RANK)
    dtype: str
    stats: RepresentationStats
    artifact_hash: str
    created_at: datetime

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="id")

    @field_validator("model_id")
    @classmethod
    def _check_model_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="model_id")

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_canonical_uuid(value, field="run_id")

    @field_validator("dtype")
    @classmethod
    def _check_dtype(cls, value: str) -> str:
        if value not in SUPPORTED_REPRESENTATION_DTYPES:
            raise ValidationFailure(
                "dtype must be one of the supported float representation dtypes",
                {
                    "field": "dtype",
                    "value": value,
                    "supported": sorted(SUPPORTED_REPRESENTATION_DTYPES),
                },
            )
        return value

    @field_validator("shape")
    @classmethod
    def _check_shape(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        for dimension in value:
            if dimension <= 0:
                raise ValidationFailure(
                    "every shape dimension must be positive",
                    {"field": "shape", "shape": list(value)},
                )
        elements = math.prod(value)
        if elements > MAX_TENSOR_ELEMENTS:
            raise ValidationFailure(
                "declared shape exceeds the representation element bound",
                {
                    "field": "shape",
                    "shape": list(value),
                    "elements": elements,
                    "max_elements": MAX_TENSOR_ELEMENTS,
                },
            )
        return value

    @field_validator("artifact_hash")
    @classmethod
    def _check_artifact_hash(cls, value: str) -> str:
        return require_sha256_hex(value, field="artifact_hash")

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="created_at")
