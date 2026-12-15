"""Semantic decoding wire schemas."""

from __future__ import annotations

import re
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "CandidateResponse",
    "DecodeRequest",
    "DecodeResponse",
]

_UUID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
_UUID_RE = re.compile(_UUID_PATTERN)
_MIN_CLASSES = 2


def _closed() -> ConfigDict:
    return ConfigDict(extra="forbid", frozen=True, validate_assignment=False)


class DecodeRequest(BaseModel):
    """Fit a ridge probe on labelled, persisted representations and rank candidates."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    representation_id: str = Field(min_length=36, max_length=36, pattern=_UUID_PATTERN)
    train_representation_ids: list[str] = Field(min_length=2, max_length=64)
    labels: list[int] = Field(min_length=2, max_length=64)
    top_k: int = Field(default=5, ge=1, le=32)
    alpha: float = Field(default=1.0, gt=0.0, le=1_000_000.0, allow_inf_nan=False)

    @field_validator("train_representation_ids")
    @classmethod
    def _check_ids(cls, value: list[str]) -> list[str]:
        if any(_UUID_RE.fullmatch(item) is None for item in value):
            raise ValueError("every train representation id must be a canonical UUID")
        if len(set(value)) != len(value):
            raise ValueError("train_representation_ids must be unique")
        return value

    @model_validator(mode="after")
    def _check_pairs(self) -> Self:
        if len(self.train_representation_ids) != len(self.labels):
            raise ValueError("labels must contain one entry per training representation")
        if len(set(self.labels)) < _MIN_CLASSES:
            raise ValueError("at least two distinct class labels are required")
        return self


class CandidateResponse(BaseModel):
    """One ranked class candidate."""

    model_config = _closed()

    class_label: int
    score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    rank: int = Field(ge=1)


class DecodeResponse(BaseModel):
    """Ranked candidates with the probe's epistemic caveat."""

    model_config = _closed()

    representation_id: str
    candidates: list[CandidateResponse]
    n_train: int = Field(ge=2)
    n_classes: int = Field(ge=2)
    note: str
