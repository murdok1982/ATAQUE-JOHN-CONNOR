"""Experiment definitions: frozen designs, progressive stage gates, explicit locking.

An :class:`ExperimentDefinition` is the contract a run executes against. Once an experiment is
``LOCKED`` the design cannot drift; a run may only start from a locked definition, and an
``ARCHIVED`` definition is terminal. ``design`` is validated as bounded, JSON-serialisable data
(no callables, no objects, no non-finite floats) so a manifest can be rebuilt byte-for-byte from
the database without executing anything stored in it.

The entity never reads a clock and never persists itself; the runner supplies ``created_at`` and
the repository stores the row.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from enum import IntEnum, StrEnum
from typing import Any, ClassVar, Final, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from john_connor.core.errors import ConflictError, ValidationFailure
from john_connor.models.entities import require_canonical_uuid, require_utc_datetime

__all__ = [
    "DESIGN_MAX_BYTES",
    "DESIGN_MAX_DEPTH",
    "DESIGN_MAX_NODES",
    "EXP_MAX_TITLE_LENGTH",
    "ExperimentDefinition",
    "ExperimentStatus",
    "Stage",
]

DESIGN_MAX_DEPTH: Final[int] = 8
DESIGN_MAX_NODES: Final[int] = 2_048
DESIGN_MAX_BYTES: Final[int] = 65_536
DESIGN_MAX_STRING_LENGTH: Final[int] = 2_048
DESIGN_MAX_KEY_LENGTH: Final[int] = 64
EXP_MAX_TITLE_LENGTH: Final[int] = 200

_EXPERIMENT_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"EXP-S([123])-\d{3}")
_HYPOTHESIS_RE: Final[re.Pattern[str]] = re.compile(r"H[1-9]")
_DESIGN_KEY_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_ASCII_CONTROL_LIMIT: Final[int] = 32


class Stage(IntEnum):
    """Progressive research gate (SPEC section 7). Higher stages are gated on evidence."""

    STAGE_1 = 1
    STAGE_2 = 2
    STAGE_3 = 3


class ExperimentStatus(StrEnum):
    """Lifecycle of an experiment definition.

    ``LOCKED`` is the only status from which a run may start. Locking is one-way: a locked
    definition may be archived but never edited back into a draft.
    """

    DRAFT = "DRAFT"
    LOCKED = "LOCKED"
    ARCHIVED = "ARCHIVED"


class _ExperimentModel(BaseModel):
    """Frozen, closed-schema base for experiment value objects."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=False,
    )


class ExperimentDefinition(_ExperimentModel):
    """A frozen, validated experiment design."""

    id: str
    slug: str
    title: str = Field(min_length=1, max_length=EXP_MAX_TITLE_LENGTH)
    stage: Stage
    hypothesis_refs: tuple[str, ...] = Field(min_length=1)
    design: dict[str, Any] = Field(min_length=1)
    tolerance: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    status: ExperimentStatus = ExperimentStatus.DRAFT
    created_at: datetime

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="id")

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        if _EXPERIMENT_SLUG_RE.fullmatch(value) is None:
            raise ValidationFailure(
                "experiment slug must match EXP-S[123]-<three digits>",
                {"field": "slug", "value": value[:128]},
            )
        return value

    @field_validator("title")
    @classmethod
    def _check_title(cls, value: str) -> str:
        if any(ord(character) < _ASCII_CONTROL_LIMIT for character in value):
            raise ValidationFailure(
                "title must not contain control characters",
                {"field": "title"},
            )
        return value

    @field_validator("hypothesis_refs")
    @classmethod
    def _check_hypothesis_refs(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        for reference in value:
            if _HYPOTHESIS_RE.fullmatch(reference) is None:
                raise ValidationFailure(
                    "hypothesis references must match H[1-9]",
                    {"field": "hypothesis_refs", "reference": reference[:16]},
                )
            if reference in seen:
                raise ValidationFailure(
                    "hypothesis references must be unique",
                    {"field": "hypothesis_refs", "reference": reference},
                )
            seen.add(reference)
        return value

    @field_validator("design")
    @classmethod
    def _check_design(cls, value: dict[str, Any]) -> dict[str, Any]:
        counter = [0]
        _check_design_node(value, path="$", depth=0, counter=counter)
        encoded = json.dumps(
            value,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        size = len(encoded.encode("utf-8"))
        if size > DESIGN_MAX_BYTES:
            raise ValidationFailure(
                f"design_json exceeds the {DESIGN_MAX_BYTES}-byte budget",
                {"field": "design", "bytes": size, "max_bytes": DESIGN_MAX_BYTES},
            )
        decoded: dict[str, Any] = json.loads(encoded)
        return decoded

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="created_at")

    @model_validator(mode="after")
    def _check_stage_matches_slug(self) -> Self:
        match = _EXPERIMENT_SLUG_RE.fullmatch(self.slug)
        if match is None:  # pragma: no cover - the field validator already guarantees this
            raise ValidationFailure(
                "experiment slug must match EXP-S[123]-<three digits>",
                {"field": "slug", "value": self.slug},
            )
        slug_stage = int(match.group(1))
        if slug_stage != int(self.stage):
            raise ValidationFailure(
                "slug stage prefix must match the declared stage",
                {"field": "slug", "slug": self.slug, "stage": int(self.stage)},
            )
        return self

    def lock(self) -> Self:
        """Return a revalidated copy with status ``LOCKED``.

        Raises:
            ConflictError: When the definition is already archived; archival is terminal and
                implies that the design was locked at some point.
        """
        if self.status is ExperimentStatus.ARCHIVED:
            raise ConflictError(
                "an archived experiment cannot be locked",
                {"experiment_id": self.id, "status": self.status.value},
            )
        payload: dict[str, Any] = self.model_dump()
        payload["status"] = ExperimentStatus.LOCKED
        return type(self).model_validate(payload)

    def ensure_runnable(self) -> None:
        """Assert that a run may start from this definition.

        Raises:
            ConflictError: When the definition is not ``LOCKED``.
        """
        if self.status is not ExperimentStatus.LOCKED:
            raise ConflictError(
                "an experiment must be LOCKED before a run can start",
                {"experiment_id": self.id, "status": self.status.value},
            )


def _check_design_node(value: Any, *, path: str, depth: int, counter: list[int]) -> None:
    """Validate one node of the design tree against type, depth and budget rules.

    Raises:
        ValidationFailure: When the node is too deep, the tree is too large, a string exceeds the
            length budget, a float is not finite, or the node has a type that cannot be encoded as
            JSON.
    """
    counter[0] += 1
    if counter[0] > DESIGN_MAX_NODES:
        raise ValidationFailure(
            f"design_json exceeds the {DESIGN_MAX_NODES}-node budget",
            {"field": "design", "path": path, "max_nodes": DESIGN_MAX_NODES},
        )
    if depth > DESIGN_MAX_DEPTH:
        raise ValidationFailure(
            f"design_json nesting exceeds {DESIGN_MAX_DEPTH} levels",
            {"field": "design", "path": path, "max_depth": DESIGN_MAX_DEPTH},
        )
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationFailure(
                "design_json must not contain non-finite floats",
                {"field": "design", "path": path},
            )
        return
    if isinstance(value, str):
        if len(value) > DESIGN_MAX_STRING_LENGTH:
            raise ValidationFailure(
                f"design_json strings are limited to {DESIGN_MAX_STRING_LENGTH} characters",
                {"field": "design", "path": path, "length": len(value)},
            )
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                not isinstance(key, str)
                or len(key) > DESIGN_MAX_KEY_LENGTH
                or _DESIGN_KEY_RE.fullmatch(key) is None
            ):
                raise ValidationFailure(
                    "design_json keys must match [A-Za-z0-9_.-]{1,64}",
                    {"field": "design", "path": path},
                )
            _check_design_node(
                item,
                path=f"{path}.{key}",
                depth=depth + 1,
                counter=counter,
            )
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_design_node(
                item,
                path=f"{path}[{index}]",
                depth=depth + 1,
                counter=counter,
            )
        return
    raise ValidationFailure(
        "design_json contains a value that is not JSON-serialisable",
        {"field": "design", "path": path, "value_type": type(value).__name__},
    )
