"""Domain entities for the local model registry.

A :class:`ModelRecord` is the registry's authoritative statement about one checkpoint: what it is
(architecture), how it was measured (fingerprint), where it lives (read-only local path) and how
much its provenance is trusted. None of these objects performs I/O; the registry service fills
them from a header-only inspection and persists them through a repository.

Validation policy
-----------------
* Scalar ranges and enum membership are declared on the Pydantic fields. A shape violation
  therefore surfaces as :class:`pydantic.ValidationError` and the generated JSON schema stays
  accurate for the API layer.
* Every *semantic* invariant - digest grammar, canonical UUID grammar, slug grammar, tz-aware UTC
  discipline, absolute-normalised paths and cross-field consistency - is enforced by an explicit
  validator that raises :class:`john_connor.core.errors.ValidationFailure` with the offending
  ``field`` in its details. Callers map typed errors to HTTP statuses without string matching.

The four validation primitives at the bottom of this module (``require_sha256_hex``,
``require_canonical_uuid``, ``require_slug``, ``require_utc_datetime``) are the shared domain
vocabulary for the other entity modules (representations, adapters, protocol, defense,
experiments); they live here because ``models`` is the first domain package and every layer may
depend inwards on it.
"""

from __future__ import annotations

import posixpath
import re
import uuid
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, ClassVar, Final, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from john_connor.core.errors import ValidationFailure

__all__ = [
    "ARCHITECTURE_NAME_PATTERN",
    "MAX_MODEL_FILE_BYTES",
    "SHA256_HEX_PATTERN",
    "SLUG_PATTERN",
    "ArchitectureSpec",
    "DType",
    "ModelFamily",
    "ModelFingerprint",
    "ModelRecord",
    "ProvenanceStatus",
    "SourceKind",
    "require_canonical_uuid",
    "require_sha256_hex",
    "require_slug",
    "require_utc_datetime",
]

SHA256_HEX_PATTERN: Final[str] = r"[0-9a-f]{64}"
SLUG_PATTERN: Final[str] = r"[a-z0-9][a-z0-9_.-]{0,63}"
ARCHITECTURE_NAME_PATTERN: Final[str] = r"[A-Za-z][A-Za-z0-9_]{0,63}"

#: SPEC section 6.5: a single model artifact file may not exceed 512 MiB.
MAX_MODEL_FILE_BYTES: Final[int] = 512 * 1024 * 1024

#: The registry schema stores ``source_path`` in ``TEXT(1024)``.
MAX_SOURCE_PATH_LENGTH: Final[int] = 1024

#: Notes are copied verbatim into reports; the column is ``TEXT(2048)``.
MAX_NOTES_LENGTH: Final[int] = 2048

_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(SHA256_HEX_PATTERN)
_SLUG_RE: Final[re.Pattern[str]] = re.compile(SLUG_PATTERN)
_ARCHITECTURE_NAME_RE: Final[re.Pattern[str]] = re.compile(ARCHITECTURE_NAME_PATTERN)
_MAX_PREVIEW_CHARS: Final[int] = 128
_PRINTABLE_MIN_CODE_POINT: Final[int] = 32


class SourceKind(StrEnum):
    """Where a registry record's artifact lives. There is no remote kind by design."""

    LOCAL_DIR = "local_dir"
    LOCAL_FILE = "local_file"


class DType(StrEnum):
    """Tensor dtypes admissible for a subject checkpoint (SPEC section 6.5)."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"


class ProvenanceStatus(StrEnum):
    """How much provenance evidence backs a registry record.

    The registry derives this value from verified artifacts; it is never copied from a
    self-declared field. ``UNKNOWN`` is the absence of evidence and is not a synonym for
    ``EXPERIMENTAL`` (which means a training record exists but is not signed).
    """

    UNKNOWN = "UNKNOWN"
    EXPERIMENTAL = "EXPERIMENTAL"
    DECLARED = "DECLARED"
    VERIFIED = "VERIFIED"


class ModelFamily:
    """Open namespace of model-family identifiers.

    Families are *data*, not a closed enum: a new checkpoint family must never require a code
    change, and an unknown family is a legitimate registry fact. :attr:`KNOWN_FAMILIES` records the
    families this research programme currently reasons about; :meth:`is_known` is informational and
    must not be used to reject a record.
    """

    QWEN2_MOE: Final[str] = "qwen2_moe"
    QWEN2: Final[str] = "qwen2"
    LLAMA: Final[str] = "llama"
    MISTRAL: Final[str] = "mistral"
    MIXTRAL: Final[str] = "mixtral"
    GPT2: Final[str] = "gpt2"
    PHI3: Final[str] = "phi3"

    KNOWN_FAMILIES: Final[tuple[str, ...]] = (
        QWEN2_MOE,
        QWEN2,
        LLAMA,
        MISTRAL,
        MIXTRAL,
        GPT2,
        PHI3,
    )

    @classmethod
    def is_known(cls, family: str) -> bool:
        """Return whether ``family`` is a family this programme has documented."""
        return family in cls.KNOWN_FAMILIES


class _DomainModel(BaseModel):
    """Frozen, closed-schema base for every domain entity in this module."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=False,
    )


class ArchitectureSpec(_DomainModel):
    """Declared architecture of a checkpoint, as read from ``config.json``.

    These numbers are measurements of an artifact, not preferences: the registry copies them from
    the checkpoint's configuration and never infers them from a filename.
    """

    architecture: str
    family: str
    hidden_size: int = Field(gt=0)
    num_layers: int = Field(gt=0)
    vocab_size: int = Field(gt=0)
    num_attention_heads: int = Field(gt=0)
    num_key_value_heads: int = Field(gt=0)
    intermediate_size: int = Field(gt=0)
    dtype: DType
    num_experts: int | None = Field(default=None, ge=0)
    experts_per_tok: int | None = Field(default=None, ge=0)
    model_type: str

    @field_validator("architecture")
    @classmethod
    def _check_architecture(cls, value: str) -> str:
        if _ARCHITECTURE_NAME_RE.fullmatch(value) is None:
            raise ValidationFailure(
                "architecture must be a model class name such as Qwen2MoeForCausalLM",
                {"field": "architecture", "value": _preview(value)},
            )
        return value

    @field_validator("family")
    @classmethod
    def _check_family(cls, value: str) -> str:
        return require_slug(value, field="family")

    @field_validator("model_type")
    @classmethod
    def _check_model_type(cls, value: str) -> str:
        return require_slug(value, field="model_type")

    @model_validator(mode="after")
    def _check_shape_consistency(self) -> Self:
        if (
            self.num_experts is not None
            and self.experts_per_tok is not None
            and self.experts_per_tok > self.num_experts
        ):
            raise ValidationFailure(
                "experts_per_tok cannot exceed num_experts",
                {
                    "field": "experts_per_tok",
                    "experts_per_tok": self.experts_per_tok,
                    "num_experts": self.num_experts,
                },
            )
        if self.num_key_value_heads > self.num_attention_heads:
            raise ValidationFailure(
                "num_key_value_heads cannot exceed num_attention_heads",
                {
                    "field": "num_key_value_heads",
                    "num_key_value_heads": self.num_key_value_heads,
                    "num_attention_heads": self.num_attention_heads,
                },
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValidationFailure(
                "num_attention_heads must be a multiple of num_key_value_heads",
                {
                    "field": "num_key_value_heads",
                    "num_key_value_heads": self.num_key_value_heads,
                    "num_attention_heads": self.num_attention_heads,
                },
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValidationFailure(
                "hidden_size must be divisible by num_attention_heads",
                {
                    "field": "hidden_size",
                    "hidden_size": self.hidden_size,
                    "num_attention_heads": self.num_attention_heads,
                },
            )
        return self


class ModelFingerprint(_DomainModel):
    """Content identity of a checkpoint plus the architecture it describes.

    Digests are lowercase SHA-256 hex so they are safe on a case-insensitive filesystem and can be
    used as artifact filenames without normalisation.
    """

    weights_digest: str
    config_digest: str
    param_count: int = Field(gt=0)
    tensor_count: int = Field(gt=0)
    file_size_bytes: int = Field(gt=0, le=MAX_MODEL_FILE_BYTES)
    architecture: ArchitectureSpec

    @field_validator("weights_digest")
    @classmethod
    def _check_weights_digest(cls, value: str) -> str:
        return require_sha256_hex(value, field="weights_digest")

    @field_validator("config_digest")
    @classmethod
    def _check_config_digest(cls, value: str) -> str:
        return require_sha256_hex(value, field="config_digest")

    def short(self) -> str:
        """Return the first 12 characters of the weights digest (log/UI handle)."""
        return self.weights_digest[:12]


class ModelRecord(_DomainModel):
    """A registered checkpoint: identity, measured fingerprint, provenance and source.

    ``source_path`` is absolute and lexically normalised, but this entity never touches the
    filesystem. Whether the path still resolves, is readable, and is inside the configured model
    root is decided by the loader at ingest time.
    """

    id: str
    name: str
    architecture: ArchitectureSpec
    fingerprint: ModelFingerprint
    source_path: str
    source_kind: SourceKind
    provenance_status: ProvenanceStatus
    provenance_manifest_id: str | None = None
    notes: str | None = Field(default=None, max_length=MAX_NOTES_LENGTH)
    created_at: datetime

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="id")

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        return require_slug(value, field="name")

    @field_validator("source_path")
    @classmethod
    def _check_source_path(cls, value: str) -> str:
        return _require_absolute_normalised_path(value, field="source_path")

    @field_validator("provenance_manifest_id")
    @classmethod
    def _check_manifest_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_sha256_hex(value, field="provenance_manifest_id")

    @field_validator("notes")
    @classmethod
    def _check_notes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value:
            raise ValidationFailure(
                "notes must not contain NUL characters",
                {"field": "notes"},
            )
        if any(ord(char) < _PRINTABLE_MIN_CODE_POINT and char not in "\n\t" for char in value):
            raise ValidationFailure(
                "notes must not contain control characters other than newline and tab",
                {"field": "notes"},
            )
        return value

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="created_at")

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.architecture != self.fingerprint.architecture:
            raise ValidationFailure(
                "record architecture must match the fingerprinted architecture",
                {
                    "field": "architecture",
                    "record_architecture": self.architecture.architecture,
                    "fingerprint_architecture": self.fingerprint.architecture.architecture,
                },
            )
        if (
            self.provenance_status is ProvenanceStatus.VERIFIED
            and self.provenance_manifest_id is None
        ):
            raise ValidationFailure(
                "VERIFIED provenance requires the signed manifest artifact hash",
                {"field": "provenance_manifest_id"},
            )
        return self

    def with_provenance(self, status: ProvenanceStatus, manifest_id: str | None = None) -> Self:
        """Return a revalidated copy carrying a new provenance status.

        The whole record is revalidated rather than shallow-copied, so an impossible combination
        (for example ``VERIFIED`` with no manifest) is rejected here instead of reaching the
        database. ``ModelRecord`` is frozen; the original instance is untouched.
        """
        payload: dict[str, Any] = self.model_dump()
        payload["provenance_status"] = status
        payload["provenance_manifest_id"] = manifest_id
        return type(self).model_validate(payload)


def _preview(value: object) -> str:
    """Return a bounded, log-safe preview of a rejected value."""
    rendered = value if isinstance(value, str) else repr(value)
    return rendered[:_MAX_PREVIEW_CHARS]


def require_sha256_hex(value: str, *, field: str) -> str:
    """Return ``value`` if it is exactly 64 lowercase hex characters.

    Raises:
        ValidationFailure: When the value is not a lowercase SHA-256 digest.
    """
    if not isinstance(value, str) or _SHA256_HEX_RE.fullmatch(value) is None:
        raise ValidationFailure(
            f"{field} must be 64 lowercase hexadecimal characters (SHA-256)",
            {"field": field, "value": _preview(value)},
        )
    return value


def require_canonical_uuid(value: str, *, field: str) -> str:
    """Return ``value`` if it is the canonical lowercase string form of a UUID.

    Version enforcement (UUIDv7 for newly minted ids) belongs to the id generator and the service
    that calls it; an entity accepts any canonical UUID so records read back from the database are
    never rejected because a future version scheme was introduced.

    Raises:
        ValidationFailure: When the value is not a canonical UUID string.
    """
    try:
        parsed = uuid.UUID(value)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{field} must be a canonical UUID string",
            {"field": field, "value": _preview(value)},
        ) from exc
    if str(parsed) != value:
        raise ValidationFailure(
            f"{field} must use the canonical lowercase hyphenated UUID form",
            {"field": field, "value": _preview(value), "canonical": str(parsed)},
        )
    return value


def require_slug(value: str, *, field: str) -> str:
    """Return ``value`` if it matches ``[a-z0-9][a-z0-9_.-]{0,63}``.

    Raises:
        ValidationFailure: When the value is not a lowercase registry slug.
    """
    if not isinstance(value, str) or _SLUG_RE.fullmatch(value) is None:
        raise ValidationFailure(
            f"{field} must be a lowercase slug matching {SLUG_PATTERN}",
            {"field": field, "value": _preview(value)},
        )
    return value


def require_utc_datetime(value: datetime, *, field: str) -> datetime:
    """Return ``value`` normalised to UTC, rejecting naive and non-UTC instants.

    A timestamp that is aware but carries a non-zero offset is rejected rather than silently
    shifted: the whole platform records UTC, and accepting mixed offsets would make canonical
    bytes and database ordering depend on the caller's locale.

    Raises:
        ValidationFailure: When the value is naive or not expressed in UTC.
    """
    if not isinstance(value, datetime):
        raise ValidationFailure(
            f"{field} must be a datetime",
            {"field": field, "value_type": type(value).__name__},
        )
    offset = value.utcoffset()
    if offset is None:
        raise ValidationFailure(
            f"{field} must be timezone-aware; naive datetimes are rejected",
            {"field": field, "instant": value.isoformat()},
        )
    if offset != timedelta(0):
        raise ValidationFailure(
            f"{field} must be expressed in UTC",
            {
                "field": field,
                "instant": value.isoformat(),
                "utc_offset_seconds": offset.total_seconds(),
            },
        )
    return value.astimezone(UTC)


def _require_absolute_normalised_path(value: str, *, field: str) -> str:
    """Return ``value`` if it is an absolute, lexically normalised POSIX path.

    Raises:
        ValidationFailure: When the path is relative, contains ``..`` segments, a double separator
        or a trailing separator, exceeds the column width, or contains a NUL byte.
    """
    if not isinstance(value, str) or not value:
        raise ValidationFailure(
            f"{field} must be a non-empty absolute path",
            {"field": field, "value": _preview(value)},
        )
    if len(value) > MAX_SOURCE_PATH_LENGTH:
        raise ValidationFailure(
            f"{field} exceeds the {MAX_SOURCE_PATH_LENGTH}-character column width",
            {"field": field, "length": len(value), "max_length": MAX_SOURCE_PATH_LENGTH},
        )
    if "\x00" in value:
        raise ValidationFailure(
            f"{field} must not contain NUL characters",
            {"field": field},
        )
    if not value.startswith("/"):
        raise ValidationFailure(
            f"{field} must be an absolute POSIX path",
            {"field": field, "value": _preview(value)},
        )
    if posixpath.normpath(value) != value:
        raise ValidationFailure(
            f"{field} must be lexically normalised (no '..', duplicate or trailing separators)",
            {"field": field, "value": _preview(value), "normalised": posixpath.normpath(value)},
        )
    return value
