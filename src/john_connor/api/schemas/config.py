"""Redacted configuration and resource-limit schemas (``GET /api/v1/config``).

The document is a projection of :meth:`john_connor.config.settings.JCSettings.redacted_dict` plus
the loader's hard header bounds, so an operator can confirm what the process actually enforces.
No key material, token or credential is part of either mapping, and the endpoint builds them from
the same settings object the rest of the process uses - there is no second configuration source.
"""

from __future__ import annotations

from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["CONFIG_SCHEMA_VERSION", "ConfigResponse", "ResourceLimits"]

#: Version of the ``/config`` document shape; bump it when a key is removed or retyped.
CONFIG_SCHEMA_VERSION: Final[int] = 1


class ResourceLimits(BaseModel):
    """Hard bounds enforced by the loader and the HTTP edge, mirrored for the operator."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    rate_limit_per_minute: int = Field(ge=1)
    max_artifact_bytes: int = Field(ge=1)
    max_tensor_bytes: int = Field(ge=1)
    max_sequence_length: int = Field(ge=1)
    max_batch_size: int = Field(ge=1)
    max_tensors: int = Field(ge=1)
    max_rank: int = Field(ge=1)
    max_elements_per_tensor: int = Field(ge=1)
    allowed_dtypes: list[str] = Field(min_length=1)
    limits_version: str = Field(min_length=1, max_length=16)

    @classmethod
    def from_values(
        cls,
        *,
        rate_limit_per_minute: int,
        max_artifact_bytes: int,
        max_tensor_bytes: int,
        max_sequence_length: int,
        max_batch_size: int,
        max_tensors: int,
        max_rank: int,
        max_elements_per_tensor: int,
        allowed_dtypes: tuple[str, ...],
        limits_version: str,
    ) -> ResourceLimits:
        """Build the projection from the resolved settings and the injected loader limits."""
        return cls(
            rate_limit_per_minute=rate_limit_per_minute,
            max_artifact_bytes=max_artifact_bytes,
            max_tensor_bytes=max_tensor_bytes,
            max_sequence_length=max_sequence_length,
            max_batch_size=max_batch_size,
            max_tensors=max_tensors,
            max_rank=max_rank,
            max_elements_per_tensor=max_elements_per_tensor,
            allowed_dtypes=list(allowed_dtypes),
            limits_version=limits_version,
        )


class ConfigResponse(BaseModel):
    """Redacted settings snapshot plus the enforced resource limits."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=False)

    schema_version: int = Field(ge=1)
    settings: dict[str, Any]
    limits: ResourceLimits
