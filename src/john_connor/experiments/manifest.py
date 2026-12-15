"""Reproducibility manifests, canonical digests and rerun verification.

A manifest is the evidence record of one execution (``RESEARCH_PROTOCOL.md §11``,
``SPEC.md REQ-44/REQ-45``). It is a frozen Pydantic value object whose identity is derived only
from canonical data: every identity field is an integer, a string, a boolean, ``null`` or a nested
combination of them. Measured floats are kept out of the identity payload and are folded into it
through :func:`normalise_metrics`' quantised digest (:data:`METRIC_DIGEST_PRECISION` significant
decimal digits), because a binary float has no single portable textual form. ``config`` may contain
finite floats (a resolved config snapshot legitimately does); its identity is ``config_hash``,
computed with the documented compact, key-sorted JSON encoder.

Three digests with three distinct jobs are exposed:

``identity_digest``
    The pre-registration digest. It is computed *before* execution from everything that defines
    the computation (experiment, stage, seed, config hash, dataset hashes, model fingerprints,
    environment, git commit, code version) and is what the runner stores in ``runs.manifest_hash``.
    It deliberately excludes ``run_id``, timestamps and metrics, so it can be computed before the
    run row exists and before a single metric has been measured.

``metric_results_hash``
    SHA-256 over the quantised metric map: two measurements that agree to the declared precision
    share it, and a single changed digit breaks it.

``reproducibility_digest``
    SHA-256 over exactly the facts that a rerun must reproduce (version, seed, config hash, dataset
    hashes, model fingerprints, metric results hash). It is registration-independent, so a rerun
    recorded under a fresh experiment row still compares equal.

``digest``
    SHA-256 over the complete manifest document (identity payload plus run id, timestamps,
    quantised tolerance and metric results hash). It is the content address used by
    :func:`manifest_to_json` / :func:`manifest_from_json` to reject tampering.

No function here reads a clock, the filesystem or the network, and :func:`collect_environment` is
never called implicitly: the caller measures the environment and passes it in, so a manifest can be
rebuilt byte-for-byte from its own JSON.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal, Protocol, Self, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from john_connor.core.errors import IntegrityError, ValidationFailure
from john_connor.core.hashing import canonical_digest, sha256_text
from john_connor.experiments.definition import ExperimentDefinition
from john_connor.models.entities import (
    require_canonical_uuid,
    require_sha256_hex,
    require_utc_datetime,
)

__all__ = [
    "GIT_COMMIT_NO_GIT",
    "MANIFEST_MAX_BYTES",
    "MANIFEST_VERSION",
    "METRIC_DIGEST_PRECISION",
    "ExperimentManifestBuilder",
    "ManifestBuilder",
    "ManifestIdentity",
    "ManifestModelFingerprint",
    "ManifestPreRegistration",
    "ReproducibilityManifest",
    "RerunVerification",
    "build_manifest",
    "config_digest",
    "manifest_from_json",
    "manifest_to_json",
    "normalise_config",
    "normalise_metrics",
    "verify_rerun",
]

#: Version of the manifest document schema (``RESEARCH_PROTOCOL.md §11``).
MANIFEST_VERSION: Final[Literal["1"]] = "1"

#: Sentinel recorded instead of a git commit when the working tree is not a repository.
GIT_COMMIT_NO_GIT: Final[str] = "NO_GIT"

#: Significant decimal digits retained when a metric is folded into an identity digest.
METRIC_DIGEST_PRECISION: Final[int] = 9

#: Hard ceiling for a manifest document read from disk; larger documents are rejected unparsed.
MANIFEST_MAX_BYTES: Final[int] = 1_048_576

METRICS_MAX_ENTRIES: Final[int] = 256
TOLERANCE_MAX_ENTRIES: Final[int] = 256
DATASETS_MAX_ENTRIES: Final[int] = 128
MODELS_MAX_ENTRIES: Final[int] = 128
ENVIRONMENT_MAX_ENTRIES: Final[int] = 128

_IDENTIFIER_MAX_LENGTH: Final[int] = 128
_METRIC_NAME_MAX_LENGTH: Final[int] = 64
_ENVIRONMENT_KEY_MAX_LENGTH: Final[int] = 64
_ENVIRONMENT_VALUE_MAX_LENGTH: Final[int] = 2_048
_CODE_VERSION_MAX_LENGTH: Final[int] = 128
_CONFIG_MAX_BYTES: Final[int] = 65_536
_CONFIG_MAX_DEPTH: Final[int] = 8
_CONFIG_MAX_NODES: Final[int] = 2_048
_CONFIG_MAX_STRING_LENGTH: Final[int] = 2_048
_CONFIG_KEY_MAX_LENGTH: Final[int] = 64
_MAX_SEED: Final[int] = 2**63 - 1
_MAX_COUNT: Final[int] = 2**63 - 1
_ASCII_DEL: Final[int] = 127
_PRINTABLE_MIN_CODE_POINT: Final[int] = 32

_EXPERIMENT_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"EXP-S([123])-\d{3}")
_IDENTIFIER_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}")
_METRIC_NAME_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,63}")
_ENVIRONMENT_KEY_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_CONFIG_KEY_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
_CODE_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")
_GIT_COMMIT_RE: Final[re.Pattern[str]] = re.compile(r"(?:[0-9a-f]{7,40}|NO_GIT)")

_COMPUTED_FIELDS: Final[tuple[str, ...]] = (
    "digest",
    "identity_digest",
    "metric_results_hash",
    "reproducibility_digest",
)


# --------------------------------------------------------------------------------------------------
# Canonical helpers
# --------------------------------------------------------------------------------------------------


def _require_str(value: object, *, field: str, max_length: int) -> str:
    """Return ``value`` when it is a bounded, control-free, non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValidationFailure(f"{field} must be a non-empty string", {"field": field})
    if len(value) > max_length:
        raise ValidationFailure(
            f"{field} exceeds {max_length} characters",
            {"field": field, "length": len(value), "max_length": max_length},
        )
    for character in value:
        code = ord(character)
        if code < _PRINTABLE_MIN_CODE_POINT or code == _ASCII_DEL:
            raise ValidationFailure(
                f"{field} must not contain control characters",
                {"field": field},
            )
    return value


def _require_identifier(value: object, *, field: str) -> str:
    """Return ``value`` when it is a bounded identifier (dataset or model handle)."""
    if not isinstance(value, str) or _IDENTIFIER_RE.fullmatch(value) is None:
        raise ValidationFailure(
            f"{field} must match [A-Za-z0-9][A-Za-z0-9_.:/-]{{0,127}}",
            {"field": field, "length": len(value) if isinstance(value, str) else None},
        )
    return value


def _require_metric_name(value: object) -> str:
    """Return ``value`` when it is a valid metric name."""
    if not isinstance(value, str) or _METRIC_NAME_RE.fullmatch(value) is None:
        raise ValidationFailure(
            "metric names must match [A-Za-z0-9][A-Za-z0-9_.:/-]{0,63}",
            {"field": "metrics", "name": str(value)[:128]},
        )
    return value


def _require_finite_number(value: object, *, field: str) -> float:
    """Return ``value`` as a finite float, rejecting booleans and non-numeric types."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            f"{field} must be a number",
            {"field": field, "value_type": type(value).__name__},
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValidationFailure(f"{field} must be finite", {"field": field})
    return number


def normalise_metrics(metrics: object) -> dict[str, float]:
    """Validate a metric map and return a plain ``dict[str, float]`` copy.

    Values must be finite numbers (booleans are rejected: ``True`` is not a measurement), names
    must match :data:`_METRIC_NAME_RE`, and the map is bounded to :data:`METRICS_MAX_ENTRIES`.

    Raises:
        ValidationFailure: When the payload is not a bounded mapping of named finite numbers.
    """
    if not isinstance(metrics, Mapping):
        raise ValidationFailure(
            "metrics must be a mapping of metric name to number",
            {"field": "metrics", "value_type": type(metrics).__name__},
        )
    if len(metrics) > METRICS_MAX_ENTRIES:
        raise ValidationFailure(
            f"metrics exceeds the {METRICS_MAX_ENTRIES}-entry budget",
            {"field": "metrics", "entries": len(metrics)},
        )
    normalised: dict[str, float] = {}
    for name, value in metrics.items():
        key = _require_metric_name(name)
        normalised[key] = _require_finite_number(value, field=f"metrics.{key}")
    return normalised


def _normalise_tolerance(tolerance: object) -> dict[str, float]:
    if not isinstance(tolerance, Mapping):
        raise ValidationFailure(
            "tolerance must be a mapping of metric name to a non-negative number",
            {"field": "tolerance", "value_type": type(tolerance).__name__},
        )
    if len(tolerance) > TOLERANCE_MAX_ENTRIES:
        raise ValidationFailure(
            f"tolerance exceeds the {TOLERANCE_MAX_ENTRIES}-entry budget",
            {"field": "tolerance", "entries": len(tolerance)},
        )
    normalised: dict[str, float] = {}
    for name, value in tolerance.items():
        key = _require_metric_name(name)
        number = _require_finite_number(value, field=f"tolerance.{key}")
        if number < 0.0:
            raise ValidationFailure(
                "declared tolerances must be non-negative",
                {"field": "tolerance", "metric": key, "value": number},
            )
        normalised[key] = number
    return normalised


def _normalise_json_object(value: object, *, field: str) -> dict[str, Any]:
    """Return a bounded, JSON-only copy of a mapping.

    ``json.dumps`` fixes key order and separators; the result is decoded again so the stored
    document contains only JSON primitives (floats included, but never ``NaN``/``inf``).

    Raises:
        ValidationFailure: When the value is not a bounded JSON object.
    """
    if not isinstance(value, Mapping):
        raise ValidationFailure(
            f"{field} must be a JSON object",
            {"field": field, "value_type": type(value).__name__},
        )
    raw = dict(value)
    for key in raw:
        if not isinstance(key, str):
            raise ValidationFailure(
                f"{field} keys must be strings",
                {"field": field, "key_type": type(key).__name__},
            )
    try:
        encoded = json.dumps(
            raw,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{field} must be JSON-serialisable with finite numbers",
            {"field": field},
        ) from exc
    if len(encoded.encode("utf-8")) > _CONFIG_MAX_BYTES:
        raise ValidationFailure(
            f"{field} exceeds the {_CONFIG_MAX_BYTES}-byte budget",
            {"field": field},
        )
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):  # pragma: no cover - an object always round-trips to a dict
        raise ValidationFailure(f"{field} must encode a JSON object", {"field": field})
    counter = [0]
    _check_json_node(decoded, path="$", depth=0, counter=counter, field=field)
    return decoded


def _check_json_node(value: Any, *, path: str, depth: int, counter: list[int], field: str) -> None:
    counter[0] += 1
    if counter[0] > _CONFIG_MAX_NODES:
        raise ValidationFailure(
            f"{field} exceeds the {_CONFIG_MAX_NODES}-node budget",
            {"field": field, "path": path},
        )
    if depth > _CONFIG_MAX_DEPTH:
        raise ValidationFailure(
            f"{field} nesting exceeds {_CONFIG_MAX_DEPTH} levels",
            {"field": field, "path": path},
        )
    if value is None or isinstance(value, (bool, int, float)):
        return
    if isinstance(value, str):
        if len(value) > _CONFIG_MAX_STRING_LENGTH or any(
            ord(character) < _PRINTABLE_MIN_CODE_POINT or ord(character) == _ASCII_DEL
            for character in value
        ):
            raise ValidationFailure(
                f"{field} strings must be printable and at most {_CONFIG_MAX_STRING_LENGTH}"
                " characters",
                {"field": field, "path": path},
            )
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                not isinstance(key, str)
                or len(key) > _CONFIG_KEY_MAX_LENGTH
                or _CONFIG_KEY_RE.fullmatch(key) is None
            ):
                raise ValidationFailure(
                    f"{field} keys must match [A-Za-z0-9][A-Za-z0-9_.:-]{{0,63}}",
                    {"field": field, "path": path},
                )
            _check_json_node(
                item,
                path=f"{path}.{key}",
                depth=depth + 1,
                counter=counter,
                field=field,
            )
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_node(
                item,
                path=f"{path}[{index}]",
                depth=depth + 1,
                counter=counter,
                field=field,
            )
        return
    raise ValidationFailure(  # pragma: no cover - json.dumps already rejected other types
        f"{field} contains a non-JSON value",
        {"field": field, "path": path, "value_type": type(value).__name__},
    )


def normalise_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a bounded, JSON-only defensive copy of a run config snapshot.

    Raises:
        ValidationFailure: When ``config`` is not a bounded JSON object with string keys, finite
            numbers and printable strings.
    """
    return _normalise_json_object(config, field="config")


def config_digest(config: Mapping[str, Any]) -> str:
    """Return the SHA-256 of the canonical compact JSON encoding of ``config``.

    The encoding is key-sorted, separator-minimal and UTF-8, so the digest does not depend on the
    insertion order of the mapping. Floats are encoded with CPython's shortest round-trip
    representation, which is stable across processes and platforms for a finite binary float.

    Raises:
        ValidationFailure: When ``config`` is not a bounded JSON object.
    """
    normalised = normalise_config(config)
    encoded = json.dumps(
        normalised,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return sha256_text(encoded)


def _quantise_metric(value: float) -> str:
    """Return the canonical text form of a metric at :data:`METRIC_DIGEST_PRECISION` digits.

    Negative zero is normalised to ``"0"`` so ``-0.0`` and ``0.0`` cannot produce different
    digests for the same measurement.
    """
    if value == 0.0:
        return "0"
    return format(value, f".{METRIC_DIGEST_PRECISION}g")


def _instant_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _normalise_git_commit(value: str | None) -> str:
    """Return a lowercase commit hash, or :data:`GIT_COMMIT_NO_GIT` when there is none."""
    if value is None:
        return GIT_COMMIT_NO_GIT
    if not isinstance(value, str) or _GIT_COMMIT_RE.fullmatch(value) is None:
        raise ValidationFailure(
            "git_commit must be NO_GIT or 7-40 lowercase hexadecimal characters",
            {"field": "git_commit"},
        )
    return value


def _require_code_version(value: object) -> str:
    if not isinstance(value, str) or _CODE_VERSION_RE.fullmatch(value) is None:
        raise ValidationFailure(
            "code_version must match [A-Za-z0-9][A-Za-z0-9._+-]{0,127}",
            {"field": "code_version", "length": len(value) if isinstance(value, str) else None},
        )
    return value


def _check_slug_stage(slug: str, stage: int) -> None:
    match = _EXPERIMENT_SLUG_RE.fullmatch(slug)
    if match is None:
        raise ValidationFailure(
            "experiment_slug must match EXP-S[123]-<three digits>",
            {"field": "experiment_slug", "value": slug[:128]},
        )
    if int(match.group(1)) != stage:
        raise ValidationFailure(
            "experiment_slug stage prefix must match the manifest stage",
            {"field": "experiment_slug", "slug": slug, "stage": stage},
        )


def _fingerprints_payload(
    fingerprints: Mapping[str, ManifestModelFingerprint],
) -> dict[str, dict[str, str | int]]:
    return {name: entry.model_dump() for name, entry in fingerprints.items()}


def _identity_payload(
    *,
    manifest_version: str,
    experiment_slug: str,
    stage: int,
    seed: int,
    config_hash: str,
    dataset_hashes: Mapping[str, str],
    model_fingerprints: Mapping[str, ManifestModelFingerprint],
    environment: Mapping[str, str],
    git_commit: str,
    code_version: str,
) -> dict[str, Any]:
    return {
        "manifest_version": manifest_version,
        "experiment_slug": experiment_slug,
        "stage": stage,
        "seed": seed,
        "config_hash": config_hash,
        "dataset_hashes": dict(dataset_hashes),
        "model_fingerprints": _fingerprints_payload(model_fingerprints),
        "environment": dict(environment),
        "git_commit": git_commit,
        "code_version": code_version,
    }


def _identity_digest(
    *,
    manifest_version: str,
    experiment_slug: str,
    stage: int,
    seed: int,
    config_hash: str,
    dataset_hashes: Mapping[str, str],
    model_fingerprints: Mapping[str, ManifestModelFingerprint],
    environment: Mapping[str, str],
    git_commit: str,
    code_version: str,
) -> str:
    return canonical_digest(
        _identity_payload(
            manifest_version=manifest_version,
            experiment_slug=experiment_slug,
            stage=stage,
            seed=seed,
            config_hash=config_hash,
            dataset_hashes=dataset_hashes,
            model_fingerprints=model_fingerprints,
            environment=environment,
            git_commit=git_commit,
            code_version=code_version,
        )
    )


def _metric_results_digest(metrics: Mapping[str, float]) -> str:
    return canonical_digest({name: _quantise_metric(value) for name, value in metrics.items()})


def _reproducibility_payload(
    *,
    manifest_version: str,
    seed: int,
    config_hash: str,
    dataset_hashes: Mapping[str, str],
    model_fingerprints: Mapping[str, ManifestModelFingerprint],
    metric_results_hash: str,
) -> dict[str, Any]:
    return {
        "manifest_version": manifest_version,
        "seed": seed,
        "config_hash": config_hash,
        "dataset_hashes": dict(dataset_hashes),
        "model_fingerprints": _fingerprints_payload(model_fingerprints),
        "metric_results_hash": metric_results_hash,
    }


class _ManifestModel(BaseModel):
    """Frozen, closed-schema base for manifest value objects."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=False,
    )


# --------------------------------------------------------------------------------------------------
# Manifest identity
# --------------------------------------------------------------------------------------------------


class ManifestModelFingerprint(_ManifestModel):
    """The identity of one model artifact as recorded by a manifest (no floats)."""

    weights_digest: str
    config_digest: str
    param_count: int = Field(strict=True, gt=0, le=_MAX_COUNT)

    @field_validator("weights_digest")
    @classmethod
    def _check_weights(cls, value: str) -> str:
        return require_sha256_hex(value, field="weights_digest")

    @field_validator("config_digest")
    @classmethod
    def _check_config(cls, value: str) -> str:
        return require_sha256_hex(value, field="config_digest")


class ManifestIdentity(_ManifestModel):
    """Everything that defines the computation, before run id, timestamps and metrics.

    This is the pre-registration payload: the runner builds it before a run row exists and stores
    :attr:`identity_digest` in ``runs.manifest_hash``. It is frozen and closed-schema, so an
    invalid environment or a missing dataset/model fingerprint cannot reach the database.
    """

    manifest_version: Literal["1"] = MANIFEST_VERSION
    experiment_slug: str
    stage: int = Field(strict=True, ge=1, le=3)
    seed: int = Field(strict=True, ge=0, le=_MAX_SEED)
    config_hash: str
    dataset_hashes: dict[str, str] = Field(min_length=1)
    model_fingerprints: dict[str, ManifestModelFingerprint] = Field(min_length=1)
    environment: dict[str, str] = Field(min_length=1)
    git_commit: str = GIT_COMMIT_NO_GIT
    code_version: str

    @field_validator("experiment_slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        if _EXPERIMENT_SLUG_RE.fullmatch(value) is None:
            raise ValidationFailure(
                "experiment_slug must match EXP-S[123]-<three digits>",
                {"field": "experiment_slug", "value": value[:128]},
            )
        return value

    @field_validator("config_hash")
    @classmethod
    def _check_config_hash(cls, value: str) -> str:
        return require_sha256_hex(value, field="config_hash")

    @field_validator("dataset_hashes")
    @classmethod
    def _check_dataset_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        return _validate_dataset_hashes(value)

    @field_validator("model_fingerprints")
    @classmethod
    def _check_model_fingerprints(
        cls,
        value: dict[str, ManifestModelFingerprint],
    ) -> dict[str, ManifestModelFingerprint]:
        return _validate_model_fingerprints(value)

    @field_validator("environment")
    @classmethod
    def _check_environment(cls, value: dict[str, str]) -> dict[str, str]:
        return _validate_environment(value)

    @field_validator("git_commit")
    @classmethod
    def _check_git_commit(cls, value: str) -> str:
        return _normalise_git_commit(value)

    @field_validator("code_version")
    @classmethod
    def _check_code_version(cls, value: str) -> str:
        return _require_code_version(value)

    @model_validator(mode="after")
    def _check_stage_matches_slug(self) -> Self:
        _check_slug_stage(self.experiment_slug, self.stage)
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def identity_digest(self) -> str:
        """SHA-256 of the pre-registration identity payload."""
        return _identity_digest(
            manifest_version=self.manifest_version,
            experiment_slug=self.experiment_slug,
            stage=self.stage,
            seed=self.seed,
            config_hash=self.config_hash,
            dataset_hashes=self.dataset_hashes,
            model_fingerprints=self.model_fingerprints,
            environment=self.environment,
            git_commit=self.git_commit,
            code_version=self.code_version,
        )


def _validate_dataset_hashes(value: dict[str, str]) -> dict[str, str]:
    if not isinstance(value, dict) or not value:  # pragma: no cover - pydantic enforces the type
        raise ValidationFailure(
            "dataset_hashes must be a non-empty mapping",
            {"field": "dataset_hashes"},
        )
    if len(value) > DATASETS_MAX_ENTRIES:
        raise ValidationFailure(
            f"dataset_hashes exceeds the {DATASETS_MAX_ENTRIES}-entry budget",
            {"field": "dataset_hashes", "entries": len(value)},
        )
    checked: dict[str, str] = {}
    for name, digest in value.items():
        checked[_require_identifier(name, field="dataset_hashes key")] = require_sha256_hex(
            digest,
            field=f"dataset_hashes.{name}",
        )
    return checked


def _validate_model_fingerprints(
    value: dict[str, ManifestModelFingerprint],
) -> dict[str, ManifestModelFingerprint]:
    if not isinstance(value, dict) or not value:  # pragma: no cover - pydantic enforces the type
        raise ValidationFailure(
            "model_fingerprints must be a non-empty mapping",
            {"field": "model_fingerprints"},
        )
    if len(value) > MODELS_MAX_ENTRIES:
        raise ValidationFailure(
            f"model_fingerprints exceeds the {MODELS_MAX_ENTRIES}-entry budget",
            {"field": "model_fingerprints", "entries": len(value)},
        )
    checked: dict[str, ManifestModelFingerprint] = {}
    for name, entry in value.items():
        key = _require_identifier(name, field="model_fingerprints key")
        if not isinstance(entry, ManifestModelFingerprint):
            raise ValidationFailure(
                "model_fingerprints entries must be ManifestModelFingerprint values",
                {"field": "model_fingerprints", "model": key},
            )
        checked[key] = entry
    return checked


def _validate_environment(value: dict[str, str]) -> dict[str, str]:
    if not isinstance(value, dict) or not value:  # pragma: no cover - pydantic enforces the type
        raise ValidationFailure("environment must be a non-empty mapping", {"field": "environment"})
    if len(value) > ENVIRONMENT_MAX_ENTRIES:
        raise ValidationFailure(
            f"environment exceeds the {ENVIRONMENT_MAX_ENTRIES}-entry budget",
            {"field": "environment", "entries": len(value)},
        )
    checked: dict[str, str] = {}
    for key, item in value.items():
        if (
            not isinstance(key, str)
            or len(key) > _ENVIRONMENT_KEY_MAX_LENGTH
            or _ENVIRONMENT_KEY_RE.fullmatch(key) is None
        ):
            raise ValidationFailure(
                "environment keys must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}",
                {"field": "environment", "length": len(key) if isinstance(key, str) else None},
            )
        checked[key] = _require_str(
            item,
            field=f"environment.{key}",
            max_length=_ENVIRONMENT_VALUE_MAX_LENGTH,
        )
    return checked


# --------------------------------------------------------------------------------------------------
# Manifest document
# --------------------------------------------------------------------------------------------------


class ReproducibilityManifest(_ManifestModel):
    """The frozen evidence record of one execution (``RESEARCH_PROTOCOL.md §11``)."""

    manifest_version: Literal["1"] = MANIFEST_VERSION
    run_id: str
    experiment_slug: str
    stage: int = Field(strict=True, ge=1, le=3)
    seed: int = Field(strict=True, ge=0, le=_MAX_SEED)
    config: dict[str, Any]
    config_hash: str
    dataset_hashes: dict[str, str] = Field(min_length=1)
    model_fingerprints: dict[str, ManifestModelFingerprint] = Field(min_length=1)
    environment: dict[str, str] = Field(min_length=1)
    git_commit: str = GIT_COMMIT_NO_GIT
    code_version: str
    metrics: dict[str, float]
    started_at: datetime
    finished_at: datetime
    tolerance: dict[str, float] = Field(default_factory=dict)

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str) -> str:
        return require_canonical_uuid(value, field="run_id")

    @field_validator("experiment_slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        if _EXPERIMENT_SLUG_RE.fullmatch(value) is None:
            raise ValidationFailure(
                "experiment_slug must match EXP-S[123]-<three digits>",
                {"field": "experiment_slug", "value": value[:128]},
            )
        return value

    @field_validator("config", mode="before")
    @classmethod
    def _check_config(cls, value: object) -> dict[str, Any]:
        return _normalise_json_object(value, field="config")

    @field_validator("config_hash")
    @classmethod
    def _check_config_hash(cls, value: str) -> str:
        return require_sha256_hex(value, field="config_hash")

    @field_validator("dataset_hashes")
    @classmethod
    def _check_dataset_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        return _validate_dataset_hashes(value)

    @field_validator("model_fingerprints")
    @classmethod
    def _check_model_fingerprints(
        cls,
        value: dict[str, ManifestModelFingerprint],
    ) -> dict[str, ManifestModelFingerprint]:
        return _validate_model_fingerprints(value)

    @field_validator("environment")
    @classmethod
    def _check_environment(cls, value: dict[str, str]) -> dict[str, str]:
        return _validate_environment(value)

    @field_validator("git_commit")
    @classmethod
    def _check_git_commit(cls, value: str) -> str:
        return _normalise_git_commit(value)

    @field_validator("code_version")
    @classmethod
    def _check_code_version(cls, value: str) -> str:
        return _require_code_version(value)

    @field_validator("metrics", mode="before")
    @classmethod
    def _check_metrics(cls, value: object) -> dict[str, float]:
        return normalise_metrics(value)

    @field_validator("tolerance", mode="before")
    @classmethod
    def _check_tolerance(cls, value: object) -> dict[str, float]:
        return _normalise_tolerance(value)

    @field_validator("started_at")
    @classmethod
    def _check_started_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="started_at")

    @field_validator("finished_at")
    @classmethod
    def _check_finished_at(cls, value: datetime) -> datetime:
        return require_utc_datetime(value, field="finished_at")

    @model_validator(mode="after")
    def _check_document(self) -> Self:
        _check_slug_stage(self.experiment_slug, self.stage)
        if self.finished_at < self.started_at:
            raise ValidationFailure(
                "finished_at must not precede started_at",
                {
                    "field": "finished_at",
                    "started_at": _instant_text(self.started_at),
                    "finished_at": _instant_text(self.finished_at),
                },
            )
        expected_hash = config_digest(self.config)
        if expected_hash != self.config_hash:
            raise ValidationFailure(
                "config_hash does not match the canonical config snapshot",
                {
                    "field": "config_hash",
                    "supplied": self.config_hash,
                    "expected": expected_hash,
                },
            )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def metric_results_hash(self) -> str:
        """SHA-256 over the quantised metric map (:data:`METRIC_DIGEST_PRECISION` digits)."""
        return _metric_results_digest(self.metrics)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def identity_digest(self) -> str:
        """SHA-256 of the pre-registration identity payload (the ``runs.manifest_hash`` value)."""
        return _identity_digest(
            manifest_version=self.manifest_version,
            experiment_slug=self.experiment_slug,
            stage=self.stage,
            seed=self.seed,
            config_hash=self.config_hash,
            dataset_hashes=self.dataset_hashes,
            model_fingerprints=self.model_fingerprints,
            environment=self.environment,
            git_commit=self.git_commit,
            code_version=self.code_version,
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def reproducibility_digest(self) -> str:
        """SHA-256 of the rerun-equality facts; independent of registration, time and run id."""
        return canonical_digest(
            _reproducibility_payload(
                manifest_version=self.manifest_version,
                seed=self.seed,
                config_hash=self.config_hash,
                dataset_hashes=self.dataset_hashes,
                model_fingerprints=self.model_fingerprints,
                metric_results_hash=self.metric_results_hash,
            )
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def digest(self) -> str:
        """SHA-256 of the complete manifest document (the content address of this evidence)."""
        payload = _identity_payload(
            manifest_version=self.manifest_version,
            experiment_slug=self.experiment_slug,
            stage=self.stage,
            seed=self.seed,
            config_hash=self.config_hash,
            dataset_hashes=self.dataset_hashes,
            model_fingerprints=self.model_fingerprints,
            environment=self.environment,
            git_commit=self.git_commit,
            code_version=self.code_version,
        )
        payload["run_id"] = self.run_id
        payload["metric_results_hash"] = self.metric_results_hash
        payload["started_at"] = _instant_text(self.started_at)
        payload["finished_at"] = _instant_text(self.finished_at)
        payload["tolerance"] = {
            name: _quantise_metric(value) for name, value in self.tolerance.items()
        }
        return canonical_digest(payload)


# --------------------------------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------------------------------


def build_manifest(
    *,
    experiment: ExperimentDefinition,
    run_id: str,
    seed: int,
    config: Mapping[str, Any],
    dataset_hashes: Mapping[str, str],
    model_fingerprints: Mapping[str, Mapping[str, object] | ManifestModelFingerprint],
    metrics: Mapping[str, float],
    started_at: datetime,
    finished_at: datetime,
    environment: Mapping[str, str],
    git_commit: str | None,
    code_version: str,
    tolerance: Mapping[str, float] | None = None,
) -> ReproducibilityManifest:
    """Build and validate the manifest of one finished run.

    ``config_hash`` is derived here with :func:`config_digest`; the caller never supplies it, so a
    manifest cannot claim a config it did not run. ``git_commit=None`` records
    :data:`GIT_COMMIT_NO_GIT`; the environment is measured by the caller (``collect_environment``
    belongs to the CLI, not to this pure builder).

    Raises:
        ValidationFailure: When the definition is not an :class:`ExperimentDefinition`, the config
            is not a bounded JSON object, a dataset/model fingerprint is missing or malformed, a
            metric is not a finite number, a timestamp is not UTC, or ``finished_at`` precedes
            ``started_at``.
    """
    if not isinstance(experiment, ExperimentDefinition):
        raise ValidationFailure(
            "build_manifest requires an ExperimentDefinition",
            {"value_type": type(experiment).__name__},
        )
    normalised_config = _normalise_json_object(config, field="config")
    payload: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "run_id": run_id,
        "experiment_slug": experiment.slug,
        "stage": int(experiment.stage),
        "seed": seed,
        "config": normalised_config,
        "config_hash": config_digest(normalised_config),
        "dataset_hashes": dict(dataset_hashes),
        "model_fingerprints": {
            name: entry.model_dump() if isinstance(entry, ManifestModelFingerprint) else dict(entry)
            for name, entry in model_fingerprints.items()
        },
        "environment": dict(environment),
        "git_commit": _normalise_git_commit(git_commit),
        "code_version": code_version,
        "metrics": normalise_metrics(metrics),
        "started_at": started_at,
        "finished_at": finished_at,
        "tolerance": {} if tolerance is None else dict(tolerance),
    }
    return ReproducibilityManifest.model_validate(payload)


@dataclass(frozen=True, slots=True)
class ManifestPreRegistration:
    """The pre-execution identity of a manifest, plus the environment it captured."""

    identity: ManifestIdentity


@runtime_checkable
class ManifestBuilder(Protocol):
    """What :class:`~john_connor.experiments.runner.LocalExperimentRunner` needs from a builder.

    ``pre_register`` is called before the run row exists (no ``run_id``, no metrics, no
    timestamps); ``build`` is called once the run function returned. Both must derive the identity
    from the same measured facts so ``pre_register(...).identity.identity_digest`` equals the
    ``identity_digest`` of the manifest built afterwards — the runner verifies that equality before
    it marks a run ``SUCCEEDED``.
    """

    def pre_register(
        self,
        *,
        experiment: ExperimentDefinition,
        seed: int,
        config: Mapping[str, Any],
    ) -> ManifestPreRegistration: ...

    def build(
        self,
        *,
        experiment: ExperimentDefinition,
        run_id: str,
        seed: int,
        config: Mapping[str, Any],
        metrics: Mapping[str, float],
        started_at: datetime,
        finished_at: datetime,
    ) -> ReproducibilityManifest: ...


class ExperimentManifestBuilder:
    """A :class:`ManifestBuilder` bound to the measured facts of one experiment.

    The dataset hashes, model fingerprints, environment, git commit, code version and declared
    tolerance are captured once and reused for every run of the experiment, so a run cannot
    silently re-measure its own provenance.

    Raises:
        ValidationFailure: When a bound fact is malformed (validated eagerly at construction).
    """

    __slots__ = (
        "_code_version",
        "_dataset_hashes",
        "_environment",
        "_git_commit",
        "_model_fingerprints",
        "_tolerance",
    )

    def __init__(
        self,
        *,
        dataset_hashes: Mapping[str, str],
        model_fingerprints: Mapping[str, Mapping[str, object] | ManifestModelFingerprint],
        environment: Mapping[str, str],
        code_version: str,
        git_commit: str | None = None,
        tolerance: Mapping[str, float] | None = None,
    ) -> None:
        self._dataset_hashes = _validate_dataset_hashes(dict(dataset_hashes))
        self._model_fingerprints = _validate_model_fingerprints(
            {
                name: ManifestModelFingerprint.model_validate(dict(entry))
                for name, entry in model_fingerprints.items()
            }
        )
        self._environment = _validate_environment(dict(environment))
        self._git_commit = _normalise_git_commit(git_commit)
        self._code_version = _require_code_version(code_version)
        self._tolerance = _normalise_tolerance({} if tolerance is None else tolerance)

    def pre_register(
        self,
        *,
        experiment: ExperimentDefinition,
        seed: int,
        config: Mapping[str, Any],
    ) -> ManifestPreRegistration:
        """Derive the identity digest before the run row is created.

        Raises:
            ValidationFailure: When the experiment, seed or config is malformed.
        """
        if not isinstance(experiment, ExperimentDefinition):
            raise ValidationFailure(
                "pre_register requires an ExperimentDefinition",
                {"value_type": type(experiment).__name__},
            )
        identity = ManifestIdentity(
            manifest_version=MANIFEST_VERSION,
            experiment_slug=experiment.slug,
            stage=int(experiment.stage),
            seed=seed,
            config_hash=config_digest(config),
            dataset_hashes=self._dataset_hashes,
            model_fingerprints=self._model_fingerprints,
            environment=self._environment,
            git_commit=self._git_commit,
            code_version=self._code_version,
        )
        return ManifestPreRegistration(identity=identity)

    def build(
        self,
        *,
        experiment: ExperimentDefinition,
        run_id: str,
        seed: int,
        config: Mapping[str, Any],
        metrics: Mapping[str, float],
        started_at: datetime,
        finished_at: datetime,
    ) -> ReproducibilityManifest:
        """Build the manifest of the finished run with the bound measured facts."""
        return build_manifest(
            experiment=experiment,
            run_id=run_id,
            seed=seed,
            config=config,
            dataset_hashes=self._dataset_hashes,
            model_fingerprints=self._model_fingerprints,
            metrics=metrics,
            started_at=started_at,
            finished_at=finished_at,
            environment=self._environment,
            git_commit=self._git_commit,
            code_version=self._code_version,
            tolerance=self._tolerance,
        )


# --------------------------------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------------------------------


def manifest_to_json(manifest: ReproducibilityManifest, *, indent: int | None = None) -> str:
    """Serialise a manifest to deterministic JSON, computed digests included.

    Raises:
        ValidationFailure: When ``manifest`` is not a :class:`ReproducibilityManifest`.
    """
    if not isinstance(manifest, ReproducibilityManifest):
        raise ValidationFailure(
            "manifest_to_json requires a ReproducibilityManifest",
            {"value_type": type(manifest).__name__},
        )
    payload = manifest.model_dump(mode="json")
    if indent is None:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    return json.dumps(
        payload,
        sort_keys=True,
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
    )


def manifest_from_json(document: str | bytes) -> ReproducibilityManifest:
    """Parse and verify a manifest document.

    The schema is validated by the frozen model and every computed digest present in the document
    is recomputed from the parsed content. A document whose stored digest does not match its
    content is rejected rather than silently "repaired".

    Raises:
        ValidationFailure: When the document is not UTF-8 JSON, is not a JSON object, exceeds
            :data:`MANIFEST_MAX_BYTES`, is missing a computed field, or violates the schema.
        IntegrityError: When a stored digest does not match the recomputed value.
    """
    if isinstance(document, bytes):
        try:
            text = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationFailure(
                "manifest document must be UTF-8 encoded",
                {"field": "manifest"},
            ) from exc
    elif isinstance(document, str):
        text = document
    else:
        raise ValidationFailure(
            "manifest document must be text or bytes",
            {"value_type": type(document).__name__},
        )
    if len(text) > MANIFEST_MAX_BYTES or len(text.encode("utf-8")) > MANIFEST_MAX_BYTES:
        raise ValidationFailure(
            f"manifest document exceeds the {MANIFEST_MAX_BYTES}-byte budget",
            {"length": len(text)},
        )
    try:
        decoded: object = json.loads(text)
    except ValueError as exc:
        raise ValidationFailure(
            "manifest document is not valid JSON", {"field": "manifest"}
        ) from exc
    if not isinstance(decoded, dict):
        raise ValidationFailure("manifest document must be a JSON object", {"field": "manifest"})
    payload = dict(decoded)
    supplied: dict[str, str] = {}
    for name in _COMPUTED_FIELDS:
        if name not in payload:
            raise ValidationFailure(
                f"manifest document is missing the {name} field",
                {"field": name},
            )
        value = payload.pop(name)
        if not isinstance(value, str):
            raise ValidationFailure(
                f"manifest field {name} must be a string digest",
                {"field": name},
            )
        supplied[name] = value
    manifest = ReproducibilityManifest.model_validate(payload)
    for name, stored in supplied.items():
        recomputed = getattr(manifest, name)
        if stored != recomputed:
            raise IntegrityError(
                "manifest digest verification failed",
                {"field": name, "supplied": stored, "recomputed": recomputed},
            )
    return manifest


# --------------------------------------------------------------------------------------------------
# Rerun verification
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RerunVerification:
    """The outcome of comparing a rerun manifest with the original.

    ``equal`` only states that every required field is identical and every metric delta is within
    ``tolerance``. It is never a claim of semantic equivalence or of correctness.
    """

    equal: bool
    metric_deltas: Mapping[str, float]
    mismatched_fields: tuple[str, ...]
    tolerance: float


def verify_rerun(
    original: ReproducibilityManifest,
    rerun: ReproducibilityManifest,
    *,
    tolerance: float = 0.0,
) -> RerunVerification:
    """Compare a rerun with the original manifest under a declared absolute tolerance.

    Seed, config hash, dataset hashes and model fingerprints must match exactly; a metric set that
    differs also fails. Every shared metric is compared as ``rerun - original`` and its absolute
    delta must not exceed ``tolerance`` (``0.0`` means exact equality of the measured floats).
    Metric results hashes are allowed to differ when the metrics agree within a non-zero tolerance:
    the quantised hash is a function of the measurement, not of the declared acceptance window.

    Raises:
        ValidationFailure: When an argument is not a manifest or ``tolerance`` is not a finite,
            non-negative number.
    """
    if not isinstance(original, ReproducibilityManifest):
        raise ValidationFailure(
            "verify_rerun requires a ReproducibilityManifest as the original",
            {"value_type": type(original).__name__},
        )
    if not isinstance(rerun, ReproducibilityManifest):
        raise ValidationFailure(
            "verify_rerun requires a ReproducibilityManifest as the rerun",
            {"value_type": type(rerun).__name__},
        )
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise ValidationFailure(
            "tolerance must be a number",
            {"value_type": type(tolerance).__name__},
        )
    window = float(tolerance)
    if not math.isfinite(window) or window < 0.0:
        raise ValidationFailure(
            "tolerance must be a finite, non-negative number",
            {"tolerance": window},
        )

    mismatched: list[str] = []
    for field in ("seed", "config_hash", "dataset_hashes", "model_fingerprints"):
        if getattr(original, field) != getattr(rerun, field):
            mismatched.append(field)

    deltas: dict[str, float] = {}
    for name in sorted(set(original.metrics) | set(rerun.metrics)):
        if name not in original.metrics or name not in rerun.metrics:
            mismatched.append(f"metrics.{name}")
            continue
        delta = rerun.metrics[name] - original.metrics[name]
        deltas[name] = delta
        if abs(delta) > window:
            mismatched.append(f"metrics.{name}")

    return RerunVerification(
        equal=not mismatched,
        metric_deltas=MappingProxyType(deltas),
        mismatched_fields=tuple(mismatched),
        tolerance=window,
    )
