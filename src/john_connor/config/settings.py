"""Strict, frozen application settings.

``JCSettings`` is the single source of runtime configuration. It is validated once at the process
boundary and then treated as immutable; every invalid value fails fast as a
:class:`~john_connor.core.errors.ConfigurationError` whose ``details["field"]`` names the dotted
path of the offending key, so operators get ``api_host`` and never a pydantic traceback.

Precedence (``SPEC.md REQ-02``): ``JC_*`` environment variables override the optional TOML file,
which overrides the locked defaults. The TOML file is **never** read implicitly - only
:func:`load_config_file` parses it, with an explicit dotted-key schema - so a stray
``config/jc.toml`` can never change behaviour behind the operator's back.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, ValidationError, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from john_connor.config.defaults import (
    API_PORT_MAX,
    API_PORT_MIN,
    DB_FILE_NAME,
    DEFAULT_API_HOST,
    DEFAULT_API_PORT,
    DEFAULT_MODEL_ROOT,
    DEFAULT_SQLITE_TIMEOUT,
    DEFAULT_TORCH_THREADS,
    KEY_DIR_NAME,
    LOOPBACK_HOSTS,
    MAX_ARTIFACT_BYTES,
    MAX_BATCH_SIZE,
    MAX_BATCH_SIZE_LIMIT,
    MAX_RATE_LIMIT_PER_MINUTE,
    MAX_SEQUENCE_LENGTH,
    MAX_SEQUENCE_LENGTH_LIMIT,
    MAX_SQLITE_TIMEOUT_SECONDS,
    MAX_TENSOR_BYTES,
    MAX_TORCH_THREADS,
    RATE_LIMIT_PER_MINUTE,
    SCHEMA_VERSION,
)
from john_connor.config.paths import default_artifact_dir, default_data_dir
from john_connor.core.errors import ConfigurationError

#: Execution profile; v1 supports only CPU-bound profiles.
Profile = Literal["cpu", "low-memory"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

_SQLITE_PREFIX: Final[str] = "sqlite:///"
_FORBIDDEN_URL_MARKERS: Final[tuple[str, ...]] = ("?", "#", ";")
_NON_FILE_DATABASES: Final[tuple[str, ...]] = (":memory:", "file:")
_MAX_CONFIG_BYTES: Final[int] = 1024 * 1024

#: Explicit, documented mapping from TOML dotted keys to settings field names. Unknown keys are a
#: configuration error, never silently ignored.
_TOML_TO_SETTINGS: Final[Mapping[str, str]] = {
    "profile": "profile",
    "api.host": "api_host",
    "api.port": "api_port",
    "api.allow_non_loopback": "allow_non_loopback",
    "api.rate_limit_per_minute": "rate_limit_per_minute",
    "runtime.offline_mode": "offline_mode",
    "runtime.log_level": "log_level",
    "runtime.torch_threads": "torch_threads",
    "storage.data_dir": "data_dir",
    "storage.artifact_dir": "artifact_dir",
    "storage.database_url": "database_url",
    "storage.key_dir": "key_dir",
    "storage.max_payload_bytes": "max_tensor_bytes",
    "storage.max_artifact_bytes": "max_artifact_bytes",
    "storage.sqlite_timeout": "sqlite_timeout",
    "limits.max_sequence_length": "max_sequence_length",
    "limits.max_batch_size": "max_batch_size",
    "models.root": "model_root",
}
_SCHEMA_VERSION_KEY: Final[str] = "schema_version"


def _resolve_path(value: Path, field: str) -> Path:
    """Expand and absolutize a configured directory without touching the filesystem."""
    candidate = Path(value).expanduser()
    try:
        return candidate.resolve()
    except OSError as exc:  # pragma: no cover - defensive: resolution rarely fails
        raise ConfigurationError(
            f"invalid configuration value for {field}: path cannot be resolved",
            {"field": field, "path": str(candidate), "reason": str(exc)},
        ) from exc


def _sqlite_path(url: str) -> Path:
    """Return the absolute file path encoded in a ``sqlite:///`` database URL.

    Raises:
        ConfigurationError: When the URL is not a file-backed sqlite URL.
    """
    if not url.startswith(_SQLITE_PREFIX):
        raise ConfigurationError(
            "invalid configuration value for database_url: only sqlite:/// file URLs are supported",
            {"field": "database_url", "reason": "unsupported scheme"},
        )
    remainder = url[len(_SQLITE_PREFIX) :]
    if not remainder:
        raise ConfigurationError(
            "invalid configuration value for database_url: the database file is missing",
            {"field": "database_url", "reason": "empty database path"},
        )
    if any(marker in remainder for marker in _FORBIDDEN_URL_MARKERS):
        raise ConfigurationError(
            "invalid configuration value for database_url: query, fragment and uri parameters "
            "are not supported",
            {"field": "database_url", "reason": "query or uri parameters present"},
        )
    if remainder.startswith("//"):
        raise ConfigurationError(
            "invalid configuration value for database_url: a network host is not supported",
            {"field": "database_url", "reason": "host component present"},
        )
    if remainder.startswith(_NON_FILE_DATABASES):
        raise ConfigurationError(
            "invalid configuration value for database_url: an in-memory or file: URI cannot hold "
            "the authoritative database",
            {"field": "database_url", "reason": "database must be a durable file"},
        )
    return _resolve_path(Path(remainder), "database_url")


def _mask_credentials(url: str) -> str:
    """Mask ``user:password@`` userinfo so a URL is safe to serve from ``/config``."""
    scheme, separator, remainder = url.partition("://")
    if not separator:
        return url
    authority_end = remainder.find("/")
    authority = remainder if authority_end == -1 else remainder[:authority_end]
    rest = "" if authority_end == -1 else remainder[authority_end:]
    if "@" in authority:
        authority = f"***@{authority.rsplit('@', 1)[1]}"
    return f"{scheme}://{authority}{rest}"


def _as_configuration_error(exc: ValidationError) -> ConfigurationError:
    """Convert a pydantic validation error into a dotted-field configuration error."""
    errors = exc.errors()
    if not errors:  # pragma: no cover - pydantic always reports at least one error
        return ConfigurationError("invalid configuration", {"field": "<root>"})
    first = errors[0]
    location = [str(part) for part in first["loc"]]
    field = ".".join(location) if location else "<root>"
    reason = str(first["msg"])
    return ConfigurationError(
        f"invalid configuration value for {field}: {reason}",
        {"field": field, "reason": reason, "type": str(first["type"])},
    )


class JCSettings(BaseSettings):
    """Immutable, validated runtime configuration.

    Field names are also the dotted paths reported in :class:`ConfigurationError` details and the
    ``JC_<FIELD>`` environment variable suffixes (case-insensitive).
    """

    model_config = SettingsConfigDict(
        env_prefix="JC_",
        env_file=".env",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    profile: Profile = "cpu"
    model_root: Path = DEFAULT_MODEL_ROOT
    data_dir: Path = Field(default_factory=default_data_dir)
    artifact_dir: Path | None = None
    database_url: str | None = None
    api_host: str = DEFAULT_API_HOST
    api_port: int = Field(default=DEFAULT_API_PORT, ge=API_PORT_MIN, le=API_PORT_MAX)
    log_level: LogLevel = "INFO"
    offline_mode: bool = True
    max_tensor_bytes: int = Field(default=MAX_TENSOR_BYTES, ge=1, le=MAX_ARTIFACT_BYTES)
    max_sequence_length: int = Field(
        default=MAX_SEQUENCE_LENGTH, ge=1, le=MAX_SEQUENCE_LENGTH_LIMIT
    )
    max_batch_size: int = Field(default=MAX_BATCH_SIZE, ge=1, le=MAX_BATCH_SIZE_LIMIT)
    max_artifact_bytes: int = Field(default=MAX_ARTIFACT_BYTES, ge=1, le=MAX_ARTIFACT_BYTES)
    rate_limit_per_minute: int = Field(
        default=RATE_LIMIT_PER_MINUTE, ge=1, le=MAX_RATE_LIMIT_PER_MINUTE
    )
    sqlite_timeout: float = Field(
        default=DEFAULT_SQLITE_TIMEOUT, gt=0, le=MAX_SQLITE_TIMEOUT_SECONDS
    )
    torch_threads: int = Field(default=DEFAULT_TORCH_THREADS, ge=1, le=MAX_TORCH_THREADS)
    allow_non_loopback: bool = False
    key_dir: Path | None = None

    def __init__(self, **values: Any) -> None:
        try:
            super().__init__(**values)
        except ValidationError as exc:
            raise _as_configuration_error(exc) from None

    # -- validation ---------------------------------------------------------

    @field_validator("api_host")
    @classmethod
    def _normalized_host(cls, value: str) -> str:
        host = value.strip()
        if not host:
            raise ConfigurationError(
                "invalid configuration value for api_host: the bind address is empty",
                {"field": "api_host", "reason": "empty host"},
            )
        return host

    @field_validator("data_dir", "model_root", mode="after")
    @classmethod
    def _absolute_required_path(cls, value: Path, info: ValidationInfo) -> Path:
        return _resolve_path(value, str(info.field_name))

    @field_validator("artifact_dir", "key_dir", mode="after")
    @classmethod
    def _absolute_optional_path(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        if value is None:
            return None
        return _resolve_path(value, str(info.field_name))

    @field_validator("database_url")
    @classmethod
    def _valid_database_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        _sqlite_path(value)
        return value

    @field_validator("offline_mode")
    @classmethod
    def _offline_required(cls, value: bool) -> bool:
        if value is not True:
            raise ConfigurationError(
                "invalid configuration value for offline_mode: the platform never contacts the "
                "network, so offline mode cannot be disabled",
                {"field": "offline_mode", "reason": "offline mode is mandatory"},
            )
        return value

    @model_validator(mode="after")
    def _loopback_only(self) -> JCSettings:
        host = self.api_host.lower()
        if host not in LOOPBACK_HOSTS and not self.allow_non_loopback:
            raise ConfigurationError(
                "invalid configuration value for api_host: binding to a non-loopback address "
                "requires allow_non_loopback",
                {"field": "api_host", "reason": "non-loopback bind address", "host": self.api_host},
            )
        return self

    # -- derived locations --------------------------------------------------

    @property
    def resolved_artifact_dir(self) -> Path:
        """Artifact store root, defaulting to ``<data_dir>/artifacts``."""
        if self.artifact_dir is not None:
            return self.artifact_dir
        return default_artifact_dir(self.data_dir)

    @property
    def resolved_key_dir(self) -> Path:
        """Signing-key directory, defaulting to ``<data_dir>/keys`` (off the exFAT volume)."""
        if self.key_dir is not None:
            return self.key_dir
        return self.data_dir / KEY_DIR_NAME

    @property
    def db_path(self) -> Path:
        """Absolute path of the SQLite database file.

        Raises:
            ConfigurationError: When ``database_url`` is not a file-backed sqlite URL.
        """
        if self.database_url is None:
            return _resolve_path(self.data_dir / DB_FILE_NAME, "data_dir")
        return _sqlite_path(self.database_url)

    @property
    def resolved_database_url(self) -> str:
        """SQLAlchemy URL for the database, always absolute and file-backed.

        The URL is derived from :attr:`db_path`, so a relative or ``~``-prefixed SQLite path is
        expanded once here instead of depending on the process working directory at connect time.
        """
        return f"sqlite:///{self.db_path}"

    @property
    def schema_version(self) -> int:
        """Forward-only migration schema version this build expects."""
        return SCHEMA_VERSION

    def redacted_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot safe to serve from ``GET /config``.

        Every path is rendered as a string and no secret material is included: there is no key,
        token or credential field in this model, and a database URL's userinfo (should one ever
        exist) is masked defensively.
        """
        return {
            "schema_version": SCHEMA_VERSION,
            "profile": self.profile,
            "model_root": str(self.model_root),
            "data_dir": str(self.data_dir),
            "artifact_dir": None if self.artifact_dir is None else str(self.artifact_dir),
            "resolved_artifact_dir": str(self.resolved_artifact_dir),
            "key_dir": None if self.key_dir is None else str(self.key_dir),
            "resolved_key_dir": str(self.resolved_key_dir),
            "database_url": _mask_credentials(self.resolved_database_url),
            "db_path": str(self.db_path),
            "api_host": self.api_host,
            "api_port": self.api_port,
            "allow_non_loopback": self.allow_non_loopback,
            "log_level": self.log_level,
            "offline_mode": self.offline_mode,
            "max_tensor_bytes": self.max_tensor_bytes,
            "max_sequence_length": self.max_sequence_length,
            "max_batch_size": self.max_batch_size,
            "max_artifact_bytes": self.max_artifact_bytes,
            "rate_limit_per_minute": self.rate_limit_per_minute,
            "sqlite_timeout": self.sqlite_timeout,
            "torch_threads": self.torch_threads,
        }

    # -- constructors -------------------------------------------------------

    @classmethod
    def load(cls, **overrides: Any) -> JCSettings:
        """Build settings from the environment only, ignoring any ``.env`` file.

        This is the deterministic entry point for tests and for callers that have already loaded a
        configuration source.
        """
        return cls(_env_file=None, **overrides)


def _flatten_toml(table: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested TOML tables into dotted keys (``storage.max_payload_bytes``)."""
    flattened: dict[str, Any] = {}
    for key, value in table.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(_flatten_toml(value, dotted))
        else:
            flattened[dotted] = value
    return flattened


def _read_config_file(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Parse and schema-check a TOML configuration file.

    Returns:
        The settings values keyed by field name, plus the mapping ``settings field -> toml key``
        for the keys that were actually provided.

    Raises:
        ConfigurationError: When the file is unreadable, malformed, carries an unsupported schema
            version, or contains an unknown key.
    """
    try:
        size_bytes = path.stat().st_size
    except OSError as exc:
        raise ConfigurationError(
            "configuration file cannot be read",
            {"field": "config_file", "path": str(path), "reason": str(exc)},
        ) from exc
    if size_bytes > _MAX_CONFIG_BYTES:
        raise ConfigurationError(
            f"configuration file is too large: {size_bytes} bytes exceeds {_MAX_CONFIG_BYTES}",
            {"field": "config_file", "path": str(path), "size_bytes": size_bytes},
        )
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ConfigurationError(
            "configuration file cannot be read",
            {"field": "config_file", "path": str(path), "reason": str(exc)},
        ) from exc
    try:
        document = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError(
            "configuration file is not valid UTF-8 TOML",
            {"field": "config_file", "path": str(path), "reason": str(exc)},
        ) from exc

    flattened = _flatten_toml(document)
    schema_version = flattened.pop(_SCHEMA_VERSION_KEY, SCHEMA_VERSION)
    if schema_version != SCHEMA_VERSION:
        raise ConfigurationError(
            f"invalid configuration value for {_SCHEMA_VERSION_KEY}: expected "
            f"{SCHEMA_VERSION}, got {schema_version!r}",
            {"field": _SCHEMA_VERSION_KEY, "config_file": str(path)},
        )

    unknown = sorted(key for key in flattened if key not in _TOML_TO_SETTINGS)
    if unknown:
        raise ConfigurationError(
            f"unknown configuration key: {unknown[0]}",
            {"field": unknown[0], "config_file": str(path), "unknown_keys": unknown},
        )

    values = {_TOML_TO_SETTINGS[key]: value for key, value in flattened.items()}
    provided = {_TOML_TO_SETTINGS[key]: key for key in flattened}
    return values, provided


def load_config_file(
    path: Path | str,
    *,
    env_file: str | Path | None = ".env",
    **overrides: Any,
) -> JCSettings:
    """Load settings from ``path`` overlaid by ``JC_*`` environment variables.

    Precedence, highest first: explicit ``overrides``, ``JC_*`` environment variables, the TOML
    file, the locked defaults. Error details name the TOML dotted key
    (``storage.max_payload_bytes``) for values taken from the file and the settings field for
    values taken from the environment.

    Args:
        path: TOML configuration file to read. Nothing is read unless this function is called.
        env_file: Optional dotenv file (pass ``None`` to ignore it).
        **overrides: Highest-precedence values, used by tests and by composition roots.

    Raises:
        ConfigurationError: When the file or any merged value is invalid.
    """
    config_path = Path(path).expanduser().resolve()
    file_values, provided = _read_config_file(config_path)

    environment = JCSettings(_env_file=env_file)
    from_environment = set(environment.model_fields_set)

    merged: dict[str, Any] = {
        field: value for field, value in file_values.items() if field not in from_environment
    }
    merged.update(overrides)

    toml_fields = {
        field: toml_key for field, toml_key in provided.items() if field not in from_environment
    }
    try:
        return JCSettings(_env_file=env_file, **merged)
    except ConfigurationError as exc:
        field = str(exc.details.get("field", ""))
        toml_key = toml_fields.get(field)
        if toml_key is None:
            raise
        reason = str(exc.details.get("reason", exc.message))
        raise ConfigurationError(
            f"invalid configuration value for {toml_key}: {reason}",
            {"field": toml_key, "config_file": str(config_path), "settings_field": field},
        ) from None
