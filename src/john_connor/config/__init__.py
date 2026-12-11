"""Configuration boundary: locked constants, path resolution and validated settings.

Importing this package performs no I/O: settings are only built when :class:`JCSettings` (or
:func:`load_config_file`) is instantiated, and no directory is created until
:func:`ensure_private_dir` is called explicitly.
"""

from __future__ import annotations

from john_connor.config.defaults import (
    API_PORT_MAX,
    API_PORT_MIN,
    APP_DIR_NAME,
    ARTIFACT_DIR_NAME,
    CONFIG_DIR_NAME,
    CONFIG_FILE_NAME,
    DB_FILE_NAME,
    DEFAULT_API_HOST,
    DEFAULT_API_PORT,
    DEFAULT_LOG_LEVEL,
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
from john_connor.config.paths import (
    default_artifact_dir,
    default_config_path,
    default_data_dir,
    default_key_dir,
    ensure_parent,
    ensure_private_dir,
    resolve_repo_root,
)
from john_connor.config.settings import JCSettings, LogLevel, Profile, load_config_file

__all__ = [
    "API_PORT_MAX",
    "API_PORT_MIN",
    "APP_DIR_NAME",
    "ARTIFACT_DIR_NAME",
    "CONFIG_DIR_NAME",
    "CONFIG_FILE_NAME",
    "DB_FILE_NAME",
    "DEFAULT_API_HOST",
    "DEFAULT_API_PORT",
    "DEFAULT_LOG_LEVEL",
    "DEFAULT_MODEL_ROOT",
    "DEFAULT_SQLITE_TIMEOUT",
    "DEFAULT_TORCH_THREADS",
    "KEY_DIR_NAME",
    "LOOPBACK_HOSTS",
    "MAX_ARTIFACT_BYTES",
    "MAX_BATCH_SIZE",
    "MAX_BATCH_SIZE_LIMIT",
    "MAX_RATE_LIMIT_PER_MINUTE",
    "MAX_SEQUENCE_LENGTH",
    "MAX_SEQUENCE_LENGTH_LIMIT",
    "MAX_SQLITE_TIMEOUT_SECONDS",
    "MAX_TENSOR_BYTES",
    "MAX_TORCH_THREADS",
    "RATE_LIMIT_PER_MINUTE",
    "SCHEMA_VERSION",
    "JCSettings",
    "LogLevel",
    "Profile",
    "default_artifact_dir",
    "default_config_path",
    "default_data_dir",
    "default_key_dir",
    "ensure_parent",
    "ensure_private_dir",
    "load_config_file",
    "resolve_repo_root",
]
