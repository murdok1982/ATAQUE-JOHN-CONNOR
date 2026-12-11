"""Declarative, versioned and hashed cross-model representation adapters."""

from __future__ import annotations

from john_connor.adapters.base import (
    AdapterFactory,
    AdapterFitReport,
    AdapterRegistry,
    FloatArray,
    RepresentationAdapter,
)
from john_connor.adapters.entity import (
    ADAPTER_MANIFEST_VERSION,
    DST_FINGERPRINT_DRIFT,
    MAX_ADAPTER_PARAMETERS,
    SRC_FINGERPRINT_DRIFT,
    AdapterManifest,
    AdapterRecord,
    AdapterStatus,
    AdapterType,
    manifest_digest,
    require_adapter_type,
)
from john_connor.adapters.store import (
    ADAPTER_CODE_VERSION,
    ADAPTER_MEDIA_TYPE,
    MAX_ADAPTER_ARTIFACT_BYTES,
    MAX_ADAPTER_TENSORS,
    AdapterStore,
    ModelDescriptor,
)

__all__ = [
    "ADAPTER_CODE_VERSION",
    "ADAPTER_MANIFEST_VERSION",
    "ADAPTER_MEDIA_TYPE",
    "DST_FINGERPRINT_DRIFT",
    "MAX_ADAPTER_ARTIFACT_BYTES",
    "MAX_ADAPTER_PARAMETERS",
    "MAX_ADAPTER_TENSORS",
    "SRC_FINGERPRINT_DRIFT",
    "AdapterFactory",
    "AdapterFitReport",
    "AdapterManifest",
    "AdapterRecord",
    "AdapterRegistry",
    "AdapterStatus",
    "AdapterStore",
    "AdapterType",
    "FloatArray",
    "ModelDescriptor",
    "RepresentationAdapter",
    "manifest_digest",
    "require_adapter_type",
]
