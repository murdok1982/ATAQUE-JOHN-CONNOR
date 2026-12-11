"""JCLP envelope, canonical serialisation, signatures, nonces and versioning."""

from __future__ import annotations

from john_connor.protocol.envelope import (
    MAX_ENVELOPE_BYTES,
    MAX_ENVELOPE_TENSOR_ELEMENTS,
    MAX_ENVELOPE_TTL_SECONDS,
    MAX_METADATA_ENTRIES,
    MAX_PROVENANCE_CHAIN_LENGTH,
    PROTOCOL_VERSION,
    AuthorizationScope,
    JCLPEnvelope,
    TensorSchema,
)

__all__ = [
    "MAX_ENVELOPE_BYTES",
    "MAX_ENVELOPE_TENSOR_ELEMENTS",
    "MAX_ENVELOPE_TTL_SECONDS",
    "MAX_METADATA_ENTRIES",
    "MAX_PROVENANCE_CHAIN_LENGTH",
    "PROTOCOL_VERSION",
    "AuthorizationScope",
    "JCLPEnvelope",
    "TensorSchema",
]
