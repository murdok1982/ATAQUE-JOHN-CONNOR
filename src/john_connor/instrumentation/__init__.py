"""Reversible hooks and controlled capture of embeddings and hidden states."""

from __future__ import annotations

from john_connor.instrumentation.extractor import (
    MAX_BATCH_SIZE,
    MAX_SEQUENCE_LENGTH,
    CapturedRepresentation,
    CaptureError,
    RepresentationExtractor,
    compute_stats,
)
from john_connor.instrumentation.hooks import (
    HookError,
    HookFunction,
    HookRestoreError,
    ReversibleHooks,
)

__all__ = [
    "MAX_BATCH_SIZE",
    "MAX_SEQUENCE_LENGTH",
    "CaptureError",
    "CapturedRepresentation",
    "HookError",
    "HookFunction",
    "HookRestoreError",
    "RepresentationExtractor",
    "ReversibleHooks",
    "compute_stats",
]
