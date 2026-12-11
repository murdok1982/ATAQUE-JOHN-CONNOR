"""Declarative, versioned and hashed cross-model representation adapters."""

from __future__ import annotations

from typing import cast

from john_connor.adapters.affine import DEFAULT_AFFINE_RIDGE, AffineAdapter
from john_connor.adapters.base import (
    AdapterFactory,
    AdapterFitReport,
    AdapterRegistry,
    FloatArray,
    RepresentationAdapter,
)
from john_connor.adapters.budget import (
    ADAPTER_BUDGET_REASON,
    AdapterBudgetError,
    BudgetReport,
    budget_report,
    count_parameters,
    enforce_budget,
    max_hidden_dim,
    max_projection_dim,
    mlp_parameter_count,
    orthogonal_parameter_count,
    projection_parameter_count,
)
from john_connor.adapters.cca_projection import CCAProjectionAdapter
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
from john_connor.adapters.identity import (
    MIN_FIT_SAMPLES,
    IdentityAdapter,
    fit_statistics,
    identity_baseline_r2,
)
from john_connor.adapters.mlp_shallow import MLPShallowAdapter
from john_connor.adapters.orthogonal import OrthogonalAdapter
from john_connor.adapters.store import (
    ADAPTER_CODE_VERSION,
    ADAPTER_MEDIA_TYPE,
    MAX_ADAPTER_ARTIFACT_BYTES,
    MAX_ADAPTER_TENSORS,
    AdapterStore,
    ModelDescriptor,
)

__all__ = [
    "ADAPTER_BUDGET_REASON",
    "ADAPTER_CODE_VERSION",
    "ADAPTER_MANIFEST_VERSION",
    "ADAPTER_MEDIA_TYPE",
    "DEFAULT_AFFINE_RIDGE",
    "DST_FINGERPRINT_DRIFT",
    "MAX_ADAPTER_ARTIFACT_BYTES",
    "MAX_ADAPTER_PARAMETERS",
    "MAX_ADAPTER_TENSORS",
    "MIN_FIT_SAMPLES",
    "SRC_FINGERPRINT_DRIFT",
    "AdapterBudgetError",
    "AdapterFactory",
    "AdapterFitReport",
    "AdapterManifest",
    "AdapterRecord",
    "AdapterRegistry",
    "AdapterStatus",
    "AdapterStore",
    "AdapterType",
    "AffineAdapter",
    "BudgetReport",
    "CCAProjectionAdapter",
    "FloatArray",
    "IdentityAdapter",
    "MLPShallowAdapter",
    "ModelDescriptor",
    "OrthogonalAdapter",
    "RepresentationAdapter",
    "budget_report",
    "count_parameters",
    "default_adapter_registry",
    "enforce_budget",
    "fit_statistics",
    "identity_baseline_r2",
    "manifest_digest",
    "max_hidden_dim",
    "max_projection_dim",
    "mlp_parameter_count",
    "orthogonal_parameter_count",
    "projection_parameter_count",
    "require_adapter_type",
]


def default_adapter_registry() -> AdapterRegistry:
    """Return the registry binding every implemented family to its array factory.

    The registry is built per call and holds no process-global state. Factories are the families'
    ``from_arrays`` classmethods: they reconstruct parameters from already-validated ``safetensors``
    arrays and never execute artifact code.

    The ``cast`` calls document a deliberate static/runtime boundary: adapter ``transform``
    returns ``float64`` for numeric fidelity, while the structural protocol's alias names a
    ``float32`` array. Runtime protocol checks only require the documented methods, and the store
    only consumes ``to_arrays`` (which is exactly ``float32``).
    """
    return AdapterRegistry(
        {
            AdapterType.IDENTITY: cast(AdapterFactory, IdentityAdapter.from_arrays),
            AdapterType.AFFINE: cast(AdapterFactory, AffineAdapter.from_arrays),
            AdapterType.ORTHOGONAL: cast(AdapterFactory, OrthogonalAdapter.from_arrays),
            AdapterType.CCA_PROJECTION: cast(AdapterFactory, CCAProjectionAdapter.from_arrays),
            AdapterType.MLP_SHALLOW: cast(AdapterFactory, MLPShallowAdapter.from_arrays),
        }
    )
