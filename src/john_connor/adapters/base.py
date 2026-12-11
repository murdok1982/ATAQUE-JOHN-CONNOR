"""Adapter protocol, fitting evidence and the closed adapter-factory registry.

An adapter is a *declarative* mapping between two registered representation widths. It is never
code loaded from an artifact: :mod:`john_connor.adapters.store` reads ``safetensors`` arrays and
asks an explicitly registered factory to wrap them. That is why this module owns the protocol and
the registry but performs no dynamic import - a factory is registered by an importing module (for
example :mod:`john_connor.adapters.affine`) and the registry is an immutable value passed around by
dependency injection, not process-global mutable state.

The fitting report is the held-out evidence required by REQ-23: an adapter carries ``r2``,
``mse``, ``cosine`` and its ``baseline_delta`` against the identity control. The report is a value
object with explicit bounds so a report read from a database row or a test cannot carry NaN,
infinite or negative counts into a signed manifest.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from john_connor.adapters.entity import (
    MAX_ADAPTER_PARAMETERS,
    AdapterType,
    require_adapter_type,
)
from john_connor.core.errors import ValidationFailure

__all__ = [
    "AdapterFactory",
    "AdapterFitReport",
    "AdapterRegistry",
    "FloatArray",
    "RepresentationAdapter",
]

#: The only dtype an adapter tensor may use. Mixed precision is out of scope for v1 (SPEC section
#: 1.2) and the artifact schema declares a single dtype, so accepting anything else would make the
#: contract ambiguous.
type FloatArray = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class AdapterFitReport:
    """Held-out fitting evidence for one adapter.

    Attributes:
        r2: Coefficient of determination on the held-out split (may be negative).
        mse: Mean squared reconstruction error on the held-out split.
        cosine: Mean per-row cosine alignment on the held-out split, in ``[-1, 1]``.
        n_train: Number of training rows; at least one.
        n_test: Number of held-out rows; may be zero only for a parameter-free identity adapter.
        seed: Explicit RNG seed used by the fitting procedure.
        parameter_count: Parameters carried by the fitted adapter, within the hard budget.
        baseline_delta: Improvement over the identity baseline; positive means the adapter gains.

    The report is frozen and validates itself on construction; a caller cannot attach a NaN score
    or a negative sample count and later have it signed into an adapter manifest.
    """

    r2: float
    mse: float
    cosine: float
    n_train: int
    n_test: int
    seed: int
    parameter_count: int
    baseline_delta: float

    def __post_init__(self) -> None:
        r2 = _finite_float(self.r2, field="r2")
        mse = _finite_float(self.mse, field="mse")
        cosine = _finite_float(self.cosine, field="cosine")
        baseline_delta = _finite_float(self.baseline_delta, field="baseline_delta")
        n_train = _non_negative_int(self.n_train, field="n_train")
        n_test = _non_negative_int(self.n_test, field="n_test")
        seed = _non_negative_int(self.seed, field="seed")
        parameter_count = _non_negative_int(self.parameter_count, field="parameter_count")
        if n_train < 1:
            raise ValidationFailure(
                "n_train must be at least one fitted row",
                {"field": "n_train", "n_train": n_train},
            )
        if mse < 0.0:
            raise ValidationFailure(
                "mse must be non-negative",
                {"field": "mse", "mse": mse},
            )
        if not -1.0 <= cosine <= 1.0:
            raise ValidationFailure(
                "cosine must lie in [-1, 1]",
                {"field": "cosine", "cosine": cosine},
            )
        if parameter_count > MAX_ADAPTER_PARAMETERS:
            raise ValidationFailure(
                "parameter_count exceeds the adapter budget",
                {
                    "field": "parameter_count",
                    "parameter_count": parameter_count,
                    "limit": MAX_ADAPTER_PARAMETERS,
                },
            )
        object.__setattr__(self, "r2", r2)
        object.__setattr__(self, "mse", mse)
        object.__setattr__(self, "cosine", cosine)
        object.__setattr__(self, "baseline_delta", baseline_delta)
        object.__setattr__(self, "n_train", n_train)
        object.__setattr__(self, "n_test", n_test)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "parameter_count", parameter_count)

    def beats_identity(self) -> bool:
        """Return whether the adapter strictly improved on the identity control."""
        return self.baseline_delta > 0.0


@runtime_checkable
class RepresentationAdapter(Protocol):
    """The structural contract every adapter family implements.

    Implementations are pure array transforms: ``transform`` never touches the filesystem, the
    network or the model runtime, and ``to_arrays`` returns only ``float32`` NumPy arrays that
    ``safetensors`` can encode. ``fit`` performs the (bounded) fitting procedure and returns its
    held-out evidence.
    """

    @property
    def adapter_type(self) -> AdapterType:
        """The declarative family this adapter belongs to."""
        ...

    @property
    def src_dim(self) -> int:
        """Declared source representation width."""
        ...

    @property
    def dst_dim(self) -> int:
        """Declared destination representation width."""
        ...

    @property
    def parameter_count(self) -> int:
        """Number of scalar parameters carried by the adapter."""
        ...

    def fit(self, X: FloatArray, Y: FloatArray) -> AdapterFitReport:  # noqa: N803
        """Fit the adapter on ``X -> Y`` and return held-out evaluation evidence."""
        ...

    def transform(self, X: FloatArray) -> FloatArray:  # noqa: N803
        """Project a batch of source vectors into the destination width."""
        ...

    def to_arrays(self) -> dict[str, FloatArray]:
        """Return the adapter parameters as named ``float32`` arrays."""
        ...

    @classmethod
    def from_arrays(
        cls,
        arrays: Mapping[str, FloatArray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> RepresentationAdapter:
        """Reconstruct an adapter from validated arrays and declared dimensions."""
        ...


@runtime_checkable
class AdapterFactory(Protocol):
    """Constructs an adapter from already-validated arrays.

    The factory is chosen by type from an explicit registry. It receives arrays whose dtype,
    shape product and dimensions have already been checked by the store, and remains responsible
    for its own exact per-entry layout validation.
    """

    def __call__(
        self,
        arrays: Mapping[str, FloatArray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> RepresentationAdapter:
        """Build an adapter instance from ``arrays``."""
        ...


class AdapterRegistry:
    """Immutable mapping from :class:`AdapterType` to an explicit factory.

    There is deliberately no module-level mutable registry and no import driven by an artifact
    value: a caller builds a registry from the factories it has imported (``affine``,
    ``orthogonal``, ...) and passes it to the store. :meth:`register` returns a new registry, so a
    shared instance can never be mutated behind another caller's back.

    Args:
        factories: Optional initial mapping. Keys may be :class:`AdapterType` members or their
            lowercase string values; unknown types are rejected.
    """

    __slots__ = ("_factories",)

    def __init__(
        self,
        factories: Mapping[AdapterType | str, AdapterFactory] | None = None,
    ) -> None:
        resolved: dict[AdapterType, AdapterFactory] = {}
        for key, factory in ({} if factories is None else factories).items():
            adapter_type = require_adapter_type(key)
            if adapter_type in resolved:
                raise ValidationFailure(
                    "adapter registry contains a duplicate adapter type",
                    {"adapter_type": adapter_type.value},
                )
            if not callable(factory):
                raise ValidationFailure(
                    "an adapter factory must be callable",
                    {
                        "adapter_type": adapter_type.value,
                        "factory_type": type(factory).__name__,
                    },
                )
            resolved[adapter_type] = factory
        self._factories: Mapping[AdapterType, AdapterFactory] = MappingProxyType(resolved)

    @property
    def types(self) -> frozenset[AdapterType]:
        """The adapter types this registry can construct."""
        return frozenset(self._factories)

    def register(
        self,
        adapter_type: AdapterType | str,
        factory: AdapterFactory,
    ) -> AdapterRegistry:
        """Return a new registry with ``adapter_type`` bound to ``factory``.

        Raises:
            ValidationFailure: When the type is unknown, the factory is not callable, or the type
                is already registered. Replacing a factory requires an explicit new registry built
                from the complete mapping, so a silent override is impossible.
        """
        key = require_adapter_type(adapter_type)
        if key in self._factories:
            raise ValidationFailure(
                "adapter type is already registered",
                {"adapter_type": key.value},
            )
        if not callable(factory):
            raise ValidationFailure(
                "an adapter factory must be callable",
                {"adapter_type": key.value, "factory_type": type(factory).__name__},
            )
        updated: dict[AdapterType | str, AdapterFactory] = dict(self._factories.items())
        updated[key] = factory
        return type(self)(updated)

    def resolve(self, adapter_type: AdapterType | str) -> AdapterFactory:
        """Return the factory registered for ``adapter_type``.

        Raises:
            ValidationFailure: When the type is unknown or has no registered factory. Loading an
                adapter whose type is not implemented is a validation failure, never a fallback to
                a generic identity mapping.
        """
        key = require_adapter_type(adapter_type)
        factory = self._factories.get(key)
        if factory is None:
            raise ValidationFailure(
                "adapter type has no registered factory",
                {
                    "adapter_type": key.value,
                    "registered": sorted(item.value for item in self._factories),
                },
            )
        return factory

    def __contains__(self, adapter_type: object) -> bool:
        try:
            key = require_adapter_type(adapter_type)
        except ValidationFailure:
            return False
        return key in self._factories

    def __len__(self) -> int:
        return len(self._factories)


def _finite_float(value: object, *, field: str) -> float:
    """Return ``value`` as a finite float, rejecting booleans and non-numeric input."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            f"{field} must be a finite number",
            {"field": field, "value_type": type(value).__name__},
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValidationFailure(
            f"{field} must be finite",
            {"field": field},
        )
    return numeric


def _non_negative_int(value: object, *, field: str) -> int:
    """Return ``value`` as a non-negative int, rejecting booleans and floats."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    if value < 0:
        raise ValidationFailure(
            f"{field} must be non-negative",
            {"field": field, "value": value},
        )
    return value
