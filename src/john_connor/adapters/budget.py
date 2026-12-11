"""Adapter parameter-budget arithmetic and pre-construction enforcement (REQ-21, AC-18).

Every adapter family in :mod:`john_connor.adapters` is bounded by one hard number:
:data:`MAX_ADAPTER_PARAMETERS` (200,000). The budget is *declarative*: it is computed from the
declared widths and the family's layout formula **before** a parameter array is allocated or a
training epoch runs. A family that cannot fit is refused with :class:`AdapterBudgetError`, whose
message and details name the computed parameter count, so the refusal is auditable rather than a
bare ``MemoryError``.

The formulas implemented here are the exact sizes of the tensors the store will serialise:

======================  =================================================================
Family                  Parameter count
======================  =================================================================
``identity``            ``0``
``affine``              ``src_dim * dst_dim + dst_dim``
``orthogonal``          ``dim * dim + (dim if translation else 0)``
``cca_projection``      ``k * (src_dim + 2*dst_dim) + src_dim + dst_dim``
``mlp_shallow``         ``h * (src_dim + dst_dim + 1) + dst_dim``
======================  =================================================================

The count is the sum of every stored scalar, which is also what
:mod:`john_connor.adapters.store` recomputes from the serialised arrays; keeping the two in exact
agreement is what stops a fitted adapter from failing at persistence time.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from john_connor.adapters.entity import (
    MAX_ADAPTER_PARAMETERS,
    AdapterType,
    require_adapter_type,
)
from john_connor.core.errors import ResourceLimitError, ValidationFailure

__all__ = [
    "ADAPTER_BUDGET_REASON",
    "MAX_ADAPTER_PARAMETERS",
    "AdapterBudgetError",
    "BudgetReport",
    "budget_report",
    "count_parameters",
    "enforce_budget",
    "max_hidden_dim",
    "max_projection_dim",
    "mlp_parameter_count",
    "orthogonal_parameter_count",
    "projection_parameter_count",
]

#: Stable reason code attached to every budget refusal.
ADAPTER_BUDGET_REASON: Final[str] = "ADAPTER_BUDGET_EXCEEDED"

#: Upper bound on the hidden width a default MLP will resolve to. The budget remains the hard cap;
#: this is a modelling default that keeps CPU fitting inside the performance envelope.
DEFAULT_MAX_HIDDEN_DIM: Final[int] = 64

#: Upper bound on the default CCA projection width. The budget remains the hard cap.
DEFAULT_MAX_PROJECTION_DIM: Final[int] = 64


class AdapterBudgetError(ResourceLimitError):
    """A fitted adapter family would exceed the hard parameter budget.

    This is a :class:`~john_connor.core.errors.ResourceLimitError` (HTTP 413) with a
    domain-specific stable code. It is raised before allocation/training, and its details always
    carry ``parameter_count`` and ``limit``.
    """

    code = "jc.adapters.budget_exceeded"
    title = "Adapter Parameter Budget Exceeded"


@dataclass(frozen=True, slots=True)
class BudgetReport:
    """Auditable view of one adapter's declared parameter footprint.

    Attributes:
        adapter_type: The family the count belongs to.
        src_dim: Declared source representation width.
        dst_dim: Declared destination width (for ``cca_projection``: the destination *model*
            width, not the reduced projection width).
        parameter_count: Exact number of stored scalars.
        limit: Hard budget applied to the comparison.
        remaining: ``limit - parameter_count`` (negative when over budget).
        within_budget: ``0 <= parameter_count <= limit``.
        utilization: ``parameter_count / limit``; can exceed ``1.0`` in a refusal report.
        hidden_dim: Learned intermediate width for ``mlp_shallow`` (hidden units) or
            ``cca_projection`` (canonical components); ``None`` for closed-form linear families.
    """

    adapter_type: AdapterType
    src_dim: int
    dst_dim: int
    parameter_count: int
    limit: int
    remaining: int
    within_budget: bool
    utilization: float
    hidden_dim: int | None = None

    def __post_init__(self) -> None:
        adapter_type = require_adapter_type(self.adapter_type)
        src_dim = _require_dim(self.src_dim, field="src_dim")
        dst_dim = _require_dim(self.dst_dim, field="dst_dim")
        parameter_count = _require_count(self.parameter_count, field="parameter_count")
        limit = _require_positive_int(self.limit, field="limit")
        remaining = _require_int(self.remaining, field="remaining")
        within_budget = _require_bool(self.within_budget, field="within_budget")
        utilization = _require_finite_non_negative(self.utilization, field="utilization")
        if remaining != limit - parameter_count:
            raise ValidationFailure(
                "remaining must equal limit - parameter_count",
                {"field": "remaining", "remaining": remaining, "limit": limit},
            )
        if within_budget is not (0 <= parameter_count <= limit):
            raise ValidationFailure(
                "within_budget disagrees with the parameter count",
                {"field": "within_budget", "parameter_count": parameter_count, "limit": limit},
            )
        hidden_dim = self.hidden_dim
        if hidden_dim is not None:
            hidden_dim = _require_positive_int(hidden_dim, field="hidden_dim")
        object.__setattr__(self, "adapter_type", adapter_type)
        object.__setattr__(self, "src_dim", src_dim)
        object.__setattr__(self, "dst_dim", dst_dim)
        object.__setattr__(self, "parameter_count", parameter_count)
        object.__setattr__(self, "limit", limit)
        object.__setattr__(self, "remaining", remaining)
        object.__setattr__(self, "within_budget", within_budget)
        object.__setattr__(self, "utilization", utilization)
        object.__setattr__(self, "hidden_dim", hidden_dim)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable summary for API reasons and run manifests."""
        return {
            "adapter_type": self.adapter_type.value,
            "src_dim": self.src_dim,
            "dst_dim": self.dst_dim,
            "parameter_count": self.parameter_count,
            "limit": self.limit,
            "remaining": self.remaining,
            "within_budget": self.within_budget,
            "utilization": self.utilization,
            "hidden_dim": self.hidden_dim,
        }


def count_parameters(shapes: Iterable[Sequence[int]]) -> int:
    """Return the total element count of the declared tensor shapes.

    Args:
        shapes: Iterable of integer dimension sequences. An empty iterable counts as zero.

    Returns:
        The sum of ``prod(shape)`` over every shape.

    Raises:
        ValidationFailure: A shape is not a sequence of non-negative integers, or a dimension is a
            boolean/float. The function never allocates and never saturates, so a hostile shape
            cannot wrap around an integer bound.
    """
    total = 0
    for index, shape in enumerate(shapes):
        if isinstance(shape, (str, bytes)):
            raise ValidationFailure(
                "a parameter shape must be a sequence of integers",
                {"field": f"shapes[{index}]", "value_type": type(shape).__name__},
            )
        try:
            dimensions = tuple(shape)
        except TypeError as exc:
            raise ValidationFailure(
                "a parameter shape must be a sequence of integers",
                {"field": f"shapes[{index}]", "value_type": type(shape).__name__},
            ) from exc
        product = 1
        for dimension in dimensions:
            product *= _require_dim(dimension, field=f"shapes[{index}]")
        total += product
    return _require_count(total, field="parameter_count")


def enforce_budget(
    parameter_count: int,
    *,
    limit: int = MAX_ADAPTER_PARAMETERS,
) -> int:
    """Validate that ``parameter_count`` fits the adapter budget and return it unchanged.

    The check is pure arithmetic and runs before any array is allocated. It is the single
    enforcement point every adapter constructor calls first (AC-18).

    Args:
        parameter_count: Number of stored scalars the adapter would carry.
        limit: Hard budget; defaults to :data:`MAX_ADAPTER_PARAMETERS`.

    Returns:
        ``parameter_count`` as a validated non-negative integer.

    Raises:
        ValidationFailure: A count is a boolean/float/negative, or the limit is not positive.
        AdapterBudgetError: ``parameter_count > limit``. Details carry the computed count, the
            limit and the excess, and the message names the count explicitly.
    """
    resolved_count = _require_count(parameter_count, field="parameter_count")
    resolved_limit = _require_positive_int(limit, field="limit")
    if resolved_count > resolved_limit:
        raise AdapterBudgetError(
            f"adapter requires {resolved_count:,} parameters, above the "
            f"{resolved_limit:,}-parameter budget",
            {
                "reason": ADAPTER_BUDGET_REASON,
                "parameter_count": resolved_count,
                "limit": resolved_limit,
                "excess": resolved_count - resolved_limit,
            },
        )
    return resolved_count


def budget_report(
    adapter_type: AdapterType | str,
    *,
    src_dim: int,
    dst_dim: int,
    parameter_count: int,
    hidden_dim: int | None = None,
    limit: int = MAX_ADAPTER_PARAMETERS,
) -> BudgetReport:
    """Build a validated :class:`BudgetReport` without refusing an over-budget count.

    Refusal is :func:`enforce_budget`'s job; a report is evidence and must be able to describe a
    rejected configuration (for example in an API conflict document or a run manifest).

    Args:
        adapter_type: Declared family.
        src_dim: Declared source width.
        dst_dim: Declared destination width.
        parameter_count: Exact stored scalar count.
        hidden_dim: MLP hidden width or CCA component count when applicable.
        limit: Hard budget used for the comparison.

    Returns:
        A frozen report whose fields are internally consistent.

    Raises:
        ValidationFailure: An input is malformed or the derived fields are inconsistent.
    """
    resolved_type = require_adapter_type(adapter_type)
    resolved_src = _require_positive_int(src_dim, field="src_dim")
    resolved_dst = _require_positive_int(dst_dim, field="dst_dim")
    resolved_count = _require_count(parameter_count, field="parameter_count")
    resolved_limit = _require_positive_int(limit, field="limit")
    return BudgetReport(
        adapter_type=resolved_type,
        src_dim=resolved_src,
        dst_dim=resolved_dst,
        parameter_count=resolved_count,
        limit=resolved_limit,
        remaining=resolved_limit - resolved_count,
        within_budget=0 <= resolved_count <= resolved_limit,
        utilization=resolved_count / resolved_limit,
        hidden_dim=hidden_dim,
    )


def mlp_parameter_count(src_dim: int, dst_dim: int, hidden_dim: int) -> int:
    """Return ``(src*h + h) + (h*dst + dst)`` for a one-hidden-layer tanh MLP.

    Raises:
        ValidationFailure: A width is not a positive integer.
    """
    src = _require_positive_int(src_dim, field="src_dim")
    dst = _require_positive_int(dst_dim, field="dst_dim")
    hidden = _require_positive_int(hidden_dim, field="hidden_dim")
    return hidden * (src + dst + 1) + dst


def projection_parameter_count(src_dim: int, dst_dim: int, components: int) -> int:
    """Return the stored scalar count of a CCA projection adapter.

    The layout is ``x_weights (src,k)``, ``y_weights (dst,k)``, ``x_mean (src,)``,
    ``y_mean (dst,)`` and the canonical-to-destination regression ``reconstruction_weights
    (k,dst)``. Every tensor is counted because every tensor is needed: the canonical directions
    define the shared subspace, and the regression makes :meth:`reconstruct` a least-squares map
    back to destination width instead of a rescaled basis.

    Raises:
        ValidationFailure: A width is not a positive integer.
    """
    src = _require_positive_int(src_dim, field="src_dim")
    dst = _require_positive_int(dst_dim, field="dst_dim")
    k = _require_positive_int(components, field="components")
    return k * (src + dst) + src + dst + k * dst


def orthogonal_parameter_count(dim: int, *, with_translation: bool) -> int:
    """Return ``dim*dim`` plus ``dim`` when an intercept is stored.

    Raises:
        ValidationFailure: ``dim`` is not a positive integer or the flag is not a boolean.
    """
    resolved_dim = _require_positive_int(dim, field="dim")
    translation = _require_bool(with_translation, field="with_translation")
    return resolved_dim * resolved_dim + (resolved_dim if translation else 0)


def max_hidden_dim(
    src_dim: int,
    dst_dim: int,
    *,
    limit: int = MAX_ADAPTER_PARAMETERS,
) -> int:
    """Return the largest MLP hidden width whose parameters fit ``limit``.

    Raises:
        AdapterBudgetError: Even one hidden unit exceeds the budget.
    """
    src = _require_positive_int(src_dim, field="src_dim")
    dst = _require_positive_int(dst_dim, field="dst_dim")
    resolved_limit = _require_positive_int(limit, field="limit")
    width = (resolved_limit - dst) // (src + dst + 1)
    if width < 1:
        raise AdapterBudgetError(
            f"no hidden width fits the {resolved_limit:,}-parameter budget for "
            f"{src}->{dst}; the smallest layout needs {mlp_parameter_count(src, dst, 1):,}",
            {
                "reason": ADAPTER_BUDGET_REASON,
                "adapter_type": AdapterType.MLP_SHALLOW.value,
                "parameter_count": mlp_parameter_count(src, dst, 1),
                "limit": resolved_limit,
            },
        )
    return width


def max_projection_dim(
    src_dim: int,
    dst_dim: int,
    *,
    limit: int = MAX_ADAPTER_PARAMETERS,
) -> int:
    """Return the largest CCA component count whose stored arrays fit ``limit``.

    The solved inequality is ``k * (src + 2*dst) + src + dst <= limit``.


    Raises:
        AdapterBudgetError: Even one component exceeds the budget.
    """
    src = _require_positive_int(src_dim, field="src_dim")
    dst = _require_positive_int(dst_dim, field="dst_dim")
    resolved_limit = _require_positive_int(limit, field="limit")
    width = (resolved_limit - src - dst) // (src + 2 * dst)
    if width < 1:
        raise AdapterBudgetError(
            f"no projection width fits the {resolved_limit:,}-parameter budget for "
            f"{src}->{dst}; one canonical pair needs "
            f"{projection_parameter_count(src, dst, 1):,}",
            {
                "reason": ADAPTER_BUDGET_REASON,
                "adapter_type": AdapterType.CCA_PROJECTION.value,
                "parameter_count": projection_parameter_count(src, dst, 1),
                "limit": resolved_limit,
            },
        )
    return width


def _require_int(value: object, *, field: str) -> int:
    """Return ``value`` as an integer, rejecting booleans, floats and strings."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    return value


def _require_dim(value: object, *, field: str) -> int:
    """Return ``value`` as a non-negative integer dimension."""
    resolved = _require_int(value, field=field)
    if resolved < 0:
        raise ValidationFailure(
            f"{field} must be non-negative",
            {"field": field, "value": resolved},
        )
    return resolved


def _require_count(value: object, *, field: str) -> int:
    """Alias of :func:`_require_dim` with a clearer name for parameter counts."""
    return _require_dim(value, field=field)


def _require_positive_int(value: object, *, field: str) -> int:
    """Return ``value`` as a strictly positive integer."""
    resolved = _require_int(value, field=field)
    if resolved < 1:
        raise ValidationFailure(
            f"{field} must be a positive integer",
            {"field": field, "value": resolved},
        )
    return resolved


def _require_bool(value: object, *, field: str) -> bool:
    """Return ``value`` unchanged when it is a real boolean."""
    if not isinstance(value, bool):
        raise ValidationFailure(
            f"{field} must be a boolean",
            {"field": field, "value_type": type(value).__name__},
        )
    return value


def _require_finite_non_negative(value: object, *, field: str) -> float:
    """Return ``value`` as a finite, non-negative float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            f"{field} must be a finite number",
            {"field": field, "value_type": type(value).__name__},
        )
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValidationFailure(
            f"{field} must be finite and non-negative",
            {"field": field, "value": resolved},
        )
    return resolved
