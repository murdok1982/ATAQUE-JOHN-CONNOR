"""Held-out fitting discipline for every adapter family (REQ-21, REQ-23, AC-16).

Fitting is split from evaluation on purpose. :func:`fit_adapter` performs exactly one
deterministic split of the supplied rows, fits the adapter on the training part only, and computes
every reported metric on the untouched test part. There is no second fitting pass on the test rows
and no statistic derived from them participates in the fit.

The report is richer than :class:`~john_connor.adapters.base.AdapterFitReport` because selection
needs both sides of the evidence: ``r2_train`` shows whether the fit captured signal,
``r2_test`` shows whether it generalises, and ``baseline_identity_r2`` records B4 (or its explicit
``NOT_APPLICABLE`` state). :meth:`FittingReport.to_adapter_fit_report` reduces the held-out half to
the persistence schema used by :mod:`john_connor.adapters.store`, so the artifact carries the same
numbers that drove the selection decision.
"""

# ``X``/``Y`` are the operand names fixed by RESEARCH_PROTOCOL.md section 7.
# ruff: noqa: N803

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from john_connor.adapters.affine import AffineAdapter
from john_connor.adapters.base import AdapterFitReport
from john_connor.adapters.cca_projection import CCAProjectionAdapter
from john_connor.adapters.entity import MAX_ADAPTER_PARAMETERS, AdapterType, require_adapter_type
from john_connor.adapters.identity import (
    MIN_FIT_SAMPLES,
    IdentityAdapter,
    as_adapter_matrix,
    identity_baseline_r2,
    mean_cosine_alignment,
    mean_squared_error,
    r2_score,
    require_positive_dim,
    require_seed,
)
from john_connor.adapters.mlp_shallow import MLPShallowAdapter
from john_connor.adapters.orthogonal import OrthogonalAdapter
from john_connor.core.errors import ValidationFailure
from john_connor.latent_mapping.evaluation import adapter_prediction

__all__ = [
    "DEFAULT_TEST_FRACTION",
    "AdapterLike",
    "FittingReport",
    "fit_adapter",
    "held_out_split",
]

#: Default fraction of rows reserved for the held-out split.
DEFAULT_TEST_FRACTION: float = 0.2

#: Every concrete adapter family this runtime can fit. The alias is closed on purpose: adding a
#: sixth family requires extending :func:`_build_adapter` as well, which keeps fitting and
#: selection in sync.
type AdapterLike = (
    AffineAdapter | CCAProjectionAdapter | IdentityAdapter | MLPShallowAdapter | OrthogonalAdapter
)


@dataclass(frozen=True, slots=True)
class FittingReport:
    """Held-out evidence for one fitted adapter.

    Attributes:
        adapter_type: Family that was fitted.
        src_dim: Source width declared by the data.
        dst_dim: Destination width declared by the data (for ``cca_projection`` the destination
            *model* width, not the reduced canonical width).
        parameter_count: Exact stored scalar count of the fitted adapter.
        n_train: Rows the adapter was fitted on; at least one.
        n_test: Rows used for held-out evaluation; at least one.
        seed: Split/initialisation seed.
        r2_train: In-sample coefficient of determination.
        r2_test: Held-out coefficient of determination.
        mse_test: Held-out mean squared error.
        cosine_test: Held-out mean row cosine alignment.
        baseline_identity_r2: B4 ``R^2`` or ``None`` when ``src_dim != dst_dim``.
        baseline_delta: ``r2_test - baseline`` when B4 applies, else ``r2_test`` against the
            zero-information baseline ``0.0``.
    """

    adapter_type: AdapterType
    src_dim: int
    dst_dim: int
    parameter_count: int
    n_train: int
    n_test: int
    seed: int
    r2_train: float
    r2_test: float
    mse_test: float
    cosine_test: float
    baseline_identity_r2: float | None
    baseline_delta: float

    def __post_init__(self) -> None:
        adapter_type = require_adapter_type(self.adapter_type)
        src_dim = require_positive_dim(self.src_dim, field="src_dim")
        dst_dim = require_positive_dim(self.dst_dim, field="dst_dim")
        parameter_count = _require_count(self.parameter_count)
        if parameter_count > MAX_ADAPTER_PARAMETERS:
            raise ValidationFailure(
                "parameter_count exceeds the adapter budget",
                {
                    "field": "parameter_count",
                    "parameter_count": parameter_count,
                    "limit": MAX_ADAPTER_PARAMETERS,
                },
            )
        n_train = require_positive_dim(self.n_train, field="n_train")
        n_test = require_positive_dim(self.n_test, field="n_test")
        seed = require_seed(self.seed)
        r2_train = _finite(self.r2_train, field="r2_train")
        r2_test = _finite(self.r2_test, field="r2_test")
        mse_test = _finite(self.mse_test, field="mse_test")
        cosine_test = _finite(self.cosine_test, field="cosine_test")
        if mse_test < 0.0:
            raise ValidationFailure(
                "mse_test must be non-negative",
                {"field": "mse_test", "mse_test": mse_test},
            )
        if not -1.0 <= cosine_test <= 1.0:
            raise ValidationFailure(
                "cosine_test must lie in [-1, 1]",
                {"field": "cosine_test", "cosine_test": cosine_test},
            )
        baseline = self.baseline_identity_r2
        if baseline is not None:
            baseline = _finite(baseline, field="baseline_identity_r2")
        expected_delta = r2_test - (baseline if baseline is not None else 0.0)
        delta = _finite(self.baseline_delta, field="baseline_delta")
        if not math.isclose(delta, expected_delta, rel_tol=0.0, abs_tol=1e-12):
            raise ValidationFailure(
                "baseline_delta must equal r2_test minus the identity baseline",
                {
                    "field": "baseline_delta",
                    "baseline_delta": delta,
                    "expected": expected_delta,
                },
            )
        object.__setattr__(self, "adapter_type", adapter_type)
        object.__setattr__(self, "src_dim", src_dim)
        object.__setattr__(self, "dst_dim", dst_dim)
        object.__setattr__(self, "parameter_count", parameter_count)
        object.__setattr__(self, "n_train", n_train)
        object.__setattr__(self, "n_test", n_test)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "r2_train", r2_train)
        object.__setattr__(self, "r2_test", r2_test)
        object.__setattr__(self, "mse_test", mse_test)
        object.__setattr__(self, "cosine_test", cosine_test)
        object.__setattr__(self, "baseline_identity_r2", baseline)
        object.__setattr__(self, "baseline_delta", delta)

    @property
    def baseline_applicable(self) -> bool:
        """Whether the identity baseline B4 was defined for this pair."""
        return self.baseline_identity_r2 is not None

    @property
    def beats_identity(self) -> bool:
        """Whether the held-out score strictly exceeds the identity baseline plus zero tolerance."""
        return self.baseline_delta > 0.0

    def to_adapter_fit_report(self) -> AdapterFitReport:
        """Reduce the held-out evidence to the persistence schema.

        The persisted ``r2`` is ``r2_test``; ``n_train``/``n_test`` keep the split provenance and
        ``baseline_delta`` keeps the B4 comparison. A caller must never persist this report from a
        training-only evaluation - it is emitted by :func:`fit_adapter` after the test prediction.
        """
        return AdapterFitReport(
            r2=self.r2_test,
            mse=self.mse_test,
            cosine=self.cosine_test,
            n_train=self.n_train,
            n_test=self.n_test,
            seed=self.seed,
            parameter_count=self.parameter_count,
            baseline_delta=self.baseline_delta,
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable evidence summary."""
        return {
            "adapter_type": self.adapter_type.value,
            "src_dim": self.src_dim,
            "dst_dim": self.dst_dim,
            "parameter_count": self.parameter_count,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "seed": self.seed,
            "r2_train": self.r2_train,
            "r2_test": self.r2_test,
            "mse_test": self.mse_test,
            "cosine_test": self.cosine_test,
            "baseline_identity_r2": self.baseline_identity_r2,
            "baseline_delta": self.baseline_delta,
            "baseline_applicable": self.baseline_applicable,
        }


def held_out_split(
    n: int,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = 0,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return deterministic disjoint ``(train_index, test_index)`` arrays over ``range(n)``.

    Args:
        n: Number of rows; at least two.
        test_fraction: Strictly between zero and one.
        seed: Non-negative seed for the permutation.

    Returns:
        Two sorted, disjoint ``int64`` arrays whose union is exactly ``range(n)``. Both parts are
        non-empty: ``n_test = clamp(floor(n * test_fraction), 1, n - 1)``.

    Raises:
        ValidationFailure: ``n`` is below two, the fraction is outside ``(0, 1)``, or the seed is
            invalid.
    """
    rows = require_positive_dim(n, field="n")
    if rows < MIN_FIT_SAMPLES:
        raise ValidationFailure(
            "a held-out split requires at least two rows",
            {"field": "n", "n": rows},
        )
    if isinstance(test_fraction, bool) or not isinstance(test_fraction, (int, float)):
        raise ValidationFailure(
            "test_fraction must be a finite number",
            {"field": "test_fraction", "value_type": type(test_fraction).__name__},
        )
    fraction = float(test_fraction)
    if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValidationFailure(
            "test_fraction must lie strictly between 0 and 1",
            {"field": "test_fraction", "test_fraction": fraction},
        )
    resolved_seed = require_seed(seed)
    test_rows = min(max(1, math.floor(rows * fraction)), rows - 1)
    permutation = np.random.default_rng(resolved_seed).permutation(rows)
    test_index = np.sort(permutation[:test_rows]).astype(np.int64)
    train_index = np.sort(permutation[test_rows:]).astype(np.int64)
    return np.ascontiguousarray(train_index), np.ascontiguousarray(test_index)


def fit_adapter(
    adapter_type: AdapterType | str,
    X: ArrayLike,
    Y: ArrayLike,
    *,
    seed: int = 0,
    test_fraction: float = DEFAULT_TEST_FRACTION,
) -> tuple[AdapterLike, FittingReport]:
    """Fit one adapter family on a train split and report held-out evidence.

    The split is computed from the row count, so the adapter never sees the test rows. For the CCA
    family, quality is measured on the destination-width reconstruction; every other family is
    measured on ``transform``. ``baseline_identity_r2`` is ``None`` when the widths differ (B4
    ``NOT_APPLICABLE``), in which case ``baseline_delta`` is the improvement over the
    zero-information mean predictor.

    Args:
        adapter_type: One of the five families, as an enum member or its lowercase value.
        X: Source matrix of shape ``(n, src_dim)``, at least two rows.
        Y: Destination matrix of shape ``(n, dst_dim)``.
        seed: Split and MLP initialisation seed.
        test_fraction: Held-out fraction in ``(0, 1)``.

    Returns:
        ``(fitted_adapter, report)`` with the test split untouched during fitting.

    Raises:
        ValidationFailure: Malformed operands, invalid split parameters, or an invalid adapter
            family.
        CompatibilityError: A family constraint is violated (identity/orthogonal require square
            dimensions) or a declared width disagrees with the family.
        AdapterBudgetError: The family layout exceeds the 200,000-parameter budget.
        ResourceLimitError: An operand exceeds the adapter element bound.
    """
    resolved_type = require_adapter_type(adapter_type)
    left = as_adapter_matrix(X, name="X", min_rows=2)
    right = as_adapter_matrix(Y, name="Y", min_rows=2)
    if left.shape[0] != right.shape[0]:
        raise ValidationFailure(
            "adapter fitting requires the same number of paired rows",
            {"field": "X/Y", "x_rows": int(left.shape[0]), "y_rows": int(right.shape[0])},
        )
    src_dim = int(left.shape[1])
    dst_dim = int(right.shape[1])
    resolved_seed = require_seed(seed)
    train_index, test_index = held_out_split(
        int(left.shape[0]),
        test_fraction,
        resolved_seed,
    )
    training_x = left[train_index]
    training_y = right[train_index]
    test_x = left[test_index]
    test_y = right[test_index]
    adapter = _build_adapter(resolved_type, src_dim, dst_dim, seed=resolved_seed)
    adapter.fit(training_x, training_y)
    training_prediction = adapter_prediction(adapter, training_x)
    test_prediction = adapter_prediction(adapter, test_x)
    if training_prediction.shape != training_y.shape:
        raise ValidationFailure(
            "adapter training prediction does not match the training target",
            {"field": "training_prediction"},
        )
    if test_prediction.shape != test_y.shape:
        raise ValidationFailure(
            "adapter test prediction does not match the test target",
            {"field": "test_prediction"},
        )
    baseline = identity_baseline_r2(test_x, test_y)
    r2_test = r2_score(test_prediction, test_y)
    return adapter, FittingReport(
        adapter_type=resolved_type,
        src_dim=src_dim,
        dst_dim=dst_dim,
        parameter_count=adapter.parameter_count,
        n_train=int(training_x.shape[0]),
        n_test=int(test_x.shape[0]),
        seed=resolved_seed,
        r2_train=r2_score(training_prediction, training_y),
        r2_test=r2_test,
        mse_test=mean_squared_error(test_prediction, test_y),
        cosine_test=mean_cosine_alignment(test_prediction, test_y),
        baseline_identity_r2=baseline,
        baseline_delta=r2_test - (baseline if baseline is not None else 0.0),
    )


def _build_adapter(
    adapter_type: AdapterType,
    src_dim: int,
    dst_dim: int,
    *,
    seed: int,
) -> AdapterLike:
    """Construct the requested unfitted family.

    Raises:
        ValidationFailure: The family is not implemented (defensive: the enum is closed).
        CompatibilityError: A family constraint is violated.
        AdapterBudgetError: The family layout exceeds the budget.
    """
    if adapter_type is AdapterType.IDENTITY:
        return IdentityAdapter(src_dim=src_dim, dst_dim=dst_dim, seed=seed)
    if adapter_type is AdapterType.AFFINE:
        return AffineAdapter(src_dim=src_dim, dst_dim=dst_dim, seed=seed)
    if adapter_type is AdapterType.ORTHOGONAL:
        return OrthogonalAdapter(src_dim=src_dim, dst_dim=dst_dim, seed=seed)
    if adapter_type is AdapterType.CCA_PROJECTION:
        return CCAProjectionAdapter(src_dim=src_dim, dst_dim=dst_dim, seed=seed)
    if adapter_type is AdapterType.MLP_SHALLOW:
        return MLPShallowAdapter(src_dim=src_dim, dst_dim=dst_dim, seed=seed)
    raise ValidationFailure(
        "adapter type is not implemented by the fitting service",
        {"field": "adapter_type", "adapter_type": adapter_type.value},
    )


def _finite(value: object, *, field: str) -> float:
    """Return ``value`` as a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            f"{field} must be a finite number",
            {"field": field, "value_type": type(value).__name__},
        )
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValidationFailure(f"{field} must be finite", {"field": field})
    return resolved


def _require_count(value: object) -> int:
    """Return ``value`` as a non-negative integer parameter count."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            "parameter_count must be an integer",
            {"field": "parameter_count", "value_type": type(value).__name__},
        )
    if value < 0:
        raise ValidationFailure(
            "parameter_count must be non-negative",
            {"field": "parameter_count", "parameter_count": value},
        )
    return value
