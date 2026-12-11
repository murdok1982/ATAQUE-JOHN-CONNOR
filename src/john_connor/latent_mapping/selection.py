"""Adapter selection with the mandatory ``NO_GAIN`` gate (REQ-23).

REQ-23 is a refusal rule, not a ranking rule: an adapter is only activatable when its **held-out**
score strictly beats the identity baseline. Selection therefore does two things and never one
without the other:

1. rank the candidates that still carry valid evidence, deterministic on
   ``(-r2_test, parameter_count, adapter_type, label)``;
2. compare the winner with the stronger of B4 and the zero-information baseline on the same split.
   If ``r2_test <= reference + tolerance`` the result is ``NO_GAIN`` and
   :func:`assert_activatable` refuses it, regardless of how good it looked relative to the other
   candidates. Using ``max(identity_r2, 0)`` prevents a *bad* identity map (negative ``R^2`` on
   unrelated data) from making a useless adapter look like a gain; the mean predictor is the
   zero-information floor every adapter's ``R^2`` is already defined against.

``tolerance`` defaults to ``0.0``: a tie with identity is not a gain. A candidate marked
``stale=True`` has invalidated evidence (for example a model fingerprint drift after fitting) and
is never selectable; if every candidate is stale the result is ``ALL_STALE`` rather than a silent
fallback to a stale artifact. When B4 is not applicable (``src_dim != dst_dim``) the reference is
the zero-information mean predictor (``0.0``), which is the baseline ``R^2`` is defined against.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from john_connor.core.errors import ValidationFailure
from john_connor.latent_mapping.fitting import AdapterLike, FittingReport

__all__ = [
    "NO_GAIN",
    "NO_GAIN_TOLERANCE_DEFAULT",
    "REASON_ALL_STALE",
    "REASON_BEST",
    "REASON_NO_CANDIDATES",
    "SelectionCandidate",
    "SelectionResult",
    "assert_activatable",
    "select_adapter",
]

#: Stable verdict strings returned in :attr:`SelectionResult.reason`.
REASON_BEST: str = "BEST_GAIN"
REASON_ALL_STALE: str = "ALL_STALE"
REASON_NO_CANDIDATES: str = "NO_CANDIDATES"

#: The explicit no-gain verdict (REQ-23); an adapter with this verdict cannot be activated.
NO_GAIN: str = "NO_GAIN"

#: A tie with identity is not a gain, so the default tolerance is exactly zero.
NO_GAIN_TOLERANCE_DEFAULT: float = 0.0


@dataclass(frozen=True, slots=True)
class SelectionCandidate:
    """One fitted adapter together with its held-out evidence.

    Args:
        adapter: Fitted adapter value.
        report: The held-out report produced by
            :func:`john_connor.latent_mapping.fitting.fit_adapter` for this adapter.
        label: Human-readable candidate label; defaults to ``type:src->dst``.
        stale: Whether the evidence is no longer valid (fingerprint drift, superseded run). A
            stale candidate is reported but never selected.

    Raises:
        ValidationFailure: The report is not a :class:`FittingReport`, does not describe this
            adapter's family/dimensions/parameter count, or the label/stale flag is invalid.
    """

    adapter: AdapterLike
    report: FittingReport
    label: str = ""
    stale: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.report, FittingReport):
            raise ValidationFailure(
                "selection requires a held-out FittingReport",
                {"field": "report", "value_type": type(self.report).__name__},
            )
        if not isinstance(self.stale, bool):
            raise ValidationFailure(
                "stale must be a boolean",
                {"field": "stale", "value_type": type(self.stale).__name__},
            )
        if not isinstance(self.label, str):
            raise ValidationFailure(
                "label must be a string",
                {"field": "label", "value_type": type(self.label).__name__},
            )
        adapter = self.adapter
        if adapter.adapter_type is not self.report.adapter_type:
            raise ValidationFailure(
                "candidate adapter family does not match its report",
                {
                    "field": "report.adapter_type",
                    "adapter": adapter.adapter_type.value,
                    "report": self.report.adapter_type.value,
                },
            )
        if adapter.parameter_count != self.report.parameter_count:
            raise ValidationFailure(
                "candidate parameter count does not match its report",
                {
                    "field": "report.parameter_count",
                    "adapter": adapter.parameter_count,
                    "report": self.report.parameter_count,
                },
            )
        if adapter.src_dim != self.report.src_dim or adapter.dst_dim != self.report.dst_dim:
            raise ValidationFailure(
                "candidate dimensions do not match its report",
                {
                    "field": "report.src_dim/report.dst_dim",
                    "adapter": [adapter.src_dim, adapter.dst_dim],
                    "report": [self.report.src_dim, self.report.dst_dim],
                },
            )
        resolved_label = self.label.strip()
        if not resolved_label:
            resolved_label = f"{adapter.adapter_type.value}:{adapter.src_dim}->{adapter.dst_dim}"
        object.__setattr__(self, "label", resolved_label)

    @property
    def r2_test(self) -> float:
        """Held-out coefficient of determination."""
        return self.report.r2_test

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable candidate summary."""
        return {
            "label": self.label,
            "adapter_type": self.adapter.adapter_type.value,
            "parameter_count": self.adapter.parameter_count,
            "stale": self.stale,
            "r2_test": self.report.r2_test,
            "baseline_identity_r2": self.report.baseline_identity_r2,
            "baseline_delta": self.report.baseline_delta,
        }


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Outcome of :func:`select_adapter`.

    Attributes:
        best: Highest-ranked non-stale candidate, or ``None`` when no candidate is selectable.
        no_gain: ``True`` when the winner does not beat identity plus tolerance, or when no
            candidate is selectable at all.
        reason: One of ``BEST_GAIN``, ``NO_GAIN``, ``NO_CANDIDATES`` or ``ALL_STALE``.
        baseline_identity_r2: B4 reference of the winner, or ``None`` when not applicable.
        tolerance: Additive margin applied to the baseline comparison.
        ranked: All candidates, fresh first, in deterministic rank order.
    """

    best: SelectionCandidate | None
    no_gain: bool
    reason: str
    baseline_identity_r2: float | None = None
    tolerance: float = NO_GAIN_TOLERANCE_DEFAULT
    ranked: tuple[SelectionCandidate, ...] = ()

    def __post_init__(self) -> None:
        no_gain = _resolve_no_gain(self.no_gain)
        reason = _resolve_reason(self.reason)
        tolerance = _require_tolerance(self.tolerance)
        baseline = _resolve_baseline(self.baseline_identity_r2)
        ranked = _resolve_ranked(self.ranked)
        best = _resolve_best(self.best, ranked)
        _resolve_consistency(no_gain, reason, best)
        object.__setattr__(self, "no_gain", no_gain)
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "tolerance", tolerance)
        object.__setattr__(self, "baseline_identity_r2", baseline)
        object.__setattr__(self, "ranked", ranked)
        object.__setattr__(self, "best", best)

    @property
    def reference_r2(self) -> float:
        """Effective baseline used by the gate: ``max(identity_r2, 0.0)``."""
        baseline = self.baseline_identity_r2
        return 0.0 if baseline is None else max(baseline, 0.0)

    @property
    def activatable(self) -> bool:
        """Whether the winner may be activated (a strict, fresh gain over identity)."""
        return (
            self.best is not None
            and not self.no_gain
            and not self.best.stale
            and self.best.report.baseline_delta > 0.0
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable selection summary."""
        return {
            "best": None if self.best is None else self.best.to_dict(),
            "no_gain": self.no_gain,
            "reason": self.reason,
            "baseline_identity_r2": self.baseline_identity_r2,
            "reference_r2": self.reference_r2,
            "tolerance": self.tolerance,
            "activatable": self.activatable,
            "ranked": [candidate.to_dict() for candidate in self.ranked],
        }


def select_adapter(
    candidates: Iterable[SelectionCandidate],
    *,
    tolerance: float = NO_GAIN_TOLERANCE_DEFAULT,
) -> SelectionResult:
    """Rank candidates and apply the ``NO_GAIN`` gate to the winner.

    Args:
        candidates: Fitted adapters with held-out reports. They must have been evaluated on the same
            split for the comparison to be meaningful; this function cannot verify that from the
            reports alone.
        tolerance: Non-negative additive margin over the identity baseline. The default ``0.0``
            means a tie is ``NO_GAIN``.

    Returns:
        A :class:`SelectionResult`. ``best`` is ``None`` only when there is no fresh candidate.

    Raises:
        ValidationFailure: ``tolerance`` is invalid or an element is not a
            :class:`SelectionCandidate`.
    """
    resolved_tolerance = _require_tolerance(tolerance)
    materialised: list[SelectionCandidate] = []
    for candidate in candidates:
        if not isinstance(candidate, SelectionCandidate):
            raise ValidationFailure(
                "selection requires SelectionCandidate values",
                {"field": "candidates", "value_type": type(candidate).__name__},
            )
        materialised.append(candidate)
    if not materialised:
        return SelectionResult(
            best=None,
            no_gain=True,
            reason=REASON_NO_CANDIDATES,
            baseline_identity_r2=None,
            tolerance=resolved_tolerance,
            ranked=(),
        )
    ranked = tuple(sorted(materialised, key=_rank_key))
    fresh = [candidate for candidate in ranked if not candidate.stale]
    if not fresh:
        return SelectionResult(
            best=None,
            no_gain=True,
            reason=REASON_ALL_STALE,
            baseline_identity_r2=None,
            tolerance=resolved_tolerance,
            ranked=ranked,
        )
    best = fresh[0]
    baseline = best.report.baseline_identity_r2
    reference = 0.0 if baseline is None else max(baseline, 0.0)
    no_gain = best.report.r2_test <= reference + resolved_tolerance
    return SelectionResult(
        best=best,
        no_gain=no_gain,
        reason=NO_GAIN if no_gain else REASON_BEST,
        baseline_identity_r2=baseline,
        tolerance=resolved_tolerance,
        ranked=ranked,
    )


def assert_activatable(result: SelectionResult) -> SelectionCandidate:
    """Return the winner only if it is a fresh, strictly positive gain over identity.

    This is the activation gate REQ-23 requires: it is called by the operator/API path before a
    status transition to ``ACTIVE``, and it refuses every ``NO_GAIN`` outcome instead of logging a
    warning and proceeding.

    Args:
        result: A selection result.

    Returns:
        The activatable candidate.

    Raises:
        ValidationFailure: The result has no selectable candidate, the winner is stale, the
            selection is ``NO_GAIN``, or the recorded baseline delta is not strictly positive.
            The details carry the stable ``reason`` code.
    """
    if not isinstance(result, SelectionResult):
        raise ValidationFailure(
            "activation requires a SelectionResult",
            {"field": "result", "value_type": type(result).__name__},
        )
    if result.best is None:
        raise ValidationFailure(
            "no adapter candidate can be activated",
            {"reason": result.reason, "no_gain": result.no_gain},
        )
    if result.best.stale:
        raise ValidationFailure(
            "stale adapter evidence cannot be activated",
            {"reason": REASON_ALL_STALE, "label": result.best.label},
        )
    if result.no_gain:
        raise ValidationFailure(
            "adapter does not beat identity and cannot be activated",
            {
                "reason": NO_GAIN,
                "label": result.best.label,
                "r2_test": result.best.report.r2_test,
                "baseline_identity_r2": result.baseline_identity_r2,
                "reference_r2": result.reference_r2,
                "tolerance": result.tolerance,
                "baseline_delta": result.best.report.baseline_delta,
            },
        )
    if result.best.report.baseline_delta <= 0.0:
        raise ValidationFailure(
            "adapter baseline_delta is not strictly positive and cannot be activated",
            {
                "reason": NO_GAIN,
                "label": result.best.label,
                "baseline_delta": result.best.report.baseline_delta,
            },
        )
    return result.best


def _resolve_no_gain(value: object) -> bool:
    """Validate the boolean ``no_gain`` flag."""
    if not isinstance(value, bool):
        raise ValidationFailure(
            "no_gain must be a boolean",
            {"field": "no_gain", "value_type": type(value).__name__},
        )
    return value


def _resolve_reason(value: object) -> str:
    """Validate a documented selection verdict."""
    if not isinstance(value, str) or value not in {
        REASON_BEST,
        NO_GAIN,
        REASON_NO_CANDIDATES,
        REASON_ALL_STALE,
    }:
        raise ValidationFailure(
            "reason must be a documented selection verdict",
            {"field": "reason", "reason": value},
        )
    return value


def _resolve_baseline(value: object) -> float | None:
    """Validate the optional identity-baseline score."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            "baseline_identity_r2 must be a finite number or None",
            {"field": "baseline_identity_r2"},
        )
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValidationFailure(
            "baseline_identity_r2 must be finite",
            {"field": "baseline_identity_r2"},
        )
    return resolved


def _resolve_ranked(value: object) -> tuple[SelectionCandidate, ...]:
    """Validate and freeze the ranked candidate sequence."""
    if not isinstance(value, Iterable):
        raise ValidationFailure(
            "ranked must be an iterable of SelectionCandidate values",
            {"field": "ranked", "value_type": type(value).__name__},
        )
    ranked: tuple[SelectionCandidate, ...] = tuple(value)
    for candidate in ranked:
        if not isinstance(candidate, SelectionCandidate):
            raise ValidationFailure(
                "ranked must contain SelectionCandidate values",
                {"field": "ranked", "value_type": type(candidate).__name__},
            )
    return ranked


def _resolve_best(
    value: object,
    ranked: tuple[SelectionCandidate, ...],
) -> SelectionCandidate | None:
    """Validate the optional best candidate and require it to appear in ``ranked``."""
    if value is None:
        return None
    if not isinstance(value, SelectionCandidate):
        raise ValidationFailure(
            "best must be a SelectionCandidate or None",
            {"field": "best", "value_type": type(value).__name__},
        )
    if value not in ranked:
        raise ValidationFailure(
            "best must appear in the ranked candidates",
            {"field": "best", "label": value.label},
        )
    return value


def _resolve_consistency(
    no_gain: bool,
    reason: str,
    best: SelectionCandidate | None,
) -> None:
    """Require the verdict, the flag and the presence of a winner to agree."""
    no_candidate_reason = reason in {REASON_NO_CANDIDATES, REASON_ALL_STALE}
    expected_no_gain = reason == NO_GAIN or no_candidate_reason
    if no_gain is not expected_no_gain:
        raise ValidationFailure(
            "no_gain must agree with the selection reason",
            {"field": "no_gain", "reason": reason, "no_gain": no_gain},
        )
    if best is None and not no_candidate_reason:
        raise ValidationFailure(
            "a selection without a best candidate needs a no-candidate reason",
            {"field": "reason", "reason": reason},
        )
    if best is not None and no_candidate_reason:
        raise ValidationFailure(
            "a no-candidate reason cannot carry a best candidate",
            {"field": "reason", "reason": reason},
        )


def _rank_key(candidate: SelectionCandidate) -> tuple[bool, float, int, str, str]:
    """Deterministic ranking key: fresh first, highest held-out R^2, then fewest parameters."""
    return (
        candidate.stale,
        -candidate.report.r2_test,
        candidate.adapter.parameter_count,
        candidate.adapter.adapter_type.value,
        candidate.label,
    )


def _require_tolerance(value: object) -> float:
    """Return ``value`` as a finite, non-negative tolerance."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationFailure(
            "tolerance must be a finite number",
            {"field": "tolerance", "value_type": type(value).__name__},
        )
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValidationFailure(
            "tolerance must be finite and non-negative",
            {"field": "tolerance", "tolerance": resolved},
        )
    return resolved
