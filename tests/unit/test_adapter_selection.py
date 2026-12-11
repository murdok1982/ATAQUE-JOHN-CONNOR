"""Adapter selection and the ``NO_GAIN`` activation gate (REQ-23).

The tests pin the refusal semantics rather than a leaderboard:

- a genuinely useful adapter wins over identity and is activatable;
- pure noise yields ``NO_GAIN`` and :func:`assert_activatable` raises;
- a perfect score that is *equal* to the identity baseline is still ``NO_GAIN`` - the rule is a
  strict improvement, not a score threshold;
- stale evidence is reported but never selected, even when its score is the highest;
- raising the tolerance blocks a marginal gain that would pass at the default ``0.0``;
- a report that does not describe its adapter is rejected at construction.
"""

from __future__ import annotations

import numpy as np
import pytest

from john_connor.adapters.affine import AffineAdapter
from john_connor.adapters.identity import IdentityAdapter
from john_connor.core.errors import CompatibilityError, ValidationFailure
from john_connor.latent_mapping import (
    NO_GAIN,
    REASON_ALL_STALE,
    REASON_BEST,
    REASON_NO_CANDIDATES,
    EvaluationReport,
    SelectionCandidate,
    adapter_prediction,
    assert_activatable,
    baseline_delta,
    cosine_alignment,
    evaluate_adapter,
    fit_adapter,
    held_out_split,
    r2,
    reconstruction_mse,
    select_adapter,
)

pytestmark = pytest.mark.unit

SEED = 20261211


def _linear_candidates() -> list[SelectionCandidate]:
    """Return identity and affine candidates fitted on the same square linear problem."""
    rng = np.random.default_rng(SEED)
    source = rng.standard_normal((240, 5))
    mixing = np.linalg.qr(rng.standard_normal((5, 5)))[0] * 1.5
    target = source @ mixing + 0.02 * rng.standard_normal((240, 5))
    identity_adapter, identity_report = fit_adapter(
        "identity",
        source,
        target,
        seed=SEED,
    )
    affine_adapter, affine_report = fit_adapter("affine", source, target, seed=SEED)
    return [
        SelectionCandidate(adapter=identity_adapter, report=identity_report, label="identity"),
        SelectionCandidate(adapter=affine_adapter, report=affine_report, label="affine"),
    ]


def test_useful_adapter_is_selected_over_identity() -> None:
    """The affine candidate wins, beats B4 and passes the activation gate."""
    result = select_adapter(_linear_candidates())

    assert result.best is not None
    assert result.best.label == "affine"
    assert isinstance(result.best.adapter, AffineAdapter)
    assert result.no_gain is False
    assert result.reason == REASON_BEST
    assert result.activatable is True
    assert result.best.report.baseline_delta > 0.0
    assert result.baseline_identity_r2 is not None
    assert [candidate.label for candidate in result.ranked] == ["affine", "identity"]
    assert assert_activatable(result) is result.best


def test_pure_noise_produces_no_gain_and_blocks_activation() -> None:
    """Independent source and target cannot beat identity; activation is refused."""
    rng = np.random.default_rng(SEED + 1)
    # A deliberately over-parameterised null: 12 features, 24 held-out rows. A noise-fitted affine
    # map cannot generalise and its held-out R^2 stays below the zero-information floor.
    source = rng.standard_normal((120, 12))
    target = rng.standard_normal((120, 12))
    candidates = [
        SelectionCandidate(
            adapter=adapter,
            report=report,
            label=label,
        )
        for label, (adapter, report) in (
            ("identity", fit_adapter("identity", source, target, seed=SEED)),
            ("affine", fit_adapter("affine", source, target, seed=SEED)),
        )
    ]
    result = select_adapter(candidates)

    assert result.best is not None
    assert result.no_gain is True
    assert result.reason == NO_GAIN
    assert result.activatable is False
    assert result.best.report.r2_test <= result.reference_r2
    with pytest.raises(ValidationFailure) as blocked:
        assert_activatable(result)
    assert blocked.value.details["reason"] == NO_GAIN


def test_a_perfect_score_equal_to_identity_is_still_no_gain() -> None:
    """A score of 1.0 is not a gain if the identity baseline is also 1.0."""
    rng = np.random.default_rng(SEED + 2)
    matrix = rng.standard_normal((120, 3))
    adapter, report = fit_adapter("identity", matrix, matrix, seed=SEED)
    candidate = SelectionCandidate(adapter=adapter, report=report, label="identity")
    result = select_adapter([candidate])

    assert report.r2_test == pytest.approx(1.0)
    assert report.baseline_delta == pytest.approx(0.0)
    assert result.no_gain is True
    assert result.reason == NO_GAIN
    with pytest.raises(ValidationFailure) as blocked:
        assert_activatable(result)
    assert blocked.value.details["reason"] == NO_GAIN


def test_tolerance_can_reject_a_marginal_gain() -> None:
    """``tolerance`` is an additive margin over B4; a large margin refuses the same evidence."""
    candidates = _linear_candidates()
    winning = [candidate for candidate in candidates if candidate.label == "affine"]

    accepted = select_adapter(winning)
    assert accepted.no_gain is False
    assert accepted.tolerance == 0.0

    blocked = select_adapter(winning, tolerance=2.0)
    assert blocked.no_gain is True
    assert blocked.reason == NO_GAIN
    assert blocked.tolerance == 2.0
    with pytest.raises(ValidationFailure):
        assert_activatable(blocked)

    with pytest.raises(ValidationFailure):
        select_adapter(winning, tolerance=-0.1)


def test_stale_candidate_is_reported_but_never_selected() -> None:
    """Stale evidence is excluded from selection and cannot be activated."""
    identity_candidate, affine_candidate = _linear_candidates()
    stale_affine = SelectionCandidate(
        adapter=affine_candidate.adapter,
        report=affine_candidate.report,
        label="affine-stale",
        stale=True,
    )
    result = select_adapter([stale_affine, identity_candidate])

    assert result.best is not None
    assert result.best.label == "identity"
    assert result.no_gain is True
    assert result.reason == NO_GAIN
    assert [candidate.label for candidate in result.ranked] == ["identity", "affine-stale"]

    only_stale = select_adapter([stale_affine])
    assert only_stale.best is None
    assert only_stale.no_gain is True
    assert only_stale.reason == REASON_ALL_STALE
    with pytest.raises(ValidationFailure) as blocked:
        assert_activatable(only_stale)
    assert blocked.value.details["reason"] == REASON_ALL_STALE


def test_empty_candidate_list_is_an_explicit_no_candidate_result() -> None:
    """No candidates is a verdict, not an exception or a default identity activation."""
    result = select_adapter([])
    assert result.best is None
    assert result.no_gain is True
    assert result.reason == REASON_NO_CANDIDATES
    assert result.activatable is False
    with pytest.raises(ValidationFailure) as blocked:
        assert_activatable(result)
    assert blocked.value.details["reason"] == REASON_NO_CANDIDATES


def test_candidate_rejects_a_report_from_another_adapter() -> None:
    """Evidence is bound to the adapter it describes (family, width, parameter count)."""
    identity_candidate, affine_candidate = _linear_candidates()
    with pytest.raises(ValidationFailure):
        SelectionCandidate(
            adapter=affine_candidate.adapter,
            report=identity_candidate.report,
            label="mismatched",
        )
    with pytest.raises(ValidationFailure):
        SelectionCandidate(
            adapter=affine_candidate.adapter,
            report=affine_candidate.report,
            label="   ",
            stale="yes",  # type: ignore[arg-type]
        )


def test_identity_adapter_is_never_activatable_even_when_ranked_first() -> None:
    """The gate is independent of ranking: an identity winner is still refused."""
    rng = np.random.default_rng(SEED + 3)
    matrix = rng.standard_normal((60, 4))
    adapter, report = fit_adapter("identity", matrix, matrix, seed=SEED)
    assert isinstance(adapter, IdentityAdapter)
    result = select_adapter([SelectionCandidate(adapter=adapter, report=report)])
    assert result.reason == NO_GAIN
    assert result.activatable is False


def test_evaluation_reports_held_out_metrics_against_identity() -> None:
    """Every metric is computed on data outside the fit and anchored to B4."""
    rng = np.random.default_rng(SEED + 4)
    source = rng.standard_normal((180, 5))
    mixing = rng.standard_normal((5, 5))
    target = source @ mixing + 0.02 * rng.standard_normal((180, 5))
    adapter, _ = fit_adapter("affine", source, target, seed=SEED)
    train_index, test_index = held_out_split(180, 0.2, SEED)
    assert train_index.size + test_index.size == 180

    held_out_source = source[test_index]
    held_out_target = target[test_index]
    evaluation = evaluate_adapter(adapter, held_out_source, held_out_target)

    assert isinstance(evaluation, EvaluationReport)
    assert evaluation.n_samples == test_index.size
    assert evaluation.r2 > 0.95
    assert evaluation.mse >= 0.0
    assert -1.0 <= evaluation.cosine <= 1.0
    assert evaluation.baseline_applicable is True
    assert evaluation.baseline_delta == pytest.approx(
        evaluation.r2 - evaluation.baseline_identity_r2
    )
    assert baseline_delta(adapter, held_out_source, held_out_target) == pytest.approx(
        evaluation.baseline_delta
    )

    prediction = adapter.transform(held_out_source)
    assert r2(prediction, held_out_target) == pytest.approx(evaluation.r2)
    assert reconstruction_mse(prediction, held_out_target) == pytest.approx(evaluation.mse)
    assert cosine_alignment(prediction, held_out_target) == pytest.approx(evaluation.cosine)
    assert evaluation.to_dict()["baseline_applicable"] is True


def test_evaluation_marks_b4_not_applicable_and_rejects_prediction_width() -> None:
    """A cross-width map is scored against the mean predictor; a width clash is an error."""
    rng = np.random.default_rng(SEED + 5)
    source = rng.standard_normal((150, 6))
    mixing = rng.standard_normal((6, 3))
    target = source @ mixing
    adapter, _ = fit_adapter("affine", source, target, seed=SEED)

    evaluation = evaluate_adapter(adapter, source, target)
    assert evaluation.baseline_identity_r2 is None
    assert evaluation.baseline_applicable is False
    assert evaluation.baseline_delta == pytest.approx(evaluation.r2)

    with pytest.raises(CompatibilityError) as mismatch:
        evaluate_adapter(adapter, source, target[:, :2])
    assert mismatch.value.details["reason"] == "DIM_MISMATCH"

    cca_adapter, _ = fit_adapter(
        "cca_projection",
        source,
        target,
        seed=SEED,
    )
    assert adapter_prediction(cca_adapter, source).shape == target.shape
    assert cca_adapter.transform(source).shape[1] == cca_adapter.projection_dim


def test_activation_gate_rejects_a_non_result_value() -> None:
    """The gate validates its input type instead of trusting duck typing."""
    with pytest.raises(ValidationFailure):
        assert_activatable("not-a-selection-result")  # type: ignore[arg-type]
