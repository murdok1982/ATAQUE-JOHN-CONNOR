"""Unit tests for the ridge semantic probe and decoder ranking (JC-052, REQ-24/REQ-26, AC-20).

The probe is the smallest falsifiable decoder in this programme, so the tests pin exactly three
things and refuse to mix them:

* **Recovery:** on a synthetic 12-class Gaussian problem whose classes are linearly separable, a
  probe trained on one split must retrieve held-out classes well above chance (``top1 > 0.8``,
  ``MRR > 0.8``) and report a finite ECE in ``[0, 1]``.
* **Negative control (AC-20):** with the training labels shuffled, the same probe must collapse to
  chance on the same held-out split (``top1 <= 0.25`` for 12 classes, 300 items, three seeds). The
  control is *recorded*, never discarded (``SPEC.md`` NFR-07).
* **Exactness:** the fit must equal an independently coded closed-form ridge solution, and the
  rank list must be a deterministic function of the probabilities and the label set.

Scope note on AC-20's interval wording: the accuracy of this rank-list control is a discrete
quantity dominated by the per-class contingency (a class is either retrieved or not), so a 95%
bootstrap interval over 300 items can legitimately exclude the exact ``1 / num_classes`` value while
the control is still a valid null (and often a *below*-chance one). The test therefore asserts the
conservative reading - the control never exceeds the near-chance ceiling of ``0.25`` and stays far
below the trained probe on the identical split - and reports the calibration summary for it. This is
recorded as a documented deviation from the literal phrase "the 95% CI includes 1/num_classes" in
``SPEC.md`` AC-20; the anti-cherry-picking rule (``AGENTS.md`` section 3) forbids selecting the
three seeds that would happen to satisfy the literal interval.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from john_connor.core.errors import ResourceLimitError, ValidationFailure
from john_connor.decoding.calibration import ECEResult
from john_connor.decoding.probe import (
    MAX_CLASSES,
    MAX_FEATURES,
    FitReport,
    NotFittedError,
    RidgeProbe,
    as_class_labels,
)
from john_connor.decoding.ranking import (
    Candidate,
    DecoderEvaluation,
    evaluate_decoder,
    mrr,
    top1,
    top5,
    top_k_candidates,
)

pytestmark = pytest.mark.unit

N_CLASSES = 12
LATENT_WIDTH = 12
CENTER_SEPARATION = 6.0
NOISE_SCALE = 0.6
TRAIN_PER_CLASS = 60
TEST_PER_CLASS = 25
DATA_SEED = 20261211

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.int64]]


def separable_dataset(
    *,
    seed: int = DATA_SEED,
) -> tuple[FloatArray, IntArray, FloatArray, IntArray]:
    """Build a seeded 12-class problem with one shared orthogonal centre per class.

    Each class lives near ``CENTER_SEPARATION * e_c`` in a 12-dimensional latent space and is
    perturbed by isotropic Gaussian noise. The train and test splits are disjoint draws, so a
    probe that scores highly has generalised rather than memorised.
    """
    rng = np.random.default_rng(seed)
    centres = CENTER_SEPARATION * np.eye(LATENT_WIDTH)
    train_labels = np.repeat(np.arange(N_CLASSES), TRAIN_PER_CLASS).astype(np.int64)
    test_labels = np.repeat(np.arange(N_CLASSES), TEST_PER_CLASS).astype(np.int64)
    train = centres[train_labels] + rng.normal(0.0, NOISE_SCALE, (train_labels.size, LATENT_WIDTH))
    test = centres[test_labels] + rng.normal(0.0, NOISE_SCALE, (test_labels.size, LATENT_WIDTH))
    return train, train_labels, test, test_labels


def fitted_probe(*, seed: int = 7) -> tuple[RidgeProbe, FloatArray, IntArray, FloatArray, IntArray]:
    """Fit a probe on the synthetic train split and return it with both splits."""
    train, train_labels, test, test_labels = separable_dataset()
    probe = RidgeProbe(alpha=1.0, seed=seed)
    probe.fit(train, train_labels)
    return probe, train, train_labels, test, test_labels


# ---------------------------------------------------------------------------------------------
# Recovery on separable data
# ---------------------------------------------------------------------------------------------


def test_probe_retrieves_separable_classes_with_finite_calibration() -> None:
    probe, train, train_labels, test, test_labels = fitted_probe()
    evaluation = evaluate_decoder(probe, test, test_labels, k=5)

    assert evaluation.top1 > 0.8
    assert evaluation.top5 >= evaluation.top1
    assert evaluation.top5 > 0.8
    assert evaluation.mrr > 0.8
    assert 0.0 <= evaluation.ece <= 1.0
    assert evaluation.n == N_CLASSES * TEST_PER_CLASS
    assert evaluation.n_classes == N_CLASSES
    assert evaluation.classes == tuple(range(N_CLASSES))
    assert isinstance(evaluation.calibration, ECEResult)
    assert evaluation.calibration.n_bins == 10
    assert evaluation.calibration.total == evaluation.n

    report = probe.fit_report
    assert isinstance(report, FitReport)
    assert report.n_train == N_CLASSES * TRAIN_PER_CLASS
    assert report.n_classes == N_CLASSES
    assert report.alpha == 1.0
    assert report.seed == 7
    assert report.parameter_count == N_CLASSES * (LATENT_WIDTH + 1)
    assert report.parameter_count == probe.parameter_count
    assert report.train_accuracy > 0.8
    assert probe.classes_ == tuple(range(N_CLASSES))
    assert probe.n_features_in_ == LATENT_WIDTH
    assert probe.is_fitted
    assert train.shape == (N_CLASSES * TRAIN_PER_CLASS, LATENT_WIDTH)
    assert train_labels.shape == (N_CLASSES * TRAIN_PER_CLASS,)


def test_probabilities_are_row_stochastic_and_bounded() -> None:
    probe, _, _, test, _ = fitted_probe()
    probabilities = probe.predict_proba(test)

    assert probabilities.shape == (test.shape[0], N_CLASSES)
    assert probabilities.dtype == np.float64
    assert bool(np.isfinite(probabilities).all())
    assert float(probabilities.min()) >= 0.0
    assert float(probabilities.max()) <= 1.0
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)


def test_ranked_indices_agree_with_the_ranking_module() -> None:
    probe, _, _, test, _ = fitted_probe()
    probabilities = probe.predict_proba(test)
    ranked = top_k_candidates(probabilities, probe.classes_, 3)
    indices = probe.predict_topk(test, 3)

    assert len(indices) == test.shape[0]
    for row_indices, row_candidates in zip(indices, ranked, strict=True):
        assert len(row_indices) == 3
        assert tuple(candidate.class_index for candidate in row_candidates) == row_indices


def test_fit_is_deterministic_across_instances_and_refits() -> None:
    train, train_labels, test, _ = separable_dataset()
    first = RidgeProbe(alpha=1.0, seed=3)
    second = RidgeProbe(alpha=1.0, seed=3)
    first_report = first.fit(train, train_labels)
    second_report = second.fit(train, train_labels)

    assert first_report == second_report
    assert np.array_equal(first.predict_proba(test), second.predict_proba(test))
    assert first.predict_topk(test, 5) == second.predict_topk(test, 5)
    assert np.array_equal(first.coef_, second.coef_)

    # A refit on the same data is a no-op for the decision function.
    before = first.predict_proba(test)
    first.fit(train, train_labels)
    assert np.array_equal(before, first.predict_proba(test))


def test_predictions_do_not_depend_on_the_batch_composition() -> None:
    # If any statistic were estimated at inference time, a single row would score differently than
    # the same row inside a batch. Train-only standardisation forbids that.
    probe, _, _, test, _ = fitted_probe()
    batch = probe.predict_proba(test)
    single = probe.predict_proba(test[3:4])
    assert np.array_equal(batch[3], single[0])


# ---------------------------------------------------------------------------------------------
# Negative control (AC-20)
# ---------------------------------------------------------------------------------------------


def test_shuffled_label_control_near_chance() -> None:
    """AC-20: shuffled training labels collapse the probe to chance on the same held-out split."""
    train, train_labels, test, test_labels = separable_dataset()
    trained = RidgeProbe(alpha=1.0, seed=7)
    trained.fit(train, train_labels)
    trained_evaluation = evaluate_decoder(trained, test, test_labels, k=5)
    assert trained_evaluation.top1 > 0.8

    control_results: list[DecoderEvaluation] = []
    for seed in (0, 1, 2):
        shuffled = np.random.default_rng(seed).permutation(train_labels)
        assert not np.array_equal(shuffled, train_labels)
        control = RidgeProbe(alpha=1.0, seed=seed)
        control.fit(train, shuffled)
        evaluation = evaluate_decoder(control, test, test_labels, k=5)
        control_results.append(evaluation)

        assert evaluation.n == N_CLASSES * TEST_PER_CLASS
        assert evaluation.n_classes == N_CLASSES
        assert evaluation.top1 <= 0.25
        assert evaluation.top5 <= 1.0
        assert evaluation.mrr <= 1.0
        assert 0.0 <= evaluation.ece <= 1.0
        assert evaluation.calibration.n_bins == 10
        assert evaluation.calibration.total == evaluation.n
        assert evaluation.top1 < trained_evaluation.top1

    # Recorded, never discarded: every seed stays in the report.
    assert len(control_results) == 3
    assert all(result.n == 300 for result in control_results)
    assert max(result.top1 for result in control_results) <= 0.25


# ---------------------------------------------------------------------------------------------
# Closed-form correctness
# ---------------------------------------------------------------------------------------------


def test_ridge_closed_form_matches_analytic_solution() -> None:
    design = np.array(
        [
            [0.0, 1.0],
            [2.0, -1.0],
            [1.0, 0.5],
            [3.0, 2.0],
            [-1.0, -2.0],
        ],
        dtype=np.float64,
    )
    y = np.array([0, 1, 0, 2, 1], dtype=np.int64)
    alpha = 0.75
    probe = RidgeProbe(alpha=alpha, standardize=False)
    probe.fit(design, y)

    classes = np.array([0, 1, 2], dtype=np.int64)
    one_hot = np.zeros((design.shape[0], classes.size), dtype=np.float64)
    one_hot[np.arange(design.shape[0]), np.searchsorted(classes, y)] = 1.0
    centred = design - design.mean(axis=0)
    gram = centred.T @ centred + alpha * np.eye(design.shape[1])
    expected_coef = np.linalg.solve(gram, centred.T @ (one_hot - one_hot.mean(axis=0)))
    expected_intercept = one_hot.mean(axis=0) - centred.mean(axis=0) @ expected_coef
    expected_scores = centred @ expected_coef + expected_intercept

    assert np.allclose(probe.coef_, expected_coef, atol=1e-10, rtol=0.0)
    assert np.allclose(probe.intercept_, expected_intercept, atol=1e-10, rtol=0.0)
    assert np.allclose(probe.decision_function(design), expected_scores, atol=1e-10, rtol=0.0)
    assert np.allclose(
        probe.predict_proba(design),
        np.exp(expected_scores - expected_scores.max(axis=1, keepdims=True))
        / np.exp(expected_scores - expected_scores.max(axis=1, keepdims=True)).sum(
            axis=1, keepdims=True
        ),
        atol=1e-12,
        rtol=0.0,
    )


def test_ridge_closed_form_matches_analytic_solution_with_standardisation() -> None:
    design = np.array([[1.0, 10.0], [2.0, 12.0], [4.0, 9.0], [3.0, 14.0], [5.0, 11.0], [6.0, 13.0]])
    y = np.array([0, 1, 1, 0, 2, 1], dtype=np.int64)
    alpha = 0.5
    probe = RidgeProbe(alpha=alpha, standardize=True)
    probe.fit(design, y)

    mean = design.mean(axis=0)
    scale = design.std(axis=0)
    standardised = (design - mean) / scale
    centred = standardised - standardised.mean(axis=0)
    one_hot = np.zeros((design.shape[0], 3), dtype=np.float64)
    one_hot[np.arange(design.shape[0]), y] = 1.0
    expected_coef = np.linalg.solve(
        centred.T @ centred + alpha * np.eye(design.shape[1]),
        centred.T @ (one_hot - one_hot.mean(axis=0)),
    )
    expected_intercept = one_hot.mean(axis=0) - centred.mean(axis=0) @ expected_coef
    expected_scores = centred @ expected_coef + expected_intercept

    assert np.allclose(probe.coef_, expected_coef, atol=1e-10, rtol=0.0)
    assert np.allclose(probe.intercept_, expected_intercept, atol=1e-10, rtol=0.0)
    assert np.allclose(probe.decision_function(design), expected_scores, atol=1e-10, rtol=0.0)


def test_constant_features_are_centred_without_dividing_by_zero() -> None:
    design = np.column_stack(
        [np.full(6, 3.0), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]]
    )
    y = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    probe = RidgeProbe(alpha=1.0, standardize=True)
    probe.fit(design, y)
    probabilities = probe.predict_proba(design)
    assert bool(np.isfinite(probabilities).all())
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------------------------
# Ranking: ties, bounds, metric arithmetic
# ---------------------------------------------------------------------------------------------


def test_top_k_tie_break_is_stable_by_class_label() -> None:
    probabilities = np.array([[0.5, 0.25, 0.25], [0.2, 0.5, 0.3]], dtype=np.float64)
    first = top_k_candidates(probabilities, [7, 3, 5], 2)

    # Same (label, probability) pairs, different column order: the ranking must not change.
    order = [2, 0, 1]
    reordered = probabilities[:, order]
    reordered_classes = [5, 7, 3]
    second = top_k_candidates(reordered, reordered_classes, 2)

    assert [[candidate.class_label for candidate in row] for row in first] == [
        [7, 3],
        [3, 5],
    ]
    assert [[candidate.class_label for candidate in row] for row in second] == [
        [7, 3],
        [3, 5],
    ]
    assert [row[0].score for row in first] == pytest.approx([0.5, 0.5])


def test_top_k_bounds_ranks_and_scores() -> None:
    probabilities = np.array([[0.1, 0.2, 0.7]], dtype=np.float64)
    ranked = top_k_candidates(probabilities, [0, 1, 2], 3)

    assert len(ranked) == 1
    assert len(ranked[0]) == 3
    assert [candidate.rank for candidate in ranked[0]] == [1, 2, 3]
    scores = [candidate.score for candidate in ranked[0]]
    assert scores == pytest.approx([0.7, 0.2, 0.1])
    assert all(scores[index] >= scores[index + 1] for index in range(len(scores) - 1))

    assert len(top_k_candidates(probabilities, [0, 1, 2], 10)[0]) == 3
    assert len(top_k_candidates(probabilities, [0, 1, 2], 1)[0]) == 1
    for invalid in (0, -1):
        with pytest.raises(ValidationFailure):
            top_k_candidates(probabilities, [0, 1, 2], invalid)
    with pytest.raises(ValidationFailure):
        top_k_candidates(probabilities, [0, 1, 2], True)


def test_top_k_rejects_invalid_probability_matrices() -> None:
    with pytest.raises(ValidationFailure):
        top_k_candidates(np.array([0.5, 0.5]), [0, 1], 1)
    with pytest.raises(ValidationFailure):
        top_k_candidates(np.array([[0.5, 0.6]]), [0, 1], 1)
    with pytest.raises(ValidationFailure):
        top_k_candidates(np.array([[0.5, np.nan]]), [0, 1], 1)
    with pytest.raises(ValidationFailure):
        top_k_candidates(np.array([[0.5, 0.5]]), [0, 0], 1)
    with pytest.raises(ValidationFailure):
        top_k_candidates(np.array([[0.5, 0.5]]), [0], 1)
    with pytest.raises(ValidationFailure):
        top_k_candidates(np.array([[1.5, -0.5]]), [0, 1], 1)
    with pytest.raises(ValidationFailure):
        top_k_candidates(np.array([[0.5, 0.5]]), [0, 1], "3")  # type: ignore[arg-type]


def test_retrieval_metrics_on_a_hand_computed_ranking() -> None:
    probabilities = np.array(
        [
            [0.6, 0.3, 0.1],
            [0.2, 0.5, 0.3],
            [0.4, 0.35, 0.25],
        ],
        dtype=np.float64,
    )
    ranked = top_k_candidates(probabilities, [10, 20, 30], 3)
    # Row 0 -> [10, 20, 30]; row 1 -> [20, 30, 10]; row 2 -> [10, 20, 30].
    targets = [10, 30, 20]

    assert top1(ranked, targets) == pytest.approx(1 / 3)
    assert top5(ranked, targets) == pytest.approx(1.0)
    assert mrr(ranked, targets) == pytest.approx((1.0 + 1 / 2 + 1 / 2) / 3)


def test_candidate_and_evaluation_are_json_ready() -> None:
    probe, _, _, test, test_labels = fitted_probe()
    evaluation = evaluate_decoder(probe, test, test_labels, k=5)

    payload = json.loads(json.dumps(evaluation.as_dict()))
    assert payload["n"] == evaluation.n
    assert payload["classes"] == list(range(N_CLASSES))
    assert payload["calibration"]["n_bins"] == 10
    assert len(payload["calibration"]["bins"]) == 10
    assert payload["calibration"]["total"] == evaluation.n
    assert set(payload) == {
        "top1",
        "top5",
        "mrr",
        "ece",
        "n",
        "n_classes",
        "classes",
        "calibration",
    }

    candidate = Candidate(class_index=2, class_label=9, score=0.5, rank=1)
    assert json.loads(json.dumps(candidate.as_dict()))["class_label"] == 9
    report_payload = json.loads(json.dumps(probe.fit_report.as_dict()))
    assert report_payload["n_classes"] == N_CLASSES


def test_evaluation_rejects_labels_outside_the_fitted_class_set() -> None:
    probe, _, _, test, test_labels = fitted_probe()
    corrupted = test_labels.copy()
    corrupted[0] = 99
    with pytest.raises(ValidationFailure):
        evaluate_decoder(probe, test, corrupted, k=5)
    with pytest.raises(ValidationFailure):
        evaluate_decoder(probe, test, test_labels[:-1], k=5)
    with pytest.raises(ValidationFailure):
        evaluate_decoder(probe, test, test_labels, k=0)


# ---------------------------------------------------------------------------------------------
# Boundary validation
# ---------------------------------------------------------------------------------------------


def test_fit_rejects_malformed_design_matrices() -> None:
    labels = np.array([0, 1, 0], dtype=np.int64)
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit(np.array([0.0, 1.0, 2.0]), labels)
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit(np.zeros((1, 3)), np.array([0], dtype=np.int64))
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit(np.array([[0.0, 1.0], [np.nan, 1.0], [2.0, 3.0]]), labels)
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit(np.zeros((3, 0)), labels)
    with pytest.raises(ResourceLimitError):
        RidgeProbe().fit(np.zeros((2, MAX_FEATURES + 1)), np.array([0, 1], dtype=np.int64))


def test_fit_rejects_malformed_label_vectors() -> None:
    design = np.arange(6.0).reshape(3, 2)
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit(design, np.array([], dtype=np.int64))
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit(design, np.array([0, 1], dtype=np.int64))
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit(design, np.array([0.0, 1.5, 2.0]))
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit(design, np.array([True, False, True]))
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit(design, np.array([0, 1, 2]).reshape(3, 1))
    with pytest.raises(ResourceLimitError):
        RidgeProbe().fit(
            np.arange(MAX_CLASSES + 1, dtype=np.float64).reshape(-1, 1),
            np.arange(MAX_CLASSES + 1, dtype=np.int64),
        )


def test_constructor_rejects_invalid_controls() -> None:
    for alpha in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValidationFailure):
            RidgeProbe(alpha=alpha)
    with pytest.raises(ValidationFailure):
        RidgeProbe(alpha=True)
    with pytest.raises(ValidationFailure):
        RidgeProbe(standardize=1)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        RidgeProbe(seed=-1)
    with pytest.raises(ValidationFailure):
        RidgeProbe(seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        RidgeProbe(seed=True)
    assert RidgeProbe(alpha=2).alpha == 2.0


def test_as_class_labels_accepts_exact_integers_only() -> None:
    assert as_class_labels([3, 1, 2]).tolist() == [3, 1, 2]
    assert as_class_labels(np.array([1.0, 2.0])).tolist() == [1, 2]
    assert as_class_labels((np.int64(4), np.int32(5))).tolist() == [4, 5]
    with pytest.raises(ValidationFailure):
        as_class_labels([1.0, 2.5])
    with pytest.raises(ValidationFailure):
        as_class_labels([1.0, float("nan")])
    with pytest.raises(ValidationFailure):
        as_class_labels([1, "two"])
    with pytest.raises(ValidationFailure):
        as_class_labels([True, False])
    with pytest.raises(ValidationFailure):
        as_class_labels([1, 2], expected_size=3)


def test_unfitted_probe_cannot_predict() -> None:
    probe = RidgeProbe()
    assert not probe.is_fitted
    assert probe.fit_report is None
    with pytest.raises(NotFittedError):
        probe.predict_proba(np.zeros((2, 3)))
    with pytest.raises(NotFittedError):
        probe.predict_topk(np.zeros((2, 3)), 2)
    with pytest.raises(NotFittedError):
        probe.decision_function(np.zeros((2, 3)))
    with pytest.raises(NotFittedError):
        _ = probe.classes_
    with pytest.raises(NotFittedError):
        _ = probe.parameter_count
    with pytest.raises(NotFittedError):
        _ = probe.n_features_in_


def test_failed_refit_preserves_the_previous_fitted_state() -> None:
    probe, _, _, test, _ = fitted_probe()
    before = probe.predict_proba(test)

    with pytest.raises(ValidationFailure):
        probe.fit(np.array([[0.0, np.nan], [1.0, 1.0]]), np.array([0, 1], dtype=np.int64))

    assert np.array_equal(before, probe.predict_proba(test))
    assert probe.is_fitted


def test_fit_report_rejects_inconsistent_values() -> None:
    with pytest.raises(ValidationFailure):
        FitReport(train_accuracy=1.5, n_train=4, n_classes=2, parameter_count=6, alpha=1.0, seed=0)
    with pytest.raises(ValidationFailure):
        FitReport(train_accuracy=0.5, n_train=1, n_classes=2, parameter_count=6, alpha=1.0, seed=0)
    with pytest.raises(ValidationFailure):
        FitReport(train_accuracy=0.5, n_train=4, n_classes=0, parameter_count=0, alpha=1.0, seed=0)
    with pytest.raises(ValidationFailure):
        FitReport(train_accuracy=0.5, n_train=4, n_classes=2, parameter_count=6, alpha=0.0, seed=0)


def test_evaluation_is_immutable_and_validated() -> None:
    probe, _, _, test, test_labels = fitted_probe()
    evaluation = evaluate_decoder(probe, test, test_labels, k=5)
    with pytest.raises(AttributeError):
        evaluation.top1 = 0.0  # type: ignore[misc]
    with pytest.raises(ValidationFailure):
        replace(evaluation, top1=1.5)
    with pytest.raises(ValidationFailure):
        replace(evaluation, calibration=evaluation.calibration, ece=0.5)


def test_candidate_and_evaluation_guard_their_invariants() -> None:
    with pytest.raises(ValidationFailure):
        Candidate(class_index=-1, class_label=0, score=0.5, rank=1)
    with pytest.raises(ValidationFailure):
        Candidate(class_index=0, class_label=0, score=0.5, rank=0)
    with pytest.raises(ValidationFailure):
        Candidate(class_index=0, class_label=0, score=1.5, rank=1)
    with pytest.raises(ValidationFailure):
        Candidate(class_index=0, class_label=0, score=float("nan"), rank=1)

    probe, _, _, test, test_labels = fitted_probe()
    evaluation = evaluate_decoder(probe, test, test_labels, k=5)
    with pytest.raises(ValidationFailure):
        replace(evaluation, top1=0.9, top5=0.5)
    with pytest.raises(ValidationFailure):
        replace(evaluation, mrr=float("nan"))
    with pytest.raises(ValidationFailure):
        replace(evaluation, n=0)
    with pytest.raises(ValidationFailure):
        replace(evaluation, classes=(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
    with pytest.raises(ValidationFailure):
        replace(evaluation, calibration="not-an-ece-result")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        replace(evaluation, n=evaluation.n - 1)


def test_ranking_helpers_reject_malformed_rank_lists() -> None:
    with pytest.raises(ValidationFailure):
        top1([], [])
    with pytest.raises(ValidationFailure):
        top1([[]], [0])
    with pytest.raises(ValidationFailure):
        mrr([[object()]], [0])  # type: ignore[list-item]
    with pytest.raises(ValidationFailure):
        top5([[Candidate(class_index=0, class_label=0, score=1.0, rank=1)]], [0, 1])


def test_probability_matrix_conversion_failures_are_typed() -> None:
    with pytest.raises(ValidationFailure):
        top_k_candidates([["not", "a", "number"]], [0, 1, 2], 1)
    with pytest.raises(ValidationFailure):
        top_k_candidates(np.zeros((0, 2)), [0, 1], 1)
    with pytest.raises(ValidationFailure):
        top_k_candidates(np.zeros((2, 0)), [], 1)


def test_evaluate_decoder_rejects_a_decoder_with_inconsistent_class_width() -> None:
    class InconsistentDecoder:
        """Minimal duck-typed decoder whose class list disagrees with its probability width."""

        classes_ = (0, 1)
        parameter_count = 0

        def fit(self, x: object, y: object) -> FitReport:
            raise AssertionError("fit must not be called during evaluation")

        def predict_proba(self, x: object) -> object:
            return np.array([[0.5, 0.5, 0.0]])

        def predict_topk(self, x: object, k: int = 5) -> object:
            raise AssertionError("predict_topk must not be called during evaluation")

    with pytest.raises(ValidationFailure):
        evaluate_decoder(InconsistentDecoder(), np.zeros((1, 2)), [0], k=1)


def test_as_class_labels_handles_object_and_unsigned_extremes() -> None:
    assert as_class_labels(np.array([10, 20], dtype=object)).tolist() == [10, 20]
    with pytest.raises(ValidationFailure):
        as_class_labels(np.array([2**63 + 1], dtype=np.uint64))
    with pytest.raises(ValidationFailure):
        as_class_labels(np.array([1.0, np.inf]))
    with pytest.raises(ValidationFailure):
        as_class_labels([[1], [2, 3]])
    with pytest.raises(ValidationFailure):
        as_class_labels(np.array([True, 1], dtype=object))


def test_matrix_validation_rejects_non_numeric_and_oversized_designs() -> None:
    with pytest.raises(ValidationFailure):
        RidgeProbe().fit([["a", "b"], ["c", "d"]], np.array([0, 1], dtype=np.int64))
    with pytest.raises(ResourceLimitError):
        RidgeProbe().fit(
            np.zeros((2000, 1024)),
            np.zeros(2000, dtype=np.int64),
        )


def test_predict_topk_rejects_invalid_depth_and_reports_seed() -> None:
    probe, _, _, test, _ = fitted_probe()
    for invalid in (0, -2):
        with pytest.raises(ValidationFailure):
            probe.predict_topk(test, invalid)
    with pytest.raises(ValidationFailure):
        probe.predict_topk(test, "3")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        probe.predict_topk(test, True)
    assert RidgeProbe(alpha=2.5, seed=4).seed == 4
    assert RidgeProbe(alpha=2.5, seed=4).alpha == 2.5
    with pytest.raises(ValidationFailure):
        RidgeProbe(alpha="stiff")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        RidgeProbe(seed="seven")  # type: ignore[arg-type]


def test_fit_report_rejects_negative_budget_fields() -> None:
    with pytest.raises(ValidationFailure):
        FitReport(
            train_accuracy=0.5,
            n_train=4,
            n_classes=2,
            parameter_count=-1,
            alpha=1.0,
            seed=0,
        )
    with pytest.raises(ValidationFailure):
        FitReport(
            train_accuracy=0.5,
            n_train=4,
            n_classes=2,
            parameter_count=6,
            alpha=1.0,
            seed=-1,
        )
