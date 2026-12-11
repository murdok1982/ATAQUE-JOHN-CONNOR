"""Contract tests for ``SemanticDecoder`` (JC-052, REQ-24, AC-20).

The contract is asserted against the concrete :class:`RidgeProbe`, which is the reference
implementation every other decoder will be compared with:

* the Protocol declares ``fit`` / ``predict_proba`` / ``predict_topk`` as typed callables and
  ``parameter_count`` / ``classes_`` as typed properties, and the implementation satisfies it
  structurally;
* calling any inference member before ``fit`` raises a typed :class:`JCError` with a stable code -
  never ``AttributeError`` and never a silent default;
* a wrongly sized vector is rejected with the dimension error fixed by ``ARCHITECTURE.md`` section
  2.3, before any arithmetic;
* no member mutates the caller's arrays, and mutating a returned array cannot corrupt probe state;
* the rank list always has ``min(k, n_classes)`` scored candidates, ordered by descending score,
  and the reported metrics are derived from that same list;
* the evaluation and fit report serialise to JSON with no custom encoder;
* two fits on identical input are bit-identical (a rerun from the same manifest reproduces the
  metrics), which is what makes the negative control in AC-20 recordable rather than anecdotal.
"""

from __future__ import annotations

import inspect
import json
from typing import Any, get_type_hints

import numpy as np
import pytest

from john_connor.core.errors import JCError, error_class_for
from john_connor.decoding.calibration import ECEResult
from john_connor.decoding.probe import (
    DEFAULT_TOP_K,
    DimensionMismatch,
    FitReport,
    NotFittedError,
    RidgeProbe,
    SemanticDecoder,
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

pytestmark = pytest.mark.contract

N_CLASSES = 12
LATENT_WIDTH = 12
TRAIN_PER_CLASS = 40
TEST_PER_CLASS = 20
CONTRACT_SEED = 4242

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.int64]]


def contract_dataset() -> tuple[FloatArray, IntArray, FloatArray, IntArray]:
    """Seeded, linearly separable 12-class problem with a disjoint held-out split."""
    rng = np.random.default_rng(CONTRACT_SEED)
    centres = 5.0 * np.eye(LATENT_WIDTH)
    train_labels = np.repeat(np.arange(N_CLASSES), TRAIN_PER_CLASS).astype(np.int64)
    test_labels = np.repeat(np.arange(N_CLASSES), TEST_PER_CLASS).astype(np.int64)
    train = centres[train_labels] + rng.normal(0.0, 0.7, (train_labels.size, LATENT_WIDTH))
    test = centres[test_labels] + rng.normal(0.0, 0.7, (test_labels.size, LATENT_WIDTH))
    return train, train_labels, test, test_labels


def fit_as_protocol(decoder: SemanticDecoder, x: FloatArray, y: IntArray) -> FitReport:
    """Use the concrete probe through the protocol type (structural-typing check)."""
    return decoder.fit(x, y)


def proba_as_protocol(decoder: SemanticDecoder, x: FloatArray) -> FloatArray:
    """Read probabilities through the protocol type."""
    return decoder.predict_proba(x)


def topk_as_protocol(
    decoder: SemanticDecoder,
    x: FloatArray,
    k: int,
) -> tuple[tuple[int, ...], ...]:
    """Read the rank list through the protocol type."""
    return decoder.predict_topk(x, k)


def test_protocol_declares_typed_members() -> None:
    for method_name in ("fit", "predict_proba", "predict_topk"):
        member = inspect.getattr_static(SemanticDecoder, method_name)
        assert callable(member)
        hints = get_type_hints(member)
        assert "return" in hints
        assert hints["return"] is not Any
    for property_name in ("parameter_count", "classes_"):
        assert isinstance(inspect.getattr_static(SemanticDecoder, property_name), property)
        hints = get_type_hints(SemanticDecoder.__dict__[property_name].fget)
        assert hints["return"] is not Any

    fit_hints = get_type_hints(RidgeProbe.fit)
    assert fit_hints["return"] is FitReport
    assert fit_hints["X"] is not Any
    assert get_type_hints(RidgeProbe.predict_proba)["return"] is not Any
    assert get_type_hints(RidgeProbe.predict_topk)["return"] is not Any
    assert get_type_hints(RidgeProbe.__dict__["classes_"].fget)["return"] == tuple[int, ...]


def test_probe_satisfies_the_protocol_structurally() -> None:
    train, train_labels, test, _ = contract_dataset()
    probe = RidgeProbe(seed=5)

    report = fit_as_protocol(probe, train, train_labels)
    probabilities = proba_as_protocol(probe, test)
    rank_lists = topk_as_protocol(probe, test, DEFAULT_TOP_K)

    assert isinstance(report, FitReport)
    assert probabilities.shape == (test.shape[0], N_CLASSES)
    assert len(rank_lists) == test.shape[0]
    assert isinstance(probe.classes_, tuple)
    assert isinstance(probe.parameter_count, int)
    assert probe.parameter_count == report.parameter_count


def test_rank_list_shape_and_ordering() -> None:
    train, train_labels, test, test_labels = contract_dataset()
    probe = RidgeProbe()
    probe.fit(train, train_labels)

    for k in (1, 3, DEFAULT_TOP_K, N_CLASSES, N_CLASSES + 5):
        ranked = evaluate_decoder(probe, test, test_labels, k=k)
        assert isinstance(ranked, DecoderEvaluation)
        expected_depth = min(k, N_CLASSES)
        lists = probe.predict_topk(test, k)
        assert all(len(row) == expected_depth for row in lists)
        for row in lists:
            assert len(set(row)) == len(row)
            assert all(0 <= index < N_CLASSES for index in row)

    full = probe.predict_topk(test, N_CLASSES)
    for row in full:
        labels = [probe.classes_[index] for index in row]
        assert sorted(labels) == list(probe.classes_)


def test_call_before_fit_raises_a_typed_error() -> None:
    train, _, test, _ = contract_dataset()
    probe = RidgeProbe()
    for operation in (
        lambda: probe.predict_proba(test),
        lambda: probe.predict_topk(test, 3),
        lambda: probe.decision_function(test),
        lambda: probe.classes_,
        lambda: probe.parameter_count,
    ):
        with pytest.raises(NotFittedError) as excinfo:
            operation()
        error = excinfo.value
        assert isinstance(error, JCError)
        assert error.code == "jc.decoding.not_fitted"
        assert error.http_status == 409
        assert error_class_for(error.code) is NotFittedError

    with pytest.raises(NotFittedError):
        evaluate_decoder(probe, test, np.zeros(test.shape[0], dtype=np.int64))
    assert train.shape[1] == LATENT_WIDTH


def test_wrong_feature_width_is_rejected_before_arithmetic() -> None:
    train, train_labels, test, _ = contract_dataset()
    probe = RidgeProbe()
    probe.fit(train, train_labels)
    narrower = test[:, :-1]

    with pytest.raises(DimensionMismatch) as excinfo:
        probe.predict_proba(narrower)
    error = excinfo.value
    assert error.code == "jc.decoding.dimension_mismatch"
    assert error.http_status == 422
    assert error_class_for(error.code) is DimensionMismatch
    assert error.details["columns"] == LATENT_WIDTH - 1
    assert error.details["expected"] == LATENT_WIDTH

    with pytest.raises(DimensionMismatch):
        probe.predict_topk(narrower, 2)
    with pytest.raises(DimensionMismatch):
        probe.decision_function(narrower)


def test_inputs_are_never_mutated() -> None:
    train, train_labels, test, test_labels = contract_dataset()
    train_snapshot = train.copy()
    labels_snapshot = train_labels.copy()
    test_snapshot = test.copy()
    test_labels_snapshot = test_labels.copy()

    probe = RidgeProbe()
    probe.fit(train, train_labels)
    probabilities = probe.predict_proba(test)
    probe.predict_topk(test, 5)
    evaluate_decoder(probe, test, test_labels, k=5)

    assert np.array_equal(train, train_snapshot)
    assert np.array_equal(train_labels, labels_snapshot)
    assert np.array_equal(test, test_snapshot)
    assert np.array_equal(test_labels, test_labels_snapshot)

    # A returned array is owned by the caller: mutating it cannot corrupt probe state.
    snapshot = probabilities.copy()
    probabilities[:] = -1.0
    assert np.array_equal(probe.predict_proba(test), snapshot)

    # Exposed fitted parameters are copies, not views into the probe.
    coefficients = probe.coef_
    coefficients[:] = 0.0
    assert not np.array_equal(probe.coef_, coefficients)
    assert np.allclose(probe.predict_proba(test).sum(axis=1), 1.0, atol=1e-12, rtol=0.0)


def test_ranked_candidates_always_carry_a_score() -> None:
    train, train_labels, test, test_labels = contract_dataset()
    probe = RidgeProbe()
    probe.fit(train, train_labels)
    probabilities = probe.predict_proba(test)
    candidate_lists = top_k_candidates(probabilities, probe.classes_, 3)
    evaluation = evaluate_decoder(probe, test, test_labels, k=3)

    for row_index, row in enumerate(candidate_lists):
        for position, candidate in enumerate(row, start=1):
            assert isinstance(candidate, Candidate)
            assert candidate.rank == position
            assert 0 <= candidate.class_index < N_CLASSES
            assert candidate.class_label == probe.classes_[candidate.class_index]
            assert 0.0 <= candidate.score <= 1.0
            assert candidate.score == pytest.approx(probabilities[row_index, candidate.class_index])
        assert all(row[index].score >= row[index + 1].score for index in range(len(row) - 1))

    assert evaluation.top1 == pytest.approx(top1(candidate_lists, test_labels))
    assert 0.0 <= evaluation.top1 <= evaluation.top5 <= 1.0
    assert 0.0 <= evaluation.mrr <= 1.0


def test_top5_and_mrr_agree_with_the_rank_list() -> None:
    train, train_labels, test, test_labels = contract_dataset()
    probe = RidgeProbe()
    probe.fit(train, train_labels)
    candidate_lists = top_k_candidates(probe.predict_proba(test), probe.classes_, 5)
    evaluation = evaluate_decoder(probe, test, test_labels, k=5)

    assert evaluation.top5 == pytest.approx(top5(candidate_lists, test_labels))
    assert evaluation.mrr == pytest.approx(mrr(candidate_lists, test_labels))
    rank_lists = probe.predict_topk(test, 5)
    assert [tuple(candidate.class_index for candidate in row) for row in candidate_lists] == list(
        rank_lists
    )


def test_calibration_is_ten_bins_over_every_query() -> None:
    train, train_labels, test, test_labels = contract_dataset()
    probe = RidgeProbe()
    probe.fit(train, train_labels)
    evaluation = evaluate_decoder(probe, test, test_labels, k=5)

    assert isinstance(evaluation.calibration, ECEResult)
    assert evaluation.calibration.n_bins == 10
    assert evaluation.calibration.total == evaluation.n
    assert sum(bin_.count for bin_ in evaluation.calibration.bins) == evaluation.n
    assert evaluation.ece == pytest.approx(evaluation.calibration.ece)
    assert 0.0 <= evaluation.ece <= 1.0
    reliability = [bin_.as_dict() for bin_ in evaluation.calibration.bins]
    assert len(reliability) == 10
    assert json.loads(json.dumps(reliability))[0]["index"] == 0


def test_evaluation_and_report_are_json_serialisable() -> None:
    train, train_labels, test, test_labels = contract_dataset()
    probe = RidgeProbe(alpha=0.5, seed=11)
    report = probe.fit(train, train_labels)
    evaluation = evaluate_decoder(probe, test, test_labels, k=5)

    report_payload = json.loads(json.dumps(report.as_dict()))
    assert report_payload == {
        "train_accuracy": report.train_accuracy,
        "n_train": report.n_train,
        "n_classes": report.n_classes,
        "parameter_count": report.parameter_count,
        "alpha": report.alpha,
        "seed": report.seed,
    }

    evaluation_payload = json.loads(json.dumps(evaluation.as_dict()))
    assert evaluation_payload["n"] == evaluation.n
    assert evaluation_payload["n_classes"] == N_CLASSES
    assert evaluation_payload["classes"] == list(probe.classes_)
    assert evaluation_payload["calibration"]["total"] == evaluation.n
    for key in ("top1", "top5", "mrr", "ece"):
        assert isinstance(evaluation_payload[key], float)


def test_two_fits_on_identical_input_are_bit_identical() -> None:
    train, train_labels, test, _ = contract_dataset()
    first = RidgeProbe(alpha=0.25, seed=3)
    second = RidgeProbe(alpha=0.25, seed=3)
    first_report = first.fit(train, train_labels)
    second_report = second.fit(train, train_labels)

    assert first_report == second_report
    assert np.array_equal(first.coef_, second.coef_)
    assert np.array_equal(first.intercept_, second.intercept_)
    assert np.array_equal(first.predict_proba(test), second.predict_proba(test))
    assert first.predict_topk(test, 5) == second.predict_topk(test, 5)
