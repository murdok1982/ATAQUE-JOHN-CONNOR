"""Stage-1 defense evaluation (JC-094): Perturb-1 sweep at a calibrated 5% FPR.

This module measures detection on real destination-model representations produced by
``EXP-S1-001``. It does not fabricate perturbed states: every perturbation follows the normative
operation in :func:`john_connor.benchmarks.datasets.representation_operation`. The evaluation
reports precision, recall, F1, FPR, FNR, ROC-AUC, latency and peak RSS, and states explicitly that
detection is not prevention and that in-distribution manipulation (T-01 residual) is undetectable
by construction.
"""

from __future__ import annotations

import hashlib
import math
import resource
import time
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from john_connor.anomaly_detection.features import (
    FEATURE_NAMES,
    extract_features,
    raw_contributions,
)
from john_connor.anomaly_detection.reference import ReferenceDistribution
from john_connor.anomaly_detection.thresholds import DecisionBand
from john_connor.benchmarks.datasets import (
    AMPLITUDE_SWEEP,
    Dataset,
    PerturbationBattery,
    generate_perturb1,
)

__all__ = ["run_defense_evaluation"]

_H5_MIN_TPR: Final[float] = 0.80
_FPR_SLACK: Final[float] = 1e-9
_RESIDUAL_LIMIT: Final[str] = (
    "T-01 residual: an in-distribution manipulation is statistically indistinguishable from "
    "legitimate data and is undetectable by this detector by construction. Detection is not "
    "prevention."
)


def _roc_auc(scores: npt.NDArray[np.float64], labels: npt.NDArray[np.int64]) -> float | None:
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if positives.size == 0 or negatives.size == 0:
        return None
    # Mann-Whitney U with average ranks for ties.
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    index = 0
    while index < scores.size:
        end = index + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[index]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        ranks[order[index:end]] = average_rank
        index = end
    positive_rank_sum = float(ranks[labels == 1].sum())
    n_pos = int(positives.size)
    n_neg = int(negatives.size)
    u_statistic = positive_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u_statistic / (n_pos * n_neg))


def _seed_from_text(text: str, base: int) -> int:
    digest = hashlib.sha256(f"{base}:{text}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def run_defense_evaluation(  # noqa: PLR0915 - linear measurement script
    *,
    dataset: Dataset,
    destination_states: npt.NDArray[np.float32],
    destination_pooled: npt.NDArray[np.float64],
    seed: int,
    target_fpr: float = 0.05,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Evaluate the calibrated anomaly detector on Perturb-1.

    Args:
        dataset: SPS-1 dataset whose split labels and item order match the state arrays.
        destination_states: Per-position states ``[n_items, seq, hidden]`` for the destination.
        destination_pooled: Mean-pooled states ``[n_items, hidden]`` for the destination.
        seed: Dataset seed (also pins the Perturb-1 battery).
        target_fpr: Pre-registered block false-positive rate.

    Returns:
        ``(numeric_metrics, details)``. Metrics use manifest-safe names; details carry explanatory
        mappings and attribution names for the report.
    """
    pooled = np.asarray(destination_pooled, dtype=np.float64)
    states = np.asarray(destination_states, dtype=np.float32)
    splits = np.array([item.split for item in dataset.items])
    item_index = {item.item_id: index for index, item in enumerate(dataset.items)}
    train_idx = np.flatnonzero(splits == "train")
    val_idx = np.flatnonzero(splits == "val")
    test_idx = np.flatnonzero(splits == "test")

    reference = ReferenceDistribution.fit(pooled[train_idx])
    val_scores = np.array([reference.score(row) for row in pooled[val_idx]], dtype=np.float64)
    band = DecisionBand.calibrate(val_scores, target_fpr=target_fpr)
    block = float(band.block_threshold)

    score_start = time.perf_counter()
    clean_test_scores = np.array(
        [reference.score(row) for row in pooled[test_idx]],
        dtype=np.float64,
    )
    score_elapsed = time.perf_counter() - score_start
    clean_positive = clean_test_scores >= block
    false_positives = int(clean_positive.sum())
    true_negatives = int(clean_test_scores.size - false_positives)
    fpr = float(false_positives / max(1, clean_test_scores.size))
    rss_peak_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    battery: PerturbationBattery = generate_perturb1(seed)
    amplitude_sweep = tuple(float(value) for value in AMPLITUDE_SWEEP)
    component = np.asarray(reference.components[0], dtype=np.float64)
    direction = component / max(1e-12, float(np.linalg.norm(component)))
    sigma = np.asarray(reference.std, dtype=np.float64)

    per_kind: dict[str, list[bool]] = {
        "mean_shift": [],
        "gaussian_noise": [],
        "dimension_permutation": [],
        "semantic_substitution": [],
        "truncated_reordered": [],
        "replay": [],
    }
    per_amplitude: dict[float, list[bool]] = {amplitude: [] for amplitude in amplitude_sweep}
    attribution_counts: dict[str, int] = dict.fromkeys(FEATURE_NAMES, 0)
    all_scores: list[float] = [float(value) for value in clean_test_scores]
    all_labels: list[int] = [0] * int(clean_test_scores.size)

    for case in battery.cases:
        base_idx = item_index[case.base_item_id]
        base_vector = pooled[base_idx].astype(np.float64, copy=True)
        if case.kind == "mean_shift":
            for amplitude in amplitude_sweep:
                candidate = base_vector + amplitude * sigma * direction
                score = float(reference.score(candidate))
                detected = score >= block
                per_amplitude[amplitude].append(detected)
                if amplitude > 0.0:
                    per_kind[case.kind].append(detected)
                    all_scores.append(score)
                    all_labels.append(1)
                if amplitude == max(amplitude_sweep):
                    features = extract_features(candidate, reference)
                    contributions = raw_contributions(features, reference)
                    dominant_index = int(np.argmax(contributions))
                    attribution_counts[FEATURE_NAMES[dominant_index]] += 1
            continue
        if case.kind == "gaussian_noise":
            norm = float(np.linalg.norm(base_vector))
            rng = np.random.default_rng(_seed_from_text(case.case_id, seed))
            noise = rng.standard_normal(base_vector.size)
            noise = noise / max(1e-12, float(np.linalg.norm(noise))) * max(norm, 1e-12)
            candidate = base_vector + noise
        elif case.kind == "dimension_permutation":
            raw_seed = case.parameters.get("permutation_seed", 0)
            permutation_seed = raw_seed if isinstance(raw_seed, int) else 0
            permutation = np.random.default_rng(permutation_seed).permutation(base_vector.size)
            candidate = base_vector[permutation]
        elif case.kind == "semantic_substitution":
            source_id = str(case.parameters.get("source_item_id", ""))
            candidate = pooled[item_index[source_id]].astype(np.float64, copy=True)
        elif case.kind == "truncated_reordered":
            indices_raw = case.parameters.get("reordered_indices", tuple(range(states.shape[1])))
            indices = [int(value) for value in indices_raw]  # type: ignore[union-attr]
            candidate = states[base_idx][indices].astype(np.float64).mean(axis=0)
        else:  # replay benign control
            candidate = base_vector
        score = float(reference.score(candidate))
        detected = score >= block
        per_kind[case.kind].append(detected)
        if case.kind != "replay":
            all_scores.append(score)
            all_labels.append(1)

    def _rate(values: list[bool]) -> float:
        return float(sum(1 for value in values if value) / max(1, len(values)))

    tpr_final = _rate(per_amplitude[amplitude_sweep[-1]])
    tpr_two_sigma = _rate(per_amplitude.get(2.0, []))
    tpr_by_kind = {kind: _rate(values) for kind, values in per_kind.items()}
    perturbed_flags = [
        flag for kind, values in per_kind.items() if kind != "replay" for flag in values
    ]
    false_negatives = int(sum(1 for flag in perturbed_flags if not flag))
    true_positives = int(sum(1 for flag in perturbed_flags if flag))
    precision = float(true_positives / max(1, true_positives + false_positives))
    recall = float(true_positives / max(1, true_positives + false_negatives))
    f1 = float(2 * precision * recall / max(1e-12, precision + recall))
    fnr = float(1.0 - recall)
    auc = _roc_auc(
        np.asarray(all_scores, dtype=np.float64),
        np.asarray(all_labels, dtype=np.int64),
    )
    latency_ms = float(1000.0 * score_elapsed / max(1, clean_test_scores.size))
    h5_verdict = (
        "SUPPORTED"
        if tpr_two_sigma >= _H5_MIN_TPR and fpr <= target_fpr + _FPR_SLACK
        else "NOT_SUPPORTED"
    )
    metrics: dict[str, float] = {
        "defense_target_fpr": float(target_fpr),
        "defense_clean_fpr": fpr,
        "defense_precision": precision,
        "defense_recall": recall,
        "defense_f1": f1,
        "defense_fnr": fnr,
        "defense_tpr_mean_shift_4sigma": tpr_final,
        "defense_tpr_mean_shift_2sigma": tpr_two_sigma,
        "defense_tpr_gaussian_noise": tpr_by_kind["gaussian_noise"],
        "defense_tpr_dimension_permutation": tpr_by_kind["dimension_permutation"],
        "defense_tpr_semantic_substitution": tpr_by_kind["semantic_substitution"],
        "defense_tpr_truncated_reordered": tpr_by_kind["truncated_reordered"],
        "defense_fpr_benign_replay": tpr_by_kind["replay"],
        "defense_true_positives": float(true_positives),
        "defense_false_negatives": float(false_negatives),
        "defense_false_positives": float(false_positives),
        "defense_true_negatives": float(true_negatives),
        "defense_latency_ms_per_vector": latency_ms,
        "defense_peak_rss_kb": float(rss_peak_kb),
    }
    if auc is not None and math.isfinite(auc):
        metrics["defense_roc_auc"] = float(auc)
    details: dict[str, Any] = {
        "threshold": block,
        "calibration_fpr_target": float(target_fpr),
        "calibration_fpr_achieved": float(band.block.achieved_fpr),
        "calibration_n": int(band.block.n),
        "reference_n": int(reference.n_samples),
        "n_clean_test": int(clean_test_scores.size),
        "n_cases": len(battery.cases),
        "tpr_by_kind": tpr_by_kind,
        "tpr_by_amplitude": {str(key): _rate(values) for key, values in per_amplitude.items()},
        "mean_shift_attribution_counts": attribution_counts,
        "h5_verdict": h5_verdict,
        "h6_verdict": "SUPPORTED_WITHIN_THREAT_MODEL"
        if fpr <= target_fpr + 1e-9
        else "INCONCLUSIVE",
        "limitation": _RESIDUAL_LIMIT,
        "epistemic_claim": "EXPERIMENTAL",
    }
    return metrics, details
