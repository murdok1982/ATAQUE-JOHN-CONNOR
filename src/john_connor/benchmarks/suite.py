"""Benchmark orchestration: one split, every baseline, CIs and an H3 verdict.

What this module does
---------------------
:func:`run_benchmark` takes caller-supplied latent feature rows and labels, generates the declared
dataset from its seeded generator, and evaluates a :class:`~john_connor.decoding.probe.RidgeProbe`
against the mandatory B1-B6 controls from ``RESEARCH_PROTOCOL.md`` section 8 on the same
instance-disjoint split, with the same seed. It never invents a feature vector and it never
substitutes a baseline: the caller owns the capture path (``JC-092``), this module owns the
measurement.

Metric discipline (``RESEARCH_PROTOCOL.md`` section 7/10)
---------------------------------------------------------
* Every reported metric is a :class:`MetricValue`: ``value``, percentile-bootstrap ``ci_lower`` /
  ``ci_upper`` at the configured confidence, and ``n``. No percentage is emitted without ``n``.
* Retrieval metrics (top-1, top-5, MRR) are computed from the rank list, exactly as a consumer of
  the decoder sees it. ECE is the protocol's ten-bin expected calibration error; its interval is
  obtained by resampling *instances* and recomputing ECE on each resample, never by resampling bins.
* ``transfer_accuracy_delta`` is the pre-registered H3 comparison: probe top-1 minus the B2 surface
  baseline (byte 3-gram naive Bayes) on the same test rows. The delta against the strongest latent
  classification baseline is reported separately as ``transfer_accuracy_delta_vs_best``; it is not
  used for the H3 verdict because H3 is defined against B2 in the protocol.
* The H3 verdict follows the pre-registered rule:

  - ``UNDERPOWERED`` when the test cell has fewer than :data:`H3_MIN_TEST_ITEMS` rows (58, protocol
    section 10). Such a cell can never support ``DEMONSTRATED``.
  - ``SUPPORTED`` when the paired bootstrap 95% CI of the probe-minus-B2 difference excludes zero
    *and* the point delta is at least :data:`H3_MIN_GAIN` (0.03). A gain between 0.03 and the
    pre-registered 0.10 carries a warning, never a silent upgrade.
  - ``REFUTED`` otherwise (a CI that includes zero is the protocol's falsification condition).

Determinism
-----------
The split is a seeded class-stratified 70/30 partition (``DEFAULT_TEST_FRACTION``). The dataset's
canonical 70/15/15 split is preserved in the dataset manifest, but the benchmark uses 30% for the
test cell because 15% of SPS-1 (45 rows) is below the protocol's own minimum of 58 and would make
every verdict ``UNDERPOWERED`` by construction. The deviation is explicit, seeded and reproducible;
the dataset hash recorded here is still the canonical hash of the generated dataset.

Epistemic state
---------------
Every result produced here is ``EXPERIMENTAL``. A high top-1 on synthetic byte-pattern families
does not establish semantic meaning, universal inter-model language, or any claim about
production-scale models (``SPEC.md`` section 0).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from john_connor.benchmarks.baselines import (
    B4_NAME,
    BaselineResult,
    byte_ngram_naive_bayes,
    nearest_centroid,
    run_baseline_matrix,
    shuffled_label_control,
    shuffled_labels,
)
from john_connor.benchmarks.datasets import (
    Dataset,
    DatasetItem,
    generate_bytecorp1,
    generate_sps1,
)
from john_connor.core.clock import Clock, SystemClock
from john_connor.core.errors import ValidationFailure
from john_connor.core.ids import uuid7
from john_connor.decoding.calibration import DEFAULT_BINS, ECEResult, ece
from john_connor.decoding.probe import RidgeProbe
from john_connor.decoding.ranking import DecoderEvaluation, evaluate_decoder
from john_connor.representations.algebra import FloatMatrix, as_float_matrix
from john_connor.representations.stats import bootstrap_ci, paired_bootstrap_ci

__all__ = [
    "DEFAULT_TEST_FRACTION",
    "H3_MIN_GAIN",
    "H3_MIN_TEST_ITEMS",
    "MAX_BENCHMARK_ROWS",
    "AdapterResult",
    "BenchmarkConfig",
    "BenchmarkResult",
    "MetricValue",
    "Verdict",
    "run_benchmark",
]

#: Held-out fraction used by the benchmark's seeded stratified split.
DEFAULT_TEST_FRACTION: Final[float] = 0.30

#: Protocol section 10 minimum for a confirmatory cell (58 instance-disjoint instances).
H3_MIN_TEST_ITEMS: Final[int] = 58

#: Protocol H3 falsification floor: a gain below this is a null result.
H3_MIN_GAIN: Final[float] = 0.03

#: Protocol H3 prediction threshold; a gain below it but above the floor is flagged.
H3_TARGET_GAIN: Final[float] = 0.10

#: Hard row ceiling mirrored by the HTTP boundary (features are at most 512 x 512).
MAX_BENCHMARK_ROWS: Final[int] = 512

#: Largest accepted label length, mirroring the wire schema.
MAX_LABEL_LENGTH: Final[int] = 64

#: Accepted dataset spellings. The key is the normalised spelling, the value is the generator.
_DATASET_GENERATORS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "sps-1": "sps1",
        "sps1": "sps1",
        "bytecorp-1": "bytecorp1",
        "bytecorp1": "bytecorp1",
    }
)

_DATASET_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "sps1": "SPS-1",
        "bytecorp1": "ByteCorp-1",
    }
)

_SHA256_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")

#: ``run_id`` is a UUIDv7 string produced by ``core.ids``; the bound also accepts a hex form.
_RUN_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f][0-9a-f-]{31,63}$")

#: Bootstrap seed offsets keep independent metrics from sharing a resampling stream by accident.
_SEED_OFFSET_TOP1: Final[int] = 0
_SEED_OFFSET_TOP5: Final[int] = 1
_SEED_OFFSET_MRR: Final[int] = 2
_SEED_OFFSET_ECE: Final[int] = 3
_SEED_OFFSET_B2: Final[int] = 4
_SEED_OFFSET_B5: Final[int] = 5
_SEED_OFFSET_B6_CENTROID: Final[int] = 6
_SEED_OFFSET_B6_NB: Final[int] = 7
_SEED_OFFSET_DELTA: Final[int] = 8
_SEED_OFFSET_DELTA_BEST: Final[int] = 9

#: Minimum bootstrap resamples the suite accepts. The protocol asks for 10,000; the default is
#: 2,000 so an interactive run still finishes on the verified CPU host.
MIN_BOOTSTRAP_RESAMPLES: Final[int] = 100

#: Upper bound on bootstrap resamples mirroring ``representations.stats.MAX_RESAMPLES``.
MAX_BOOTSTRAP_RESAMPLES: Final[int] = 1_000_000

#: Smallest sample a mean or paired difference can be bootstrapped from.
MIN_METRIC_SAMPLES: Final[int] = 2

#: Smallest number of distinct classes a classification benchmark accepts.
MIN_DISTINCT_LABELS: Final[int] = 2

#: Agreement tolerance between an interval's point estimate and the decoder evaluation.
_AGREEMENT_TOLERANCE: Final[float] = 1e-12

type Verdict = Literal["SUPPORTED", "REFUTED", "UNDERPOWERED"]
"""H3 verdict. ``UNDERPOWERED`` is a valid, honest scientific outcome."""

_VALID_VERDICTS: Final[frozenset[str]] = frozenset({"SUPPORTED", "REFUTED", "UNDERPOWERED"})

#: Tolerance for checking that a bootstrap point estimate lies inside its interval.
_INTERVAL_TOLERANCE: Final[float] = 1e-12


@dataclass(frozen=True, slots=True)
class MetricValue:
    """A point estimate with its percentile-bootstrap interval and sample size.

    Attributes:
        value: Point estimate on the observed sample.
        ci_lower: Lower percentile bound at ``(1 - confidence) / 2``.
        ci_upper: Upper percentile bound at ``1 - (1 - confidence) / 2``.
        n: Number of instances the estimate was computed on. Never omitted.
    """

    value: float
    ci_lower: float
    ci_upper: float
    n: int

    def __post_init__(self) -> None:
        value = _finite(self.value, field="value")
        lower = _finite(self.ci_lower, field="ci_lower")
        upper = _finite(self.ci_upper, field="ci_upper")
        if lower > upper:
            raise ValidationFailure(
                "ci_lower cannot exceed ci_upper",
                {"field": "ci_lower/ci_upper", "ci_lower": lower, "ci_upper": upper},
            )
        if not lower - _INTERVAL_TOLERANCE <= value <= upper + _INTERVAL_TOLERANCE:
            raise ValidationFailure(
                "the point estimate must lie inside its confidence interval",
                {"field": "value", "value": value, "ci_lower": lower, "ci_upper": upper},
            )
        if isinstance(self.n, bool) or not isinstance(self.n, int):
            raise ValidationFailure(
                "n must be an integer",
                {"field": "n", "value_type": type(self.n).__name__},
            )
        if self.n < 1:
            raise ValidationFailure("n must be >= 1", {"field": "n", "value": self.n})
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "ci_lower", lower)
        object.__setattr__(self, "ci_upper", upper)

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON-ready mapping."""
        return {
            "value": float(self.value),
            "ci_lower": float(self.ci_lower),
            "ci_upper": float(self.ci_upper),
            "n": int(self.n),
        }


@dataclass(frozen=True, slots=True)
class AdapterResult:
    """Same-split evidence for one adapter-family control.

    The benchmark suite fits the probe and the baselines; adapter fitting across two models belongs
    to the experiment runner. This record carries the identity adapter control (B4) measured on the
    benchmark's own test split, so the report does not have to guess whether a mapping helped.

    Attributes:
        adapter_type: Family label (``identity`` today; the field is open for the runner's rows).
        applicable: Whether the family is defined for this pair of widths.
        parameter_count: Stored scalar count; ``0`` for the parameter-free identity map.
        n_test: Number of held-out rows.
        r2_test: Held-out coefficient of determination, or ``None`` when not applicable.
        mse_test: Held-out mean squared error, or ``None`` when not applicable.
        cosine_test: Held-out mean row cosine, or ``None`` when not applicable.
        baseline_identity_r2: The identity baseline this family is compared with.
        baseline_delta: ``r2_test`` minus the identity baseline.
        notes: Reason, caveat or the error code that made the family not applicable.
    """

    adapter_type: str
    applicable: bool
    parameter_count: int
    n_test: int
    r2_test: float | None
    mse_test: float | None
    cosine_test: float | None
    baseline_identity_r2: float | None
    baseline_delta: float | None
    notes: str

    def __post_init__(self) -> None:
        _require_non_empty(self.adapter_type, field="adapter_type")
        if isinstance(self.parameter_count, bool) or not isinstance(self.parameter_count, int):
            raise ValidationFailure(
                "parameter_count must be an integer",
                {"field": "parameter_count", "value_type": type(self.parameter_count).__name__},
            )
        if self.parameter_count < 0:
            raise ValidationFailure(
                "parameter_count must be >= 0",
                {"field": "parameter_count", "value": self.parameter_count},
            )
        if isinstance(self.n_test, bool) or not isinstance(self.n_test, int):
            raise ValidationFailure(
                "n_test must be an integer",
                {"field": "n_test", "value_type": type(self.n_test).__name__},
            )
        if self.n_test < 0:
            raise ValidationFailure(
                "n_test must be >= 0",
                {"field": "n_test", "value": self.n_test},
            )
        _require_str(self.notes, field="notes")
        if not isinstance(self.applicable, bool):
            raise ValidationFailure(
                "applicable must be a boolean",
                {"field": "applicable", "value_type": type(self.applicable).__name__},
            )
        metric_fields = (
            "r2_test",
            "mse_test",
            "cosine_test",
            "baseline_identity_r2",
            "baseline_delta",
        )
        for name in metric_fields:
            value = getattr(self, name)
            if value is not None:
                _finite(value, field=name)
        if not self.applicable:
            if any(
                getattr(self, name) is not None
                for name in ("r2_test", "mse_test", "cosine_test", "baseline_delta")
            ):
                raise ValidationFailure(
                    "a not-applicable adapter row must not carry metrics",
                    {"adapter_type": self.adapter_type},
                )
            return
        if self.r2_test is None or self.mse_test is None or self.cosine_test is None:
            raise ValidationFailure(
                "an applicable adapter row must report r2_test, mse_test and cosine_test",
                {"adapter_type": self.adapter_type},
            )

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping."""
        return {
            "adapter_type": self.adapter_type,
            "applicable": bool(self.applicable),
            "parameter_count": int(self.parameter_count),
            "n_test": int(self.n_test),
            "r2_test": None if self.r2_test is None else float(self.r2_test),
            "mse_test": None if self.mse_test is None else float(self.mse_test),
            "cosine_test": None if self.cosine_test is None else float(self.cosine_test),
            "baseline_identity_r2": (
                None if self.baseline_identity_r2 is None else float(self.baseline_identity_r2)
            ),
            "baseline_delta": (None if self.baseline_delta is None else float(self.baseline_delta)),
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Immutable configuration of one benchmark run.

    Attributes:
        dataset_name: Declared dataset: ``SPS-1``/``sps1`` or ``ByteCorp-1``/``bytecorp1``. The
            comparison is case-insensitive and hyphen-tolerant.
        seed: Non-negative seed used for dataset generation, the split and every bootstrap.
        target_fpr: Declared false-positive budget carried into downstream defense tasks.
        bootstrap_resamples: Number of percentile-bootstrap resamples per metric.
        confidence: Bootstrap coverage level, strictly inside ``(0, 1)``.
    """

    dataset_name: str
    seed: int
    target_fpr: float = 0.05
    bootstrap_resamples: int = 2000
    confidence: float = 0.95

    def __post_init__(self) -> None:
        _require_non_empty(self.dataset_name, field="dataset_name")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValidationFailure(
                "seed must be an integer",
                {"field": "seed", "value_type": type(self.seed).__name__},
            )
        if self.seed < 0 or self.seed > 2**63 - 1:
            raise ValidationFailure(
                "seed must lie in [0, 2**63 - 1]",
                {"field": "seed", "value": self.seed},
            )
        fpr = _finite(self.target_fpr, field="target_fpr")
        if not 0.0 < fpr < 1.0:
            raise ValidationFailure(
                "target_fpr must lie strictly inside (0, 1)",
                {"field": "target_fpr", "value": fpr},
            )
        if isinstance(self.bootstrap_resamples, bool) or not isinstance(
            self.bootstrap_resamples, int
        ):
            raise ValidationFailure(
                "bootstrap_resamples must be an integer",
                {
                    "field": "bootstrap_resamples",
                    "value_type": type(self.bootstrap_resamples).__name__,
                },
            )
        if not MIN_BOOTSTRAP_RESAMPLES <= self.bootstrap_resamples <= MAX_BOOTSTRAP_RESAMPLES:
            raise ValidationFailure(
                f"bootstrap_resamples must lie in [{MIN_BOOTSTRAP_RESAMPLES}, 1000000]",
                {"field": "bootstrap_resamples", "value": self.bootstrap_resamples},
            )
        coverage = _finite(self.confidence, field="confidence")
        if not 0.0 < coverage < 1.0:
            raise ValidationFailure(
                "confidence must lie strictly inside (0, 1)",
                {"field": "confidence", "value": coverage},
            )
        normalised = _normalise_dataset_name(self.dataset_name)
        object.__setattr__(self, "dataset_name", _DATASET_NAMES[normalised])
        object.__setattr__(self, "target_fpr", fpr)
        object.__setattr__(self, "confidence", coverage)

    @property
    def generator_key(self) -> str:
        """Normalised generator key (``sps1`` or ``bytecorp1``)."""
        return _normalise_dataset_name(self.dataset_name)


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """One completed benchmark run.

    Attributes:
        run_id: UUIDv7-derived identifier of this run.
        dataset_hash: Canonical SHA-256 identity of the generated dataset.
        metrics: Every reported metric with its CI and ``n``.
        baselines: B1-B6 rows on the same split and seed, in the baseline matrix's stable order.
        adapter_results: Same-split adapter-family control rows (B4 identity today).
        calibration: Full ten-bin ECE result behind ``metrics['probe_ece']``.
        verdict: H3 verdict under the documented rule.
        warnings: Non-fatal, named caveats (``UNDERPOWERED_CELL``, ``B3_B4_NOT_APPLICABLE`` ...).
        started_at: Timezone-aware UTC start instant.
        finished_at: Timezone-aware UTC finish instant.
    """

    run_id: str
    dataset_hash: str
    metrics: Mapping[str, MetricValue]
    baselines: tuple[BaselineResult, ...]
    adapter_results: tuple[AdapterResult, ...]
    calibration: ECEResult
    verdict: Verdict
    warnings: tuple[str, ...]
    started_at: datetime
    finished_at: datetime

    def __post_init__(self) -> None:  # noqa: PLR0912 - one branch per validated field is clearer
        if not isinstance(self.run_id, str) or not _RUN_ID_PATTERN.fullmatch(self.run_id):
            raise ValidationFailure(
                "run_id must be a UUIDv7 string",
                {"field": "run_id", "value": self.run_id},
            )
        if not isinstance(self.dataset_hash, str) or not _SHA256_PATTERN.fullmatch(
            self.dataset_hash
        ):
            raise ValidationFailure(
                "dataset_hash must be a lowercase SHA-256 hex digest",
                {"field": "dataset_hash", "value": self.dataset_hash},
            )
        if not isinstance(self.metrics, Mapping) or not self.metrics:
            raise ValidationFailure("metrics must be a non-empty mapping", {"field": "metrics"})
        frozen_metrics: dict[str, MetricValue] = {}
        for name, metric in self.metrics.items():
            _require_non_empty(name, field="metrics key")
            if not isinstance(metric, MetricValue):
                raise ValidationFailure(
                    "every metric must be a MetricValue",
                    {"field": f"metrics[{name}]", "value_type": type(metric).__name__},
                )
            frozen_metrics[name] = metric
        if not isinstance(self.calibration, ECEResult):
            raise ValidationFailure(
                "calibration must be an ECEResult",
                {"field": "calibration", "value_type": type(self.calibration).__name__},
            )
        if self.verdict not in _VALID_VERDICTS:
            raise ValidationFailure(
                "verdict must be SUPPORTED, REFUTED or UNDERPOWERED",
                {"field": "verdict", "value": self.verdict},
            )
        baselines = tuple(self.baselines)
        for row in baselines:
            if not isinstance(row, BaselineResult):
                raise ValidationFailure(
                    "every baseline must be a BaselineResult",
                    {"field": "baselines", "value_type": type(row).__name__},
                )
        adapters = tuple(self.adapter_results)
        for adapter_row in adapters:
            if not isinstance(adapter_row, AdapterResult):
                raise ValidationFailure(
                    "every adapter result must be an AdapterResult",
                    {"field": "adapter_results", "value_type": type(adapter_row).__name__},
                )
        warnings = tuple(self.warnings)
        for warning in warnings:
            _require_non_empty(warning, field="warnings entry")
        started = _aware(self.started_at, field="started_at")
        finished = _aware(self.finished_at, field="finished_at")
        if finished < started:
            raise ValidationFailure(
                "finished_at cannot precede started_at",
                {"started_at": started.isoformat(), "finished_at": finished.isoformat()},
            )
        object.__setattr__(self, "metrics", MappingProxyType(frozen_metrics))
        object.__setattr__(self, "baselines", baselines)
        object.__setattr__(self, "adapter_results", adapters)
        object.__setattr__(self, "warnings", warnings)
        object.__setattr__(self, "started_at", started)
        object.__setattr__(self, "finished_at", finished)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping, with timestamps in ISO-8601 form."""
        return {
            "run_id": self.run_id,
            "dataset_hash": self.dataset_hash,
            "metrics": {name: metric.as_dict() for name, metric in self.metrics.items()},
            "baselines": [
                {
                    "name": row.name,
                    "task": row.task,
                    "metric": row.metric,
                    "value": None if row.value is None else float(row.value),
                    "n_train": int(row.n_train),
                    "n_test": int(row.n_test),
                    "seed": int(row.seed),
                    "applicable": bool(row.applicable),
                    "notes": row.notes,
                }
                for row in self.baselines
            ],
            "adapter_results": [row.as_dict() for row in self.adapter_results],
            "calibration": self.calibration.as_dict(),
            "verdict": self.verdict,
            "warnings": list(self.warnings),
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat(),
        }


def run_benchmark(
    features: npt.ArrayLike,
    labels: Sequence[str],
    cfg: BenchmarkConfig,
    *,
    target_features: npt.ArrayLike | None = None,
    random_init_config: str | None = None,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    run_id: str | None = None,
    clock: Clock | None = None,
) -> BenchmarkResult:
    """Run the decoder benchmark against every mandatory baseline on one split.

    The caller supplies the latent features; this function does not capture, synthesise or impute
    them. The generated dataset supplies only the raw payload bytes for the B2/B6 surface baselines
    and the canonical ``dataset_hash`` recorded with the result.

    Args:
        features: Source feature matrix ``[n, d]`` with one row per dataset item.
        labels: One non-empty string label per row, in dataset order.
        cfg: Immutable benchmark configuration.
        target_features: Optional destination matrix for B3/B4. Without it those controls are
            reported as ``NOT_APPLICABLE`` rather than faked with ``identity(X, X)``.
        random_init_config: Optional local ``config.json``/model directory for the B1 random-init
            control. B1 is slow and is omitted unless the caller asks for it explicitly.
        test_fraction: Fraction of rows reserved for the held-out cell; default ``0.30``.
        run_id: Pre-allocated run identifier (the API allocates one before returning ``202``).
        clock: Injectable UTC clock; defaults to :class:`~john_connor.core.clock.SystemClock`.

    Returns:
        A validated :class:`BenchmarkResult` whose metrics are deterministic for ``(features,
        labels, cfg, test_fraction)``.

    Raises:
        ValidationFailure: Shapes, labels, configuration, split or parameters are invalid.
        BaselineUnavailableError: B1 was requested but its local configuration is unavailable.
    """
    if not isinstance(cfg, BenchmarkConfig):
        raise ValidationFailure(
            "cfg must be a BenchmarkConfig",
            {"argument": "cfg", "value_type": type(cfg).__name__},
        )
    matrix = as_float_matrix(features, name="features")
    rows = int(matrix.shape[0])
    if rows > MAX_BENCHMARK_ROWS:
        raise ValidationFailure(
            f"features exceed the {MAX_BENCHMARK_ROWS}-row benchmark ceiling",
            {"field": "features", "rows": rows, "max_rows": MAX_BENCHMARK_ROWS},
        )
    normalised_labels = _normalise_labels(labels, expected=rows)
    dataset = _generate_dataset(cfg)
    items = dataset.items
    if len(items) != rows:
        raise ValidationFailure(
            "features and labels must cover every generated dataset item",
            {
                "field": "features",
                "rows": rows,
                "dataset_items": len(items),
                "dataset": dataset.manifest.name,
            },
        )
    fraction = _require_test_fraction(test_fraction)
    train_index, test_index = _stratified_split(normalised_labels, cfg.seed, fraction)
    started = _clock(clock).now()

    destination: FloatMatrix | None = None
    if target_features is not None:
        destination = as_float_matrix(target_features, name="target_features")
        if int(destination.shape[0]) != rows:
            raise ValidationFailure(
                "target_features must have the same number of rows as features",
                {
                    "field": "target_features",
                    "rows": int(destination.shape[0]),
                    "expected": rows,
                },
            )

    baseline_rows = run_baseline_matrix(
        items,
        matrix,
        normalised_labels,
        train_index.tolist(),
        test_index.tolist(),
        cfg.seed,
        target_features=destination,
        random_init_config=random_init_config,
    )

    probe_metrics, probe_top1_correct, evaluation = _evaluate_probe(
        matrix,
        normalised_labels,
        train_index,
        test_index,
        cfg,
    )
    control_vectors = _control_correctness(
        matrix=matrix,
        items=items,
        labels=normalised_labels,
        train_index=train_index,
        test_index=test_index,
        seed=cfg.seed,
    )
    b2_correct = control_vectors["b2"]
    delta = _paired_metric(
        probe_top1_correct,
        b2_correct,
        cfg,
        seed_offset=_SEED_OFFSET_DELTA,
    )
    metrics: dict[str, MetricValue] = {
        "probe_top1": probe_metrics["probe_top1"],
        "probe_top5": probe_metrics["probe_top5"],
        "probe_mrr": probe_metrics["probe_mrr"],
        "probe_ece": probe_metrics["probe_ece"],
        "b2_byte_ngram_top1": _single_metric(b2_correct, cfg, seed_offset=_SEED_OFFSET_B2),
        "b5_nearest_centroid_top1": _single_metric(
            control_vectors["b5"], cfg, seed_offset=_SEED_OFFSET_B5
        ),
        "b6_shuffled_labels_nearest_centroid_top1": _single_metric(
            control_vectors["b6_centroid"], cfg, seed_offset=_SEED_OFFSET_B6_CENTROID
        ),
        "b6_shuffled_labels_naive_bayes_top1": _single_metric(
            control_vectors["b6_naive_bayes"], cfg, seed_offset=_SEED_OFFSET_B6_NB
        ),
        "transfer_accuracy_delta": delta,
    }

    best_name, best_correct = _best_latent_baseline(control_vectors)
    metrics["transfer_accuracy_delta_vs_best"] = _paired_metric(
        probe_top1_correct,
        best_correct,
        cfg,
        seed_offset=_SEED_OFFSET_DELTA_BEST,
    )

    warnings = _warnings(
        dataset=dataset,
        train_index=train_index,
        test_index=test_index,
        labels=normalised_labels,
        baseline_rows=baseline_rows,
        control_vectors=control_vectors,
        delta=delta,
        target_supplied=destination is not None,
        best_baseline_name=best_name,
    )
    verdict = _h3_verdict(delta, n_test=int(test_index.size), warnings=warnings)
    adapter_results = _adapter_results(baseline_rows, n_test=int(test_index.size))
    finished = _clock(clock).now()
    resolved_run_id = _require_run_id(run_id) if run_id is not None else str(uuid7(_clock(clock)))

    return BenchmarkResult(
        run_id=resolved_run_id,
        dataset_hash=dataset.manifest.dataset_hash,
        metrics=metrics,
        baselines=tuple(baseline_rows),
        adapter_results=adapter_results,
        calibration=evaluation.calibration,
        verdict=verdict,
        warnings=tuple(warnings),
        started_at=started,
        finished_at=finished,
    )


# --------------------------------------------------------------------------------------
# Metric computation
# --------------------------------------------------------------------------------------


def _evaluate_probe(
    matrix: FloatMatrix,
    labels: tuple[str, ...],
    train_index: npt.NDArray[np.int64],
    test_index: npt.NDArray[np.int64],
    cfg: BenchmarkConfig,
) -> tuple[dict[str, MetricValue], npt.NDArray[np.float64], DecoderEvaluation]:
    """Fit the ridge probe and return its intervals, per-instance top-1 vector and evaluation."""
    classes, encoded = _encode_labels(labels)
    probe = RidgeProbe(seed=cfg.seed)
    probe.fit(matrix[train_index], encoded[train_index])
    evaluation = evaluate_decoder(probe, matrix[test_index], encoded[test_index])
    if probe.classes_ != tuple(classes):
        raise ValidationFailure(
            "probe classes disagree with the encoded label set",
            {"field": "classes"},
        )

    probabilities = probe.predict_proba(matrix[test_index])
    ranked = probe.predict_topk(matrix[test_index], k=min(5, len(classes)))
    targets = encoded[test_index]
    top1_vector = np.empty(targets.size, dtype=np.float64)
    top5_vector = np.empty(targets.size, dtype=np.float64)
    reciprocal = np.empty(targets.size, dtype=np.float64)
    for row, target in enumerate(targets):
        ranked_labels = [int(position) for position in ranked[row]]
        top1_vector[row] = 1.0 if ranked_labels and ranked_labels[0] == int(target) else 0.0
        top5_vector[row] = 1.0 if int(target) in ranked_labels else 0.0
        reciprocal[row] = (
            1.0 / (ranked_labels.index(int(target)) + 1) if int(target) in ranked_labels else 0.0
        )

    top1_metric = _single_metric(top1_vector, cfg, seed_offset=_SEED_OFFSET_TOP1)
    top5_metric = _single_metric(top5_vector, cfg, seed_offset=_SEED_OFFSET_TOP5)
    mrr_metric = _single_metric(reciprocal, cfg, seed_offset=_SEED_OFFSET_MRR)
    if abs(top1_metric.value - evaluation.top1) > _AGREEMENT_TOLERANCE:
        raise ValidationFailure(
            "top-1 interval and decoder evaluation disagree",
            {"field": "probe_top1", "interval": top1_metric.value, "decoder": evaluation.top1},
        )
    if abs(top5_metric.value - evaluation.top5) > _AGREEMENT_TOLERANCE:
        raise ValidationFailure(
            "top-5 interval and decoder evaluation disagree",
            {"field": "probe_top5", "interval": top5_metric.value, "decoder": evaluation.top5},
        )
    if abs(mrr_metric.value - evaluation.mrr) > _AGREEMENT_TOLERANCE:
        raise ValidationFailure(
            "MRR interval and decoder evaluation disagree",
            {"field": "probe_mrr", "interval": mrr_metric.value, "decoder": evaluation.mrr},
        )

    confidence = probabilities.max(axis=1)
    ece_metric = _ece_metric(
        confidence,
        top1_vector,
        cfg,
        seed_offset=_SEED_OFFSET_ECE,
    )
    if abs(ece_metric.value - evaluation.ece) > _AGREEMENT_TOLERANCE:
        raise ValidationFailure(
            "ECE interval and decoder evaluation disagree",
            {"field": "probe_ece", "interval": ece_metric.value, "decoder": evaluation.ece},
        )
    metrics = {
        "probe_top1": top1_metric,
        "probe_top5": top5_metric,
        "probe_mrr": mrr_metric,
        "probe_ece": ece_metric,
    }
    return metrics, np.ascontiguousarray(top1_vector, dtype=np.float64), evaluation


def _control_correctness(
    *,
    matrix: FloatMatrix,
    items: Sequence[DatasetItem],
    labels: tuple[str, ...],
    train_index: npt.NDArray[np.int64],
    test_index: npt.NDArray[np.int64],
    seed: int,
) -> dict[str, npt.NDArray[np.float64]]:
    """Return per-instance correctness for B2, B5, B6 and the probe's top-1 baseline vector."""
    payloads = tuple(item.payload for item in items)
    train_labels = [labels[int(index)] for index in train_index]
    test_labels = [labels[int(index)] for index in test_index]
    train_payloads = [payloads[int(index)] for index in train_index]
    test_payloads = [payloads[int(index)] for index in test_index]

    b2 = byte_ngram_naive_bayes(
        train_payloads,
        train_labels,
        test_payloads,
        test_labels,
    )
    b2_correct = _correctness(b2.predictions, test_labels)

    b5 = nearest_centroid(
        matrix[train_index],
        train_labels,
        matrix[test_index],
        test_labels,
    )
    b5_correct = _correctness(b5.predictions, test_labels)

    permuted = tuple(str(item) for item in shuffled_labels(labels, seed))
    shuffled_train = [permuted[int(index)] for index in train_index]
    shuffled_test = [permuted[int(index)] for index in test_index]
    b6_centroid = shuffled_label_control(
        matrix,
        labels,
        train_index.tolist(),
        test_index.tolist(),
        seed,
    )
    b6_centroid_correct = _correctness(b6_centroid.predictions, shuffled_test)
    b6_nb = byte_ngram_naive_bayes(
        train_payloads,
        shuffled_train,
        test_payloads,
        shuffled_test,
    )
    b6_nb_correct = _correctness(b6_nb.predictions, shuffled_test)
    return {
        "b2": b2_correct,
        "b5": b5_correct,
        "b6_centroid": b6_centroid_correct,
        "b6_naive_bayes": b6_nb_correct,
    }


def _single_metric(
    values: npt.ArrayLike,
    cfg: BenchmarkConfig,
    *,
    seed_offset: int,
) -> MetricValue:
    """Return the percentile-bootstrap interval for the mean of ``values``."""
    sample = np.asarray(values, dtype=np.float64, copy=False)
    if sample.ndim != 1 or sample.size < MIN_METRIC_SAMPLES:
        raise ValidationFailure(
            "a bootstrap metric requires at least two per-instance values",
            {"field": "values", "size": int(sample.size)},
        )
    interval = bootstrap_ci(
        sample,
        n_resamples=cfg.bootstrap_resamples,
        confidence=cfg.confidence,
        seed=cfg.seed + seed_offset,
    )
    return MetricValue(
        value=interval.estimate,
        ci_lower=interval.lower,
        ci_upper=interval.upper,
        n=int(sample.size),
    )


def _paired_metric(
    first: npt.ArrayLike,
    second: npt.ArrayLike,
    cfg: BenchmarkConfig,
    *,
    seed_offset: int,
) -> MetricValue:
    """Return the paired percentile-bootstrap interval for ``first - second``."""
    left = np.asarray(first, dtype=np.float64, copy=False)
    right = np.asarray(second, dtype=np.float64, copy=False)
    if left.shape != right.shape or left.ndim != 1 or left.size < MIN_METRIC_SAMPLES:
        raise ValidationFailure(
            "a paired metric requires two aligned per-instance vectors",
            {"field": "first/second", "left": list(left.shape), "right": list(right.shape)},
        )
    interval = paired_bootstrap_ci(
        left,
        right,
        n_resamples=cfg.bootstrap_resamples,
        confidence=cfg.confidence,
        seed=cfg.seed + seed_offset,
    )
    return MetricValue(
        value=interval.estimate,
        ci_lower=interval.lower,
        ci_upper=interval.upper,
        n=int(left.size),
    )


def _ece_metric(
    confidence: npt.NDArray[np.float64],
    correct: npt.NDArray[np.float64],
    cfg: BenchmarkConfig,
    *,
    seed_offset: int,
) -> MetricValue:
    """Return ECE with an instance-resampled percentile-bootstrap interval."""
    if (
        confidence.shape != correct.shape
        or confidence.ndim != 1
        or confidence.size < MIN_METRIC_SAMPLES
    ):
        raise ValidationFailure(
            "ECE requires aligned per-instance confidence and correctness vectors",
            {
                "field": "confidence/correct",
                "confidence": list(confidence.shape),
                "correct": list(correct.shape),
            },
        )
    point = ece(confidence, correct, DEFAULT_BINS).ece
    rng = np.random.default_rng(cfg.seed + seed_offset)
    n = int(confidence.size)
    estimates = np.empty(cfg.bootstrap_resamples, dtype=np.float64)
    for index in range(cfg.bootstrap_resamples):
        sample = rng.integers(0, n, size=n)
        estimates[index] = ece(confidence[sample], correct[sample], DEFAULT_BINS).ece
    tail = (1.0 - cfg.confidence) / 2.0
    lower = float(np.quantile(estimates, tail))
    upper = float(np.quantile(estimates, 1.0 - tail))
    return MetricValue(value=float(point), ci_lower=lower, ci_upper=upper, n=n)


def _best_latent_baseline(
    vectors: Mapping[str, npt.NDArray[np.float64]],
) -> tuple[str, npt.NDArray[np.float64]]:
    """Return the strongest B2/B5 latent baseline and its per-instance correctness."""
    candidates = {
        "b2": vectors["b2"],
        "b5": vectors["b5"],
    }
    name = max(candidates, key=lambda key: float(np.asarray(candidates[key]).mean()))
    return name, np.asarray(candidates[name], dtype=np.float64, copy=True)


def _correctness(
    predictions: Sequence[str],
    targets: Sequence[str],
) -> npt.NDArray[np.float64]:
    """Return a ``0/1`` correctness vector for aligned prediction and target sequences."""
    if len(predictions) != len(targets):
        raise ValidationFailure(
            "predictions and targets must have the same length",
            {
                "field": "predictions/targets",
                "predictions": len(predictions),
                "targets": len(targets),
            },
        )
    return np.asarray(
        [
            1.0 if prediction == target else 0.0
            for prediction, target in zip(predictions, targets, strict=True)
        ],
        dtype=np.float64,
    )


# --------------------------------------------------------------------------------------
# Split and verdict
# --------------------------------------------------------------------------------------


def _stratified_split(
    labels: Sequence[str],
    seed: int,
    test_fraction: float,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return deterministic, instance-disjoint, class-stratified train/test indices.

    Every class with at least two instances contributes at least one row to each side, so a probe
    never has to predict a class it never saw and a test cell never silently loses a class. Ties are
    irrelevant: the generator is seeded and classes are visited in sorted order.

    Raises:
        ValidationFailure: The sample is too small, a class is unusable, or the split is degenerate.
    """
    total = len(labels)
    if total < MIN_METRIC_SAMPLES:
        raise ValidationFailure(
            "a benchmark split requires at least two rows",
            {"field": "labels", "rows": total},
        )
    fraction = _require_test_fraction(test_fraction)
    rng = np.random.default_rng(seed)
    classes = sorted(set(labels))
    train: list[int] = []
    test: list[int] = []
    for class_name in classes:
        members = [index for index, label in enumerate(labels) if label == class_name]
        order = [int(position) for position in rng.permutation(len(members))]
        shuffled = [members[position] for position in order]
        if len(shuffled) < MIN_METRIC_SAMPLES:
            # A singleton class cannot be split; keeping it in train is the only leak-free option.
            train.extend(shuffled)
            continue
        n_test = max(1, min(len(shuffled) - 1, round(len(shuffled) * fraction)))
        test.extend(shuffled[:n_test])
        train.extend(shuffled[n_test:])
    if len(train) < MIN_METRIC_SAMPLES or len(test) < MIN_METRIC_SAMPLES:
        raise ValidationFailure(
            "the stratified split produced a degenerate train or test cell",
            {"field": "split", "train": len(train), "test": len(test)},
        )
    return (
        np.ascontiguousarray(sorted(train), dtype=np.int64),
        np.ascontiguousarray(sorted(test), dtype=np.int64),
    )


def _h3_verdict(
    delta: MetricValue,
    *,
    n_test: int,
    warnings: list[str],
) -> Verdict:
    """Apply the pre-registered H3 decision rule and append its caveats to ``warnings``."""
    if n_test < H3_MIN_TEST_ITEMS:
        warnings.append(
            f"UNDERPOWERED_CELL: n_test={n_test} < {H3_MIN_TEST_ITEMS} (protocol section 10)"
        )
        return "UNDERPOWERED"
    if delta.ci_lower > 0.0 and delta.value >= H3_MIN_GAIN:
        if delta.value < H3_TARGET_GAIN:
            warnings.append(
                "H3_DELTA_BELOW_PREREGISTERED_0.10: "
                f"delta={delta.value:.4f} in [{H3_MIN_GAIN}, {H3_TARGET_GAIN})"
            )
        return "SUPPORTED"
    return "REFUTED"


def _warnings(
    *,
    dataset: Dataset,
    train_index: npt.NDArray[np.int64],
    test_index: npt.NDArray[np.int64],
    labels: tuple[str, ...],
    baseline_rows: Sequence[BaselineResult],
    control_vectors: Mapping[str, npt.NDArray[np.float64]],
    delta: MetricValue,
    target_supplied: bool,
    best_baseline_name: str,
) -> list[str]:
    """Return the named, non-fatal caveats attached to this run."""
    warnings: list[str] = []
    if not target_supplied:
        warnings.append("B3_B4_NOT_APPLICABLE: target_features not supplied")
    train_classes = {labels[int(index)] for index in train_index}
    test_classes = {labels[int(index)] for index in test_index}
    missing_test = sorted(train_classes - test_classes)
    if missing_test:
        warnings.append(f"CLASS_ABSENT_FROM_TEST: {','.join(missing_test)}")
    extra_test = sorted(test_classes - train_classes)
    if extra_test:
        warnings.append(f"CLASS_ABSENT_FROM_TRAIN: {','.join(extra_test)}")
    chance = 1.0 / max(1, len(set(labels)))
    b6_centroid = float(np.asarray(control_vectors["b6_centroid"]).mean())
    b6_nb = float(np.asarray(control_vectors["b6_naive_bayes"]).mean())
    if b6_centroid > chance + 0.15:
        warnings.append(
            f"POSSIBLE_LABEL_LEAKAGE: B6 nearest-centroid accuracy={b6_centroid:.4f} "
            f"(chance={chance:.4f})"
        )
    if b6_nb > chance + 0.15:
        warnings.append(
            f"POSSIBLE_LABEL_LEAKAGE: B6 naive-Bayes accuracy={b6_nb:.4f} (chance={chance:.4f})"
        )
    if delta.value < H3_MIN_GAIN and delta.ci_lower <= 0.0:
        warnings.append(
            "H3_BELOW_FALSIFICATION_FLOOR: "
            f"delta={delta.value:.4f} < {H3_MIN_GAIN} and CI includes 0"
        )
    b4_rows = [row for row in baseline_rows if row.name == B4_NAME]
    if b4_rows and not any(row.applicable for row in b4_rows):
        warnings.append("B4_IDENTITY_NOT_APPLICABLE: destination width differs or is missing")
    warnings.append(f"BEST_LATENT_BASELINE: {best_baseline_name}")
    if dataset.manifest.name not in _DATASET_NAMES.values():  # pragma: no cover - guarded earlier
        warnings.append(f"UNRECOGNISED_DATASET: {dataset.manifest.name}")
    return warnings


def _adapter_results(
    baseline_rows: Sequence[BaselineResult],
    *,
    n_test: int,
) -> tuple[AdapterResult, ...]:
    """Project the B4 identity rows into the adapter-evidence view.

    The benchmark itself does not fit cross-model adapters; the experiment runner owns that step
    (``JC-092``) because it needs both captured spaces. What the suite can report on its own split
    is the identity adapter control, and it reports it rather than an empty placeholder.
    """
    r2_row = next(
        (row for row in baseline_rows if row.name == B4_NAME and row.metric == "r2_reconstruction"),
        None,
    )
    mse_row = next(
        (
            row
            for row in baseline_rows
            if row.name == B4_NAME and row.metric == "reconstruction_mse"
        ),
        None,
    )
    cosine_row = next(
        (row for row in baseline_rows if row.name == B4_NAME and row.metric == "cosine_alignment"),
        None,
    )
    if r2_row is None:
        return ()
    applicable = bool(r2_row.applicable)
    return (
        AdapterResult(
            adapter_type="identity",
            applicable=applicable,
            parameter_count=0,
            n_test=n_test,
            r2_test=r2_row.value if applicable else None,
            mse_test=mse_row.value if applicable and mse_row is not None else None,
            cosine_test=cosine_row.value if applicable and cosine_row is not None else None,
            baseline_identity_r2=r2_row.value if applicable else None,
            baseline_delta=0.0 if applicable else None,
            notes=r2_row.notes or "B4 identity adapter control",
        ),
    )


# --------------------------------------------------------------------------------------
# Dataset and boundary validation
# --------------------------------------------------------------------------------------


def _generate_dataset(cfg: BenchmarkConfig) -> Dataset:
    """Generate the configured dataset from its canonical seeded generator."""
    key = cfg.generator_key
    if key == "sps1":
        return generate_sps1(cfg.seed)
    if key == "bytecorp1":
        return generate_bytecorp1(cfg.seed)
    raise ValidationFailure(  # pragma: no cover - normalisation closes the set
        "unsupported dataset name",
        {"field": "dataset_name", "value": cfg.dataset_name},
    )


def _normalise_dataset_name(value: str) -> str:
    """Return the canonical generator key for a dataset spelling."""
    _require_non_empty(value, field="dataset_name")
    key = value.strip().lower().replace("_", "-")
    try:
        return _DATASET_GENERATORS[key]
    except KeyError:
        raise ValidationFailure(
            "dataset_name must be SPS-1 or ByteCorp-1",
            {"field": "dataset_name", "value": value, "supported": ["SPS-1", "ByteCorp-1"]},
        ) from None


def _normalise_labels(labels: Sequence[str], *, expected: int) -> tuple[str, ...]:
    """Validate and normalise a label sequence."""
    if isinstance(labels, (str, bytes)):
        raise ValidationFailure(
            "labels must be a sequence of strings, not a single string",
            {"field": "labels", "value_type": type(labels).__name__},
        )
    resolved = tuple(labels)
    if len(resolved) != expected:
        raise ValidationFailure(
            "labels must contain one entry per feature row",
            {"field": "labels", "labels": len(resolved), "rows": expected},
        )
    if len(set(resolved)) < MIN_DISTINCT_LABELS:
        raise ValidationFailure(
            "a classification benchmark requires at least two distinct labels",
            {"field": "labels", "distinct": len(set(resolved))},
        )
    for index, label in enumerate(resolved):
        if not isinstance(label, str):
            raise ValidationFailure(
                "every label must be a string",
                {"field": f"labels[{index}]", "value_type": type(label).__name__},
            )
        _require_non_empty(label, field=f"labels[{index}]")
        if len(label) > MAX_LABEL_LENGTH:
            raise ValidationFailure(
                f"labels must be at most {MAX_LABEL_LENGTH} characters",
                {"field": f"labels[{index}]", "length": len(label)},
            )
    return resolved


def _encode_labels(labels: Sequence[str]) -> tuple[tuple[int, ...], npt.NDArray[np.int64]]:
    """Map sorted unique labels to ``0..k-1`` and return ``(class_indices, encoded)``.

    The class labels exposed to the probe are the integer codes themselves; the original string
    vocabulary stays outside the model so a probe never has to know a family name.
    """
    vocabulary = tuple(sorted(set(labels)))
    mapping = {label: index for index, label in enumerate(vocabulary)}
    encoded = np.asarray([mapping[label] for label in labels], dtype=np.int64)
    return tuple(range(len(vocabulary))), encoded


def _require_test_fraction(value: float) -> float:
    """Validate the held-out fraction."""
    fraction = _finite(value, field="test_fraction")
    if not 0.0 < fraction < 1.0:
        raise ValidationFailure(
            "test_fraction must lie strictly inside (0, 1)",
            {"field": "test_fraction", "value": fraction},
        )
    return fraction


def _require_run_id(value: str) -> str:
    """Validate a caller-allocated run identifier."""
    if not isinstance(value, str) or not _RUN_ID_PATTERN.fullmatch(value):
        raise ValidationFailure(
            "run_id must be a UUIDv7 string",
            {"field": "run_id", "value": value},
        )
    return value


def _clock(value: Clock | None) -> Clock:
    """Return the injected clock or the production system clock."""
    return SystemClock() if value is None else value


# --------------------------------------------------------------------------------------
# Small validation helpers
# --------------------------------------------------------------------------------------


def _finite(value: object, *, field: str) -> float:
    """Return ``value`` as a finite float or raise :class:`ValidationFailure`."""
    if isinstance(value, bool):
        raise ValidationFailure(
            f"{field} must be a real number, not a boolean",
            {"field": field, "value_type": "bool"},
        )
    try:
        resolved = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"{field} must be a real number",
            {"field": field, "value_type": type(value).__name__},
        ) from exc
    if not np.isfinite(resolved):
        raise ValidationFailure(f"{field} must be finite", {"field": field, "value": resolved})
    return resolved


def _aware(value: object, *, field: str) -> datetime:
    """Return a timezone-aware datetime or raise."""
    if not isinstance(value, datetime):
        raise ValidationFailure(
            f"{field} must be a datetime",
            {"field": field, "value_type": type(value).__name__},
        )
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValidationFailure(
            f"{field} must be timezone-aware",
            {"field": field, "value": value.isoformat()},
        )
    return value


def _require_non_empty(value: object, *, field: str) -> str:
    """Require a non-empty, non-whitespace string."""
    if not isinstance(value, str):
        raise ValidationFailure(
            f"{field} must be a string",
            {"field": field, "value_type": type(value).__name__},
        )
    if not value.strip():
        raise ValidationFailure(f"{field} must be non-empty", {"field": field})
    return value


def _require_str(value: object, *, field: str) -> str:
    """Require a string (empty allowed for notes)."""
    if not isinstance(value, str):
        raise ValidationFailure(
            f"{field} must be a string",
            {"field": field, "value_type": type(value).__name__},
        )
    return value
