"""Baselines B1-B6 for the latent-transfer benchmark (``RESEARCH_PROTOCOL.md`` section 8).

What this module is
-------------------
A result that does not beat its baseline is a null result (protocol section 8), so every baseline
here is a first-class, typed measurement - not a stub and not a fallback. Each baseline answers one
specific objection:

=======  =========================  ======================================================
Id       Baseline                   Objection it answers
=======  =========================  ======================================================
B1       random-init model          "Did training do anything at all?"
B2       byte 3-gram naive Bayes    "Can you do it without latents, from raw bytes?"
B3       dimension permutation      "Is it the geometry, or just the marginals?"
B4       identity adapter           "Does any mapping help?"
B5       nearest centroid           "Is a learned mapping needed at all?"
B6       shuffled labels            "Is the probe learning signal or leakage?"
=======  =========================  ======================================================

Shared discipline
-----------------
* **Same split, same seed, same n.** :func:`run_baseline_matrix` takes one explicit train/test
  index partition and one seed and reports both on every :class:`BaselineResult`, so a baseline can
  never silently be evaluated on a different subset than the method it controls.
* **No fabricated values.** When a baseline is not applicable (B4 with mismatched widths, or B4
  without a destination matrix) its value is ``None`` and the reason is stated in ``notes``. A
  missing number is ``NOT_APPLICABLE``, never ``0.0``.
* **Determinism.** Every stochastic baseline takes its seed explicitly and uses
  ``numpy.random.default_rng(seed)``. Two calls with the same arguments return the same bytes in
  the same process, and the same seeds across processes.
* **Native implementation.** B2 and B5 are plain NumPy: no scikit-learn, no SciPy statistical
  shortcut that would hide the formula. The naive-Bayes likelihood is multinomial with add-alpha
  smoothing in log space; the nearest-centroid rule uses squared Euclidean distance.

B1 cost and contract (slow, opt-in)
-----------------------------------
B1 builds a fresh ``Qwen2MoeForCausalLM`` from a local ``config.json`` with seeded random weights,
runs the byte tokenizer and the mean-pooling capture path on the supplied items, and returns
``[n_items, hidden_size]`` float32 features. The Stage-1 configuration is 2.6 M parameters at
``hidden_size = 64``; on the verified CPU host that is roughly 0.1 s and about 10 MiB for a
four-item control, which is why its tests carry ``@pytest.mark.slow`` and skip when the local
artifact is absent. The model is constructed with ``local_files_only=True``, no download and no
network access, and is discarded before the function returns. If ``torch``/``transformers`` or
the declared architecture is unavailable, :class:`BaselineUnavailableError` is raised: this
function never substitutes a different baseline, because a substituted control is a fabricated
control.

Epistemic scope
---------------
These baselines are controls, not findings. A high B5 accuracy on clean features says only that the
classes are separable in that space; it does not say that a latent channel is a language, nor that
a decoded category is the sender's intended meaning (protocol section 1).
"""

# ``X``/``Y``/``X_train``/``y_train`` are the notation fixed by ``RESEARCH_PROTOCOL.md`` section 8
# and by ``SPEC.md`` AC-19; renaming them would break traceability to the pre-registered design.
# ruff: noqa: N803

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from john_connor.benchmarks.datasets import DatasetItem
from john_connor.core.errors import JCError, ResourceLimitError, ValidationFailure
from john_connor.instrumentation.positions import PositionStrategy, select_positions
from john_connor.instrumentation.tokenizer import JCByteTokenizer
from john_connor.models.provider import MAX_SEQUENCE_LENGTH
from john_connor.representations.algebra import (
    MIN_SAMPLES,
    ZERO_NORM_EPS,
    FloatMatrix,
    as_float_matrix,
    pairwise_euclidean,
)

__all__ = [
    "B1_NAME",
    "B2_NAME",
    "B3_NAME",
    "B4_NAME",
    "B5_NAME",
    "B6_NAIVE_BAYES_NAME",
    "B6_NEAREST_CENTROID_NAME",
    "DEFAULT_ALPHA",
    "DEFAULT_NGRAM_ORDER",
    "DEFAULT_TORCH_THREADS",
    "MAX_NGRAM_VOCABULARY",
    "MAX_PAYLOAD_BYTES",
    "NOTE_CONSTANT_TARGET",
    "NOTE_DIM_MISMATCH",
    "NOTE_TARGET_MISSING",
    "BaselineItem",
    "BaselineResult",
    "BaselineTask",
    "BaselineUnavailableError",
    "IdentityMappingResult",
    "Label",
    "NaiveBayesResult",
    "NearestCentroidResult",
    "RandomInitFeatures",
    "apply_dimension_permutation",
    "byte_ngram_naive_bayes",
    "dimension_permutation",
    "identity_mapping",
    "nearest_centroid",
    "permuted_dimensions",
    "random_init_features",
    "run_baseline_matrix",
    "shuffled_label_control",
    "shuffled_labels",
]

#: Protocol order 3-gram baseline (``RESEARCH_PROTOCOL.md`` section 8, B2).
DEFAULT_NGRAM_ORDER: Final[int] = 3

#: Add-alpha smoothing for the multinomial naive Bayes (documented default: one pseudo-count).
DEFAULT_ALPHA: Final[float] = 1.0

#: Ceiling on the observed 3-gram vocabulary; exceeding it is a resource error, not a silent drop.
MAX_NGRAM_VOCABULARY: Final[int] = 262_144

#: Ceiling on one payload's byte length. The protocol fixes 12 bytes; this bound rejects a caller
#: that hands the benchmark an oversized external blob before any n-gram or token allocation.
MAX_PAYLOAD_BYTES: Final[int] = 4096

#: Fixed intra-op thread count for the B1 random-init forward pass (protocol section 5).
DEFAULT_TORCH_THREADS: Final[int] = 4

#: Independent-label controls are reported under these stable names.
B1_NAME: Final[str] = "B1_random_init"
B2_NAME: Final[str] = "B2_byte_ngram_naive_bayes"
B3_NAME: Final[str] = "B3_permuted_dimensions"
B4_NAME: Final[str] = "B4_identity"
B5_NAME: Final[str] = "B5_nearest_centroid"
B6_NEAREST_CENTROID_NAME: Final[str] = "B6_shuffled_labels_nearest_centroid"
B6_NAIVE_BAYES_NAME: Final[str] = "B6_shuffled_labels_naive_bayes"

#: Reason codes carried in ``BaselineResult.notes`` (stable, asserted by the test suite).
NOTE_DIM_MISMATCH: Final[str] = "DIM_MISMATCH"
NOTE_TARGET_MISSING: Final[str] = "TARGET_FEATURES_MISSING"
NOTE_CONSTANT_TARGET: Final[str] = "R2_UNDEFINED_CONSTANT_TARGET"

#: A label may be a string or an integer; both are normalised to a stable class name.
type Label = str | int

#: A baseline item is either a dataset item, raw payload bytes, or the text form of a payload.
type BaselineItem = DatasetItem | bytes | bytearray | memoryview | str

#: The three task families a baseline row can belong to.
type BaselineTask = Literal["classification", "reconstruction", "control"]

#: Accepted seed range, shared with the dataset generators.
_MAX_SEED: Final[int] = 2**63 - 1

#: Upper bound on ``torch_threads``; the platform profile uses four.
_MAX_TORCH_THREADS: Final[int] = 64

#: Rank of a samples-by-features matrix.
_MATRIX_RANK: Final[int] = 2

#: Rank of a hidden-state tensor, ``[batch, sequence, hidden]``.
_HIDDEN_RANK: Final[int] = 3

#: Offline contract forced before any hub-aware import (SPEC NFR-01/NFR-04).
_OFFLINE_ENVIRONMENT: Final[Mapping[str, str]] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
}

#: The only architecture family a B1 control can be built from in Stage 1.
_RANDOM_INIT_MODEL_TYPE: Final[str] = "qwen2_moe"


class BaselineUnavailableError(JCError):
    """A baseline could not be computed on this host and must not be substituted.

    Raised by :func:`random_init_features` when the backend runtime, the local configuration or the
    declared architecture is missing. The alternative - silently returning features from another
    model or another baseline - would be a fabricated control, which the protocol forbids.
    """

    code = "jc.baseline.unavailable"
    http_status = 422
    title = "Baseline Unavailable"


@dataclass(frozen=True, slots=True)
class BaselineResult:
    """One baseline measurement on one explicit split.

    Attributes:
        name: Stable baseline identifier (:data:`B1_NAME` .. :data:`B6_NAIVE_BAYES_NAME`).
        task: Task family the metric belongs to.
        metric: Metric name as reported in the run's metric JSON.
        value: Measured value, or ``None`` exactly when ``applicable`` is ``False``.
        n_train: Number of training instances used by this baseline.
        n_test: Number of evaluation instances used by this baseline.
        seed: Run seed that produced the measurement.
        applicable: Whether the baseline is defined for this data.
        notes: Reason, configuration detail or caveat; empty when there is nothing to add.
    """

    name: str
    task: BaselineTask
    metric: str
    value: float | None
    n_train: int
    n_test: int
    seed: int
    applicable: bool
    notes: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, field="name")
        if self.task not in ("classification", "reconstruction", "control"):
            raise ValidationFailure(
                "task must be classification, reconstruction or control",
                {"field": "task", "value": self.task},
            )
        _require_non_empty_str(self.metric, field="metric")
        _require_seed(self.seed)
        if not isinstance(self.notes, str):
            raise ValidationFailure(
                "notes must be a string",
                {"field": "notes", "value_type": type(self.notes).__name__},
            )
        if not isinstance(self.applicable, bool):
            raise ValidationFailure(
                "applicable must be a bool",
                {"field": "applicable", "value_type": type(self.applicable).__name__},
            )
        _require_int(self.n_train, field="n_train", minimum=0)
        n_test = _require_int(self.n_test, field="n_test", minimum=0)
        if n_test < 1:
            raise ValidationFailure(
                "a baseline row must be evaluated on at least one test instance",
                {"field": "n_test", "value": n_test},
            )
        if not self.applicable:
            if self.value is not None:
                raise ValidationFailure(
                    "a not-applicable baseline must not carry a value",
                    {"field": "value", "name": self.name, "value": self.value},
                )
            return
        if self.value is None:
            raise ValidationFailure(
                "an applicable baseline must carry a value",
                {"field": "value", "name": self.name},
            )
        _require_finite_float(self.value, field="value")


@dataclass(frozen=True, slots=True)
class NaiveBayesResult:
    """Outcome of :func:`byte_ngram_naive_bayes`.

    Attributes:
        accuracy: Fraction of test payloads whose predicted class equals the supplied label.
        classes: Class names in canonical (sorted) order; the posterior columns follow it.
        predictions: Predicted class per test payload, in test order.
        posterior: Normalised posterior probabilities, shape ``[n_test, n_classes]``, read-only.
        n_train: Number of training payloads.
        n_test: Number of test payloads.
        alpha: Add-alpha smoothing constant actually used.
        ngram_order: Byte n-gram order actually used.
        vocabulary_size: Number of distinct n-grams observed in training.
        unseen_test_labels: Test labels that never appeared in training (counted as errors).
    """

    accuracy: float
    classes: tuple[str, ...]
    predictions: tuple[str, ...]
    posterior: FloatMatrix
    n_train: int
    n_test: int
    alpha: float
    ngram_order: int
    vocabulary_size: int
    unseen_test_labels: int

    def __post_init__(self) -> None:
        accuracy = _require_unit_interval(self.accuracy, field="accuracy")
        classes = _require_class_tuple(self.classes, field="classes")
        n_test = _require_int(self.n_test, field="n_test", minimum=1)
        _require_int(self.n_train, field="n_train", minimum=1)
        if len(self.predictions) != n_test:
            raise ValidationFailure(
                "predictions must contain one entry per test payload",
                {"field": "predictions", "predictions": len(self.predictions), "n_test": n_test},
            )
        for index, prediction in enumerate(self.predictions):
            if prediction not in classes:
                raise ValidationFailure(
                    "every prediction must be a known class",
                    {"field": "predictions", "index": index, "prediction": prediction},
                )
        posterior = _require_probability_matrix(
            self.posterior,
            rows=n_test,
            columns=len(classes),
            field="posterior",
        )
        alpha = _require_positive_float(self.alpha, field="alpha")
        order = _require_int(self.ngram_order, field="ngram_order", minimum=1)
        vocabulary_size = _require_int(self.vocabulary_size, field="vocabulary_size", minimum=1)
        unseen = _require_int(self.unseen_test_labels, field="unseen_test_labels", minimum=0)
        if unseen > n_test:
            raise ValidationFailure(
                "unseen_test_labels cannot exceed n_test",
                {"field": "unseen_test_labels", "value": unseen, "n_test": n_test},
            )
        object.__setattr__(self, "accuracy", accuracy)
        object.__setattr__(self, "classes", classes)
        object.__setattr__(self, "posterior", posterior)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "ngram_order", order)
        object.__setattr__(self, "vocabulary_size", vocabulary_size)
        object.__setattr__(self, "unseen_test_labels", unseen)

    @property
    def mean_posterior(self) -> tuple[float, ...]:
        """Mean posterior probability per class across the test payloads."""
        means = np.asarray(self.posterior, dtype=np.float64).mean(axis=0)
        return tuple(float(value) for value in means)


@dataclass(frozen=True, slots=True)
class NearestCentroidResult:
    """Outcome of :func:`nearest_centroid`.

    Attributes:
        accuracy: Fraction of test instances assigned their true class.
        classes: Class names in canonical (sorted) order; centroid rows follow it.
        predictions: Predicted class per test instance, in test order.
        centroids: Class centroids in feature space, shape ``[n_classes, n_features]``.
        n_train: Number of training instances.
        n_test: Number of test instances.
        unseen_test_labels: Test labels absent from training (counted as errors).
    """

    accuracy: float
    classes: tuple[str, ...]
    predictions: tuple[str, ...]
    centroids: FloatMatrix
    n_train: int
    n_test: int
    unseen_test_labels: int

    def __post_init__(self) -> None:
        accuracy = _require_unit_interval(self.accuracy, field="accuracy")
        classes = _require_class_tuple(self.classes, field="classes")
        n_test = _require_int(self.n_test, field="n_test", minimum=1)
        _require_int(self.n_train, field="n_train", minimum=1)
        if len(self.predictions) != n_test:
            raise ValidationFailure(
                "predictions must contain one entry per test instance",
                {"field": "predictions", "predictions": len(self.predictions), "n_test": n_test},
            )
        if not isinstance(self.centroids, np.ndarray):
            raise ValidationFailure(
                "centroids must be a numpy array",
                {"field": "centroids", "value_type": type(self.centroids).__name__},
            )
        centroids = np.array(self.centroids, dtype=np.float64, copy=True, order="C")
        if centroids.ndim != _MATRIX_RANK:
            raise ValidationFailure(
                "centroids must be a two-dimensional matrix",
                {"field": "centroids", "ndim": int(centroids.ndim)},
            )
        if centroids.shape[0] != len(classes) or centroids.shape[1] < 1:
            raise ValidationFailure(
                "centroids must be shaped [n_classes, n_features]",
                {"field": "centroids", "shape": list(centroids.shape)},
            )
        if not bool(np.isfinite(centroids).all()):
            raise ValidationFailure("centroids must be finite", {"field": "centroids"})
        centroids.setflags(write=False)
        unseen = _require_int(self.unseen_test_labels, field="unseen_test_labels", minimum=0)
        if unseen > n_test:
            raise ValidationFailure(
                "unseen_test_labels cannot exceed n_test",
                {"field": "unseen_test_labels", "value": unseen, "n_test": n_test},
            )
        object.__setattr__(self, "accuracy", accuracy)
        object.__setattr__(self, "classes", classes)
        object.__setattr__(self, "centroids", centroids)
        object.__setattr__(self, "unseen_test_labels", unseen)


@dataclass(frozen=True, slots=True)
class IdentityMappingResult:
    """Outcome of :func:`identity_mapping` (protocol M-04, M-08, M-09).

    ``applicable`` is ``False`` only for a width mismatch, in which case every metric is ``None``
    and ``notes`` is :data:`NOTE_DIM_MISMATCH`. ``r2`` can be ``None`` on an applicable pair when
    the destination has zero variance (R^2 is undefined); the note then reads
    :data:`NOTE_CONSTANT_TARGET`.
    """

    applicable: bool
    notes: str
    r2: float | None
    mse: float | None
    cosine_alignment: float | None
    n: int
    source_dim: int
    target_dim: int

    def __post_init__(self) -> None:
        if not isinstance(self.notes, str):
            raise ValidationFailure(
                "notes must be a string",
                {"field": "notes", "value_type": type(self.notes).__name__},
            )
        n = _require_int(self.n, field="n", minimum=MIN_SAMPLES)
        source_dim = _require_int(self.source_dim, field="source_dim", minimum=1)
        target_dim = _require_int(self.target_dim, field="target_dim", minimum=1)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "source_dim", source_dim)
        object.__setattr__(self, "target_dim", target_dim)
        if not self.applicable:
            filled = [self.r2, self.mse, self.cosine_alignment]
            if any(value is not None for value in filled):
                raise ValidationFailure(
                    "a not-applicable identity mapping must not carry metrics",
                    {"field": "r2/mse/cosine_alignment"},
                )
            return
        if source_dim != target_dim:
            raise ValidationFailure(
                "an applicable identity mapping requires equal widths",
                {"source_dim": source_dim, "target_dim": target_dim},
            )
        if self.mse is None or self.cosine_alignment is None:
            raise ValidationFailure(
                "an applicable identity mapping must report mse and cosine alignment",
                {"field": "mse/cosine_alignment"},
            )
        _require_finite_float(self.mse, field="mse", minimum=0.0)
        _require_finite_float(self.cosine_alignment, field="cosine_alignment")
        if self.r2 is not None:
            _require_finite_float(self.r2, field="r2")


@dataclass(frozen=True, slots=True)
class RandomInitFeatures:
    """Features captured from a freshly constructed, randomly initialized model (B1).

    Attributes:
        values: Read-only ``[n_items, hidden_size]`` float32 features on the mean-pool path.
        seed: Seed applied before construction; identical seeds reproduce identical weights.
        n_items: Number of captured items.
        hidden_size: Hidden width measured from the configuration.
        num_layers: Declared transformer layer count.
        layer: Hidden-state index captured (``0`` is the embedding output, ``num_layers`` the last).
        strategy: Position strategy applied by the positions module's ``select_positions``.
        parameter_count: Parameter count of the discarded model.
        config_path: Local configuration path the model was built from.
    """

    values: NDArray[np.float32]
    seed: int
    n_items: int
    hidden_size: int
    num_layers: int
    layer: int
    strategy: PositionStrategy
    parameter_count: int
    config_path: str

    def __post_init__(self) -> None:
        seed = _require_seed(self.seed)
        if not isinstance(self.values, np.ndarray):
            raise ValidationFailure(
                "values must be a numpy array",
                {"field": "values", "value_type": type(self.values).__name__},
            )
        values = np.array(self.values, dtype=np.float32, copy=True, order="C")
        if values.ndim != _MATRIX_RANK:
            raise ValidationFailure(
                "values must be shaped [n_items, hidden_size]",
                {"field": "values", "ndim": int(values.ndim)},
            )
        n_items = _require_int(self.n_items, field="n_items", minimum=1)
        hidden_size = _require_int(self.hidden_size, field="hidden_size", minimum=1)
        if values.shape != (n_items, hidden_size):
            raise ValidationFailure(
                "values shape disagrees with n_items/hidden_size",
                {"field": "values", "shape": list(values.shape)},
            )
        if not bool(np.isfinite(values).all()):
            raise ValidationFailure("random-init features must be finite", {"field": "values"})
        num_layers = _require_int(self.num_layers, field="num_layers", minimum=1)
        layer = _require_int(self.layer, field="layer", minimum=0)
        if layer > num_layers:
            raise ValidationFailure(
                "layer must be at most num_layers",
                {"field": "layer", "value": layer, "num_layers": num_layers},
            )
        if not isinstance(self.strategy, PositionStrategy):
            raise ValidationFailure(
                "strategy must be a PositionStrategy",
                {"field": "strategy", "value_type": type(self.strategy).__name__},
            )
        parameter_count = _require_int(self.parameter_count, field="parameter_count", minimum=1)
        _require_non_empty_str(self.config_path, field="config_path")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "num_layers", num_layers)
        object.__setattr__(self, "layer", layer)
        object.__setattr__(self, "parameter_count", parameter_count)


# --------------------------------------------------------------------------------------
# B2 - byte n-gram multinomial naive Bayes
# --------------------------------------------------------------------------------------


def byte_ngram_naive_bayes(
    train_payloads: Sequence[bytes],
    train_labels: Sequence[Label],
    test_payloads: Sequence[bytes],
    test_labels: Sequence[Label],
    *,
    alpha: float = DEFAULT_ALPHA,
    ngram_order: int = DEFAULT_NGRAM_ORDER,
) -> NaiveBayesResult:
    """Fit and evaluate the B2 surface baseline over raw payload bytes.

    Model: multinomial naive Bayes over byte n-grams (order 3 by default), likelihood
    ``P(gram | class) = (count + alpha) / (tokens_in_class + alpha * |V|)`` in log space, prior
    ``P(class) = n_class / n_train``. ``|V|`` is the vocabulary observed in *training* only; a test
    n-gram never seen in training contributes no likelihood term (the standard open-vocabulary
    treatment) but is still reflected in the reported ``vocabulary_size``.

    Determinism: the vocabulary is sorted, class order is sorted, and the arg-max tie-break is the
    first class in that order; no RNG is involved.

    Args:
        train_payloads: Training payloads, one per instance.
        train_labels: Training labels (``str`` or ``int``) aligned with ``train_payloads``.
        test_payloads: Evaluation payloads.
        test_labels: Evaluation labels aligned with ``test_payloads``.
        alpha: Add-alpha smoothing constant, finite and strictly positive.
        ngram_order: Byte n-gram order, at least 1. Payloads shorter than the order are rejected.

    Returns:
        A :class:`NaiveBayesResult` with accuracy, per-test posteriors and per-class probabilities.

    Raises:
        ValidationFailure: Payloads/labels are malformed, lengths disagree, or a payload is shorter
            than the n-gram order.
        ResourceLimitError: The training vocabulary exceeds :data:`MAX_NGRAM_VOCABULARY`.
    """
    order = _require_int(ngram_order, field="ngram_order", minimum=1)
    smoothing = _require_positive_float(alpha, field="alpha")
    train_bytes = _require_payload_sequence(train_payloads, field="train_payloads", order=order)
    test_bytes = _require_payload_sequence(test_payloads, field="test_payloads", order=order)
    train_norm = _normalize_labels(train_labels, field="train_labels")
    test_norm = _normalize_labels(test_labels, field="test_labels")
    if len(train_bytes) != len(train_norm):
        raise ValidationFailure(
            "train_payloads and train_labels must have the same length",
            {"field": "train_payloads", "payloads": len(train_bytes), "labels": len(train_norm)},
        )
    if len(test_bytes) != len(test_norm):
        raise ValidationFailure(
            "test_payloads and test_labels must have the same length",
            {"field": "test_payloads", "payloads": len(test_bytes), "labels": len(test_norm)},
        )
    if not train_bytes:
        raise ValidationFailure(
            "training requires at least one payload",
            {"field": "train_payloads", "length": 0},
        )
    if not test_bytes:
        raise ValidationFailure(
            "evaluation requires at least one payload",
            {"field": "test_payloads", "length": 0},
        )

    classes, train_class_index = _class_index(train_norm, field="train_labels")
    observed: set[bytes] = set()
    for payload in train_bytes:
        observed.update(_grams(payload, order))
    if not observed:
        raise ValidationFailure(
            "training payloads produced no n-grams",
            {"field": "train_payloads", "ngram_order": order},
        )
    if len(observed) > MAX_NGRAM_VOCABULARY:
        raise ResourceLimitError(
            "the training n-gram vocabulary exceeds the configured ceiling",
            {
                "field": "vocabulary",
                "size": len(observed),
                "max_ngram_vocabulary": MAX_NGRAM_VOCABULARY,
                "reason": "NGRAM_VOCABULARY_LIMIT_EXCEEDED",
            },
        )
    vocabulary = tuple(sorted(observed))
    gram_index = {gram: position for position, gram in enumerate(vocabulary)}

    counts = np.zeros((len(classes), len(vocabulary)), dtype=np.float64)
    for payload, class_id in zip(train_bytes, train_class_index, strict=True):
        for gram in _grams(payload, order):
            counts[int(class_id), gram_index[gram]] += 1.0
    class_tokens = counts.sum(axis=1)
    class_counts = np.bincount(train_class_index, minlength=len(classes)).astype(np.float64)
    log_likelihood = (
        np.log(counts + smoothing)
        - np.log(class_tokens + smoothing * float(len(vocabulary)))[:, np.newaxis]
    )
    log_prior = np.log(class_counts / class_counts.sum())

    scores = np.tile(log_prior, (len(test_bytes), 1))
    for row, payload in enumerate(test_bytes):
        for gram in _grams(payload, order):
            position = gram_index.get(gram)
            if position is not None:
                scores[row] += log_likelihood[:, position]
    posterior = _softmax_rows(scores)
    predictions = tuple(classes[int(index)] for index in np.argmax(scores, axis=1))
    known_classes = set(classes)
    correct = sum(
        1 for prediction, actual in zip(predictions, test_norm, strict=True) if prediction == actual
    )
    unseen = sum(1 for actual in test_norm if actual not in known_classes)
    return NaiveBayesResult(
        accuracy=correct / len(test_norm),
        classes=classes,
        predictions=predictions,
        posterior=posterior,
        n_train=len(train_bytes),
        n_test=len(test_bytes),
        alpha=smoothing,
        ngram_order=order,
        vocabulary_size=len(vocabulary),
        unseen_test_labels=unseen,
    )


# --------------------------------------------------------------------------------------
# B3 - fixed dimension permutation
# --------------------------------------------------------------------------------------


def dimension_permutation(n_features: int, seed: int) -> NDArray[np.int64]:
    """Return the fixed column permutation :func:`permuted_dimensions` applies.

    The permutation depends only on ``(n_features, seed)``, which is what makes the B3 control
    reproducible across cells and processes.

    Raises:
        ValidationFailure: ``n_features`` is not a positive integer or ``seed`` is out of range.
    """
    width = _require_int(n_features, field="n_features", minimum=1)
    seed_value = _require_seed(seed)
    permutation = np.random.default_rng(seed_value).permutation(width)
    return np.ascontiguousarray(permutation, dtype=np.int64)


def apply_dimension_permutation(
    features: ArrayLike,
    permutation: Sequence[int] | NDArray[Any],
) -> FloatMatrix:
    """Return ``features[:, permutation]`` as an owned ``float64`` copy.

    The result never aliases ``features`` and is never a view: a caller cannot corrupt the source
    matrix by mutating the permuted control.

    Raises:
        ValidationFailure: ``features`` is not a finite matrix or ``permutation`` is not a
            permutation of ``0..n_features-1``.
    """
    matrix = as_float_matrix(features, name="features")
    width = int(matrix.shape[1])
    resolved = _require_permutation(permutation, width=width, field="permutation")
    permuted = np.array(matrix[:, resolved], dtype=np.float64, copy=True, order="C")
    return permuted


def permuted_dimensions(features: ArrayLike, seed: int) -> FloatMatrix:
    """Return the B3 control: a copy of ``features`` with its columns permuted by ``seed``.

    The permutation preserves the multiset of values per column (the marginals) and destroys the
    row-wise correspondence between dimensions, which is exactly the distinction the control needs
    to establish that an effect is geometric rather than a marginal artifact.

    Raises:
        ValidationFailure: ``features`` is not a finite matrix or ``seed`` is out of range.
    """
    matrix = as_float_matrix(features, name="features")
    permutation = dimension_permutation(int(matrix.shape[1]), seed)
    return apply_dimension_permutation(matrix, permutation)


# --------------------------------------------------------------------------------------
# B4 - identity mapping
# --------------------------------------------------------------------------------------


def identity_mapping(X: ArrayLike, Y: ArrayLike) -> IdentityMappingResult:
    """Evaluate the B4 control ``dst = src`` with an explicit dimension check.

    Metrics follow the protocol definitions: ``M-09`` ``R^2 = 1 - SS_res / SS_tot`` with
    ``SS_res = sum((Y - X)^2)`` and ``SS_tot`` computed around the destination column means;
    ``M-08`` ``MSE = mean((Y - X)^2)``; ``M-04`` the mean row cosine between ``X`` and ``Y``.
    Rows with a zero norm contribute ``0.0`` cosine and are counted in ``notes``, because cosine is
    undefined at the origin and silently reporting ``0.0`` without saying so would hide it.

    Args:
        X: Source matrix ``[n, src_dim]``.
        Y: Destination matrix ``[n, dst_dim]`` with the same row count.

    Returns:
        An :class:`IdentityMappingResult`. When ``src_dim != dst_dim`` it is not applicable, every
        metric is ``None`` and ``notes`` is :data:`NOTE_DIM_MISMATCH` - the protocol's mandated
        ``NOT_APPLICABLE`` verdict.

    Raises:
        ValidationFailure: Either operand is not a finite matrix, or the row counts differ.
    """
    source = as_float_matrix(X, name="X")
    destination = as_float_matrix(Y, name="Y")
    if source.shape[0] != destination.shape[0]:
        raise ValidationFailure(
            "identity mapping requires the same number of paired rows",
            {"field": "X/Y", "x_rows": int(source.shape[0]), "y_rows": int(destination.shape[0])},
        )
    source_dim = int(source.shape[1])
    target_dim = int(destination.shape[1])
    rows = int(source.shape[0])
    if source_dim != target_dim:
        return IdentityMappingResult(
            applicable=False,
            notes=NOTE_DIM_MISMATCH,
            r2=None,
            mse=None,
            cosine_alignment=None,
            n=rows,
            source_dim=source_dim,
            target_dim=target_dim,
        )

    residual = destination - source
    ss_res = float(np.square(residual).sum())
    ss_tot = float(np.square(destination - destination.mean(axis=0)).sum())
    mse = float(np.square(residual).mean())
    cosine, zero_norm_rows = _mean_row_cosine(source, destination)
    notes: list[str] = []
    r2: float | None
    if ss_tot > 0.0:
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = None
        notes.append(NOTE_CONSTANT_TARGET)
    if zero_norm_rows:
        notes.append(f"ZERO_NORM_ROWS={zero_norm_rows}")
    return IdentityMappingResult(
        applicable=True,
        notes="; ".join(notes),
        r2=r2,
        mse=mse,
        cosine_alignment=cosine,
        n=rows,
        source_dim=source_dim,
        target_dim=target_dim,
    )


# --------------------------------------------------------------------------------------
# B5 - nearest centroid
# --------------------------------------------------------------------------------------


def nearest_centroid(
    X_train: ArrayLike,
    y_train: Sequence[Label],
    X_test: ArrayLike,
    y_test: Sequence[Label],
) -> NearestCentroidResult:
    """Assign each test row to its nearest class centroid (B5, protocol section 8).

    The centroid of class ``c`` is the arithmetic mean of its training rows in the evaluated
    feature space. Assignment uses squared Euclidean distance. Ties are broken deterministically
    toward the first class in canonical (sorted) class order, which is also the column order of
    ``centroids``.

    Args:
        X_train: Training matrix ``[n_train, d]``.
        y_train: Training labels (``str`` or ``int``), ``n_train`` long.
        X_test: Test matrix ``[n_test, d]``.
        y_test: Test labels, ``n_test`` long.

    Returns:
        A :class:`NearestCentroidResult` with accuracy, predictions and centroids.

    Raises:
        ValidationFailure: Shapes and labels disagree, the widths differ, or a class has no rows.
    """
    train_matrix = as_float_matrix(X_train, name="X_train")
    test_matrix = as_float_matrix(X_test, name="X_test")
    if train_matrix.shape[1] != test_matrix.shape[1]:
        raise ValidationFailure(
            "nearest centroid requires equally wide train and test matrices",
            {
                "field": "X_train/X_test",
                "train_features": int(train_matrix.shape[1]),
                "test_features": int(test_matrix.shape[1]),
            },
        )
    train_norm = _normalize_labels(y_train, field="y_train")
    test_norm = _normalize_labels(y_test, field="y_test")
    if len(train_norm) != train_matrix.shape[0]:
        raise ValidationFailure(
            "y_train must contain one label per training row",
            {"field": "y_train", "labels": len(train_norm), "rows": int(train_matrix.shape[0])},
        )
    if len(test_norm) != test_matrix.shape[0]:
        raise ValidationFailure(
            "y_test must contain one label per test row",
            {"field": "y_test", "labels": len(test_norm), "rows": int(test_matrix.shape[0])},
        )

    classes, train_class_index = _class_index(train_norm, field="y_train")
    centroids = np.stack(
        [train_matrix[train_class_index == index].mean(axis=0) for index in range(len(classes))]
    )
    distances = pairwise_euclidean(test_matrix, centroids)
    predictions = tuple(classes[int(index)] for index in np.argmin(distances, axis=1))
    known_classes = set(classes)
    correct = sum(
        1 for prediction, actual in zip(predictions, test_norm, strict=True) if prediction == actual
    )
    unseen = sum(1 for actual in test_norm if actual not in known_classes)
    return NearestCentroidResult(
        accuracy=correct / len(test_norm),
        classes=classes,
        predictions=predictions,
        centroids=np.asarray(centroids, dtype=np.float64),
        n_train=len(train_norm),
        n_test=len(test_norm),
        unseen_test_labels=unseen,
    )


# --------------------------------------------------------------------------------------
# B6 - shuffled labels
# --------------------------------------------------------------------------------------


def shuffled_labels(y: Sequence[Label], seed: int) -> tuple[Label, ...]:
    """Return a deterministic permutation of ``y`` (B6 label-shuffle control).

    Only the order of the labels changes; the multiset is identical, so a probe that scores far
    above chance on the permuted labels is reading leakage rather than signal.

    Raises:
        ValidationFailure: ``y`` is not a label sequence or ``seed`` is out of range.
    """
    labels = _require_label_sequence(y, field="y")
    seed_value = _require_seed(seed)
    if len(labels) < MIN_SAMPLES:
        return labels
    order = np.random.default_rng(seed_value).permutation(len(labels))
    return tuple(labels[int(position)] for position in order)


def shuffled_label_control(
    features: ArrayLike,
    labels: Sequence[Label],
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    seed: int,
) -> NearestCentroidResult:
    """Evaluate B5 on globally permuted labels with the provided split.

    The labels are permuted first and split second, so the permutation cannot accidentally
    preserve a train/test association. Expected accuracy is chance (``1 / n_classes``).

    Raises:
        ValidationFailure: The feature/label/split shapes disagree or the seed is invalid.
    """
    matrix = as_float_matrix(features, name="features")
    normalized = _normalize_labels(labels, field="labels")
    if matrix.shape[0] != len(normalized):
        raise ValidationFailure(
            "features and labels must have the same number of rows",
            {"field": "features/labels", "rows": int(matrix.shape[0]), "labels": len(normalized)},
        )
    seed_value = _require_seed(seed)
    train = _require_indices(train_idx, total=int(matrix.shape[0]), field="train_idx")
    test = _require_indices(test_idx, total=int(matrix.shape[0]), field="test_idx")
    _reject_overlap(train, test)
    permuted = shuffled_labels(normalized, seed_value)
    return nearest_centroid(
        matrix[train],
        [permuted[int(index)] for index in train],
        matrix[test],
        [permuted[int(index)] for index in test],
    )


# --------------------------------------------------------------------------------------
# B1 - random-init model control
# --------------------------------------------------------------------------------------


def random_init_features(
    items: Sequence[BaselineItem],
    *,
    config_path: Path | str,
    seed: int,
    layer: int = -1,
    strategy: PositionStrategy | str = "mean",
    torch_threads: int = DEFAULT_TORCH_THREADS,
) -> RandomInitFeatures:
    """Capture features from a randomly initialized model with the Stage-1 capture path (B1).

    The control answers "did training do anything at all?" (protocol section 8): it builds
    ``Qwen2MoeForCausalLM(config)`` from a local ``config.json``, seeds ``torch`` with ``seed``
    *before* construction, tokenizes the items with ``JCByteTokenizer`` v1, runs one batch-1 forward
    per item with ``output_hidden_states=True``, and reduces the selected
    hidden state with :func:`~john_connor.instrumentation.positions.select_positions` - the same
    reduction the production capture path uses.

    Offline contract: ``HF_HUB_OFFLINE``/``TRANSFORMERS_OFFLINE`` are forced before the lazy
    ``transformers`` import, ``AutoConfig.from_pretrained`` is called with
    ``local_files_only=True`` and ``trust_remote_code=False``, and no weight file is ever read -
    only ``config.json``. ``torch`` and ``transformers`` are imported lazily so importing this
    module stays cheap, and the constructed model is discarded before returning.

    Cost, measured on the verified CPU host with the Stage-1 configuration (2,623,296 parameters,
    ``hidden_size = 64``, two layers): about 0.1 s and roughly 10 MiB for four 12-byte items.

    Args:
        items: Dataset items, raw payloads or text payloads. Raw payload bytes are mapped with the
            tokenizer's declared identity rule (``id == byte value``), which is why the same
            instrument applies to arbitrary bytes that no UTF-8 round-trip could represent.
        config_path: Local model directory or a ``config.json`` file. Never downloaded.
        seed: Seed applied to ``torch`` before constructing the model.
        layer: Hidden-state index to capture. ``-1`` (default) means the final layer; ``0`` is the
            embedding output.
        strategy: Position strategy; ``mean`` is the protocol's primary reduction.
        torch_threads: Fixed intra-op thread count, clamped to ``1..64``.

    Returns:
        A :class:`RandomInitFeatures` with read-only ``[n_items, hidden_size]`` float32 features.

    Raises:
        BaselineUnavailableError: ``torch``/``transformers`` are unavailable, the configuration is
            missing or does not declare ``qwen2_moe``, or construction/forward fails. The function
            never substitutes another baseline.
        ValidationFailure: The items, seed, layer, strategy or thread count are invalid.
        ResourceLimitError: An item exceeds the 512-token capture ceiling.
    """
    rows = _token_rows(items)
    seed_value = _require_seed(seed)
    threads = _require_bounded_int(
        torch_threads, field="torch_threads", minimum=1, maximum=_MAX_TORCH_THREADS
    )
    resolved_config = _resolve_config_path(config_path)
    # Reject an invalid position strategy before a 2.6M-parameter model is constructed.
    select_positions(np.zeros((1, 1, 1), dtype=np.float32), strategy)
    torch = _import_torch()
    transformers = _import_transformers()
    _enforce_offline_environment()

    config = _load_auto_config(transformers, resolved_config)
    model_type = getattr(config, "model_type", None)
    if model_type != _RANDOM_INIT_MODEL_TYPE:
        raise BaselineUnavailableError(
            "config.json does not declare the qwen2_moe architecture",
            {
                "reason": "UNSUPPORTED_ARCHITECTURE",
                "config_path": str(resolved_config),
                "model_type": repr(model_type),
                "supported": [_RANDOM_INIT_MODEL_TYPE],
            },
        )
    hidden_size = _require_config_positive_int(config, "hidden_size", config_path=resolved_config)
    num_layers = _require_config_positive_int(
        config, "num_hidden_layers", config_path=resolved_config
    )
    layer_index = num_layers if layer == -1 else _require_int(layer, field="layer", minimum=0)
    if layer_index > num_layers:
        raise ValidationFailure(
            "layer must be -1 or between 0 and the declared layer count",
            {"field": "layer", "value": layer, "num_layers": num_layers},
        )

    torch.set_num_threads(threads)
    torch.manual_seed(seed_value)
    model = _construct_random_init_model(transformers, config, config_path=resolved_config)
    try:
        parameter_count = int(sum(int(parameter.numel()) for parameter in model.parameters()))
        if parameter_count < 1:
            raise BaselineUnavailableError(
                "the randomly initialized model exposes no parameters",
                {"reason": "CONSTRUCTION_FAILED", "config_path": str(resolved_config)},
            )
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        values, resolved_strategy = _forward_mean_pooled(
            torch,
            model,
            rows,
            layer=layer_index,
            num_layers=num_layers,
            hidden_size=hidden_size,
            strategy=strategy,
            config_path=resolved_config,
        )
    finally:
        # The control is a throw-away model: no weights survive this call.
        del model

    return RandomInitFeatures(
        values=values,
        seed=seed_value,
        n_items=len(rows),
        hidden_size=hidden_size,
        num_layers=num_layers,
        layer=layer_index,
        strategy=resolved_strategy,
        parameter_count=parameter_count,
        config_path=str(resolved_config),
    )


# --------------------------------------------------------------------------------------
# Baseline matrix
# --------------------------------------------------------------------------------------


def run_baseline_matrix(  # noqa: PLR0917 - the protocol fixes this positional signature
    items: Sequence[BaselineItem],
    features: ArrayLike,
    labels: Sequence[Label],
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    seed: int,
    *,
    target_features: ArrayLike | None = None,
    random_init_config: Path | str | None = None,
    alpha: float = DEFAULT_ALPHA,
    ngram_order: int = DEFAULT_NGRAM_ORDER,
) -> list[BaselineResult]:
    """Run B2, B3, B4, B5 and B6 on one explicit split, and B1 when a config is supplied.

    Every row shares ``train_idx``/``test_idx``/``seed`` and reports ``n_train``/``n_test``, so the
    matrix cannot silently compare baselines on different subsets. B3 and B4 need a destination
    matrix: with ``target_features`` they evaluate ``features -> target_features`` (B3 after the
    fixed column permutation) on the test rows; without it both rows are reported as
    ``NOT_APPLICABLE`` / :data:`NOTE_TARGET_MISSING` rather than faked with ``identity(X, X)``.
    B1 needs ``random_init_config`` and is omitted otherwise.

    Row order is stable: B1 (optional), B2, B3 (permuted-dimension alignment), B4 (``r2``, ``mse``,
    ``cosine``), B5, B6 (nearest centroid, then naive Bayes).

    Args:
        items: Dataset items, raw payloads or text payloads, one per row of ``features``. B2 and B1
            consume the payload bytes.
        features: Source-side feature matrix ``[n, d]``.
        labels: Class labels (``str`` or ``int``), ``n`` long.
        train_idx: Training row indices.
        test_idx: Evaluation row indices.
        seed: Run seed, used by B2/B3/B5/B6 and by B1's construction.
        target_features: Optional destination-side matrix ``[n, d']`` for B4.
        random_init_config: Optional local model directory or ``config.json`` for B1.
        alpha: B2 add-alpha smoothing constant.
        ngram_order: B2 byte n-gram order.

    Returns:
        The baseline rows, in the stable order described above.

    Raises:
        ValidationFailure: The inputs disagree in shape, an index is out of range or duplicated,
            the split overlaps, or a parameter is invalid.
        BaselineUnavailableError: B1 was requested but the backend or architecture is unavailable.
    """
    matrix = as_float_matrix(features, name="features")
    rows = int(matrix.shape[0])
    normalized = _normalize_labels(labels, field="labels")
    if rows != len(normalized):
        raise ValidationFailure(
            "features and labels must have the same number of rows",
            {"field": "features/labels", "rows": rows, "labels": len(normalized)},
        )
    payloads = _payloads_from_items(items, expected=rows)
    seed_value = _require_seed(seed)
    train = _require_indices(train_idx, total=rows, field="train_idx")
    test = _require_indices(test_idx, total=rows, field="test_idx")
    _reject_overlap(train, test)
    smoothing = _require_positive_float(alpha, field="alpha")
    order = _require_int(ngram_order, field="ngram_order", minimum=1)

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

    train_labels = [normalized[int(index)] for index in train]
    test_labels = [normalized[int(index)] for index in test]
    train_payloads = [payloads[int(index)] for index in train]
    test_payloads = [payloads[int(index)] for index in test]
    results: list[BaselineResult] = []

    if random_init_config is not None:
        control = random_init_features(
            items,
            config_path=random_init_config,
            seed=seed_value,
            strategy="mean",
        )
        control_eval = nearest_centroid(
            control.values[train], train_labels, control.values[test], test_labels
        )
        results.append(
            BaselineResult(
                name=B1_NAME,
                task="classification",
                metric="nearest_centroid_accuracy",
                value=control_eval.accuracy,
                n_train=int(train.size),
                n_test=int(test.size),
                seed=seed_value,
                applicable=True,
                notes=(
                    f"random-init Qwen2MoE seed={seed_value}; hidden={control.hidden_size}; "
                    f"params={control.parameter_count}; layer={control.layer}; "
                    f"strategy={control.strategy.value}"
                ),
            )
        )

    naive_bayes = byte_ngram_naive_bayes(
        train_payloads,
        train_labels,
        test_payloads,
        test_labels,
        alpha=smoothing,
        ngram_order=order,
    )
    results.append(
        BaselineResult(
            name=B2_NAME,
            task="classification",
            metric="accuracy",
            value=naive_bayes.accuracy,
            n_train=int(train.size),
            n_test=int(test.size),
            seed=seed_value,
            applicable=True,
            notes=(
                f"byte {order}-gram multinomial NB, alpha={smoothing}; "
                f"vocabulary={naive_bayes.vocabulary_size}"
            ),
        )
    )

    results.append(
        _permuted_dimension_row(
            matrix=matrix,
            destination=destination,
            test=test,
            train_size=int(train.size),
            test_size=int(test.size),
            seed=seed_value,
        )
    )

    results.extend(
        _identity_rows(
            source=matrix,
            destination=destination,
            test=test,
            train_size=int(train.size),
            test_size=int(test.size),
            seed=seed_value,
        )
    )

    centroid = nearest_centroid(matrix[train], train_labels, matrix[test], test_labels)
    results.append(
        BaselineResult(
            name=B5_NAME,
            task="classification",
            metric="accuracy",
            value=centroid.accuracy,
            n_train=int(train.size),
            n_test=int(test.size),
            seed=seed_value,
            applicable=True,
            notes=f"class centroids in feature space; classes={len(centroid.classes)}",
        )
    )

    results.extend(
        _shuffled_label_rows(
            matrix=matrix,
            normalized=normalized,
            train=train,
            test=test,
            train_payloads=train_payloads,
            test_payloads=test_payloads,
            seed=seed_value,
            alpha=smoothing,
            order=order,
        )
    )
    return results


def _permuted_dimension_row(
    *,
    matrix: FloatMatrix,
    destination: FloatMatrix | None,
    test: NDArray[np.int64],
    train_size: int,
    test_size: int,
    seed: int,
) -> BaselineResult:
    """Build the B3 row: identity alignment after the fixed source-dimension permutation.

    A column permutation is an isometry, so a *within-space* nearest-centroid number would be
    identical to B5 by construction and could not control anything. The meaningful control is the
    cross-space one the protocol pre-registers: permute the source dimensions, keep the destination
    intact, and measure the alignment collapse. Without a destination matrix the row is reported as
    ``NOT_APPLICABLE``; it is never replaced with a same-space number.
    """
    notes = f"source dimensions permuted with seed={seed}"
    if destination is None:
        return BaselineResult(
            name=B3_NAME,
            task="control",
            metric="r2_reconstruction",
            value=None,
            n_train=train_size,
            n_test=test_size,
            seed=seed,
            applicable=False,
            notes=f"{notes}; {NOTE_TARGET_MISSING}",
        )
    permuted = permuted_dimensions(matrix, seed)
    identity = identity_mapping(permuted[test], destination[test])
    if identity.notes:
        notes = f"{notes}; {identity.notes}"
    applicable = identity.applicable and identity.r2 is not None
    return BaselineResult(
        name=B3_NAME,
        task="control",
        metric="r2_reconstruction",
        value=identity.r2,
        n_train=train_size,
        n_test=test_size,
        seed=seed,
        applicable=applicable,
        notes=notes,
    )


def _identity_rows(
    *,
    source: FloatMatrix,
    destination: FloatMatrix | None,
    test: NDArray[np.int64],
    train_size: int,
    test_size: int,
    seed: int,
) -> list[BaselineResult]:
    """Build the B4 rows: one ``NOT_APPLICABLE`` row or the three identity metrics."""
    if destination is None:
        return [
            BaselineResult(
                name=B4_NAME,
                task="reconstruction",
                metric="r2_reconstruction",
                value=None,
                n_train=train_size,
                n_test=test_size,
                seed=seed,
                applicable=False,
                notes=NOTE_TARGET_MISSING,
            )
        ]
    identity = identity_mapping(source[test], destination[test])
    identity_notes = (
        f"identity adapter on the test split; source_dim={identity.source_dim}; "
        f"target_dim={identity.target_dim}"
    )
    if identity.notes:
        identity_notes = f"{identity_notes}; {identity.notes}"
    r2_applicable = identity.applicable and identity.r2 is not None
    return [
        BaselineResult(
            name=B4_NAME,
            task="reconstruction",
            metric="r2_reconstruction",
            value=identity.r2,
            n_train=train_size,
            n_test=test_size,
            seed=seed,
            applicable=r2_applicable,
            notes=identity_notes,
        ),
        BaselineResult(
            name=B4_NAME,
            task="reconstruction",
            metric="reconstruction_mse",
            value=identity.mse,
            n_train=train_size,
            n_test=test_size,
            seed=seed,
            applicable=identity.applicable,
            notes=identity_notes,
        ),
        BaselineResult(
            name=B4_NAME,
            task="reconstruction",
            metric="cosine_alignment",
            value=identity.cosine_alignment,
            n_train=train_size,
            n_test=test_size,
            seed=seed,
            applicable=identity.applicable,
            notes=identity_notes,
        ),
    ]


def _shuffled_label_rows(
    *,
    matrix: FloatMatrix,
    normalized: tuple[str, ...],
    train: NDArray[np.int64],
    test: NDArray[np.int64],
    train_payloads: Sequence[bytes],
    test_payloads: Sequence[bytes],
    seed: int,
    alpha: float,
    order: int,
) -> list[BaselineResult]:
    """Build the two B6 rows: nearest centroid and naive Bayes on shuffled labels."""
    permuted = shuffled_labels(normalized, seed)
    shuffled_train = [permuted[int(index)] for index in train]
    shuffled_test = [permuted[int(index)] for index in test]
    centroid = nearest_centroid(matrix[train], shuffled_train, matrix[test], shuffled_test)
    naive_bayes = byte_ngram_naive_bayes(
        train_payloads,
        shuffled_train,
        test_payloads,
        shuffled_test,
        alpha=alpha,
        ngram_order=order,
    )
    return [
        BaselineResult(
            name=B6_NEAREST_CENTROID_NAME,
            task="control",
            metric="accuracy",
            value=centroid.accuracy,
            n_train=int(train.size),
            n_test=int(test.size),
            seed=seed,
            applicable=True,
            notes=(
                f"labels permuted with seed={seed}; expected near chance 1/{len(centroid.classes)}"
            ),
        ),
        BaselineResult(
            name=B6_NAIVE_BAYES_NAME,
            task="control",
            metric="accuracy",
            value=naive_bayes.accuracy,
            n_train=int(train.size),
            n_test=int(test.size),
            seed=seed,
            applicable=True,
            notes=(
                f"labels permuted with seed={seed}; expected near chance "
                f"1/{len(naive_bayes.classes)}"
            ),
        ),
    ]


# --------------------------------------------------------------------------------------
# B1 internals
# --------------------------------------------------------------------------------------


def _import_torch() -> Any:
    """Import ``torch`` lazily, after the offline environment is forced."""
    try:
        import torch  # noqa: PLC0415 - lazy import keeps this module importable without torch
    except Exception as exc:  # a missing backend is a typed baseline failure
        raise BaselineUnavailableError(
            "the torch runtime is unavailable in this environment",
            {"reason": "BACKEND_UNAVAILABLE", "exception": type(exc).__name__},
        ) from exc
    return torch


def _import_transformers() -> Any:
    """Import ``transformers`` lazily, after the offline environment is forced."""
    try:
        import transformers  # noqa: PLC0415 - lazy import after env hardening
    except Exception as exc:  # a missing backend is a typed baseline failure
        raise BaselineUnavailableError(
            "the transformers runtime is unavailable in this environment",
            {"reason": "BACKEND_UNAVAILABLE", "exception": type(exc).__name__},
        ) from exc
    return transformers


def _enforce_offline_environment() -> None:
    """Force the offline contract before any hub-aware import can happen."""
    for name, value in _OFFLINE_ENVIRONMENT.items():
        os.environ[name] = value


def _resolve_config_path(config_path: Path | str) -> Path:
    """Return the local configuration path, rejecting a missing or unresolved target."""
    try:
        resolved = Path(config_path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise BaselineUnavailableError(
            "the B1 configuration path does not exist or cannot be resolved",
            {"reason": "CONFIG_MISSING", "config_path": str(config_path)},
        ) from exc
    if not resolved.is_dir() and not resolved.is_file():
        raise BaselineUnavailableError(
            "the B1 configuration path is neither a directory nor a regular file",
            {"reason": "CONFIG_MISSING", "config_path": str(resolved)},
        )
    return resolved


def _load_auto_config(transformers: Any, config_path: Path) -> Any:
    """Load a local ``AutoConfig`` with ``local_files_only`` and no remote code."""
    try:
        return transformers.AutoConfig.from_pretrained(
            str(config_path),
            local_files_only=True,
            trust_remote_code=False,
        )
    except Exception as exc:
        raise BaselineUnavailableError(
            "the local model configuration could not be loaded",
            {
                "reason": "CONFIG_INVALID",
                "config_path": str(config_path),
                "exception": type(exc).__name__,
            },
        ) from exc


def _require_config_positive_int(config: Any, key: str, *, config_path: Path) -> int:
    """Read a positive integer field from the loaded configuration or fail with a typed error."""
    value = getattr(config, key, None)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BaselineUnavailableError(
            f"config.json field {key!r} must be a positive integer",
            {"reason": "CONFIG_INVALID", "config_path": str(config_path), "field": key},
        )
    return int(value)


def _construct_random_init_model(
    transformers: Any,
    config: Any,
    *,
    config_path: Path,
) -> Any:
    """Construct ``Qwen2MoeForCausalLM`` from an already-loaded configuration."""
    model_class = getattr(transformers, "Qwen2MoeForCausalLM", None)
    if model_class is None:
        raise BaselineUnavailableError(
            "the transformers runtime exposes no Qwen2MoeForCausalLM",
            {"reason": "ARCHITECTURE_UNAVAILABLE", "config_path": str(config_path)},
        )
    try:
        return model_class(config)
    except Exception as exc:
        raise BaselineUnavailableError(
            "the random-init model could not be constructed from the configuration",
            {
                "reason": "CONSTRUCTION_FAILED",
                "config_path": str(config_path),
                "exception": type(exc).__name__,
            },
        ) from exc


def _forward_mean_pooled(
    torch: Any,
    model: Any,
    rows: tuple[tuple[int, ...], ...],
    *,
    layer: int,
    num_layers: int,
    hidden_size: int,
    strategy: PositionStrategy | str,
    config_path: Path,
) -> tuple[NDArray[np.float32], PositionStrategy]:
    """Run one batch-1 forward per row and reduce the selected hidden state."""
    pooled: list[NDArray[np.float32]] = []
    resolved: PositionStrategy | None = None
    with torch.inference_mode():
        for row in rows:
            tensor = torch.tensor([list(row)], dtype=torch.int64)
            try:
                output = model(
                    input_ids=tensor,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
            except Exception as exc:
                raise BaselineUnavailableError(
                    "the random-init forward pass failed",
                    {
                        "reason": "FORWARD_FAILED",
                        "config_path": str(config_path),
                        "exception": type(exc).__name__,
                    },
                ) from exc
            hidden_states = getattr(output, "hidden_states", None)
            if not isinstance(hidden_states, (tuple, list)):
                raise BaselineUnavailableError(
                    "the random-init model exposed no hidden states",
                    {"reason": "HIDDEN_STATES_MISSING", "config_path": str(config_path)},
                )
            if len(hidden_states) != num_layers + 1:
                raise BaselineUnavailableError(
                    "the random-init model exposed an unexpected hidden-state count",
                    {
                        "reason": "HIDDEN_STATE_COUNT_DRIFT",
                        "config_path": str(config_path),
                        "hidden_states": len(hidden_states),
                        "expected": num_layers + 1,
                    },
                )
            hidden = _tensor_to_float32(hidden_states[layer], torch=torch)
            if hidden.ndim != _HIDDEN_RANK or hidden.shape[0] != 1:
                raise BaselineUnavailableError(
                    "a hidden state has an unexpected shape",
                    {
                        "reason": "HIDDEN_STATE_SHAPE_DRIFT",
                        "config_path": str(config_path),
                        "shape": list(hidden.shape),
                    },
                )
            if hidden.shape[2] != hidden_size:
                raise BaselineUnavailableError(
                    "a hidden state disagrees with the declared hidden size",
                    {
                        "reason": "HIDDEN_WIDTH_DRIFT",
                        "config_path": str(config_path),
                        "hidden": int(hidden.shape[2]),
                        "expected": hidden_size,
                    },
                )
            if not bool(np.isfinite(hidden).all()):
                raise BaselineUnavailableError(
                    "the random-init model produced non-finite activations",
                    {
                        "reason": "NON_FINITE_ACTIVATION",
                        "config_path": str(config_path),
                        "layer": layer,
                    },
                )
            selection = select_positions(hidden, strategy)
            resolved = selection.strategy
            pooled.append(np.asarray(selection.values, dtype=np.float32)[0])
    if resolved is None:  # pragma: no cover - rows is never empty, kept for a typed invariant
        raise BaselineUnavailableError(
            "no hidden state was captured",
            {"reason": "HIDDEN_STATES_MISSING", "config_path": str(config_path)},
        )
    values = np.asarray(np.vstack(pooled), dtype=np.float32)
    if values.shape != (len(rows), hidden_size):
        raise BaselineUnavailableError(
            "captured features disagree with the requested shape",
            {
                "reason": "HIDDEN_STATE_SHAPE_DRIFT",
                "config_path": str(config_path),
                "shape": list(values.shape),
            },
        )
    if not bool(np.isfinite(values).all()):
        raise BaselineUnavailableError(
            "captured features contain non-finite values",
            {"reason": "NON_FINITE_ACTIVATION", "config_path": str(config_path)},
        )
    return values, resolved


def _tensor_to_float32(tensor: Any, *, torch: Any) -> NDArray[np.float32]:
    """Detach a backend tensor into an owned, contiguous float32 NumPy array."""
    detached = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return np.array(detached.numpy(), dtype=np.float32, order="C", copy=True)


# --------------------------------------------------------------------------------------
# Item and payload normalization
# --------------------------------------------------------------------------------------


def _payloads_from_items(items: Sequence[BaselineItem], *, expected: int) -> tuple[bytes, ...]:
    """Return one payload per item, validating the item count against ``expected``."""
    if isinstance(items, (str, bytes, bytearray, memoryview)) or not isinstance(items, Sequence):
        raise ValidationFailure(
            "items must be a sequence of dataset items, payloads or texts",
            {"field": "items", "value_type": type(items).__name__},
        )
    payloads = tuple(_item_payload(item, index=index) for index, item in enumerate(items))
    if len(payloads) != expected:
        raise ValidationFailure(
            "items must contain one entry per feature row",
            {"field": "items", "items": len(payloads), "rows": expected},
        )
    return payloads


def _item_payload(item: BaselineItem, *, index: int) -> bytes:
    """Return the payload bytes of one item."""
    if isinstance(item, DatasetItem):
        payload = item.payload
    elif isinstance(item, str):
        try:
            payload = item.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValidationFailure(
                "an item string cannot be UTF-8 encoded",
                {"field": "items", "index": index, "reason": exc.reason},
            ) from exc
    elif isinstance(item, (bytes, bytearray, memoryview)):
        payload = bytes(item)
    else:
        raise ValidationFailure(
            "an item must be a DatasetItem, bytes or str",
            {"field": "items", "index": index, "value_type": type(item).__name__},
        )
    if not payload:
        raise ValidationFailure(
            "an item payload must not be empty",
            {"field": "items", "index": index},
        )
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ResourceLimitError(
            "an item payload exceeds the baseline byte ceiling",
            {
                "field": "items",
                "index": index,
                "byte_length": len(payload),
                "max_payload_bytes": MAX_PAYLOAD_BYTES,
            },
        )
    return payload


def _token_rows(items: Sequence[BaselineItem]) -> tuple[tuple[int, ...], ...]:
    """Tokenize every item with ``JCByteTokenizer`` v1 and return the id rows.

    Text items go through :meth:`JCByteTokenizer.encode`. Raw payloads use the tokenizer's
    declared identity rule (``id == byte value``) directly, because ``encode`` accepts ``str``
    only and re-encoding arbitrary bytes through UTF-8 would not be an identity map.
    """
    if isinstance(items, (str, bytes, bytearray, memoryview)) or not isinstance(items, Sequence):
        raise ValidationFailure(
            "items must be a sequence of dataset items, payloads or texts",
            {"field": "items", "value_type": type(items).__name__},
        )
    if not items:
        raise ValidationFailure(
            "B1 requires at least one item",
            {"field": "items", "length": 0},
        )
    tokenizer = JCByteTokenizer()
    rows: list[tuple[int, ...]] = []
    for index, item in enumerate(items):
        if isinstance(item, str):
            ids = tuple(tokenizer.encode(item, max_bytes=MAX_SEQUENCE_LENGTH))
        else:
            ids = tuple(_item_payload(item, index=index))
        if not ids:
            raise ValidationFailure(
                "an item produced no token ids",
                {"field": "items", "index": index},
            )
        if len(ids) > MAX_SEQUENCE_LENGTH:
            raise ResourceLimitError(
                "an item exceeds the capture sequence ceiling",
                {
                    "field": "items",
                    "index": index,
                    "length": len(ids),
                    "max_sequence_length": MAX_SEQUENCE_LENGTH,
                },
            )
        rows.append(ids)
    return tuple(rows)


# --------------------------------------------------------------------------------------
# Label and split normalization
# --------------------------------------------------------------------------------------


def _normalize_labels(labels: Sequence[Label], *, field: str) -> tuple[str, ...]:
    """Return labels as stable class names, preserving order and rejecting collisions."""
    if isinstance(labels, (str, bytes, bytearray, memoryview)) or not isinstance(labels, Sequence):
        raise ValidationFailure(
            f"{field} must be a sequence of str or int labels",
            {"field": field, "value_type": type(labels).__name__},
        )
    normalized: list[str] = []
    originals: dict[str, Label] = {}
    for index, label in enumerate(labels):
        name = _normalize_label(label, field=field, index=index)
        previous = originals.get(name)
        if previous is not None and previous != label:
            raise ValidationFailure(
                "two distinct labels normalize to the same class name",
                {"field": field, "index": index, "normalized": name},
            )
        originals[name] = label
        normalized.append(name)
    return tuple(normalized)


def _normalize_label(label: object, *, field: str, index: int) -> str:
    """Return one label as a non-empty, stripped class name."""
    if isinstance(label, bool):
        raise ValidationFailure(
            f"{field} labels cannot be booleans",
            {"field": field, "index": index},
        )
    if isinstance(label, str):
        if not label or label != label.strip():
            raise ValidationFailure(
                f"{field} labels must be non-empty strings without surrounding whitespace",
                {"field": field, "index": index},
            )
        return label
    if isinstance(label, Integral):
        return str(int(label))
    raise ValidationFailure(
        f"{field} labels must be str or int",
        {"field": field, "index": index, "value_type": type(label).__name__},
    )


def _require_label_sequence(labels: object, *, field: str) -> tuple[Label, ...]:
    """Return a validated label tuple preserving the original ``str``/``int`` objects."""
    if isinstance(labels, (str, bytes, bytearray, memoryview)) or not isinstance(labels, Sequence):
        raise ValidationFailure(
            f"{field} must be a sequence of str or int labels",
            {"field": field, "value_type": type(labels).__name__},
        )
    resolved: list[Label] = []
    for index, label in enumerate(labels):
        _normalize_label(label, field=field, index=index)
        resolved.append(label)
    return tuple(resolved)


def _class_index(
    labels: tuple[str, ...], *, field: str
) -> tuple[tuple[str, ...], NDArray[np.int64]]:
    """Return the sorted class names and the per-row class index."""
    if not labels:
        raise ValidationFailure(
            f"{field} must contain at least one label",
            {"field": field, "length": 0},
        )
    classes = tuple(sorted(set(labels)))
    position = {name: index for index, name in enumerate(classes)}
    indices = np.asarray([position[name] for name in labels], dtype=np.int64)
    return classes, indices


def _require_indices(values: Sequence[int], *, total: int, field: str) -> NDArray[np.int64]:
    """Validate row indices: non-empty, in range, duplicate-free."""
    if isinstance(values, (str, bytes, bytearray, memoryview)) or not isinstance(values, Sequence):
        raise ValidationFailure(
            f"{field} must be a sequence of row indices",
            {"field": field, "value_type": type(values).__name__},
        )
    indices = [
        _require_int(value, field=field, minimum=0, maximum=max(total - 1, 0)) for value in values
    ]
    if not indices:
        raise ValidationFailure(
            f"{field} must contain at least one index",
            {"field": field, "length": 0},
        )
    unique = set(indices)
    if len(unique) != len(indices):
        raise ValidationFailure(
            f"{field} must not repeat an index",
            {"field": field, "indices": len(indices), "unique": len(unique)},
        )
    return np.asarray(indices, dtype=np.int64)


def _reject_overlap(train: NDArray[np.int64], test: NDArray[np.int64]) -> None:
    """Reject a split whose train and test partitions share an index."""
    shared = np.intersect1d(train, test)
    if shared.size:
        raise ValidationFailure(
            "train_idx and test_idx must be disjoint",
            {"field": "train_idx/test_idx", "shared": [int(value) for value in shared]},
        )


# --------------------------------------------------------------------------------------
# Small validation helpers
# --------------------------------------------------------------------------------------


def _require_non_empty_str(value: object, *, field: str) -> str:
    """Return a non-empty, stripped string or raise a typed validation failure."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValidationFailure(
            f"{field} must be a non-empty string without surrounding whitespace",
            {"field": field, "value_type": type(value).__name__},
        )
    return value


def _require_int(
    value: object,
    *,
    field: str,
    minimum: int = 0,
    maximum: int = _MAX_SEED,
) -> int:
    """Return an integer inside ``[minimum, maximum]``, rejecting booleans and floats."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    resolved = int(value)
    if resolved < minimum or resolved > maximum:
        raise ValidationFailure(
            f"{field} must be between {minimum} and {maximum}",
            {"field": field, "value": resolved, "min": minimum, "max": maximum},
        )
    return resolved


def _require_bounded_int(value: object, *, field: str, minimum: int, maximum: int) -> int:
    """Return an integer inside an explicit inclusive range."""
    return _require_int(value, field=field, minimum=minimum, maximum=maximum)


def _require_seed(seed: object) -> int:
    """Return a validated non-negative seed."""
    return _require_int(seed, field="seed", minimum=0, maximum=_MAX_SEED)


def _require_finite_float(value: object, *, field: str, minimum: float | None = None) -> float:
    """Return a finite float, optionally bounded below."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValidationFailure(
            f"{field} must be a real number",
            {"field": field, "value_type": type(value).__name__},
        )
    resolved = float(value)
    if not np.isfinite(resolved):
        raise ValidationFailure(
            f"{field} must be finite",
            {"field": field, "value": resolved},
        )
    if minimum is not None and resolved < minimum:
        raise ValidationFailure(
            f"{field} must be at least {minimum}",
            {"field": field, "value": resolved, "min": minimum},
        )
    return resolved


def _require_positive_float(value: object, *, field: str) -> float:
    """Return a finite, strictly positive float."""
    resolved = _require_finite_float(value, field=field, minimum=0.0)
    if resolved <= 0.0:
        raise ValidationFailure(
            f"{field} must be strictly positive",
            {"field": field, "value": resolved},
        )
    return resolved


def _require_unit_interval(value: object, *, field: str) -> float:
    """Return a finite float inside ``[0, 1]``."""
    resolved = _require_finite_float(value, field=field, minimum=0.0)
    if resolved > 1.0:
        raise ValidationFailure(
            f"{field} must be at most 1.0",
            {"field": field, "value": resolved},
        )
    return resolved


def _require_class_tuple(classes: object, *, field: str) -> tuple[str, ...]:
    """Return a non-empty, sorted, duplicate-free tuple of class names."""
    if not isinstance(classes, tuple) or not classes:
        raise ValidationFailure(
            f"{field} must be a non-empty tuple of class names",
            {"field": field, "value_type": type(classes).__name__},
        )
    resolved: list[str] = []
    for index, name in enumerate(classes):
        resolved.append(_require_non_empty_str(name, field=f"{field}[{index}]"))
    ordered = tuple(resolved)
    if list(ordered) != sorted(set(ordered)):
        raise ValidationFailure(
            f"{field} must be sorted and unique",
            {"field": field, "classes": list(ordered)},
        )
    return ordered


def _require_probability_matrix(
    values: object,
    *,
    rows: int,
    columns: int,
    field: str,
) -> FloatMatrix:
    """Return a read-only ``[rows, columns]`` probability matrix whose rows sum to one."""
    if not isinstance(values, np.ndarray):
        raise ValidationFailure(
            f"{field} must be a numpy array",
            {"field": field, "value_type": type(values).__name__},
        )
    matrix = np.array(values, dtype=np.float64, copy=True, order="C")
    if matrix.shape != (rows, columns):
        raise ValidationFailure(
            f"{field} has the wrong shape",
            {"field": field, "shape": list(matrix.shape), "expected": [rows, columns]},
        )
    if not bool(np.isfinite(matrix).all()):
        raise ValidationFailure(f"{field} must be finite", {"field": field})
    if bool((matrix < 0.0).any()) or bool((matrix > 1.0).any()):
        raise ValidationFailure(f"{field} must stay within [0, 1]", {"field": field})
    row_sums = matrix.sum(axis=1)
    if not bool(np.allclose(row_sums, 1.0, rtol=0.0, atol=1e-12)):
        raise ValidationFailure(
            f"{field} rows must sum to one",
            {"field": field, "min_row_sum": float(row_sums.min())},
        )
    matrix.setflags(write=False)
    return matrix


def _require_permutation(
    permutation: Sequence[int] | NDArray[Any],
    *,
    width: int,
    field: str,
) -> NDArray[np.int64]:
    """Return ``permutation`` as an ``int64`` array that is a bijection over ``0..width-1``."""
    if isinstance(permutation, (str, bytes, bytearray, memoryview)) or not isinstance(
        permutation, (Sequence, np.ndarray)
    ):
        raise ValidationFailure(
            f"{field} must be a sequence of indices",
            {"field": field, "value_type": type(permutation).__name__},
        )
    indices = [
        _require_int(value, field=field, minimum=0, maximum=max(width - 1, 0))
        for value in permutation
    ]
    if len(indices) != width or sorted(indices) != list(range(width)):
        raise ValidationFailure(
            f"{field} must be a permutation of 0..{width - 1}",
            {"field": field, "length": len(indices), "width": width},
        )
    return np.asarray(indices, dtype=np.int64)


def _require_payload_sequence(
    payloads: Sequence[bytes],
    *,
    field: str,
    order: int,
) -> tuple[bytes, ...]:
    """Return validated payload bytes, each at least ``order`` bytes long."""
    if isinstance(payloads, (str, bytes, bytearray, memoryview)) or not isinstance(
        payloads, Sequence
    ):
        raise ValidationFailure(
            f"{field} must be a sequence of byte payloads",
            {"field": field, "value_type": type(payloads).__name__},
        )
    resolved: list[bytes] = []
    for index, payload in enumerate(payloads):
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise ValidationFailure(
                f"{field} items must be bytes-like",
                {"field": field, "index": index, "value_type": type(payload).__name__},
            )
        data = bytes(payload)
        if len(data) < order:
            raise ValidationFailure(
                f"{field} items must be at least {order} bytes long",
                {"field": field, "index": index, "length": len(data), "ngram_order": order},
            )
        if len(data) > MAX_PAYLOAD_BYTES:
            raise ResourceLimitError(
                f"{field} items exceed the baseline byte ceiling",
                {
                    "field": field,
                    "index": index,
                    "byte_length": len(data),
                    "max_payload_bytes": MAX_PAYLOAD_BYTES,
                },
            )
        resolved.append(data)
    return tuple(resolved)


def _grams(payload: bytes, order: int) -> tuple[bytes, ...]:
    """Return every overlapping byte n-gram of ``payload`` in order."""
    return tuple(payload[start : start + order] for start in range(len(payload) - order + 1))


def _softmax_rows(scores: FloatMatrix) -> FloatMatrix:
    """Return the row-wise softmax of ``scores`` with the max-shift stability trick."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    normalized = exponentials / exponentials.sum(axis=1, keepdims=True)
    normalized.setflags(write=False)
    return np.asarray(normalized, dtype=np.float64)


def _mean_row_cosine(left: FloatMatrix, right: FloatMatrix) -> tuple[float, int]:
    """Return the mean row cosine and the number of zero-norm rows skipped to ``0.0``."""
    left_norms = np.linalg.norm(left, axis=1)
    right_norms = np.linalg.norm(right, axis=1)
    valid = (left_norms > ZERO_NORM_EPS) & (right_norms > ZERO_NORM_EPS)
    if not bool(valid.any()):
        return 0.0, int(left.shape[0])
    dot = np.einsum("ij,ij->i", left[valid], right[valid])
    cosines = dot / (left_norms[valid] * right_norms[valid])
    clipped = np.clip(cosines, -1.0, 1.0)
    return float(clipped.mean()), int((~valid).sum())
