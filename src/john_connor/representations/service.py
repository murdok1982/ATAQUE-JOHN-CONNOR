"""Application service for capturing, reading and comparing latent representations.

This module is the single seam between the read-only model world, the extractor, the artifact
store and the evidence database (``SPEC.md REQ-13``, ``ARCHITECTURE.md §2.3/§3/§4``). It owns the
ordering that makes a capture auditable:

1. resolve the registry record (a foreign ``model_id`` is a typed 404 before any work starts);
2. materialize a provider for that record through the injected factory and load it;
3. encode the text with the instrument tokenizer, enforcing the sequence ceiling *before* the
   forward pass (no silent truncation: a longer input is a 422, never a shortened capture);
4. extract the declared layer and position strategy, rejecting non-finite activations;
5. squeeze the single-sample batch axis so one text yields one representation
   (``[hidden]`` for the pooling strategies, ``[sequence, hidden]`` for ``all``);
6. serialize the values as safetensors bytes and commit them to the content-addressed store;
7. register the artifact and persist the :class:`RepresentationRecord` in one database
   transaction, then release the provider in a ``finally`` block.

Only the artifact bytes are content-addressed; the record is the immutable metadata row that
carries the layer, strategy, shape, dtype and measured statistics. Reading a representation
re-verifies the artifact digest before any value is exposed, so a mutated blob is reported as an
integrity failure instead of being analyzed.

Provider injection
------------------
``provider_factory`` is the test seam: a unit test passes a deterministic fake with the same
protocol and no torch load, while production omits it and gets
:class:`~john_connor.models.provider.LocalTransformerProvider` built lazily from
``record.source_path``. The extractor never loads or unloads a model; lifecycle belongs to this
service, which always unloads in ``finally`` so a failed capture cannot leak resident weights.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, cast

import numpy as np
import numpy.typing as npt
import safetensors.numpy as safetensors_numpy

from john_connor.core.clock import Clock
from john_connor.core.errors import IntegrityError, ValidationFailure
from john_connor.core.ids import uuid7
from john_connor.instrumentation.extractor import (
    CaptureError,
    RepresentationExtractor,
    compute_stats,
)
from john_connor.instrumentation.tokenizer import JCByteTokenizer
from john_connor.models.entities import ModelRecord
from john_connor.models.provider import (
    MAX_SEQUENCE_LENGTH,
    LocalTransformerProvider,
    ModelProvider,
)
from john_connor.representations.entity import PositionStrategy, RepresentationRecord
from john_connor.representations.similarity import SimilarityReport
from john_connor.representations.similarity import compare as compare_matrices
from john_connor.storage.artifacts import ArtifactIntegrityError, ArtifactKind

if TYPE_CHECKING:
    # Imported for typing only: a runtime import of the registry or the repositories here would
    # close the package-initialisation cycle documented in ``representations/__init__.py``.
    # Annotations are strings (``from __future__ import annotations``), so duck-typed seams are
    # sufficient at runtime and the concrete types still reach a strict checker.
    from john_connor.models.registry import ModelRegistry
    from john_connor.storage.artifacts import ArtifactStore
    from john_connor.storage.repositories import Repositories

__all__ = [
    "CAPTURE_MEDIA_TYPE",
    "MAX_PREVIEW_VALUES",
    "ProviderFactory",
    "RepresentationService",
]

#: Media type recorded for a persisted safetensors payload (``ARCHITECTURE.md §3``).
CAPTURE_MEDIA_TYPE: Final[str] = "application/x-safetensors"

#: The safetensors object name under which a representation tensor is stored.
_CAPTURE_TENSOR_NAME: Final[str] = "values"

#: Longest preview a caller may request; a preview is a diagnostic, not a bulk export.
MAX_PREVIEW_VALUES: Final[int] = 4096

#: Rank of a ``[samples, features]`` matrix (a pooled capture: one sample).
_SAMPLE_MATRIX_RANK: Final[int] = 2

#: Rank of a ``[batch/samples, sequence, features]`` tensor (an ``all`` capture).
_TENSOR_RANK: Final[int] = 3

#: A representation dtype is always float32: the extractor casts at the capture boundary.
_CAPTURE_DTYPE: Final[str] = "float32"

type ProviderFactory = Callable[[ModelRecord], ModelProvider]
"""Build the provider for one registry record (production default: local transformer)."""

type FloatArray = npt.NDArray[np.float32]


def _default_provider_factory(record: ModelRecord) -> ModelProvider:
    """Build the production CPU provider for ``record`` without loading any weight yet.

    The provider reads ``config.json`` eagerly (a measurement, no tensor allocation) and defers
    safetensors materialization to :meth:`ModelProvider.load`, which the service calls inside the
    capture lifecycle.

    The ``cast`` narrows the provider's read-only properties to the protocol's attribute surface;
    it is a typing seam only, the runtime object already satisfies the duck-typed contract that
    :class:`~john_connor.instrumentation.extractor.RepresentationExtractor` checks.
    """
    provider = LocalTransformerProvider(
        record.source_path,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        model_id=record.name,
    )
    return cast(ModelProvider, provider)


class RepresentationService:
    """Capture, persist, read and compare latent representations for registered checkpoints.

    Args:
        registry: Model lookup seam; only ``get_model`` is used.
        repositories: Transactional repositories whose ``artifacts`` and ``representations``
            members are written inside one transaction per capture.
        artifacts: Content-addressed blob store the safetensors payload is committed to.
        clock: Injected UTC clock used for the representation id and ``created_at``.
        tokenizer: Byte tokenizer; defaults to :class:`JCByteTokenizer`.
        provider_factory: Provider builder; defaults to
            :class:`LocalTransformerProvider` over ``record.source_path``.
    """

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        repositories: Repositories,
        artifacts: ArtifactStore,
        clock: Clock,
        tokenizer: JCByteTokenizer | None = None,
        provider_factory: ProviderFactory | None = None,
    ) -> None:
        self._registry = registry
        self._repositories = repositories
        self._artifacts = artifacts
        self._clock = clock
        self._tokenizer = JCByteTokenizer() if tokenizer is None else tokenizer
        self._provider_factory: ProviderFactory = (
            _default_provider_factory if provider_factory is None else provider_factory
        )

    # ------------------------------------------------------------------ capture
    def capture_text(
        self,
        model_id: str,
        text: str,
        *,
        layer: int,
        strategy: str = "mean",
        start: int | None = None,
        end: int | None = None,
        run_id: str | None = None,
    ) -> RepresentationRecord:
        """Capture one text, persist its artifact and return the representation record.

        Args:
            model_id: Canonical UUID of a registered checkpoint.
            text: Input text; its UTF-8 bytes are the token ids (sequences above 512 bytes are
                rejected, never truncated).
            layer: Hidden-state index, ``0 <= layer <= num_layers``.
            strategy: ``last``, ``mean``, ``all`` or ``slice``.
            start: Inclusive slice start; only with ``strategy="slice"``.
            end: Exclusive slice end; only with ``strategy="slice"``.
            run_id: Optional ``runs.id`` this capture belongs to.

        Returns:
            The persisted :class:`RepresentationRecord` (with the batch axis removed).

        Raises:
            NotFoundError: The model is not registered.
            ValidationFailure: Invalid text, layer, strategy or slice bounds.
            CaptureError: Empty sequence, architecture drift or a non-finite activation.
            ResourceLimitError: The sequence exceeds the 512-token capture ceiling.
        """
        payload = _require_text(text)
        record = self._registry.get_model(model_id)
        provider = self._provider_factory(record)
        try:
            _require_provider_matches(record, provider)
            provider.load()
            return self._capture_with_provider(
                record,
                provider,
                payload,
                layer=layer,
                strategy=strategy,
                start=start,
                end=end,
                run_id=run_id,
            )
        finally:
            provider.unload()

    def capture_batch(
        self,
        model_id: str,
        texts: Sequence[str],
        *,
        layer: int,
        strategy: str = "mean",
        start: int | None = None,
        end: int | None = None,
        run_id: str | None = None,
    ) -> list[RepresentationRecord]:
        """Capture several texts under one provider lifecycle.

        The provider is loaded once and unloaded once; every text still becomes its own artifact
        and its own representation row. A failure on any row propagates and only the rows already
        committed remain (each capture is its own unit, never a partial batch row).

        Raises:
            ValidationFailure: The batch is empty or contains a non-string item.
            *Any other error of :meth:`capture_text`.*
        """
        payloads = _require_texts(texts)
        record = self._registry.get_model(model_id)
        provider = self._provider_factory(record)
        try:
            _require_provider_matches(record, provider)
            provider.load()
            return [
                self._capture_with_provider(
                    record,
                    provider,
                    payload,
                    layer=layer,
                    strategy=strategy,
                    start=start,
                    end=end,
                    run_id=run_id,
                )
                for payload in payloads
            ]
        finally:
            provider.unload()

    # -------------------------------------------------------------------- reads
    def get(self, representation_id: str) -> RepresentationRecord:
        """Return one persisted representation or raise a typed 404."""
        return self._repositories.representations.get(representation_id)

    def read_values(self, record: RepresentationRecord) -> FloatArray:
        """Return the artifact values after re-verifying the content digest.

        The digest is streamed and compared by :class:`ArtifactStore` before the handle is read;
        the decoded tensor must additionally agree with the record's shape and float32 dtype.
        A mismatch in either check is an :class:`ArtifactIntegrityError` (HTTP 422), never a
        partially trusted array.

        Raises:
            NotFoundError: The artifact is absent from the store.
            ArtifactIntegrityError: Bytes, shape or dtype disagree with the record.
        """
        if not isinstance(record, RepresentationRecord):
            raise ValidationFailure(
                "read_values requires a RepresentationRecord",
                {"value_type": type(record).__name__},
            )
        raw = self._artifacts.read_bytes(record.artifact_hash, verify=True)
        try:
            payload = safetensors_numpy.load(raw)
        except Exception as exc:  # the parser cannot be asked to fail in a typed way
            raise ArtifactIntegrityError(
                "stored representation payload is not valid safetensors",
                {
                    "hash": record.artifact_hash,
                    "representation_id": record.id,
                    "exception": type(exc).__name__,
                },
            ) from exc
        if not isinstance(payload, Mapping):
            raise ArtifactIntegrityError(
                "stored representation payload is not a tensor mapping",
                {
                    "hash": record.artifact_hash,
                    "representation_id": record.id,
                    "value_type": type(payload).__name__,
                },
            )
        if set(payload) != {_CAPTURE_TENSOR_NAME}:
            raise ArtifactIntegrityError(
                "stored representation payload has an unexpected tensor set",
                {
                    "hash": record.artifact_hash,
                    "representation_id": record.id,
                    "names": sorted(str(name) for name in payload),
                },
            )
        array = np.asarray(payload[_CAPTURE_TENSOR_NAME])
        if array.dtype != np.float32:
            raise ArtifactIntegrityError(
                "stored representation tensor is not float32",
                {
                    "hash": record.artifact_hash,
                    "representation_id": record.id,
                    "dtype": str(array.dtype),
                },
            )
        if tuple(int(dimension) for dimension in array.shape) != record.shape:
            raise ArtifactIntegrityError(
                "stored representation tensor disagrees with the recorded shape",
                {
                    "hash": record.artifact_hash,
                    "representation_id": record.id,
                    "shape": list(array.shape),
                    "recorded_shape": list(record.shape),
                },
            )
        if not bool(np.isfinite(array).all()):
            raise ArtifactIntegrityError(
                "stored representation tensor contains non-finite values",
                {
                    "hash": record.artifact_hash,
                    "representation_id": record.id,
                    "non_finite": int(np.count_nonzero(~np.isfinite(array))),
                },
            )
        return np.ascontiguousarray(array, dtype=np.float32)

    def preview(self, record: RepresentationRecord, limit: int = 16) -> list[float]:
        """Return the first ``limit`` flattened values of a representation.

        Args:
            record: Persisted representation whose artifact is verified before reading.
            limit: Positive number of values, at most :data:`MAX_PREVIEW_VALUES`.

        Raises:
            ValidationFailure: ``limit`` is not an integer in range.
            *Any error of :meth:`read_values`.*
        """
        size = _require_preview_limit(limit)
        values = self.read_values(record).reshape(-1)
        return [float(value) for value in values[:size]]

    def compare(
        self,
        left_id: str,
        right_id: str,
        *,
        method: str = "cka_linear",
    ) -> SimilarityReport:
        """Compare two stored representations by id with a native similarity estimator.

        The records and their artifact digests are resolved and verified before any math runs.
        A pooled capture (``[hidden]``) is a single sample, and the estimators require at least
        two paired samples: such a comparison is rejected with a typed 422 rather than reported
        with an invented value. Use ``strategy="all"`` to obtain ``[sequence, hidden]`` and
        compare across positions.

        Raises:
            NotFoundError: Either representation does not exist.
            ArtifactIntegrityError: A stored payload disagrees with its record.
            ValidationFailure: Fewer than two samples, non-finite values or an unknown method.
        """
        left = self.read_values(self.get(left_id))
        right = self.read_values(self.get(right_id))
        return compare_matrices(
            _as_sample_matrix(left, field="left"),
            _as_sample_matrix(right, field="right"),
            method=method,
        )

    # ----------------------------------------------------------------- internals
    def _capture_with_provider(
        self,
        record: ModelRecord,
        provider: ModelProvider,
        text: str,
        *,
        layer: int,
        strategy: str,
        start: int | None,
        end: int | None,
        run_id: str | None,
    ) -> RepresentationRecord:
        """Extract, serialize, commit and persist one capture while the provider is loaded."""
        tokens = self._tokenizer.encode(text, max_bytes=MAX_SEQUENCE_LENGTH)
        input_ids = np.asarray([tokens], dtype=np.int64)
        extractor = RepresentationExtractor(
            provider,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
        )
        extracted = extractor.capture(
            input_ids,
            layer=layer,
            strategy=_require_strategy(strategy),
            start=start,
            end=end,
        )
        values = _squeeze_batch(extracted.values)
        _require_capture_values(values, record)
        stats = compute_stats(values)
        payload = safetensors_numpy.save({_CAPTURE_TENSOR_NAME: values})
        if not isinstance(payload, bytes):
            raise IntegrityError(
                "safetensors serializer did not return bytes",
                {"value_type": type(payload).__name__},
            )
        reference = self._artifacts.put_bytes(
            payload,
            kind=ArtifactKind.TENSOR,
            media_type=CAPTURE_MEDIA_TYPE,
        )
        artifact_hash = str(reference.hash)
        representation = RepresentationRecord(
            id=str(uuid7(self._clock)),
            model_id=record.id,
            run_id=run_id,
            layer_index=extracted.layer,
            position_strategy=extracted.strategy,
            shape=tuple(int(dimension) for dimension in values.shape),
            dtype=_CAPTURE_DTYPE,
            stats=stats,
            artifact_hash=artifact_hash,
            created_at=self._clock.now(),
        )
        with self._repositories.transaction():
            self._repositories.artifacts.register(reference, producer_run_id=run_id)
            persisted = self._repositories.representations.add(representation)
        return persisted


def _require_text(value: object) -> str:
    """Return a non-empty ``str`` or raise a typed validation error."""
    if not isinstance(value, str):
        raise ValidationFailure(
            "text must be a string",
            {"field": "text", "value_type": type(value).__name__},
        )
    if not value:
        raise ValidationFailure("text must not be empty", {"field": "text", "length": 0})
    return value


def _require_texts(values: object) -> list[str]:
    """Return a non-empty list of strings from a sequence, rejecting a bare string."""
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValidationFailure(
            "texts must be a sequence of strings",
            {"field": "texts", "value_type": type(values).__name__},
        )
    items = list(values)
    if not items:
        raise ValidationFailure("texts must contain at least one item", {"field": "texts"})
    return [_require_text(item) for item in items]


def _require_strategy(value: object) -> PositionStrategy:
    """Return a validated position strategy or raise a typed 422."""
    if isinstance(value, PositionStrategy):
        return value
    if isinstance(value, str):
        try:
            return PositionStrategy(value)
        except ValueError as exc:
            raise ValidationFailure(
                "strategy must be one of last, mean, all, slice",
                {
                    "field": "strategy",
                    "value": value,
                    "supported": [member.value for member in PositionStrategy],
                },
            ) from exc
    raise ValidationFailure(
        "strategy must be a PositionStrategy value",
        {"field": "strategy", "value_type": type(value).__name__},
    )


def _require_preview_limit(value: object) -> int:
    """Return a positive preview length bounded by :data:`MAX_PREVIEW_VALUES`."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            "limit must be an integer",
            {"field": "limit", "value_type": type(value).__name__},
        )
    if value < 1 or value > MAX_PREVIEW_VALUES:
        raise ValidationFailure(
            "limit must be between 1 and the preview ceiling",
            {"field": "limit", "value": value, "max": MAX_PREVIEW_VALUES},
        )
    return value


def _squeeze_batch(values: FloatArray) -> FloatArray:
    """Drop a singleton batch axis so one text maps to one representation.

    The extractor always works on ``[batch, ...]``; a capture created from one text has
    ``batch == 1``, so the stored representation is ``[hidden]`` (pooling strategies) or
    ``[sequence, hidden]`` (``all``). A capture with a larger batch is not reachable through this
    service and is rejected rather than silently reshaped.
    """
    if values.ndim < 1 or values.shape[0] != 1:
        raise CaptureError(
            "a persisted capture must describe exactly one sample",
            {
                "reason": "CAPTURE_BATCH_INVALID",
                "shape": [int(dimension) for dimension in values.shape],
            },
        )
    squeezed = np.array(values[0], dtype=np.float32, order="C", copy=True)
    return squeezed


def _require_capture_values(values: FloatArray, record: ModelRecord) -> None:
    """Enforce the registry width and float32 contract on the captured values."""
    if values.dtype != np.float32:
        raise CaptureError(
            "captured representation is not float32",
            {"reason": "DTYPE_DRIFT", "dtype": str(values.dtype), "model_id": record.id},
        )
    hidden = int(values.shape[-1]) if values.ndim >= 1 else 0
    if hidden != record.architecture.hidden_size:
        raise CaptureError(
            "captured representation width disagrees with the registry record",
            {
                "reason": "HIDDEN_STATE_SHAPE_DRIFT",
                "model_id": record.id,
                "hidden_size": hidden,
                "declared_hidden_size": record.architecture.hidden_size,
                "shape": [int(dimension) for dimension in values.shape],
            },
        )


def _require_provider_matches(record: ModelRecord, provider: ModelProvider) -> None:
    """Reject a provider whose measured architecture disagrees with the registry record."""
    declared = {
        "num_layers": record.architecture.num_layers,
        "hidden_size": record.architecture.hidden_size,
        "vocab_size": record.architecture.vocab_size,
    }
    measured = {
        "num_layers": provider.num_layers,
        "hidden_size": provider.hidden_size,
        "vocab_size": provider.vocab_size,
    }
    drift = {
        field: {"declared": declared[field], "provider": measured[field]}
        for field in declared
        if declared[field] != measured[field]
    }
    if drift:
        raise CaptureError(
            "provider architecture disagrees with the registry record",
            {
                "reason": "ARCHITECTURE_DRIFT",
                "model_id": record.id,
                "fields": drift,
            },
        )


def _as_sample_matrix(values: FloatArray, *, field: str) -> npt.NDArray[np.float64]:
    """Reshape a stored representation into the paired-sample matrix the estimators expect.

    * ``[hidden]`` (pooled capture) is a single sample and is handed to the estimators as
      ``(1, hidden)``; they reject fewer than two rows with a typed 422.
    * ``[sequence, hidden]`` (``all`` capture) is already a sample matrix.
    * ``[sequence, hidden]`` with a remaining singleton axis is flattened deterministically.
    """
    array = np.asarray(values)
    if array.ndim == 1:
        return np.asarray(array, dtype=np.float64).reshape(1, -1)
    if array.ndim == _SAMPLE_MATRIX_RANK:
        return np.asarray(array, dtype=np.float64)
    if array.ndim == _TENSOR_RANK:
        return np.asarray(array, dtype=np.float64).reshape(-1, array.shape[-1])
    raise ValidationFailure(
        f"{field} representation cannot be reinterpreted as a sample matrix",
        {"field": field, "ndim": int(array.ndim), "shape": list(array.shape)},
    )
