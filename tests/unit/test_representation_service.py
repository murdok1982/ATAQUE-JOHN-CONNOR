"""Unit tests for :class:`john_connor.representations.service.RepresentationService`.

The provider is a deterministic fake with the same protocol as
:class:`john_connor.models.provider.LocalTransformerProvider`, so no torch import, no checkpoint and
no network are involved. The artifact store is the production content-addressed implementation over
a temporary directory, which lets the tests assert the real digest/identity behaviour.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import safetensors.numpy as safetensors_numpy

from john_connor.core.clock import FixedClock
from john_connor.core.errors import NotFoundError, ValidationFailure
from john_connor.instrumentation.extractor import CaptureError
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)
from john_connor.models.provider import ForwardResult
from john_connor.representations.entity import PositionStrategy
from john_connor.representations.service import RepresentationService
from john_connor.storage.artifacts import (
    ArtifactIntegrityError,
    ArtifactKind,
    ArtifactRef,
    ArtifactStore,
)

pytestmark = pytest.mark.unit

FIXED_INSTANT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)

NUM_LAYERS = 2
HIDDEN_SIZE = 8
VOCAB_SIZE = 256


class FakeProvider:
    """Deterministic provider with the production protocol, no torch and no weights."""

    def __init__(
        self,
        *,
        model_id: str,
        architecture: ArchitectureSpec,
    ) -> None:
        self.model_id = model_id
        self.architecture = architecture
        self.num_layers = architecture.num_layers
        self.hidden_size = architecture.hidden_size
        self.vocab_size = architecture.vocab_size
        self.max_sequence_length = 512
        self.loaded = False
        self.load_calls = 0
        self.unload_calls = 0
        self.forward_calls = 0

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    def load(self) -> None:
        self.load_calls += 1
        self.loaded = True

    def unload(self) -> None:
        self.unload_calls += 1
        self.loaded = False

    def forward(self, input_ids: np.ndarray[Any, Any]) -> ForwardResult:
        self.forward_calls += 1
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim != 2:
            raise ValidationFailure("ids must be 2-D", {"field": "input_ids"})
        batch, sequence = int(ids.shape[0]), int(ids.shape[1])
        offset = float(int(ids.sum()) % 89) * 0.013
        positions = np.arange(sequence, dtype=np.float64)[None, :, None]
        dims = np.arange(self.hidden_size, dtype=np.float64)[None, None, :]
        states: list[np.ndarray[Any, Any]] = []
        for layer in range(self.num_layers + 1):
            phase = (positions + 1.0) * 0.21 + (dims + 1.0) * 0.13 + layer * 0.37 + offset
            block = np.sin(phase) * (1.0 + dims * 0.05) + 0.5 * np.cos(phase * 0.5)
            state = np.repeat(block, batch, axis=0).astype(np.float32)
            states.append(np.ascontiguousarray(state))
        logits = np.zeros((batch, sequence, self.vocab_size), dtype=np.float32)
        return ForwardResult(
            hidden_states=tuple(states),
            logits=logits,
            sequence_length=sequence,
        )


class _MemoryRepresentations:
    def __init__(self) -> None:
        self.records: dict[str, Any] = {}

    def add(self, record: Any) -> Any:
        self.records[record.id] = record
        return record

    def get(self, representation_id: str) -> Any:
        try:
            return self.records[representation_id]
        except KeyError as exc:
            raise NotFoundError(
                "representation not found",
                {"representation_id": representation_id},
            ) from exc


class _MemoryArtifacts:
    def __init__(self) -> None:
        self.refs: dict[str, ArtifactRef] = {}

    def register(self, reference: ArtifactRef, producer_run_id: str | None = None) -> ArtifactRef:
        self.refs[reference.hash] = reference
        return reference


class _MemoryRepositories:
    def __init__(self) -> None:
        self.representations = _MemoryRepresentations()
        self.artifacts = _MemoryArtifacts()

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[None]:
        yield None


class _SingleModelRegistry:
    def __init__(self, record: ModelRecord) -> None:
        self._record = record

    def get_model(self, model_id: str) -> ModelRecord:
        if model_id != self._record.id:
            raise NotFoundError("model not found", {"model_id": model_id})
        return self._record


def _architecture() -> ArchitectureSpec:
    return ArchitectureSpec(
        architecture="Qwen2MoeForCausalLM",
        family="qwen2_moe",
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        vocab_size=VOCAB_SIZE,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=16,
        dtype=DType.FLOAT32,
        num_experts=2,
        experts_per_tok=1,
        model_type="qwen2_moe",
    )


def _model_record(clock: FixedClock, model_root: Path) -> ModelRecord:
    architecture = _architecture()
    model_root.mkdir(parents=True, exist_ok=True)
    return ModelRecord(
        id="018f4a4e-7b3c-7d2e-8f1a-123456789abc",
        name="fake_moe",
        architecture=architecture,
        fingerprint=ModelFingerprint(
            weights_digest="a" * 64,
            config_digest="b" * 64,
            param_count=128,
            tensor_count=4,
            file_size_bytes=4096,
            architecture=architecture,
        ),
        source_path=str(model_root),
        source_kind=SourceKind.LOCAL_DIR,
        provenance_status=ProvenanceStatus.EXPERIMENTAL,
        created_at=clock.now(),
    )


class _Fixture:
    def __init__(self, tmp_path: Path) -> None:
        self.clock = FixedClock(FIXED_INSTANT)
        self.model_root = tmp_path / "model"
        self.record = _model_record(self.clock, self.model_root)
        self.provider = FakeProvider(
            model_id=self.record.id,
            architecture=self.record.architecture,
        )
        self.repositories = _MemoryRepositories()
        self.artifacts = ArtifactStore(tmp_path / "artifacts", clock=self.clock)
        self.registry = _SingleModelRegistry(self.record)
        self.service = RepresentationService(
            registry=self.registry,  # type: ignore[arg-type]  # duck-typed test seam
            repositories=self.repositories,  # type: ignore[arg-type]  # duck-typed test seam
            artifacts=self.artifacts,
            clock=self.clock,
            provider_factory=lambda _record: self.provider,
        )


@pytest.fixture
def fixture(tmp_path: Path) -> _Fixture:
    return _Fixture(tmp_path)


def test_capture_persists_artifact_record_and_stats(fixture: _Fixture) -> None:
    """One text yields one [8] representation, one artifact row and one representation row."""
    captured = fixture.service.capture_text(fixture.record.id, "abc", layer=2)

    assert captured.model_id == fixture.record.id
    assert captured.layer_index == 2
    assert captured.position_strategy is PositionStrategy.MEAN
    assert captured.shape == (HIDDEN_SIZE,)
    assert captured.dtype == "float32"
    assert captured.stats.finite_fraction == 1.0
    for value in (
        captured.stats.mean,
        captured.stats.std,
        captured.stats.norm,
        captured.stats.min,
        captured.stats.max,
    ):
        assert np.isfinite(value)

    assert fixture.repositories.representations.get(captured.id) == captured
    assert captured.artifact_hash in fixture.repositories.artifacts.refs
    reference = fixture.repositories.artifacts.refs[captured.artifact_hash]
    assert reference.kind is ArtifactKind.TENSOR
    assert reference.media_type == "application/x-safetensors"

    values = fixture.service.read_values(captured)
    stored = safetensors_numpy.load(fixture.artifacts.read_bytes(captured.artifact_hash))
    assert values.shape == (HIDDEN_SIZE,)
    assert values.dtype == np.float32
    assert np.array_equal(values, stored["values"])

    preview = fixture.service.preview(captured)
    assert preview == [float(value) for value in values.reshape(-1)[:16]]

    assert fixture.provider.load_calls == 1
    assert fixture.provider.unload_calls == 1
    assert fixture.provider.loaded is False


def test_capture_all_strategy_keeps_the_sequence_axis(fixture: _Fixture) -> None:
    """``all`` stores ``[sequence, hidden]`` and keeps every captured position."""
    captured = fixture.service.capture_text(
        fixture.record.id,
        "abcd",
        layer=1,
        strategy="all",
    )

    assert captured.shape == (4, HIDDEN_SIZE)
    assert captured.position_strategy is PositionStrategy.ALL
    assert fixture.service.read_values(captured).shape == (4, HIDDEN_SIZE)
    assert fixture.provider.loaded is False


def test_capture_rejects_a_layer_above_the_model(fixture: _Fixture) -> None:
    """An out-of-range layer is a typed 422 and persists nothing."""
    with pytest.raises(ValidationFailure):
        fixture.service.capture_text(fixture.record.id, "abc", layer=NUM_LAYERS + 1)

    assert fixture.repositories.representations.records == {}
    assert fixture.repositories.artifacts.refs == {}
    assert fixture.provider.unload_calls == 1
    assert fixture.provider.loaded is False


def test_capture_rejects_an_overlong_sequence(fixture: _Fixture) -> None:
    """A text above the 512-byte ceiling is rejected before the forward pass."""
    with pytest.raises(ValidationFailure):
        fixture.service.capture_text(fixture.record.id, "x" * 513, layer=0)

    assert fixture.provider.forward_calls == 0
    assert fixture.repositories.representations.records == {}
    assert fixture.provider.loaded is False


def test_capture_rejects_empty_text(fixture: _Fixture) -> None:
    """Empty input never reaches the tokenizer or the provider."""
    with pytest.raises(ValidationFailure):
        fixture.service.capture_text(fixture.record.id, "", layer=0)

    assert fixture.provider.load_calls == 0


def test_capture_rejects_an_unknown_model(fixture: _Fixture) -> None:
    """An unregistered model id is a typed 404 before any provider exists."""
    with pytest.raises(NotFoundError):
        fixture.service.capture_text("00000000-0000-7000-8000-000000000999", "abc", layer=0)

    assert fixture.provider.load_calls == 0


def test_capture_rejects_architecture_drift(fixture: _Fixture) -> None:
    """A provider whose measured width disagrees with the record is refused."""
    drifted = FakeProvider(
        model_id=fixture.record.id,
        architecture=fixture.record.architecture.model_copy(update={"hidden_size": 16}),
    )
    service = RepresentationService(
        registry=fixture.registry,  # type: ignore[arg-type]  # duck-typed test seam
        repositories=fixture.repositories,  # type: ignore[arg-type]  # duck-typed test seam
        artifacts=fixture.artifacts,
        clock=fixture.clock,
        provider_factory=lambda _record: drifted,
    )

    with pytest.raises(CaptureError):
        service.capture_text(fixture.record.id, "abc", layer=0)

    assert drifted.unload_calls == 1


def test_capture_batch_reuses_one_provider_lifecycle(fixture: _Fixture) -> None:
    """A batch loads once, unloads once and still produces one row per text."""
    records = fixture.service.capture_batch(fixture.record.id, ["ab", "cd"], layer=0)

    assert len(records) == 2
    assert {record.shape for record in records} == {(HIDDEN_SIZE,)}
    assert records[0].id != records[1].id
    assert fixture.provider.load_calls == 1
    assert fixture.provider.unload_calls == 1
    assert fixture.provider.forward_calls == 2


def test_read_values_detects_artifact_tampering(fixture: _Fixture) -> None:
    """Flipping one stored byte is an integrity failure, never a silently read tensor."""
    captured = fixture.service.capture_text(fixture.record.id, "abc", layer=0)
    path = fixture.artifacts.resolve(captured.artifact_hash)
    tampered = bytearray(path.read_bytes())
    tampered[-1] ^= 0xFF
    path.write_bytes(bytes(tampered))

    with pytest.raises(ArtifactIntegrityError):
        fixture.service.read_values(captured)


def test_preview_validates_its_limit(fixture: _Fixture) -> None:
    """A non-integer, zero or over-ceiling preview length is a typed 422."""
    captured = fixture.service.capture_text(fixture.record.id, "abc", layer=0)
    for limit in (0, -1, 4097, True, "16"):
        with pytest.raises(ValidationFailure):
            fixture.service.preview(captured, limit)  # type: ignore[arg-type]


def test_get_surfaces_a_missing_representation(fixture: _Fixture) -> None:
    """An unknown representation id is a typed 404."""
    with pytest.raises(NotFoundError):
        fixture.service.get("00000000-0000-7000-8000-000000000999")


def test_compare_requires_paired_samples(fixture: _Fixture) -> None:
    """A pooled capture is one sample; the estimators reject it instead of inventing a value."""
    left = fixture.service.capture_text(fixture.record.id, "abc", layer=0)
    right = fixture.service.capture_text(fixture.record.id, "abd", layer=0)

    with pytest.raises(ValidationFailure):
        fixture.service.compare(left.id, right.id)


def test_compare_all_strategy_reports_a_value(fixture: _Fixture) -> None:
    """Two ``all`` captures expose paired positions and produce a bounded report."""
    left = fixture.service.capture_text(fixture.record.id, "abcde", layer=0, strategy="all")
    right = fixture.service.capture_text(fixture.record.id, "abdce", layer=0, strategy="all")

    report = fixture.service.compare(left.id, right.id, method="cka_linear")

    assert report.n == 5
    assert 0.0 <= report.value <= 1.0
    assert report.method == "cka_linear"
    assert report.notes


def test_capture_batch_rejects_an_empty_sequence(fixture: _Fixture) -> None:
    """An empty batch is a typed 422 before a provider is built."""
    with pytest.raises(ValidationFailure):
        fixture.service.capture_batch(fixture.record.id, [], layer=0)

    assert fixture.provider.load_calls == 0


def test_capture_batch_rejects_non_string_items(fixture: _Fixture) -> None:
    """A non-string row is rejected by the service boundary."""
    with pytest.raises(ValidationFailure):
        fixture.service.capture_batch(fixture.record.id, ["ab", 3], layer=0)  # type: ignore[list-item]

    assert fixture.provider.load_calls == 0
