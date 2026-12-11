"""Integration tests for the latent capture/read/similarity endpoints (JC-033/JC-034).

The HTTP layer is exercised through the production middleware and the real repositories/artifact
store. The model provider is a deterministic fake with the same protocol as
:class:`~john_connor.models.provider.LocalTransformerProvider`, injected through the documented
``get_latent_service`` dependency seam, so the fast tests never import torch or load a checkpoint.

The single ``slow`` test loads the real ``moe_v7`` subject when it is present, captures through the
real service and asserts the AC-10 shape ``[64]``; it skips cleanly when the external checkpoint is
absent.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import safetensors.numpy as safetensors_numpy
from fastapi.testclient import TestClient

from integration.api import (
    ApiHarness,
    api_harness,
    build_test_settings,
    role_headers,
)
from john_connor.api.app import create_app
from john_connor.api.routes.latent import get_latent_service
from john_connor.bootstrap import build_container
from john_connor.core.ids import uuid7
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)
from john_connor.models.provider import ForwardResult
from john_connor.representations.service import RepresentationService

pytestmark = [pytest.mark.integration, pytest.mark.api]

RESEARCHER = role_headers("researcher")
AUDITOR = role_headers("auditor")

HIDDEN_SIZE = 8
NUM_LAYERS = 2
VOCAB_SIZE = 256

UNKNOWN_ID = "00000000-0000-7000-8000-000000000999"

REAL_MODEL_ROOT = Path("/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints")
REAL_MOE_V7 = REAL_MODEL_ROOT / "moe_v7"


class FakeProvider:
    """Deterministic provider with the production protocol; no torch, no weights, no network."""

    def __init__(self, *, model_id: str, architecture: ArchitectureSpec) -> None:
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


@dataclass(frozen=True, slots=True)
class LatentHarness:
    """Application harness plus the registered fake model and its provider."""

    api: ApiHarness
    model_id: str
    provider: FakeProvider

    def capture(self, **payload: Any) -> Any:
        """POST one capture with the researcher capability."""
        body = {"model_id": self.model_id, "text": "abc", "layer": 2, "strategy": "mean"}
        body.update(payload)
        return self.api.client.post("/api/v1/latent/capture", json=body, headers=RESEARCHER)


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


def _model_record(api: ApiHarness) -> ModelRecord:
    architecture = _architecture()
    source = api.model_root / "latent_fake"
    source.mkdir(parents=True, exist_ok=True)
    return ModelRecord(
        id=str(uuid7(api.container.clock)),
        name="latent_fake",
        architecture=architecture,
        fingerprint=ModelFingerprint(
            weights_digest="c" * 64,
            config_digest="d" * 64,
            param_count=128,
            tensor_count=4,
            file_size_bytes=4096,
            architecture=architecture,
        ),
        source_path=str(source),
        source_kind=SourceKind.LOCAL_DIR,
        provenance_status=ProvenanceStatus.EXPERIMENTAL,
        created_at=datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC),
    )


@pytest.fixture
def harness(tmp_path: Path, synthetic_checkpoint: Path) -> Iterator[LatentHarness]:
    """Real API stack with a fake provider injected through the latent service dependency."""
    with api_harness(tmp_path, synthetic_checkpoint) as api:
        record = _model_record(api)
        api.container.repositories.models.add(record)
        provider = FakeProvider(model_id=record.id, architecture=record.architecture)
        service = RepresentationService(
            registry=api.container.registry,
            repositories=api.container.repositories,
            artifacts=api.container.artifacts,
            clock=api.container.clock,
            provider_factory=lambda _record: provider,
        )
        application = api.client.app
        application.dependency_overrides[get_latent_service] = lambda: service
        yield LatentHarness(api=api, model_id=record.id, provider=provider)


def test_capture_returns_a_persisted_representation(harness: LatentHarness) -> None:
    """``POST /latent/capture`` is a 201 with metadata, statistics and a content hash."""
    response = harness.capture()

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["model_id"] == harness.model_id
    assert body["layer_index"] == 2
    assert body["position_strategy"] == "mean"
    assert body["shape"] == [HIDDEN_SIZE]
    assert body["dtype"] == "float32"
    assert body["stats"]["finite_fraction"] == 1.0
    for key in ("mean", "std", "norm", "min", "max"):
        assert np.isfinite(body["stats"][key])
    assert len(body["artifact_hash"]) == 64
    assert harness.provider.loaded is False

    stored = harness.api.container.repositories.representations.get(body["id"])
    assert stored.artifact_hash == body["artifact_hash"]
    assert stored.shape == (HIDDEN_SIZE,)


def test_get_returns_metadata_stats_and_preview(harness: LatentHarness) -> None:
    """``GET /latent/{id}`` round-trips the record and previews verified artifact values."""
    created = harness.capture(text="hello").json()

    response = harness.api.client.get(f"/api/v1/latent/{created['id']}", headers=AUDITOR)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["representation"] == created
    assert len(body["preview"]) == HIDDEN_SIZE
    assert all(np.isfinite(value) for value in body["preview"])

    stored = safetensors_numpy.load(
        harness.api.container.artifacts.read_bytes(created["artifact_hash"])
    )
    values = stored["values"].reshape(-1)
    assert body["preview"] == [float(value) for value in values[:HIDDEN_SIZE]]


def test_get_unknown_representation_is_404(harness: LatentHarness) -> None:
    """An unknown representation id is the single error envelope with a 404 status."""
    response = harness.api.client.get(f"/api/v1/latent/{UNKNOWN_ID}", headers=AUDITOR)

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "jc.resource.not_found"
    assert error["request_id"]
    assert "details" not in error


def test_capture_requires_the_researcher_capability(harness: LatentHarness) -> None:
    """The auditor role is rejected before the service is entered."""
    body = {
        "model_id": harness.model_id,
        "text": "abc",
        "layer": 0,
        "strategy": "mean",
    }

    response = harness.api.client.post(
        "/api/v1/latent/capture",
        json=body,
        headers=AUDITOR,
    )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "jc.api.role_denied"
    assert harness.api.container.repositories.representations.list_for_model(harness.model_id) == []


def test_capture_rejects_an_unknown_model(harness: LatentHarness) -> None:
    """A valid but unregistered model UUID is a 404 from the registry lookup."""
    response = harness.capture(model_id=UNKNOWN_ID)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "jc.resource.not_found"


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({"text": ""}, "text"),
        ({"layer": -1}, "layer"),
        ({"layer": NUM_LAYERS + 1}, "layer"),
        ({"strategy": "slice"}, "start"),
        ({"strategy": "mean", "start": 0, "end": 2}, "start"),
        ({"strategy": "unknown"}, "strategy"),
    ],
)
def test_capture_rejects_invalid_bodies(
    harness: LatentHarness,
    payload: dict[str, Any],
    field: str,
) -> None:
    """Field-level violations are 422 envelopes with the offending location and no echo of input."""
    response = harness.capture(**payload)

    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"]
    assert error["request_id"]
    details = error.get("details")
    assert details is not None
    rendered = repr(details)
    assert field in rendered


def test_capture_requires_a_slice_window(harness: LatentHarness) -> None:
    """Slice bounds are validated against the encoded sequence length."""
    invalid = harness.capture(strategy="slice", start=2, end=2)
    assert invalid.status_code == 422

    valid = harness.capture(text="abcd", layer=0, strategy="slice", start=1, end=3)
    assert valid.status_code == 201, valid.text
    assert valid.json()["shape"] == [HIDDEN_SIZE]
    assert valid.json()["position_strategy"] == "slice"


def test_similarity_compares_two_stored_representations(harness: LatentHarness) -> None:
    """Two ``all`` captures expose paired positions and produce a bounded report."""
    left = harness.capture(text="abcde", layer=0, strategy="all").json()
    right = harness.capture(text="abdce", layer=0, strategy="all").json()

    response = harness.api.client.post(
        "/api/v1/latent/similarity",
        json={"left_id": left["id"], "right_id": right["id"], "method": "cka_linear"},
        headers=RESEARCHER,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["left_id"] == left["id"]
    assert body["right_id"] == right["id"]
    assert body["method"] == "cka_linear"
    assert body["n"] == 5
    assert 0.0 <= body["value"] <= 1.0
    assert body["notes"]


def test_similarity_requires_the_researcher_capability(harness: LatentHarness) -> None:
    """The auditor role cannot run the estimator."""
    left = harness.capture(text="abcde", layer=0, strategy="all").json()
    right = harness.capture(text="abdce", layer=0, strategy="all").json()

    response = harness.api.client.post(
        "/api/v1/latent/similarity",
        json={"left_id": left["id"], "right_id": right["id"]},
        headers=AUDITOR,
    )

    assert response.status_code == 403


def test_similarity_rejects_mismatched_sample_counts(harness: LatentHarness) -> None:
    """A 3-position and a 5-position capture are not paired observations."""
    short = harness.capture(text="abc", layer=0, strategy="all").json()
    long = harness.capture(text="abcde", layer=0, strategy="all").json()

    response = harness.api.client.post(
        "/api/v1/latent/similarity",
        json={"left_id": short["id"], "right_id": long["id"]},
        headers=RESEARCHER,
    )

    assert response.status_code == 422


def test_similarity_rejects_a_pooled_single_sample(harness: LatentHarness) -> None:
    """A pooled representation is one sample; the estimators require at least two."""
    left = harness.capture(text="abc", layer=0).json()
    right = harness.capture(text="abd", layer=0).json()

    response = harness.api.client.post(
        "/api/v1/latent/similarity",
        json={"left_id": left["id"], "right_id": right["id"]},
        headers=RESEARCHER,
    )

    assert response.status_code == 422


def test_similarity_unknown_representation_is_404(harness: LatentHarness) -> None:
    """Either id missing is a 404 before any artifact is read."""
    created = harness.capture(text="abcde", layer=0, strategy="all").json()

    response = harness.api.client.post(
        "/api/v1/latent/similarity",
        json={"left_id": created["id"], "right_id": UNKNOWN_ID},
        headers=RESEARCHER,
    )

    assert response.status_code == 404


def test_similarity_rejects_an_unknown_method(harness: LatentHarness) -> None:
    """The estimator identifier is a closed set at the HTTP boundary."""
    left = harness.capture(text="abcde", layer=0, strategy="all").json()
    right = harness.capture(text="abdce", layer=0, strategy="all").json()

    response = harness.api.client.post(
        "/api/v1/latent/similarity",
        json={"left_id": left["id"], "right_id": right["id"], "method": "mi"},
        headers=RESEARCHER,
    )

    assert response.status_code == 422


@pytest.mark.slow
def test_real_moe_v7_capture_through_the_api(tmp_path: Path) -> None:
    """Load ``moe_v7`` on CPU and capture layer 2 for ``"john connor"`` as ``[64]``."""
    if not REAL_MOE_V7.is_dir():
        pytest.skip(f"real subject checkpoint is absent: {REAL_MOE_V7}")

    settings = build_test_settings(
        tmp_path,
        REAL_MODEL_ROOT,
        rate_limit_per_minute=6000,
    )
    container = build_container(settings)
    application = create_app(settings=settings, container=container)
    with TestClient(application, client=("testclient", 50_000)) as client:
        ingested = client.post(
            "/api/v1/models/ingest",
            json={"path": str(REAL_MOE_V7), "name": "moe_v7"},
            headers=role_headers("operator"),
        )
        assert ingested.status_code == 201, ingested.text
        model_id = ingested.json()["id"]

        captured = client.post(
            "/api/v1/latent/capture",
            json={
                "model_id": model_id,
                "text": "john connor",
                "layer": 2,
                "strategy": "mean",
            },
            headers=RESEARCHER,
        )
        assert captured.status_code == 201, captured.text
        body = captured.json()
        assert body["shape"] == [64]
        assert body["dtype"] == "float32"
        assert body["position_strategy"] == "mean"
        assert body["stats"]["finite_fraction"] == 1.0
        assert np.isfinite(body["stats"]["mean"])
        assert np.isfinite(body["stats"]["norm"])

        detail = client.get(f"/api/v1/latent/{body['id']}", headers=AUDITOR)
        assert detail.status_code == 200, detail.text
        assert len(detail.json()["preview"]) == 16
        assert all(np.isfinite(value) for value in detail.json()["preview"])
