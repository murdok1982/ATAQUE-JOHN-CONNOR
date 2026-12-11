"""Integration tests for the typed repositories.

These tests are the executable evidence for JC-013 and for the storage half of
``ARCHITECTURE.md §3`` and ``§2.5``:

* every repository round-trips through a real migrated SQLite database (``tmp_path``), with the
  production migration runner, real foreign keys and the real append-only/write-once triggers;
* every failure is a typed :class:`JCError` - a constraint violation is a ``ConflictError``, a
  missing row is a ``NotFoundError``, and a malformed input is a ``ValidationFailure``;
* list methods report correct totals and pagination windows;
* the run, message and adapter state machines reject every illegal transition;
* trust updates are optimistically versioned (a stale writer loses);
* the audit chain is contiguous, tamper-evident (20 entries, direct-SQL tamper detected) and safe
  under interleaved appends from two containers;
* a forced failure inside :meth:`Repositories.transaction` rolls every write back.

Prerequisite rows are built from the real domain entities with deterministic identifiers, so a
constraint failure can only be the constraint under test.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from john_connor.adapters.entity import AdapterRecord, AdapterStatus
from john_connor.core.clock import FixedClock
from john_connor.core.errors import (
    ConflictError,
    IntegrityError,
    NotFoundError,
    ValidationFailure,
)
from john_connor.core.hashing import sha256_text
from john_connor.experiments.definition import (
    ExperimentDefinition,
    ExperimentStatus,
    Stage,
)
from john_connor.models.entities import (
    ArchitectureSpec,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)
from john_connor.protocol.envelope import JCLPEnvelope
from john_connor.representations.entity import (
    PositionStrategy,
    RepresentationRecord,
    RepresentationStats,
)
from john_connor.storage.artifacts import ArtifactKind, ArtifactRef
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import (
    AUDIT_GENESIS_HASH,
    EVENT_HASH_FIELDS,
    AdaptersRepository,
    ArtifactRecord,
    ArtifactsRepository,
    AuditEntry,
    AuditRepository,
    ChainVerification,
    DatabaseBusyError,
    EventSeverity,
    EventsRepository,
    ExperimentsRepository,
    MessageRecord,
    MessagesRepository,
    MessageStatus,
    ModelsRepository,
    PoliciesRepository,
    PolicyEffect,
    Repositories,
    RepresentationsRepository,
    RunsRepository,
    RunStatus,
    TrustRepository,
    TrustStatus,
    TrustSubjectKind,
    compute_event_hash,
    format_utc_instant,
)

pytestmark = pytest.mark.integration

CREATED_AT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
LATER = CREATED_AT + timedelta(minutes=5)

MODEL_ID = "00000000-0000-7000-8000-000000000001"
MODEL_B_ID = "00000000-0000-7000-8000-000000000002"
RUN_ID = "00000000-0000-7000-8000-000000000010"
REPRESENTATION_ID = "00000000-0000-7000-8000-000000000020"
ADAPTER_ID = "00000000-0000-7000-8000-000000000030"
EXPERIMENT_ID = "00000000-0000-7000-8000-000000000040"
EXPERIMENT_B_ID = "00000000-0000-7000-8000-000000000041"
REQUEST_ID = "00000000-0000-7000-8000-000000000050"
MESSAGE_ID = "00000000-0000-7000-8000-000000000060"
MESSAGE_B_ID = "00000000-0000-7000-8000-000000000061"
MESSAGE_C_ID = "00000000-0000-7000-8000-000000000062"

PAYLOAD_HASH = sha256_text("payload:tensor:v7:layer2")
TAMPERED_PAYLOAD_HASH = sha256_text("payload:tensor:v7:layer2:tampered")
EVENT_DETAIL = '{"decision":"DENY","reason":"SIGNATURE_INVALID"}'


# --------------------------------------------------------------------------------------------------
# Deterministic builders
# --------------------------------------------------------------------------------------------------


def _digest(label: str) -> str:
    """Return a deterministic 64-hex digest for content-addressed fixtures."""
    return sha256_text(label)


def _sharded_path(digest: str) -> str:
    """Return the store-relative sharded path an ``ArtifactRef`` requires."""
    return f"{digest[:2]}/{digest[2:4]}/{digest}"


def _nonce(value: int) -> str:
    """Return a deterministic 32-hex (128-bit) nonce."""
    return f"{value:032x}"


def _architecture(**overrides: Any) -> ArchitectureSpec:
    payload: dict[str, Any] = {
        "architecture": "Qwen2MoeForCausalLM",
        "family": "qwen2_moe",
        "hidden_size": 64,
        "num_layers": 2,
        "vocab_size": 256,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "intermediate_size": 128,
        "dtype": "float32",
        "num_experts": 2,
        "experts_per_tok": 1,
        "model_type": "qwen2_moe",
    }
    payload.update(overrides)
    return ArchitectureSpec.model_validate(payload)


def _model(
    *,
    model_id: str = MODEL_ID,
    name: str = "moe_v7",
    weights_digest: str | None = None,
    config_digest: str | None = None,
    provenance: ProvenanceStatus = ProvenanceStatus.EXPERIMENTAL,
    manifest: str | None = None,
    notes: str | None = "Untrained checkpoint: experimental evidence only.",
    architecture: ArchitectureSpec | None = None,
    created_at: datetime = CREATED_AT,
) -> ModelRecord:
    spec = _architecture() if architecture is None else architecture
    fingerprint = ModelFingerprint.model_validate(
        {
            "weights_digest": _digest(f"weights:{name}")
            if weights_digest is None
            else weights_digest,
            "config_digest": _digest(f"config:{name}") if config_digest is None else config_digest,
            "param_count": 2_623_296,
            "tensor_count": 79,
            "file_size_bytes": 10_501_888,
            "architecture": spec.model_dump(),
        }
    )
    return ModelRecord.model_validate(
        {
            "id": model_id,
            "name": name,
            "architecture": spec.model_dump(),
            "fingerprint": fingerprint.model_dump(),
            "source_path": f"/models/{name}",
            "source_kind": SourceKind.LOCAL_DIR,
            "provenance_status": provenance,
            "provenance_manifest_id": manifest,
            "notes": notes,
            "created_at": created_at,
        }
    )


def _representation(
    *,
    representation_id: str = REPRESENTATION_ID,
    model_id: str = MODEL_ID,
    run_id: str | None = None,
    layer: int = 2,
    artifact_hash: str = PAYLOAD_HASH,
    created_at: datetime = CREATED_AT,
) -> RepresentationRecord:
    return RepresentationRecord.model_validate(
        {
            "id": representation_id,
            "model_id": model_id,
            "run_id": run_id,
            "layer_index": layer,
            "position_strategy": PositionStrategy.MEAN,
            "shape": (11, 64),
            "dtype": "float32",
            "stats": RepresentationStats(
                mean=0.125,
                std=0.75,
                norm=8.0,
                min=-1.0,
                max=1.0,
                finite_fraction=1.0,
            ).model_dump(),
            "artifact_hash": artifact_hash,
            "created_at": created_at,
        }
    )


def _adapter(
    *,
    adapter_id: str = ADAPTER_ID,
    name: str = "affine-v7-v8",
    artifact_hash: str | None = None,
    r2_score: float | None = 0.42,
    baseline_delta: float | None = 0.11,
    status: AdapterStatus = AdapterStatus.FITTED,
    created_at: datetime = CREATED_AT,
) -> AdapterRecord:
    return AdapterRecord.model_validate(
        {
            "id": adapter_id,
            "name": name,
            "adapter_type": "affine",
            "src_model_id": MODEL_ID,
            "dst_model_id": MODEL_B_ID,
            "src_dim": 64,
            "dst_dim": 64,
            "parameter_count": 4_160,
            "artifact_hash": _digest(f"adapter:{name}") if artifact_hash is None else artifact_hash,
            "manifest_hash": _digest(f"adapter-manifest:{name}"),
            "train_run_id": None,
            "r2_score": r2_score,
            "baseline_delta": baseline_delta,
            "status": status,
            "created_at": created_at,
        }
    )


def _experiment(
    *,
    experiment_id: str = EXPERIMENT_ID,
    slug: str = "EXP-S1-001",
    status: ExperimentStatus = ExperimentStatus.DRAFT,
    stage: Stage = Stage.STAGE_1,
    tolerance: float = 0.05,
    design: dict[str, Any] | None = None,
    created_at: datetime = CREATED_AT,
) -> ExperimentDefinition:
    return ExperimentDefinition.model_validate(
        {
            "id": experiment_id,
            "slug": slug,
            "title": "Cross-model latent transfer at layer 2",
            "stage": int(stage),
            "hypothesis_refs": ["H1", "H3"],
            "design": {
                "datasets": ["synthetic_moe"],
                "models": ["moe_v7", "moe_v8"],
                "seeds": [0, 1],
                "metrics": ["cosine_similarity", "r2"],
            }
            if design is None
            else design,
            "tolerance": tolerance,
            "status": status,
            "created_at": created_at,
        }
    )


def _artifact(
    digest: str,
    *,
    kind: ArtifactKind = ArtifactKind.TENSOR,
    media_type: str = "application/x-safetensors",
    size_bytes: int = 4096,
    created_at: datetime = CREATED_AT,
) -> ArtifactRef:
    return ArtifactRef(
        hash=digest,
        kind=kind,
        media_type=media_type,
        size_bytes=size_bytes,
        path=_sharded_path(digest),
        created_at=created_at,
    )


def _envelope(
    *,
    message_id: str = MESSAGE_ID,
    nonce: str | None = None,
    payload_hash: str = PAYLOAD_HASH,
    timestamp: datetime = CREATED_AT,
    ttl_seconds: int = 300,
    signed: bool = True,
    metadata: dict[str, str] | None = None,
) -> JCLPEnvelope:
    payload: dict[str, Any] = {
        "protocol_version": 1,
        "message_id": message_id,
        "sender_identity": "sender-alpha",
        "recipient_identity": "recipient-beta",
        "sender_model_id": MODEL_ID,
        "recipient_model_id": MODEL_B_ID,
        "adapter_id": None,
        "representation_type": "hidden_state",
        "tensor_schema": {
            "dtype": "float32",
            "shape": [11, 64],
            "encoding": "safetensors",
        },
        "semantic_task": "semantic_equivalence",
        "context_id": None,
        "timestamp": timestamp,
        "expires_at": timestamp + timedelta(seconds=ttl_seconds),
        "nonce": _nonce(1) if nonce is None else nonce,
        "payload_hash": payload_hash,
        "signed_digest": _digest(f"signed:{message_id}") if signed else None,
        "signature": "ab" * 64 if signed else None,
        "signer_key_id": "key-alpha" if signed else None,
        "authorization_scope": {
            "capabilities": ("latent.submit",),
            "max_uses": 3,
            "issued_by": "operator-alpha",
        },
        "provenance_chain": (_digest("manifest:moe_v7"),),
        "metadata": {"tenant": "local"} if metadata is None else metadata,
    }
    return JCLPEnvelope.model_validate(payload)


# --------------------------------------------------------------------------------------------------
# Fixtures and seeding helpers
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def clock() -> FixedClock:
    """A frozen UTC clock so generated ids and timestamps are deterministic."""
    return FixedClock(CREATED_AT)


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    """A file-backed database under the test's temporary directory."""
    instance = Database(tmp_path / "jc.db")
    try:
        yield instance
    finally:
        instance.dispose()


@pytest.fixture
def repos(database: Database, clock: FixedClock) -> Repositories:
    """A migrated database behind the repository container."""
    MigrationRunner(database).migrate()
    return Repositories(database, clock=clock)


def _seed_models(repos: Repositories) -> tuple[ModelRecord, ModelRecord]:
    first = repos.models.add(_model())
    second = repos.models.add(_model(model_id=MODEL_B_ID, name="moe_v8"))
    return first, second


def _seed_locked_experiment(repos: Repositories) -> ExperimentDefinition:
    definition = repos.experiments.add(_experiment())
    return repos.experiments.lock(definition.id)


def _seed_run(repos: Repositories) -> str:
    """Create and start one run of a locked experiment."""
    _seed_locked_experiment(repos)
    run = repos.runs.create(
        EXPERIMENT_ID,
        seed=0,
        config_json={"k": 1},
        env_json={"python": "3.12"},
        manifest_hash=_digest("manifest:run:0"),
    )
    repos.runs.start(run.id)
    return run.id


def _seed_message(repos: Repositories, envelope: JCLPEnvelope | None = None) -> MessageRecord:
    _seed_models(repos)
    repos.artifacts.register(_artifact(PAYLOAD_HASH))
    return repos.messages.add(_envelope() if envelope is None else envelope)


def _event_kwargs(
    *,
    occurred_at: datetime = CREATED_AT,
    severity: str = "HIGH",
    category: str = "SIGNATURE_INVALID",
    source: str = "pipeline",
    actor_role: str = "system",
    request_id: str = REQUEST_ID,
    detail_json: str = EVENT_DETAIL,
    message_id: str | None = None,
    policy_id: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    return {
        "occurred_at": occurred_at,
        "severity": severity,
        "category": category,
        "source": source,
        "actor_role": actor_role,
        "request_id": request_id,
        "detail_json": detail_json,
        "message_id": message_id,
        "policy_id": policy_id,
        "model_id": model_id,
    }


def _append_event(repos: Repositories, prev_hash: str = AUDIT_GENESIS_HASH, **overrides: Any):
    kwargs = _event_kwargs(**overrides)
    hashable = dict(kwargs)
    hashable["occurred_at"] = format_utc_instant(kwargs["occurred_at"])
    entry_hash = compute_event_hash(prev_hash, {key: hashable[key] for key in EVENT_HASH_FIELDS})
    return repos.events.append(**kwargs, prev_hash=prev_hash, entry_hash=entry_hash)


# --------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------


def test_model_round_trip_preserves_every_field(repos: Repositories) -> None:
    original = _model()
    stored = repos.models.add(original)

    assert stored == original
    assert repos.models.get(original.id) == original
    assert repos.models.get_by_name(original.name) == original
    assert repos.models.get_by_weights_digest(original.fingerprint.weights_digest) == original

    # The architecture context travels in `notes`; the human text is still exact.
    assert stored.notes == original.notes
    assert stored.architecture == original.architecture
    assert stored.fingerprint.file_size_bytes == original.fingerprint.file_size_bytes


def test_model_round_trip_without_notes(repos: Repositories) -> None:
    original = _model(notes=None)
    stored = repos.models.add(original)

    assert stored.notes is None
    assert repos.models.get(original.id) == original


def test_models_list_reports_totals_and_filters_provenance(repos: Repositories) -> None:
    first = repos.models.add(_model())
    repos.models.add(_model(model_id=MODEL_B_ID, name="moe_v8"))
    manifest = repos.artifacts.register(
        _artifact(
            _digest("manifest:moe_v7"), kind=ArtifactKind.MANIFEST, media_type="application/json"
        )
    )
    verified = repos.models.update_provenance(
        first.id,
        ProvenanceStatus.VERIFIED,
        manifest.hash,
    )

    page, total = repos.models.list()
    assert total == 2
    assert {record.id for record in page} == {MODEL_ID, MODEL_B_ID}

    verified_page, verified_total = repos.models.list(provenance=ProvenanceStatus.VERIFIED)
    assert verified_total == 1
    assert verified_page == [verified]


def test_models_list_paginates_without_overlap(repos: Repositories) -> None:
    repos.models.add(_model())
    repos.models.add(_model(model_id=MODEL_B_ID, name="moe_v8"))
    repos.models.add(_model(model_id="00000000-0000-7000-8000-000000000003", name="moe_v9"))

    first_page, total = repos.models.list(limit=2, offset=0)
    second_page, _ = repos.models.list(limit=2, offset=2)

    assert total == 3
    assert len(first_page) == 2
    assert len(second_page) == 1
    assert {record.id for record in first_page}.isdisjoint({record.id for record in second_page})


def test_duplicate_model_name_is_a_conflict(repos: Repositories) -> None:
    repos.models.add(_model())

    with pytest.raises(ConflictError):
        repos.models.add(_model(model_id=MODEL_B_ID))


def test_missing_rows_raise_not_found(repos: Repositories) -> None:
    unknown = "00000000-0000-7000-8000-0000000000ff"

    with pytest.raises(NotFoundError):
        repos.models.get(unknown)
    with pytest.raises(NotFoundError):
        repos.models.get_by_name("absent")
    with pytest.raises(NotFoundError):
        repos.models.get_by_weights_digest(_digest("absent"))
    with pytest.raises(NotFoundError):
        repos.models.update_provenance(unknown, ProvenanceStatus.DECLARED, None)
    with pytest.raises(NotFoundError):
        repos.models.delete(unknown)
    with pytest.raises(NotFoundError):
        repos.representations.get(unknown)
    with pytest.raises(NotFoundError):
        repos.experiments.get(unknown)
    with pytest.raises(NotFoundError):
        repos.runs.get(unknown)
    with pytest.raises(NotFoundError):
        repos.artifacts.get(_digest("absent"))
    with pytest.raises(NotFoundError):
        repos.messages.get_by_message_id(unknown)
    with pytest.raises(NotFoundError):
        repos.trust.get("absent", TrustSubjectKind.SENDER)
    with pytest.raises(NotFoundError):
        repos.policies.get(unknown)
    with pytest.raises(NotFoundError):
        repos.adapters.get(unknown)


def test_update_provenance_links_a_registered_manifest(repos: Repositories) -> None:
    record = repos.models.add(_model())
    manifest = repos.artifacts.register(
        _artifact(
            _digest("manifest:moe_v7"), kind=ArtifactKind.MANIFEST, media_type="application/json"
        )
    )

    updated = repos.models.update_provenance(record.id, "VERIFIED", manifest.hash)

    assert updated.provenance_status is ProvenanceStatus.VERIFIED
    assert updated.provenance_manifest_id == manifest.hash
    assert repos.models.get(record.id) == updated


def test_update_provenance_rejects_verified_without_manifest(repos: Repositories) -> None:
    record = repos.models.add(_model())

    with pytest.raises(ValidationFailure):
        repos.models.update_provenance(record.id, ProvenanceStatus.VERIFIED, None)


def test_update_provenance_with_unknown_manifest_is_a_conflict(repos: Repositories) -> None:
    record = repos.models.add(_model())

    with pytest.raises(ConflictError):
        repos.models.update_provenance(record.id, ProvenanceStatus.DECLARED, _digest("absent"))


def test_delete_model_referenced_by_representation_is_a_conflict(repos: Repositories) -> None:
    repos.models.add(_model())
    repos.artifacts.register(_artifact(PAYLOAD_HASH))
    repos.representations.add(_representation())

    with pytest.raises(ConflictError):
        repos.models.delete(MODEL_ID)


def test_delete_unreferenced_model_succeeds(repos: Repositories) -> None:
    repos.models.add(_model())

    repos.models.delete(MODEL_ID)

    with pytest.raises(NotFoundError):
        repos.models.get(MODEL_ID)


# --------------------------------------------------------------------------------------------------
# Representations
# --------------------------------------------------------------------------------------------------


def test_representation_round_trip_and_layer_filter(repos: Repositories) -> None:
    repos.models.add(_model())
    second_hash = _digest("payload:tensor:v7:layer3")
    repos.artifacts.register(_artifact(PAYLOAD_HASH))
    repos.artifacts.register(_artifact(second_hash))

    layer_two = repos.representations.add(_representation())
    layer_three = repos.representations.add(
        _representation(
            representation_id="00000000-0000-7000-8000-000000000021",
            layer=3,
            artifact_hash=second_hash,
        )
    )

    assert repos.representations.get(layer_two.id) == layer_two
    assert repos.representations.list_for_model(MODEL_ID) == [layer_two, layer_three]
    assert repos.representations.list_for_model(MODEL_ID, layer=3) == [layer_three]
    assert repos.representations.list_for_model(MODEL_ID, layer=0) == []


def test_representation_requires_existing_model_and_artifact(repos: Repositories) -> None:
    with pytest.raises(ConflictError):
        repos.representations.add(_representation())

    repos.models.add(_model())
    with pytest.raises(ConflictError):
        repos.representations.add(_representation())


# --------------------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------------------


def test_experiment_round_trip_including_design_and_tolerance(repos: Repositories) -> None:
    definition = _experiment(tolerance=0.125)
    stored = repos.experiments.add(definition)

    assert stored == definition
    assert repos.experiments.get(definition.id) == definition
    assert repos.experiments.get_by_slug(definition.slug) == definition
    assert stored.design == definition.design
    assert stored.tolerance == pytest.approx(0.125)


def test_duplicate_experiment_slug_is_a_conflict(repos: Repositories) -> None:
    repos.experiments.add(_experiment())

    with pytest.raises(ConflictError):
        repos.experiments.add(_experiment(experiment_id=EXPERIMENT_B_ID))


def test_experiment_lock_is_idempotent_and_archival_is_terminal(repos: Repositories) -> None:
    draft = repos.experiments.add(_experiment())
    locked = repos.experiments.lock(draft.id)
    again = repos.experiments.lock(draft.id)

    assert locked.status is ExperimentStatus.LOCKED
    assert again == locked

    archived = repos.experiments.add(
        _experiment(
            experiment_id=EXPERIMENT_B_ID,
            slug="EXP-S1-002",
            status=ExperimentStatus.ARCHIVED,
        )
    )
    with pytest.raises(ConflictError):
        repos.experiments.lock(archived.id)


def test_experiments_list_orders_filters_and_paginates(repos: Repositories) -> None:
    first = repos.experiments.add(_experiment())
    second = repos.experiments.add(_experiment(experiment_id=EXPERIMENT_B_ID, slug="EXP-S1-002"))
    repos.experiments.lock(second.id)

    everything = repos.experiments.list()
    locked = repos.experiments.list(status=ExperimentStatus.LOCKED)
    page = repos.experiments.list(limit=1, offset=1)

    assert {item.id for item in everything} == {first.id, second.id}
    assert [item.id for item in locked] == [second.id]
    assert len(page) == 1


# --------------------------------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------------------------------


def test_run_lifecycle_happy_paths(repos: Repositories) -> None:
    _seed_locked_experiment(repos)
    queued = repos.runs.create(
        EXPERIMENT_ID,
        seed=0,
        config_json='{"echo":1}',
        env_json={"python": "3.12"},
        manifest_hash=_digest("manifest:0"),
    )
    assert queued.status is RunStatus.QUEUED
    assert queued.started_at is None
    assert queued.finished_at is None
    assert queued.config_json == '{"echo":1}'

    running = repos.runs.start(queued.id)
    assert running.status is RunStatus.RUNNING
    assert running.started_at == CREATED_AT

    succeeded = repos.runs.finish(queued.id, RunStatus.SUCCEEDED)
    assert succeeded.status is RunStatus.SUCCEEDED
    assert succeeded.finished_at == CREATED_AT
    assert repos.runs.get(queued.id).status is RunStatus.SUCCEEDED

    failed = repos.runs.create(
        EXPERIMENT_ID,
        seed=1,
        config_json={},
        env_json={},
        manifest_hash=_digest("manifest:1"),
    )
    repos.runs.start(failed.id)
    failed_done = repos.runs.finish(failed.id, "FAILED", error="ModelLoadError: header invalid")
    assert failed_done.status is RunStatus.FAILED
    assert failed_done.error == "ModelLoadError: header invalid"

    cancelled = repos.runs.create(
        EXPERIMENT_ID,
        seed=2,
        config_json={},
        env_json={},
        manifest_hash=_digest("manifest:2"),
    )
    repos.runs.start(cancelled.id)
    assert repos.runs.finish(cancelled.id, "CANCELLED").status is RunStatus.CANCELLED

    listed = repos.runs.list_for_experiment(EXPERIMENT_ID)
    assert [run.id for run in listed] == sorted(run.id for run in (queued, failed, cancelled))


def test_run_transition_matrix_rejects_illegal_moves(repos: Repositories) -> None:
    _seed_locked_experiment(repos)
    queued = repos.runs.create(
        EXPERIMENT_ID,
        seed=0,
        config_json={},
        env_json={},
        manifest_hash=_digest("manifest:0"),
    )

    with pytest.raises(ConflictError):
        repos.runs.finish(queued.id, RunStatus.SUCCEEDED)
    with pytest.raises(NotFoundError):
        repos.runs.start("00000000-0000-7000-8000-0000000000ff")

    repos.runs.start(queued.id)
    with pytest.raises(ConflictError):
        repos.runs.start(queued.id)

    repos.runs.finish(queued.id, RunStatus.FAILED, error="boom")
    with pytest.raises(ConflictError):
        repos.runs.finish(queued.id, RunStatus.CANCELLED)


def test_run_terminal_state_rules(repos: Repositories) -> None:
    _seed_locked_experiment(repos)
    run = repos.runs.create(
        EXPERIMENT_ID,
        seed=0,
        config_json={},
        env_json={},
        manifest_hash=_digest("manifest:0"),
    )
    repos.runs.start(run.id)

    with pytest.raises(ValidationFailure):
        repos.runs.finish(run.id, RunStatus.FAILED)
    with pytest.raises(ValidationFailure):
        repos.runs.finish(run.id, RunStatus.SUCCEEDED, error="not allowed")
    with pytest.raises(ValidationFailure):
        repos.runs.finish(run.id, RunStatus.RUNNING)


def test_run_requires_a_locked_experiment(repos: Repositories) -> None:
    repos.experiments.add(_experiment())

    with pytest.raises(ConflictError):
        repos.runs.create(
            EXPERIMENT_ID,
            seed=0,
            config_json={},
            env_json={},
            manifest_hash=_digest("manifest:0"),
        )
    with pytest.raises(NotFoundError):
        repos.runs.create(
            "00000000-0000-7000-8000-0000000000ff",
            seed=0,
            config_json={},
            env_json={},
            manifest_hash=_digest("manifest:0"),
        )


def test_run_unique_triple_is_a_conflict(repos: Repositories) -> None:
    _seed_locked_experiment(repos)
    repos.runs.create(
        EXPERIMENT_ID,
        seed=7,
        config_json={},
        env_json={},
        manifest_hash=_digest("manifest:7"),
    )

    with pytest.raises(ConflictError):
        repos.runs.create(
            EXPERIMENT_ID,
            seed=7,
            config_json={},
            env_json={},
            manifest_hash=_digest("manifest:7"),
        )


def test_run_input_validation(repos: Repositories) -> None:
    _seed_locked_experiment(repos)

    with pytest.raises(ValidationFailure):
        repos.runs.create(
            EXPERIMENT_ID, seed=-1, config_json={}, env_json={}, manifest_hash=_digest("m")
        )
    with pytest.raises(ValidationFailure):
        repos.runs.create(
            EXPERIMENT_ID, seed=0, config_json="not json", env_json={}, manifest_hash=_digest("m")
        )
    with pytest.raises(ValidationFailure):
        repos.runs.create(
            EXPERIMENT_ID, seed=0, config_json=[], env_json={}, manifest_hash=_digest("m")
        )
    with pytest.raises(ValidationFailure):
        repos.runs.create(EXPERIMENT_ID, seed=0, config_json={}, env_json={}, manifest_hash="short")


# --------------------------------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------------------------------


def test_artifact_register_is_idempotent_on_hash(repos: Repositories) -> None:
    reference = _artifact(PAYLOAD_HASH)
    first = repos.artifacts.register(reference)
    again = repos.artifacts.register(
        _artifact(PAYLOAD_HASH, created_at=LATER),
    )

    assert isinstance(first, ArtifactRecord)
    assert first.hash == PAYLOAD_HASH
    assert first.kind is ArtifactKind.TENSOR
    assert first.size_bytes == 4096
    assert again == first
    assert again.created_at == CREATED_AT
    assert repos.artifacts.get(PAYLOAD_HASH) == first


def test_artifact_metadata_mismatch_is_a_conflict(repos: Repositories) -> None:
    repos.artifacts.register(_artifact(PAYLOAD_HASH))

    with pytest.raises(ConflictError):
        repos.artifacts.register(_artifact(PAYLOAD_HASH, kind=ArtifactKind.REPORT))
    with pytest.raises(ConflictError):
        repos.artifacts.register(_artifact(PAYLOAD_HASH, media_type="application/octet-stream"))
    with pytest.raises(ConflictError):
        repos.artifacts.register(_artifact(PAYLOAD_HASH, size_bytes=8192))


def test_artifact_producer_run_is_part_of_the_identity(repos: Repositories) -> None:
    run_id = _seed_run(repos)
    digest = _digest("report:run")
    first = repos.artifacts.register(
        _artifact(digest, kind=ArtifactKind.REPORT, media_type="application/json"),
        producer_run_id=run_id,
    )

    assert first.producer_run_id == run_id
    with pytest.raises(ConflictError):
        repos.artifacts.register(
            _artifact(digest, kind=ArtifactKind.REPORT, media_type="application/json"),
            producer_run_id=None,
        )
    with pytest.raises(ConflictError):
        repos.artifacts.register(
            _artifact(digest, kind=ArtifactKind.REPORT, media_type="application/json"),
            producer_run_id="00000000-0000-7000-8000-0000000000ff",
        )


def test_artifacts_list_by_kind(repos: Repositories) -> None:
    repos.artifacts.register(_artifact(PAYLOAD_HASH, kind=ArtifactKind.TENSOR))
    repos.artifacts.register(
        _artifact(_digest("manifest:m"), kind=ArtifactKind.MANIFEST, media_type="application/json")
    )

    tensors = repos.artifacts.list(kind=ArtifactKind.TENSOR)
    manifests = repos.artifacts.list(kind="manifest")
    everything = repos.artifacts.list()

    assert [artifact.kind for artifact in tensors] == [ArtifactKind.TENSOR]
    assert [artifact.kind for artifact in manifests] == [ArtifactKind.MANIFEST]
    assert len(everything) == 2


# --------------------------------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------------------------------


def test_message_round_trip_rebuilds_the_envelope(repos: Repositories) -> None:
    envelope = _envelope()
    stored = _seed_message(repos, envelope)

    assert stored.status is MessageStatus.QUEUED
    assert stored.message_id == MESSAGE_ID
    assert stored.rejection_code is None
    assert stored.envelope() == envelope
    assert stored.envelope().canonical_claims() == envelope.canonical_claims()
    assert repos.messages.get_by_message_id(MESSAGE_ID) == stored


def test_message_requires_a_signed_envelope(repos: Repositories) -> None:
    _seed_models(repos)
    repos.artifacts.register(_artifact(PAYLOAD_HASH))

    with pytest.raises(ValidationFailure):
        repos.messages.add(_envelope(signed=False))


def test_message_payload_must_exist(repos: Repositories) -> None:
    _seed_models(repos)

    with pytest.raises(ConflictError):
        repos.messages.add(_envelope())


def test_message_nonce_and_id_are_unique(repos: Repositories) -> None:
    _seed_message(repos)

    with pytest.raises(ConflictError):
        repos.messages.add(_envelope(message_id=MESSAGE_B_ID))

    with pytest.raises(ConflictError):
        repos.messages.add(_envelope(message_id=MESSAGE_ID, nonce=_nonce(2)))


def test_message_status_transitions(repos: Repositories) -> None:
    _seed_message(repos)

    in_flight = repos.messages.set_status(MESSAGE_ID, MessageStatus.IN_FLIGHT)
    assert in_flight.status is MessageStatus.IN_FLIGHT

    delivered = repos.messages.set_status(MESSAGE_ID, "DELIVERED")
    assert delivered.status is MessageStatus.DELIVERED

    with pytest.raises(ConflictError):
        repos.messages.set_status(
            MESSAGE_ID, MessageStatus.REJECTED, rejection_code="REPLAY_DETECTED"
        )
    with pytest.raises(ConflictError):
        repos.messages.set_status(MESSAGE_ID, MessageStatus.IN_FLIGHT)


def test_message_rejection_rules(repos: Repositories) -> None:
    _seed_message(repos, _envelope())

    with pytest.raises(ValidationFailure):
        repos.messages.set_status(MESSAGE_ID, MessageStatus.REJECTED)

    repos.messages.set_status(MESSAGE_ID, MessageStatus.IN_FLIGHT)
    with pytest.raises(ValidationFailure):
        repos.messages.set_status(
            MESSAGE_ID, MessageStatus.DELIVERED, rejection_code="REPLAY_DETECTED"
        )

    rejected = repos.messages.set_status(
        MESSAGE_ID,
        MessageStatus.REJECTED,
        rejection_code="SIGNATURE_INVALID",
    )
    assert rejected.status is MessageStatus.REJECTED
    assert rejected.rejection_code == "SIGNATURE_INVALID"


def test_message_expiry_from_queued_is_legal(repos: Repositories) -> None:
    _seed_message(repos)

    expired = repos.messages.set_status(MESSAGE_ID, MessageStatus.EXPIRED)

    assert expired.status is MessageStatus.EXPIRED


def test_messages_list_filters_and_totals(repos: Repositories) -> None:
    _seed_message(repos)
    repos.messages.add(_envelope(message_id=MESSAGE_B_ID, nonce=_nonce(2)))
    repos.messages.set_status(MESSAGE_B_ID, MessageStatus.IN_FLIGHT)

    _page, total = repos.messages.list()
    queued, queued_total = repos.messages.list(status=MessageStatus.QUEUED)
    limited, limited_total = repos.messages.list(limit=1, offset=1)

    assert total == 2
    assert queued_total == 1
    assert [message.message_id for message in queued] == [MESSAGE_ID]
    assert limited_total == 2
    assert len(limited) == 1


# --------------------------------------------------------------------------------------------------
# Security events
# --------------------------------------------------------------------------------------------------


def test_security_event_chain_round_trip(repos: Repositories) -> None:
    first = _append_event(repos)
    second = _append_event(repos, prev_hash=first.entry_hash, category="REPLAY_DETECTED")

    assert first.prev_hash == AUDIT_GENESIS_HASH
    assert second.prev_hash == first.entry_hash
    assert first.entry_hash == compute_event_hash(
        AUDIT_GENESIS_HASH,
        {field: _event_kwargs()[field] for field in EVENT_HASH_FIELDS}
        | {"occurred_at": format_utc_instant(CREATED_AT)},
    )

    page, total = repos.events.list()
    assert total == 2
    assert {event.entry_hash for event in page} == {first.entry_hash, second.entry_hash}

    high, high_total = repos.events.list(severity=EventSeverity.HIGH)
    replay, replay_total = repos.events.list(category="REPLAY_DETECTED")
    future, future_total = repos.events.list(since=LATER)

    assert high_total == 2
    assert len(high) == 2
    assert replay_total == 1
    assert replay[0] == second
    assert future_total == 0
    assert future == []


def test_security_event_hash_must_match_its_payload(repos: Repositories) -> None:
    kwargs = _event_kwargs()

    with pytest.raises(IntegrityError):
        repos.events.append(
            **kwargs,
            prev_hash=AUDIT_GENESIS_HASH,
            entry_hash=_digest("not-the-event"),
        )


def test_security_event_chain_link_must_be_the_tail(repos: Repositories) -> None:
    first = _append_event(repos)

    with pytest.raises(ConflictError):
        _append_event(repos, prev_hash=AUDIT_GENESIS_HASH, category="POLICY_DENY")
    with pytest.raises(ConflictError):
        _append_event(repos, prev_hash=AUDIT_GENESIS_HASH, category="POLICY_DENY")
    assert first.entry_hash != AUDIT_GENESIS_HASH


def test_security_event_rejects_unknown_enums(repos: Repositories) -> None:
    with pytest.raises(ValidationFailure):
        _append_event(repos, severity="SEVERE")
    with pytest.raises(ValidationFailure):
        _append_event(repos, source="network")
    with pytest.raises(ValidationFailure):
        _append_event(repos, category="lowercase")
    with pytest.raises(ValidationFailure):
        _append_event(repos, detail_json="not json")


# --------------------------------------------------------------------------------------------------
# Trust
# --------------------------------------------------------------------------------------------------


def test_trust_upsert_inserts_then_increments_version(repos: Repositories) -> None:
    created = repos.trust.upsert("sender-alpha", "sender", 0.5, "probation", "initial")
    assert created.version == 1
    assert created.status is TrustStatus.PROBATION

    updated = repos.trust.upsert(
        "sender-alpha",
        TrustSubjectKind.SENDER,
        0.85,
        TrustStatus.TRUSTED,
        "signature verified",
        expected_version=1,
    )
    assert updated.version == 2
    assert updated.status is TrustStatus.TRUSTED
    assert updated.trust_score == pytest.approx(0.85)
    assert repos.trust.get("sender-alpha", "sender") == updated

    with pytest.raises(ConflictError):
        repos.trust.upsert(
            "sender-alpha",
            "sender",
            0.1,
            TrustStatus.QUARANTINED,
            "stale writer",
            expected_version=1,
        )


def test_trust_optimistic_concurrency_requires_the_current_version(repos: Repositories) -> None:
    repos.trust.upsert("model-alpha", "model", 0.5, "probation", "initial")

    with pytest.raises(ValidationFailure):
        repos.trust.upsert("model-alpha", "model", 0.6, "trusted", "missing version")
    with pytest.raises(ConflictError):
        repos.trust.upsert(
            "model-alpha",
            "model",
            0.6,
            "trusted",
            "wrong version",
            expected_version=9,
        )
    with pytest.raises(ConflictError):
        repos.trust.upsert(
            "vendor-alpha",
            "sender",
            0.5,
            "probation",
            "not created yet",
            expected_version=3,
        )


def test_trust_list_filters(repos: Repositories) -> None:
    repos.trust.upsert("sender-alpha", "sender", 0.5, "probation", "initial")
    repos.trust.upsert("adapter-alpha", "adapter", 0.9, "trusted", "verified fit")
    repos.trust.upsert("sender-beta", "sender", 0.1, "quarantined", "replay attempt")

    trusted = repos.trust.list(status=TrustStatus.TRUSTED)
    senders = repos.trust.list(status="probation")
    everything = repos.trust.list()

    assert [record.subject_id for record in trusted] == ["adapter-alpha"]
    assert [record.subject_id for record in senders] == ["sender-alpha"]
    assert len(everything) == 3


# --------------------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------------------


def test_policy_create_and_priority_ordering(repos: Repositories) -> None:
    deny = repos.policies.create(
        name="deny-unknown-sender",
        version=1,
        priority=100,
        effect=PolicyEffect.DENY,
        match={"trust_status": "quarantined"},
    )
    allow = repos.policies.create(
        name="allow-verified",
        version=1,
        priority=10,
        effect="allow",
        match={"provenance_status": "VERIFIED", "signature_valid": True},
        conditions={"max_uses": 3},
    )

    assert repos.policies.get(deny.id) == deny
    assert [record.id for record in repos.policies.list_enabled()] == [deny.id, allow.id]
    assert json.loads(allow.match_json) == {
        "provenance_status": "VERIFIED",
        "signature_valid": True,
    }
    assert json.loads(deny.conditions_json) == {}


def test_policy_name_version_is_unique_and_enablement_is_explicit(repos: Repositories) -> None:
    policy = repos.policies.create(
        name="deny-unknown-sender",
        version=1,
        priority=0,
        effect="deny",
        match={"trust_status": "quarantined"},
    )

    with pytest.raises(ConflictError):
        repos.policies.create(
            name="deny-unknown-sender",
            version=1,
            priority=5,
            effect="deny",
            match={},
        )

    disabled = repos.policies.set_enabled(policy.id, False)
    assert disabled.enabled is False
    assert repos.policies.list_enabled() == []

    enabled = repos.policies.set_enabled(policy.id, True)
    assert enabled.enabled is True

    unknown = "00000000-0000-7000-8000-0000000000ff"
    with pytest.raises(NotFoundError):
        repos.policies.set_enabled(unknown, True)
    with pytest.raises(ValidationFailure):
        repos.policies.create(
            name="bad",
            version=0,
            priority=0,
            effect="maybe",
            match={},
        )


# --------------------------------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------------------------------


def _seed_adapters(repos: Repositories) -> None:
    _seed_models(repos)
    repos.artifacts.register(_artifact(_digest("adapter:affine-v7-v8"), kind=ArtifactKind.ADAPTER))
    repos.artifacts.register(
        _artifact(_digest("adapter:affine-v7-v8-nogain"), kind=ArtifactKind.ADAPTER)
    )
    repos.artifacts.register(_artifact(_digest("adapter:affine-draft"), kind=ArtifactKind.ADAPTER))
    repos.artifacts.register(
        _artifact(_digest("adapter:affine-no-evidence"), kind=ArtifactKind.ADAPTER)
    )


def test_adapter_round_trip_and_activation(repos: Repositories) -> None:
    _seed_adapters(repos)
    fitted = repos.adapters.add(_adapter())

    assert repos.adapters.get(fitted.id) == fitted
    assert repos.adapters.list() == [fitted]

    active = repos.adapters.activate(fitted.id)
    assert active.status is AdapterStatus.ACTIVE
    assert repos.adapters.activate(fitted.id) == active

    no_gain = repos.adapters.add(
        _adapter(
            adapter_id="00000000-0000-7000-8000-000000000031",
            name="affine-v7-v8-nogain",
            artifact_hash=_digest("adapter:affine-v7-v8-nogain"),
            r2_score=0.01,
            baseline_delta=0.001,
            status=AdapterStatus.NO_GAIN,
        )
    )
    assert repos.adapters.activate(no_gain.id).status is AdapterStatus.ACTIVE


def test_adapter_activation_rules(repos: Repositories) -> None:
    _seed_adapters(repos)
    draft = repos.adapters.add(
        _adapter(
            adapter_id="00000000-0000-7000-8000-000000000032",
            name="affine-draft",
            artifact_hash=_digest("adapter:affine-draft"),
            status=AdapterStatus.DRAFT,
        )
    )
    without_evidence = repos.adapters.add(
        _adapter(
            adapter_id="00000000-0000-7000-8000-000000000033",
            name="affine-no-evidence",
            artifact_hash=_digest("adapter:affine-no-evidence"),
            r2_score=None,
            baseline_delta=None,
        )
    )

    with pytest.raises(ConflictError):
        repos.adapters.activate(draft.id)
    with pytest.raises(ConflictError):
        repos.adapters.activate(without_evidence.id)
    with pytest.raises(NotFoundError):
        repos.adapters.activate("00000000-0000-7000-8000-0000000000ff")


# --------------------------------------------------------------------------------------------------
# Audit chain
# --------------------------------------------------------------------------------------------------


def test_audit_chain_twenty_entries_verify(repos: Repositories) -> None:
    entries = [
        repos.audit.append(
            "system:pipeline",
            "MESSAGE_DECIDED",
            MESSAGE_ID,
            _digest(f"decision:{index}"),
            CREATED_AT,
        )
        for index in range(20)
    ]

    assert [entry.seq for entry in entries] == list(range(1, 21))
    assert entries[0].prev_entry_hash == AUDIT_GENESIS_HASH
    assert len({entry.entry_hash for entry in entries}) == 20
    assert all(
        previous.entry_hash == current.prev_entry_hash for previous, current in pairwise(entries)
    )

    verification = repos.audit.verify_chain()
    assert isinstance(verification, ChainVerification)
    assert verification == ChainVerification(valid=True, entries=20, first_invalid_seq=None)

    page = repos.audit.list_entries(limit=5, offset=15)
    assert [entry.seq for entry in page] == [16, 17, 18, 19, 20]


def test_audit_chain_detects_a_tampered_payload(repos: Repositories, database: Database) -> None:
    for index in range(20):
        repos.audit.append(
            "system:forensics",
            "TRUST_TRANSITION",
            MESSAGE_ID,
            _digest(f"trust:{index}"),
            CREATED_AT,
        )

    # An attacker with SQL access first has to defeat the append-only trigger, which is exactly
    # the escalation this assertion simulates.
    with database.transaction(write=True) as connection:
        connection.exec_driver_sql("DROP TRIGGER audit_chain_no_update")
        connection.exec_driver_sql(
            "UPDATE audit_chain SET payload_hash = ? WHERE seq = 7",
            (TAMPERED_PAYLOAD_HASH,),
        )

    verification = repos.audit.verify_chain()
    assert verification.valid is False
    assert verification.first_invalid_seq == 7
    assert verification.entries == 20


def test_audit_chain_detects_a_sequence_gap(repos: Repositories, database: Database) -> None:
    for index in range(3):
        repos.audit.append(
            "system:pipeline", "MESSAGE_DECIDED", MESSAGE_ID, _digest(f"d:{index}"), CREATED_AT
        )

    with database.transaction(write=True) as connection:
        connection.exec_driver_sql("DROP TRIGGER audit_chain_no_delete")
        connection.exec_driver_sql("DELETE FROM audit_chain WHERE seq = 2")

    verification = repos.audit.verify_chain()
    assert verification.valid is False
    assert verification.first_invalid_seq == 3


def test_audit_interleaved_appends_stay_contiguous(repos: Repositories, clock: FixedClock) -> None:
    second = Repositories(repos.database, clock=clock)
    entries: list[AuditEntry] = []
    for index in range(10):
        entries.append(
            repos.audit.append(
                "system:pipeline", "MESSAGE_DECIDED", MESSAGE_ID, _digest(f"a:{index}"), CREATED_AT
            )
        )
        entries.append(
            second.audit.append(
                "system:pipeline", "POLICY_CHANGED", MESSAGE_ID, _digest(f"b:{index}"), CREATED_AT
            )
        )

    assert [entry.seq for entry in entries] == list(range(1, 21))
    assert len({entry.entry_hash for entry in entries}) == 20
    assert repos.audit.verify_chain().valid is True
    assert second.audit.verify_chain().entries == 20


def test_audit_rejects_inputs_that_break_the_hash_encoding(repos: Repositories) -> None:
    with pytest.raises(ValidationFailure):
        repos.audit.append(
            "system:pipeline", "MESSAGE_DECIDED", "subject\x1fescape", _digest("d"), CREATED_AT
        )
    with pytest.raises(ValidationFailure):
        repos.audit.append(
            "system:pipeline", "message_decided", MESSAGE_ID, _digest("d"), CREATED_AT
        )
    with pytest.raises(ValidationFailure):
        repos.audit.append("system:pipeline", "MESSAGE_DECIDED", MESSAGE_ID, "short", CREATED_AT)
    with pytest.raises(ValidationFailure):
        repos.audit.append(
            "system:pipeline",
            "MESSAGE_DECIDED",
            MESSAGE_ID,
            _digest("d"),
            CREATED_AT.replace(tzinfo=None),
        )


# --------------------------------------------------------------------------------------------------
# Transactions
# --------------------------------------------------------------------------------------------------


def _failing_multi_write(repos: Repositories) -> None:
    """One multi-write unit that commits nothing because it fails halfway through."""
    with repos.transaction():
        repos.models.add(_model(model_id=MODEL_B_ID, name="moe_v8"))
        repos.audit.append(
            "system:pipeline",
            "MODEL_INGESTED",
            MODEL_B_ID,
            _digest("model:moe_v8"),
            CREATED_AT,
        )
        raise RuntimeError("boom")


def test_transaction_rolls_back_every_write(repos: Repositories) -> None:
    repos.models.add(_model(notes="kept"))

    with pytest.raises(RuntimeError, match="boom"):
        _failing_multi_write(repos)

    _, total = repos.models.list()
    assert total == 1
    verification = repos.audit.verify_chain()
    assert verification.entries == 0
    assert verification.valid is True


def test_nested_writes_join_the_outer_transaction(repos: Repositories) -> None:
    repos.artifacts.register(_artifact(PAYLOAD_HASH))
    with repos.transaction() as connection:
        assert connection.in_transaction()
        repos.models.add(_model())
        repos.representations.add(_representation())

    assert repos.models.get(MODEL_ID) == _model()
    assert repos.representations.get(REPRESENTATION_ID) == _representation()


def test_pagination_bounds_are_validated(repos: Repositories) -> None:
    with pytest.raises(ValidationFailure):
        repos.models.list(limit=0)
    with pytest.raises(ValidationFailure):
        repos.messages.list(offset=-1)
    with pytest.raises(ValidationFailure):
        repos.events.list(limit=10_000)
    with pytest.raises(ValidationFailure):
        repos.artifacts.list(limit=-5)


def test_repository_layer_types(repos: Repositories) -> None:
    assert isinstance(repos.models, ModelsRepository)
    assert isinstance(repos.representations, RepresentationsRepository)
    assert isinstance(repos.experiments, ExperimentsRepository)
    assert isinstance(repos.runs, RunsRepository)
    assert isinstance(repos.artifacts, ArtifactsRepository)
    assert isinstance(repos.messages, MessagesRepository)
    assert isinstance(repos.events, EventsRepository)
    assert isinstance(repos.trust, TrustRepository)
    assert isinstance(repos.policies, PoliciesRepository)
    assert isinstance(repos.adapters, AdaptersRepository)
    assert isinstance(repos.audit, AuditRepository)
    assert isinstance(repos.database, Database)
    assert repos.clock is not None


def test_busy_database_maps_to_a_retryable_conflict(
    repos: Repositories, database: Database
) -> None:
    """A held write lock surfaces as ``jc.db.busy`` instead of a raw SQLite error."""
    assert database.path is not None
    blocker = Database(database.path)
    try:
        with blocker.transaction(write=True), pytest.raises(DatabaseBusyError) as caught:
            repos.models.add(_model())
        assert caught.value.code == "jc.db.busy"
        assert caught.value.retryable is True
        assert caught.value.details["retryable"] is True
    finally:
        blocker.dispose()

    # The lock is released: the same write now succeeds and nothing was half-applied.
    assert repos.models.add(_model()) == _model()
    _, total = repos.models.list()
    assert total == 1
