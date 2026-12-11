"""Integration tests for the model registry service (JC-016, REQ-07, REQ-10).

These tests exercise the real stack - a file-backed SQLite database, the shipped migration, the
typed repositories and a real content-addressed artifact store - against the deterministic
``synthetic_checkpoint`` fixture. The synthetic checkpoint is a *registry fixture* with the declared
Qwen2MoE shape (2 layers, hidden 8, vocab 16); it is never scientific evidence.

Covered acceptance evidence:

* ``SPEC.md`` AC-07 -> the real-subject test registers ``moe_v7`` with ``param_count = 2623296``,
  ``tensor_count = 79``, ``hidden_size = 64``, ``num_layers = 2``, ``vocab_size = 256`` and
  ``EXPERIMENTAL`` provenance (marked ``slow``; skipped only when the checkpoint is absent).
* ``SPEC.md`` REQ-07 -> provenance is derived, never copied, and the registry never accepts a
  self-declared tier.
* ``SPEC.md`` REQ-10 -> pairwise verdicts carry the exact reasons for an expert-count difference
  and a hidden-width difference.

The real-subject test is the M1 gate evidence: it must run on this host. ``pytest -m slow`` runs it
in isolation; the default run excludes nothing, so it also executes in the full suite.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from john_connor.core.clock import FixedClock
from john_connor.core.errors import (
    ConfigurationError,
    ConflictError,
    NotFoundError,
    SecurityViolation,
    ValidationFailure,
)
from john_connor.core.hashing import sha256_file
from john_connor.models import ModelRegistry
from john_connor.models.compatibility import CompatibilityReason, CompatibilityVerdict
from john_connor.models.entities import (
    ArchitectureSpec,
    DType,
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
)
from john_connor.models.fingerprint import ModelContractViolationError, ModelLoadError
from john_connor.models.loader import SafeModelLoader
from john_connor.models.registry import (
    ACTION_MODEL_INGESTED,
    ACTOR_REGISTRY,
    REASON_MANIFEST_NOT_CONSULTED,
    REASON_NO_MANIFEST,
)
from john_connor.storage.artifacts import ArtifactKind, ArtifactRef, ArtifactStore
from john_connor.storage.db import Database
from john_connor.storage.migrations import MigrationRunner
from john_connor.storage.repositories import Repositories

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
ZERO_HASH = "0" * 64

#: Documented read-only subject root (``ARCHITECTURE.md §1.2``).
REAL_MODEL_ROOT = Path("/run/media/fsociety/Extension/AutoEntrenamientUncensored/checkpoints")
REAL_MOE_V7 = REAL_MODEL_ROOT / "moe_v7"
REAL_MOE_V7_WEIGHTS_DIGEST = "abae5528c4467d53a1183fe2a37c75e7b6f1ff7af954b38fc4d1023ad0f4dbba"
REAL_MOE_V7_PARAM_COUNT = 2_623_296
REAL_MOE_V7_TENSOR_COUNT = 79

MISSING_MODEL_ID = "00000000-0000-7000-8000-000000000999"


# --------------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def clock() -> FixedClock:
    """Deterministic UTC clock shared by the registry and the repositories."""
    return FixedClock(NOW)


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    """File-backed database with the shipped migration applied."""
    instance = Database(tmp_path / "jc.db")
    MigrationRunner(instance).migrate()
    try:
        yield instance
    finally:
        instance.dispose()


@pytest.fixture
def repositories(database: Database, clock: FixedClock) -> Repositories:
    """Typed repository container sharing the injected clock."""
    return Repositories(database, clock=clock)


@pytest.fixture
def model_root(tmp_path: Path) -> Path:
    """Isolated, writable stand-in for the read-only subject checkpoint root."""
    root = tmp_path / "model_root"
    root.mkdir()
    return root


@pytest.fixture
def registry(
    model_root: Path,
    repositories: Repositories,
    clock: FixedClock,
    tmp_path: Path,
) -> ModelRegistry:
    """Fully wired registry: real loader, real repositories, real artifact store."""
    loader = SafeModelLoader(allowed_root=model_root)
    artifacts = ArtifactStore(tmp_path / "artifacts", clock=clock)
    return ModelRegistry(
        loader=loader,
        repositories=repositories,
        artifacts=artifacts,
        clock=clock,
        model_root=model_root,
    )


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def _install(source: Path, model_root: Path, directory_name: str) -> Path:
    """Copy the synthetic checkpoint into the model root under ``directory_name``."""
    destination = model_root / directory_name
    shutil.copytree(source, destination)
    return destination


def _flip_byte(weights_file: Path, offset_from_end: int = 1) -> None:
    """Flip one byte inside the safetensors data region, changing only the content digest."""
    with weights_file.open("r+b") as handle:
        handle.seek(-offset_from_end, os.SEEK_END)
        original = handle.read(1)
        handle.seek(-offset_from_end, os.SEEK_END)
        handle.write(bytes([original[0] ^ 0xFF]))


def _digest(label: str) -> str:
    """Return a deterministic 64-hex digest for a synthetic identity."""
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _architecture(**overrides: object) -> ArchitectureSpec:
    """Return the synthetic Qwen2MoE architecture with optional field overrides."""
    payload: dict[str, object] = {
        "architecture": "Qwen2MoeForCausalLM",
        "family": "qwen2_moe",
        "hidden_size": 8,
        "num_layers": 2,
        "vocab_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "intermediate_size": 16,
        "dtype": DType.FLOAT32,
        "num_experts": 2,
        "experts_per_tok": 1,
        "model_type": "qwen2_moe",
    }
    payload.update(overrides)
    return ArchitectureSpec.model_validate(payload)


def _direct_record(
    *,
    model_id: str,
    name: str,
    architecture: ArchitectureSpec,
    weights_digest: str,
) -> ModelRecord:
    """Build a valid registry record for repository-level insertion (no artifact on disk)."""
    fingerprint = ModelFingerprint(
        weights_digest=weights_digest,
        config_digest=_digest(f"config:{name}"),
        param_count=280,
        tensor_count=5,
        file_size_bytes=4096,
        architecture=architecture,
    )
    return ModelRecord(
        id=model_id,
        name=name,
        architecture=architecture,
        fingerprint=fingerprint,
        source_path=f"/models/{name}",
        source_kind=SourceKind.LOCAL_DIR,
        provenance_status=ProvenanceStatus.EXPERIMENTAL,
        provenance_manifest_id=None,
        notes=None,
        created_at=NOW,
    )


# --------------------------------------------------------------------------------------------------
# Ingest
# --------------------------------------------------------------------------------------------------


def test_ingest_synthetic_checkpoint(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """A new checkpoint is fingerprinted, stored with EXPERIMENTAL provenance and audited once."""
    checkpoint = _install(synthetic_checkpoint, model_root, "synthetic_moe")

    record = registry.ingest(str(checkpoint))

    assert record.name == "synthetic_moe"
    assert record.fingerprint.tensor_count == 5
    assert record.fingerprint.param_count == 280
    assert record.architecture.hidden_size == 8
    assert record.architecture.num_layers == 2
    assert record.architecture.vocab_size == 16
    assert record.architecture.num_experts == 2
    assert record.architecture.architecture == "Qwen2MoeForCausalLM"
    assert record.architecture.family == "qwen2_moe"
    assert record.provenance_status is ProvenanceStatus.EXPERIMENTAL
    assert record.provenance_manifest_id is None
    assert record.source_kind is SourceKind.LOCAL_DIR
    assert Path(record.source_path).is_absolute()
    assert record.source_path == str(checkpoint.resolve())
    assert record.fingerprint.weights_digest == sha256_file(checkpoint / "model.safetensors")

    page, total = registry.list_models()
    assert total == 1
    assert [stored.id for stored in page] == [record.id]
    assert registry.get_model(record.id) == record
    assert registry.get_by_name("synthetic_moe") == record


def test_repeated_ingest_is_idempotent(
    registry: ModelRegistry,
    repositories: Repositories,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """The same bytes return the same record, with exactly one audit entry and one row."""
    checkpoint = _install(synthetic_checkpoint, model_root, "synthetic_moe")

    first = registry.ingest(checkpoint, notes="local subject, no training record")
    second = registry.ingest(checkpoint)

    assert first.id == second.id
    assert second.notes == first.notes
    _, total = registry.list_models()
    assert total == 1

    entries = repositories.audit.list_entries()
    ingested = [entry for entry in entries if entry.action == ACTION_MODEL_INGESTED]
    assert len(ingested) == 1
    assert ingested[0].actor == ACTOR_REGISTRY
    assert ingested[0].subject == first.id
    assert ingested[0].payload_hash == first.fingerprint.weights_digest
    assert entries[0].prev_entry_hash == ZERO_HASH
    assert repositories.audit.verify_chain().valid is True


def test_name_conflict_with_modified_checkpoint(
    registry: ModelRegistry,
    repositories: Repositories,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """A different artifact may not take an occupied name, and the failed ingest writes nothing."""
    original = _install(synthetic_checkpoint, model_root, "original")
    record = registry.ingest(original, name="shared-subject")

    modified = _install(synthetic_checkpoint, model_root, "modified")
    modified_file = modified / "model.safetensors"
    _flip_byte(modified_file)
    assert sha256_file(modified_file) != record.fingerprint.weights_digest

    with pytest.raises(ConflictError) as excinfo:
        registry.ingest(modified, name="shared-subject")

    assert excinfo.value.details["name"] == "shared-subject"
    assert excinfo.value.details["existing_id"] == record.id
    _, total = registry.list_models()
    assert total == 1
    assert len(repositories.audit.list_entries()) == 1


def test_incomplete_config_is_a_typed_rejection(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """A config without the architecture facts the entity needs is rejected before any write."""
    checkpoint = _install(synthetic_checkpoint, model_root, "incomplete-config")
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    del config["intermediate_size"]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ModelContractViolationError) as excinfo:
        registry.ingest(checkpoint)

    assert excinfo.value.reason == "CONTRACT_CONFIG_INVALID"
    assert registry.list_models()[1] == 0


def test_non_regular_and_empty_ingest_paths_are_rejected(
    registry: ModelRegistry,
    model_root: Path,
) -> None:
    """Empty strings and non-regular files never reach the loader or the database."""
    with pytest.raises(ValidationFailure):
        registry.ingest("")
    with pytest.raises(ValidationFailure):
        registry.ingest(42)  # type: ignore[arg-type]

    fifo = model_root / "fifo.safetensors"
    try:
        os.mkfifo(fifo)
    except (AttributeError, OSError):
        pytest.skip("FIFOs are unavailable on this platform")

    with pytest.raises(ModelLoadError) as excinfo:
        registry.ingest(fifo)
    assert excinfo.value.reason == "PATH_NOT_FILE"
    assert registry.list_models()[1] == 0


# --------------------------------------------------------------------------------------------------
# Naming
# --------------------------------------------------------------------------------------------------


def test_explicit_invalid_name_is_rejected(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """An explicit name is validated against the slug grammar, never silently rewritten."""
    checkpoint = _install(synthetic_checkpoint, model_root, "valid-dir")

    with pytest.raises(ValidationFailure) as excinfo:
        registry.ingest(checkpoint, name="Not A Slug")

    assert excinfo.value.details["field"] == "name"
    assert registry.list_models()[1] == 0


def test_derived_name_is_sanitised_deterministically(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """A derived name folds invalid characters and is stable across repeated ingests."""
    checkpoint = _install(synthetic_checkpoint, model_root, "Weird Model  V1!")

    first = registry.ingest(checkpoint)
    second = registry.ingest(checkpoint)

    assert first.name == "weird-model-v1"
    assert second.name == "weird-model-v1"
    assert second.id == first.id


def test_underivable_or_oversized_names_are_rejected(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """Names that fold to nothing, or exceed the slug width, must be supplied explicitly."""
    checkpoint = _install(synthetic_checkpoint, model_root, "___")

    with pytest.raises(ValidationFailure) as empty_excinfo:
        registry.ingest(checkpoint)
    assert empty_excinfo.value.details["field"] == "name"

    oversized = _install(synthetic_checkpoint, model_root, "x" * 80)
    with pytest.raises(ValidationFailure) as long_excinfo:
        registry.ingest(oversized)
    assert long_excinfo.value.details["field"] == "name"
    assert long_excinfo.value.details["max_length"] == 64

    assert registry.list_models()[1] == 0


def test_ingest_many_is_sequential_and_fail_fast(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """A batch rejects a bare path, ingests in order, and stops at the first failure."""
    first = _install(synthetic_checkpoint, model_root, "batch-one")
    second = _install(synthetic_checkpoint, model_root, "batch-two")
    _flip_byte(second / "model.safetensors")

    with pytest.raises(ValidationFailure):
        registry.ingest_many(first)

    records = registry.ingest_many([first, second])
    assert [record.name for record in records] == ["batch-one", "batch-two"]
    assert registry.list_models()[1] == 2

    with pytest.raises(ModelLoadError) as excinfo:
        registry.ingest_many([first, model_root / "does-not-exist"])
    assert excinfo.value.reason == "PATH_MISSING"
    assert registry.list_models()[1] == 2


# --------------------------------------------------------------------------------------------------
# Lookups, pagination and filters
# --------------------------------------------------------------------------------------------------


def test_list_pagination_filters_and_lookups(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """Pagination, provenance filtering, id/name lookups and missing-resource errors."""
    records: list[ModelRecord] = []
    for index, directory in enumerate(("model-alpha", "model-beta", "model-gamma"), start=1):
        checkpoint = _install(synthetic_checkpoint, model_root, directory)
        if index > 1:
            _flip_byte(checkpoint / "model.safetensors", offset_from_end=index)
        records.append(registry.ingest(checkpoint, notes=f"subject {index}"))

    first_page, total = registry.list_models(limit=2)
    second_page, second_total = registry.list_models(limit=2, offset=2)

    assert total == 3
    assert second_total == 3
    assert len(first_page) == 2
    assert len(second_page) == 1
    assert {record.id for record in first_page + second_page} == {record.id for record in records}

    experimental, experimental_total = registry.list_models(
        provenance=ProvenanceStatus.EXPERIMENTAL
    )
    assert experimental_total == 3
    assert len(experimental) == 3

    unknown, unknown_total = registry.list_models(provenance="UNKNOWN")
    assert unknown_total == 0
    assert unknown == []

    assert registry.get_model(records[0].id) == records[0]
    assert registry.get_by_name("model-alpha") == records[0]
    assert records[0].notes == "subject 1"

    with pytest.raises(NotFoundError):
        registry.get_model(MISSING_MODEL_ID)
    with pytest.raises(NotFoundError):
        registry.get_by_name("no-such-model")
    with pytest.raises(ValidationFailure):
        registry.get_model("")
    with pytest.raises(ValidationFailure):
        registry.get_model(42)  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure):
        registry.get_by_name("Not A Slug")


# --------------------------------------------------------------------------------------------------
# Compatibility
# --------------------------------------------------------------------------------------------------


def test_compatibility_verdicts(
    registry: ModelRegistry,
    repositories: Repositories,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """Identity, an expert-count difference and a hidden-width difference map to the truth table."""
    checkpoint = _install(synthetic_checkpoint, model_root, "moe-eight-experts")
    base = registry.ingest(checkpoint)

    identical = registry.compatibility(base.id, base.id)
    assert identical.verdict is CompatibilityVerdict.IDENTICAL
    assert identical.compatible_for_representation is True
    assert identical.weight_swappable is True
    assert CompatibilityReason.SAME_WEIGHTS in identical.reasons

    expert_variant = _direct_record(
        model_id="00000000-0000-7000-8000-000000000201",
        name="moe-nine-experts",
        architecture=_architecture(num_experts=3),
        weights_digest=_digest("weights:nine-experts"),
    )
    repositories.models.add(expert_variant)

    representation_only = registry.compatibility(base.id, expert_variant.id)
    assert representation_only.verdict is CompatibilityVerdict.REPRESENTATION_ONLY
    assert representation_only.compatible_for_representation is True
    assert representation_only.weight_swappable is False
    assert CompatibilityReason.EXPERT_COUNT_DIFFERS in representation_only.reasons
    assert CompatibilityReason.SAME_FAMILY in representation_only.reasons
    assert CompatibilityReason.SAME_ARCHITECTURE in representation_only.reasons

    wider = _direct_record(
        model_id="00000000-0000-7000-8000-000000000202",
        name="wider-residual",
        architecture=_architecture(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
        ),
        weights_digest=_digest("weights:wider-residual"),
    )
    repositories.models.add(wider)

    incompatible = registry.compatibility(base.id, wider.id)
    assert incompatible.verdict is CompatibilityVerdict.INCOMPATIBLE
    assert incompatible.compatible_for_representation is False
    assert incompatible.weight_swappable is False
    assert CompatibilityReason.HIDDEN_SIZE_DIFFERS in incompatible.reasons

    with pytest.raises(NotFoundError):
        registry.compatibility(base.id, MISSING_MODEL_ID)


# --------------------------------------------------------------------------------------------------
# Containment, auditing and provenance reporting
# --------------------------------------------------------------------------------------------------


def test_path_outside_model_root_is_rejected(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
    tmp_path: Path,
) -> None:
    """A directory outside the root - directly or through a symlink - is a HIGH security denial."""
    outside = tmp_path / "outside_checkpoint"
    shutil.copytree(synthetic_checkpoint, outside)

    with pytest.raises(SecurityViolation) as excinfo:
        registry.ingest(outside)
    assert excinfo.value.severity == "HIGH"
    assert registry.list_models()[1] == 0

    link = model_root / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this filesystem")

    with pytest.raises(SecurityViolation):
        registry.ingest(link)
    assert registry.list_models()[1] == 0


def test_audit_chain_stays_valid_after_ingests(
    registry: ModelRegistry,
    repositories: Repositories,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """Two distinct ingests produce a contiguous, verifiable, linked audit chain."""
    first = _install(synthetic_checkpoint, model_root, "audit-one")
    second = _install(synthetic_checkpoint, model_root, "audit-two")
    _flip_byte(second / "model.safetensors")

    registry.ingest(first)
    registry.ingest(second)

    verification = repositories.audit.verify_chain()
    assert verification.valid is True
    assert verification.entries == 2
    assert verification.first_invalid_seq is None

    entries = repositories.audit.list_entries()
    assert [entry.action for entry in entries] == [
        ACTION_MODEL_INGESTED,
        ACTION_MODEL_INGESTED,
    ]
    assert entries[0].prev_entry_hash == ZERO_HASH
    assert entries[0].seq == 1
    assert entries[1].prev_entry_hash == entries[0].entry_hash
    assert entries[1].seq == 2


def test_provenance_report_derives_experimental(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """The evidence report repeats EXPERIMENTAL because no signed manifest exists."""
    checkpoint = _install(synthetic_checkpoint, model_root, "synthetic_moe")
    record = registry.ingest(checkpoint)

    evidence = registry.provenance_report(record.id)

    assert evidence.signed_manifest is False
    assert evidence.manifest_valid is False
    assert evidence.artifacts_matched is True
    assert evidence.declared_status is None
    assert evidence.reasons == (REASON_NO_MANIFEST,)
    assert evidence.status() is ProvenanceStatus.EXPERIMENTAL

    with pytest.raises(NotFoundError):
        registry.provenance_report(MISSING_MODEL_ID)


def test_provenance_report_downgrades_an_unverified_manifest(
    registry: ModelRegistry,
    repositories: Repositories,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """A manifest this service cannot verify yields UNKNOWN, never a borrowed VERIFIED."""
    checkpoint = _install(synthetic_checkpoint, model_root, "synthetic_moe")
    record = registry.ingest(checkpoint)

    manifest_hash = _digest("manifest:moe_v7")
    repositories.artifacts.register(
        ArtifactRef(
            hash=manifest_hash,
            kind=ArtifactKind.MANIFEST,
            media_type="application/json",
            size_bytes=10,
            path=f"{manifest_hash[:2]}/{manifest_hash[2:4]}/{manifest_hash}",
            created_at=NOW,
        )
    )
    promoted = repositories.models.update_provenance(
        record.id,
        ProvenanceStatus.VERIFIED,
        manifest_hash,
    )
    assert promoted.provenance_manifest_id == manifest_hash

    evidence = registry.provenance_report(record.id)

    assert evidence.signed_manifest is True
    assert evidence.manifest_valid is False
    assert evidence.artifacts_matched is True
    assert evidence.reasons == (REASON_MANIFEST_NOT_CONSULTED,)
    assert evidence.status() is ProvenanceStatus.UNKNOWN


# --------------------------------------------------------------------------------------------------
# Constructor contract
# --------------------------------------------------------------------------------------------------


def test_constructor_requires_an_existing_directory(
    registry: ModelRegistry,
    clock: FixedClock,
    repositories: Repositories,
    model_root: Path,
    tmp_path: Path,
) -> None:
    """A missing root, a file root and a root that contradicts the loader are refused."""
    assert registry.model_root == model_root.resolve()
    assert registry.loader.allowed_root == registry.model_root
    assert registry.repositories is repositories
    assert registry.artifacts.root == (tmp_path / "artifacts").resolve()
    assert registry.clock is clock

    artifacts = registry.artifacts
    loader = registry.loader

    with pytest.raises(ConfigurationError):
        ModelRegistry(
            loader=loader,
            repositories=repositories,
            artifacts=artifacts,
            clock=clock,
            model_root=tmp_path / "missing-root",
        )

    with pytest.raises(ConfigurationError):
        ModelRegistry(
            loader=loader,
            repositories=repositories,
            artifacts=artifacts,
            clock=clock,
            model_root="",
        )

    file_root = tmp_path / "not-a-directory.txt"
    file_root.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        ModelRegistry(
            loader=loader,
            repositories=repositories,
            artifacts=artifacts,
            clock=clock,
            model_root=file_root,
        )

    with pytest.raises(ConfigurationError):
        ModelRegistry(
            loader=loader,
            repositories=repositories,
            artifacts=artifacts,
            clock=clock,
            model_root=tmp_path,
        )


def test_constructor_rejects_wrong_dependency_types(
    registry: ModelRegistry,
    model_root: Path,
) -> None:
    """Every injected dependency is type-checked at the seam, so a wiring bug fails loudly."""
    with pytest.raises(TypeError):
        ModelRegistry(
            loader="not-a-loader",  # type: ignore[arg-type]
            repositories=registry.repositories,
            artifacts=registry.artifacts,
            clock=registry.clock,
            model_root=model_root,
        )
    with pytest.raises(TypeError):
        ModelRegistry(
            loader=registry.loader,
            repositories=object(),  # type: ignore[arg-type]
            artifacts=registry.artifacts,
            clock=registry.clock,
            model_root=model_root,
        )
    with pytest.raises(TypeError):
        ModelRegistry(
            loader=registry.loader,
            repositories=registry.repositories,
            artifacts=object(),  # type: ignore[arg-type]
            clock=registry.clock,
            model_root=model_root,
        )
    with pytest.raises(TypeError):
        ModelRegistry(
            loader=registry.loader,
            repositories=registry.repositories,
            artifacts=registry.artifacts,
            clock=object(),  # type: ignore[arg-type]
            model_root=model_root,
        )
    with pytest.raises(TypeError):
        ModelRegistry(
            loader=registry.loader,
            repositories=registry.repositories,
            artifacts=registry.artifacts,
            clock=registry.clock,
            model_root=42,  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------------------------------
# M1 gate: the real subject checkpoint
# --------------------------------------------------------------------------------------------------


def test_local_checkpoints_are_experimental(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """A locally hashed checkpoint with no signed manifest is EXPERIMENTAL and cannot claim more.

    The record's stored tier and the evidence report must agree, and the entity refuses a
    ``VERIFIED`` promotion that has no manifest behind it: a self-declared tier is not evidence
    (``SECURITY_MODEL.md`` T-04).
    """
    checkpoint = _install(synthetic_checkpoint, model_root, "synthetic_moe")
    record = registry.ingest(checkpoint)

    assert record.provenance_status is ProvenanceStatus.EXPERIMENTAL
    assert record.provenance_manifest_id is None
    assert registry.provenance_report(record.id).status() is ProvenanceStatus.EXPERIMENTAL
    with pytest.raises(ValidationFailure):
        record.with_provenance(ProvenanceStatus.VERIFIED)


@pytest.mark.slow
def test_ingest_moe_v7_fingerprint(tmp_path: Path, clock: FixedClock) -> None:
    """AC-07: the real ``moe_v7`` subject registers with its verified fingerprint.

    This is the M1 gate evidence and it runs against the host's read-only checkpoint root. It is
    skipped only when the checkpoint is genuinely absent from this machine.
    """
    if not REAL_MOE_V7.is_dir():
        pytest.skip(f"real subject checkpoint is absent: {REAL_MOE_V7}")

    database = Database(tmp_path / "jc-real.db")
    try:
        MigrationRunner(database).migrate()
        repositories = Repositories(database, clock=clock)
        loader = SafeModelLoader(allowed_root=REAL_MODEL_ROOT)
        artifacts = ArtifactStore(tmp_path / "real-artifacts", clock=clock)
        registry = ModelRegistry(
            loader=loader,
            repositories=repositories,
            artifacts=artifacts,
            clock=clock,
            model_root=REAL_MODEL_ROOT,
        )

        record = registry.ingest(REAL_MOE_V7)

        assert record.name == "moe_v7"
        assert record.fingerprint.weights_digest == REAL_MOE_V7_WEIGHTS_DIGEST
        assert record.fingerprint.param_count == REAL_MOE_V7_PARAM_COUNT
        assert record.fingerprint.tensor_count == REAL_MOE_V7_TENSOR_COUNT
        assert record.architecture.hidden_size == 64
        assert record.architecture.num_layers == 2
        assert record.architecture.vocab_size == 256
        assert record.architecture.family == "qwen2_moe"
        assert record.architecture.architecture == "Qwen2MoeForCausalLM"
        assert record.architecture.num_experts == 8
        assert record.provenance_status is ProvenanceStatus.EXPERIMENTAL
        assert record.provenance_manifest_id is None
        assert record.source_kind is SourceKind.LOCAL_DIR
        assert record.source_path == str(REAL_MOE_V7.resolve())
        assert Path(record.source_path).is_absolute()

        assert registry.get_by_name("moe_v7") == record
        assert repositories.audit.verify_chain().valid is True
    finally:
        database.dispose()


@pytest.mark.integration
def test_relative_path_resolves_against_model_root(
    registry: ModelRegistry,
    model_root: Path,
    synthetic_checkpoint: Path,
) -> None:
    """A relative ingest path is interpreted inside model_root, never against the CWD."""
    _install(synthetic_checkpoint, model_root, "relative_subject")
    record = registry.ingest("relative_subject")
    assert record.name == "relative_subject"
    assert Path(record.source_path).is_absolute()
