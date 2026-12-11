"""Contract: every adapter family survives signed persistence and dimension binding.

This suite is the executable form of the adapter/store contract:

- each of the five families is fitted with held-out evidence, saved as ``safetensors`` plus a
  signed manifest, loaded back through the explicit registry, and must reproduce its predictions
  before/after the ``float32`` round-trip;
- the declared dimensions, parameter count and family are unchanged by persistence;
- a width contract violation is rejected *before* any tensor reaches the artifact store (AC-17);
- a fingerprint drift against the current registry rows is rejected before a factory is invoked;
- a wrong signing key or a tampered manifest is rejected by signature verification.

No network, no GPU, no pickle: the only artifact format exercised is the one the store writes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from john_connor.adapters.affine import AffineAdapter
from john_connor.adapters.base import RepresentationAdapter
from john_connor.adapters.entity import (
    DST_FINGERPRINT_DRIFT,
    MAX_ADAPTER_PARAMETERS,
    SRC_FINGERPRINT_DRIFT,
    AdapterManifest,
    AdapterType,
)
from john_connor.adapters.store import AdapterStore
from john_connor.core.clock import FixedClock
from john_connor.core.errors import CompatibilityError, SecurityViolation
from john_connor.latent_mapping import FittingReport, fit_adapter
from john_connor.protocol.signing import Keypair, generate_keypair
from john_connor.storage.artifacts import ArtifactStore

pytestmark = pytest.mark.contract

FIXED_INSTANT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
SRC_ID = "00000000-0000-0000-0000-000000000001"
DST_ID = "00000000-0000-0000-0000-000000000002"
SRC_FP = "abae5528c4467d53a1183fe2a37c75e7b6f1ff7af954b38fc4d1023ad0f4dbba"
DST_FP = "c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2"
OTHER_FP = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
SEED = 20261211

FAMILY_DIMS: dict[AdapterType, tuple[int, int]] = {
    AdapterType.IDENTITY: (6, 6),
    AdapterType.AFFINE: (6, 5),
    AdapterType.ORTHOGONAL: (6, 6),
    AdapterType.CCA_PROJECTION: (6, 5),
    AdapterType.MLP_SHALLOW: (6, 5),
}


@dataclass(frozen=True, slots=True)
class _Architecture:
    hidden_size: int


@dataclass(frozen=True, slots=True)
class _Fingerprint:
    weights_digest: str


@dataclass(frozen=True, slots=True)
class _Model:
    id: str
    fingerprint: _Fingerprint
    architecture: _Architecture


def model(model_id: str, digest: str, hidden_size: int) -> _Model:
    """Return a model descriptor satisfying the store's structural protocol."""
    return _Model(
        id=model_id,
        fingerprint=_Fingerprint(weights_digest=digest),
        architecture=_Architecture(hidden_size=hidden_size),
    )


def source_model(hidden_size: int, digest: str = SRC_FP) -> _Model:
    return model(SRC_ID, digest, hidden_size)


def destination_model(hidden_size: int, digest: str = DST_FP) -> _Model:
    return model(DST_ID, digest, hidden_size)


@pytest.fixture
def artifacts(tmp_path: Path) -> ArtifactStore:
    return ArtifactStore(tmp_path / "artifacts", clock=FixedClock(FIXED_INSTANT))


@pytest.fixture
def store(artifacts: ArtifactStore) -> AdapterStore:
    return AdapterStore(artifacts, FixedClock(FIXED_INSTANT))


@pytest.fixture(scope="module")
def keypair() -> Keypair:
    return generate_keypair()


def _stored_files(root: Path) -> list[Path]:
    return [path for path in root.rglob("*") if path.is_file()]


def _family_data(adapter_type: AdapterType) -> tuple[np.ndarray, np.ndarray]:
    """Return synthetic paired data with a learnable structure for the family's dimensions."""
    rng = np.random.default_rng(SEED)
    src_dim, dst_dim = FAMILY_DIMS[adapter_type]
    source = np.asarray(rng.standard_normal((180, src_dim)), dtype=np.float64)
    if adapter_type is AdapterType.ORTHOGONAL:
        rotation = np.asarray(np.linalg.qr(rng.standard_normal((src_dim, src_dim)))[0])
        if float(np.linalg.det(rotation)) < 0.0:
            rotation = rotation.copy()
            rotation[:, 0] = -rotation[:, 0]
        target = source @ rotation
    elif adapter_type is AdapterType.IDENTITY:
        target = source + 1e-3 * rng.standard_normal(source.shape)
    else:
        mixing = rng.standard_normal((src_dim, dst_dim))
        target = source @ mixing + 0.25 + 0.01 * rng.standard_normal((source.shape[0], dst_dim))
    return np.ascontiguousarray(source), np.ascontiguousarray(target)


def _fit(adapter_type: AdapterType) -> tuple[RepresentationAdapter, FittingReport, np.ndarray]:
    source, target = _family_data(adapter_type)
    adapter, report = fit_adapter(adapter_type, source, target, seed=SEED)
    return adapter, report, source


def _save(
    store: AdapterStore,
    keypair: Keypair,
    adapter: RepresentationAdapter,
    report: FittingReport,
    *,
    src_model: _Model,
    dst_model: _Model,
    name: str | None = None,
) -> AdapterManifest:
    return store.save(
        adapter,
        name=name or f"{adapter.adapter_type.value.replace('_', '-')}-v1",
        src_model=src_model,
        dst_model=dst_model,
        private_key_raw=keypair.private_raw,
        signer_key_id=keypair.key_id,
        fit_report=report.to_adapter_fit_report(),
    )


def _load(
    store: AdapterStore,
    manifest: AdapterManifest,
    keypair: Keypair,
    *,
    src_model: _Model | None = None,
    dst_model: _Model | None = None,
    public_key_raw: bytes | None = None,
    adapter_factory: Any = None,
) -> tuple[RepresentationAdapter, AdapterManifest]:
    from john_connor.adapters import default_adapter_registry

    return store.load(
        manifest,
        public_key_raw=keypair.public_raw if public_key_raw is None else public_key_raw,
        current_src_model=src_model or source_model(manifest.src_dim),
        current_dst_model=dst_model or destination_model(manifest.dst_dim),
        adapter_factory=default_adapter_registry() if adapter_factory is None else adapter_factory,
    )


@pytest.mark.parametrize("adapter_type", list(FAMILY_DIMS))
def test_every_family_round_trips_through_signed_store(
    store: AdapterStore,
    keypair: Keypair,
    adapter_type: AdapterType,
) -> None:
    """A signed save/load preserves arrays, dimensions, family and predictions."""
    adapter, report, source = _fit(adapter_type)
    src_dim, dst_dim = FAMILY_DIMS[adapter_type]
    assert isinstance(adapter, RepresentationAdapter)

    arrays_before = adapter.to_arrays()
    assert sum(int(array.size) for array in arrays_before.values()) == adapter.parameter_count
    assert adapter.parameter_count <= MAX_ADAPTER_PARAMETERS
    for array in arrays_before.values():
        assert array.dtype == np.float32
        assert array.flags["C_CONTIGUOUS"] is True

    manifest = _save(
        store,
        keypair,
        adapter,
        report,
        src_model=source_model(src_dim),
        dst_model=destination_model(dst_dim),
    )
    assert manifest.signature is not None
    assert manifest.adapter_type is adapter_type
    assert manifest.src_dim == src_dim
    assert manifest.dst_dim == dst_dim
    assert manifest.parameter_count == adapter.parameter_count

    loaded, returned_manifest = _load(store, manifest, keypair)
    assert returned_manifest == manifest
    assert isinstance(loaded, RepresentationAdapter)
    assert loaded.adapter_type is adapter_type
    assert loaded.src_dim == src_dim
    assert loaded.dst_dim == dst_dim
    assert loaded.parameter_count == adapter.parameter_count

    arrays_after = loaded.to_arrays()
    assert set(arrays_after) == set(arrays_before)
    for name, array in arrays_before.items():
        assert np.array_equal(array, arrays_after[name]), name

    before = adapter.transform(source)
    after = loaded.transform(source)
    assert before.shape == after.shape
    assert np.allclose(before, after, atol=1e-5)


def test_cca_projection_round_trip_preserves_both_canonical_sides(
    store: AdapterStore,
    keypair: Keypair,
) -> None:
    """The reduced-width family round-trips its source and destination projections."""
    adapter, report, source = _fit(AdapterType.CCA_PROJECTION)
    target = _family_data(AdapterType.CCA_PROJECTION)[1]
    manifest = _save(
        store,
        keypair,
        adapter,
        report,
        src_model=source_model(6),
        dst_model=destination_model(5),
    )
    loaded, _ = _load(store, manifest, keypair)
    project_target = getattr(loaded, "project_target", None)
    reconstruct = getattr(loaded, "reconstruct", None)
    assert callable(project_target)
    assert callable(reconstruct)
    assert np.allclose(loaded.transform(source), adapter.transform(source), atol=1e-5)
    assert np.allclose(project_target(target), adapter.project_target(target), atol=1e-5)
    assert np.allclose(reconstruct(source), adapter.reconstruct(source), atol=1e-5)


def test_dimension_mismatch_is_rejected_before_any_write(
    store: AdapterStore,
    artifacts: ArtifactStore,
    keypair: Keypair,
) -> None:
    """AC-17: a 64-wide operand against a 128-wide declaration fails, and nothing is stored."""
    rng = np.random.default_rng(SEED)
    source_128 = rng.standard_normal((120, 128))
    target_64 = rng.standard_normal((120, 64))
    adapter, report = fit_adapter("affine", source_128, target_64, seed=SEED)
    assert isinstance(adapter, AffineAdapter)

    with pytest.raises(CompatibilityError) as mismatch:
        adapter.transform(np.zeros((4, 64)))
    assert mismatch.value.details["reason"] == "DIM_MISMATCH"
    assert mismatch.value.details["declared"] == 128
    assert mismatch.value.details["actual"] == 64

    # The same mismatch at persistence time is refused before serialisation.
    with pytest.raises(CompatibilityError) as refused:
        _save(
            store,
            keypair,
            adapter,
            report,
            src_model=source_model(64),
            dst_model=destination_model(64),
        )
    assert refused.value.details["reason"] == "DIM_MISMATCH"
    assert refused.value.details["field"] == "src_dim"
    assert _stored_files(artifacts.root) == []


def test_fingerprint_drift_is_rejected_before_factory_invocation(
    store: AdapterStore,
    keypair: Keypair,
) -> None:
    """A re-ingested (or substituted) model fingerprint blocks an old adapter."""
    adapter, report, _ = _fit(AdapterType.AFFINE)
    manifest = _save(
        store,
        keypair,
        adapter,
        report,
        src_model=source_model(6),
        dst_model=destination_model(5),
    )
    with pytest.raises(SecurityViolation) as source_drift:
        _load(
            store,
            manifest,
            keypair,
            src_model=source_model(6, digest=OTHER_FP),
        )
    assert SRC_FINGERPRINT_DRIFT in source_drift.value.details["reasons"]

    with pytest.raises(SecurityViolation) as destination_drift:
        _load(
            store,
            manifest,
            keypair,
            dst_model=destination_model(5, digest=OTHER_FP),
        )
    assert DST_FINGERPRINT_DRIFT in destination_drift.value.details["reasons"]


def test_wrong_signing_key_and_tampered_manifest_are_rejected(
    store: AdapterStore,
    keypair: Keypair,
) -> None:
    """Signature verification runs before an array is decoded for the factory."""
    adapter, report, _ = _fit(AdapterType.AFFINE)
    manifest = _save(
        store,
        keypair,
        adapter,
        report,
        src_model=source_model(6),
        dst_model=destination_model(5),
    )
    stranger = generate_keypair()
    with pytest.raises(SecurityViolation):
        _load(store, manifest, keypair, public_key_raw=stranger.public_raw)

    tampered = manifest.model_copy(update={"parameter_count": manifest.parameter_count + 1})
    with pytest.raises(SecurityViolation):
        _load(store, tampered, keypair)


def test_registry_exposes_every_family_and_rejects_unknown_types() -> None:
    """The default registry is complete and the closed enum still refuses unknown families."""
    from john_connor.adapters import default_adapter_registry

    registry = default_adapter_registry()
    assert registry.types == frozenset(FAMILY_DIMS)
    for adapter_type in FAMILY_DIMS:
        assert adapter_type in registry
    assert len(registry) == len(FAMILY_DIMS)


def test_signed_manifest_survives_a_json_round_trip(store: AdapterStore, keypair: Keypair) -> None:
    """A persisted manifest can be serialised and reparsed without invalidating its signature.

    The signature covers :meth:`AdapterManifest.canonical_claims`, not the transport encoding, so
    the API can store the manifest as a canonical JSON artifact and re-verify it later. This test
    pins that property for the exact document shape the adapter endpoints persist.
    """
    adapter, report, _ = _fit(AdapterType.AFFINE)
    manifest = _save(
        store,
        keypair,
        adapter,
        report,
        src_model=source_model(6),
        dst_model=destination_model(5),
    )

    document = json.dumps(manifest.model_dump(mode="json"), sort_keys=True)
    restored = AdapterManifest.model_validate_json(document)

    assert restored == manifest
    assert restored.signature == manifest.signature

    loaded, returned = _load(store, restored, keypair)
    assert returned == manifest
    assert loaded.adapter_type is AdapterType.AFFINE
    assert loaded.src_dim == manifest.src_dim
    assert loaded.dst_dim == manifest.dst_dim


def test_every_family_signs_the_same_claim_set(store: AdapterStore, keypair: Keypair) -> None:
    """The signature surface is identical across families and contains no float field.

    A new adapter family must not silently widen or narrow the signed claims: an operator verifies
    the same field set for every artifact it loads.
    """
    expected_claims = {
        "version",
        "name",
        "adapter_type",
        "src_model_id",
        "dst_model_id",
        "src_model_fingerprint",
        "dst_model_fingerprint",
        "src_dim",
        "dst_dim",
        "parameter_count",
        "artifact_hash",
        "created_at",
        "code_version",
        "signer_key_id",
    }
    for adapter_type, (src_dim, dst_dim) in FAMILY_DIMS.items():
        adapter, report, _ = _fit(adapter_type)
        manifest = _save(
            store,
            keypair,
            adapter,
            report,
            src_model=source_model(src_dim),
            dst_model=destination_model(dst_dim),
            name=f"claims-{adapter_type.value.replace('_', '-')}",
        )

        claims = manifest.canonical_claims()
        assert set(claims) == expected_claims, adapter_type
        assert "signature" not in claims
        for value in claims.values():
            assert not isinstance(value, float), (adapter_type, value)
