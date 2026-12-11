"""Unit tests for signed adapter manifests and the safetensors-backed adapter store (JC-040).

Threat ``T-02`` (artifact substitution) and ``T-05`` (cross-model incompatibility) are the reason
this suite exists. The tests pin the properties that make an adapter artifact safe to load:

1. A saved adapter round-trips through safetensors with exact array recovery, and the stored bytes
   are a plain safetensors document - never pickle, zip or another executable container.
2. The Ed25519 signature covers every claim except itself, so tampering with a fingerprint, a
   dimension or the artifact digest is rejected before any factory sees an array.
3. An artifact whose stored bytes no longer hash to the manifest digest is rejected with the
   HIGH-severity integrity error, and the write-once store is never repaired in place.
4. The parameter budget and the model-width contract are checked before serialisation and on load.
5. Fingerprint drift against the *current* registry rows blocks an adapter fitted on old weights.
6. Unknown adapter families are rejected by the closed enum, and an empty factory registry cannot
   silently fall back to identity.

The dummy adapters are test doubles for the store boundary only; the real fitting math for
``identity``/``affine``/``orthogonal`` is exercised by JC-041.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import load as load_safetensors
from safetensors.numpy import save as save_safetensors

from john_connor.adapters.base import (
    AdapterFactory,
    AdapterFitReport,
    AdapterRegistry,
    RepresentationAdapter,
)
from john_connor.adapters.entity import (
    DST_FINGERPRINT_DRIFT,
    MAX_ADAPTER_PARAMETERS,
    SRC_FINGERPRINT_DRIFT,
    AdapterManifest,
    AdapterType,
    manifest_digest,
)
from john_connor.adapters.store import (
    ADAPTER_CODE_VERSION,
    ADAPTER_MEDIA_TYPE,
    AdapterStore,
)
from john_connor.core.clock import FixedClock
from john_connor.core.errors import (
    CompatibilityError,
    ResourceLimitError,
    SecurityViolation,
    ValidationFailure,
)
from john_connor.core.hashing import canonical_json_bytes
from john_connor.protocol.signing import Keypair, generate_keypair, sign_bytes
from john_connor.storage.artifacts import (
    ArtifactIntegrityError,
    ArtifactKind,
    ArtifactStore,
)

pytestmark = pytest.mark.unit

FIXED_INSTANT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
SRC_ID = "00000000-0000-0000-0000-000000000001"
DST_ID = "00000000-0000-0000-0000-000000000002"
SRC_FP = "abae5528c4467d53a1183fe2a37c75e7b6f1ff7af954b38fc4d1023ad0f4dbba"
DST_FP = "c33b099430321fe7224d53db42525cfd7d540f460bfb9b7b0538e767eee522c2"
OTHER_FP = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
ARTIFACT_HASH = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
SEED = 20261211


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


def model(model_id: str = SRC_ID, digest: str = SRC_FP, hidden_size: int = 4) -> _Model:
    return _Model(
        id=model_id,
        fingerprint=_Fingerprint(weights_digest=digest),
        architecture=_Architecture(hidden_size=hidden_size),
    )


def source_model(hidden_size: int = 4, digest: str = SRC_FP) -> _Model:
    return model(SRC_ID, digest, hidden_size)


def destination_model(hidden_size: int = 3, digest: str = DST_FP) -> _Model:
    return model(DST_ID, digest, hidden_size)


@dataclass(frozen=True, slots=True)
class _IdentityAdapter:
    """Parameter-free identity mapping used to exercise the zero-array path."""

    src_dim: int
    dst_dim: int
    adapter_type: AdapterType = AdapterType.IDENTITY

    @property
    def parameter_count(self) -> int:
        return 0

    def fit(self, X: np.ndarray, Y: np.ndarray) -> AdapterFitReport:  # noqa: N803
        return AdapterFitReport(
            r2=1.0,
            mse=0.0,
            cosine=1.0,
            n_train=int(X.shape[0]),
            n_test=int(Y.shape[0]),
            seed=SEED,
            parameter_count=0,
            baseline_delta=0.0,
        )

    def transform(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        return np.ascontiguousarray(X, dtype=np.float32)

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {}

    @classmethod
    def from_arrays(
        cls,
        arrays: dict[str, np.ndarray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> _IdentityAdapter:
        if arrays:
            raise AssertionError("identity adapter received arrays")
        return cls(src_dim=src_dim, dst_dim=dst_dim)


@dataclass(frozen=True, slots=True)
class _AffineAdapter:
    """Dummy affine map ``X @ weight + bias`` used to exercise the parameterised path."""

    src_dim: int
    dst_dim: int
    weight: np.ndarray
    bias: np.ndarray
    adapter_type: AdapterType = AdapterType.AFFINE

    @property
    def parameter_count(self) -> int:
        return int(self.weight.size) + int(self.bias.size)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> AdapterFitReport:  # noqa: N803
        predictions = self.transform(X)
        residual = Y - predictions
        total = float(np.sum(np.square(Y - Y.mean(axis=0))))
        ss_res = float(np.sum(np.square(residual)))
        r2 = 0.0 if total == 0.0 else 1.0 - ss_res / total
        return AdapterFitReport(
            r2=r2,
            mse=float(np.mean(np.square(residual))),
            cosine=1.0,
            n_train=int(X.shape[0]),
            n_test=int(Y.shape[0]),
            seed=SEED,
            parameter_count=self.parameter_count,
            baseline_delta=0.0,
        )

    def transform(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        return np.ascontiguousarray(X, dtype=np.float32) @ self.weight + self.bias

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {"weight": self.weight, "bias": self.bias}

    @classmethod
    def from_arrays(
        cls,
        arrays: dict[str, np.ndarray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> _AffineAdapter:
        weight = np.ascontiguousarray(arrays["weight"], dtype=np.float32)
        bias = np.ascontiguousarray(arrays["bias"], dtype=np.float32)
        if weight.shape != (src_dim, dst_dim) or bias.shape != (dst_dim,):
            raise AssertionError("unexpected affine layout")
        return cls(src_dim=src_dim, dst_dim=dst_dim, weight=weight, bias=bias)


def _affine_factory(
    arrays: dict[str, np.ndarray],
    *,
    src_dim: int,
    dst_dim: int,
) -> _AffineAdapter:
    return _AffineAdapter.from_arrays(arrays, src_dim=src_dim, dst_dim=dst_dim)


def _identity_factory(
    arrays: dict[str, np.ndarray],
    *,
    src_dim: int,
    dst_dim: int,
) -> _IdentityAdapter:
    return _IdentityAdapter.from_arrays(arrays, src_dim=src_dim, dst_dim=dst_dim)


def make_affine(src_dim: int = 4, dst_dim: int = 3, seed: int = SEED) -> _AffineAdapter:
    rng = np.random.default_rng(seed)
    weight = np.ascontiguousarray(rng.standard_normal((src_dim, dst_dim)), dtype=np.float32)
    bias = np.ascontiguousarray(rng.standard_normal((dst_dim,)), dtype=np.float32)
    return _AffineAdapter(src_dim=src_dim, dst_dim=dst_dim, weight=weight, bias=bias)


def fit_report(
    parameter_count: int,
    *,
    n_train: int = 32,
    n_test: int = 8,
    seed: int = SEED,
    baseline_delta: float = 0.25,
) -> AdapterFitReport:
    return AdapterFitReport(
        r2=0.98,
        mse=0.02,
        cosine=0.97,
        n_train=n_train,
        n_test=n_test,
        seed=seed,
        parameter_count=parameter_count,
        baseline_delta=baseline_delta,
    )


@pytest.fixture
def artifacts(tmp_path: Path) -> ArtifactStore:
    return ArtifactStore(tmp_path / "artifacts", clock=FixedClock(FIXED_INSTANT))


@pytest.fixture
def store(artifacts: ArtifactStore) -> AdapterStore:
    return AdapterStore(artifacts, FixedClock(FIXED_INSTANT))


@pytest.fixture(scope="module")
def keypair() -> Keypair:
    return generate_keypair()


def save_affine(
    store: AdapterStore,
    keypair: Keypair,
    *,
    adapter: _AffineAdapter | None = None,
    name: str = "affine-v1",
    src_model: _Model | None = None,
    dst_model: _Model | None = None,
) -> AdapterManifest:
    resolved = make_affine() if adapter is None else adapter
    return store.save(
        resolved,
        name=name,
        src_model=source_model(resolved.src_dim) if src_model is None else src_model,
        dst_model=destination_model(resolved.dst_dim) if dst_model is None else dst_model,
        private_key_raw=keypair.private_raw,
        signer_key_id=keypair.key_id,
        fit_report=fit_report(resolved.parameter_count),
    )


def load_affine(
    store: AdapterStore,
    manifest: AdapterManifest,
    keypair: Keypair,
    *,
    src_model: _Model | None = None,
    dst_model: _Model | None = None,
    adapter_factory: Any = _affine_factory,
) -> tuple[RepresentationAdapter, AdapterManifest]:
    return store.load(
        manifest,
        public_key_raw=keypair.public_raw,
        current_src_model=source_model() if src_model is None else src_model,
        current_dst_model=destination_model() if dst_model is None else dst_model,
        adapter_factory=adapter_factory,
    )


def manifest_payload(
    *,
    artifact_hash: str = ARTIFACT_HASH,
    adapter_type: AdapterType = AdapterType.AFFINE,
    src_dim: int = 4,
    dst_dim: int = 3,
    parameter_count: int = 15,
    src_fingerprint: str = SRC_FP,
    dst_fingerprint: str = DST_FP,
    name: str = "affine-v1",
) -> dict[str, Any]:
    return {
        "version": 1,
        "name": name,
        "adapter_type": adapter_type,
        "src_model_id": SRC_ID,
        "dst_model_id": DST_ID,
        "src_model_fingerprint": src_fingerprint,
        "dst_model_fingerprint": dst_fingerprint,
        "src_dim": src_dim,
        "dst_dim": dst_dim,
        "parameter_count": parameter_count,
        "artifact_hash": artifact_hash,
        "created_at": FIXED_INSTANT,
        "code_version": ADAPTER_CODE_VERSION,
    }


def sign_payload(payload: dict[str, Any], keypair: Keypair) -> AdapterManifest:
    unsigned_payload = dict(payload)
    unsigned_payload["signature"] = None
    unsigned_payload["signer_key_id"] = keypair.key_id
    unsigned = AdapterManifest.model_validate(unsigned_payload)
    signature = sign_bytes(
        keypair.private_raw,
        canonical_json_bytes(unsigned.canonical_claims()),
    )
    signed_payload = dict(unsigned_payload)
    signed_payload["signature"] = signature
    return AdapterManifest.model_validate(signed_payload)


def artifact_files(artifacts: ArtifactStore) -> list[Path]:
    return [path for path in artifacts.root.rglob("*") if path.is_file()]


# -------------------------------------------------------------------------------------------------
# Round-trip and manifest binding
# -------------------------------------------------------------------------------------------------


def test_identity_adapter_round_trip(store: AdapterStore, keypair: Keypair) -> None:
    manifest = store.save(
        _IdentityAdapter(src_dim=4, dst_dim=4),
        name="identity-v1",
        src_model=source_model(4),
        dst_model=model(SRC_ID, SRC_FP, 4),
        private_key_raw=keypair.private_raw,
        signer_key_id=keypair.key_id,
        fit_report=fit_report(0),
    )

    assert manifest.is_signed
    assert manifest.adapter_type is AdapterType.IDENTITY
    assert manifest.parameter_count == 0
    assert store.artifacts.exists(manifest.artifact_hash)
    assert load_safetensors(store.artifacts.read_bytes(manifest.artifact_hash)) == {}

    adapter, loaded_manifest = store.load(
        manifest,
        public_key_raw=keypair.public_raw,
        current_src_model=source_model(4),
        current_dst_model=model(SRC_ID, SRC_FP, 4),
        adapter_factory=AdapterRegistry({AdapterType.IDENTITY: _identity_factory}),
    )

    assert loaded_manifest == manifest
    assert adapter.adapter_type is AdapterType.IDENTITY
    data = np.eye(4, dtype=np.float32)
    np.testing.assert_array_equal(adapter.transform(data), data)


def test_affine_adapter_round_trip_restores_arrays(store: AdapterStore, keypair: Keypair) -> None:
    adapter = make_affine(4, 3)
    manifest = save_affine(store, keypair, adapter=adapter)

    assert manifest.src_dim == 4
    assert manifest.dst_dim == 3
    assert manifest.parameter_count == adapter.parameter_count == 15
    assert manifest.src_model_fingerprint == SRC_FP
    assert manifest.dst_model_fingerprint == DST_FP
    assert store.artifacts.verify(manifest.artifact_hash)

    loaded, loaded_manifest = load_affine(store, manifest, keypair)

    assert loaded_manifest == manifest
    assert loaded.adapter_type is AdapterType.AFFINE
    restored = loaded.to_arrays()
    np.testing.assert_array_equal(restored["weight"], adapter.weight)
    np.testing.assert_array_equal(restored["bias"], adapter.bias)
    sample = np.arange(8, dtype=np.float32).reshape(2, 4)
    np.testing.assert_allclose(loaded.transform(sample), adapter.transform(sample), rtol=0, atol=0)


def test_manifest_canonicalisation_is_order_independent(keypair: Keypair) -> None:
    payload = manifest_payload()
    payload["signature"] = None
    payload["signer_key_id"] = keypair.key_id
    first = AdapterManifest.model_validate(dict(payload))
    second = AdapterManifest.model_validate(dict(reversed(list(payload.items()))))

    assert canonical_json_bytes(first.canonical_claims()) == canonical_json_bytes(
        second.canonical_claims()
    )
    assert manifest_digest(first) == manifest_digest(second)
    assert "signature" not in first.canonical_claims()

    assert (
        sign_payload(manifest_payload(), keypair).signature
        == sign_payload(
            dict(reversed(list(manifest_payload().items()))),
            keypair,
        ).signature
    )


def test_saved_artifact_is_plain_non_executable_safetensors(
    store: AdapterStore,
    keypair: Keypair,
) -> None:
    manifest = save_affine(store, keypair)
    data = store.artifacts.read_bytes(manifest.artifact_hash)

    assert not data.startswith(b"\x80")
    assert not data.startswith(b"PK\x03\x04")
    header_length = int.from_bytes(data[:8], "little")
    assert data[8:9] == b"{"
    assert header_length <= len(data) - 8

    arrays = load_safetensors(data)
    assert set(arrays) == {"weight", "bias"}
    assert all(array.dtype == np.float32 for array in arrays.values())


# -------------------------------------------------------------------------------------------------
# Signature and artifact integrity
# -------------------------------------------------------------------------------------------------


def test_tampered_manifest_claim_fails_signature(store: AdapterStore, keypair: Keypair) -> None:
    manifest = save_affine(store, keypair)
    tampered = manifest.model_copy(update={"src_model_fingerprint": OTHER_FP})

    with pytest.raises(SecurityViolation) as info:
        load_affine(store, tampered, keypair)

    assert info.value.details["reason"] == "SIGNATURE_INVALID"
    assert info.value.severity == "HIGH"


def test_unsigned_manifest_is_refused_before_artifact_access(
    store: AdapterStore,
    keypair: Keypair,
) -> None:
    unsigned = AdapterManifest.model_validate(manifest_payload())

    with pytest.raises(SecurityViolation) as info:
        load_affine(store, unsigned, keypair)

    assert info.value.details["reason"] == "SIGNATURE_MISSING"


def test_wrong_verification_key_is_refused(store: AdapterStore, keypair: Keypair) -> None:
    manifest = save_affine(store, keypair)
    attacker = generate_keypair()

    with pytest.raises(SecurityViolation) as info:
        load_affine(store, manifest, attacker)

    assert info.value.details["reason"] == "SIGNER_KEY_MISMATCH"


def test_artifact_substitution_is_detected(store: AdapterStore, keypair: Keypair) -> None:
    manifest = save_affine(store, keypair)
    path = store.artifacts.resolve(manifest.artifact_hash)
    path.write_bytes(b"john connor" * 128)

    with pytest.raises(ArtifactIntegrityError) as info:
        load_affine(store, manifest, keypair)

    assert info.value.code == "jc.integrity.artifact_corrupted"


def test_pickle_payload_with_valid_digest_is_refused(
    store: AdapterStore,
    keypair: Keypair,
    artifacts: ArtifactStore,
) -> None:
    pickle_like = b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00N."
    reference = artifacts.put_bytes(
        pickle_like,
        kind=ArtifactKind.ADAPTER,
        media_type=ADAPTER_MEDIA_TYPE,
    )
    manifest = sign_payload(manifest_payload(artifact_hash=reference.hash), keypair)

    with pytest.raises(SecurityViolation) as info:
        load_affine(store, manifest, keypair)

    assert info.value.details["reason"] == "UNSAFE_CONTAINER"


def test_float64_payload_is_rejected(
    store: AdapterStore, keypair: Keypair, artifacts: ArtifactStore
) -> None:
    payload = save_safetensors(
        {
            "weight": np.zeros((4, 3), dtype=np.float64),
            "bias": np.zeros((3,), dtype=np.float64),
        }
    )
    reference = artifacts.put_bytes(
        payload,
        kind=ArtifactKind.ADAPTER,
        media_type=ADAPTER_MEDIA_TYPE,
    )
    manifest = sign_payload(manifest_payload(artifact_hash=reference.hash), keypair)

    with pytest.raises(CompatibilityError) as info:
        load_affine(store, manifest, keypair)

    assert info.value.details["reason"] == "DTYPE_MISMATCH"


# -------------------------------------------------------------------------------------------------
# Budget, dimensions, drift and factory resolution
# -------------------------------------------------------------------------------------------------


def test_parameter_budget_is_rejected_before_write(
    store: AdapterStore,
    keypair: Keypair,
) -> None:
    class BudgetBuster:
        adapter_type = AdapterType.AFFINE
        src_dim = 4
        dst_dim = 3
        parameter_count = MAX_ADAPTER_PARAMETERS + 1
        serialise_called = False

        def to_arrays(self) -> dict[str, np.ndarray]:
            self.serialise_called = True
            raise AssertionError("serialisation must not run for an over-budget adapter")

    buster = BudgetBuster()
    with pytest.raises(ResourceLimitError) as info:
        store.save(
            buster,  # type: ignore[arg-type]
            name="affine-v1",
            src_model=source_model(4),
            dst_model=destination_model(3),
            private_key_raw=keypair.private_raw,
            signer_key_id=keypair.key_id,
            fit_report=fit_report(0),
        )

    assert info.value.details["parameter_count"] == MAX_ADAPTER_PARAMETERS + 1
    assert buster.serialise_called is False
    assert artifact_files(store.artifacts) == []


def test_dimension_mismatch_at_save_is_rejected_before_write(
    store: AdapterStore,
    keypair: Keypair,
) -> None:
    with pytest.raises(CompatibilityError) as info:
        save_affine(store, keypair, src_model=source_model(5))

    assert info.value.details["reason"] == "DIM_MISMATCH"
    assert info.value.details["field"] == "src_dim"
    assert artifact_files(store.artifacts) == []


def test_dimension_drift_at_load_is_rejected(store: AdapterStore, keypair: Keypair) -> None:
    manifest = save_affine(store, keypair)

    with pytest.raises(CompatibilityError) as info:
        load_affine(store, manifest, keypair, src_model=source_model(5))

    assert info.value.details["reason"] == "DIM_MISMATCH"


def test_signed_manifest_with_wrong_tensor_shapes_is_rejected(
    store: AdapterStore,
    keypair: Keypair,
    artifacts: ArtifactStore,
) -> None:
    payload = save_safetensors({"weight": np.zeros((2, 2), dtype=np.float32)})
    reference = artifacts.put_bytes(
        payload,
        kind=ArtifactKind.ADAPTER,
        media_type=ADAPTER_MEDIA_TYPE,
    )
    manifest = sign_payload(
        manifest_payload(artifact_hash=reference.hash, parameter_count=4),
        keypair,
    )

    with pytest.raises(CompatibilityError) as info:
        load_affine(store, manifest, keypair)

    assert info.value.details["reason"] == "SRC_DIM_ABSENT"


def test_signed_manifest_with_wrong_parameter_count_is_rejected(
    store: AdapterStore,
    keypair: Keypair,
) -> None:
    manifest = save_affine(store, keypair)
    tampered_payload = manifest_payload(
        artifact_hash=manifest.artifact_hash,
        parameter_count=manifest.parameter_count - 1,
    )
    tampered = sign_payload(tampered_payload, keypair)

    with pytest.raises(SecurityViolation) as info:
        load_affine(store, tampered, keypair)

    assert info.value.details["reason"] == "PARAMETER_COUNT_MISMATCH"


@pytest.mark.parametrize(
    ("current_src", "current_dst", "expected"),
    [
        (source_model(digest=OTHER_FP), destination_model(), (SRC_FINGERPRINT_DRIFT,)),
        (source_model(), destination_model(digest=OTHER_FP), (DST_FINGERPRINT_DRIFT,)),
        (
            source_model(digest=OTHER_FP),
            destination_model(digest=OTHER_FP),
            (SRC_FINGERPRINT_DRIFT, DST_FINGERPRINT_DRIFT),
        ),
    ],
)
def test_fingerprint_drift_blocks_load(
    store: AdapterStore,
    keypair: Keypair,
    current_src: _Model,
    current_dst: _Model,
    expected: tuple[str, ...],
) -> None:
    manifest = save_affine(store, keypair)

    with pytest.raises(SecurityViolation) as info:
        load_affine(store, manifest, keypair, src_model=current_src, dst_model=current_dst)

    assert info.value.details["reasons"] == expected
    assert info.value.severity == "HIGH"


def test_unknown_adapter_type_is_rejected(store: AdapterStore, keypair: Keypair) -> None:
    with pytest.raises(ValidationFailure) as info:
        AdapterManifest.model_validate({**manifest_payload(), "adapter_type": "quantum_teleport"})

    assert info.value.details["value"] == "quantum_teleport"
    assert set(info.value.details["allowed"]) == {member.value for member in AdapterType}

    manifest = save_affine(store, keypair)
    with pytest.raises(ValidationFailure):
        load_affine(store, manifest, keypair, adapter_factory=AdapterRegistry())


def test_registry_requires_an_explicit_factory(keypair: Keypair) -> None:
    registry = AdapterRegistry()
    assert AdapterType.AFFINE not in registry
    assert registry.types == frozenset()
    with pytest.raises(ValidationFailure):
        registry.resolve(AdapterType.AFFINE)

    populated = registry.register(AdapterType.AFFINE, _affine_factory)
    assert populated.resolve(AdapterType.AFFINE) is _affine_factory
    assert populated.resolve("affine") is _affine_factory
    assert AdapterType.AFFINE in populated
    assert len(populated) == 1

    with pytest.raises(ValidationFailure):
        populated.register(AdapterType.AFFINE, _identity_factory)
    with pytest.raises(ValidationFailure):
        AdapterRegistry({"not-a-type": _affine_factory})


def test_factory_contract_violation_is_rejected(store: AdapterStore, keypair: Keypair) -> None:
    manifest = save_affine(store, keypair)

    def wrong_dimension_factory(
        arrays: dict[str, np.ndarray],
        *,
        src_dim: int,
        dst_dim: int,
    ) -> _AffineAdapter:
        return _AffineAdapter(
            src_dim=src_dim + 1,
            dst_dim=dst_dim,
            weight=np.zeros((src_dim + 1, dst_dim), dtype=np.float32),
            bias=np.zeros((dst_dim,), dtype=np.float32),
        )

    with pytest.raises(SecurityViolation) as info:
        load_affine(store, manifest, keypair, adapter_factory=wrong_dimension_factory)

    assert info.value.details["reason"] == "FACTORY_DIMENSION_MISMATCH"


# -------------------------------------------------------------------------------------------------
# Fit report contract
# -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_train": 0},
        {"mse": -1.0},
        {"cosine": 1.5},
        {"r2": float("nan")},
        {"seed": -1},
        {"parameter_count": MAX_ADAPTER_PARAMETERS + 1},
    ],
)
def test_fit_report_rejects_invalid_evidence(overrides: dict[str, Any]) -> None:
    payload: dict[str, Any] = {
        "r2": 0.9,
        "mse": 0.1,
        "cosine": 0.9,
        "n_train": 8,
        "n_test": 2,
        "seed": 1,
        "parameter_count": 10,
        "baseline_delta": 0.1,
    }
    payload.update(overrides)

    with pytest.raises(ValidationFailure):
        AdapterFitReport(**payload)


def test_signer_key_id_must_match_the_private_key(store: AdapterStore) -> None:
    signer = generate_keypair()
    other = generate_keypair()
    adapter = make_affine()

    with pytest.raises(SecurityViolation) as info:
        store.save(
            adapter,
            name="affine-v1",
            src_model=source_model(4),
            dst_model=destination_model(3),
            private_key_raw=signer.private_raw,
            signer_key_id=other.key_id,
            fit_report=fit_report(adapter.parameter_count),
        )

    assert info.value.details["reason"] == "SIGNER_KEY_MISMATCH"
    assert artifact_files(store.artifacts) == []


def test_manifest_ids_must_be_canonical_uuids() -> None:
    invalid = str(uuid.uuid4()).upper()
    with pytest.raises(ValidationFailure):
        AdapterManifest.model_validate({**manifest_payload(), "src_model_id": invalid})


def test_adapter_factory_type_is_annotated_for_mypy() -> None:
    factory: AdapterFactory = _affine_factory
    assert callable(factory)
