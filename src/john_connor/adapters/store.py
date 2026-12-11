"""Safetensors-backed adapter storage with a signed, fingerprint-bound manifest.

The store is deliberately the only place that turns adapter bytes into an object. It performs a
fixed sequence and never deserialises executable content:

1. **Budget first.** A parameter count above the hard 200,000 cap is refused before any tensor is
   serialised or written (AC-18 discipline, applied at persistence time as well).
2. **Contract before write.** The adapter's declared ``src_dim``/``dst_dim`` must match the hidden
   size of the models it claims to connect, and the arrays it emits must sum to its declared
   parameter count. A failing adapter leaves the store untouched.
3. **Safetensors only.** Arrays are encoded in memory with :func:`safetensors.numpy.save`; no
   pickle, no ``.bin``, no archive container. The resulting bytes are content-addressed (``T-02``).
4. **Signed claims.** The manifest is signed with Ed25519 over the canonical JSON of
   :meth:`AdapterManifest.canonical_claims`, using exactly the canonicalisation of
   :mod:`john_connor.provenance.manifest`.
5. **Verification on load.** Signature, signer key id, artifact existence and digest, structural
   safetensors header, dtype, tensor rank, dimensions, recomputed parameter budget and model
   fingerprint drift are all checked before a factory sees an array (``T-05``).

The store holds no cache and no mutable index: a caller persists the manifest wherever the
application layer keeps its registry, and passes it back to :meth:`AdapterStore.load`. That keeps
the persistence topology free of a hidden database dependency.
"""

from __future__ import annotations

import hmac
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol, cast

import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from safetensors import SafetensorError
from safetensors.numpy import load as load_safetensors
from safetensors.numpy import save as save_safetensors

from john_connor import __version__
from john_connor.adapters.base import (
    AdapterFactory,
    AdapterFitReport,
    AdapterRegistry,
    FloatArray,
    RepresentationAdapter,
)
from john_connor.adapters.entity import (
    MAX_ADAPTER_PARAMETERS,
    AdapterManifest,
    AdapterType,
    require_adapter_type,
)
from john_connor.core.clock import Clock
from john_connor.core.errors import (
    CompatibilityError,
    NotFoundError,
    ResourceLimitError,
    SecurityViolation,
    ValidationFailure,
)
from john_connor.core.hashing import canonical_json_bytes, sha256_bytes
from john_connor.models.entities import (
    require_canonical_uuid,
    require_sha256_hex,
    require_slug,
)
from john_connor.protocol.signing import derive_key_id, sign_bytes, verify_bytes
from john_connor.storage.artifacts import ArtifactKind, ArtifactStore

__all__ = [
    "ADAPTER_CODE_VERSION",
    "ADAPTER_MEDIA_TYPE",
    "MAX_ADAPTER_ARTIFACT_BYTES",
    "MAX_ADAPTER_TENSORS",
    "AdapterStore",
    "ModelDescriptor",
]

#: Media type recorded for adapter parameter blobs (``artifacts.media_type`` column contract).
ADAPTER_MEDIA_TYPE: Final[str] = "application/x-safetensors"

#: Identifies the adapter code that produced a manifest, so a schema-compatible but behaviourally
#: different implementation is visible in the signed claims.
ADAPTER_CODE_VERSION: Final[str] = f"john-connor.adapters.v1+{__version__}"

#: 200,000 float32 parameters are 800 KiB; 8 MiB bounds a read even if a signed manifest points at
#: an unrelated large artifact.
MAX_ADAPTER_ARTIFACT_BYTES: Final[int] = 8 * 1024 * 1024

#: Adapter families use a handful of tensors; 64 bounds a malicious header without constraining a
#: legitimate shallow MLP.
MAX_ADAPTER_TENSORS: Final[int] = 64

#: A safetensors header is small JSON; 1 MiB is a generous cap that still bounds parsing work.
MAX_SAFETENSORS_HEADER_BYTES: Final[int] = 1 * 1024 * 1024

#: Maximum tensor rank from `SPEC.md` section 6.5.
MAX_TENSOR_RANK: Final[int] = 4

_HEADER_SIZE_BYTES: Final[int] = 8
_MIN_HEADER_JSON_BYTES: Final[int] = 2
_MAX_TENSOR_NAME_LENGTH: Final[int] = 128
_MAX_PREVIEW_CHARS: Final[int] = 128
_RAW_KEY_BYTES: Final[int] = 32
_TENSOR_NAME_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SIGNER_KEY_ID_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{32}")

#: Container magic bytes that must never be interpreted as adapter weights. Checked only when the
#: documented safetensors structure does not match, so a legitimate header length byte is not
#: confused with a pickle protocol marker.
_UNSAFE_MAGIC: Final[tuple[bytes, ...]] = (
    b"\x80",  # pickle opcode
    b"PK\x03\x04",  # zip / torch .pt
    b"\x1f\x8b",  # gzip
    b"BZh",  # bzip2
    b"\xfd7zXZ",  # xz
    b"\x93NUMPY",  # numpy .npy
    b"SQLite format 3\x00",
)


class _FingerprintLike(Protocol):
    """The fingerprint surface a registered model exposes."""

    @property
    def weights_digest(self) -> str:
        """SHA-256 digest of the checkpoint weights file."""
        ...


class _ArchitectureLike(Protocol):
    """The architecture surface needed to bind adapter dimensions."""

    @property
    def hidden_size(self) -> int:
        """Declared hidden-state width of the checkpoint."""
        ...


class ModelDescriptor(Protocol):
    """The minimal model surface adapter binding requires.

    :class:`john_connor.models.entities.ModelRecord` satisfies this protocol structurally; tests and
    application services can pass any object exposing the same read-only fields.
    """

    @property
    def id(self) -> str:
        """Canonical UUID of the registry row."""
        ...

    @property
    def fingerprint(self) -> _FingerprintLike:
        """Measured content fingerprint."""
        ...

    @property
    def architecture(self) -> _ArchitectureLike:
        """Declared architecture."""
        ...


@dataclass(frozen=True, slots=True)
class _ModelBinding:
    """Validated identity, fingerprint and width of one model involved in an adapter."""

    model_id: str
    weights_digest: str
    hidden_size: int


class AdapterStore:
    """Persist and load signed adapter artifacts over a content-addressed blob store.

    Args:
        artifacts: Write-once, content-addressed artifact store.
        clock: Injected UTC clock used for the manifest ``created_at`` claim.

    Raises:
        TypeError: When ``artifacts`` is not an :class:`ArtifactStore` or ``clock`` does not
            implement :class:`~john_connor.core.clock.Clock`.
    """

    __slots__ = ("_artifacts", "_clock")

    def __init__(self, artifacts: ArtifactStore, clock: Clock) -> None:
        if not isinstance(artifacts, ArtifactStore):
            raise TypeError("artifacts must be an ArtifactStore")
        if not isinstance(clock, Clock):
            raise TypeError("clock must implement the Clock protocol")
        self._artifacts = artifacts
        self._clock = clock

    @property
    def artifacts(self) -> ArtifactStore:
        """The underlying content-addressed store."""
        return self._artifacts

    @property
    def clock(self) -> Clock:
        """The injected clock used for manifests."""
        return self._clock

    # ---------------------------------------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------------------------------------

    def save(
        self,
        adapter: RepresentationAdapter,
        *,
        name: str,
        src_model: ModelDescriptor,
        dst_model: ModelDescriptor,
        private_key_raw: bytes,
        signer_key_id: str,
        fit_report: AdapterFitReport,
    ) -> AdapterManifest:
        """Serialise, store and sign an adapter; return its manifest.

        The order is contractual: the parameter budget and dimensional contract are checked before
        any serialisation, so a rejected adapter never produces bytes, a temporary file or an
        artifact.

        Args:
            adapter: Fitted adapter exposing ``to_arrays`` and its declared dimensions.
            name: Registry slug for the adapter (``affine-v7-v8-s1``).
            src_model: Source model descriptor (id, weights fingerprint, hidden size).
            dst_model: Destination model descriptor.
            private_key_raw: 32-byte raw Ed25519 seed used to sign the manifest.
            signer_key_id: Key id the signer claims; must equal ``sha256(public_key)[:32]``.
            fit_report: Held-out evidence; its parameter count must match the adapter.

        Returns:
            The signed :class:`AdapterManifest` bound to the stored artifact digest.

        Raises:
            ResourceLimitError: The adapter exceeds the parameter budget or the encoded payload
                exceeds :data:`MAX_ADAPTER_ARTIFACT_BYTES`; nothing is written.
            CompatibilityError: Declared dimensions disagree with the models or with the arrays.
            ValidationFailure: Malformed name, dimensions, arrays, fit report or key material.
            SecurityViolation: The supplied signer key id does not match the private key.
        """
        parameter_count = _require_parameter_count(adapter.parameter_count)
        if parameter_count > MAX_ADAPTER_PARAMETERS:
            raise ResourceLimitError(
                "adapter parameter count exceeds the hard budget",
                {
                    "parameter_count": parameter_count,
                    "limit": MAX_ADAPTER_PARAMETERS,
                },
            )
        verified_key_id = _require_signing_key(private_key_raw, signer_key_id)
        adapter_type = require_adapter_type(adapter.adapter_type)
        src_dim = _require_positive_int(adapter.src_dim, field="adapter.src_dim")
        dst_dim = _require_positive_int(adapter.dst_dim, field="adapter.dst_dim")
        slug = require_slug(name, field="name")
        source = _describe_model(src_model, field="src_model")
        destination = _describe_model(dst_model, field="dst_model")
        _require_model_dimensions(source, destination, src_dim=src_dim, dst_dim=dst_dim)
        raw_arrays = adapter.to_arrays()
        arrays, computed_parameters = _normalise_arrays(
            raw_arrays,
            adapter_type=adapter_type,
            src_dim=src_dim,
            dst_dim=dst_dim,
        )
        if computed_parameters != parameter_count:
            raise ValidationFailure(
                "declared parameter_count does not match the serialised arrays",
                {
                    "field": "parameter_count",
                    "declared": parameter_count,
                    "computed": computed_parameters,
                },
            )
        if computed_parameters > MAX_ADAPTER_PARAMETERS:
            raise ResourceLimitError(
                "serialised adapter arrays exceed the hard parameter budget",
                {
                    "parameter_count": computed_parameters,
                    "limit": MAX_ADAPTER_PARAMETERS,
                },
            )
        _require_fit_report(fit_report, parameter_count=parameter_count)
        payload = _encode_arrays(arrays)
        reference = self._artifacts.put_bytes(
            payload,
            kind=ArtifactKind.ADAPTER,
            media_type=ADAPTER_MEDIA_TYPE,
            expected_hash=sha256_bytes(payload),
        )
        claims: dict[str, Any] = {
            "version": 1,
            "name": slug,
            "adapter_type": adapter_type,
            "src_model_id": source.model_id,
            "dst_model_id": destination.model_id,
            "src_model_fingerprint": source.weights_digest,
            "dst_model_fingerprint": destination.weights_digest,
            "src_dim": src_dim,
            "dst_dim": dst_dim,
            "parameter_count": computed_parameters,
            "artifact_hash": reference.hash,
            "created_at": self._clock.now(),
            "code_version": ADAPTER_CODE_VERSION,
        }
        return _sign_manifest(
            claims,
            private_key_raw=private_key_raw,
            signer_key_id=verified_key_id,
        )

    # ---------------------------------------------------------------------------------------------
    # Load
    # ---------------------------------------------------------------------------------------------

    def load(
        self,
        manifest: AdapterManifest,
        *,
        public_key_raw: bytes,
        current_src_model: ModelDescriptor,
        current_dst_model: ModelDescriptor,
        adapter_factory: AdapterFactory | AdapterRegistry,
    ) -> tuple[RepresentationAdapter, AdapterManifest]:
        """Verify a manifest and return its adapter reconstructed from stored arrays.

        No code from the artifact is executed. The signature is checked before the artifact is
        touched; the artifact digest, safetensors structure, tensor dtype/rank, declared dimensions,
        recomputed parameter count and *current* model fingerprints are checked before a factory is
        invoked.

        Args:
            manifest: Signed manifest describing the adapter.
            public_key_raw: 32-byte raw Ed25519 public key of the declared signer.
            current_src_model: Current registry descriptor of the source model.
            current_dst_model: Current registry descriptor of the destination model.
            adapter_factory: Explicit factory for the manifest's adapter type, or an
                :class:`AdapterRegistry` from which the factory is resolved.

        Returns:
            ``(adapter, manifest)`` with the manifest exactly as supplied once it verified.

        Raises:
            ValidationFailure: Malformed manifest/factory, unknown adapter type, or a malformed
                public key.
            SecurityViolation: Missing/invalid signature, signer key mismatch, missing artifact,
                parameter-count tampering, fingerprint drift, or a factory contract violation.
            CompatibilityError: Tensor dtype/rank/dimension mismatch, or drift between declared
                dimensions and the current models.
            ResourceLimitError: Artifact size or recomputed parameter count over budget.
            ArtifactIntegrityError: Stored bytes no longer hash to the manifest digest.
        """
        if not isinstance(manifest, AdapterManifest):
            raise ValidationFailure(
                "adapter manifest must be an AdapterManifest",
                {"field": "manifest", "value_type": type(manifest).__name__},
            )
        _verify_manifest_signature(manifest, public_key_raw)
        arrays, parameter_count = self._read_arrays(manifest)
        _enforce_loaded_budget(manifest, parameter_count)
        source = _describe_model(current_src_model, field="current_src_model")
        destination = _describe_model(current_dst_model, field="current_dst_model")
        _require_model_dimensions(
            source,
            destination,
            src_dim=manifest.src_dim,
            dst_dim=manifest.dst_dim,
        )
        drift = manifest.fingerprint_drift(source.weights_digest, destination.weights_digest)
        if drift:
            raise SecurityViolation(
                "adapter was fitted on different model weights (fingerprint drift)",
                {
                    "reason": "FINGERPRINT_DRIFT",
                    "reasons": drift,
                    "adapter": manifest.name,
                    "artifact_hash": manifest.artifact_hash,
                },
                severity="HIGH",
            )
        adapter = _instantiate_adapter(adapter_factory, manifest, arrays, parameter_count)
        return adapter, manifest

    def _read_arrays(self, manifest: AdapterManifest) -> tuple[dict[str, FloatArray], int]:
        """Read, decode and normalise the manifest's artifact arrays."""
        artifact_hash = manifest.artifact_hash
        if not self._artifacts.exists(artifact_hash):
            raise SecurityViolation(
                "adapter artifact is missing from the store",
                {"reason": "ARTIFACT_MISSING", "artifact_hash": artifact_hash},
                severity="HIGH",
            )
        try:
            size_bytes = self._artifacts.size(artifact_hash)
        except NotFoundError as exc:
            raise SecurityViolation(
                "adapter artifact vanished while being inspected",
                {"reason": "ARTIFACT_MISSING", "artifact_hash": artifact_hash},
                severity="HIGH",
            ) from exc
        if size_bytes > MAX_ADAPTER_ARTIFACT_BYTES:
            raise ResourceLimitError(
                "adapter artifact exceeds the adapter-specific size limit",
                {
                    "artifact_hash": artifact_hash,
                    "size_bytes": size_bytes,
                    "limit_bytes": MAX_ADAPTER_ARTIFACT_BYTES,
                },
            )
        try:
            data = self._artifacts.read_bytes(artifact_hash, verify=True)
        except NotFoundError as exc:
            raise SecurityViolation(
                "adapter artifact vanished while being read",
                {"reason": "ARTIFACT_MISSING", "artifact_hash": artifact_hash},
                severity="HIGH",
            ) from exc
        raw_arrays = _decode_artifact(data, artifact_hash=artifact_hash)
        return _normalise_arrays(
            raw_arrays,
            adapter_type=manifest.adapter_type,
            src_dim=manifest.src_dim,
            dst_dim=manifest.dst_dim,
        )


def _describe_model(model: ModelDescriptor, *, field: str) -> _ModelBinding:
    """Validate and return the identity, fingerprint and width of ``model``.

    Raises:
        ValidationFailure: The object lacks the required fields or carries malformed values.
    """
    try:
        model_id = model.id
        fingerprint = model.fingerprint
        weights_digest = fingerprint.weights_digest
        architecture = model.architecture
        hidden_size = architecture.hidden_size
    except AttributeError as exc:
        raise ValidationFailure(
            f"{field} must expose id, fingerprint.weights_digest and architecture.hidden_size",
            {"field": field, "value_type": type(model).__name__},
        ) from exc
    return _ModelBinding(
        model_id=require_canonical_uuid(model_id, field=f"{field}.id"),
        weights_digest=require_sha256_hex(
            weights_digest,
            field=f"{field}.fingerprint.weights_digest",
        ),
        hidden_size=_require_positive_int(hidden_size, field=f"{field}.architecture.hidden_size"),
    )


def _require_model_dimensions(
    source: _ModelBinding,
    destination: _ModelBinding,
    *,
    src_dim: int,
    dst_dim: int,
) -> None:
    """Enforce that the adapter widths equal the models' hidden sizes.

    Raises:
        CompatibilityError: Either width differs (``DIM_MISMATCH``).
    """
    if source.hidden_size != src_dim:
        raise CompatibilityError(
            "adapter source width does not match the source model hidden size",
            {
                "reason": "DIM_MISMATCH",
                "field": "src_dim",
                "declared": src_dim,
                "model_hidden_size": source.hidden_size,
                "model_id": source.model_id,
            },
        )
    if destination.hidden_size != dst_dim:
        raise CompatibilityError(
            "adapter destination width does not match the destination model hidden size",
            {
                "reason": "DIM_MISMATCH",
                "field": "dst_dim",
                "declared": dst_dim,
                "model_hidden_size": destination.hidden_size,
                "model_id": destination.model_id,
            },
        )


def _require_fit_report(fit_report: object, *, parameter_count: int) -> None:
    """Validate that ``fit_report`` is well-formed and agrees with the adapter's parameter count.

    Raises:
        ValidationFailure: The report is not an :class:`AdapterFitReport` or its count differs.
    """
    if not isinstance(fit_report, AdapterFitReport):
        raise ValidationFailure(
            "fit_report must be an AdapterFitReport",
            {"field": "fit_report", "value_type": type(fit_report).__name__},
        )
    if fit_report.parameter_count != parameter_count:
        raise ValidationFailure(
            "fit_report parameter_count does not match the adapter",
            {
                "field": "fit_report.parameter_count",
                "report": fit_report.parameter_count,
                "adapter": parameter_count,
            },
        )


def _normalise_arrays(
    arrays: object,
    *,
    adapter_type: AdapterType,
    src_dim: int,
    dst_dim: int,
) -> tuple[dict[str, FloatArray], int]:
    """Validate adapter arrays and return contiguous float32 copies plus their parameter count.

    The checks are universal across adapter families: named ``float32`` tensors, rank ``1..4``,
    finite values, and the declared source/destination widths present somewhere in the shapes. The
    concrete factory remains responsible for each family's exact layout.

    Raises:
        ValidationFailure: The mapping or an entry is malformed, or the identity adapter carries
            tensors.
        CompatibilityError: A tensor has the wrong dtype or rank, or a declared dimension is absent.
    """
    if not isinstance(arrays, Mapping):
        raise ValidationFailure(
            "adapter arrays must be a mapping of name to array",
            {"value_type": type(arrays).__name__},
        )
    if adapter_type is AdapterType.IDENTITY:
        if len(arrays) != 0:
            raise ValidationFailure(
                "an identity adapter must not carry parameter arrays",
                {"tensors": sorted(str(name) for name in arrays)},
            )
        return {}, 0
    normalised: dict[str, FloatArray] = {}
    for raw_name, raw_array in arrays.items():
        name = _require_tensor_name(raw_name)
        if name in normalised:
            raise ValidationFailure(
                "adapter tensor names must be unique",
                {"tensor": name},
            )
        normalised[name] = _require_float_array(raw_array, name=name)
    if not normalised:
        raise ValidationFailure(
            "a parameterised adapter must carry at least one tensor",
            {"adapter_type": adapter_type.value},
        )
    parameter_count = sum(int(array.size) for array in normalised.values())
    if parameter_count == 0:
        raise ValidationFailure(
            "a parameterised adapter must carry non-empty tensors",
            {"adapter_type": adapter_type.value},
        )
    _require_dimension_coverage(normalised, src_dim=src_dim, dst_dim=dst_dim)
    return normalised, parameter_count


def _require_tensor_name(value: object) -> str:
    """Return a safe safetensors tensor name.

    Raises:
        ValidationFailure: The name is absent, too long or outside the bounded grammar.
    """
    if (
        not isinstance(value, str)
        or len(value) > _MAX_TENSOR_NAME_LENGTH
        or _TENSOR_NAME_RE.fullmatch(value) is None
    ):
        raise ValidationFailure(
            "adapter tensor names must match [A-Za-z0-9][A-Za-z0-9_.-]{0,127}",
            {"field": "tensor_name", "value": _preview(value)},
        )
    return value


def _require_float_array(value: object, *, name: str) -> FloatArray:
    """Validate one adapter tensor and return a contiguous ``float32`` copy.

    Raises:
        ValidationFailure: The value is not an array or contains non-finite values.
        CompatibilityError: The dtype is not ``float32`` or the rank is outside ``1..4``.
    """
    if not isinstance(value, np.ndarray):
        raise ValidationFailure(
            "adapter tensors must be numpy arrays",
            {"tensor": name, "value_type": type(value).__name__},
        )
    if value.dtype != np.dtype(np.float32):
        raise CompatibilityError(
            "adapter tensors must be float32",
            {"reason": "DTYPE_MISMATCH", "tensor": name, "dtype": str(value.dtype)},
        )
    if value.ndim < 1 or value.ndim > MAX_TENSOR_RANK:
        raise CompatibilityError(
            "adapter tensor rank is outside the supported range",
            {"reason": "RANK_MISMATCH", "tensor": name, "rank": int(value.ndim)},
        )
    contiguous = np.ascontiguousarray(value)
    if not bool(np.isfinite(contiguous).all()):
        raise ValidationFailure(
            "adapter tensors must contain only finite values",
            {"tensor": name},
        )
    return cast(FloatArray, contiguous)


def _require_dimension_coverage(
    arrays: Mapping[str, FloatArray],
    *,
    src_dim: int,
    dst_dim: int,
) -> None:
    """Require the declared widths to appear in at least one tensor shape.

    Raises:
        CompatibilityError: ``src_dim`` or ``dst_dim`` is absent from every shape.
    """
    shape_dimensions: set[int] = set()
    for array in arrays.values():
        shape_dimensions.update(int(dimension) for dimension in array.shape)
    if src_dim not in shape_dimensions:
        raise CompatibilityError(
            "adapter arrays never reference the declared source width",
            {
                "reason": "SRC_DIM_ABSENT",
                "src_dim": src_dim,
                "shape_dimensions": sorted(shape_dimensions),
            },
        )
    if dst_dim not in shape_dimensions:
        raise CompatibilityError(
            "adapter arrays never reference the declared destination width",
            {
                "reason": "DST_DIM_ABSENT",
                "dst_dim": dst_dim,
                "shape_dimensions": sorted(shape_dimensions),
            },
        )


def _encode_arrays(arrays: Mapping[str, FloatArray]) -> bytes:
    """Encode validated arrays as safetensors bytes, enforcing the adapter payload bound.

    Raises:
        ResourceLimitError: The encoded payload is empty or exceeds the adapter size bound.
        ValidationFailure: The encoder did not return bytes (defensive against a bad backend).
    """
    payload = save_safetensors(dict(arrays))
    if not isinstance(payload, bytes):
        raise ValidationFailure(
            "safetensors encoder did not return bytes",
            {"value_type": type(payload).__name__},
        )
    if not payload or len(payload) > MAX_ADAPTER_ARTIFACT_BYTES:
        raise ResourceLimitError(
            "encoded adapter payload is empty or exceeds the size limit",
            {"size_bytes": len(payload), "limit_bytes": MAX_ADAPTER_ARTIFACT_BYTES},
        )
    return payload


def _decode_artifact(data: bytes, *, artifact_hash: str) -> object:
    """Structurally validate a safetensors document and decode it into arrays.

    The function never trusts the extension of an artifact: it checks the documented layout (an
    8-byte little-endian header length followed by JSON), rejects executable container magic when
    the layout does not match, and delegates tensor decoding to ``safetensors``.

    Raises:
        SecurityViolation: The bytes are not a safetensors document or claim an executable
            container.
        ResourceLimitError: The header declares an unreasonable number of tensors.
    """
    if not isinstance(data, bytes) or len(data) <= _HEADER_SIZE_BYTES:
        raise SecurityViolation(
            "adapter artifact is not a safetensors document",
            {"reason": "NOT_SAFETENSORS", "artifact_hash": artifact_hash},
            severity="HIGH",
        )
    header_length = int.from_bytes(data[:_HEADER_SIZE_BYTES], "little")
    if (
        header_length < _MIN_HEADER_JSON_BYTES
        or header_length > MAX_SAFETENSORS_HEADER_BYTES
        or header_length > len(data) - _HEADER_SIZE_BYTES
        or data[_HEADER_SIZE_BYTES : _HEADER_SIZE_BYTES + 1] != b"{"
    ):
        reason = "UNSAFE_CONTAINER" if data.startswith(_UNSAFE_MAGIC) else "NOT_SAFETENSORS"
        raise SecurityViolation(
            "adapter artifact is not a plain safetensors document",
            {"reason": reason, "artifact_hash": artifact_hash},
            severity="HIGH",
        )
    header_bytes = data[_HEADER_SIZE_BYTES : _HEADER_SIZE_BYTES + header_length]
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SecurityViolation(
            "adapter artifact header is not valid UTF-8 JSON",
            {"reason": "NOT_SAFETENSORS", "artifact_hash": artifact_hash},
            severity="HIGH",
        ) from exc
    if not isinstance(header, dict):
        raise SecurityViolation(
            "adapter artifact header is not a JSON object",
            {"reason": "NOT_SAFETENSORS", "artifact_hash": artifact_hash},
            severity="HIGH",
        )
    if len(header) > MAX_ADAPTER_TENSORS + 1:
        raise ResourceLimitError(
            "adapter artifact declares too many tensors",
            {"tensors": len(header), "limit": MAX_ADAPTER_TENSORS},
        )
    try:
        return load_safetensors(data)
    except (SafetensorError, ValueError, TypeError) as exc:
        raise SecurityViolation(
            "adapter artifact could not be decoded as safetensors",
            {"reason": "NOT_SAFETENSORS", "artifact_hash": artifact_hash},
            severity="HIGH",
        ) from exc


def _sign_manifest(
    claims: Mapping[str, Any],
    *,
    private_key_raw: bytes,
    signer_key_id: str,
) -> AdapterManifest:
    """Build, sign and revalidate an adapter manifest from unsigned claims.

    Raises:
        ValidationFailure: The claims or key material are malformed.
        SecurityViolation: The claimed key id does not belong to the supplied private key.
    """
    key_id = _require_signing_key(private_key_raw, signer_key_id)
    unsigned_payload = dict(claims)
    unsigned_payload["signature"] = None
    unsigned_payload["signer_key_id"] = key_id
    unsigned = AdapterManifest.model_validate(unsigned_payload)
    signature = sign_bytes(private_key_raw, canonical_json_bytes(unsigned.canonical_claims()))
    signed_payload = dict(unsigned_payload)
    signed_payload["signature"] = signature
    return AdapterManifest.model_validate(signed_payload)


def _require_signing_key(private_key_raw: object, signer_key_id: object) -> str:
    """Validate key material and return the key id it actually derives.

    Checking the claimed key id before any write means a signature/key mismatch can never leave an
    orphaned artifact behind.

    Raises:
        ValidationFailure: The key or key id is malformed.
        SecurityViolation: The claimed key id does not match the private key.
    """
    key_id = _require_signer_key_id(signer_key_id)
    expected_key_id = _derive_signer_key_id(private_key_raw)
    if not hmac.compare_digest(expected_key_id, key_id):
        raise SecurityViolation(
            "signer key id does not match the supplied private key",
            {"reason": "SIGNER_KEY_MISMATCH"},
            severity="HIGH",
        )
    return key_id


def _verify_manifest_signature(manifest: AdapterManifest, public_key_raw: bytes) -> None:
    """Verify the manifest signature and signer-key binding.

    Raises:
        ValidationFailure: The public key is not exactly 32 raw bytes.
        SecurityViolation: The manifest is unsigned, the key id does not match the public key, or
            the Ed25519 signature does not verify over the canonical claims.
    """
    if manifest.signature is None:
        raise SecurityViolation(
            "adapter manifest is unsigned",
            {"reason": "SIGNATURE_MISSING", "adapter": manifest.name},
            severity="HIGH",
        )
    if manifest.signer_key_id is None:
        raise SecurityViolation(
            "adapter manifest has no signer key id",
            {"reason": "SIGNER_KEY_MISSING", "adapter": manifest.name},
            severity="HIGH",
        )
    public_key = _require_public_key(public_key_raw)
    expected_key_id = derive_key_id(public_key)
    if not hmac.compare_digest(expected_key_id, manifest.signer_key_id):
        raise SecurityViolation(
            "adapter manifest signer key id does not match the verification key",
            {
                "reason": "SIGNER_KEY_MISMATCH",
                "adapter": manifest.name,
                "artifact_hash": manifest.artifact_hash,
            },
            severity="HIGH",
        )
    if not verify_bytes(
        public_key,
        manifest.signature,
        canonical_json_bytes(manifest.canonical_claims()),
    ):
        raise SecurityViolation(
            "adapter manifest signature is invalid",
            {
                "reason": "SIGNATURE_INVALID",
                "adapter": manifest.name,
                "artifact_hash": manifest.artifact_hash,
            },
            severity="HIGH",
        )


def _enforce_loaded_budget(manifest: AdapterManifest, parameter_count: int) -> None:
    """Enforce the parameter budget and manifest/array agreement after decoding.

    Raises:
        SecurityViolation: The recomputed count exceeds the hard budget or disagrees with the
            signed claim (tampering).
    """
    if parameter_count > MAX_ADAPTER_PARAMETERS:
        raise SecurityViolation(
            "adapter artifact exceeds the hard parameter budget",
            {
                "reason": "PARAMETER_BUDGET_EXCEEDED",
                "parameter_count": parameter_count,
                "limit": MAX_ADAPTER_PARAMETERS,
            },
            severity="HIGH",
        )
    if parameter_count != manifest.parameter_count:
        raise SecurityViolation(
            "adapter artifact parameter count does not match the signed manifest",
            {
                "reason": "PARAMETER_COUNT_MISMATCH",
                "declared": manifest.parameter_count,
                "computed": parameter_count,
            },
            severity="HIGH",
        )


def _instantiate_adapter(
    adapter_factory: AdapterFactory | AdapterRegistry,
    manifest: AdapterManifest,
    arrays: Mapping[str, FloatArray],
    parameter_count: int,
) -> RepresentationAdapter:
    """Resolve a factory, build the adapter and verify its declared contract.

    Raises:
        ValidationFailure: The factory is not callable or the type is unknown.
        SecurityViolation: The constructed adapter disagrees with the signed manifest.
    """
    if isinstance(adapter_factory, AdapterRegistry):
        factory: AdapterFactory = adapter_factory.resolve(manifest.adapter_type)
    elif callable(adapter_factory):
        factory = adapter_factory
    else:
        raise ValidationFailure(
            "adapter_factory must be callable or an AdapterRegistry",
            {"value_type": type(adapter_factory).__name__},
        )
    adapter = factory(arrays, src_dim=manifest.src_dim, dst_dim=manifest.dst_dim)
    try:
        adapter_type_value = adapter.adapter_type
        adapter_src_dim = adapter.src_dim
        adapter_dst_dim = adapter.dst_dim
        constructed_parameters = _require_parameter_count(adapter.parameter_count)
    except AttributeError as exc:
        raise SecurityViolation(
            "adapter factory returned an object missing the adapter contract",
            {"reason": "FACTORY_CONTRACT_VIOLATION", "adapter_type": manifest.adapter_type.value},
            severity="HIGH",
        ) from exc
    adapter_type = require_adapter_type(
        adapter_type_value,
        field="adapter.adapter_type",
    )
    if adapter_type is not manifest.adapter_type:
        raise SecurityViolation(
            "adapter factory returned a different adapter type",
            {
                "reason": "ADAPTER_TYPE_MISMATCH",
                "declared": manifest.adapter_type.value,
                "constructed": adapter_type.value,
            },
            severity="HIGH",
        )
    if adapter_src_dim != manifest.src_dim or adapter_dst_dim != manifest.dst_dim:
        raise SecurityViolation(
            "adapter factory returned mismatched dimensions",
            {
                "reason": "FACTORY_DIMENSION_MISMATCH",
                "declared": [manifest.src_dim, manifest.dst_dim],
                "constructed": [adapter_src_dim, adapter_dst_dim],
            },
            severity="HIGH",
        )
    if constructed_parameters != parameter_count:
        raise SecurityViolation(
            "adapter factory returned a mismatched parameter count",
            {
                "reason": "FACTORY_PARAMETER_MISMATCH",
                "declared": parameter_count,
                "constructed": constructed_parameters,
            },
            severity="HIGH",
        )
    return adapter


def _require_parameter_count(value: object) -> int:
    """Return a non-negative integer parameter count.

    Raises:
        ValidationFailure: The value is a boolean, a non-integer or negative.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            "parameter_count must be an integer",
            {"field": "parameter_count", "value_type": type(value).__name__},
        )
    if value < 0:
        raise ValidationFailure(
            "parameter_count must be non-negative",
            {"field": "parameter_count", "parameter_count": value},
        )
    return value


def _require_positive_int(value: object, *, field: str) -> int:
    """Return a strictly positive integer.

    Raises:
        ValidationFailure: The value is a boolean, a non-integer or not positive.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationFailure(
            f"{field} must be an integer",
            {"field": field, "value_type": type(value).__name__},
        )
    if value < 1:
        raise ValidationFailure(
            f"{field} must be positive",
            {"field": field, "value": value},
        )
    return value


def _require_signer_key_id(value: object) -> str:
    """Return a 32-character lowercase hexadecimal key id.

    Raises:
        ValidationFailure: The value is not a canonical key id.
    """
    if not isinstance(value, str) or _SIGNER_KEY_ID_RE.fullmatch(value) is None:
        raise ValidationFailure(
            "signer_key_id must be 32 lowercase hexadecimal characters",
            {"field": "signer_key_id"},
        )
    return value


def _require_private_key(value: object) -> bytes:
    """Return exactly 32 raw Ed25519 private seed bytes.

    Raises:
        ValidationFailure: The value is not bytes-like of the required length.
    """
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise ValidationFailure(
            "private_key_raw must be raw bytes",
            {"field": "private_key_raw", "value_type": type(value).__name__},
        )
    raw = bytes(value)
    if len(raw) != _RAW_KEY_BYTES:
        raise ValidationFailure(
            "an Ed25519 private key is exactly 32 raw bytes",
            {"field": "private_key_raw", "length": len(raw)},
        )
    return raw


def _require_public_key(value: object) -> bytes:
    """Return exactly 32 raw Ed25519 public key bytes.

    Raises:
        ValidationFailure: The value is not bytes-like of the required length.
    """
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise ValidationFailure(
            "public_key_raw must be raw bytes",
            {"field": "public_key_raw", "value_type": type(value).__name__},
        )
    raw = bytes(value)
    if len(raw) != _RAW_KEY_BYTES:
        raise ValidationFailure(
            "an Ed25519 public key is exactly 32 raw bytes",
            {"field": "public_key_raw", "length": len(raw)},
        )
    return raw


def _derive_signer_key_id(private_key_raw: object) -> str:
    """Return the key id of the public key derived from a raw private seed.

    Raises:
        ValidationFailure: The key material is not exactly 32 raw bytes.
    """
    raw = _require_private_key(private_key_raw)
    private_key = Ed25519PrivateKey.from_private_bytes(raw)
    public_raw = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    return derive_key_id(public_raw)


def _preview(value: object) -> str:
    """Return a bounded, log-safe preview of a rejected value."""
    rendered = value if isinstance(value, str) else repr(value)
    return rendered[:_MAX_PREVIEW_CHARS]
