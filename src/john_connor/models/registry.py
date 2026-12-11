"""Model registry service: atomic ingest, queries and pairwise compatibility.

``ModelRegistry`` is the application-layer seam between the read-only artifact world and the
transactional evidence store. It owns no filesystem format knowledge (that belongs to
:mod:`john_connor.models.loader` and :mod:`john_connor.models.fingerprint`) and no SQL (that
belongs to :mod:`john_connor.storage.repositories`); it composes them under three rules:

Ingest is atomic
----------------
Every write to a model row and the matching ``audit_chain`` entry happens inside one
:meth:`Repositories.transaction` block. The repositories join that outer transaction instead of
opening a nested one, so a failure at any point - a validation error, an unexpected constraint
violation, a rolled-back audit link - leaves neither a registry row nor an audit entry behind. The
artifact is inspected and fingerprinted *before* the transaction opens, because hashing a weights
file must never hold the single SQLite writer lock.

Provenance is derived, never copied
-----------------------------------
The status stored with a record comes from :func:`john_connor.provenance.status.derive_status`
called with the evidence this service actually holds: the local safetensors bytes were hashed
(``artifacts_matched=True``) and no signed manifest was supplied. That derivation is
``EXPERIMENTAL``, which is the truthful state of every subject checkpoint in this programme
(``SPEC.md`` REQ-07, threat ``T-04``). Nothing in the request can raise it.

The representation is not a credential
--------------------------------------
An ingested record is a *measurement* of bytes on disk. It grants no trust, no policy exemption and
no execution right; downstream components must consume the provenance tier and the unknown-
provenance caveat, never the existence of a row.

Naming
------
An explicit ``name`` must already be a lowercase registry slug (``[a-z0-9][a-z0-9_.-]{0,63}``);
it is validated, never silently normalised, so a caller cannot believe it registered one handle
while another was stored. When no name is given, one is derived from the resolved directory name
(or file stem): lowercased, every character outside the slug alphabet collapsed to a single
``-``, and leading/trailing separators trimmed. A derivation that yields nothing, or that exceeds
64 characters, is rejected rather than truncated.

Idempotency and conflicts
-------------------------
``weights_digest`` is the artifact identity. Re-ingesting the same bytes returns the existing
record unchanged (no second row, no second audit entry, no re-audit of a decision already made).
A *different* artifact that asks for an occupied name is a :class:`ConflictError` carrying
``{name, existing_id}``: one handle can never describe two weight sets.

Offline
-------
No method performs network I/O, imports ``torch`` or ``transformers``, or writes into the
read-only model root. Weights stay where the operator put them; the injected
:class:`~john_connor.storage.artifacts.ArtifactStore` is the destination for evidence artifacts a
caller chooses to persist, never a copy target for subject checkpoints.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from john_connor.core.clock import Clock
from john_connor.core.errors import (
    ConfigurationError,
    ConflictError,
    NotFoundError,
    SecurityViolation,
    ValidationFailure,
)
from john_connor.core.ids import uuid7
from john_connor.models.compatibility import CompatibilityReport, assess_compatibility
from john_connor.models.entities import (
    ModelFingerprint,
    ModelRecord,
    ProvenanceStatus,
    SourceKind,
    require_slug,
)
from john_connor.models.fingerprint import ModelContractViolationError, ModelLoadError
from john_connor.models.loader import SafeModelLoader
from john_connor.provenance.status import ProvenanceEvidence, derive_status
from john_connor.storage.artifacts import ArtifactStore
from john_connor.storage.repositories import Repositories

__all__ = [
    "ACTION_MODEL_INGESTED",
    "ACTOR_REGISTRY",
    "MAX_MODEL_NAME_LENGTH",
    "REASON_MANIFEST_NOT_CONSULTED",
    "REASON_NO_MANIFEST",
    "ModelRegistry",
]

#: Audit actor recorded for every registry-originated entry.
ACTOR_REGISTRY: Final[str] = "system:registry"

#: Audit action recorded once per newly inserted model row.
ACTION_MODEL_INGESTED: Final[str] = "MODEL_INGESTED"

#: ``models.name`` is ``TEXT(64)``; the slug pattern encodes the same width.
MAX_MODEL_NAME_LENGTH: Final[int] = 64

#: Reason code attached to evidence when the record carries no manifest.
REASON_NO_MANIFEST: Final[str] = "NO_MANIFEST"

#: Reason code attached when a manifest exists but this service did not verify it.
REASON_MANIFEST_NOT_CONSULTED: Final[str] = "MANIFEST_NOT_CONSULTED"

#: Characters outside the slug alphabet are folded to a separator before collapsing.
_INVALID_NAME_RUN: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9_.-]+")

#: Consecutive separators produced by the folding step are collapsed deterministically.
_SEPARATOR_RUN: Final[re.Pattern[str]] = re.compile(r"-{2,}")


class ModelRegistry:
    """Register local checkpoints, query them, and compare two registered models.

    Args:
        loader: Safetensors-only loader bound to ``model_root``. Its header limits are the
            platform contract; the registry never widens them.
        repositories: Typed repositories over the migrated database.
        artifacts: Content-addressed store for evidence artifacts. Subject weights are never
            copied into it.
        clock: Injected UTC clock; used for the record id (UUIDv7) and every timestamp.
        model_root: The only directory an ingest path may resolve into. It must exist and be a
            directory at construction time, and it is resolved exactly once.

    Raises:
        TypeError: A dependency has the wrong type.
        ConfigurationError: ``model_root`` is missing, is not a directory, or contradicts the
            loader's ``allowed_root``.
    """

    __slots__ = ("_artifacts", "_clock", "_loader", "_model_root", "_repositories")

    _artifacts: ArtifactStore
    _clock: Clock
    _loader: SafeModelLoader
    _model_root: Path
    _repositories: Repositories

    def __init__(
        self,
        *,
        loader: SafeModelLoader,
        repositories: Repositories,
        artifacts: ArtifactStore,
        clock: Clock,
        model_root: Path | str,
    ) -> None:
        if not isinstance(loader, SafeModelLoader):
            raise TypeError("loader must be a SafeModelLoader")
        if not isinstance(repositories, Repositories):
            raise TypeError("repositories must be a Repositories container")
        if not isinstance(artifacts, ArtifactStore):
            raise TypeError("artifacts must be an ArtifactStore")
        if not isinstance(clock, Clock):
            raise TypeError("clock must implement the Clock protocol")
        root = self._resolve_model_root(model_root)
        loader_root = loader.allowed_root
        if loader_root is not None and loader_root != root:
            raise ConfigurationError(
                "model_root must be the root the loader is allowed to read",
                {"model_root": str(root), "loader_allowed_root": str(loader_root)},
            )
        self._loader = loader
        self._repositories = repositories
        self._artifacts = artifacts
        self._clock = clock
        self._model_root = root

    # ---------------------------------------------------------------------------------------------
    # Injected dependencies (read-only introspection for wiring, diagnostics and tests)
    # ---------------------------------------------------------------------------------------------

    @property
    def loader(self) -> SafeModelLoader:
        """The loader used to validate and fingerprint artifacts."""
        return self._loader

    @property
    def repositories(self) -> Repositories:
        """The repository container this registry writes through."""
        return self._repositories

    @property
    def artifacts(self) -> ArtifactStore:
        """The content-addressed store for evidence artifacts."""
        return self._artifacts

    @property
    def clock(self) -> Clock:
        """The injected clock used for ids and timestamps."""
        return self._clock

    @property
    def model_root(self) -> Path:
        """The resolved root every ingest path must stay inside."""
        return self._model_root

    # ---------------------------------------------------------------------------------------------
    # Ingest
    # ---------------------------------------------------------------------------------------------

    def ingest(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        notes: str | None = None,
    ) -> ModelRecord:
        """Validate, fingerprint and register one local checkpoint.

        The artifact is resolved inside :attr:`model_root` (after symlink resolution), inspected
        header-only, and checked against its declared architecture before any row is written. The
        model insert and its ``MODEL_INGESTED`` audit entry commit together.

        Args:
            path: Directory containing ``model.safetensors`` + ``config.json``, or a single
                ``.safetensors`` file with a sibling ``config.json``.
            name: Explicit registry slug. When omitted, a name is derived from the artifact.
            notes: Optional human caveat, copied verbatim into reports.

        Returns:
            The stored :class:`ModelRecord`, or the existing record when the same
            ``weights_digest`` is already registered.

        Raises:
            ValidationFailure: ``path`` is not a path, an explicit ``name`` is not a slug, the
                derived name is empty or too long, or ``notes`` violates the entity contract.
            SecurityViolation: The resolved path escapes ``model_root`` (``HIGH``).
            ModelLoadError: The artifact is missing, unreadable, unsafe, malformed or fails the
                declared-architecture contract.
            ConflictError: ``name`` is registered to a different ``weights_digest``.
        """
        resolved = self._resolve_candidate(path)
        self._loader.validate(resolved)
        fingerprint = self._fingerprint(resolved)
        name_to_store = self._resolve_name(resolved, name)
        source_kind = SourceKind.LOCAL_DIR if resolved.is_dir() else SourceKind.LOCAL_FILE
        provenance_status = derive_status(
            signed_manifest=False,
            manifest_valid=False,
            declared_status=None,
            artifacts_matched=True,
        )
        digest = fingerprint.weights_digest
        with self._repositories.transaction():
            existing = self._find_by_weights_digest(digest)
            if existing is not None:
                return existing
            occupant = self._find_by_name(name_to_store)
            if occupant is not None:
                raise ConflictError(
                    "model name is already registered to a different artifact",
                    {"name": name_to_store, "existing_id": occupant.id},
                )
            record = ModelRecord(
                id=str(uuid7(self._clock)),
                name=name_to_store,
                architecture=fingerprint.architecture,
                fingerprint=fingerprint,
                source_path=str(resolved),
                source_kind=source_kind,
                provenance_status=provenance_status,
                provenance_manifest_id=None,
                notes=notes,
                created_at=self._clock.now(),
            )
            stored = self._repositories.models.add(record)
            self._repositories.audit.append(
                ACTOR_REGISTRY,
                ACTION_MODEL_INGESTED,
                stored.id,
                digest,
                self._clock.now(),
            )
        return stored

    def ingest_many(self, paths: Iterable[str | Path]) -> list[ModelRecord]:
        """Ingest each path sequentially, stopping at the first failure and propagating it.

        The policy is deliberately fail-fast: a partial batch is a normal sequence of independent
        ingests (each atomic on its own), and the raised error identifies the artifact that
        stopped the run. The successfully ingested records before the failure remain registered,
        which is exactly what an operator needs to resume from the failing path onward.

        Args:
            paths: An iterable of model paths. A bare string or ``Path`` is rejected, because
                iterating it would silently process one character per call.

        Returns:
            The stored records, in input order, length equal to the number of paths processed.

        Raises:
            ValidationFailure: ``paths`` is a single path rather than an iterable of paths.
            JCError: Whatever :meth:`ingest` raises for the first failing path.
        """
        if isinstance(paths, (str, Path)):
            raise ValidationFailure(
                "ingest_many requires an iterable of paths, not a single path",
                {"field": "paths", "value_type": type(paths).__name__},
            )
        return [self.ingest(path) for path in paths]

    # ---------------------------------------------------------------------------------------------
    # Queries
    # ---------------------------------------------------------------------------------------------

    def get_model(self, model_id: str) -> ModelRecord:
        """Return one record by its canonical UUID.

        Raises:
            ValidationFailure: ``model_id`` is not a canonical UUID string.
            NotFoundError: No record carries the identifier.
        """
        if not isinstance(model_id, str) or not model_id:
            raise ValidationFailure(
                "model_id must be a canonical UUID string",
                {"field": "model_id", "value_type": type(model_id).__name__},
            )
        return self._repositories.models.get(model_id)

    def get_by_name(self, name: str) -> ModelRecord:
        """Return one record by its registry slug.

        Raises:
            ValidationFailure: ``name`` is not a lowercase registry slug.
            NotFoundError: No record carries the name.
        """
        slug = require_slug(name, field="name")
        return self._repositories.models.get_by_name(slug)

    def list_models(
        self,
        limit: int = 50,
        offset: int = 0,
        provenance: ProvenanceStatus | str | None = None,
    ) -> tuple[list[ModelRecord], int]:
        """Return one page of records plus the total count for the same filter.

        Args:
            limit: Page size, ``1..1000``.
            offset: Zero-based page offset.
            provenance: Optional exact-match provenance filter (enum member or its string form).

        Raises:
            ValidationFailure: A page bound or the provenance value is invalid.
        """
        return self._repositories.models.list(
            limit=limit,
            offset=offset,
            provenance=provenance,
        )

    def compatibility(self, src_id: str, dst_id: str) -> CompatibilityReport:
        """Return the structured verdict for ``src_id -> dst_id``.

        Both records must be registered; the verdict is a pure function of the two fingerprints
        and architectures, so it performs no I/O beyond the two lookups.

        Raises:
            ValidationFailure: An identifier is not a canonical UUID.
            NotFoundError: Either model is not registered.
        """
        source = self.get_model(src_id)
        destination = self.get_model(dst_id)
        return assess_compatibility(source, destination)

    def provenance_report(self, model_id: str) -> ProvenanceEvidence:
        """Return the provenance evidence the registry can actually verify for one model.

        With no manifest attached (the state of every record this service creates), the evidence
        is: local bytes present and hashed, no signed declaration. ``.status()`` on the returned
        object therefore derives ``EXPERIMENTAL``.

        When a record does carry a manifest id, this service has not verified that manifest (it
        holds no public key), so the evidence reports a signed-but-unverified manifest. The
        derived tier is then ``UNKNOWN``: an unattributable claim is discarded rather than trusted
        (``provenance.status`` rule 3).

        Raises:
            ValidationFailure: ``model_id`` is not a canonical UUID.
            NotFoundError: The model is not registered.
        """
        record = self.get_model(model_id)
        if record.provenance_manifest_id is None:
            return ProvenanceEvidence(
                signed_manifest=False,
                manifest_valid=False,
                artifacts_matched=True,
                declared_status=None,
                reasons=(REASON_NO_MANIFEST,),
            )
        return ProvenanceEvidence(
            signed_manifest=True,
            manifest_valid=False,
            artifacts_matched=True,
            declared_status=None,
            reasons=(REASON_MANIFEST_NOT_CONSULTED,),
        )

    # ---------------------------------------------------------------------------------------------
    # Internals
    # ---------------------------------------------------------------------------------------------

    @staticmethod
    def _resolve_model_root(model_root: Path | str) -> Path:
        """Resolve the configured root once, failing closed when it is unusable."""
        if not isinstance(model_root, (str, Path)):
            raise TypeError("model_root must be a filesystem path")
        if isinstance(model_root, str) and not model_root.strip():
            raise ConfigurationError("model_root must be a non-empty path")
        candidate = Path(model_root).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ConfigurationError(
                "model_root must be an existing, resolvable directory",
                {"model_root": str(candidate)},
            ) from exc
        if not resolved.is_dir():
            raise ConfigurationError(
                "model_root must be a directory",
                {"model_root": str(resolved)},
            )
        return resolved

    def _resolve_candidate(self, path: str | Path) -> Path:
        """Resolve one ingest path and prove it stays inside :attr:`model_root`."""
        if isinstance(path, Path):
            candidate = path
        elif isinstance(path, str) and path.strip():
            candidate = Path(path)
        else:
            raise ValidationFailure(
                "model path must be a non-empty string or Path",
                {"field": "path", "value_type": type(path).__name__},
            )
        if not candidate.is_absolute():
            candidate = self._model_root / candidate
        try:
            resolved = candidate.expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ModelLoadError(
                "model path does not exist or cannot be resolved",
                {"path": str(candidate), "reason": "PATH_MISSING"},
            ) from exc
        if not resolved.is_relative_to(self._model_root):
            raise SecurityViolation(
                "model path resolves outside the configured model root (path traversal guard)",
                {"path": str(resolved), "model_root": str(self._model_root)},
                severity="HIGH",
            )
        if not resolved.is_dir() and not resolved.is_file():
            raise ModelLoadError(
                "model path is neither a directory nor a regular file",
                {"path": str(resolved), "reason": "PATH_NOT_FILE"},
            )
        return resolved

    @staticmethod
    def _resolve_name(resolved: Path, name: str | None) -> str:
        """Validate an explicit slug or derive one from the resolved artifact path."""
        if name is not None:
            return require_slug(name, field="name")
        stem = resolved.name if resolved.is_dir() else resolved.stem
        derived = _derive_name(stem, source=resolved)
        return derived

    def _fingerprint(self, resolved: Path) -> ModelFingerprint:
        """Fingerprint the artifact and adapt it to the registry entity.

        Raises:
            ModelContractViolationError: ``config.json`` omits an architecture fact the entity
                requires, so no honest record can be built.
        """
        result = self._loader.fingerprint(resolved)
        try:
            entity = result.to_entity()
        except RuntimeError as exc:
            raise ModelContractViolationError(
                "model configuration does not declare the architecture facts the registry needs",
                {"path": str(resolved), "reason": "CONTRACT_CONFIG_INVALID"},
            ) from exc
        if not isinstance(entity, ModelFingerprint):  # pragma: no cover - entity adapter contract
            raise ModelContractViolationError(
                "model fingerprint adapter did not produce a ModelFingerprint",
                {"path": str(resolved), "reason": "CONTRACT_CONFIG_INVALID"},
            )
        return entity

    def _find_by_weights_digest(self, digest: str) -> ModelRecord | None:
        """Return the record registered for ``digest``, or ``None`` when it is new."""
        try:
            return self._repositories.models.get_by_weights_digest(digest)
        except NotFoundError:
            return None

    def _find_by_name(self, name: str) -> ModelRecord | None:
        """Return the record registered under ``name``, or ``None`` when it is free."""
        try:
            return self._repositories.models.get_by_name(name)
        except NotFoundError:
            return None


def _derive_name(stem: str, *, source: Path) -> str:
    """Derive a deterministic slug from an artifact name.

    Lowercases, folds every character outside ``[a-z0-9_.-]`` into ``-``, collapses separator runs
    and trims separators from both ends. Nothing is truncated: a derivation that is empty or wider
    than :data:`MAX_MODEL_NAME_LENGTH` is rejected so the caller chooses an explicit name.

    Raises:
        ValidationFailure: The derived name is empty or exceeds the slug width.
    """
    lowered = stem.lower()
    folded = _INVALID_NAME_RUN.sub("-", lowered)
    collapsed = _SEPARATOR_RUN.sub("-", folded)
    trimmed = collapsed.strip("-._")
    if not trimmed:
        raise ValidationFailure(
            "model name cannot be derived from the artifact path; pass an explicit name",
            {"field": "name", "source": str(source)},
        )
    if len(trimmed) > MAX_MODEL_NAME_LENGTH:
        raise ValidationFailure(
            "derived model name exceeds the 64-character slug width; pass an explicit name",
            {
                "field": "name",
                "length": len(trimmed),
                "max_length": MAX_MODEL_NAME_LENGTH,
                "source": str(source),
            },
        )
    return require_slug(trimmed, field="name")
