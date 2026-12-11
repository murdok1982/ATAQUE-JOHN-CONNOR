"""Unit tests for the content-addressed artifact store (REQ-05, AC-05).

Every assertion here is about bytes on disk or typed errors: the store is the layer that turns
"trust me, the content is intact" into "here is the digest, recomputed now".
"""

from __future__ import annotations

import hashlib
import io
import os
import stat as stat_module
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from john_connor.core.clock import FixedClock
from john_connor.core.errors import (
    ConflictError,
    IntegrityError,
    NotFoundError,
    ResourceLimitError,
    ValidationFailure,
)
from john_connor.storage.artifacts import (
    MAX_ARTIFACT_BYTES,
    ArtifactIntegrityError,
    ArtifactKind,
    ArtifactRef,
    ArtifactStore,
    PathResolutionError,
)

pytestmark = pytest.mark.unit

FIXED_INSTANT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
PAYLOAD = b"john connor" * 64
PAYLOAD_SHA256 = hashlib.sha256(PAYLOAD).hexdigest()


def make_store(root: Path, **kwargs: object) -> ArtifactStore:
    return ArtifactStore(root / "artifacts", clock=FixedClock(FIXED_INSTANT), **kwargs)  # type: ignore[arg-type]


@pytest.fixture
def store(tmp_path: Path) -> ArtifactStore:
    return make_store(tmp_path)


def temp_entries(store: ArtifactStore) -> list[Path]:
    return sorted((store.root / ".tmp").iterdir())


def test_put_bytes_round_trip_and_digest(store: ArtifactStore) -> None:
    ref = store.put_bytes(PAYLOAD, kind=ArtifactKind.TENSOR, media_type="application/octet-stream")

    assert ref.hash == PAYLOAD_SHA256
    assert ref.hash == hashlib.sha256(PAYLOAD).hexdigest()
    assert ref.size_bytes == len(PAYLOAD)
    assert ref.kind is ArtifactKind.TENSOR
    assert ref.media_type == "application/octet-stream"
    assert ref.created_at.tzinfo is not None
    assert store.read_bytes(ref) == PAYLOAD
    assert store.read_bytes(ref.hash) == PAYLOAD
    assert store.read_bytes(ref, verify=False) == PAYLOAD
    assert store.verify(ref.hash) is True


def test_put_stream_matches_put_bytes(store: ArtifactStore) -> None:
    from_bytes = store.put_bytes(PAYLOAD, kind="tensor", media_type="application/octet-stream")
    from_stream = store.put_stream(
        io.BytesIO(PAYLOAD), kind="tensor", media_type="application/octet-stream"
    )

    assert from_stream == from_bytes
    assert from_stream.hash == PAYLOAD_SHA256


def test_second_put_is_idempotent_and_does_not_rewrite(store: ArtifactStore) -> None:
    first = store.put_bytes(PAYLOAD, kind="tensor", media_type="application/octet-stream")
    destination = store.resolve(first.hash)
    inode_before = destination.stat().st_ino

    second = store.put_bytes(PAYLOAD, kind="tensor", media_type="application/octet-stream")

    assert second == first
    assert destination.stat().st_ino == inode_before
    assert destination.read_bytes() == PAYLOAD
    assert temp_entries(store) == []


def test_expected_hash_mismatch_cleans_up(store: ArtifactStore) -> None:
    wrong = hashlib.sha256(b"something else").hexdigest()

    with pytest.raises(ArtifactIntegrityError) as captured:
        store.put_bytes(
            PAYLOAD,
            kind="tensor",
            media_type="application/octet-stream",
            expected_hash=wrong,
        )

    assert captured.value.code == "jc.integrity.artifact_corrupted"
    assert isinstance(captured.value, IntegrityError)
    assert store.exists(PAYLOAD_SHA256) is False
    assert temp_entries(store) == []
    assert not (store.root / PAYLOAD_SHA256[:2] / PAYLOAD_SHA256[2:4] / PAYLOAD_SHA256).exists()


def test_max_bytes_exceeded_leaves_nothing(tmp_path: Path) -> None:
    store = make_store(tmp_path, max_bytes=16, chunk_size=4)
    data = b"x" * 17

    with pytest.raises(ResourceLimitError) as captured:
        store.put_stream(io.BytesIO(data), kind="tensor", media_type="application/octet-stream")

    assert captured.value.details["limit_bytes"] == 16
    assert captured.value.details["written_bytes"] > 16
    assert store.exists(hashlib.sha256(data).hexdigest()) is False
    assert temp_entries(store) == []


def test_exact_limit_is_accepted(tmp_path: Path) -> None:
    store = make_store(tmp_path, max_bytes=16, chunk_size=4)
    data = b"y" * 16

    ref = store.put_bytes(data, kind="tensor", media_type="application/octet-stream")

    assert ref.size_bytes == 16
    assert store.read_bytes(ref) == data


def test_empty_content_rejected(store: ArtifactStore) -> None:
    with pytest.raises(ValidationFailure):
        store.put_bytes(b"", kind="tensor", media_type="application/octet-stream")

    assert temp_entries(store) == []
    assert not (store.root / "e3").exists()


def test_corruption_detected_on_read(store: ArtifactStore) -> None:
    """AC-05: flipped bytes raise, are not overwritten, and carry the HIGH classification."""
    ref = store.put_bytes(PAYLOAD, kind="tensor", media_type="application/octet-stream")
    destination = store.resolve(ref.hash)
    corrupted = b"\x00" * len(PAYLOAD)
    destination.write_bytes(corrupted)

    with pytest.raises(ArtifactIntegrityError) as captured:
        store.read_bytes(ref.hash)

    assert captured.value.details["category"] == "ARTIFACT_CORRUPTION"
    assert captured.value.details["severity"] == "HIGH"
    assert captured.value.code == "jc.integrity.artifact_corrupted"
    assert captured.value.details["actual_hash"] == hashlib.sha256(corrupted).hexdigest()
    assert destination.read_bytes() == corrupted
    assert store.verify(ref.hash) is False
    assert store.read_bytes(ref.hash, verify=False) == corrupted


def test_conflicting_content_is_never_overwritten(store: ArtifactStore) -> None:
    ref = store.put_bytes(PAYLOAD, kind="tensor", media_type="application/octet-stream")
    destination = store.resolve(ref.hash)
    destination.write_bytes(b"tampered bytes")

    with pytest.raises(ConflictError) as captured:
        store.put_bytes(PAYLOAD, kind="tensor", media_type="application/octet-stream")

    assert captured.value.details["hash"] == ref.hash
    assert destination.read_bytes() == b"tampered bytes"
    assert temp_entries(store) == []


def test_size_and_relative_sharding(store: ArtifactStore) -> None:
    ref = store.put_bytes(PAYLOAD, kind="tensor", media_type="application/octet-stream")

    assert store.size(ref.hash) == len(PAYLOAD)
    assert len(ref.hash) == 64
    assert ref.hash == ref.hash.lower()
    assert ref.path == f"{ref.hash[:2]}/{ref.hash[2:4]}/{ref.hash}"
    assert store.relative_path(ref.hash) == ref.path
    assert ref.path.count("/") == 2


def test_unknown_hash_is_not_found(store: ArtifactStore) -> None:
    missing = "0" * 64

    with pytest.raises(NotFoundError):
        store.read_bytes(missing)
    with pytest.raises(NotFoundError):
        store.open(missing)
    with pytest.raises(NotFoundError):
        store.verify(missing)
    with pytest.raises(NotFoundError):
        store.size(missing)
    with pytest.raises(NotFoundError):
        store.resolve(missing)
    assert store.exists(missing) is False


@pytest.mark.parametrize(
    "media_type",
    [
        "",
        "not-a-media-type",
        "application/x safetensors",
        "Application/JSON",
        "application/",
        "/json",
        "application/json; charset=utf-8",
        "a" * 40 + "/" + "b" * 40,
    ],
)
def test_invalid_media_type_rejected(store: ArtifactStore, media_type: str) -> None:
    with pytest.raises(ValidationFailure):
        store.put_bytes(PAYLOAD, kind="tensor", media_type=media_type)
    assert temp_entries(store) == []


@pytest.mark.parametrize("kind", ["payload", "", "TENSOR", "weight", 7, None])
def test_invalid_kind_rejected(store: ArtifactStore, kind: object) -> None:
    with pytest.raises(ValidationFailure):
        store.put_bytes(PAYLOAD, kind=kind, media_type="application/octet-stream")  # type: ignore[arg-type]
    assert temp_entries(store) == []


def test_non_bytes_chunk_rejected(store: ArtifactStore) -> None:
    with pytest.raises(ValidationFailure):
        store.put_stream(
            io.StringIO("text payload"),  # type: ignore[arg-type]
            kind="tensor",
            media_type="application/octet-stream",
        )
    assert temp_entries(store) == []


def test_artifact_ref_to_dict(store: ArtifactStore) -> None:
    ref = store.put_bytes(PAYLOAD, kind="tensor", media_type="application/octet-stream")
    payload = ref.to_dict()

    assert payload["hash"] == ref.hash
    assert payload["kind"] == "tensor"
    assert payload["media_type"] == "application/octet-stream"
    assert payload["size_bytes"] == len(PAYLOAD)
    assert payload["path"] == ref.path
    assert isinstance(payload["created_at"], str)
    assert datetime.fromisoformat(str(payload["created_at"])) == ref.created_at


def test_artifact_ref_rejects_absolute_path() -> None:
    digest = PAYLOAD_SHA256

    with pytest.raises(ValidationFailure):
        ArtifactRef(
            hash=digest,
            kind=ArtifactKind.TENSOR,
            media_type="application/octet-stream",
            size_bytes=1,
            path=f"/{digest[:2]}/{digest[2:4]}/{digest}",
            created_at=FIXED_INSTANT,
        )


def test_artifact_ref_normalizes_timestamp_to_utc() -> None:
    digest = PAYLOAD_SHA256
    local_instant = datetime(2026, 12, 11, 13, 0, 0, tzinfo=UTC).astimezone(
        datetime.now().astimezone().tzinfo
    )
    ref = ArtifactRef(
        hash=digest,
        kind=ArtifactKind.TENSOR,
        media_type="application/octet-stream",
        size_bytes=1,
        path=f"{digest[:2]}/{digest[2:4]}/{digest}",
        created_at=local_instant,
    )

    assert ref.created_at.tzinfo is UTC
    assert ref.created_at == local_instant


def test_constructor_rejects_invalid_root_and_limits(tmp_path: Path) -> None:
    with pytest.raises(ValidationFailure):
        ArtifactStore(Path("relative/artifacts"))

    for max_bytes in (0, -1, MAX_ARTIFACT_BYTES + 1):
        with pytest.raises(ValidationFailure):
            make_store(tmp_path / f"limit-{max_bytes}", max_bytes=max_bytes)

    for chunk_size in (0, -16):
        with pytest.raises(ValidationFailure):
            make_store(tmp_path / f"chunk-{abs(chunk_size)}", chunk_size=chunk_size)

    file_path = tmp_path / "not-a-directory"
    file_path.write_bytes(b"x")
    with pytest.raises(ValidationFailure):
        ArtifactStore(file_path)


@pytest.mark.skipif(sys.platform == "win32", reason="symlink semantics require POSIX here")
def test_root_symlink_rejected(tmp_path: Path) -> None:
    real = tmp_path / "real-root"
    real.mkdir()
    link = tmp_path / "linked-root"
    try:
        link.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"filesystem cannot create symlinks: {exc}")

    with pytest.raises(PathResolutionError):
        ArtifactStore(link)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes required")
def test_store_directories_are_private(store: ArtifactStore) -> None:
    ref = store.put_bytes(PAYLOAD, kind="tensor", media_type="application/octet-stream")
    shard = store.root / ref.hash[:2] / ref.hash[2:4]

    assert stat_module.S_IMODE(store.root.stat().st_mode) == 0o700
    assert stat_module.S_IMODE((store.root / ".tmp").stat().st_mode) == 0o700
    assert stat_module.S_IMODE(shard.stat().st_mode) == 0o700
    assert stat_module.S_IMODE(store.resolve(ref.hash).stat().st_mode) & 0o077 == 0


def test_store_has_no_delete_surface(store: ArtifactStore) -> None:
    for attribute in ("delete", "remove", "unlink", "prune", "purge"):
        assert not hasattr(store, attribute), f"write-once store must not expose {attribute}"
